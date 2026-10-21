"""Versioned correction of the supplied historical study; never writes to source.

This optional analysis is separate from the portable new-data workflow.
Run with explicit --source, --output and --plink2. No GWAS or primary RF is fitted.
"""
from pathlib import Path
import argparse,json,hashlib,subprocess,sys,gc
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from .selection import MAFMatcher
from .statistics import metrics,bootstrap
from .runtime import write_json,digest,versions
from .genetics import read_table

TRAITS=['white_or_cream','black','red_liver_brown_tan','yellow','grey_blue','single_color']

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',required=True);ap.add_argument('--output',required=True);ap.add_argument('--plink2',required=True);a=ap.parse_args()
    source=Path(a.source).resolve();out=Path(a.output).resolve()
    if source==out or source in out.parents:raise ValueError('Correction output must be outside original project')
    out.mkdir(parents=True,exist_ok=True)
    b=source/'results/17_progressive_minimum_snp';v4=b/'07_predictive_benchmarks/genomewide_controls_v4'
    splits=source/'results/14_nested_validation/01_outer_splits';bfile=source/'results/04_allele_frequency/common_variant_qc'
    ph=read_table(source/'results/11_gwas_preparation/coat_color_clean.tsv').set_index('IID')
    master=read_table(b/'06_outer_evaluation/master_pooled_outer_predictions.tsv').set_index('IID')
    order=master.index;Y=master[['Y_TRUE_'+t for t in TRAITS]].to_numpy()
    all_predictions=[[] for _ in range(20)];all_diag=[];all_changes=[];verification=[]
    for fold in range(1,6):
        folder=out/f'fold_{fold}';folder.mkdir(exist_ok=True)
        train=pd.read_csv(splits/f'fold_{fold:02d}_train_samples.tsv',sep=r'\s+',header=None,dtype=str)[1].tolist()
        test=pd.read_csv(splits/f'fold_{fold:02d}_test_samples.tsv',sep=r'\s+',header=None,dtype=str)[1].tolist()
        selected=read_table(next((b/'05_outer_snp_selection').glob(f'fold_{fold:02d}_outer_selected_snps_k*.tsv')))
        ranked=read_table(b/f'05_outer_snp_selection/fold_{fold:02d}_outer_ranked_snps_top50.tsv')
        target=list(selected.ID);k=len(target)
        if target!=list(ranked.ID.iloc[:k]):raise ValueError('Final M2 manifest/rank mismatch')
        shap=read_table(b/'09_shap_interpretation/OUTER_MODELS_TREESHAP_IMPORTANCE.tsv')
        actual=shap[(shap.OUTER_FOLD==fold)&(shap.TRAIT==TRAITS[0])].sort_values('SNP_RANK').SNP_ID.tolist()
        if actual!=target:raise ValueError('Actual M2 SHAP feature provenance disagrees with manifest')
        old_diag=read_table(v4/'M5_GENOMEWIDE_MAF_MATCHING_DIAGNOSTICS_V4.tsv')
        old_targets=old_diag[(old_diag.OUTER_FOLD==fold)&(old_diag.PANEL_SEED==0)].GWAS_SNP_ID.tolist()
        print(f'Fold {fold}: verified actual M2 inputs; {len(set(target)&set(old_targets))}/{k} historical M5 target overlap',flush=True)
        verification.append(dict(fold=fold,K=k,actual_M2_verified_by_SHAP=True,shared_historical_targets=len(set(target)&set(old_targets))))
        freq_path=v4/f'frequencies/fold_{fold:02d}_train.afreq'
        checkpoint=folder/'correction_checkpoint.json'
        identity=dict(frequency_sha256=digest(freq_path),target=target,software=versions(a.plink2),source_code=digest(Path(__file__)))
        existing=checkpoint.exists() and json.loads(checkpoint.read_text())==identity
        if not existing:
            print('Preparing genome-wide training MAF index',flush=True)
            af=pd.read_csv(freq_path,sep=r'\s+',usecols=['ID','ALT_FREQS'])
            matcher=MAFMatcher(af,target);del af;gc.collect()
            panels={};diags=[]
            for seed in range(20):
                match=matcher.sample(fold,seed);match['fold']=fold;match['seed']=seed;diags.append(match)
                panels[seed]=list(match.control_id)
                pd.DataFrame({'ID':panels[seed]}).to_csv(folder/f'm5_seed_{seed:02}_panel.tsv',sep='\t',index=False)
            pd.concat(diags).to_csv(folder/'matching.tsv',sep='\t',index=False)
            del matcher;gc.collect()
            needed=sorted({sid for ids in panels.values() for sid in ids})
            (folder/'extract.txt').write_text('\n'.join(needed)+'\n')
            cmd=[a.plink2,'--dog','--threads','4','--memory','2048','--bfile',str(bfile),'--extract',str(folder/'extract.txt'),'--export','A','--out',str(folder/'controls')]
            with (folder/'extraction.console.log').open('w') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
            write_json(folder/'extraction.command.json',cmd)
            raw=read_table(folder/'controls.raw').set_index('IID');mapping={c.rsplit('_',1)[0]:c for c in raw if c not in {'FID','PAT','MAT','SEX','PHENOTYPE'}}
            for seed,ids in panels.items():
                # Zero imputation is preserved from V4 control RF; target MAF is measured on nonmissing training calls.
                xt=raw.loc[train,[mapping[s] for s in ids]].fillna(0).to_numpy();xv=raw.loc[test,[mapping[s] for s in ids]].fillna(0).to_numpy()
                rf=RandomForestClassifier(n_estimators=150,max_depth=12,random_state=20261017,n_jobs=4)
                rf.fit(xt,ph.loc[train,TRAITS].to_numpy());prob=np.column_stack([v[:,1] for v in rf.predict_proba(xv)])
                pred=pd.DataFrame(prob,index=pd.Index(test,name='IID'),columns=TRAITS)
                pred.to_csv(folder/f'm5_seed_{seed:02}_predictions.tsv',sep='\t')
                joblib.dump(dict(model=rf,feature_ids=ids,imputation=0),folder/f'm5_seed_{seed:02}.joblib')
                print(f'Fold {fold} corrected M5 seed {seed+1}/20',flush=True)
            write_json(checkpoint,identity)
        all_diag.append(read_table(folder/'matching.tsv'))
        for seed in range(20):
            all_predictions[seed].append(read_table(folder/f'm5_seed_{seed:02}_predictions.tsv').set_index('IID'))
            corrected=read_table(folder/f'm5_seed_{seed:02}_panel.tsv').ID.tolist()
            old=read_table(v4/f'seed_panels/fold_{fold:02d}_m5_seed_{seed:02d}_snps.tsv').SNP_ID.tolist()
            all_changes.append(dict(fold=fold,seed=seed,K=k,shared_control_ids=len(set(old)&set(corrected)),removed=';'.join(sorted(set(old)-set(corrected))),added=';'.join(sorted(set(corrected)-set(old)))))
    new=np.stack([pd.concat(parts).loc[order].to_numpy() for parts in all_predictions])
    historical_master=read_table(v4/'master_pooled_outer_predictions_v4.tsv')
    v4ids=list(historical_master.IID);indices=pd.Index(v4ids).get_indexer(order)
    if (indices<0).any():raise ValueError('Missing historical OOF samples')
    old=np.load(v4/'seed_specific_predictions/pooled_m5_seeds_prob.npy')[:,indices,:]
    old_m4=np.load(v4/'seed_specific_predictions/pooled_m4_seeds_prob.npy')[:,indices,:]
    if not np.array_equal(historical_master.set_index('IID').loc[order,['Y_TRUE_'+t for t in TRAITS]].to_numpy(),Y):raise ValueError('Historical labels do not align')
    primary={n:master[['PROB_'+n+'_'+t for t in TRAITS]].to_numpy() for n in ['M1','M2','M3']}
    primary['FULL']=master[['PROB_FULL50_'+t for t in TRAITS]].to_numpy()
    fam=read_table(splits/'outer_fold_assignments.tsv').set_index('IID').loc[order,'family_id'].to_numpy()
    rows=[]
    for label,ps in [('historical_M5',old),('corrected_M5',new)]:
        for seed,pr in enumerate(ps):rows.append(dict(version=label,seed=seed,**metrics(Y,pr)))
    pd.DataFrame(rows).to_csv(out/'M5_seed_metrics_comparison.tsv',sep='\t',index=False)
    pd.concat(all_diag).to_csv(out/'corrected_matching_diagnostics.tsv',sep='\t',index=False)
    pd.DataFrame(all_changes).to_csv(out/'panel_identity_changes.tsv',sep='\t',index=False)
    write_json(out/'actual_M2_panel_verification.json',verification)
    np.savez_compressed(out/'corrected_predictions.npz',IID=np.asarray(order,dtype=str),Y=Y,M5=new)
    predictions={**primary,'M4':old_m4,'M5':new,'HISTORICAL_M5':old}
    report,draws=bootstrap(Y,predictions,fam,10000,20261017)
    historical_delta=draws['M2']-draws['HISTORICAL_M5']
    report['historical_M5_with_correct_AUC']=dict(observed_delta=report['models']['M2']['observed']-report['models']['HISTORICAL_M5']['observed'],ci95=np.percentile(historical_delta,[2.5,97.5]).tolist())
    write_json(out/'corrected_bootstrap_10000.json',report);np.savez_compressed(out/'bootstrap_replicates.npz',**draws)
    write_json(out/'provenance.json',dict(source=str(source),software=versions(a.plink2),primary_predictions_sha256=digest(b/'06_outer_evaluation/master_pooled_outer_predictions.tsv'),primary_models_refitted=False,gwas_rerun=False,correction='M5 exact M2 targets + nonmissing outer-training AF; tie-correct paired cluster bootstrap'))
    print('Historical correction computations complete',flush=True)
if __name__=='__main__':main()
