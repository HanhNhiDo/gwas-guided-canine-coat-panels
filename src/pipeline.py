"""Single-command new-data workflow. All scientific inputs come from YAML."""
from pathlib import Path
import argparse,json,shutil,sys
import numpy as np
import pandas as pd
import yaml
from .runtime import Run,write_json,versions
from .genetics import qc,pca,gwas,rank_files,dosage,keep,read_table
from .splits import partition
from .selection import choose_k,match_maf,MAFMatcher
from .models import fit
from .statistics import metrics,bootstrap
from .interpretation import explain,annotate,figures

def load_config(path, overrides=None):
    path=Path(path).resolve(); c=yaml.safe_load(path.read_text())
    from .configuration import apply_overrides,check_values
    c=apply_overrides(c,overrides);check_values(c)
    for section,key in [('input','genotype_prefix'),('input','phenotype_file'),('input','covariate_file'),('reference','annotation_file'),('reference','assembly_report'),('runtime','output_dir')]:
        x=Path(c[section][key]); c[section][key]=str((path.parent/x).resolve() if not x.is_absolute() else x)
    tool=c['runtime']['plink2']
    if '/' in tool or '\\' in tool:
        x=Path(tool); c['runtime']['plink2']=str((path.parent/x).resolve() if not x.is_absolute() else x)
    if c['reference']['genome_build']!='CanFam4':raise ValueError('Only declared CanFam4-compatible data are supported; no implicit liftover')
    if c['reference']['annotation_build']!='CanFam4':raise ValueError('Annotation build mismatch')
    if c['validation']['outer_folds']<2 or c['validation']['inner_folds']<2:raise ValueError('CV needs at least 2 folds')
    if c['pca']['components']<1:raise ValueError('PC count must be positive')
    expected_covariates=['Age']+[f'PC{i}' for i in range(1,c['pca']['components']+1)]
    if c.get('gwas',{}).get('covariates',expected_covariates)!=expected_covariates:raise ValueError('GWAS covariates must be Age and the configured training PCs')
    if float(c.get('gwas',{}).get('significance_threshold',5e-8))!=5e-8:raise ValueError('This method uses the preserved 5e-8 significance label threshold')
    if c['controls'].get('sampling_method','genomewide_v4_corrected')!='genomewide_v4_corrected':raise ValueError('Unsupported control sampling method')
    if c['bootstrap'].get('confidence_level',.95)!=.95:raise ValueError('This validated method reports 95% bootstrap intervals')
    if c['bootstrap']['replicates']<1 or c['controls']['number_of_seeds']<1:raise ValueError('Replicate/seed count must be positive')
    if sorted(set(c['feature_selection']['k_grid']))!=c['feature_selection']['k_grid'] or min(c['feature_selection']['k_grid'])<1 or max(c['feature_selection']['k_grid'])>50:raise ValueError('K grid must be unique increasing integers in 1..50')
    for k in ['sample_missingness','variant_missingness','maf','pca_maf']:
        if not 0<=c['qc'][k]<=.5:raise ValueError('Invalid QC threshold '+k)
    return c

def validate(c):
    traits=c['phenotypes']['target_traits']
    if len(traits)<2 or len(set(traits))!=len(traits):raise ValueError('Unique multiple binary traits required')
    files=[Path(c['input']['genotype_prefix']+s) for s in ['.bed','.bim','.fam']]+[Path(c['input'][k]) for k in ['phenotype_file','covariate_file']]+[Path(c['reference'][k]) for k in ['annotation_file','assembly_report']]
    for f in files:
        if not f.is_file():raise ValueError('Missing input: '+str(f))
    fam=pd.read_csv(files[2],sep=r'\s+',header=None,dtype=str)
    if fam.shape[1]!=6 or fam[1].duplicated().any():raise ValueError('Invalid FAM or duplicate IID')
    ph=pd.read_csv(c['input']['phenotype_file'],sep='\t',dtype={'IID':str,'FID':str})
    cov=pd.read_csv(c['input']['covariate_file'],sep='\t',dtype={'IID':str})
    if ph.IID.duplicated().any() or cov.IID.duplicated().any():raise ValueError('Duplicate phenotype/covariate IID')
    if ph.IID.isna().any() or not set(ph.IID)<=set(fam[1]):raise ValueError('Missing or unmatched phenotype IDs')
    if not set(ph.IID)<=set(cov.IID):raise ValueError('Missing covariate rows (use explicit NA Age for GWAS-only exclusion)')
    if 'model_eligible' not in ph: ph['model_eligible']=1
    if not ph.model_eligible.isin([0,1]).all():raise ValueError('model_eligible must be explicit 0/1')
    eligible=ph.model_eligible==1
    if not ph.loc[eligible,traits].isin([0,1]).all().all():raise ValueError('Eligible phenotypes must be complete binary 0/1; missing is never negative')
    fid=dict(zip(fam[1],fam[0]))
    if 'FID' in ph and not (ph.FID==ph.IID.map(fid)).all():raise ValueError('FID mismatch')
    ph['FID']=ph.IID.map(fid)
    ph=ph[['FID','IID']+traits+['model_eligible']]
    age=pd.to_numeric(cov.Age,errors='raise'); ages=pd.Series(age.to_numpy(),index=cov.IID)
    if np.isinf(age).any() or (age.dropna()<0).any():raise ValueError('Invalid age')
    counts=ph.loc[ph.model_eligible==1,traits].sum()
    if ((counts<c['validation']['outer_folds'])|((int(ph.model_eligible.sum())-counts)<c['validation']['outer_folds'])).any():raise ValueError('Insufficient class counts for outer CV')
    ids=set(); nvar=0
    for chunk in pd.read_csv(files[1],sep=r'\s+',header=None,chunksize=100000,dtype={0:str,1:str}):
        if chunk.shape[1]!=6:raise ValueError('Invalid BIM')
        if chunk[1].duplicated().any() or ids.intersection(chunk[1]):raise ValueError('Duplicate variant IDs')
        ids.update(chunk[1]); nvar+=len(chunk)
        chrom=chunk[0].str.replace('chr','',regex=False)
        if not chrom.isin([str(i) for i in range(1,39)]).all():raise ValueError('Initial release requires canine autosomes 1..38')
        if (chunk[3]<=0).any():raise ValueError('Invalid genome coordinates')
    with files[0].open('rb') as f:
        if f.read(3)!=b'\x6c\x1b\x01':raise ValueError('BED must be SNP-major')
    if files[0].stat().st_size!=3+((len(fam)+3)//4)*nvar:raise ValueError('BED/BIM/FAM dimensions disagree')
    software=versions(c['runtime']['plink2'])
    parent=Path(c['runtime']['output_dir']);parent.mkdir(parents=True,exist_ok=True)
    free=shutil.disk_usage(parent).free
    if free<c['runtime']['min_free_gb']*1024**3:raise ValueError('Insufficient configured free disk space')
    report=dict(status='PASS',samples=len(ph),genotype_samples=len(fam),variants=nvar,positive_counts=counts.to_dict(),missing_age=int(ages.reindex(ph.IID).isna().sum()),software=software,genome_build_declaration='User-declared CanFam4; BED does not encode assembly identity')
    write_json(parent/'input_validation.json',report)
    return ph,ages,files

def execute(c,mode='full',resume=False,until=None):
    ph,ages,inputs=validate(c); run=Run(c,mode,resume,until=until); traits=c['phenotypes']['target_traits']
    with run.lock():
        q=run.stage('qc',lambda out:qc(run,out,ph),inputs=inputs[:5])
        ph=pd.read_csv(q/'phenotypes.tsv',sep='\t',dtype={'FID':str,'IID':str}); y=ph.set_index('IID')[traits]
        ph[traits]=ph[traits].astype(int); y=ph.set_index('IID')[traits]
        bfile=q/'genotypes';pruned=q/'pruned'
        rel=run.stage('relatedness',lambda out:run.command(['--bfile',pruned,'--make-king-table'],out/'king'),['qc'])
        kin=read_table(rel/'king.kin0');kin['IID1']=kin.IID1.astype(str);kin['IID2']=kin.IID2.astype(str)
        val=c['validation']; seed=c['random_forest']['random_state']
        def split_action(out):
            outer=partition(ph,kin,traits,val['outer_folds'],seed,val['kinship_threshold'],min_test_class_count=val.get('minimum_outer_class_count',10))
            outer.to_csv(out/'outer.tsv',sep='\t',index=False)
            for o in range(1,val['outer_folds']+1):
                tr=ph[ph.IID.isin(outer.loc[outer.fold!=o,'IID'])].reset_index(drop=True)
                inn=partition(tr,kin,traits,val['inner_folds'],seed+o,val['kinship_threshold'],'OTHER')
                inn.to_csv(out/f'inner_{o}.tsv',sep='\t',index=False)
        splits=run.stage('splits',split_action,['qc','relatedness'])
        outer=pd.read_csv(splits/'outer.tsv',sep='\t',dtype={'IID':str,'FID':str})
        primary={n:[] for n in ['M1','M2','M3','FULL']};controls={n:[[] for _ in range(c['controls']['number_of_seeds'])] for n in ['M4','M5']}
        all_curves=[];all_panels=[];all_shap=[];fold_metrics=[];outer_names=[];control_names=[]
        for o in range(1,val['outer_folds']+1):
            train=outer[outer.fold!=o];test=outer[outer.fold==o]
            inn=pd.read_csv(splits/f'inner_{o}.tsv',sep='\t',dtype={'IID':str,'FID':str})
            inner_metrics=[];inner_names=[]
            for i in range(1,val['inner_folds']+1):
                it=inn[inn.fold!=i];iv=inn[inn.fold==i]; tag=f'o{o}_i{i}'
                pn='pca_'+tag;gn='gwas_'+tag;mn='inner_'+tag
                pc=run.stage(pn,lambda out:pca(run,out,pruned,it,iv,ages),['qc','splits'])
                gw=run.stage(gn,lambda out:gwas(run,out,bfile,it,q/'phenotypes.tsv',pc/'train.tsv'),['qc',pn])
                def inner_action(out):
                    panel=rank_files(gw,traits,c['feature_selection']['distance_kb']*1000,out)
                    x=dosage(run,out,bfile,panel.ID)
                    rows=[]
                    for k in c['feature_selection']['k_grid']:
                        _,_,_,m=fit(run,x.iloc[:,:k],it,iv,y,out,f'K{k}')
                        row=dict(K=k,macro_auc=m['macro_auc'],macro_f1=m['macro_f1'],weighted_f1=m['weighted_f1'])
                        row.update({'AUC_'+t:m['per_trait_auc'][j] for j,t in enumerate(traits)});rows.append(row)
                    pd.DataFrame(rows).to_csv(out/'metrics.tsv',sep='\t',index=False)
                inner=run.stage(mn,inner_action,[gn,'qc','splits']);inner_names.append(mn)
                inner_metrics.append(pd.read_csv(inner/'metrics.tsv',sep='\t'))
            def k_action(out):
                k,fallback,curve=choose_k(pd.concat(inner_metrics),traits,c['feature_selection']['macro_auc_tolerance'],c['feature_selection']['per_trait_auc_tolerance'])
                write_json(out/'selected.json',dict(K=k,fallback=fallback));curve.to_csv(out/'curve.tsv',sep='\t',index=False)
            kn=f'k_selection_{o}';kd=run.stage(kn,k_action,inner_names)
            k=json.loads((kd/'selected.json').read_text())['K']
            curve=pd.read_csv(kd/'curve.tsv',sep='\t');curve['outer_fold']=o;all_curves.append(curve)
            pn=f'pca_o{o}';gn=f'gwas_o{o}';mn=f'outer_{o}'
            pc=run.stage(pn,lambda out:pca(run,out,pruned,train,test,ages),['qc','splits'])
            gw=run.stage(gn,lambda out:gwas(run,out,bfile,train,q/'phenotypes.tsv',pc/'train.tsv'),['qc',pn])
            def outer_action(out):
                panel=rank_files(gw,traits,c['feature_selection']['distance_kb']*1000,out)
                panel.iloc[:k].to_csv(out/'selected_panel.tsv',sep='\t',index=False)
                x=dosage(run,out,bfile,panel.ID)
                pcs=pd.concat([read_table(pc/'train.tsv'),read_table(pc/'test.tsv')]).set_index('IID')[[f'PC{i}' for i in range(1,c['pca']['components']+1)]]
                features={'M1':pcs,'M2':x.iloc[:,:k],'M3':pd.concat([x.iloc[:,:k],pcs],axis=1),'FULL':x}
                rows=[]
                for name,xx in features.items():
                    model,probs,xt,m=fit(run,xx,train,test,y,out,name)
                    rows.append(dict(model=name,**m))
                    if name=='M2':explain(model,xt,list(xx.columns),traits,out)
                write_json(out/'metrics.json',rows)
            od=run.stage(mn,outer_action,[gn,pn,kn,'qc']);outer_names.append(mn)
            for name in primary:primary[name].append(read_table(od/(name+'_predictions.tsv')).set_index('IID'))
            for m in json.loads((od/'metrics.json').read_text()):fold_metrics.append(dict(outer_fold=o,**m))
            panel=pd.read_csv(od/'selected_panel.tsv',sep='\t');panel['outer_fold']=o;all_panels.append(panel)
            sh=pd.read_csv(od/'shap.tsv',sep='\t');sh['outer_fold']=o;all_shap.append(sh)
            cn=f'controls_{o}'
            def control_action(out):
                keep(train,out/'train.keep');run.command(['--bfile',bfile,'--keep',out/'train.keep','--freq'],out/'training')
                af=pd.read_csv(out/'training.afreq',sep=r'\s+',usecols=['ID','ALT_FREQS'])
                ids=pd.read_csv(str(bfile)+'.bim',sep=r'\s+',header=None,usecols=[1])[1].to_numpy()
                manifests={}; diagnostics=[]
                matcher=MAFMatcher(af,list(panel.ID))
                for s in range(c['controls']['number_of_seeds']):
                    manifests['M4',s]=list(np.random.RandomState(o*1000+s+42).choice(ids,k,replace=False))
                    match=matcher.sample(o,s);match['seed']=s;diagnostics.append(match)
                    manifests['M5',s]=list(match.control_id)
                pd.concat(diagnostics).to_csv(out/'matching.tsv',sep='\t',index=False)
                allids=sorted({sid for arr in manifests.values() for sid in arr});x=dosage(run,out,bfile,allids)
                for (name,s),ids_selected in manifests.items():
                    pd.DataFrame({'ID':ids_selected}).to_csv(out/f'{name}_{s}_panel.tsv',sep='\t',index=False)
                    fit(run,x[ids_selected],train,test,y,out,f'{name}_{s}',zero_imputation=True)
            cd=run.stage(cn,control_action,[mn,'qc','splits']);control_names.append(cn)
            for name in controls:
                for s in range(c['controls']['number_of_seeds']):controls[name][s].append(read_table(cd/f'{name}_{s}_predictions.tsv').set_index('IID'))
        eval_names=outer_names+control_names
        def evaluation_action(out):
            arrays={name:pd.concat(parts).loc[ph.IID].to_numpy() for name,parts in primary.items()}
            arrays.update({name:np.stack([pd.concat(parts).loc[ph.IID].to_numpy() for parts in seeds]) for name,seeds in controls.items()})
            np.savez_compressed(out/'predictions.npz',IID=ph.IID.to_numpy(dtype=str),Y=y.loc[ph.IID].to_numpy(),families=outer.set_index('IID').loc[ph.IID,'family_id'].to_numpy(),**arrays)
            rows=[]
            for name,ps in arrays.items():
                for s,pr in enumerate(ps[None] if ps.ndim==2 else ps):rows.append(dict(model=name,seed=s,**metrics(y.loc[ph.IID].to_numpy(),pr)))
            write_json(out/'metrics.json',rows)
            pd.DataFrame(rows).drop(columns='per_trait_auc').to_csv(out/'metrics.tsv',sep='\t',index=False)
            pd.DataFrame(fold_metrics).to_csv(out/'fold_metrics.tsv',sep='\t',index=False)
            pd.concat(all_curves).to_csv(out/'curves.tsv',sep='\t',index=False)
            pd.concat(all_panels).to_csv(out/'panels.tsv',sep='\t',index=False)
            pd.concat(all_shap).to_csv(out/'shap.tsv',sep='\t',index=False)
        ev=run.stage('evaluation',evaluation_action,eval_names)
        def boot_action(out):
            with np.load(ev/'predictions.npz') as d:
                result,draws=bootstrap(d['Y'],{n:d[n] for n in ['M1','M2','M3','FULL','M4','M5']},d['families'],c['bootstrap']['replicates'],seed)
            write_json(out/'bootstrap.json',result);np.savez_compressed(out/'replicates.npz',**draws)
        boot=run.stage('bootstrap',boot_action,['evaluation'])
        ann=run.stage('annotation',lambda out:annotate(pd.read_csv(ev/'panels.tsv',sep='\t'),c['reference']['annotation_file'],c['reference']['assembly_report'],out),['evaluation'],inputs[-2:])
        run.stage('figures',lambda out:figures(pd.read_csv(ev/'metrics.tsv',sep='\t'),pd.read_csv(ev/'curves.tsv',sep='\t'),pd.read_csv(ev/'shap.tsv',sep='\t'),out),['evaluation','bootstrap','annotation'])
        write_json(run.root/'result_summary.json',dict(status='COMPLETED',dataset_samples=len(ph),software=run.versions,method='Corrected reusable method; historical PCA equivalence UNRESOLVED',stages=run.manifests,bootstrap=json.loads((boot/'bootstrap.json').read_text())))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--legacy',action='store_true',help='Explicit opt-in to the historical M1–M5 workflow');ap.add_argument('--config',required=True);ap.add_argument('--check-inputs',action='store_true');ap.add_argument('--dry-run',action='store_true');ap.add_argument('--resume',action='store_true');ap.add_argument('--mode',choices=['full','cache','figures'],default='full');a=ap.parse_args()
    if not a.legacy: ap.error("Historical workflow: add --legacy explicitly; current study uses python -m src.cli study-plan/study-reproduce")
    try:
        c=load_config(a.config)
        if a.check_inputs or a.dry_run:
            ph,_,_=validate(c)
            print(json.dumps(dict(status='INPUTS_VALID',samples=len(ph),plan=['QC','KING','family splits','training PCA','inner GWAS and sizing','outer GWAS and RF','genome-wide controls','paired bootstrap','TreeSHAP','CanFam4 annotation','figures']),indent=2));return
        execute(c,a.mode,a.resume or c['runtime'].get('resume',False))
    except Exception as e:
        print('FAILED: '+str(e),file=sys.stderr);raise
if __name__=='__main__':main()
