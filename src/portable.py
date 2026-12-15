"""Portable, training-partition-only repeated nested CV for prepared canine data.

The historical source snapshot remains immutable. This implementation accepts
new cohorts and explicitly records all departures from the published defaults.
"""
import argparse
import itertools
import json
import os
import re
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

from .genetics import read_table, keep, rank_files, dosage
from .runtime import Run, digest, write_json
from .study import TRAITS, DESIGN


def defaults():
    return {
        'input': {'genotype_prefix': 'data/genotypes', 'phenotypes': 'data/phenotypes.tsv',
                  'covariates': 'data/covariates.tsv', 'families': 'data/families.tsv'},
        'phenotypes': {'target_traits': TRAITS},
        'runtime': {'output_dir': 'results/nested_cv', 'plink2': 'plink2', 'threads': 4, 'memory_mb': 4096},
        'cv': {'repeat_seeds': [20261024, 20261025, 20261026], 'outer_folds': 5, 'inner_folds': 3},
        'qc': {'maf': .01, 'mac': 20, 'geno': .05, 'pca_maf': .05, 'ld_window_kb': 500, 'ld_r2': .2},
        'pca': {'components': 10},
        'selection': {'distance_bp': 250000, 'C_grid': [.1, 1., 10.],
                      'K_grid': DESIGN['sizing']['K_grid'], 'fixed_K': [20, 30, 40, 50],
                      'macro_tolerance': .01, 'trait_tolerance': .03},
        'random_forest': {'n_estimators': 150, 'max_depth': 12, 'random_state': 20261017},
        'evaluation': {'bootstrap_replicates': 1000, 'seed': 20261017}}


def load_config(path):
    path = Path(path).resolve()
    supplied = yaml.safe_load(path.read_text(encoding='utf-8-sig'))
    c = defaults()
    if not isinstance(supplied, dict):
        raise ValueError('Configuration must be a YAML mapping')
    for section, values in supplied.items():
        if section not in c or not isinstance(values, dict) or set(values)-set(c[section]):
            raise ValueError('Unknown configuration keys: '+str(section))
        c[section].update(values)
    for key in c['input']:
        p = Path(c['input'][key]).expanduser()
        c['input'][key] = str((path.parent/p).resolve())
    c['runtime']['output_dir'] = str((path.parent/Path(c['runtime']['output_dir']).expanduser()).resolve())
    plink = c['runtime']['plink2']
    if '/' in plink or '\\' in plink:
        plink = str((path.parent/Path(plink).expanduser()).resolve())
    c['runtime']['plink2'] = shutil.which(plink) or plink
    s, cv = c['selection'], c['cv']
    for key in ['K_grid', 'fixed_K']:
        if not s[key] or any(type(k) is not int or not 1 <= k <= 50 for k in s[key]) or len(set(s[key])) != len(s[key]):
            raise ValueError(key+' must contain unique integers in [1,50]')
        s[key] = sorted(s[key])
    if 50 not in s['K_grid'] or not set(s['fixed_K']) <= set(s['K_grid']):
        raise ValueError('K_grid must include 50 and every fixed_K')
    if not s['C_grid'] or any(v <= 0 for v in s['C_grid']) or len(set(s['C_grid'])) != len(s['C_grid']):
        raise ValueError('C_grid must contain distinct positive values')
    if min(cv['outer_folds'], cv['inner_folds']) < 2 or not cv['repeat_seeds'] or len(set(cv['repeat_seeds'])) != len(cv['repeat_seeds']):
        raise ValueError('Need >=2 outer/inner folds and distinct repeat seeds')
    if c['evaluation']['bootstrap_replicates'] < 1:
        raise ValueError('bootstrap_replicates must be positive')
    if len(c['phenotypes']['target_traits']) < 2 or len(set(c['phenotypes']['target_traits'])) != len(c['phenotypes']['target_traits']):
        raise ValueError('Supply at least two distinct target traits for multi-output prediction')
    if any(not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*', t) for t in c['phenotypes']['target_traits']):
        raise ValueError('Trait names must start with a letter and contain only letters, digits and underscores')
    if min(c['selection']['macro_tolerance'], c['selection']['trait_tolerance']) < 0:
        raise ValueError('Selection tolerances must be nonnegative')
    return c


def cohort(c):
    """Explicit prepared cohort: no silent label recoding or individual exclusion."""
    prefix = c['input']['genotype_prefix']
    for ext in ['.bed', '.bim', '.fam']:
        if not Path(prefix+ext).is_file(): raise ValueError('Missing '+prefix+ext)
    fam = pd.read_csv(prefix+'.fam', sep=r'\s+', header=None, dtype=str)
    if fam[1].duplicated().any(): raise ValueError('Genotype IID must be globally unique')
    d = read_table(c['input']['phenotypes'])
    traits = c['phenotypes']['target_traits']
    if 'IID' not in d or d.IID.isna().any() or d.IID.duplicated().any(): raise ValueError('Phenotype IID must be nonmissing and unique')
    if not set(traits) <= set(d) or not d[traits].isin([0, 1]).all().all(): raise ValueError('Supply complete 0/1 target labels; prepare missing labels before running')
    if not set(d.IID) <= set(fam[1]): raise ValueError('Phenotype IDs missing from genotypes')
    fid = fam.set_index(1)[0]
    if 'FID' in d and not d.FID.equals(d.IID.map(fid).rename('FID')): raise ValueError('Phenotype FID disagrees with FAM')
    d['FID'] = d.IID.map(fid)
    for key, col in [('covariates', 'Age'), ('families', 'family_id')]:
        t = pd.read_csv(c['input'][key], sep=r'\s+', dtype={'IID':str, 'family_id':str})
        if 'IID' not in t or col not in t or t.IID.duplicated().any(): raise ValueError(key+' needs unique IID and '+col)
        if not set(d.IID) <= set(t.IID): raise ValueError('Missing cohort rows in '+key)
        d[col] = d.IID.map(t.set_index('IID')[col])
    if d.family_id.isna().any(): raise ValueError('Every dog needs an explicit family_id, including singletons')
    d['family_id'] = d.family_id.astype(str)
    d['Age'] = pd.to_numeric(d.Age, errors='raise')
    if np.isinf(d.Age).any(): raise ValueError('Age cannot be infinite')
    d[traits] = d[traits].astype(int)
    pattern = d[traits].astype(str).agg(''.join, axis=1)
    d['stratum'] = pattern.where(pattern.map(pattern.value_counts()) >= c['cv']['outer_folds'], 'rare')
    return d[['FID','IID','Age','family_id','stratum']+traits].reset_index(drop=True)


def partitions(c, d):
    rows = []
    traits = c['phenotypes']['target_traits']
    def check(a, b, label):
        if set(a.family_id) & set(b.family_id): raise ValueError('Family overlap in '+label)
        for part, q in [('train',a),('validation/test',b)]:
            if (q[traits].nunique() != 2).any(): raise ValueError(label+': '+part+' has a single-class trait; change split design or cohort explicitly')
        if a.Age.notna().sum() <= c['pca']['components']+3: raise ValueError('Too few age-complete training dogs for GWAS')
    for r, seed in enumerate(c['cv']['repeat_seeds'], 1):
        outer = StratifiedGroupKFold(c['cv']['outer_folds'], shuffle=True, random_state=seed)
        for o, (tr, te) in enumerate(outer.split(d, d.stratum, d.family_id), 1):
            a,b=d.iloc[tr],d.iloc[te]; check(a,b,f'R{r}/O{o}')
            inner=StratifiedGroupKFold(c['cv']['inner_folds'], shuffle=True, random_state=seed+100*o)
            inner_rows=[]
            for j,(it,iv) in enumerate(inner.split(a,a.stratum,a.family_id),1):
                check(a.iloc[it],a.iloc[iv],f'R{r}/O{o}/I{j}')
                inner_rows.append((j,a.iloc[it].copy(),a.iloc[iv].copy()))
            rows.append((r,o,a.copy(),b.copy(),inner_rows))
    return rows


def scan(run, out, train, valid):
    """Fit QC, PCA and association screening using training rows only."""
    c=run.c; q=c['qc']; b=c['input']['genotype_prefix']; n=c['pca']['components']
    keep(train,out/'train.keep'); keep(valid,out/'valid.keep')
    base=['--bfile',b,'--keep',out/'train.keep']
    run.command(base+['--autosome','--maf',q['maf'],'--mac',q['mac'],'--geno',q['geno'],'--write-snplist'],out/'qc')
    run.command(base+['--extract',out/'qc.snplist','--maf',q['pca_maf'],'--indep-pairwise',str(q['ld_window_kb'])+'kb',q['ld_r2']],out/'ld')
    run.command(base+['--extract',out/'ld.prune.in','--freq','--pca',n,'allele-wts'],out/'pca')
    ev=read_table(out/'pca.eigenvec'); pcs=[f'PC{i}' for i in range(1,n+1)]
    cov=ev[['FID','IID']+pcs].merge(train[['IID','Age']],on='IID',validate='one_to_one')
    cov.to_csv(out/'covariates.tsv',sep='\t',index=False,na_rep='NA')
    # Projection is an audit only; native training PCs enter the association model.
    weights=out/'pca.eigenvec.allele'; header=weights.open().readline().split()
    start=header.index('PC1')+1
    score=['--read-freq',out/'pca.afreq','--score',weights,header.index('ID')+1,header.index('A1')+1,'header-read','variance-standardize','--score-col-nums',f'{start}-{start+n-1}']
    run.command(base+score,out/'reproject')
    run.command(['--bfile',b,'--keep',out/'valid.keep']+score,out/'project')
    merged=ev.merge(read_table(out/'reproject.sscore'),on='IID')
    correlations={pc:float(np.corrcoef(merged[pc],merged[pc+'_AVG'])[0,1]) for pc in pcs}
    if any(not np.isfinite(v) or abs(v)<=.999 for v in correlations.values()): raise ValueError('Training PCA projection audit failed')
    write_json(out/'pca_audit.json',correlations)
    traits=c['phenotypes']['target_traits']
    train[['FID','IID']+traits].to_csv(out/'phenotypes.tsv',sep='\t',index=False)
    run.command(base+['--extract',out/'qc.snplist','--pheno',out/'phenotypes.tsv','--pheno-name',*traits,'--covar',out/'covariates.tsv','--covar-variance-standardize','--1','--glm','firth-fallback','hide-covar'],out/'gwas')
    panel=rank_files(out,traits,c['selection']['distance_bp'],out)
    x=dosage(run,out,b,panel.ID)
    x.loc[list(train.IID)+list(valid.IID)].to_csv(out/'dosage.tsv',sep='\t',na_rep='NA')
    write_json(out/'sample_roles.json',{'training':list(train.IID),'evaluation':list(valid.IID),'gwas_age_complete':int(train.Age.notna().sum())})


def matrices(folder, train, valid):
    x=pd.read_csv(folder/'dosage.tsv',sep='\t',dtype={'IID':str}).set_index('IID')
    a=x.loc[train.IID].to_numpy(dtype=np.float32); b=x.loc[valid.IID].to_numpy(dtype=np.float32)
    mean=np.nanmean(a,axis=0)
    if not np.isfinite(mean).all(): raise ValueError('All-missing training candidate')
    return np.where(np.isnan(a),mean,a),np.where(np.isnan(b),mean,b),mean,list(x.columns)


def ranking(x,y,cvalue,seed):
    if cvalue is None: return list(range(x.shape[1]))
    z=StandardScaler().fit_transform(x)
    coefs=[]
    for t in range(y.shape[1]):
        model=LogisticRegression(penalty='elasticnet',solver='saga',l1_ratio=.5,C=cvalue,max_iter=5000,tol=1e-4,random_state=seed)
        model.fit(z,y[:,t]); coefs.append(model.coef_[0])
    score=np.abs(coefs).mean(axis=0)
    return sorted(range(x.shape[1]),key=lambda i:(-score[i],i))


def fit_predict(c,x,y,v,rank,k):
    selected=sorted(rank[:k])
    model=RandomForestClassifier(**c['random_forest'],n_jobs=c['runtime']['threads'])
    model.fit(x[:,selected],y)
    # Sum tree probabilities in a fixed order; parallel summation can perturb
    # ties by machine epsilon and change rank-based metrics on tied scores.
    model.n_jobs=1
    raw=model.predict_proba(v[:,selected])
    if y.shape[1]==1: raw=[raw]; classes=[model.classes_]
    else: classes=model.classes_
    p=np.column_stack([pr[:,list(cl).index(1)] for pr,cl in zip(raw,classes)])
    return model,p,selected


def measures(y,p):
    auc=np.array([roc_auc_score(y[:,j],p[:,j]) if len(np.unique(y[:,j]))==2 else np.nan for j in range(y.shape[1])])
    ap=np.array([average_precision_score(y[:,j],p[:,j]) if len(np.unique(y[:,j]))==2 else np.nan for j in range(y.shape[1])])
    return {'auc':auc,'ap':ap,'f1':f1_score(y,p>=.5,average=None,zero_division=0),'brier':np.mean((y-p)**2,axis=0)}


def choose(frame,c,pipeline):
    traits=c['phenotypes']['target_traits']; cols=['macro_auc']+['AUC_'+t for t in traits]
    keys=['K','C'] if pipeline=='B' else ['K']
    means=frame.groupby(keys,as_index=False)[cols].mean()
    if pipeline=='B': means=means.sort_values(['K','macro_auc','C'],ascending=[True,False,True],kind='stable').drop_duplicates('K')
    s=c['selection']; macro=means.macro_auc.max()-means.macro_auc<=s['macro_tolerance']
    per=(means[cols[1:]].max()-means[cols[1:]]<=s['trait_tolerance']).all(axis=1)
    choices=[]
    for label,mask in [('adapt_joint',macro&per),('adapt_macro',macro)]:
        k=int(means.loc[mask,'K'].min()) if mask.any() else 50
        choices.append((label,k,not bool(mask.any())))
    choices += [(f'K{k}',k,False) for k in s['fixed_K']]
    return [{'pipeline':pipeline,'configuration':label,'K':k,'C':float(means.loc[means.K==k,'C'].iloc[0]) if pipeline=='B' else None,'fallback':fallback} for label,k,fallback in choices]


def inner_fit(run,out,folder,train,valid):
    c=run.c; traits=c['phenotypes']['target_traits']; x,v,_,_=matrices(folder,train,valid)
    y=train[traits].to_numpy(); truth=valid[traits].to_numpy(); rows=[]
    for pipeline,cs in [('A',[None]),('B',c['selection']['C_grid'])]:
        for cv in cs:
            rank=ranking(x,y,cv,c['random_forest']['random_state'])
            for k in c['selection']['K_grid']:
                _,p,_=fit_predict(c,x,y,v,rank,k); a=measures(truth,p)['auc']
                rows.append(dict(pipeline=pipeline,C=cv,K=k,macro_auc=round(float(a.mean()),6),**{f'AUC_{t}':round(float(z),6) for t,z in zip(traits,a)}))
    pd.DataFrame(rows).to_csv(out/'inner_metrics.tsv',sep='\t',index=False)


def outer_fit(run,out,folder,train,valid,inner,r,o):
    c=run.c; traits=c['phenotypes']['target_traits']; x,v,mean,ids=matrices(folder,train,valid)
    y=train[traits].to_numpy(); choices=sum([choose(inner[inner.pipeline==p],c,p) for p in ['A','B']],[])
    pred=valid[['IID','family_id']+traits].copy(); pred['repeat']=r; pred['outer_fold']=o
    panels=[]; cache={}
    raw_header=read_table(folder/'dosage.raw').columns
    allele={sid:next(col[len(sid)+1:] for col in raw_header if col.startswith(sid+'_')) for sid in ids}
    for choice in choices:
        name=choice['pipeline']+'_'+choice['configuration']; cv=choice['C']; k=choice['K']
        if cv not in cache: cache[cv]=ranking(x,y,cv,c['random_forest']['random_state'])
        model,p,idx=fit_predict(c,x,y,v,cache[cv],k)
        for j,t in enumerate(traits): pred[f'prob_{name}_{t}']=p[:,j]
        selected=[ids[i] for i in idx]
        joblib.dump({'model':model,'traits':traits,'snps':selected,'counted_alleles':[allele[s] for s in selected],'imputation_mean':mean[idx],'scope':'outer-training model; not a final full-cohort deployment model'},out/(name+'.joblib'))
        panels.extend({'repeat':r,'outer_fold':o,'configuration':name,'snp_id':s} for s in selected)
        choice.update(repeat=r,outer_fold=o)
    pred.to_csv(out/'oof.tsv',sep='\t',index=False)
    pd.DataFrame(panels).to_csv(out/'panels.tsv',sep='\t',index=False)
    pd.DataFrame(choices).to_csv(out/'decisions.tsv',sep='\t',index=False)


def evaluate(c,out,folders):
    pred=pd.concat([pd.read_csv(f/'oof.tsv',sep='\t',dtype={'IID':str,'family_id':str}) for f in folders],ignore_index=True)
    panels=pd.concat([pd.read_csv(f/'panels.tsv',sep='\t') for f in folders],ignore_index=True)
    decisions=pd.concat([pd.read_csv(f/'decisions.tsv',sep='\t') for f in folders],ignore_index=True)
    for name,d in [('oof_predictions',pred),('selected_panels',panels),('decisions',decisions)]: d.to_csv(out/(name+'.tsv'),sep='\t',index=False)
    traits=c['phenotypes']['target_traits']; metrics=[]; intervals=[]; stability=[]
    configs=sorted(panels.configuration.unique()); rng=np.random.default_rng(c['evaluation']['seed'])
    for r,d in pred.groupby('repeat'):
        if d.IID.duplicated().any() or d.groupby('family_id').outer_fold.nunique().max()!=1: raise ValueError('Invalid OOF sample/family assignment')
        y=d[traits].to_numpy(); probs={v:d[[f'prob_{v}_{t}' for t in traits]].to_numpy() for v in configs}
        for v,p in probs.items():
            for m,values in measures(y,p).items():
                for t,z in zip(traits,values): metrics.append(dict(repeat=r,configuration=v,trait=t,metric=m,value=z))
                metrics.append(dict(repeat=r,configuration=v,trait='macro',metric=m,value=values.mean()))
        groups=[np.flatnonzero(d.family_id.to_numpy()==g) for g in d.family_id.unique()]
        differences={}; labels=sorted({v[2:] for v in configs})
        for _ in range(c['evaluation']['bootstrap_replicates']):
            ix=np.concatenate([groups[j] for j in rng.integers(len(groups),size=len(groups))])
            for label in labels:
                a=measures(y[ix],probs['A_'+label][ix]); b=measures(y[ix],probs['B_'+label][ix])
                for m in a:
                    diff=b[m]-a[m]
                    for t,z in zip(traits,diff): differences.setdefault((label,m,t),[]).append(z)
                    differences.setdefault((label,m,'macro'),[]).append(diff.mean())
        for (label,m,t),values in differences.items():
            values=np.array(values); values=values[np.isfinite(values)]
            lo,hi=np.quantile(values,[.025,.975]) if len(values) else (np.nan,np.nan)
            intervals.append(dict(repeat=r,configuration=label,metric=m,trait=t,contrast='B-A',lower=lo,upper=hi,valid_bootstraps=len(values)))
        for v in configs:
            q=panels[(panels.repeat==r)&(panels.configuration==v)]
            sets={f:set(g.snp_id) for f,g in q.groupby('outer_fold')}
            for a,b in itertools.combinations(sets,2): stability.append(dict(repeat=r,configuration=v,fold_a=a,fold_b=b,jaccard=len(sets[a]&sets[b])/len(sets[a]|sets[b])))
    pd.DataFrame(metrics).to_csv(out/'metrics.tsv',sep='\t',index=False)
    pd.DataFrame(intervals).to_csv(out/'paired_family_bootstrap.tsv',sep='\t',index=False)
    pd.DataFrame(stability).to_csv(out/'stability.tsv',sep='\t',index=False)
    panels.groupby(['configuration','snp_id']).size().rename('selection_count').reset_index().to_csv(out/'recurrence.tsv',sep='\t',index=False)
    write_json(out/'evaluation_notes.json',{'bootstrap':'Paired family resampling within each repeat, conditional on fitted OOF predictions; pointwise percentile 95% intervals; no refitting. Undefined class-specific AUC/AP draws are excluded and counted. Repeats are dependent and are not pooled as independent cohorts.','brier':'Lower is better; B-A negative favours B.','interpretation':'Predictive recurrence is not evidence of biological causality. SHAP is separate and optional.'})


def execute(c,resume=False):
    d=cohort(c); splits=partitions(c,d); root=Path(c['runtime']['output_dir'])
    if root.exists() and any(root.iterdir()) and not resume: raise ValueError('Output is not empty: use --resume or a new directory')
    run=Run(c,resume=resume)
    inputs=[Path(c['input']['genotype_prefix']+ext) for ext in ['.bed','.bim','.fam']]+[Path(c['input'][k]) for k in ['phenotypes','covariates','families']]
    with run.lock():
        def prepare(out):
            d.to_csv(out/'cohort.tsv',sep='\t',index=False,na_rep='NA'); write_json(out/'resolved_config.json',c)
            records=[]
            for r,o,tr,te,inner in splits:
                for role,q in [('train',tr),('test',te)]: records.extend(dict(repeat=r,outer_fold=o,inner_fold=0,role=role,IID=i) for i in q.IID)
                for j,it,iv in inner:
                    for role,q in [('train',it),('validation',iv)]: records.extend(dict(repeat=r,outer_fold=o,inner_fold=j,role=role,IID=i) for i in q.IID)
            pd.DataFrame(records).to_csv(out/'splits.tsv',sep='\t',index=False)
        run.stage('inputs',prepare,inputs=inputs); outputs=[]; deps=[]
        for r,o,tr,te,inner in splits:
            frames=[]; fitnames=[]
            for j,it,iv in inner:
                name=f'r{r:02}_o{o:02}_i{j:02}'
                folder=run.stage(name+'_scan',lambda out:scan(run,out,it,iv),dependencies=['inputs'])
                fit=run.stage(name+'_fit',lambda out:inner_fit(run,out,folder,it,iv),dependencies=[name+'_scan'])
                frames.append(pd.read_csv(fit/'inner_metrics.tsv',sep='\t').assign(inner_fold=j)); fitnames.append(name+'_fit')
            name=f'r{r:02}_o{o:02}'
            folder=run.stage(name+'_scan',lambda out:scan(run,out,tr,te),dependencies=['inputs'])
            outputs.append(run.stage(name+'_fit',lambda out:outer_fit(run,out,folder,tr,te,pd.concat(frames),r,o),dependencies=[name+'_scan']+fitnames))
            deps.append(name+'_fit')
        run.stage('evaluation',lambda out:evaluate(c,out,outputs),dependencies=deps)
    print('COMPLETE: '+str(root/'evaluation'),flush=True)


def main(argv):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    init=sub.add_parser('study-init'); init.add_argument('--output',required=True)
    ex=sub.add_parser('study-example'); ex.add_argument('--output',required=True); ex.add_argument('--plink2',default='plink2')
    for name in ['study-run','study-validate']:
        a=sub.add_parser(name); a.add_argument('--config',required=True)
        if name=='study-run': a.add_argument('--resume',action='store_true')
    a=p.parse_args(argv)
    if a.command=='study-init':
        out=Path(a.output)
        if out.exists(): raise ValueError('Refusing to overwrite configuration')
        out.parent.mkdir(parents=True,exist_ok=True); out.write_text(yaml.safe_dump(defaults(),sort_keys=False)); return
    if a.command=='study-example':
        from .example_data import generate
        out=Path(a.output).resolve()
        if out.exists() and any(out.iterdir()): raise ValueError('Example directory must be empty')
        generate(out/'data')
        d=read_table(out/'data/phenotypes.tsv'); family=list(d.IID)
        for i in range(0,8,2): family[i+1]=family[i]
        pd.DataFrame({'IID':d.IID,'family_id':family}).to_csv(out/'data/families.tsv',sep='\t',index=False)
        c=defaults(); c['runtime'].update(plink2=a.plink2,threads=2)
        c['cv'].update(repeat_seeds=[20261024],outer_folds=2,inner_folds=2)
        c['pca']['components']=3; c['selection'].update(C_grid=[.1,1.],K_grid=[5,20,50],fixed_K=[20,50])
        c['random_forest'].update(n_estimators=12,max_depth=4); c['evaluation']['bootstrap_replicates']=20
        (out/'pipeline.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
        (out/'README.txt').write_text('SYNTHETIC SOFTWARE TEST ONLY. Reduced folds/grid/trees/bootstrap are not manuscript settings or biological evidence.\n')
        return
    c=load_config(a.config)
    if a.command=='study-validate':
        d=cohort(c); s=partitions(c,d)
        print(json.dumps({'dogs':len(d),'families':int(d.family_id.nunique()),'outer_evaluations':len(s),'status':'Input and split validation passed; PLINK runs during study-run'},indent=2))
    else: execute(c,a.resume)
