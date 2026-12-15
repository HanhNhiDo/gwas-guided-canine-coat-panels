"""Current repeated-study interface, separate from historical M1–M5 training."""
import argparse, hashlib, json, os, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd
ASSETS=Path(__file__).parent/'study_assets'
DESIGN=json.loads((ASSETS/'study_design.json').read_text())
TRAITS=DESIGN['traits']
PREFIXES=[f'{p}_{k}' for p in ['A','B'] for k in ['K20','K30','K40','K50','adapt_joint','adapt_macro']]
def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()
def check_bundle(folder):
    folder=Path(folder).resolve()
    required=['pooled_oof_predictions_all_repeats.tsv','selected_panel_manifest_all_repeats.tsv','adaptive_decisions_all_repeats.tsv']
    for name in required:
        if not (folder/name).is_file():raise ValueError('Missing frozen input: '+name)
    d=pd.read_csv(folder/required[0],sep='\t',dtype={'IID':str})
    if set(d['repeat'])!={1,2,3} or d.duplicated(['repeat','IID']).any():raise ValueError('Need three repeats with unique repeat/IID rows')
    reference=None;counts=[]
    for repeat,q in d.groupby('repeat'):
        if len(q)!=1924:raise ValueError('Published study requires 1,924 dogs per repeat')
        y=q[TRAITS]
        if not y.isin([0,1]).all().all() or (y.nunique()!=2).any():raise ValueError('Incomplete binary labels')
        aligned=q.set_index('IID').sort_index()
        if reference is None:reference=aligned
        elif not aligned.index.equals(reference.index) or not aligned[y.columns].equals(reference[y.columns]):raise ValueError('Repeat sample/phenotype mismatch')
        if q['family_id'].isna().any() or q.groupby('family_id')['outer_fold'].nunique().max()!=1:raise ValueError('Family crosses outer folds')
        if set(q.outer_fold)!={1,2,3,4,5}:raise ValueError('Missing outer fold')
        for prefix in PREFIXES:
            v=q[[f'prob_{prefix}_{t}' for t in TRAITS]].to_numpy(float)
            if not np.isfinite(v).all() or ((v<0)|(v>1)).any():raise ValueError('Invalid probabilities: '+prefix)
        if not np.allclose(q[[f'prob_A_K50_{t}' for t in TRAITS]],q[[f'prob_B_K50_{t}' for t in TRAITS]],rtol=0,atol=1e-12):raise ValueError('K50 consistency check failed')
        counts.append({'repeat':int(repeat),'dogs':len(q),'families':int(q.family_id.nunique())})
    for name in required[1:]:
        if pd.read_csv(folder/name,sep='\t').empty:raise ValueError('Empty manifest')
    return {'status':'PASS','scope':'Frozen-output structural validation, not independent training replication','repeat_counts':counts,'input_sha256':{n:digest(folder/n) for n in required}}
def select_configuration(frame,pipeline='B',rule='joint'):
    cols=['macro_auc']+['AUC_'+t for t in TRAITS]
    if pipeline not in ['A','B'] or rule not in ['joint','macro_only']:raise ValueError('Unknown pipeline/rule')
    keys=['inner_fold','K']+(['C'] if pipeline=='B' else [])
    if not set(keys+cols)<=set(frame):raise ValueError('Missing selection columns')
    f=frame.copy()
    if f.duplicated(keys).any() or set(f.inner_fold)!={1,2,3}:raise ValueError('Need unique rows in three inner folds')
    grid=DESIGN['sizing']['K_grid'];cs=DESIGN['prioritization']['C_grid'] if pipeline=='B' else [None]
    if set(f.K)!=set(grid):raise ValueError('Incomplete published K grid')
    for k in grid:
        for c in cs:
            q=f[(f.K==k)&((f.C==c) if c is not None else True)]
            if set(q.inner_fold)!={1,2,3} or len(q)!=3:raise ValueError('Incomplete inner configuration')
    if pipeline=='B' and set(f.C)!=set(cs):raise ValueError('Unexpected C grid')
    if not np.isfinite(f[cols]).all().all() or not f[cols].ge(0).all().all() or not f[cols].le(1).all().all():raise ValueError('Invalid inner AUC')
    f[cols]=f[cols].round(6)
    mean=f.groupby(['K','C'] if pipeline=='B' else ['K'],as_index=False)[cols].mean()
    if pipeline=='B':mean=mean.sort_values(['K','macro_auc','C'],ascending=[True,False,True],kind='stable').drop_duplicates('K')
    mean=mean.sort_values('K').reset_index(drop=True)
    macro=mean.macro_auc.max()-mean.macro_auc<=.01
    per=(mean[cols[1:]].max()-mean[cols[1:]]<=.03).all(axis=1)
    ok=macro & per if rule=='joint' else macro
    chosen=int(mean.loc[ok,'K'].min()) if ok.any() else 50
    row=mean[mean.K==chosen].iloc[0]
    return {'pipeline':pipeline,'rule':rule,'K':chosen,'C':float(row.C) if pipeline=='B' else None,'fallback':not bool(ok.any())},mean

def reproduce(bundle,out,with_figures=False):
    report=check_bundle(bundle);out=Path(out).resolve()
    if out.exists() and any(out.iterdir()):raise ValueError('Output directory must be new or empty')
    out.mkdir(parents=True,exist_ok=True);(out/'input_validation.json').write_text(json.dumps(report,indent=2))
    env=dict(os.environ,DOG_COAT_RESULTS=str(Path(bundle).resolve()),DOG_COAT_OUTPUT=str(out))
    subprocess.run([sys.executable,str(ASSETS/'build_results.py')],env=env,check=True)
    if with_figures:subprocess.run([sys.executable,str(ASSETS/'render_results.py')],env=env,check=True)
    (out/'reproduction_scope.json').write_text(json.dumps({'scope':'Frozen OOF reconstruction; no GWAS/model refitting','bootstrap_replicates':1000,'seed':20261017,'source_sha256':{p.name:digest(p) for p in ASSETS.glob('*') if p.is_file()}},indent=2))
    return out

def main(argv=None):
    p=argparse.ArgumentParser(prog='dog-coat');sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('study-plan')
    q=sub.add_parser('study-check');q.add_argument('--bundle',required=True)
    q=sub.add_parser('study-reproduce');q.add_argument('--bundle',required=True);q.add_argument('--out',required=True);q.add_argument('--figures',action='store_true')
    q=sub.add_parser('study-select');q.add_argument('--metrics',required=True);q.add_argument('--pipeline',choices=['A','B'],default='B');q.add_argument('--rule',choices=['joint','macro_only'],default='joint');q.add_argument('--out',required=True)
    a=p.parse_args(argv)
    try:
        if a.command=='study-plan':print(json.dumps(DESIGN,indent=2))
        elif a.command=='study-check':print(json.dumps(check_bundle(a.bundle),indent=2))
        elif a.command=='study-reproduce':print(reproduce(a.bundle,a.out,a.figures))
        else:
            result,curve=select_configuration(pd.read_csv(a.metrics,sep='\t'),a.pipeline,a.rule)
            out=Path(a.out)
            if out.exists() and any(out.iterdir()):raise ValueError('Output directory must be new or empty')
            out.mkdir(parents=True,exist_ok=True);(out/'selected.json').write_text(json.dumps(result,indent=2));curve.to_csv(out/'selected_C_curve.tsv',sep='\t',index=False)
    except Exception as e:p.exit(1,str(e)+'\n')
