"""Public terminal interface. Scientific functions remain shared with the pipeline."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import sys
import yaml
from .configuration import ALIASES

VERSION='0.3.0'

def stage_plan(c):
    stages=['qc','relatedness','splits']
    for o in range(1,c['validation']['outer_folds']+1):
        for i in range(1,c['validation']['inner_folds']+1):
            stages += [f'pca_o{o}_i{i}',f'gwas_o{o}_i{i}',f'inner_o{o}_i{i}']
        stages += [f'k_selection_{o}',f'pca_o{o}',f'gwas_o{o}',f'outer_{o}',f'controls_{o}']
    return stages+['evaluation','bootstrap','annotation','figures']

def common(p):
    p.add_argument('--config',required=True,help='YAML configuration. Relative paths resolve against this file.')
    p.add_argument('--set',dest='overrides',action='append',default=[],metavar='SECTION.KEY=VALUE',help='Repeatable typed YAML override; unknown keys fail. Applied after named options.')
    for name in ALIASES:
        kw={'help':'Override '+ALIASES[name]}
        if name in ['threads','memory_mb','rf_jobs']: kw['type']=int
        if name=='traits': kw['nargs']='+'
        p.add_argument('--'+name.replace('_','-'),**kw)

def configuration(a):
    from .pipeline import load_config
    changes=[]
    for option,key in ALIASES.items():
        value=getattr(a,option,None)
        if value is not None:
            changes.append(key+'='+json.dumps(value))
    return load_config(a.config,changes+a.overrides)

def parser():
    p=argparse.ArgumentParser(prog='dog-coat',description='Portable training: study-init, study-example, study-validate, study-run. Frozen outputs: study-plan, study-check, study-select, study-reproduce. Use COMMAND --help. Historical commands below require --legacy.')
    p.add_argument('--version',action='version',version='%(prog)s '+VERSION)
    p.add_argument('--debug',action='store_true',help='Show traceback on failure (place before command).')
    sub=p.add_subparsers(dest='command',required=True)
    init=sub.add_parser('init',help='Write a research-default configuration; no data download.')
    init.add_argument('--output',required=True); init.add_argument('--force',action='store_true')
    ex=sub.add_parser('example',help='Generate independent synthetic data and a reduced-workload config.')
    ex.add_argument('--output',required=True,help='New or empty directory; never replaces existing content.')
    for name,description in {
        'config':'Print the effective, validated configuration without running analysis.',
        'doctor':'Check dependency and PLINK versions without loading the dataset.',
        'validate':'Validate dataset formats, sample alignment, software and free disk space.',
        'plan':'List the execution stages without reading genotype data or launching PLINK.',
        'stages':'Alias of plan.',
        'run':'Execute the full pipeline, or stop after a named stage.',
        'resume':'Resume using content-validated checkpoints.',
        'cache':'Reuse computational caches; build missing downstream summaries only.',
        'figures':'Regenerate pipeline figures from validated checkpoints.',
        'status':'Inspect checkpoint files; optionally verify their output hashes.',
    }.items():
        q=sub.add_parser(name,help=description); common(q)
        if name in ['run','resume','cache']: q.add_argument('--until',help='Stop successfully after this exact stage; prerequisites run first.')
        if name=='run': q.add_argument('--resume',action='store_true',help='Reuse matching checkpoints.')
        if name=='config': q.add_argument('--format',choices=['yaml','json'],default='yaml')
        if name=='status': q.add_argument('--verify',action='store_true',help='Read/hash every checkpoint output; may take time.')
    for name,description in [('evaluate','Compute metrics from saved predictions, without training.'),('bootstrap','Run paired family-clustered bootstrap from saved predictions.')]:
        q=sub.add_parser(name,help=description)
        q.add_argument('--predictions',required=True,help='NPZ: Y, optional IID, model arrays; bootstrap also requires families.')
        q.add_argument('--models',nargs='+',help='Subset of saved model array keys; default all model arrays.')
        q.add_argument('--out',required=True,help='New or empty output directory.')
        if name=='bootstrap':
            q.add_argument('--replicates',type=int,default=10000)
            q.add_argument('--seed',type=int,default=20261017)
    q=sub.add_parser('select-k',help='Apply the progressive K rule to saved inner-fold metric tables.')
    q.add_argument('--metrics',action='append',required=True,help='Repeat once per inner fold (same K grid).')
    q.add_argument('--traits',nargs='+',required=True);q.add_argument('--macro-tolerance',type=float,default=.01)
    q.add_argument('--trait-tolerance',type=float,default=.03);q.add_argument('--out',required=True)
    q=sub.add_parser('annotate',help='Annotate a CanFam4 panel using supplied gene resources.')
    for name in ['panel','annotation','assembly-report','out']:q.add_argument('--'+name,required=True)
    q=sub.add_parser('plot',help='Render figures from saved metrics, K curves and SHAP tables.')
    for name in ['metrics','curves','shap','out']:q.add_argument('--'+name,required=True)
    return p

def new_directory(path):
    path=Path(path).resolve()
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ValueError('Choose a new or empty output directory: '+str(path))
    path.mkdir(parents=True,exist_ok=True)
    return path

def dependency_version(name):
    try: return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError: return "not installed"

def provenance(out,a,inputs):
    from .runtime import digest,write_json
    write_json(out/'utility_provenance.json',dict(cli_version=VERSION,command=vars(a),
        input_sha256={str(Path(p).resolve()):digest(p) for p in inputs},
        source_sha256={p.name:digest(p) for p in Path(__file__).parent.glob('*.py')},
        python=sys.version, dependencies={name:dependency_version(name) for name in ['numpy','pandas','scipy','scikit-learn','shap','matplotlib','PyYAML']},
        scope='Standalone utility; not a full pipeline checkpoint or a new scientific validation.'))

def prediction_archive(path,models,need_families=False):
    import numpy as np
    with np.load(path,allow_pickle=False) as d:
        y=d['Y'].copy()
        if y.ndim!=2 or y.shape[1]<2 or not np.isin(y,[0,1]).all():raise ValueError('Y must be a complete binary samples x traits matrix')
        if np.any(y.sum(0)==0) or np.any(y.sum(0)==len(y)):raise ValueError('Each trait requires both classes')
        if 'IID' in d:
            ids=d['IID']
            if ids.shape!=(len(y),) or len(np.unique(ids))!=len(y):raise ValueError('IID must be unique and aligned with Y')
        names=models or [n for n in d.files if n not in ['Y','IID','families','traits']]
        if not names or len(set(names))!=len(names):raise ValueError('Provide unique model names')
        ps={}
        for name in names:
            p=d[name].copy()
            if p.ndim not in [2,3] or p.shape[-2:]!=y.shape or (p.ndim==3 and p.shape[0]<1) or not np.isfinite(p).all() or ((p<0)|(p>1)).any():
                raise ValueError('Invalid probability shape or range: '+name)
            ps[name]=p
        families=None
        if need_families:
            families=d['families'].copy()
            if families.shape!=(len(y),):raise ValueError('families must align with Y rows')
            if families.dtype.kind in 'fc' and not np.isfinite(families).all():raise ValueError('Missing family IDs')
            if any(not str(v).strip() or str(v).lower() in ['nan','none'] for v in families):raise ValueError('Missing family IDs')
    return y,ps,families

def utilities(a):
    import numpy as np
    import pandas as pd
    from .runtime import write_json
    if a.command in ['evaluate','bootstrap']:
        y,ps,families=prediction_archive(a.predictions,a.models,a.command=='bootstrap')
        if a.command=='bootstrap' and (a.replicates<1 or not 0<=a.seed<2**32):raise ValueError('Positive replicates and uint32 seed required')
        out=new_directory(a.out)
        if a.command=='evaluate':
            from .statistics import metrics
            rows=[]
            for name,p in ps.items():
                for seed,arr in enumerate(p[None] if p.ndim==2 else p): rows.append(dict(model=name,seed=seed,**metrics(y,arr)))
            write_json(out/'metrics.json',rows)
            pd.DataFrame(rows).drop(columns='per_trait_auc').to_csv(out/'metrics.tsv',sep='\t',index=False)
        else:
            from .statistics import bootstrap
            result,draws=bootstrap(y,ps,families,a.replicates,a.seed)
            write_json(out/'bootstrap.json',result); np.savez_compressed(out/'replicates.npz',**draws)
        provenance(out,a,[a.predictions]);return
    if a.command=='select-k':
        from .selection import choose_k
        if len(set(a.traits))!=len(a.traits) or len(a.traits)<2:raise ValueError('Provide at least two unique trait names')
        if not np.isfinite([a.macro_tolerance,a.trait_tolerance]).all() or min(a.macro_tolerance,a.trait_tolerance)<0:raise ValueError('Invalid tolerance')
        tables=[pd.read_csv(p,sep='\t') for p in a.metrics]
        cols=['macro_auc']+['AUC_'+t for t in a.traits]
        grids=[]
        for t in tables:
            if t.K.duplicated().any() or len(t)==0 or not np.equal(t.K,t.K.astype(int)).all() or not t.K.between(1,50).all():raise ValueError('One integer K row per grid value per input table is required')
            if not np.isfinite(t[cols].to_numpy()).all() or not ((t[cols]>=0)&(t[cols]<=1)).all().all():raise ValueError('Invalid AUC values')
            grids.append(sorted(t.K.tolist()))
        if any(g!=grids[0] for g in grids):raise ValueError('Inner-fold metric tables must use the same K grid')
        k,fallback,curve=choose_k(pd.concat(tables),a.traits,a.macro_tolerance,a.trait_tolerance)
        out=new_directory(a.out);write_json(out/'selected.json',dict(K=k,fallback=fallback));curve.to_csv(out/'curve.tsv',sep='\t',index=False)
        provenance(out,a,a.metrics);return
    from .interpretation import annotate,figures
    if a.command=='annotate':
        panel=pd.read_csv(a.panel,sep='\t',dtype={'#CHROM':str,'ID':str})
        if not {'ID','#CHROM','POS'}<=set(panel):raise ValueError('Panel requires ID, #CHROM, POS columns')
        if panel.empty or panel.ID.isna().any() or not np.isfinite(panel.POS).all() or not panel.POS.gt(0).all() or not np.equal(panel.POS,panel.POS.astype(int)).all():raise ValueError('Panel IDs and positive integer positions required')
        if not panel['#CHROM'].str.removeprefix('chr').isin([str(i) for i in range(1,39)]).all():raise ValueError('Canine autosomes 1..38 required')
        out=new_directory(a.out);annotate(panel,a.annotation,a.assembly_report,out)
        provenance(out,a,[a.panel,a.annotation,a.assembly_report])
    else:
        tables=[pd.read_csv(p,sep='\t') for p in [a.metrics,a.curves,a.shap]]
        out=new_directory(a.out);figures(*tables,out)
        provenance(out,a,[a.metrics,a.curves,a.shap])

def dispatch(a):
    if a.command=='init':
        dest=Path(a.output).resolve()
        if dest.exists() and not a.force:raise ValueError('File exists; choose another path or use --force')
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_text((Path(__file__).parent/'templates/research.yaml').read_text(),encoding='utf-8')
        print('Created '+str(dest));return
    if a.command=='example':
        from .example_data import generate
        out=new_directory(a.output);generate(out/'data')
        c=yaml.safe_load((Path(__file__).parent/'templates/example.yaml').read_text())
        for section in ['input','reference']:
            for key,value in c[section].items():
                if key.endswith('_file') or key in ['genotype_prefix','assembly_report']:c[section][key]='data/'+Path(value).name
        c['runtime']['output_dir']='results'
        (out/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False),encoding='utf-8')
        print('Synthetic software-test example: '+str(out/'config.yaml'));return
    if a.command in ['evaluate','bootstrap','select-k','annotate','plot']:return utilities(a)
    c=configuration(a)
    if a.command=='config':
        print(json.dumps(c,indent=2) if a.format=='json' else yaml.safe_dump(c,sort_keys=False),end='\n');return
    if a.command=='doctor':
        from .runtime import versions
        print(json.dumps(versions(c['runtime']['plink2']),indent=2));return
    stages=stage_plan(c)
    if a.command in ['plan','stages']:
        print(json.dumps(dict(stages=stages,stage_count=len(stages),output_dir=c['runtime']['output_dir'],
            note='Plan only; does not check files, PLINK, resources or class feasibility.'),indent=2));return
    if a.command=='status':
        from .runtime import digest
        root=Path(c['runtime']['output_dir']);rows=[]
        for name in stages:
            path=root/name/'checkpoint.json';state='missing'
            if path.exists():
                try:
                    saved=json.loads(path.read_text());state='present_unverified'
                    if a.verify:
                        base=path.parent.resolve()
                        valid=bool(saved['outputs'])
                        for f,h in saved['outputs'].items():
                            target=(base/f).resolve()
                            if not target.is_relative_to(base) or not target.is_file() or digest(target)!=h:valid=False;break
                        state='outputs_verified' if valid else 'corrupt_or_missing_output'
                except (ValueError,KeyError,OSError):state='invalid_checkpoint'
            elif (root/(name+'.partial')).exists():state='partial'
            rows.append(dict(stage=name,status=state))
        print(json.dumps(dict(locked=(root/'.run.lock').exists(),stages=rows,
            note='Output verification is not validation of current inputs/config/software. Resume/cache performs that check.'),indent=2));return
    if a.command=='validate':
        from .pipeline import validate
        validate(c);print('PASS: '+str(Path(c['runtime']['output_dir'])/'input_validation.json'));return
    until=getattr(a,'until',None)
    if until is not None and until not in stages:raise ValueError('Unknown stage '+until+'; use dog-coat stages --config ...')
    from .pipeline import execute
    from .runtime import StageComplete
    mode={'cache':'cache','figures':'figures'}.get(a.command,'full')
    resume=a.command in ['resume','cache','figures'] or getattr(a,'resume',False) or c['runtime'].get('resume',False)
    try:execute(c,mode,resume,until=until)
    except StageComplete as done:print('STOPPED_SUCCESSFULLY after '+str(done)+'; downstream stages have not been completed.')

def main(argv=None):
    args=list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in ['study-init','study-example','study-run','study-validate']:
        from .portable import main as portable_main
        return portable_main(args)
    if args and args[0].startswith('study-'):
        from .study import main as study_main
        return study_main(args)
    legacy='--legacy' in args
    if legacy: args.remove('--legacy')
    if args and args[0] in ['run','resume','cache','figures'] and not legacy:
        parser().error('This is the historical M1–M5 training workflow. Use --legacy explicitly; for the current study use study-plan, study-check or study-reproduce.')
    p=parser();a=p.parse_args(args)
    if a.command in ["run","resume","cache","figures"] and not legacy: p.error("Historical workflow requires --legacy")
    try:dispatch(a)
    except Exception as error:
        if a.debug:raise
        p.exit(1,'dog-coat: '+str(error)+'\n')

if __name__=='__main__':main()
