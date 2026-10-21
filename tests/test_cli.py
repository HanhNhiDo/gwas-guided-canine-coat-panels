"""Public CLI contracts: typed overrides, checkpoint stops, archives and safe outputs."""
import json
from pathlib import Path
import numpy as np
import pytest
import yaml
from src.cli import main,stage_plan
from src.pipeline import load_config
from src.runtime import Run,StageComplete

ROOT=Path(__file__).resolve().parents[1]

def test_config_typed_overrides_and_paths(tmp_path):
    path=tmp_path/'config.yaml';path.write_text((ROOT/'config.yaml').read_text())
    c=load_config(path,['pca.components=3','feature_selection.k_grid=[1, 5, 50]','runtime.threads=2','pca.approximate=false'])
    assert c['gwas']['covariates']==['Age','PC1','PC2','PC3']
    assert Path(c['input']['genotype_prefix']).parent==tmp_path/'examples/synthetic'
    assert c['pca']['approximate'] is False
    for change in ['runtime.threds=2','runtime.threads=true','runtime.threads=0','bootstrap.confidence_level=0.9','feature_selection.k_grid=[1.5, 50]']:
        with pytest.raises(ValueError):load_config(path,[change])

def test_config_plan_without_inputs_and_alias_precedence(capsys):
    main(['config','--config',str(ROOT/'config.yaml'),'--threads','2','--set','runtime.threads=3','--format','json'])
    assert json.loads(capsys.readouterr().out)['runtime']['threads']==3
    main(['plan','--config',str(ROOT/'config.yaml')])
    p=json.loads(capsys.readouterr().out)
    assert p['stages'][0]=='qc' and p['stages'][-1]=='figures'
    assert len(p['stages'])==len(set(p['stages']))==77

@pytest.mark.parametrize('reuse',[False,True])
def test_until_atomic_checkpoint_and_lock_release(tmp_path,monkeypatch,reuse):
    monkeypatch.setattr('src.runtime.versions',lambda _:{'test':'1'})
    c={'runtime':{'output_dir':str(tmp_path),'plink2':'unused'}}
    def action(out):(out/'value').write_text('complete')
    if reuse:Run(c,resume=True).stage('qc',action)
    run=Run(c,resume=True,until='qc')
    with pytest.raises(StageComplete,match='qc'):
        with run.lock():run.stage('qc',action)
    assert (tmp_path/'qc/checkpoint.json').exists() and not (tmp_path/'.run.lock').exists()


def test_example_config_and_no_overwrite(tmp_path,capsys):
    out=tmp_path/'example';main(['example','--output',str(out)])
    c=load_config(out/'config.yaml')
    assert Path(c['input']['genotype_prefix']+'.bed').is_file()
    assert c['bootstrap']['replicates']==100
    with pytest.raises(SystemExit) as error:main(['example','--output',str(out)])
    assert error.value.code==1


def test_standalone_metrics_bootstrap_and_invalid_archive(tmp_path):
    y=np.array([[0,1],[1,0],[0,0],[1,1]])
    path=tmp_path/'p.npz';np.savez(path,Y=y,IID=np.array(['a','b','c','d']),families=np.array(['f1','f1','f2','f3']),M2=np.full(y.shape,.5),M5=np.full((2,*y.shape),.5))
    out=tmp_path/'eval';main(['evaluate','--predictions',str(path),'--out',str(out)])
    rows=json.loads((out/'metrics.json').read_text());assert len(rows)==3 and all(r['macro_auc']==.5 for r in rows)
    out=tmp_path/'boot';main(['bootstrap','--predictions',str(path),'--replicates','20','--out',str(out)])
    result=json.loads((out/'bootstrap.json').read_text());assert result['comparisons']['M2-vs-M5']['ci95']==[0,0]
    invalid=tmp_path/'invalid.npz';np.savez(invalid,Y=y,M2=np.full(y.shape,1.1))
    with pytest.raises(SystemExit):main(['evaluate','--predictions',str(invalid),'--out',str(tmp_path/'invalid')])
    assert not (tmp_path/'invalid').exists()


def test_status_detects_corrupt_outputs(tmp_path,capsys):
    config=tmp_path/'config.yaml';c=yaml.safe_load((ROOT/'config.yaml').read_text());c['runtime']['output_dir']='results';config.write_text(yaml.safe_dump(c))
    dest=tmp_path/'results/qc';dest.mkdir(parents=True);(dest/'value').write_text('corrupt')
    (dest/'checkpoint.json').write_text(json.dumps({'outputs':{'value':'wronghash'}}))
    main(['status','--config',str(config),'--verify'])
    assert json.loads(capsys.readouterr().out)['stages'][0]['status']=='corrupt_or_missing_output'


def test_select_k_validates_fold_grids(tmp_path):
    import pandas as pd
    frame=pd.DataFrame({'K':[1,5],'macro_auc':[.6,.7],'AUC_a':[.6,.7],'AUC_b':[.6,.7]})
    p=tmp_path/'metrics.tsv';frame.to_csv(p,sep='\t',index=False)
    out=tmp_path/'selection';main(['select-k','--metrics',str(p),'--traits','a','b','--out',str(out)])
    assert json.loads((out/'selected.json').read_text())['K']==5
    assert (out/'utility_provenance.json').exists()


def test_annotation_rejects_fractional_positions(tmp_path):
    panel=tmp_path/'panel.tsv';panel.write_text('ID\t#CHROM\tPOS\ns1\t1\t12.5\n')
    with pytest.raises(SystemExit):
        main(['annotate','--panel',str(panel),'--annotation','unused','--assembly-report','unused','--out',str(tmp_path/'annotation')])
    assert not (tmp_path/'annotation').exists()
