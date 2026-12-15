import json
import pandas as pd
import pytest
from src.study import DESIGN, TRAITS, select_configuration
from src.cli import main

def inner_table():
    rows=[]
    for fold in [1,2,3]:
        for k in DESIGN['sizing']['K_grid']:
            for c in [.1,1.,10.]:
                rows.append(dict(inner_fold=fold,K=k,C=c,macro_auc=.8,**{'AUC_'+t:.8 for t in TRAITS}))
    return pd.DataFrame(rows)

def test_c_tie_uses_smaller_c_and_smallest_qualified_k():
    result,_=select_configuration(inner_table())
    assert result==dict(pipeline='B',rule='joint',K=1,C=.1,fallback=False)

def test_joint_fallback_is_50_not_macro_passing_k():
    f=inner_table()
    f['AUC_'+TRAITS[0]]=f.K.map(lambda k:.9 if k==1 else .5)
    f['AUC_'+TRAITS[1]]=f.K.map(lambda k:.9 if k==50 else .5)
    result,_=select_configuration(f)
    assert result['K']==50 and result['fallback']
    macro,_=select_configuration(f,rule='macro_only')
    assert macro['K']==1 and not macro['fallback']

def test_reject_missing_inner_combination():
    with pytest.raises(ValueError,match='Incomplete inner'):
        select_configuration(inner_table().iloc[1:])

def test_invalid_auc_rejected():
    f=inner_table();f.loc[0,'macro_auc']=float('nan')
    with pytest.raises(ValueError,match='Invalid inner AUC'):select_configuration(f)

def test_plan_current_design(capsys):
    main(['study-plan']);c=json.loads(capsys.readouterr().out)
    assert len(c['validation']['repeat_seeds'])==3
    assert c['bootstrap']['replicates']==1000

def test_legacy_training_cannot_run_by_accident():
    with pytest.raises(SystemExit) as e:main(['run','--config','missing.yaml'])
    assert e.value.code==2
