import numpy as np
import pandas as pd
import pytest
from src.portable import defaults, choose, matrices, partitions, main, load_config, cohort


def test_imputation_uses_only_training(tmp_path):
    pd.DataFrame({'IID':['a','b','c'],'s1':[0.,2.,100.],'s2':[2.,np.nan,np.nan]}).to_csv(tmp_path/'dosage.tsv',sep='\t',index=False)
    a,b,m,ids=matrices(tmp_path,pd.DataFrame({'IID':['a','b']}),pd.DataFrame({'IID':['c']}))
    np.testing.assert_array_equal(m,[1,2])
    np.testing.assert_array_equal(b,[[100,2]])
    np.testing.assert_array_equal(a,[[0,2],[2,2]])


def test_adaptive_tradeoff_and_smaller_c_tie():
    c=defaults(); c['phenotypes']['target_traits']=['t1','t2']; c['selection']['fixed_K']=[20,50]
    rows=[]
    for fold in range(3):
        for k,aucs in [(5,[.91,.83]),(20,[.87,.89]),(50,[.89,.89])]:
            for cv in [1.,.1]: rows.append(dict(K=k,C=cv,macro_auc=np.mean(aucs),AUC_t1=aucs[0],AUC_t2=aucs[1]))
    choices=choose(pd.DataFrame(rows),c,'B')
    joint=next(x for x in choices if x['configuration']=='adapt_joint')
    assert joint['K']==50  # K20 remains within the macro margin but fails the phenotype margin.
    assert joint['C']==.1


def test_example_family_splits_and_validation(tmp_path):
    main(['study-example','--output',str(tmp_path/'demo')])
    c=load_config(tmp_path/'demo/pipeline.yaml'); d=cohort(c); splits=partitions(c,d)
    assert len(d)==360 and len(splits)==2
    for _,_,tr,te,inner in splits:
        assert not set(tr.family_id)&set(te.family_id)
        for _,a,b in inner:
            assert not set(a.family_id)&set(b.family_id)
            assert set(a.IID)|set(b.IID)==set(tr.IID)
    p=tmp_path/'demo/data/phenotypes.tsv'; labels=pd.read_csv(p,sep='\t'); labels.loc[0,'black']=np.nan; labels.to_csv(p,sep='\t',index=False)
    with pytest.raises(ValueError,match='complete 0/1'): cohort(c)


def test_full_pool_identity_and_prediction_determinism():
    from src.portable import fit_predict
    c=defaults(); c['random_forest'].update(n_estimators=12,max_depth=4); c['runtime']['threads']=2
    rng=np.random.default_rng(5); x=rng.integers(0,3,size=(60,50)); y=rng.integers(0,2,size=(60,2))
    m,a,_=fit_predict(c,x,y,x,list(range(50)),50)
    _,b,_=fit_predict(c,x,y,x,list(reversed(range(50))),50)
    np.testing.assert_array_equal(a,b)
    assert m.n_jobs==1
