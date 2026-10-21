import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from src.statistics import weighted_auc, prepare_auc, cached_auc, bootstrap
from src.selection import match_maf, ranked_union, choose_k

def test_auc_ties_and_weights():
    rng=np.random.RandomState(52)
    for n in [2,10,40]:
        for repeat in range(20):
            y=np.r_[0,1,rng.randint(0,2,n-2)]; p=rng.randint(0,4,n)/3
            w=rng.randint(1,5,n)
            expected=roc_auc_score(y,p,sample_weight=w)
            assert abs(weighted_auc(y,p,w)-expected)<1e-12
            assert abs(cached_auc(prepare_auc(y[:,None],p[:,None]),w)-expected)<1e-12
    assert weighted_auc(np.array([0,1]),np.array([.5,.5]),np.ones(2))==.5
    assert weighted_auc(np.array([0,1]),np.array([0,1]),np.ones(2))==1
    assert weighted_auc(np.array([0,1]),np.array([1,0]),np.ones(2))==0

def test_bootstrap_is_paired():
    y=np.array([[0],[1],[0],[1]]); p=np.array([[.2],[.7],[.5],[.5]])
    report,arr=bootstrap(y,{'M2':p,'M5':np.stack([p,p])},np.array([1,1,2,2]),40)
    assert report['comparisons']['M2-vs-M5']['ci95']==[0,0]
    assert report['valid_replicates']==40

def test_maf_uses_exact_panel_and_training_af():
    af=pd.DataFrame({'ID':['a','b','c','d','e','f'],'ALT_FREQS':[.01,.49,.011,.48,.2,.3]})
    result=match_maf(af,['b','a'],1,0)
    assert list(result.target_id)==['b','a']
    assert np.allclose(result.target_maf,[.49,.01])
    assert not set(result.control_id)&{'a','b'}
    assert result.control_id.nunique()==2
    assert result.equals(match_maf(af,['b','a'],1,0))

def test_distance_is_per_trait_and_union_is_ranked():
    a=pd.DataFrame({'#CHROM':[1,1,1],'POS':[100,200,250100],'ID':['a','b','c'],'P':[1e-9,2e-9,3e-9],'ERRCODE':['.']*3})
    b=a.copy(); b['P']=[2e-8,1e-10,1e-7]
    selected=ranked_union({'one':a,'two':b})
    assert list(selected.ID)==['b','a','c']

def test_k_protection_uses_each_traits_best():
    t=pd.DataFrame({'K':[1,2,3],'macro_auc':[.79,.80,.79],'AUC_a':[.9,.86,.87],'AUC_b':[.68,.74,.71]})
    k,fallback,_=choose_k(t,['a','b'])
    assert k==3 and fallback=='none'
