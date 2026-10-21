"""Family components and original greedy-family/stratified-singleton partitioning."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

def components(ids, kinship, threshold=.177):
    ids=list(ids); parent={i:i for i in ids}
    def root(x):
        while parent[x]!=x:
            parent[x]=parent[parent[x]]; x=parent[x]
        return x
    for row in kinship.itertuples():
        if row.KINSHIP>=threshold and row.IID1 in parent and row.IID2 in parent:
            parent[root(row.IID2)]=root(row.IID1)
    groups={}
    for i in ids: groups.setdefault(root(i),[]).append(i)
    return list(groups.values())

def partition(pheno, kinship, traits, n_splits, seed, threshold=.177, rare_label='rare', min_test_class_count=1):
    groups=components(pheno.IID,kinship,threshold)
    if len(groups)<n_splits: raise ValueError('Insufficient independent families')
    multi=sorted([g for g in groups if len(g)>1],key=len,reverse=True)
    singles=[g[0] for g in groups if len(g)==1]
    counts=np.zeros(n_splits,int); assignments={}
    for g in multi:
        f=int(np.argmin(counts)); counts[f]+=len(g)
        assignments.update({i:f+1 for i in g})
    if singles:
        if len(singles)<n_splits: raise ValueError('Too few singletons for original stratified split algorithm')
        df=pheno.set_index('IID').loc[singles]
        patterns=df[traits].astype(str).agg(''.join,axis=1)
        counts=patterns.value_counts(); strata=patterns.map(lambda v:v if counts[v]>=n_splits else rare_label)
        skf=StratifiedKFold(n_splits=n_splits,shuffle=True,random_state=seed)
        for f,(_,ix) in enumerate(skf.split(df,strata),1): assignments.update({singles[i]:f for i in ix})
    out=pheno[['FID','IID']].copy()
    fam={i:j for j,g in enumerate(groups,1) for i in g}
    out['family_id']=out.IID.map(fam); out['fold']=out.IID.map(assignments)
    if out.fold.isna().any(): raise ValueError('Unassigned samples')
    for f in range(1,n_splits+1):
        test=out.fold==f
        if not test.any() or test.all(): raise ValueError('Empty fold')
        test_labels=pheno.loc[test,traits]
        if ((test_labels.sum()<min_test_class_count)|((len(test_labels)-test_labels.sum())<min_test_class_count)).any():raise ValueError('Outer-fold class counts below the required minimum')
        if set(out.loc[test,'family_id'])&set(out.loc[~test,'family_id']): raise ValueError('Family leakage')
        for mask in [test,~test]:
            y=pheno.loc[mask,traits]
            if (y.nunique()!=2).any(): raise ValueError('A fold lacks a phenotype class; original design is incompatible with this dataset')
    return out
