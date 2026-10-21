import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from .statistics import metrics

def fit(run,x,train,test,y,out,name,zero_imputation=False):
    tr=x.loc[train.IID].copy(); te=x.loc[test.IID].copy()
    means=0 if zero_imputation else tr.mean()
    tr=tr.fillna(means);te=te.fillna(means)
    if not np.isfinite(tr.to_numpy()).all() or not np.isfinite(te.to_numpy()).all():raise ValueError('Unimputable feature with no training observations')
    rf=RandomForestClassifier(**run.c['random_forest'])
    rf.fit(tr.to_numpy(),y.loc[train.IID].to_numpy())
    if any(list(a)!=[0,1] for a in rf.classes_):raise ValueError('Training phenotype lacks a class')
    probs=np.column_stack([a[:,1] for a in rf.predict_proba(te.to_numpy())])
    joblib.dump(dict(model=rf,features=list(x.columns),imputation=means),out/(name+'.joblib'))
    result=pd.DataFrame(probs,columns=y.columns,index=test.IID)
    result.index.name='IID';result.to_csv(out/(name+'_predictions.tsv'),sep='\t')
    return rf,probs,te.to_numpy(),metrics(y.loc[test.IID].to_numpy(),probs)
