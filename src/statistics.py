"""Metrics and tie-correct paired family-cluster bootstrap."""
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, jaccard_score, accuracy_score
from scipy.stats import rankdata

def metrics(y, p):
    if y.shape != p.shape or not np.isfinite(p).all():
        raise ValueError("Invalid prediction matrix")
    auc = np.array([roc_auc_score(y[:,j],p[:,j]) for j in range(y.shape[1])])
    pred = p >= .5
    return dict(macro_auc=float(auc.mean()), per_trait_auc=auc.tolist(),
        macro_ap=float(average_precision_score(y,p,average="macro")),
        macro_f1=float(f1_score(y,pred,average="macro",zero_division=0)),
        weighted_f1=float(f1_score(y,pred,average="weighted",zero_division=0)),
        brier=float(np.mean((y-p)**2)), exact_match=float(accuracy_score(y,pred)),
        sample_jaccard=float(jaccard_score(y,pred,average="samples",zero_division=0)))

def weighted_auc(y, p, weights):
    """Mann-Whitney AUC with half credit for ties; validated against sklearn.

    Integer observation multiplicities represent sampling entire families with replacement.
    """
    order=np.argsort(p,kind="stable")
    scores=p[order]; pos=weights[order]*y[order]; neg=weights[order]*(1-y[order])
    starts=np.r_[0,np.flatnonzero(np.diff(scores))+1]
    a=np.add.reduceat(pos,starts); b=np.add.reduceat(neg,starts)
    if a.sum()==0 or b.sum()==0: return np.nan
    return float(np.sum(a*(np.cumsum(b)-b+.5*b))/(a.sum()*b.sum()))

def prepare_auc(y,p):
    out=[]
    for j in range(y.shape[1]):
        order=np.argsort(p[:,j],kind="stable")
        starts=np.r_[0,np.flatnonzero(np.diff(p[order,j]))+1]
        out.append((order,starts,y[order,j]))
    return out

def cached_auc(prepared,weights):
    values=[]
    for order,starts,y in prepared:
        w=weights[order]
        a=np.add.reduceat(w*y,starts); b=np.add.reduceat(w*(1-y),starts)
        if a.sum()==0 or b.sum()==0: return np.nan
        values.append(np.sum(a*(np.cumsum(b)-b+.5*b))/(a.sum()*b.sum()))
    return float(np.mean(values))

def bootstrap(y, predictions, families, replicates=10000, seed=20261017):
    """Each model is (samples,traits) or (seeds,samples,traits).
    Control estimand is mean individual-panel AUC, not an ensemble.
    Invalid class-degenerate replicates are excluded and counted explicitly.
    """
    fam,inverse=np.unique(families,return_inverse=True)
    rng=np.random.RandomState(seed)
    prepared={}; observed={}
    for name,ps in predictions.items():
        ps=np.asarray(ps); ps=ps[None] if ps.ndim==2 else ps
        prepared[name]=[prepare_auc(y,p) for p in ps]
        observed[name]=float(np.mean([roc_auc_score(y,p,average="macro") for p in ps]))
    draws={name:[] for name in predictions}; invalid=0
    for b in range(replicates):
        selected=rng.choice(len(fam),size=len(fam),replace=True)
        weights=np.bincount(selected,minlength=len(fam))[inverse]
        if np.any((weights[:,None]*y).sum(0)==0) or np.any((weights[:,None]*(1-y)).sum(0)==0):
            invalid+=1; continue
        for name,pr in prepared.items(): draws[name].append(np.mean([cached_auc(a,weights) for a in pr]))
        if (b+1)%1000==0: print(f"bootstrap {b+1}/{replicates}",flush=True)
    if not draws[next(iter(draws))]: raise ValueError("No valid bootstrap replicates")
    arr={n:np.array(v) for n,v in draws.items()}
    summary={n:dict(observed=observed[n],ci95=np.percentile(v,[2.5,97.5]).tolist(),bootstrap_mean=float(v.mean())) for n,v in arr.items()}
    comparisons={}
    for a,b in [('M2','M1'),('M3','M2'),('FULL','M2'),('M2','M4'),('M2','M5')]:
        if a in arr and b in arr:
            delta=arr[a]-arr[b]
            comparisons[a+'-vs-'+b]=dict(observed_delta=observed[a]-observed[b],ci95=np.percentile(delta,[2.5,97.5]).tolist())
    return dict(models=summary,comparisons=comparisons,requested_replicates=replicates,valid_replicates=replicates-invalid,invalid_replicates=invalid,seed=seed),arr
