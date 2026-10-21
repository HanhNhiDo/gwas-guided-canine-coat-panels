"""Executed distance-ranked union, K selection, and corrected genome-wide controls."""
import numpy as np
import pandas as pd

def ranked_union(trait_tables, distance=250000, limit=50):
    leads=[]
    for trait,df in trait_tables.items():
        df=df[df.P.notna() & (df.ERRCODE==".")]
        for chrom,g in df.groupby("#CHROM"):
            positions=[]
            for row in g.sort_values(["P","POS","ID"]).to_dict("records"):
                if all(abs(int(row["POS"])-x)>=distance for x in positions):
                    positions.append(int(row["POS"])); row["SOURCE_TRAIT"]=trait; leads.append(row)
                    if len(positions)==25: break
    if not leads: raise ValueError("No valid GWAS leads")
    result=pd.DataFrame(leads).sort_values(["P","POS","ID"]).drop_duplicates("ID").head(limit).reset_index(drop=True)
    result["RANK"]=np.arange(1,len(result)+1)
    result["SELECTION_TIER"]=np.where(result.P<5e-8,"GENOME_WIDE_SIGNIFICANT","GWAS_PRIORITIZED")
    return result

def choose_k(table, traits, macro_tolerance=.01, trait_tolerance=.03):
    cols=["macro_auc"]+["AUC_"+t for t in traits]
    agg=table.groupby("K",sort=True)[cols].mean()
    macro=agg.macro_auc.max()-agg.macro_auc<=macro_tolerance+1e-9
    protected=(agg[cols[1:]].max()-agg[cols[1:]]<=trait_tolerance+1e-9).all(axis=1)
    good=agg.index[macro & protected]
    fallback="none"
    if len(good): k=int(min(good))
    elif macro.any(): k=int(min(agg.index[macro])); fallback="smallest_macro_passing_trait_protection_failed"
    else: k=int(agg.macro_auc.idxmax()); fallback="maximum_macro_auc"
    agg["macro_pass"]=macro; agg["traits_pass"]=protected
    return k,fallback,agg.reset_index()

class MAFMatcher:
    """Prepare the genome-wide candidate index once per outer fold."""
    def __init__(self,frequencies,target_ids):
        if frequencies.ID.duplicated().any():raise ValueError('Duplicate frequency IDs')
        if len(set(target_ids))!=len(target_ids):raise ValueError('Duplicate M2 IDs')
        self.target_ids=list(target_ids)
        af=frequencies.set_index('ID').ALT_FREQS
        target=af.loc[target_ids].to_numpy(float)
        if not np.isfinite(target).all() or ((target<0)|(target>1)).any():raise ValueError('Invalid training AF for M2 targets')
        self.target=np.minimum(target,1-target)
        cand=frequencies[~frequencies.ID.isin(target_ids)].copy()
        cand=cand[np.isfinite(cand.ALT_FREQS)&cand.ALT_FREQS.between(0,1)]
        cand['MAF']=np.minimum(cand.ALT_FREQS,1-cand.ALT_FREQS)
        cand=cand.sort_values('MAF').reset_index(drop=True)
        self.ids=cand.ID.to_numpy();self.mafs=cand.MAF.to_numpy()
    def sample(self,fold,seed):
        ids=self.ids;mafs=self.mafs;rng=np.random.RandomState(fold*2000+seed+107);used=set();records=[]
        for sid,t in zip(self.target_ids,self.target):
            pos=np.searchsorted(mafs,t);ix=np.arange(max(0,pos-500),min(len(ids),pos+500))
            ix=ix[np.argsort(np.abs(mafs[ix]-t))]
            valid=[i for i in ix if ids[i] not in used][:25]
            if not valid:raise ValueError('MAF candidate window exhausted; no fallback authorized')
            chosen=int(rng.choice(valid));used.add(ids[chosen])
            records.append(dict(target_id=sid,target_maf=float(t),control_id=ids[chosen],control_maf=float(mafs[chosen]),absolute_difference=float(abs(mafs[chosen]-t))))
        return pd.DataFrame(records)

def match_maf(frequencies,target_ids,fold,seed):
    return MAFMatcher(frequencies,target_ids).sample(fold,seed)
