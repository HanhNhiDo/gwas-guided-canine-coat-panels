"""Held-out TreeSHAP, reference-driven annotation and result figures."""
from pathlib import Path
import gzip,re,json
import numpy as np
import pandas as pd

def explain(model,x,ids,traits,out):
    import shap
    explainer=shap.TreeExplainer(model)
    values=explainer.shap_values(x)
    if isinstance(values,list): values=np.stack(values,axis=-1)
    if values.shape != (len(x),len(ids),2*len(traits)): raise ValueError('Unexpected multi-output SHAP layout')
    expected=np.asarray(explainer.expected_value)
    predicted=np.column_stack([v[:,1] for v in model.predict_proba(x)])
    positive=values[:,:,1::2]; reconstructed=positive.sum(1)+expected[1::2]
    # sklearn multi-output trees may normalize all output classes jointly in SHAP.
    scale=1.0
    if not np.allclose(reconstructed,predicted,atol=1e-6):
        if np.allclose(reconstructed*len(traits),predicted,atol=1e-6): scale=float(len(traits))
        else: raise ValueError('TreeSHAP positive-class additivity failed')
    np.savez_compressed(out/'shap_values.npz',values=positive,feature_ids=np.array(ids),traits=np.array(traits),probability_scale=scale)
    rows=[]
    for j,t in enumerate(traits):
        for i,sid in enumerate(ids): rows.append(dict(trait=t,ID=sid,mean_abs_shap=float(abs(positive[:,i,j]).mean()),probability_scale=scale))
    pd.DataFrame(rows).to_csv(out/'shap.tsv',sep='\t',index=False)
    (out/'shap_validation.json').write_text(json.dumps(dict(probability_scale=scale,max_additivity_error=float(abs(scale*reconstructed-predicted).max()))))

def annotate(panel,gtf,assembly,out):
    mapping={}
    with open(assembly) as f:
        for line in f:
            if line.startswith('#'): continue
            fields=line.rstrip().split('\t')
            if len(fields)>=10: mapping[fields[6]]=fields[0].removeprefix('chr')
    genes={}; exons={}
    opener=gzip.open if str(gtf).endswith('.gz') else open
    with opener(gtf,'rt') as f:
        for line in f:
            if line.startswith('#'):continue
            a=line.rstrip().split('\t')
            if len(a)!=9 or a[2] not in ['gene','exon']:continue
            chrom=mapping.get(a[0],a[0].removeprefix('chr'))
            attrs=dict(re.findall(r'(\w+) "([^"]*)"',a[8]))
            gene=attrs.get('gene',attrs.get('gene_name',attrs.get('gene_id')))
            if not gene:continue
            target=genes if a[2]=='gene' else exons
            target.setdefault(chrom,[]).append((int(a[3]),int(a[4]),gene))
    records=[]
    for r in panel.drop_duplicates('ID').to_dict('records'):
        chrom=str(r['#CHROM']).removeprefix('chr'); pos=int(r['POS']); gg=genes.get(chrom,[])
        if not gg: raise ValueError('No annotation genes for selected chromosome '+chrom)
        overlap=[g for g in gg if g[0]<=pos<=g[1]]
        if overlap:
            name=';'.join(sorted({g[2] for g in overlap})); dist=0
            context='exonic' if any(a<=pos<=b and g in name.split(';') for a,b,g in exons.get(chrom,[])) else 'intronic'
        else:
            nearest=min(gg,key=lambda g:min(abs(pos-g[0]),abs(pos-g[1])))
            name=nearest[2]; dist=min(abs(pos-nearest[0]),abs(pos-nearest[1])); context='intergenic'
        records.append(dict(ID=r['ID'],chromosome=chrom,position=pos,gene=name,distance_bp=dist,context=context))
    pd.DataFrame(records).to_csv(out/'annotation.tsv',sep='\t',index=False)

def figures(metrics_table,curves,shap_table,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4))
    means=metrics_table.groupby('model',sort=False).macro_auc.mean()
    ax.bar(means.index,means.values,color='#227c9d'); ax.set(ylabel='Pooled OOF macro ROC-AUC',ylim=(0,1));fig.tight_layout()
    fig.savefig(out/'model_comparison.png',dpi=180);plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    for fold,g in curves.groupby('outer_fold'):ax.plot(g.K,g.macro_auc,marker='.',label=f'Outer {fold}')
    ax.set(xlabel='Number of selected SNPs',ylabel='Mean inner-fold macro ROC-AUC');ax.legend();fig.tight_layout();fig.savefig(out/'k_selection.png',dpi=180);plt.close(fig)
    if len(shap_table):
        top=shap_table.groupby('ID').mean_abs_shap.mean().nlargest(15).sort_values()
        fig,ax=plt.subplots(figsize=(9,6));ax.barh(top.index,top.values,color='#17a398');ax.set(xlabel='Mean absolute held-out TreeSHAP (stored normalization)');fig.tight_layout();fig.savefig(out/'shap.png',dpi=180);plt.close(fig)
    metrics_table.to_csv(out/'model_metrics.tsv',sep='\t',index=False)
