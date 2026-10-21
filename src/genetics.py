"""PLINK-backed QC, training PCA, GWAS and bounded-genotype extraction."""
from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd
from .runtime import write_json
from .selection import ranked_union

def read_table(p):
    d=pd.read_csv(p,sep=r'\s+',dtype={'IID':str,'#IID':str,'FID':str,'#FID':str,'ID':str})
    return d.rename(columns=lambda c:c.lstrip('#') if c in ['#FID','#IID'] else c)

def keep(df,p): df[['FID','IID']].to_csv(p,sep='\t',index=False,header=False)

def qc(run,out,pheno):
    c=run.c; prefix=c['input']['genotype_prefix']; q=c['qc']
    keep(pheno,out/'scope.keep')
    run.command(['--bfile',prefix,'--keep',out/'scope.keep','--autosome','--missing','--freq','cols=chrom,pos,ref,alt,altfreq,nobs','--hardy','--het'],out/'baseline')
    sm=read_table(out/'baseline.smiss'); retained=sm[sm.F_MISS<=q['sample_missingness']]
    keep(retained,out/'retained_samples.tsv'); sm[sm.F_MISS>q['sample_missingness']].to_csv(out/'excluded_samples.tsv',sep='\t',index=False)
    excluded=[]
    with (out/'retained_variants.tsv').open('w') as good, (out/'excluded_variants.tsv').open('w') as bad:
        bad.write('ID\tREASON\n')
        missing={}
        for chunk in pd.read_csv(out/'baseline.vmiss',sep=r'\s+',chunksize=100000):
            missing.update(zip(chunk.ID,chunk.F_MISS))
        for chunk in pd.read_csv(out/'baseline.afreq',sep=r'\s+',chunksize=100000):
            maf=np.minimum(chunk.ALT_FREQS,1-chunk.ALT_FREQS); mac=np.round(maf*chunk.OBS_CT)
            ok=(maf>=q['maf'])&(mac>=q['mac'])&(chunk.ID.map(missing)<=q['variant_missingness'])
            for sid in chunk.loc[ok,'ID']: good.write(str(sid)+'\n')
            for sid in chunk.loc[~ok,'ID']: bad.write(str(sid)+'\tmissingness_or_MAF_or_MAC\n')
    run.command(['--bfile',prefix,'--keep',out/'retained_samples.tsv','--extract',out/'retained_variants.tsv','--autosome','--make-bed'],out/'genotypes')
    run.command(['--bfile',out/'genotypes','--maf',q['pca_maf'],'--indep-pairwise',str(q['ld_window_kb'])+'kb',q['ld_r2']],out/'ld')
    run.command(['--bfile',out/'genotypes','--extract',out/'ld.prune.in','--make-bed'],out/'pruned')
    fam=pd.read_csv(out/'genotypes.fam',sep=r'\s+',header=None,dtype=str)
    model=pheno[pheno.IID.isin(fam[1]) & (pheno.model_eligible==1)].copy(); model.to_csv(out/'phenotypes.tsv',sep='\t',index=False)
    write_json(out/'summary.json',dict(retained_samples=len(fam),model_samples=len(model),retained_variants=sum(1 for _ in open(out/'genotypes.bim')),pruned_variants=sum(1 for _ in open(out/'pruned.bim')),hwe_exclusion=False,global_unsupervised_qc=True))

def pca(run,out,bfile,train,test,ages):
    n=run.c['pca']['components']; keep(train,out/'train.keep'); keep(test,out/'test.keep')
    run.command(['--bfile',bfile,'--keep',out/'train.keep','--freq','--pca',n,*(['approx'] if run.c['pca'].get('approximate',True) else ['meanimpute']),'allele-wts'],out/'fit')
    weights=out/'fit.eigenvec.allele'
    header=weights.open().readline().split(); idcol=header.index('ID')+1; acol=header.index('A1')+1
    pcstart=header.index('PC1')+1
    ev=read_table(out/'fit.eigenvec').set_index('IID'); lam=np.loadtxt(out/'fit.eigenval')[:n]
    if not np.all(lam>0): raise ValueError('Nonpositive PCA eigenvalue')
    records={}
    for label in ['train','test']:
        run.command(['--bfile',bfile,'--keep',out/(label+'.keep'),'--read-freq',out/'fit.afreq','--score',weights,idcol,acol,'header-read','no-mean-imputation','variance-standardize','cols=+scoresums','--score-col-nums',f'{pcstart}-{pcstart+n-1}'],out/label)
        scores=read_table(out/(label+'.sscore')).set_index('IID')
        cols=[f'PC{i}_SUM' for i in range(1,n+1)]
        marker_count=sum(1 for _ in open(str(bfile)+'.bim'))
        standardized_score=scores[cols].to_numpy()/(2*marker_count)
        coords=-standardized_score/(.5*np.sqrt(lam))
        d=scores[['FID']].copy() if 'FID' in scores else pd.DataFrame({'FID':'0'},index=scores.index)
        d['Age']=ages.reindex(scores.index)
        for j in range(n): d[f'PC{j+1}']=coords[:,j]
        if label=='train':
            original=ev.loc[d.index,[f'PC{i}' for i in range(1,n+1)]].to_numpy()
            err=float(np.max(np.abs(coords-original)))
            if err>=1e-4: raise ValueError(f'PCA reconstruction failed: {err}')
            records['train_reconstruction_max_abs_error']=err
            for j in range(n):d[f'PC{j+1}']=original[:,j]
        d=d.reset_index(); d=d[['FID','IID','Age']+[f'PC{i}' for i in range(1,n+1)]]
        d.to_csv(out/(label+'.tsv'),sep='\t',index=False,na_rep='NA')
    write_json(out/'projection_validation.json',records)

def gwas(run,out,bfile,train,pheno,covar):
    keep(train,out/'train.keep'); traits=run.c['phenotypes']['target_traits']
    run.command(['--bfile',bfile,'--keep',out/'train.keep','--pheno',pheno,'--pheno-name',*traits,'--covar',covar,'--covar-variance-standardize','--1','--glm','firth-fallback','hide-covar'],out/'gwas')
    for trait in traits:
        if not (out/f'gwas.{trait}.glm.logistic.hybrid').exists(): raise ValueError('Missing GWAS trait '+trait)

def rank_files(folder,traits,distance,out):
    """Disk-backed sorting retains full GWAS files without loading them into RAM."""
    leads={}
    db=out/'ranking.sqlite'; con=sqlite3.connect(db)
    try:
        for trait in traits:
            con.execute('DROP TABLE IF EXISTS assoc')
            for chunk in pd.read_csv(folder/f'gwas.{trait}.glm.logistic.hybrid',sep='\t',usecols=['#CHROM','POS','ID','P','ERRCODE'],chunksize=100000):
                chunk=chunk[chunk.P.notna()&(chunk.ERRCODE=='.')]
                chunk.to_sql('assoc',con,if_exists='append',index=False)
            rows=[]; chrom_now=None; positions=[]
            for chrom,pos,sid,p,err in con.execute('SELECT "#CHROM",POS,ID,P,ERRCODE FROM assoc ORDER BY "#CHROM",P,POS,ID'):
                if chrom!=chrom_now: positions=[]; chrom_now=chrom
                if len(positions)<25 and all(abs(pos-x)>=distance for x in positions):
                    rows.append({'#CHROM':chrom,'POS':pos,'ID':sid,'P':p,'ERRCODE':err}); positions.append(pos)
            leads[trait]=pd.DataFrame(rows,columns=['#CHROM','POS','ID','P','ERRCODE'])
            leads[trait].to_csv(out/(trait+'_leads.tsv'),sep='\t',index=False)
    finally: con.close(); db.unlink(missing_ok=True)
    # Already phenotype-pruned; union and deterministic P/POS/ID ranking.
    frames=[df.assign(SOURCE_TRAIT=t) for t,df in leads.items()]
    panel=pd.concat(frames).sort_values(['P','POS','ID']).drop_duplicates('ID').head(50).reset_index(drop=True)
    if len(panel)<50: raise ValueError('Fewer than 50 valid separated GWAS leads; FULL50 design cannot run')
    panel['RANK']=np.arange(1,len(panel)+1); panel['SELECTION_TIER']=np.where(panel.P<5e-8,'GENOME_WIDE_SIGNIFICANT','GWAS_PRIORITIZED')
    panel.to_csv(out/'ranked50.tsv',sep='\t',index=False)
    return panel

def dosage(run,out,bfile,ids,stem='dosage'):
    ids=list(ids)
    (out/(stem+'.extract')).write_text('\n'.join(ids)+'\n')
    run.command(['--bfile',bfile,'--extract',out/(stem+'.extract'),'--export','A'],out/stem)
    raw=read_table(out/(stem+'.raw')).set_index('IID')
    meta={'FID','PAT','MAT','SEX','PHENOTYPE'}
    mapping={c.rsplit('_',1)[0]:c for c in raw if c not in meta}
    if len(mapping)!=len([c for c in raw if c not in meta]):raise ValueError('Ambiguous dosage ID mapping')
    missing=set(ids)-set(mapping)
    if missing: raise ValueError('Missing dosage columns: '+str(missing))
    x=raw[[mapping[i] for i in ids]].copy(); x.columns=ids
    return x
