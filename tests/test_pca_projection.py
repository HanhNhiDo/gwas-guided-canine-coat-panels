"""Real PLINK integration: missing calls, frequency lineage and projection invariance."""
from pathlib import Path
import os,shutil,json
import numpy as np
import pandas as pd
import pytest
from examples.make_synthetic import generate
from src.genetics import pca,read_table
from src.runtime import Run

def test_training_pca_and_projection(tmp_path):
    tool=os.environ.get('PLINK2') or shutil.which('plink2')
    if not tool:pytest.skip('Set PLINK2 to run the real PLINK projection integration test')
    data=tmp_path/'input';generate(data)
    fam=pd.read_csv(data/'genotypes.fam',sep=r'\s+',header=None,dtype=str)
    df=pd.DataFrame({'FID':fam[0],'IID':fam[1]});train=df.iloc[:240];test=df.iloc[240:]
    ages=read_table(data/'covariates.tsv').set_index('IID').Age
    cfg={'runtime':{'output_dir':str(tmp_path/'run'),'plink2':tool,'threads':2,'memory_mb':1024},'pca':{'components':10,'approximate':False},'random_forest':{'random_state':20261017}}
    run=Run(cfg);out=tmp_path/'pca';out.mkdir();pca(run,out,data/'genotypes',train,test,ages)
    err=json.loads((out/'projection_validation.json').read_text())['train_reconstruction_max_abs_error'];assert err<1e-4
    # Independently decode the SNP-major BED and reproduce variance-standardized scores.
    b=np.fromfile(data/'genotypes.bed',dtype=np.uint8,offset=3).reshape(1520,90)
    codes=np.stack([(b>>i)&3 for i in [0,2,4,6]],axis=2).reshape(1520,360).T
    g=np.choose(codes,[2,np.nan,1,0]);freq=np.nanmean(g[:240],axis=0)/2
    af=read_table(out/'fit.afreq');assert np.allclose(af.ALT_FREQS,freq,atol=1e-6)
    assert np.max(abs(freq-np.nanmean(g,axis=0)/2))>.001
    standardized=np.nan_to_num((g-2*freq)/np.sqrt(2*freq*(1-freq)))
    weights=read_table(out/'fit.eigenvec.allele');wa=weights[weights.A1=='A'][[f'PC{i}' for i in range(1,11)]].to_numpy()
    lam=np.loadtxt(out/'fit.eigenval')
    manual=-(standardized@wa/1520)/(.5*np.sqrt(lam))
    te=read_table(out/'test.tsv');assert np.allclose(te[[f'PC{i}' for i in range(1,11)]],manual[240:],atol=2e-6)
    # Projection of a dog alone equals its projection in the full held-out batch.
    single=out/'single.keep';test.iloc[[0]][['FID','IID']].to_csv(single,sep='\t',header=False,index=False)
    run.command(['--bfile',data/'genotypes','--keep',single,'--read-freq',out/'fit.afreq','--score',out/'fit.eigenvec.allele',2,6,'header-read','no-mean-imputation','variance-standardize','cols=+scoresums','--score-col-nums','7-16'],out/'single')
    sc=read_table(out/'single.sscore')
    single_pc=-sc[[f'PC{i}_SUM' for i in range(1,11)]].to_numpy()/(2*1520)/(.5*np.sqrt(lam))
    assert np.allclose(single_pc,te.iloc[[0]][[f'PC{i}' for i in range(1,11)]],atol=1e-12)
    # No phenotype values are accepted by the PCA API. Repeated fit uses a fixed recorded seed.
    repeat=tmp_path/'repeat';repeat.mkdir();pca(run,repeat,data/'genotypes',train,test.iloc[::-1],ages)
    a=read_table(out/'test.tsv').sort_values('IID');b=read_table(repeat/'test.tsv').sort_values('IID')
    assert np.array_equal(a[[f'PC{i}' for i in range(1,11)]],b[[f'PC{i}' for i in range(1,11)]])
