"""Create independent software-test data; no biological claims or original inputs."""
from pathlib import Path
import numpy as np
import pandas as pd

def generate(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rng=np.random.RandomState(91273);n=360;m=1520
    af=rng.uniform(.08,.48,m);g=rng.binomial(2,af,size=(n,m))
    for a in range(0,8,2):g[a+1]=g[a]
    iid=[f'SYN{i:04}' for i in range(n)]
    traits=['white_or_cream','black','red_liver_brown_tan','yellow','grey_blue','single_color']
    y=np.column_stack([(g[:,j*5]+rng.normal(0,1,n)>1).astype(int) for j in range(6)])
    # Independent labels, explicitly missing age for one dog, sparse missing genotypes.
    d=pd.DataFrame(y,columns=traits);d.insert(0,'IID',iid);d.to_csv(out/'phenotypes.tsv',sep='\t',index=False)
    age=rng.uniform(1,15,n);age[-1]=np.nan
    pd.DataFrame({'IID':iid,'Age':age}).to_csv(out/'covariates.tsv',sep='\t',index=False,na_rep='NA')
    missing=rng.random((n,m))<.001
    for a in range(0,8,2):missing[a+1]=missing[a]
    g[missing]=-1
    with (out/'genotypes.fam').open('w') as f:
        for i in iid:f.write(f'0 {i} 0 0 0 -9\n')
    with (out/'genotypes.bim').open('w') as f:
        for j in range(m):f.write(f'{j//40+1} SYNVAR{j:05} 0 {(j%40+1)*300000} A G\n')
    # BED two-bit: 00=A1/A1 (dosage2), 10=heterozygote, 11=A2/A2, 01=missing.
    codes=np.where(g<0,1,np.choose(np.maximum(g,0),[3,2,0])).astype(np.uint8)
    with (out/'genotypes.bed').open('wb') as f:
        f.write(bytes([0x6c,0x1b,1]))
        for j in range(m):
            col=np.pad(codes[:,j],(0,(-n)%4)).reshape(-1,4)
            f.write((col[:,0]|(col[:,1]<<2)|(col[:,2]<<4)|(col[:,3]<<6)).tobytes())
    with (out/'reference.gtf').open('w') as f,(out/'assembly_report.txt').open('w') as a:
        f.write('# SYNTHETIC annotation for software testing only; not biological reference genes\n')
        for chrom in range(1,39):
            acc=f'SYNCHR{chrom}'
            a.write(f'chr{chrom}\tassembled-molecule\t{chrom}\tChromosome\tna\t=\t{acc}\tPrimary Assembly\t20000000\tchr{chrom}\n')
            f.write(f'{acc}\tsynthetic\tgene\t100000\t13000000\t.\t+\t.\tgene_id "SYNGENE{chrom}"; gene "SYNGENE{chrom}";\n')
            f.write(f'{acc}\tsynthetic\texon\t250000\t350000\t.\t+\t.\tgene_id "SYNGENE{chrom}"; gene "SYNGENE{chrom}";\n')
