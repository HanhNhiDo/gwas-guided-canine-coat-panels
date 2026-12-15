"""Render publication figures, tables and Results from audited numerical outputs."""
from pathlib import Path
import os
import collections
import hashlib
import json
import itertools
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.metrics import roc_curve, precision_recall_curve

PAPER = Path(os.environ['DOG_COAT_OUTPUT'])
TAB, FIG = PAPER/'tables', PAPER/'figures'
SRC = Path(os.environ['DOG_COAT_RESULTS'])
T = ['white_or_cream','black','red_liver_brown_tan','yellow','grey_blue','single_color']
L = ['White / cream','Black','Red / liver /\nbrown / tan','Yellow','Grey / blue','Single color']
C = {'A':'#28699b','B':'#c56827','reference':'#6b7280'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
    'axes.spines.right':False,'axes.labelsize':10,'axes.titlesize':11,'legend.fontsize':9,
    'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':300})
def read(name): return pd.read_csv(TAB/name, sep='\t')
M = read('S1_metrics_all_repeats.tsv'); PT = read('S2_per_trait_all_repeats.tsv')
CT = read('S3_all_paired_contrasts_corrected.tsv'); ST = read('S4_stability_deduplicated.tsv')
D = read('S5_adaptive_decisions.tsv'); AN = read('S6_marker_recurrence_annotation.tsv')
P = pd.read_csv(SRC/'pooled_oof_predictions_all_repeats.tsv',sep='\t',dtype={'IID':str},float_precision='round_trip')
LABEL = {f'{p}_K{k}':f'{p}: {k} SNPs' for p in ['A','B'] for k in [20,30,40,50]}
LABEL.update({f'{p}_adapt_{r}':f'{p}: {"joint" if r=="joint" else "macro-only"}' for p in ['A','B'] for r in ['joint','macro']})
def esc(x):
    return str(x).replace('\\',r'\textbackslash{}').replace('_',r'\_').replace('%',r'\%').replace('&',r'\&').replace('#',r'\#')
def latex(df, name, caption, label, note='', long=False):
    alignment='l'+'r'*(len(df.columns)-1)
    body=' & '.join(map(esc,df.columns))+r' \\'+'\n'+r'\midrule'+'\n'
    body+='\n'.join(' & '.join(map(esc,r))+r' \\' for r in df.itertuples(index=False,name=None))
    s=r'\begin{table}[!htbp]'+'\n'+r'\centering\small'+'\n'+f'\\caption{{{caption}}}\\label{{{label}}}\n'
    s+=r'\resizebox{\textwidth}{!}{%'+'\n'+f'\\begin{{tabular}}{{{alignment}}}\n\\toprule\n'+body+'\n'+r'\bottomrule\end{tabular}}'+'\n'
    if note: s+=r'\par\smallskip\parbox{\textwidth}{\footnotesize '+note+'}\n'
    s+=r'\end{table}'+'\n'
    (TAB/f'{name}.tex').write_text(s,encoding='utf-8')
    df.to_csv(TAB/f'{name}.tsv',sep='\t',index=False)
    return df
def mr(v, digits=4):return f'{v.mean():.{digits}f} [{v.min():.{digits}f}, {v.max():.{digits}f}]'
def ci(row, met='auc'):return f'{row[f"{met}_delta"]:+.4f} [{row[f"{met}_lower"]:+.4f}, {row[f"{met}_upper"]:+.4f}]'
def getc(name,r):return CT[(CT.contrast==name)&(CT.repeat==r)].iloc[0]

def tables():
    rows=[]
    for config,g in M.groupby('config',sort=False):
        if 'adapt' in config:
            field=f'pipeline_{config[0]}_{"joint" if "joint" in config else "macroonly"}_K'
            k=f'{D[field].mean():.2f}'
        else:k=config[3:]
        rows.append({'Configuration':LABEL[config],'Mean K':k,'Macro-AUC, mean [range]':mr(g.auc),
            'Macro-AP':f'{g.ap.mean():.4f}','Macro-F1':f'{g.f1.mean():.4f}','Brier':f'{g.brier.mean():.4f}'})
    latex(pd.DataFrame(rows),'table1_performance','Predictive performance across three repeats.','tab:performance',
        'A and B denote GWAS ordering and Elastic Net reranking. Ranges summarize repeat-to-repeat variation, not confidence intervals. F1 uses threshold 0.5. Adaptive mean K summarizes 15 fitted panels; no single fixed panel is implied.')
    rows=[]
    choices=[(f'B_K{k}_minus_A_K{k}',f'B - A, K={k}') for k in [20,30,40]]+[
        ('B_adapt_joint_minus_A_adapt_joint','Joint B - A'),('B_K30_minus_A_K50','B30 - A50')]
    for name,label in choices:
        for rep in [1,2,3]:
            row=getc(name,rep);rows.append({'Contrast':label,'Repeat':rep,'Delta AUC [95% CI]':ci(row),
                'Delta AP [95% CI]':ci(row,'ap'),'Delta F1 [95% CI]':ci(row,'f1')})
    latex(pd.DataFrame(rows),'table2_contrasts','Paired contrasts within each repeat.','tab:contrasts',
        'Intervals use 1,000 paired family-cluster bootstrap draws with exact tie handling and are conditional on fitted OOF predictions. Intervals are pointwise; no multiplicity adjustment was applied. Repeats reuse the same dogs.')
    rows=[]
    for pipe in ['A','B']:
        for rep in [1,2,3]:
            dd=D[D.repeat==rep];row=getc(f'{pipe}_joint_minus_{pipe}_macro',rep)
            rows.append({'Pipeline':pipe,'Repeat':rep,'Macro-only mean K':f'{dd[f"pipeline_{pipe}_macroonly_K"].mean():.1f}',
                'Joint mean K':f'{dd[f"pipeline_{pipe}_joint_K"].mean():.1f}',
                'Joint - macro AUC [95% CI]':ci(row),'Joint - macro AP [95% CI]':ci(row,'ap')})
    latex(pd.DataFrame(rows),'table4_ablation','Ablation of the phenotype-specific sizing safeguard.','tab:ablation',
        'Paired joint-minus-macro-only contrasts were calculated after model fitting from existing OOF predictions. The safeguard changes the selection rule; it does not guarantee outer-test improvement.')
    rows=[]
    for t,label in zip(T,L):
        gm=PT[PT.trait==t].groupby('config')[['auc','ap','f1']].mean()
        rows.append({'Phenotype':label.replace('\n',' '),'A30 AUC':f'{gm.loc["A_K30","auc"]:.4f}',
            'B30 AUC':f'{gm.loc["B_K30","auc"]:.4f}','A50 AUC':f'{gm.loc["A_K50","auc"]:.4f}',
            'B30 - A30 AUC':f'{gm.loc["B_K30","auc"]-gm.loc["A_K30","auc"]:+.4f}',
            'B30 - A30 AP':f'{gm.loc["B_K30","ap"]-gm.loc["A_K30","ap"]:+.4f}',
            'B30 - A30 F1':f'{gm.loc["B_K30","f1"]-gm.loc["A_K30","f1"]:+.4f}'})
    latex(pd.DataFrame(rows),'table3_phenotypes','Phenotype-specific performance at 30 SNPs.','tab:phenotypes',
        'Values are descriptive means over three repeats. Per-phenotype deltas are not accompanied by separate significance claims. All repeat-specific phenotype metrics are supplied in Table S2.')
    rows=[]
    for kind,k in [('fixed',20),('fixed',30),('fixed',40),('fixed',50),('adaptive_joint',None)]:
        vals=[]
        for pipe in ['A_GWAS','B_ElasticNet']:
            g=ST[(ST.pipeline==pipe)&(ST.config_type==kind)]
            if k is not None:g=g[g.K_mean==k]
            vals.append(mr(g.jaccard))
        rows.append({'Configuration':f'K={k}' if k else 'Adaptive joint','A Jaccard, mean [range]':vals[0],
            'B Jaccard, mean [range]':vals[1]})
    latex(pd.DataFrame(rows),'table5_stability','Within-repeat exact-SNP selection stability.','tab:stability',
        'Each repeat contributes the mean of ten pairwise Jaccard similarities among its five outer-training panels. Overlapping training sets and repeated use of the cohort imply dependent panel comparisons.')
    top=AN[(AN.pipeline=='B_ElasticNet')&(AN.config_type=='adaptive_joint')].sort_values(['selection_count_15','SNP'],ascending=[False,True]).head(12)
    rows=[]
    for r in top.itertuples(index=False):
        canonical=r.canonical_context if not r.canonical_context.startswith('No match') else 'None within 250 kb'
        near=r.saved_nearest_gene if pd.notna(r.saved_nearest_gene) else 'Not in saved annotation'
        rows.append({'SNP':r.SNP,'Selected /15':r.selection_count_15,'R1/R2/R3':f'{r.repeat1_count}/{r.repeat2_count}/{r.repeat3_count}',
            'Saved nearest gene':near,'Canonical proximity':canonical,
            'Distance (bp)':str(int(r.distance_to_canonical_gene_bp)) if pd.notna(r.distance_to_canonical_gene_bp) else 'n.a.'})
    latex(pd.DataFrame(rows),'table6_recurrent_markers','Most recurrent SNPs in Pipeline B adaptive-joint panels.','tab:markers',
        'Counts summarize selection in 15 dependent outer-training panels. Saved nearest-gene annotation uses RefSeq canFam4; canonical proximity is an additional post-hoc distance annotation to eight historical reference genes, not evidence of functional causality or a selection filter. Distances are to gene bodies.')

PDF=PdfPages(FIG/'Results_figures.pdf')
CAPTIONS=[]
def finish(fig,name,caption):
    fig.savefig(FIG/f'{name}.png',dpi=300,bbox_inches='tight',facecolor='white')
    fig.savefig(FIG/f'{name}.pdf',bbox_inches='tight',facecolor='white');PDF.savefig(fig,bbox_inches='tight')
    CAPTIONS.append((name,caption));plt.close(fig)
def tag(ax,letter):ax.text(-.12,1.04,letter,transform=ax.transAxes,fontsize=13,fontweight='bold')
def figures():
    fig,axs=plt.subplots(2,2,figsize=(9.8,7.2),layout='constrained')
    for ax,met,title,letter in zip(axs.flat,['auc','ap','f1','brier'],['Macro ROC-AUC','Macro average precision','Macro-F1 at threshold 0.5','Mean Brier score'],'ABCD'):
        for pipe in ['A','B']:
            matrix=np.array([[M[(M.repeat==r)&(M.config==f'{pipe}_K{k}')][met].iloc[0] for k in [20,30,40,50]] for r in [1,2,3]])
            ax.fill_between([20,30,40,50],matrix.min(0),matrix.max(0),color=C[pipe],alpha=.12)
            for row in matrix:ax.plot([20,30,40,50],row,color=C[pipe],alpha=.3,lw=.8)
            ax.plot([20,30,40,50],matrix.mean(0),'-o',color=C[pipe],lw=2,label=f'{pipe}: '+('GWAS order' if pipe=='A' else 'EN reranking'),ms=5)
        ax.set(title=title,xlabel='Number of selected SNPs',xticks=[20,30,40,50]);ax.grid(alpha=.18);tag(ax,letter)
    axs[0,0].legend(frameon=False)
    finish(fig,'figure2_budget_performance','Fixed-budget prediction. Thick lines show means over three repeats; shading shows the observed minimum--maximum range, not confidence intervals. Thin lines show individual repeats. All panels use the same downstream Random Forest configuration.')
    fig,axs=plt.subplots(1,3,figsize=(11,5.1),layout='constrained')
    for ax,met,title,letter in zip(axs,['auc','ap','f1'],['Delta ROC-AUC','Delta average precision','Delta F1 at threshold 0.5'],'ABC'):
        image=np.array([[PT[(PT.repeat==r)&(PT.trait==t)&(PT.config=='B_K30')][met].iloc[0]-PT[(PT.repeat==r)&(PT.trait==t)&(PT.config=='A_K30')][met].iloc[0] for r in [1,2,3]] for t in T])
        limit=max(.015,np.max(np.abs(image)));im=ax.imshow(image,cmap='RdBu',vmin=-limit,vmax=limit,aspect='auto')
        for i in range(6):
            for j in range(3):ax.text(j,i,f'{image[i,j]:+.3f}',ha='center',va='center',fontsize=9,color='white' if abs(image[i,j])>.65*limit else '#111111')
        ax.set(xticks=range(3),xticklabels=['R1','R2','R3'],yticks=range(6),yticklabels=L if ax is axs[0] else ['']*6,title=title)
        fig.colorbar(im,ax=ax,shrink=.75,label='B30 minus A30');tag(ax,letter)
    finish(fig,'figure3_phenotype_tradeoffs','Phenotype-specific effects at 30 SNPs. Cells show repeat-specific B-minus-A differences. Colors use separate symmetric scales for each metric. Differences are descriptive; no phenotype-specific hypothesis tests are asserted.')
    fig,axs=plt.subplots(1,2,figsize=(10.3,5.7),layout='constrained')
    labels=[]
    for pipe,base in [('A',0),('B',4)]:
        for rep in [1,2,3]:
            y=base+rep-1;r=getc(f'{pipe}_joint_minus_{pipe}_macro',rep)
            axs[0].errorbar(r.auc_delta,y,xerr=[[r.auc_delta-r.auc_lower],[r.auc_upper-r.auc_delta]],fmt='o',color=C[pipe],capsize=3)
            labels.append((y,f'{pipe}, repeat {rep}'))
    axs[0].axvline(0,color='#444444',ls='--',lw=1);axs[0].set(yticks=[z[0] for z in labels],yticklabels=[z[1] for z in labels],xlabel='Joint minus macro-only macro-AUC',title='Effect of the phenotype safeguard');axs[0].invert_yaxis();axs[0].grid(axis='x',alpha=.2);tag(axs[0],'A')
    for pipe,offset in [('A',-.12),('B',.12)]:
        for rule,style in [('macroonly','--'),('joint','-')]:
            v=D.groupby('repeat')[f'pipeline_{pipe}_{rule}_K'].mean()
            axs[1].plot(np.arange(1,4)+offset,v.to_numpy(),style,marker='o',color=C[pipe],label=f'{pipe}: {"macro-only" if rule=="macroonly" else "joint"}')
    axs[1].set(xticks=[1,2,3],xticklabels=['R1','R2','R3'],ylabel='Mean selected SNP count',title='Marker cost of the safeguard');axs[1].legend(frameon=False);axs[1].grid(alpha=.2);tag(axs[1],'B')
    finish(fig,'figure4_safeguard_ablation','Ablation of the phenotype-specific sizing constraint. (A) Paired joint-minus-macro-only AUC differences and 95% conditional family-bootstrap intervals. (B) Selected marker counts averaged over five folds within each repeat. This is a post-hoc paired analysis of predictions from the two predefined rules.')
    fig,axs=plt.subplots(1,2,figsize=(10,4.6),layout='constrained')
    for pipe in ['A','B']:
        vals=[]
        for k in [20,30,40,50]:
            g=ST[(ST.pipeline.str.startswith(pipe))&(ST.config_type=='fixed')&(ST.K_mean==k)].sort_values('repeat');vals.append(g.jaccard.to_numpy())
        mat=np.array(vals).T
        for row in mat:axs[0].plot([20,30,40,50],row,lw=.8,alpha=.3,color=C[pipe])
        axs[0].plot([20,30,40,50],mat.mean(0),'-o',color=C[pipe],label=pipe)
        for r in [1,2,3]:
            x=mat[r-1,1];y=M[(M.repeat==r)&(M.config==f'{pipe}_K30')].auc.iloc[0]
            axs[1].scatter(x,y,color=C[pipe],s=45);axs[1].annotate(f'{pipe}{r}',(x,y),xytext=(5,4),textcoords='offset points',fontsize=9)
    axs[0].set(xlabel='Number of selected SNPs',ylabel='Mean within-repeat SNP Jaccard',xticks=[20,30,40,50],title='Selection stability');axs[0].legend(frameon=False)
    axs[1].set(xlabel='Within-repeat SNP Jaccard at K=30',ylabel='Pooled OOF macro-AUC',title='Discrimination and stability at 30 SNPs')
    for ax,letter in zip(axs,'AB'):ax.grid(alpha=.2);tag(ax,letter)
    finish(fig,'figure5_selection_stability','Exact-SNP stability and prediction. (A) Mean pairwise Jaccard among five panels per repeat; thick lines summarize three repeats and thin lines show repeats. (B) Each point is one repeat--pipeline combination at K=30. Panel comparisons are dependent and the plot does not constitute a correlation test.')
    b=AN[(AN.pipeline=='B_ElasticNet')&(AN.config_type=='adaptive_joint')].sort_values(['selection_count_15','SNP'],ascending=[False,True]).head(12)
    fig,axs=plt.subplots(1,2,figsize=(11,6),gridspec_kw={'width_ratios':[1,1.35]},layout='constrained')
    image=b[['repeat1_count','repeat2_count','repeat3_count']].to_numpy();ids=b.SNP.tolist()
    im=axs[0].imshow(image,cmap='Blues',vmin=0,vmax=5,aspect='auto')
    for i in range(len(b)):
        for j in range(3):axs[0].text(j,i,str(image[i,j]),ha='center',va='center',color='white' if image[i,j]>=4 else '#222222')
    axs[0].set(yticks=range(len(b)),yticklabels=ids,xticks=range(3),xticklabels=['R1','R2','R3'],title='Selected panels per repeat (out of 5)')
    for tick in axs[0].get_yticklabels():tick.set_fontsize(8)
    labels=[]
    for r in b.itertuples(index=False):
        gene=r.canonical_context if not r.canonical_context.startswith('No match') else (r.saved_nearest_gene if pd.notna(r.saved_nearest_gene) else 'Unannotated')
        labels.append(gene)
    axs[1].barh(np.arange(len(b)),b.selection_count_15,color='#427f9f',height=.65)
    axs[1].set(yticks=range(len(b)),yticklabels=labels,xlim=(0,17.5),xlabel='Selections across 15 panels',title='Post-hoc annotation of recurrent markers')
    axs[1].invert_yaxis()
    for i,n in enumerate(b.selection_count_15):axs[1].text(n+.12,i,f'{n}/15',va='center',fontsize=9)
    for ax,letter in zip(axs,'AB'):tag(ax,letter)
    finish(fig,'figure6_recurrent_markers','Selection-based interpretation of Pipeline B adaptive-joint panels. Left and right panels refer to the same SNPs. Canonical labels indicate distance within 250 kb of eight previously annotated pigmentation genes; other labels come from saved RefSeq annotation. Recurrence is not Random Forest feature attribution, causal evidence, or independent biological validation.')
    # Supplementary ROC/PR figures: each repeat is shown, never pooled as independent dogs.
    styles={'A_K30':('--',C['A']),'B_K30':('-',C['B']),'A_K50':(':',C['reference'])}
    for kind in ['ROC','PR']:
        fig,axs=plt.subplots(2,3,figsize=(11,7.2),layout='constrained')
        for j,(ax,t,label) in enumerate(zip(axs.flat,T,L)):
            for cfg,(ls,col) in styles.items():
                for r in [1,2,3]:
                    g=P[P.repeat==r];y=g[t].to_numpy();p=g[f'prob_{cfg}_{t}'].to_numpy()
                    if kind=='ROC':xx,yy,_=roc_curve(y,p)
                    else:yy,xx,_=precision_recall_curve(y,p)
                    ax.plot(xx,yy,ls=ls,color=col,lw=1,alpha=.6,label=cfg.replace('_',' ') if r==1 else None)
            if kind=='ROC':ax.plot([0,1],[0,1],color='#aaaaaa',lw=.8);ax.set(xlabel='False-positive rate',ylabel='True-positive rate')
            else:
                prevalence=P[P.repeat==1][t].mean();ax.axhline(prevalence,color='#aaaaaa',lw=.8,ls='--');ax.set(xlabel='Recall',ylabel='Precision')
            ax.set(title=label.replace('\n',' '),xlim=(0,1),ylim=(0,1.02));tag(ax,chr(65+j));ax.grid(alpha=.12)
        axs.flat[0].legend(frameon=False)
        finish(fig,f'figureS{1 if kind=="ROC" else 2}_{kind.lower()}',f'Phenotype-specific {kind} curves for A30, B30 and A50. Each configuration has three curves, one per repeat. The same cohort is reused; curves are not independent replications. '+('Dashed horizontal lines show phenotype prevalence.' if kind=='PR' else 'Grey diagonals show chance ranking.'))
    PDF.close()
    (PAPER/'FIGURE_CAPTIONS.md').write_text('\n\n'.join(f'**{n}.** {c}' for n,c in CAPTIONS),encoding='utf-8')

if __name__=='__main__':
    tables();figures();print('Six main tables, five main figures and two supplementary figures exported (PNG/PDF).')
