# Migration to the repeated-study manuscript

| Aspect | Historical reusable workflow | Current study |
|---|---|---|
| Comparison | M1–M5/FULL, PC and sampled controls | A/B matched-budget prioritization |
| Replication | One outer partitioning | Three repeats of 5×3 CV |
| Variant QC | Global unsupervised QC | Training-partition QC |
| Ranking | GWAS ordering | GWAS ordering vs six-model Elastic Net reranking |
| Adaptive fallback | Macro-passing/maximum-AUC alternatives | K=50 if no joint-qualified K |
| Bootstrap | 10,000 default in old utility | 1,000, exact tied-score AUC/AP, family paired |
| SHAP | Fold-wise prediction attribution | Separate fixed K=30, C=1 refit; supplementary only |

No historical checkpoints can be assumed compatible with the current training design. No filename renaming converts M1–M5 outputs into A/B results. Published comparison requires the frozen three-repeat bundle and the manuscript correction code. The old source remains runnable only by explicit opt-in for the primary training commands. Version 0.3 adds portable training (`study-run`) alongside frozen-output reproduction. The portable implementation is validated with a synthetic end-to-end run; full original-cohort numerical equivalence has not been established.
