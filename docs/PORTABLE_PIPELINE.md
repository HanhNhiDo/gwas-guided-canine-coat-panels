# Portable training pipeline

## Installation and first run

Use Python 3.10–3.13 in a new environment, install this package with `python -m pip install .`, and install PLINK2 separately. Set `runtime.plink2` to its executable or put `plink2` on PATH. A canine chromosome set (`--dog`) is used throughout. The Python dependencies in pyproject.toml are pinned; record the PLINK2 build used. Do not install SHAP for core training.

```bash
dog-coat study-example --output demo --plink2 /absolute/path/to/plink2
dog-coat study-validate --config demo/pipeline.yaml
dog-coat study-run --config demo/pipeline.yaml
dog-coat study-run --config demo/pipeline.yaml --resume
```

The example generates 360 synthetic dogs, 1,520 variants, six binary traits and known duplicate-pair family groups. It uses reduced settings: 1 repeat, 2 outer × 2 inner folds, 3 PCs, 12 trees, three K values and 20 bootstrap draws. These settings test software, not scientific performance.

For real data, start from `dog-coat study-init --output my_pipeline.yaml`. Do not reuse the example configuration unknowingly: the initializer uses the manuscript's 3 × 5 × 3 design, 10 PCs, 150 trees and 1,000 bootstrap draws. Run from anywhere: relative input/output paths resolve against the YAML file's directory. A full run performs 60 training-partition scans, each containing all six trait association tests, followed by thousands of model fits. Set CPU threads and PLINK memory explicitly. Scans execute sequentially; PLINK and RF fitting use the configured threads. RF prediction sums trees serially to preserve exact ties and repeatable rank-based metrics. This implementation detail is recorded separately from the historical worker.

## Input contract

All inputs refer to the same genome assembly, variant identifiers and cohort. No genome conversion, sample QC, label merging or phenotype-consistency exclusion is inferred. Prepare the analytical cohort before invoking the pipeline. Variant QC is then fitted again inside every training partition.

| Input | Required content |
|---|---|
| `genotype_prefix` | PLINK `.bed`, `.bim`, `.fam`; use prefix without extension. Unique IID across all FIDs and unique variant IDs. |
| `phenotypes` | Tab-separated `IID` plus each configured target trait, coded complete 0/1. Optional FID must agree with FAM. These rows define the analysis cohort. |
| `covariates` | `IID`, `Age`. Every cohort IID must be present. Missing age may be `NA`; it excludes that dog only from GWAS complete cases, not RF/OOF. |
| `families` | `IID`, `family_id`. Every cohort IID needs a nonmissing family assignment. Related dogs share a group; unrelated singletons have distinct groups. |

Default trait columns: `white_or_cream`, `black`, `red_liver_brown_tan`, `yellow`, `grey_blue`, `single_color`. The pipeline preserves supplied labels, including single-color. At least two complete binary targets are supported; using different targets changes the study.

Minimal metadata examples (tabs between columns):

```text
IID Age
DOG001 4.5
DOG002 NA
```

```text
IID family_id
DOG001 FAMILY01
DOG002 FAMILY01
DOG003 SINGLE003
```

Family assignments are **required external inputs**. For the original study they were connected components of KING relationships at kinship >=0.177. Generate/validate these on the intended cohort before running; do not fabricate singleton assignments when relatedness is unknown. The runner does not infer ancestry or family relationships automatically.

## Training and evaluation

1. Validate inputs and construct repeated StratifiedGroupKFold partitions. Six-label patterns with cohort count below the outer-fold count are pooled into a rare stratum. The same strata are reused inside outer training. Each split is checked for disjoint families and both classes of every trait. Stratification is approximate; sparse pattern warnings may remain even when all binary traits are evaluable.
2. Within each inner training partition: fit autosomal MAF/MAC/missingness filters; LD prune; fit PCA; run age/PC-adjusted Firth-fallback association tests. Training reprojection is audited. Native training PCs are covariates; projected validation PCs are not RF inputs.
3. Greedily retain at most 25 leads per trait/chromosome separated by 250 kb; pool, sort by P/POS/ID and deduplicate to 50 candidates. A ranks by association; B averages absolute standardized elastic-net coefficients over traits. Mean imputation, scaling and reranking use training rows only. RF uses imputed, unscaled selected dosage features.
4. Evaluate all configured C/K values on inner validation. For each K, B chooses C by mean inner macro-AUC, with smaller-C exact ties. Inner AUCs are rounded to six decimals as in the original worker. Joint sizing chooses the smallest K within the macro and all phenotype margins; fallback is 50. Macro-only sizing is a separate ablation. Fixed-K choices are also retained. The fixed candidate pool cap of 50 and fallback are intentional; this is not a general arbitrary-size feature-selection engine.
5. Refit the complete screening/selection/model pipeline on each outer training partition, then predict the untouched outer test. No outer labels select C or K. Each repeat contributes one prediction per dog and configuration.
6. Export per-trait/macro ROC-AUC, AP, F1 at 0.5, Brier; paired B-minus-A family-bootstrap intervals; within-repeat exact-SNP Jaccard and recurrence. Bootstrap intervals condition on fitted predictions, are pointwise and do not refit models. Repeats reuse the cohort and are not independent replications. Brier differences below zero favour B. Undefined single-class bootstrap AUC/AP draws are omitted with valid-draw counts.

Changing folds, traits, QC, K/C grids, tolerances or RF settings produces a different experiment. New-run results are not expected to equal the published tables. The frozen-output `study-reproduce` command remains separate and expects the original study bundle/schema.

## Outputs and resume

- `inputs/cohort.tsv`, `splits.tsv`, `resolved_config.json`: exact cohort, roles and resolved settings.
- `rXX_oXX_iXX_scan/`: training keeps, QC lists, PCA/association results, projection audit, candidate table, extracted dosages and exact PLINK command/log files.
- `rXX_oXX_iXX_fit/inner_metrics.tsv`: all inner C/K results.
- `rXX_oXX_scan/`: complete outer-training screening.
- `rXX_oXX_fit/`: selected configurations, panels, held-out probabilities and fold-specific `.joblib` RF bundles. Bundles retain selected SNPs, counted alleles, training imputation means and trait order.
- `evaluation/`: `oof_predictions.tsv`, `selected_panels.tsv`, `decisions.tsv`, `metrics.tsv`, `paired_family_bootstrap.tsv`, `stability.tsv`, `recurrence.tsv` and interpretation notes.

Each successful stage has a checksum manifest recording inputs, code, configuration, software and dependencies. `--resume` validates checkpoint outputs and recomputes invalid stages. Do not edit or delete intermediate files while a run is active. An exclusive `.run.lock` prevents overlapping runs; after a crash remove it only after confirming the original process has stopped. New runs refuse nonempty output directories. Changed configuration or code invalidates checkpoints conservatively, potentially requiring a full rerun.

Models are fold-specific research artifacts, **not a final full-cohort deployment model**. There is no automatic best-fold selection or cross-fold majority panel for deployment. Loading joblib files requires trusting their source. Predicting external genotypes also requires the saved SNP order, genome build and counted-allele alignment; this release does not provide an external-cohort prediction CLI.

SHAP, biological gene annotation and manuscript rendering are separate optional analyses. The training pipeline makes no causal/epistasis claims and does not apply a universal six-fold SHAP scaling factor.

## Validation scope

The portable pipeline was exercised end-to-end on the synthetic data with actual PLINK2, including training-only PCA/GWAS, A/B fitting and evaluation. Unit tests cover training-only imputation, family-disjoint splits, phenotype validation and adaptive selection. This does not establish bitwise parity with the original server run, performance on independent breeds or production scalability. Retain original scripts and frozen results for publication provenance.
