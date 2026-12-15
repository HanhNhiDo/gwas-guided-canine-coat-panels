# Compact SNP panels for multi-label canine coat prediction

This repository accompanies **Compact SNP panels for multi-label prediction of canine coat phenotypes: a family-aware nested cross-validation study** by Do Hanh Nhi.

## Figure 1 — Pipeline overview

![Figure 1. Family-aware nested workflow for compact SNP panel selection, including GWAS ordering and Elastic Net reranking.](docs/figures/figure1_pipeline.png)

**Figure 1.** Overview of the analytical workflow for compact SNP panel construction and evaluation. Steps 2–4 are performed within training partitions, with inner validation used to select the configuration. The selected procedure is then refitted on the full outer-training partition before held-out evaluation. This is the figure used in the current manuscript.

## Current research scope

1. **SNP prioritization:** GWAS ordering (A) versus Elastic Net reranking (B) within the same training-derived candidate pool and at matched marker counts.
2. **Compact panel construction:** fixed budgets and phenotype-constrained adaptive sizing, evaluated by aggregate and phenotype-specific predictive performance.
3. **Selection stability:** exact-SNP overlap across training partitions, marker recurrence and post-hoc gene annotation.

TreeSHAP is an **exploratory supplementary analysis of a separate refitted model**. It is not part of OOF evaluation, evidence for the A-vs-B gain, or validation of biological epistasis.

## Published design

| Component | Configuration |
|---|---|
| Analytical cohort | 1,924 dogs; six supplied binary labels |
| Labels | white/cream, black, red/liver/brown/tan, yellow, grey/blue, single-color |
| Validation | 3 repeats × 5 outer folds × 3 inner folds |
| Split seeds | 20261024, 20261025, 20261026 |
| Family grouping | KING threshold 0.177; 1,898 groups in the original cohort |
| QC and PCA | Fitted within each training partition; PCA is for GWAS adjustment |
| GWAS | Six association scans adjusted for age and 10 PCs, Firth fallback |
| Candidates | Physical-distance pruning at 250 kb; pooled top 50 |
| A | GWAS ordering |
| B | Six independent standardized Elastic Net logistic models; mean absolute coefficient ranking |
| Elastic Net | C ∈ {0.1, 1, 10}; l1_ratio=0.5; SAGA |
| Predictor | Multi-output RF, 150 trees, depth 12, seed 20261017 |
| Fixed K | 20, 30, 40, 50 |
| Adaptive K | Full 18-value grid; macro tolerance 0.01, per-trait tolerance 0.03; fallback 50 |
| Ablation | Macro-only sizing |
| Inference | 1,000 paired family-cluster bootstrap resamples, seed 20261017; conditional on predictions |

The supplied white/cream grouping and single-color label are retained. Labels are not mutually exclusive. Six samples were excluded by the documented phenotype consistency rule; age missingness affects GWAS complete cases, not OOF membership. Thresholds and the candidate cap are design choices, not proven optimal or clinical margins. Exact-SNP stability does not measure LD-block stability.

Source data: Darwin’s Ark, [Dryad DOI 10.5061/dryad.83bk3jb4r](https://doi.org/10.5061/dryad.83bk3jb4r). Original genotype data, individual OOF predictions, fitted models and cohort files are not redistributed in this repository.

## Install the packaged release

Download the wheel from [release v0.3.0](https://github.com/HanhNhiDo/compact-snp-panels/releases/tag/v0.3.0), then install it in a fresh Python 3.10–3.13 environment:

```bash
python -m pip install dog_coat_pipeline-0.3.0-py3-none-any.whl
dog-coat --version
dog-coat study-init --output pipeline.yaml
```

Install PLINK2 separately and set its path in the generated YAML. The release also includes a source distribution with documentation, tests and Dockerfile. To run in Docker, build with `docker build -t dog-coat:0.3.0 .`, then mount your prepared inputs/configuration at `/work` and invoke `study-run --config /work/pipeline.yaml`. Docker uses the core pinned dependencies; SHAP remains an optional legacy extra. The published source package passed a full synthetic Docker reranking run on Linux amd64, including model checks and resume. See [Docker instructions and validation](docs/DOCKER.md).

## Run on your own prepared cohort

The portable `study-run` command performs actual repeated nested-CV training using PLINK2 and scikit-learn. It accepts new cohorts; it does not require the original 1,924 dogs or stored GWAS outputs.

```bash
python -m pip install .
dog-coat study-init --output pipeline.yaml
# Edit input paths and PLINK2 location in pipeline.yaml.
dog-coat study-validate --config pipeline.yaml
dog-coat study-run --config pipeline.yaml
# Continue an interrupted run with validated checkpoints:
dog-coat study-run --config pipeline.yaml --resume
```

Inputs: PLINK BED/BIM/FAM, complete binary phenotype TSV, age TSV, and explicit family assignments. Paths resolve relative to the configuration file. See [the user guide](docs/PORTABLE_PIPELINE.md) for schemas, outputs, assumptions and a complete synthetic example.

## Reproduce the frozen manuscript outputs

**Frozen-output commands** validate the original frozen-output bundle, reproduce the manuscript's corrected numerical analyses/figures, and apply the current inner C/K selection rule. These frozen-output commands do not retrain models. Use `study-run` for new training.

```bash
python -m pip install .
dog-coat study-plan
dog-coat study-check --bundle /path/to/full_study_3repeats_20261025
dog-coat study-reproduce --bundle /path/to/full_study_3repeats_20261025 --out outputs/current_study --figures
```

From a source checkout, `python -m src.cli` can replace `dog-coat`.

The output directory must be new or empty. `study-reproduce` recomputes the 1,000-resample conditional bootstrap and can take time, but performs no genotype scanning or model training. It writes tables, corrected contrasts, input hashes and scope records. Optional figures reproduce the five main result figures and two supplementary prediction curves. Pipeline artwork and the separately audited SHAP figure are manuscript assets, not regenerated by this command.

Required frozen inputs:
- `pooled_oof_predictions_all_repeats.tsv`
- `selected_panel_manifest_all_repeats.tsv`
- `adaptive_decisions_all_repeats.tsv`

The bundle is verified for unique repeat/IID rows, matching labels, family separation, probability ranges and the identical K=50 reference. Passing these checks is not proof of leakage-free training.

To apply selection to saved inner metrics:

```bash
dog-coat study-select --metrics inner_metrics.tsv --pipeline B --rule joint --out outputs/selection
```

Input: `inner_fold`, `K`, `macro_auc`, six `AUC_<trait>` columns, and `C` for B. Supply all three inner folds, the full K grid in `study_config.json` and all three C values for B. Saved metrics are rounded to six decimals; C ties favor smaller C. The rule returns K=50 when no joint-qualified K exists. Use `--rule macro_only` for the ablation. This utility is separate from the historical `select-k` command.

## Training source and reproducibility boundary

`research/source_snapshot/` preserves the server training/split/audit source. It contains server-specific paths and expects original genotype inputs, cohort/family manifests and split files. It is **not a portable one-command training implementation**. Do not run the old orchestrator or synthesis script blindly against a new directory.

In particular, the historical synthesis snapshot contains the pre-correction bootstrap implementation. The manuscript used the exact tied-score correction now packaged in `src/study_assets/build_results.py`; use `study-reproduce` for published inference. Original snapshots are retained for provenance, not silently rewritten.

The original server versions are recorded in `research/study_provenance.json`. `environment.yml` and pinned package dependencies describe the historical reusable implementation, not that server environment. Local verification of current-study postprocessing is recorded in `docs/VALIDATION.md`. Do not infer bitwise retraining reproducibility across environments.

`study_config.json` records the frozen scientific design; it is not an input accepted by the historical `run --config` command. `study-plan` displays the packaged copy of that design. Genome-wide QC/PCA/GWAS, split generation and all data preparation must follow the study snapshot rather than the legacy workflow below.

## Findings and limits

At K=20 and K=30, B increased mean macro-AUC by 0.0138 and 0.0111. At K=30, exact-SNP Jaccard decreased from 0.2473 (A) to 0.1764 (B). AP and F1 gains were less consistent. A nearby AUC estimate for B30 versus the 50-marker reference does not establish equivalence. Inner sizing constraints do not guarantee outer-test performance. Three repeats reuse one cohort and do not establish generalization to unseen breeds.

No single final SNP list is implied by averages across fold-specific panels. Gene proximity and recurrence are not causal validation.

## Supplementary SHAP

The post-hoc model uses candidates from repeat 1 outer fold 1, reranks on the full aligned cohort with fixed C=1 and selects 30 SNPs. SHAP 0.52.0 outputs were rescaled together with their baselines by six after numerical verification for that saved model. This is attribution rescaling, not predictive probability calibration and not a universal correction for SHAP. The two dosage markers were checked against source BED/BIM/FAM and had no missing genotypes. See `research/shap_local_validation.json` and the original supplementary archive for full arrays and plotting data.

## Historical workflow — explicit opt-in

Install `pip install ".[legacy]"` (or use the preserved environment.yml) before running historical commands that compute SHAP.

Version 0.1 implemented M1–M5/FULL, global unsupervised QC, a different sizing fallback and fold-wise SHAP. It does **not** implement the current manuscript design. It remains available for compatibility:

```bash
dog-coat run --legacy --config config.yaml
```

`run`, `resume`, `cache` and `figures` require `--legacy`. The old config/example and remaining standalone utilities retain their historical semantics. See [legacy documentation](docs/LEGACY_WORKFLOW.md). The legacy Docker environment is not a record of the final study server.

## Repository map

- `src/portable.py`: configurable repeated nested-CV training and evaluation.
- `pipeline.yaml`: portable training configuration (edit paths).
- `src/study.py`: frozen-study CLI validation and selection.
- `src/study_assets/`: manuscript postprocessing and annotation resources.
- `research/source_snapshot/`: original server scripts; read provenance before use.
- `research/published_tables/`: frozen aggregate manuscript tables for comparison.
- `research/*provenance.json`: original execution/source records.
- `docs/MIGRATION.md`: differences from the historical workflow.
- `docs/VALIDATION.md`: tested functionality and limits.
- `tests/`: current-study and historical software regression tests.

No LaTeX files are required to execute these analyses. Citation metadata is in `CITATION.cff`; no article DOI or public release DOI has been invented.
