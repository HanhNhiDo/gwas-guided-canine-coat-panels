# 0.2.0 — Align repository with the repeated-study manuscript

- Updated research questions, title/citation and documentation.
- Added current frozen design, provenance, server source snapshots and aggregate reference tables.
- Added study-plan/check/select/reproduce commands.
- Current selection uses per-K inner C selection and K=50 joint fallback.
- Added exact-tie manuscript postprocessing with input/output paths supplied by the CLI.
- Guarded historical training commands behind --legacy; retained old documentation/code.
- Kept SHAP supplementary and separate from OOF performance.
- No original genotype data or per-dog predictions are bundled; no original training rerun.

## 0.3.0 — portable training

- Add `study-init`, `study-example`, `study-validate`, and `study-run --resume`.
- Accept prepared PLINK genotypes, binary traits, age and supplied family groups.
- Fit training-only repeated nested-CV A/B pipelines and export OOF metrics, bootstrap comparisons, panels and stability.
- Keep historical workflows and frozen manuscript reproduction distinct.
- Keep SHAP optional; do not infer a final deployment model from outer folds.

### 0.3.0 release packaging — 2026-12-15

- Publish the portable GWAS-ordering versus Elastic Net reranking pipeline as installable wheel and source distribution.
- Include the portable YAML configuration, study assets and citation metadata in the appropriate distributions.
- Fix Docker context exclusions for study assets and install the core pinned dependencies without requiring legacy SHAP.
- Verify all 26 tests and an installed-package PLINK2 synthetic run with resume and saved-model checks using the pinned core dependencies.
