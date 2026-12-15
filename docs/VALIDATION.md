# Validation

## Docker release integration (2026-12-15)

- GitHub Actions on Linux amd64 downloaded the published v0.3.0 wheel/source assets, verified release SHA256SUMS, and built Docker from the extracted source package.
- Container CLI/version, frozen study-plan resources and `pip check` passed. Container-generated synthetic inputs passed validation and complete A/B reranking training.
- All 360 dogs have complete OOF coverage with disjoint families; 16 saved models reproduce predictions within 1.12e-16 and retain training-only imputation means. K50 predictions agree exactly; signal/scale checks for Elastic Net reranking passed.
- A separate container resumed all 14 stages without retraining. [Successful workflow](https://github.com/HanhNhiDo/gwas-guided-canine-coat-panels/actions/runs/49478312797); evidence is `research/docker_validation_20261215.json`.
- Requires x86_64 AVX2. Docker Desktop/ARM emulation and the full original-cohort training were not tested. See [Docker instructions](DOCKER.md).


## Packaged release 0.3.0 (2026-12-15)

- Fresh Python 3.13 environment installed all six core dependencies at the versions pinned in pyproject.toml; `pip check` passed.
- All 26 regression tests passed, including real PLINK PCA integration, with PLINK2 2.0.0-a.6.33 AVX2 (28 Feb 2026).
- Installed CLI completed the synthetic example (360 dogs, 1,520 variants, six training scans and 16 saved model bundles). Every dog has one OOF prediction per configuration and families remain disjoint.
- Independently reloaded all 16 model bundles: predictions match OOF values within 1.12e-16 and every saved imputation mean matches outer-training data only. A/B K50 probabilities agree exactly.
- Reranking prioritizes a known synthetic signal over noise and preserves that result after rescaling the signal feature. Resume validates and skips all 14 completed stages.
- Built wheel from the source distribution, checked packaged resources/configuration/documentation, installed the release wheel and checked CLI initialization outside the source checkout.
- Source packaging now includes pipeline.yaml and citation metadata. Docker includes study assets and installs core dependencies directly; Docker was unavailable locally at initial packaging; the subsequent Linux Docker validation above passed.
- Machine-readable evidence: `research/release_validation_20261215.json`. Original-cohort retraining and independent biological validation were not performed.


## Portable training 0.3.0 (2026-10-28)

- Regression suite: 25 passed, 1 skipped (historical PLINK PCA test not enabled).
- Actual PLINK2 synthetic integration: 360 dogs, 1,520 variants, 1 repeat × 2 outer × 2 inner folds, six partition scans and 16 saved outer RF model bundles.
- Complete OOF coverage and family separation passed; A/B K50 probabilities agree exactly with deterministic tree summation.
- Saved model predictions reproduced saved OOF values to <=1.12e-16; all saved imputation means matched outer-training data only.
- Resume validated and skipped all 14 completed stages, including evaluation.
- The portable tests also cover training-only imputation, joint phenotype constraints, smaller-C ties, family-disjoint folds, invalid phenotypes and deterministic full-pool prediction.
- Synthetic settings are reduced and are not a scientific validation of the original cohort, independent breeds or large-server scalability.
- Actual dependency/build versions are in `research/portable_validation.json`. Tests used the installed machine environment, not a fresh installation of the pinned dependency versions.

## Frozen-output update 0.2.0


- Current frozen bundle: 3 repeats, each with 1,924 dogs and 1,898 family groups; repeat/IID, label, probability, family-fold and K=50 checks passed.
- Recomputed all 1,000 family bootstrap resamples per repeat from original frozen predictions; no cache imported.
- Tables S0â€“S7 matched manuscript reference tables at absolute/relative tolerance 1e-12: 3 validation rows, 36 aggregate metrics, 216 phenotype rows, 39 contrasts, 36 stability rows, 15 decisions, 2,166 recurrence/annotation rows and 8 reference-gene rows.
- The figure renderer completed: five main figures and two supplementary ROC/PR figures. It does not generate supplementary SHAP or pipeline artwork.
- Regression tests: 21 passed, 1 skipped. The skipped test requires PLINK on PATH and exercises the historical PCA implementation; no current training scan was rerun.
- New tests cover per-K C ties, joint fallback to K=50, macro-only sizing, incomplete inner configurations, invalid scores, frozen design and explicit legacy opt-in.
- Local interpreter/dependencies were the machine's existing scientific environment, not an installation of the historical pinned environment. Original server versions are separately recorded in research/study_provenance.json.
- No public Git push, remote release, raw-data redistribution or full end-to-end training validation was performed.
