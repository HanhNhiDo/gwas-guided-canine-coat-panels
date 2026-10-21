# GWAS-Guided SNP Panels for Canine Coat Phenotypes

A research pipeline that combines genome-wide association studies (GWAS) and machine learning to select compact single-nucleotide polymorphism (SNP) panels, evaluate their predictive performance, and interpret associated loci across multiple canine coat phenotypes.

This repository accompanies **GWAS-Guided Selection and Biological Interpretation of Compact SNP Panels for Multi-Label Canine Coat Phenotypes**, a research project by **Do Hanh Nhi**. It brings the project's data-processing and analysis workflow into a configurable package that other researchers can run with compatible canine data.

## About the research

Canine coat phenotypes provide a useful setting for studying the relationship between genetic variation and visible traits. A small marker panel may retain useful predictive information, but evaluating that panel requires care: ancestry can correlate with both genotype and phenotype, and closely related dogs can make performance estimates overly optimistic if they are split across training and test sets.

The project investigates three questions:

1. **Panel size:** How few GWAS-prioritized SNPs are needed to retain predictive performance across multiple coat phenotypes, within a configured set of candidate panel sizes?
2. **Predictive value:** How do those panels compare with ancestry PCs alone, a larger GWAS panel, and equally sized random or allele-frequency-matched panels?
3. **Biological interpretation:** Which selected markers contribute to predictions, and where do their genomic positions fall relative to canine gene annotations?

The analysis combines family-aware nested cross-validation, training-only GWAS feature selection, multi-output Random Forest models, paired family-clustered bootstrap comparisons, TreeSHAP attribution, and CanFam4 gene annotation.

The original project started from **1,930 dogs with coat-color survey records** and retained **1,924 dogs for phenotype modeling** after curation. Its QC genotype branch retained approximately **10.1 million variants**. These describe the study cohort; sample counts, retained variants, selected SNPs, panel sizes, predictions, and performance are calculated from the inputs to each new run.

## Data source and relationship to this project

The original study used publicly available **Darwin's Ark** data from [Dryad, DOI: 10.5061/dryad.83bk3jb4r](https://doi.org/10.5061/dryad.83bk3jb4r). The deposit provides CanFam4 genotypes for 3,277 dogs and associated phenotype and covariate files. This project analyzed the coat-phenotyped subset and developed the GWAS-guided panel workflow described above.

Relevant source files are:

| Archive | Relevant content |
|---|---|
| `darwins_dogs_genetic_set.zip` | PLINK `.bed`, `.bim`, and `.fam` files with prefix `DarwinsDogs_2024_N-3277_canfam4_gp-0.70_biallelic` |
| `darwins_dogs_gwas_input_files.zip` | Coat-color file `DarwinsArk_13Q_Q243_coat_color_N-1930.tsv` and age covariate file `DarwinsArk_AgeComposed_N-3277.tsv` |

Download instructions, file descriptions, and dataset terms are available in the [Dryad dataset README](https://datadryad.org/dataset/doi:10.5061/dryad.83bk3jb4r#readme).

**Data provenance and analysis provenance are distinct.** Dryad supplies the underlying data. This repository implements the coat-panel research workflow derived from this project's original analysis. The data providers' original GWAS workflow has its own QC rules, covariates, and association models; those should not be assumed to be the same as the methods here.

Raw Dryad survey tables must be curated and converted to the input schema below before running this package. Providing a downloaded archive alone is not sufficient. The original cohort files and trained models are obtained or generated separately from this source package.

## What the pipeline does

```text
Genotypes + prepared phenotypes + age covariates + CanFam4 resources
    |
    +-- Input validation and genotype QC
    +-- LD-pruned marker set and KING-robust relatedness
    +-- Family-aware outer and inner folds
    +-- Training-fitted ancestry PCA and held-out projection
    +-- Inner-training GWAS and phenotype-specific SNP ranking
    +-- Progressive panel sizing using inner validation
    +-- Outer-training GWAS, final panels, and model fitting
    +-- Held-out predictions and genome-wide control panels
    +-- Paired family-clustered bootstrap comparisons
    +-- TreeSHAP, gene annotation, figures, and result tables
```

Each outer fold contains a separate inner cross-validation procedure. GWAS uses only the relevant training samples. Panel size is chosen from inner-validation performance before the corresponding outer test set is evaluated. Family components formed at the configured kinship threshold stay together within each partitioning step.

QC and LD-based marker selection are global unsupervised operations. PCA fitting and supervised SNP selection are performed within training partitions. The default settings and selection details are described below.

### Models compared

Ancestry is represented by principal components (PCs), obtained from principal component analysis (PCA) of genotype data. Minor allele frequency (MAF) describes how common the less frequent allele is in the relevant training samples.

| Model | Predictors | Purpose |
|---|---|---|
| **M1** | Ancestry PCs | Ancestry-only reference |
| **M2** | Compact GWAS-selected SNP panel | Main panel model |
| **M3** | Compact panel plus ancestry PCs | Combined genetic-marker and ancestry model |
| **FULL** | Top 50 GWAS-ranked SNPs | Larger-panel reference |
| **M4** | Genome-wide random SNPs, matched to M2's panel size | Random-panel control |
| **M5** | Genome-wide SNPs matched to the actual M2 panel's training MAFs | Allele-frequency-matched control |

SNP identities and the selected size of M2 can differ between outer folds and datasets. M4 and M5 are evaluated across independently sampled panel seeds.

## Requirements

- **Linux**, or Ubuntu through **WSL2** on Windows.
- **Conda** or a compatible environment manager.
- **PLINK2** on `PATH`, or an executable path supplied in the configuration.
- Compatible canine genotype, phenotype, covariate, and annotation inputs.

The tested environment uses Python 3.10.12 and the dependencies pinned in [environment.yml](environment.yml). The tested PLINK build is **2.0.0-a.6.33LM AVX2 Intel, 28 February 2026**; build provenance is recorded in [resources/PLINK2_BUILD.json](resources/PLINK2_BUILD.json). KING-robust estimation is performed by PLINK2, so no separate KING installation is needed.

Install an appropriate PLINK binary from the [official download page](https://www.cog-genomics.org/plink/2.0/). The exact Linux AVX2 build used for validation is also available in the [official dated archive](https://s3.amazonaws.com/plink2-assets/alpha6/plink2_linux_avx2_20260228.zip). Select a build compatible with your CPU.

For large runs under WSL, keep the environment and analysis outputs on the Linux filesystem where practical. Runtime and storage needs depend strongly on the cohort and variant count; see [Computational resources](#computational-resources).

## Install the terminal command or use Docker

This folder supports two interfaces to the same analysis code:

- **Python CLI:** install the package into the declared environment and run `dog-coat`.
- **Docker:** build an image with Python dependencies and PLINK2 included; supply data and output folders through mounts.

```bash
# After creating/activating the environment described above:
python -m pip install --no-deps .
dog-coat --help
dog-coat example --output demo
dog-coat run --config demo/config.yaml
```

For your own data, start with `dog-coat init --output analysis/config.yaml`, edit the input paths, then use `dog-coat validate` and `dog-coat run` with that config. Customize resources with `--threads`, `--memory-mb`, and `--rf-jobs`, or override any supported config leaf using repeated `--set section.key=value`. Run individual stages with `--until`, or use standalone evaluation, bootstrap, panel-sizing, annotation and plotting commands.

The [terminal command reference](#terminal-command-reference) describes every command, option and checkpoint behavior. The [Docker instructions](#docker-execution) cover builds, mounts, Linux/WSL and PowerShell. **Docker image execution has not been validated on this machine because Docker/Podman is unavailable**; run its documented smoke analysis before treating the container as validated. The default image requires x86_64 with AVX2 support.

## Quick start: run the included example

Open a Linux or WSL terminal in the repository directory, then create the environment:

```bash
conda env create -f environment.yml
conda activate dog-coat
plink2 --version
```

Generate the independent synthetic example and check the installation:

```bash
python examples/make_synthetic.py
PLINK2="$(command -v plink2)" python -m pytest -q tests
```

The explicit `PLINK2` variable enables the real PLINK PCA integration test. Run the complete example:

```bash
bash run_pipeline.sh --config examples/config_example.yaml --check-inputs
bash run_pipeline.sh --config examples/config_example.yaml --dry-run
bash run_pipeline.sh --config examples/config_example.yaml
```

Example results are written to `outputs/synthetic/`.

The example contains **360 synthetic samples, 1,520 variants, six labels, related pairs, sparse missing genotypes, and one missing age**. It exercises every computational stage with a reduced workload: three outer folds, two inner folds, five candidate panel sizes, two control seeds, and 100 bootstrap draws. It uses exact mean-imputed PLINK PCA for the small fixture. The supplied gene annotations are fictional test resources. Example results demonstrate software execution and have no biological interpretation.

## Analyze your own dataset

### 1. Prepare the required inputs

| Input | Required format |
|---|---|
| Genotypes | Matching PLINK `.bed`, `.bim`, and `.fam` files; specify their shared prefix without an extension |
| Phenotypes | Tab-separated table with `IID` and the configured binary traits |
| Covariates | Tab-separated table with `IID` and numeric `Age` |
| Annotation | CanFam4 gene/exon GTF, plain or gzip-compressed |
| Assembly mapping | Matching assembly report mapping sequence accessions to chromosomes |

The six default phenotype columns are:

| Column | Phenotype |
|---|---|
| `white_or_cream` | White or cream coat |
| `black` | Black coat |
| `red_liver_brown_tan` | Red, liver, brown, or tan coat |
| `yellow` | Yellow coat |
| `grey_blue` | Grey or blue coat |
| `single_color` | Single-color coat |

These are **multiple binary labels**, not mutually exclusive classes. Use `1` for an observed positive label and `0` for an observed negative label. Missing or unreported traits must not be converted to negative labels.

IIDs must be unique and match the genotype samples. An optional `FID` column must agree with the genotype FAM file. The optional `model_eligible` column can retain explicitly excluded phenotype records for QC while omitting them from modeling. Missing age is reported and excludes a sample from GWAS, while the sample can remain in the prediction analysis.

The initial supported scope is biallelic variants on canine autosomes 1-38 with CanFam4-compatible coordinates. The original reference annotation assembly was **UU_Cfam_GSD_1.0 / GCF_011100685.1**. Genotype and annotation builds must agree.

See [INPUT_FORMAT.md](INPUT_FORMAT.md) for the exact schemas, eligibility rules, and validation checks. The pipeline expects prepared phenotypes; it does not infer questionnaire semantics or perform genome-build conversion.

### 2. Configure paths and analysis settings

Edit [config.yaml](config.yaml). Replace the example input and reference paths with your own files, and choose a new output directory. For example, replace the corresponding fields with:

```yaml
input:
  genotype_prefix: input/genotypes/cohort
  phenotype_file: input/phenotypes.tsv
  covariate_file: input/covariates.tsv

reference:
  genome_build: CanFam4
  annotation_build: CanFam4
  annotation_file: resources/canfam4/genes.gtf.gz
  assembly_report: resources/canfam4/assembly_report.txt

runtime:
  threads: 4
  memory_mb: 2048
  output_dir: outputs/my_cohort
  plink2: plink2
  min_free_gb: 1
  resume: false
```

This block shows only the fields to replace; keep the remaining sections from the complete configuration. Input and output paths are resolved relative to the configuration file unless they are absolute. The distributed configuration uses JSON formatting, which is valid YAML; either style is accepted.

Adjust the resource settings to your dataset and computer. In particular, the example disk-space floor and PLINK memory budget are not capacity estimates for a full-genome study.

### 3. Validate and run

```bash
bash run_pipeline.sh --config config.yaml --check-inputs
bash run_pipeline.sh --config config.yaml --dry-run
bash run_pipeline.sh --config config.yaml
```

`--check-inputs` checks files, sample identifiers, phenotype encoding, genotype dimensions, covariates, dependencies, and available disk space. It writes an input-validation report. `--dry-run` performs those checks and displays the stage plan without running the analysis.

Fold feasibility is checked after relatedness estimation. The default outer test folds require at least ten positive and ten negative observations for every trait. A dataset that cannot support the configured design fails with an explanation.

### Default research settings

| Component | Default |
|---|---|
| Sample and variant missingness | Maximum 5% |
| Allele-frequency/count QC | MAF at least 0.01 and MAC at least 20 |
| PCA marker pruning | MAF at least 0.05; 500 kb LD window; rÃƒâ€šÃ‚Â² threshold 0.2 |
| Family grouping | KING kinship at least 0.177, connected components |
| Cross-validation | Five outer folds and three inner folds |
| Ancestry covariates | Ten training-fitted PCs plus Age for GWAS |
| Association model | PLINK2 logistic regression with Firth fallback |
| SNP ranking | Phenotype-specific 250 kb distance filtering, followed by union and ID deduplication |
| Panel sizing | Configured K grid in `config.yaml`; macro-AUC tolerance 0.01 and per-trait tolerance 0.03 |
| Random Forest | 150 trees, maximum depth 12, random seed 20261017 |
| Control panels | 20 seeds per method, matched to each fold's selected K |
| Statistical inference | 10,000 paired family-clustered bootstrap draws; 95% intervals |

HWE and heterozygosity are diagnostic outputs rather than automatic exclusion criteria. The distance filter is applied within each phenotype before the lists are merged. The configured significance threshold labels GWAS-prioritized candidates; it does not require every selected SNP to reach genome-wide significance. Primary SNP models use training-mean imputation; historical control models retain zero imputation. Panel sizing selects the smallest K passing both tolerances; if none passes, it explicitly falls back to the smallest macro-passing K (otherwise the macro-AUC maximum). The selection output records whether fallback was needed. The minimum is defined within the configured K grid.

## Resume an analysis or regenerate figures

| Command | Use |
|---|---|
| `bash run_pipeline.sh --config config.yaml --resume` | Continue an interrupted run, reusing validated completed stages |
| `bash run_from_cache.sh --config config.yaml` | Run supported downstream analyses from this run's validated computational caches |
| `bash reproduce_figures.sh --config config.yaml` | Rebuild figures and their result table from validated numerical outputs |

Checkpoints identify the input dataset, configuration, source code, dependencies, and output contents. Missing or incompatible caches are rejected or recomputed according to the selected mode. Cache validation may take time for large files.

A run directory supports one writer at a time. If a process was terminated without cleanup, verify it is no longer running before removing its `.run.lock` file. Files in `.partial` directories are incomplete work, not valid checkpoints.

## Results and interpretation

All results are written beneath `runtime.output_dir`. Important outputs include:

| Location | Content |
|---|---|
| `input_validation.json` | Input checks, sample/variant counts, age completeness, and software versions |
| `qc/`, `relatedness/`, `splits/` | QC reports and retained data, KING estimates, family and fold assignments |
| `pca_*/`, `gwas_*/`, `inner_*/` | Training frequencies and PCA projections, full GWAS results, ranked SNPs, and inner-validation models |
| `k_selection_*/`, `outer_*/` | K-performance curves, selection decisions, final panels, fitted models, held-out predictions, and SHAP results |
| `controls_*/` | Exact random and MAF-matched panels, matching diagnostics, and control predictions |
| `evaluation/` | Aligned pooled predictions, per-trait and macro metrics, panel tables, and fold-level diagnostics |
| `bootstrap/`, `annotation/`, `figures/` | Paired effect estimates and intervals, gene annotations, figures, and result tables |
| `result_summary.json` | Run completion summary, stage fingerprints, software provenance, and bootstrap summaries |

The primary performance summaries use **pooled out-of-fold predictions**. Macro ROC-AUC is the unweighted mean of the per-trait ROC-AUCs. Threshold-dependent metrics use a fixed probability threshold of 0.5. For control methods, each seed produces a pooled metric, and summaries describe the distribution or mean across panel seeds. Mean fold AUC, mean seed AUC, and AUC of averaged probabilities are different quantities.

Bootstrap intervals describe uncertainty conditional on the fitted out-of-fold predictions and sampled control panels. Bootstrap tail fractions are not reported as formal hypothesis-test p-values. TreeSHAP quantifies predictive attribution; gene proximity and SHAP importance do not establish a causal molecular mechanism.

## Computational resources

Full-genome nested analyses are substantially larger than the included example. Under the default six-trait design, the workflow runs 90 inner and 30 outer trait-wise GWAS analyses. Association tables and intermediate files can require hundreds of gigabytes of storage.

Python extracts genotype matrices only for selected panels, but genome-wide variant metadata and frequency matching can still require several gigabytes of RAM. Set `runtime.threads`, `runtime.memory_mb`, and `runtime.min_free_gb` for the intended workload. The memory setting limits PLINK's workspace, not the total memory of every Python operation. Resource settings are not a guarantee of a particular runtime.

## Reproducibility and validation scope

The workflow passed an independent reduced-workload software test using synthetic data. The CLI additionally has focused tests for configuration overrides, checkpoint stops, safe outputs and standalone utilities. These checks do not establish biological replication on another real cohort or completion of every full-scale default setting.

PCA uses training-derived allele frequencies, variance standardization and held-out projection with explicit reconstruction checks. The historical primary models used an older PCA artifact whose exact generator has not been recovered; numerical equivalence with that historical artifact remains **unresolved**. Historical study metrics must not be presented as fresh results from this implementation. The synthetic example tests exact PCA; the research default uses approximate PCA and must pass its runtime reconstruction checks on the intended data.

The reusable method corrects tied-score AUC and matches M5 controls to each fold's actual M2 panel using outer-training allele frequencies. Family-paired bootstrap reports observed effects and 95% percentile intervals conditional on saved OOF predictions. It does not rerun the entire training/selection procedure. See [INPUT_FORMAT.md](INPUT_FORMAT.md) for the separate input specification.

## Citation and data availability

When using this workflow in research, please cite the software and the original dataset. [CITATION.cff](CITATION.cff) provides the current software citation metadata. The accompanying article can be added as the preferred citation when its publication details are available.

**Dataset:** Karlsson, E.; Sohrab, V.; Lord, K. (2025). *Genetic testing predicts appearance but not behavior in dogs*. Dryad. [https://doi.org/10.5061/dryad.83bk3jb4r](https://doi.org/10.5061/dryad.83bk3jb4r).

Obtain the study data from the cited provider and follow the dataset's citation and reuse terms. The included synthetic fixture can be used to verify installation without downloading the original cohort. This repository contains the research workflow and example inputs; original cohort data, private model outputs, and development environments are excluded from the portable source archive.

## License

The code and accompanying documentation in this repository are licensed under the
[MIT License](LICENSE), copyright (c) 2026 Do Hanh Nhi. You may use, modify, and
redistribute the software, including for commercial purposes, subject to retaining
the copyright and license notices. The software is provided without warranty.

The citation request above is separate from the MIT license conditions. The license
applies to the project code and documentation; the Dryad dataset, external reference
resources, and third-party software remain subject to their own licenses and terms.

## Terminal command reference

<details>
<summary>Expand installation, all commands, configuration overrides and standalone utility examples</summary>

`dog-coat` runs the same scientific functions as the shell entry points. Commands are grouped into full-pipeline operations and standalone utilities. All examples below use a Linux/WSL terminal. No original study data are bundled or downloaded automatically.

## Installation

Use Python 3.10. For the tested environment:

```bash
conda env create -f environment.yml
conda activate dog-coat
python -m pip install --no-deps .
dog-coat --version
dog-coat --help
```

Alternatively, inside an existing Python 3.10 virtual environment, `python -m pip install .` installs the direct pinned Python dependencies. PLINK2 must still be installed separately and available on PATH or supplied with `--plink2`. For Docker, see [Docker instructions](#docker-execution); Python and PLINK are installed inside the image.

The public command is `dog-coat`; the Python distribution name is `dog-coat-pipeline`. The installed Python module is `dog_coat` (for example `python -m dog_coat.cli --help`). The version starts at 0.1.0. Legacy `bash run_pipeline.sh --config ...` commands remain available. Use the new CLI for overrides and standalone utilities.

## Start with the independent example

```bash
dog-coat example --output demo
dog-coat doctor --config demo/config.yaml
dog-coat validate --config demo/config.yaml
dog-coat plan --config demo/config.yaml
dog-coat run --config demo/config.yaml
```

`example` creates synthetic genotypes, six binary labels, age covariates, fictional annotation resources and a config. It requires a new or empty directory. This reduced software test uses exact PCA, 3 outer/2 inner folds, 2 control seeds and 100 bootstrap draws; it is not a research-default or biological validation run. Output goes to `demo/results`.

## Start with your data

```bash
dog-coat init --output analysis/config.yaml
# Edit analysis/config.yaml to identify your prepared data and reference files.
dog-coat config --config analysis/config.yaml
dog-coat validate --config analysis/config.yaml
dog-coat run --config analysis/config.yaml
```

`init` writes research defaults and placeholder paths. It does not curate raw surveys, fetch data, infer genome builds or change scientific settings to make inputs pass. The `--force` option explicitly permits replacing an existing configuration file. See [INPUT_FORMAT.md](INPUT_FORMAT.md).

## Pipeline commands

| Command | Purpose | Important behavior |
|---|---|---|
| `init --output FILE` | Create a research-default config | Existing files are protected unless `--force` is supplied |
| `example --output DIR` | Create synthetic data and matching example config | New/empty directory required |
| `config --config FILE` | Print effective config after overrides | Absolute paths; no dataset scan; `--format json` available |
| `doctor --config FILE` | Report Python/library/PLINK versions | No genotype scan; errors if required software is unavailable |
| `validate --config FILE` | Check formats, alignment, labels, resources and disk space | Invokes PLINK version check and writes `input_validation.json`; not a full fold-feasibility test |
| `plan --config FILE` | Print exact ordered stage names | No file checks, training or PLINK execution |
| `stages --config FILE` | Alias for `plan` | Useful before choosing `--until` |
| `run --config FILE` | Execute the complete analysis | Fresh output directory recommended |
| `run --config FILE --until STAGE` | Run prerequisites and stop after a named checkpoint | Success means that stage completed; downstream analysis may be absent |
| `resume --config FILE` | Continue a matching run | Verifies cache content and identity; changed inputs/config/code/software can trigger recomputation |
| `cache --config FILE` | Reuse computational caches and build missing downstream summaries | Required computational stages must already have valid caches |
| `figures --config FILE` | Regenerate pipeline figures | Requires all upstream checkpoints; never launches new GWAS/model training |
| `status --config FILE` | Inspect stage checkpoint presence | Does not validate current input/config identity |
| `status --config FILE --verify` | Verify checkpoint output SHA256 hashes | Reads all recorded outputs; may be expensive |

Ask for command-specific options with `dog-coat COMMAND --help`. For a Python traceback, place `--debug` before the command: `dog-coat --debug run --config config.yaml`.

## Customize without editing YAML

Every command accepting `--config` also accepts these conveniences:

| Option | Configuration field |
|---|---|
| `--genotypes PREFIX` | `input.genotype_prefix` (without `.bed/.bim/.fam`) |
| `--phenotypes FILE` | `input.phenotype_file` |
| `--covariates FILE` | `input.covariate_file` |
| `--annotation FILE` | `reference.annotation_file` |
| `--assembly-report FILE` | `reference.assembly_report` |
| `--output-dir DIR` | `runtime.output_dir` |
| `--plink2 PATH` | `runtime.plink2` |
| `--threads N` | `runtime.threads`, PLINK threads |
| `--memory-mb N` | `runtime.memory_mb`, PLINK workspace |
| `--rf-jobs N` | `random_forest.n_jobs`, RF parallel workers (`-1` means all available) |
| `--traits NAME NAME ...` | `phenotypes.target_traits`, at least two unique binary labels |

Use repeated `--set SECTION.KEY=YAML_VALUE` for any existing configuration leaf. Values are typed; misspelled keys and wrong types fail. Examples:

```bash
dog-coat config --config config.yaml --format json \
  --threads 8 --memory-mb 8192 --rf-jobs 8 \
  --output-dir outputs/sensitivity \
  --set 'validation.kinship_threshold=0.0884' \
  --set 'feature_selection.k_grid=[1, 5, 10, 20, 30, 40, 50]' \
  --set 'pca.components=8' \
  --set 'pca.approximate=false' \
  --set 'random_forest.max_depth=null'
```

`pca.components` overrides automatically update the Age+PC covariate names. The data themselves must support the requested number of PCs and folds. Passing config checks does not guarantee a dataset can support every requested setting.

Precedence: configuration file, then named options, then `--set` values in the supplied order. Relative paths, including command-line path overrides, resolve **against the config directory**, not the terminal working directory. Use absolute paths when moving across directories. A bare PLINK executable name is resolved on PATH.

Quote lists and strings containing spaces. Booleans use `true`/`false`, and an unlimited RF depth uses `null`. Do not use a typo to introduce a new configuration key.

Scientific settings remain explicit. This implementation supports CanFam4, Age+the configured PCs in GWAS, the 5e-8 significance label, the corrected genome-wide control method and 95% bootstrap intervals. It does not offer arbitrary alternative GWAS models, imputation algorithms or confidence levels. Changing supported settings is an analysis choice and requires appropriate validation; CLI flexibility is not evidence of scientific validity. Research defaults use 10,000 bootstrap draws; reduced counts are for software checks, not authoritative inference.

## Run only as far as needed

```bash
dog-coat run --config config.yaml --until qc
dog-coat resume --config config.yaml --until splits
dog-coat stages --config config.yaml
dog-coat resume --config config.yaml --until inner_o1_i1
dog-coat resume --config config.yaml --until k_selection_1
dog-coat resume --config config.yaml --until outer_1
dog-coat resume --config config.yaml
```

Other exact stage names include `relatedness`, `pca_o1_i1`, `gwas_o1_i1`, `pca_o1`, `gwas_o1`, `controls_1`, `evaluation`, `bootstrap`, `annotation`, and `figures`. `plan` generates the complete sequence for the chosen fold counts. `--until` also works with `cache`, provided required computational caches exist. It does not bypass prerequisites or allow selection using a test set.

Keep the same effective config when resuming. Do not turn `runtime.resume` on with an override simply to resume: use the `resume` command, which does not change the config fingerprint. Cache keys include all config values and source hashes, so even resource-setting or packaging-source changes can conservatively invalidate old checkpoints. Previous historical correction outputs are preserved; package updates do not authorize silently treating them as a new analysis.

A run lock prevents simultaneous writers. `status` shows whether the lock exists. After a crash, first verify no analysis process is still using the directory before manually removing a stale `.run.lock`. No automatic unlock/delete command is provided.

## Standalone evaluation and inference

The pipeline writes `evaluation/predictions.npz`. A compatible independent NPZ must use:

- `Y`: complete binary matrix `(samples, traits)` with both classes for every trait.
- One array per model, such as `M2`: probabilities `(samples, traits)`.
- Control arrays may have shape `(seeds, samples, traits)`; metrics are reported per seed and bootstrap estimates their mean AUC, not an ensemble prediction.
- `families`: one nonmissing family/component ID per row, required for bootstrap.
- Optional `IID`: unique IDs aligned with rows. No pickle/object arrays are loaded.

Array alignment must be established by the producer; these files cannot establish phenotype/genotype provenance by themselves.

```bash
dog-coat evaluate --predictions outputs/run/evaluation/predictions.npz \
  --models M1 M2 M3 FULL M4 M5 --out derived/metrics

dog-coat bootstrap --predictions outputs/run/evaluation/predictions.npz \
  --models M2 M5 --replicates 10000 --seed 20261017 --out derived/bootstrap
```

Both commands require a new or empty output directory. `evaluate` writes metrics JSON/TSV, including per-trait AUC in JSON. `bootstrap` writes observed effects, percentile 95% CIs, requested/valid/invalid replicate counts and saved replicate arrays. The original family-paired design and tied-score correction are retained. The standard comparison list is M2ÃƒÂ¢Ã‹â€ Ã¢â‚¬â„¢M1, M3ÃƒÂ¢Ã‹â€ Ã¢â‚¬â„¢M2, FULLÃƒÂ¢Ã‹â€ Ã¢â‚¬â„¢M2, M2ÃƒÂ¢Ã‹â€ Ã¢â‚¬â„¢M4 and M2ÃƒÂ¢Ã‹â€ Ã¢â‚¬â„¢M5, when both arrays are supplied. Arbitrary formal hypothesis tests are not added. Inference is conditional on the saved predictions and does not repeat model/feature selection. No bootstrap tail fraction is labeled a formal p-value.

## Standalone panel sizing, annotation and figures

```bash
dog-coat select-k \
  --metrics outputs/run/inner_o1_i1/metrics.tsv \
  --metrics outputs/run/inner_o1_i2/metrics.tsv \
  --metrics outputs/run/inner_o1_i3/metrics.tsv \
  --traits white_or_cream black red_liver_brown_tan yellow grey_blue single_color \
  --macro-tolerance 0.01 --trait-tolerance 0.03 --out derived/k_fold1

dog-coat annotate --panel outputs/run/outer_1/selected_panel.tsv \
  --annotation references/genes.gtf.gz --assembly-report references/assembly_report.txt \
  --out derived/annotation

dog-coat plot --metrics outputs/run/evaluation/metrics.tsv \
  --curves outputs/run/evaluation/curves.tsv --shap outputs/run/evaluation/shap.tsv \
  --out derived/figures
```

For `select-k`, supply one table per inner fold, each with one row per K, the same grid, `macro_auc`, and `AUC_<trait>` columns. It reports `K`, `fallback`, the averaged curve and constraint flags. If fallback is used, do not claim that every per-trait protection criterion passed. Do not use outer-test metrics as sizing inputs.

For `annotate`, the panel requires `ID`, `#CHROM`, and positive integer `POS`, with CanFam4 coordinates. Annotation uses coordinate overlap/nearest gene; it does not establish causality. `plot` uses the pipeline's table schemas and renders the same three plots. These utilities do not refit SHAP or models.

Standalone utilities write input SHA256 and command arguments in `utility_provenance.json`. They do not modify pipeline checkpoints or automatically replace manuscript results.

## Exit behavior and resource use

Successful commands exit 0; runtime/input failures exit 1; argument syntax errors exit 2. `run --until ...` exits 0 after the requested checkpoint, explicitly reporting that downstream stages may not be complete. Only full completion writes a new `result_summary.json`.

Global QC and pruning remain transductive unsupervised operations; training PCA and supervised selection retain their documented boundaries. Docker/CLI packaging does not change these scientific methods. RAM, disk space and runtime still depend on the dataset. PLINK memory is a workspace limit, not a cap on Python/RF/SHAP memory.

</details>

## Docker execution

<details>
<summary>Expand image build, smoke analysis, data mounts and Windows examples</summary>

This repository includes a Dockerfile so users can build a Linux image containing the CLI, pinned Python dependencies and the dated PLINK2 binary. There is no pre-published registry image: build it from this folder. Docker Engine or Docker Desktop with Linux containers must already be installed.

## Supported build target and verification status

The Dockerfile targets **linux/amd64 (x86_64) with AVX2-capable CPU**, matching the tested Intel AVX2 PLINK build. ARM/Apple Silicon and CPUs without AVX2 are not validated targets. Containerization does not emulate missing CPU instructions automatically in a scientifically validated way.

Docker/Podman is unavailable on the development machine. The CLI and underlying Linux workflow are tested separately, but an actual image build/container run has **not** been validated here. The smoke commands below must pass on a Docker-enabled machine before claiming Docker support is execution-validated. Docker reproducibility does not imply exact historical PCA equivalence or biological validation.

## Build locally

Run in the repository directory:

```bash
docker build --platform linux/amd64 -t dog-coat:0.1.0 .
docker run --rm dog-coat:0.1.0 --version
docker run --rm dog-coat:0.1.0 --help
```

The build downloads PLINK from its official dated archive and checks the extracted binary SHA256 against `resources/PLINK2_BUILD.json`. Nonbinary license/readme files from that archive are retained under `/usr/local/share/licenses/plink2`. Python packages use the recorded full dependency lock. The image includes no research genotypes, saved results, development environments or historical models. Network access is needed during build; prepared-data analysis does not automatically download inputs.

For a different compatible PLINK build, both `--build-arg PLINK2_URL=...` and `--build-arg PLINK2_SHA256=...` are available. The checksum is for the extracted `plink2` binary, not the ZIP. Changing the binary changes the execution environment and requires validation; do not describe it as the default tested build. Upstream software retains its own license terms. Before distributing built images, review upstream redistribution requirements and preserve the relevant notices.

## Run the synthetic smoke analysis

Linux/WSL bash, from the repository directory:

```bash
mkdir -p docker-work
docker run --rm --user "$(id -u):$(id -g)" \
  --mount "type=bind,source=$(pwd)/docker-work,target=/work" \
  dog-coat:0.1.0 example --output /work/demo

docker run --rm --user "$(id -u):$(id -g)" \
  --mount "type=bind,source=$(pwd)/docker-work,target=/work" \
  dog-coat:0.1.0 doctor --config /work/demo/config.yaml

docker run --rm --user "$(id -u):$(id -g)" \
  --mount "type=bind,source=$(pwd)/docker-work,target=/work" \
  dog-coat:0.1.0 run --config /work/demo/config.yaml
```

Results persist at `docker-work/demo/results` after the container exits. The user flag avoids creating root-owned output files on Linux. The bind source must exist before running.

## Run your prepared data

Keep the config and prepared data under a working folder, for example:

```text
work/
  config.yaml
  data/genotypes.bed, genotypes.bim, genotypes.fam
  data/phenotypes.tsv
  data/covariates.tsv
  references/genes.gtf.gz
  references/assembly_report.txt
```

Use config-relative paths such as `data/genotypes` and `references/genes.gtf.gz`, `runtime.plink2: plink2`, and `runtime.output_dir: results/run`. All absolute paths in the config must refer to locations **inside the container**, not Windows drive paths.

```bash
docker run --rm --user "$(id -u):$(id -g)" \
  --mount "type=bind,source=$(pwd)/work,target=/work" \
  dog-coat:0.1.0 validate --config /work/config.yaml

docker run --rm --user "$(id -u):$(id -g)" --cpus 8 --memory 16g \
  --mount "type=bind,source=$(pwd)/work,target=/work" \
  dog-coat:0.1.0 run --config /work/config.yaml \
  --threads 8 --memory-mb 8192 --rf-jobs 8
```

Resource flags must leave enough RAM for Python/RF/SHAP beyond PLINK workspace. Keep the same CLI config overrides on subsequent `resume`, `cache`, and `figures` calls, because they are part of the effective configuration fingerprint. Host and container paths/software may differ, so copying existing host checkpoints into a container is not guaranteed to yield reusable cache identities.

## Read-only inputs and separate outputs

On Linux/WSL, separate mounts can protect inputs. First create `results` on the host and set config paths to `/data/...` with output `/results/run`.

```bash
mkdir -p results
docker run --rm --user "$(id -u):$(id -g)" \
  --mount "type=bind,source=$(pwd)/work,target=/data,readonly" \
  --mount "type=bind,source=$(pwd)/results,target=/results" \
  dog-coat:0.1.0 run --config /data/config.yaml --output-dir /results/run
```

Relative data paths still resolve against `/data/config.yaml`. `validate` writes its report in the output directory, which must be writable.

## Windows PowerShell

Use Docker Desktop with Linux containers and an existing absolute folder path. For example:

```powershell
$coatWork = (Resolve-Path .\work).Path
docker run --rm --mount "type=bind,source=$coatWork,target=/work" dog-coat:0.1.0 validate --config /work/config.yaml
docker run --rm --mount "type=bind,source=$coatWork,target=/work" dog-coat:0.1.0 run --config /work/config.yaml
```

Avoid using bash-only `$(id -u)` syntax in PowerShell. Large WSL analyses usually benefit from Linux-filesystem working directories. No native Windows PLINK binary is embedded in this Linux image.

## Other commands

Everything after `dog-coat:0.1.0` is passed to `dog-coat`, including `--help`, `config`, `plan`, `status`, `resume`, `evaluate`, `bootstrap`, `select-k`, `annotate` and `plot`. Their data and output paths must be visible through mounts. See [terminal command reference](#terminal-command-reference) for schemas, customization and inference limits.

</details>
