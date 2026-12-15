> This file describes the historical genotype-training interface. For current-study frozen-output inputs and commands see README.md; study_config.json is not a legacy run configuration.

# Input specification

All input paths are configurable and relative to the YAML configuration file unless absolute. JSON-formatted configuration examples are valid YAML. The genotype prefix names three matching `.bed`, `.bim` and `.fam` files. BED must be SNP-major with dimensions matching BIM/FAM. BIM has chromosome, unique ID, genetic distance, positive 1-based position, A1 and A2. Initial support is biallelic canine autosomes 1..38 (optionally `chr`-prefixed); indels are retained when valid. FAM has six PLINK fields. IID must be unique across families; FID is preserved. Do not reorder or replace one member of a PLINK fileset independently.

Phenotype TSV header:

```text
IID white_or_cream black red_liver_brown_tan yellow grey_blue single_color
```

Use literal tabs between fields. Each phenotype must be an observed integer 0 or 1. Missing, ambiguous or unobserved traits must not be encoded as 0. Provide complete eligible samples only. FID is optional and, if supplied, must agree with FAM. Additional columns are ignored. Trait names can be configured, but semantics must be documented by the researcher. At least two traits are needed by the current native multi-output implementation. This release does not infer phenotype semantics from raw questionnaire columns.

The optional `model_eligible` column explicitly distinguishes QC-only subjects (0) from modeled subjects (1, the default). QC-only records may have missing trait values, remain in global QC/LD/KING, and are excluded from all model splits. This supports the original unlisted-only-color exclusions without interpreting missing labels as negatives. Raw questionnaire interpretation is the researcher’s responsibility; the original questionnaire source is not bundled.

Covariate TSV header:

```text
IID Age
```

Supply every phenotype IID exactly once. Age must be numeric and nonnegative; literal NA is allowed and reported. GWAS omits age-incomplete samples; models do not use Age as a predictor. Do not add sex or other covariates without a documented scientific amendment. The pipeline creates PC1..PC10 per training split and supplies Age plus these PCs to PLINK.

Reference resources: CanFam4 / UU_Cfam_GSD_1.0 gene/exon GTF (plain or gzip) and its matching NCBI assembly report. The original reference accession was GCF_011100685.1. The assembly report maps RefSeq accessions to canine chromosomes. GTF gene attributes may use `gene`, `gene_name` or `gene_id`; overlapping genes and nearest distances are derived from supplied coordinates, not SNP ID text. The caller must verify genotype and annotation assembly provenance. The synthetic reference is deliberately fictional and must never be used for real annotation.

Validation rejects missing files, duplicated IDs, mismatched sample identifiers, invalid labels, incorrect BED dimensions and unsupported chromosome scope. Fold-specific class and family feasibility is checked after KING. Rare phenotype-pattern strata are pooled following the original splitting algorithm, not a new multilabel optimizer.
