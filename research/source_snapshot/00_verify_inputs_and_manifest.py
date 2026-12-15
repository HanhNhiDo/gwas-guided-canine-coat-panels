#!/usr/bin/env python3
"""
00_verify_inputs_and_manifest.py
Verify input files, calculate hashes and metadata, and store manifest.
"""
import os
import sys
import hashlib
import json
import pandas as pd
import numpy as np

STUDY_DIR = "/media/data3/users/nhidh/dog_coat_nested_cv_study"
PROJECT_DIR = "/media/data3/users/nhidh/dog_coat_final_prj"

INPUT_FILES = {
    "sample_qc_bed": os.path.join(PROJECT_DIR, "results/02_sample_qc/sample_qc.bed"),
    "sample_qc_bim": os.path.join(PROJECT_DIR, "results/02_sample_qc/sample_qc.bim"),
    "sample_qc_fam": os.path.join(PROJECT_DIR, "results/02_sample_qc/sample_qc.fam"),
    "coat_color_clean": os.path.join(PROJECT_DIR, "results/11_gwas_preparation/coat_color_clean.tsv"),
    "covariates": os.path.join(PROJECT_DIR, "results/11_gwas_preparation/covariates.tsv"),
    "outer_fold_assignments_historical": os.path.join(PROJECT_DIR, "results/14_nested_validation/01_outer_splits/outer_fold_assignments.tsv")
}

def get_file_info(filepath, compute_full_hash=True):
    sz = os.path.getsize(filepath)
    info = {"path": filepath, "size_bytes": sz, "size_mb": round(sz / (1024 * 1024), 2)}
    
    # For large files (> 500 MB), compute chunked md5 and sha256 or fast sha256
    print(f"Hashing {filepath} ({info['size_mb']} MB)...")
    sha256 = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(16 * 1024 * 1024):
            sha256.update(chunk)
    info["sha256"] = sha256.hexdigest()
    return info

def main():
    print("=== STEP 0: INPUT VERIFICATION & MANIFEST GENERATION ===")
    manifest = {}
    for key, path in INPUT_FILES.items():
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing required input file: {path}")
        manifest[key] = get_file_info(path)
        print(f"  [+] {key}: {manifest[key]['size_mb']} MB | sha256={manifest[key]['sha256'][:16]}...")

    # Load tables
    fam = pd.read_csv(INPUT_FILES["sample_qc_fam"], sep=r"\s+", header=None, names=["FID", "IID", "PID", "MID", "SEX", "PHENO"])
    pheno = pd.read_csv(INPUT_FILES["coat_color_clean"], sep="\t")
    cov = pd.read_csv(INPUT_FILES["covariates"], sep="\t")
    hist_folds = pd.read_csv(INPUT_FILES["outer_fold_assignments_historical"], sep="\t")

    print("\n--- SAMPLE AND COHORT SCOPE AUDIT ---")
    print(f"sample_qc.fam row count: {len(fam)}")
    print(f"coat_color_clean.tsv row count: {len(pheno)}")
    print(f"covariates.tsv row count: {len(cov)}")
    print(f"historical outer_fold_assignments.tsv row count: {len(hist_folds)}")

    assert len(pheno) == 1924, f"Expected 1924 dogs in phenotype, got {len(pheno)}"
    assert len(cov) == 1924, f"Expected 1924 dogs in covariates, got {len(cov)}"
    assert len(hist_folds) == 1924, f"Expected 1924 dogs in historical folds, got {len(hist_folds)}"

    # Check ID alignment
    fam_iids = set(fam["IID"].astype(str))
    pheno_iids = list(pheno["IID"].astype(str))
    cov_iids = list(cov["IID"].astype(str))
    hist_iids = list(hist_folds["IID"].astype(str))

    assert set(pheno_iids).issubset(fam_iids), "Phenotype IIDs not subset of FAM!"
    assert pheno_iids == cov_iids, "Phenotype IIDs and Covariates IIDs out of order!"
    assert pheno_iids == hist_iids, "Phenotype IIDs and Historical folds IIDs out of order!"

    # Excluded from raw sample_qc
    excluded_from_fam = fam_iids - set(pheno_iids)
    print(f"Excluded samples present in sample_qc.fam but omitted from modeling cohort (N=6): {sorted(list(excluded_from_fam))}")

    # Traits audit
    traits = ["white_or_cream", "black", "red_liver_brown_tan", "yellow", "grey_blue", "single_color"]
    trait_stats = {}
    for t in traits:
        assert t in pheno.columns, f"Trait {t} missing from pheno!"
        n_pos = int((pheno[t] == 1).sum())
        n_neg = int((pheno[t] == 0).sum())
        n_na = int(pheno[t].isna().sum())
        assert n_na == 0, f"Trait {t} has missing values!"
        trait_stats[t] = {"pos": n_pos, "neg": n_neg, "prevalence": round(n_pos / len(pheno), 4)}
        print(f"  Trait {t:22s}: Pos = {n_pos:4d} ({trait_stats[t]['prevalence']*100:5.2f}%), Neg = {n_neg:4d}")

    # Covariate Age audit
    age_nonnull = int(cov["Age"].notna().sum())
    age_null = int(cov["Age"].isna().sum())
    print(f"\nAge Covariate: Non-null = {age_nonnull}, Missing/Null = {age_null} (GWAS complete cases = {age_nonnull})")

    # Family components audit
    assert "family_id" in hist_folds.columns, "family_id missing from historical fold assignments!"
    fam_vc = hist_folds["family_id"].value_counts()
    n_unique_fams = hist_folds["family_id"].nunique()
    n_singletons = int((fam_vc == 1).sum())
    n_multi = int((fam_vc > 1).sum())
    print(f"Family Components (KING kinship >= 0.177): {n_unique_fams} unique components.")
    print(f"  Singletons: {n_singletons}, Multi-dog families: {n_multi}, Max family size: {fam_vc.max()}")

    # Save clean cohort metadata
    cohort_df = pheno[["FID", "IID"] + traits].copy()
    cohort_df["Age"] = cov["Age"].values
    cohort_df["family_id"] = hist_folds["family_id"].values
    cohort_tsv = os.path.join(STUDY_DIR, "data_manifest/cohort_samples_clean.tsv")
    cohort_df.to_csv(cohort_tsv, sep="\t", index=False)
    print(f"\nSaved consolidated cohort manifest to: {cohort_tsv}")

    # Save manifest JSON
    manifest_data = {
        "inputs": manifest,
        "cohort_size": len(pheno),
        "excluded_from_fam_qc_count": len(excluded_from_fam),
        "excluded_iids": sorted(list(excluded_from_fam)),
        "traits": trait_stats,
        "age_coverage": {"total": len(cov), "complete": age_nonnull, "missing": age_null},
        "family_structure": {
            "total_families": n_unique_fams,
            "singletons": n_singletons,
            "multi_dog_families": n_multi,
            "max_family_size": int(fam_vc.max())
        }
    }

    manifest_json = os.path.join(STUDY_DIR, "data_manifest/input_manifest.json")
    with open(manifest_json, "w") as f:
        json.dump(manifest_data, f, indent=2)
    print(f"Saved manifest json to: {manifest_json}")

if __name__ == "__main__":
    main()
