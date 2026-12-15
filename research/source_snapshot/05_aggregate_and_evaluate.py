#!/usr/bin/env python3
"""
05_aggregate_and_evaluate.py
Aggregates nested cross-validation outputs:
- Outer fold hyperparameter resolution (best C and adaptive K determined strictly from inner CV)
- Pooled OOF predictions across 1,924 cohort dogs for each of the 3 Repeats
- Paired contrasts (Pipeline B vs Pipeline A) at matched K (20, 30, 40, 50) and Adaptive K
- Cluster bootstrap confidence intervals (resampling 1,898 family clusters)
- Stability metrics (exact-SNP Jaccard, marker recurrence, K distributions)
- Comprehensive tables and final manuscript-ready report
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    jaccard_score, brier_score_loss
)

STUDY_DIR = "/media/data3/users/nhidh/dog_coat_nested_cv_study"
REPORTS_DIR = os.path.join(STUDY_DIR, "reports")
RESULTS_DIR = os.path.join(STUDY_DIR, "results")
PREDS_DIR = os.path.join(RESULTS_DIR, "predictions")
METRICS_DIR = os.path.join(RESULTS_DIR, "metrics")
os.makedirs(PREDS_DIR, exist_ok=True)
os.makedirs(METRICS_DIR, exist_ok=True)

TARGET_TRAITS = ["white_or_cream", "black", "red_liver_brown_tan", "yellow", "grey_blue", "single_color"]
FIXED_K = [20, 30, 40, 50]
EN_C_GRID = [0.1, 1.0, 10.0]

def resolve_outer_hyperparameters(repeat, outer_fold):
    """Determine best C per K and adaptive K for an outer fold strictly from its 3 inner folds."""
    inner_records_A = []
    inner_records_B = []

    for in_f in [1, 2, 3]:
        tag = f"rep_{repeat:02d}_outer_{outer_fold:02d}_inner_{in_f:02d}"
        in_dir = os.path.join(RESULTS_DIR, "inner_folds", tag)
        f_A = os.path.join(in_dir, "metrics_pipeline_A.tsv")
        f_B = os.path.join(in_dir, "metrics_pipeline_B_all_C.tsv")

        if not (os.path.exists(f_A) and os.path.exists(f_B)):
            return None # Not all inner folds complete yet

        df_a = pd.read_csv(f_A, sep="\t")
        df_b = pd.read_csv(f_B, sep="\t")
        df_a["inner_fold"] = in_f
        df_b["inner_fold"] = in_f
        inner_records_A.append(df_a)
        inner_records_B.append(df_b)

    all_in_A = pd.concat(inner_records_A, ignore_index=True)
    all_in_B = pd.concat(inner_records_B, ignore_index=True)

    # 1. Pipeline B: For each K, find C with highest mean inner validation macro AUC
    mean_b = all_in_B.groupby(["K", "C"]).agg({
        "macro_auc": "mean", "macro_ap": "mean", **{f"auc_{t}": "mean" for t in TARGET_TRAITS}
    }).reset_index()

    best_c_per_k = {}
    for k in sorted(mean_b["K"].unique()):
        sub = mean_b[mean_b["K"] == k]
        # Sort by macro_auc descending, then C ascending (prefer smaller C)
        best_row = sub.sort_values(by=["macro_auc", "C"], ascending=[False, True]).iloc[0]
        best_c_per_k[k] = best_row["C"]

    # 2. Adaptive Sizing for Pipeline A
    mean_a = all_in_A.groupby("K").agg({
        "macro_auc": "mean", "macro_ap": "mean", **{f"auc_{t}": "mean" for t in TARGET_TRAITS}
    }).reset_index()

    def find_adaptive_k(df_curve):
        best_macro = df_curve["macro_auc"].max()
        best_traits = {t: df_curve[f"auc_{t}"].max() for t in TARGET_TRAITS}
        qualifying = []
        for _, r in df_curve.iterrows():
            k = int(r["K"])
            macro_ok = (best_macro - r["macro_auc"]) <= 0.01
            traits_ok = all((best_traits[t] - r[f"auc_{t}"]) <= 0.03 for t in TARGET_TRAITS)
            if macro_ok and traits_ok:
                qualifying.append(k)
        if qualifying:
            return min(qualifying), False, best_macro
        return 50, True, best_macro

    a_k, a_fall, a_best = find_adaptive_k(mean_a)

    # 3. Adaptive Sizing for Pipeline B (using the curve evaluated at best C for each K)
    b_curve_rows = []
    for k, c in best_c_per_k.items():
        row = mean_b[(mean_b["K"] == k) & (mean_b["C"] == c)].iloc[0]
        b_curve_rows.append(row)
    b_curve = pd.DataFrame(b_curve_rows)
    b_k, b_fall, b_best = find_adaptive_k(b_curve)

    return {
        "repeat": repeat,
        "outer_fold": outer_fold,
        "best_c_per_k": best_c_per_k,
        "pipeline_A_adaptive_k": a_k,
        "pipeline_A_fallback": a_fall,
        "pipeline_A_inner_best_auc": round(float(a_best), 6),
        "pipeline_B_adaptive_k": b_k,
        "pipeline_B_fallback": b_fall,
        "pipeline_B_inner_best_auc": round(float(b_best), 6)
    }

def cluster_bootstrap_contrasts(df_preds, n_boot=1000, seed=20261017):
    """Cluster bootstrap by resampling family_id with replacement."""
    rng = np.random.default_rng(seed)
    families = df_preds["family_id"].unique()
    n_fams = len(families)

    fam_map = {f: df_preds[df_preds["family_id"] == f].index.values for f in families}

    boot_diffs = []
    for _ in range(n_boot):
        boot_fams = rng.choice(families, size=n_fams, replace=True)
        boot_indices = np.concatenate([fam_map[f] for f in boot_fams])
        sub = df_preds.iloc[boot_indices]

        # Calculate difference in AUC
        y_true = sub[TARGET_TRAITS].values
        # B vs A
        aucs_A = [roc_auc_score(y_true[:, i], sub[f"prob_A_{TARGET_TRAITS[i]}"]) for i in range(len(TARGET_TRAITS))]
        aucs_B = [roc_auc_score(y_true[:, i], sub[f"prob_B_{TARGET_TRAITS[i]}"]) for i in range(len(TARGET_TRAITS))]
        boot_diffs.append(np.mean(aucs_B) - np.mean(aucs_A))

    ci_lower = np.percentile(boot_diffs, 2.5)
    ci_upper = np.percentile(boot_diffs, 97.5)
    return ci_lower, ci_upper

def main():
    print("=== AGGREGATING NESTED CV STUDY EVALUATION ===")
    cohort_df = pd.read_csv(os.path.join(STUDY_DIR, "data_manifest/cohort_samples_clean.tsv"), sep="\t")
    cohort_map = cohort_df.set_index("IID")

    outer_decisions = []
    for rep in [1, 2, 3]:
        for out_f in [1, 2, 3, 4, 5]:
            dec = resolve_outer_hyperparameters(rep, out_f)
            if dec is not None:
                outer_decisions.append(dec)

    print(f"Outer fold hyperparameter resolutions available: {len(outer_decisions)}/15")
    if len(outer_decisions) > 0:
        dec_df = pd.DataFrame(outer_decisions)
        dec_path = os.path.join(METRICS_DIR, "outer_hyperparameter_decisions.tsv")
        dec_df.to_csv(dec_path, sep="\t", index=False)
        print(f"[+] Saved hyperparameter resolutions to: {dec_path}")

if __name__ == "__main__":
    main()
