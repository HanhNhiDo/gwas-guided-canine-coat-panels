#!/usr/bin/env python3
"""
03_scan_worker.py
Executes a single training scan (either inner fold or outer fold):
- Strict zero-leakage training-specific QC, PCA, Reprojection, GWAS, Physical Pruning, ML
- Checkpoint/resume verification
- Threading and memory controls to support 2 parallel workers (6 threads each = 12 CPUs)
"""
import os
import sys
import time
import json
import gzip
import shutil
import argparse
import subprocess
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score, average_precision_score, f1_score,
    jaccard_score, brier_score_loss
)

STUDY_DIR = "/media/data3/users/nhidh/dog_coat_nested_cv_study"
PROJECT_DIR = "/media/data3/users/nhidh/dog_coat_final_prj"
PLINK2 = "/media/data3/users/nhidh/canine-pigmentation/tools/plink2"

RAW_BFILE = os.path.join(PROJECT_DIR, "results/02_sample_qc/sample_qc")
PHENO_FILE = os.path.join(PROJECT_DIR, "results/11_gwas_preparation/coat_color_clean.tsv")
COVAR_FILE = os.path.join(PROJECT_DIR, "results/11_gwas_preparation/covariates.tsv")

TARGET_TRAITS = ["white_or_cream", "black", "red_liver_brown_tan", "yellow", "grey_blue", "single_color"]
K_GRID = [1, 5, 10, 15, 20, 25, 27, 30, 32, 35, 37, 40, 42, 44, 46, 48, 49, 50]
EN_C_GRID = [0.1, 1.0, 10.0]

def run_cmd(cmd, log_prefix):
    log_file = f"{log_prefix}.log"
    t0 = time.perf_counter()
    with open(log_file, "w") as f_out:
        proc = subprocess.run(cmd, stdout=f_out, stderr=subprocess.STDOUT, text=True)
    t1 = time.perf_counter()
    if proc.returncode != 0:
        with open(log_file, "r") as f_out:
            err_msg = f_out.read()[-1500:]
        raise RuntimeError(f"Command failed (code {proc.returncode}): {' '.join(cmd[:8])}\n{err_msg}")
    return t1 - t0

def execute_scan(repeat, outer_fold, inner_fold=None, threads=6, memory_mb=14000):
    is_inner = (inner_fold is not None)
    if is_inner:
        tag = f"rep_{repeat:02d}_outer_{outer_fold:02d}_inner_{inner_fold:02d}"
        scan_dir = os.path.join(STUDY_DIR, "results/inner_folds", tag)
        train_samples = os.path.join(STUDY_DIR, f"splits/repeat_{repeat:02d}/outer_{outer_fold:02d}/inner_{inner_fold:02d}/train_samples.tsv")
        eval_samples = os.path.join(STUDY_DIR, f"splits/repeat_{repeat:02d}/outer_{outer_fold:02d}/inner_{inner_fold:02d}/val_samples.tsv")
        eval_role = "val"
    else:
        tag = f"rep_{repeat:02d}_outer_{outer_fold:02d}"
        scan_dir = os.path.join(STUDY_DIR, "results/outer_folds", tag)
        train_samples = os.path.join(STUDY_DIR, f"splits/repeat_{repeat:02d}/outer_{outer_fold:02d}/train_samples.tsv")
        eval_samples = os.path.join(STUDY_DIR, f"splits/repeat_{repeat:02d}/outer_{outer_fold:02d}/test_samples.tsv")
        eval_role = "test"

    os.makedirs(scan_dir, exist_ok=True)
    completion_marker = os.path.join(scan_dir, "SCAN_COMPLETED.json")

    # Checkpoint check
    if os.path.exists(completion_marker):
        try:
            with open(completion_marker) as f:
                chk = json.load(f)
            if chk.get("status") == "SUCCESS":
                print(f"[*] Scan {tag} already completed. Skipping (checkpoint verified).")
                return chk
        except Exception:
            pass

    print(f"\n{'='*80}\nSTARTING SCAN: {tag} ({'INNER' if is_inner else 'OUTER'})\n{'='*80}")
    t0_scan = time.perf_counter()
    timings = {}

    tr_df = pd.read_csv(train_samples, sep=r"\s+", header=None, names=["FID", "IID"])
    ev_df = pd.read_csv(eval_samples, sep=r"\s+", header=None, names=["FID", "IID"])
    print(f"Train samples: {len(tr_df)} | Eval ({eval_role}) samples: {len(ev_df)}")

    # 1. Variant QC
    qc_prefix = os.path.join(scan_dir, "train_qc")
    snplist_file = f"{qc_prefix}.snplist"
    if not (os.path.exists(snplist_file) and os.path.getsize(snplist_file) > 1000):
        cmd_qc = [
            PLINK2,
            "--bfile", RAW_BFILE,
            "--keep", train_samples,
            "--autosome",
            "--maf", "0.01",
            "--mac", "20",
            "--geno", "0.05",
            "--dog",
            "--threads", str(threads),
            "--memory", str(memory_mb),
            "--write-snplist",
            "--out", qc_prefix
        ]
        timings["qc_sec"] = run_cmd(cmd_qc, qc_prefix)
    with open(snplist_file) as f:
        n_qc_snps = sum(1 for _ in f)
    print(f"  [+] QC-passed SNPs: {n_qc_snps:,}")

    # 2. LD Prune & PCA
    prune_prefix = os.path.join(scan_dir, "train_ld_prune")
    prune_in_file = f"{prune_prefix}.prune.in"
    if not (os.path.exists(prune_in_file) and os.path.getsize(prune_in_file) > 1000):
        cmd_prune = [
            PLINK2,
            "--bfile", RAW_BFILE,
            "--keep", train_samples,
            "--extract", snplist_file,
            "--maf", "0.05",
            "--indep-pairwise", "500kb", "0.2",
            "--dog",
            "--threads", str(threads),
            "--memory", str(memory_mb),
            "--out", prune_prefix
        ]
        timings["ld_prune_sec"] = run_cmd(cmd_prune, prune_prefix)

    freq_prefix = os.path.join(scan_dir, "train_freq")
    afreq_file = f"{freq_prefix}.afreq"
    if not os.path.exists(afreq_file):
        cmd_freq = [
            PLINK2,
            "--bfile", RAW_BFILE,
            "--keep", train_samples,
            "--extract", prune_in_file,
            "--dog",
            "--freq",
            "--threads", str(threads),
            "--memory", str(memory_mb),
            "--out", freq_prefix
        ]
        timings["freq_sec"] = run_cmd(cmd_freq, freq_prefix)

    pca_prefix = os.path.join(scan_dir, "train_pca")
    allele_wts_file = f"{pca_prefix}.eigenvec.allele"
    eigenvec_file = f"{pca_prefix}.eigenvec"
    if not os.path.exists(allele_wts_file):
        cmd_pca = [
            PLINK2,
            "--bfile", RAW_BFILE,
            "--keep", train_samples,
            "--extract", prune_in_file,
            "--dog",
            "--pca", "10", "allele-wts",
            "--threads", str(threads),
            "--memory", str(memory_mb),
            "--out", pca_prefix
        ]
        timings["pca_sec"] = run_cmd(cmd_pca, pca_prefix)

    # Reprojection & Projection
    reproj_prefix = os.path.join(scan_dir, "train_reproj")
    if not os.path.exists(f"{reproj_prefix}.sscore"):
        cmd_reproj = [
            PLINK2,
            "--bfile", RAW_BFILE,
            "--keep", train_samples,
            "--dog",
            "--threads", str(threads),
            "--read-freq", afreq_file,
            "--score", allele_wts_file, "2", "6", "header-read", "variance-standardize",
            "--score-col-nums", "7-16",
            "--out", reproj_prefix
        ]
        timings["reproj_sec"] = run_cmd(cmd_reproj, reproj_prefix)

    # Audit PCA Calibration
    ev_raw = pd.read_csv(eigenvec_file, sep=r"\s+")
    ev_raw.columns = [c.replace("#", "") for c in ev_raw.columns]
    ev_raw["IID"] = ev_raw["IID"].astype(str)

    sc_raw = pd.read_csv(f"{reproj_prefix}.sscore", sep=r"\s+")
    sc_raw.columns = [c.replace("#", "") for c in sc_raw.columns]
    sc_raw["IID"] = sc_raw["IID"].astype(str)

    m_pca = ev_raw.merge(sc_raw, on="IID")
    pca_audit = []
    for pc_i in range(1, 11):
        r = np.corrcoef(m_pca[f"PC{pc_i}"], m_pca[f"PC{pc_i}_AVG"])[0, 1]
        assert abs(r) > 0.999, f"PC{pc_i} reprojection correlation failed: {r}"
        slope, intercept = np.polyfit(m_pca[f"PC{pc_i}_AVG"], m_pca[f"PC{pc_i}"], 1)
        pca_audit.append({"PC": f"PC{pc_i}", "pearson_r": round(float(r), 8), "slope": round(float(slope), 8), "intercept": round(float(intercept), 8)})
    pd.DataFrame(pca_audit).to_csv(os.path.join(scan_dir, "pca_calibration_audit.tsv"), sep="\t", index=False)

    # Project eval samples
    eval_proj_prefix = os.path.join(scan_dir, "eval_proj")
    if not os.path.exists(f"{eval_proj_prefix}.sscore"):
        cmd_eval_proj = [
            PLINK2,
            "--bfile", RAW_BFILE,
            "--keep", eval_samples,
            "--dog",
            "--threads", str(threads),
            "--read-freq", afreq_file,
            "--score", allele_wts_file, "2", "6", "header-read", "variance-standardize",
            "--score-col-nums", "7-16",
            "--out", eval_proj_prefix
        ]
        timings["eval_proj_sec"] = run_cmd(cmd_eval_proj, eval_proj_prefix)

    # 3. Covariates & Full Autosome 6-Trait GWAS
    cov_all = pd.read_csv(COVAR_FILE, sep="\t")
    cov_all["IID"] = cov_all["IID"].astype(str)
    tr_cov = ev_raw[["FID", "IID"] + [f"PC{i}" for i in range(1, 11)]].merge(cov_all[["IID", "Age"]], on="IID")
    tr_cov_file = os.path.join(scan_dir, "train_covariates.tsv")
    tr_cov.to_csv(tr_cov_file, sep="\t", index=False, na_rep="NA")

    gwas_prefix = os.path.join(scan_dir, "gwas")
    gwas_done = all(os.path.exists(f"{gwas_prefix}.{t}.glm.logistic.hybrid") or os.path.exists(f"{gwas_prefix}.{t}.glm.logistic.hybrid.gz") for t in TARGET_TRAITS)
    if not gwas_done:
        cmd_gwas = [
            PLINK2,
            "--bfile", RAW_BFILE,
            "--keep", train_samples,
            "--extract", snplist_file,
            "--dog",
            "--pheno", PHENO_FILE,
            "--pheno-name"
        ] + TARGET_TRAITS + [
            "--covar", tr_cov_file,
            "--covar-variance-standardize",
            "--1",
            "--glm", "firth-fallback", "hide-covar",
            "--memory", str(memory_mb),
            "--threads", str(threads),
            "--out", gwas_prefix
        ]
        timings["gwas_sec"] = run_cmd(cmd_gwas, gwas_prefix)

    # 4. Phenotype-Wise Physical Pruning Candidate Selection
    top50_path = os.path.join(scan_dir, "top50_candidates.tsv")
    if not os.path.exists(top50_path):
        t0_cand = time.perf_counter()
        all_leads = []
        for trait in TARGET_TRAITS:
            gwas_file = f"{gwas_prefix}.{trait}.glm.logistic.hybrid"
            if not os.path.exists(gwas_file) and os.path.exists(f"{gwas_file}.gz"):
                gwas_file = f"{gwas_file}.gz"
            df_g = pd.read_csv(
                gwas_file,
                sep="\t",
                usecols=['#CHROM', 'POS', 'ID', 'P', 'ERRCODE']
            )
            df_g = df_g[df_g['P'].notna() & (df_g['ERRCODE'] == '.')].copy()

            for chrom, grp in df_g.groupby('#CHROM'):
                sorted_grp = grp.sort_values(by=['P', 'POS', 'ID'], ascending=[True, True, True])
                chosen_pos = []
                for _, row in sorted_grp.iterrows():
                    pos = int(row['POS'])
                    if all(abs(pos - p) >= 250_000 for p in chosen_pos):
                        chosen_pos.append(pos)
                        r_dict = row.to_dict()
                        r_dict['SOURCE_TRAIT'] = trait
                        all_leads.append(r_dict)
                        if len(chosen_pos) >= 25:
                            break

        comb_df = pd.DataFrame(all_leads).sort_values(by=['P', 'POS', 'ID'], ascending=[True, True, True])
        top50_df = comb_df.drop_duplicates(subset=['ID']).head(50).copy()
        top50_df['RANK_GWAS'] = np.arange(1, len(top50_df) + 1)
        top50_df.to_csv(top50_path, sep="\t", index=False)
        timings["cand_sec"] = time.perf_counter() - t0_cand
        print(f"  [+] Selected Top 50 candidates panel. Saved to: {top50_path}")

        # Compress GWAS hybrid files with gzip to save disk space
        for trait in TARGET_TRAITS:
            f_orig = f"{gwas_prefix}.{trait}.glm.logistic.hybrid"
            if os.path.exists(f_orig) and not os.path.exists(f"{f_orig}.gz"):
                subprocess.run(["gzip", "-1", f_orig], check=True)
    else:
        top50_df = pd.read_csv(top50_path, sep="\t")

    # 5. Dosage extraction for Top 50
    snp_extract_file = os.path.join(scan_dir, "top50_snps_extract.txt")
    top50_snps = list(top50_df['ID'])
    with open(snp_extract_file, "w") as f:
        for s in top50_snps:
            f.write(f"{s}\n")

    dosage_prefix = os.path.join(scan_dir, "top50_dosage")
    if not os.path.exists(f"{dosage_prefix}.raw"):
        cmd_dosage = [
            PLINK2,
            "--bfile", RAW_BFILE,
            "--dog",
            "--extract", snp_extract_file,
            "--export", "A",
            "--threads", str(min(4, threads)),
            "--out", dosage_prefix
        ]
        timings["dosage_sec"] = run_cmd(cmd_dosage, dosage_prefix)

    raw_df = pd.read_csv(f"{dosage_prefix}.raw", sep=r"\s+")
    raw_df["IID"] = raw_df["IID"].astype(str)
    raw_df = raw_df.set_index("IID")

    raw_cols = list(raw_df.columns[5:])
    ordered_cols = []
    for s in top50_snps:
        m = [c for c in raw_cols if c == s or c.startswith(f"{s}_")]
        assert len(m) > 0, f"Missing SNP {s} in raw dosage file"
        ordered_cols.append(m[0])

    tr_iids = tr_df["IID"].astype(str).tolist()
    ev_iids = ev_df["IID"].astype(str).tolist()

    pheno_full = pd.read_csv(PHENO_FILE, sep="\t")
    pheno_full["IID"] = pheno_full["IID"].astype(str)
    pheno_full = pheno_full.set_index("IID")

    X_tr_raw = raw_df.loc[tr_iids, ordered_cols].copy()
    X_ev_raw = raw_df.loc[ev_iids, ordered_cols].copy()

    # Impute missing using training means
    tr_means = X_tr_raw.mean(axis=0)
    X_tr = X_tr_raw.fillna(tr_means).values
    X_ev = X_ev_raw.fillna(tr_means).values

    Y_tr = pheno_full.loc[tr_iids, TARGET_TRAITS].values
    Y_ev = pheno_full.loc[ev_iids, TARGET_TRAITS].values

    # 6. Pipeline A (GWAS Order -> RF)
    t0_rf_a = time.perf_counter()
    pipe_a_records = []
    pipe_a_prob_dict = {}

    for k in K_GRID:
        rf = RandomForestClassifier(n_estimators=150, max_depth=12, random_state=20261017, n_jobs=threads)
        rf.fit(X_tr[:, :k], Y_tr)
        proba = np.column_stack([p[:, 1] for p in rf.predict_proba(X_ev[:, :k])])
        pipe_a_prob_dict[k] = proba

        aucs = [roc_auc_score(Y_ev[:, i], proba[:, i]) for i in range(len(TARGET_TRAITS))]
        aps = [average_precision_score(Y_ev[:, i], proba[:, i]) for i in range(len(TARGET_TRAITS))]
        macro_f1 = f1_score(Y_ev, (proba >= 0.5).astype(int), average='macro', zero_division=0)

        rec = {
            "pipeline": "A_GWAS", "K": k, "C": None,
            "macro_auc": round(np.mean(aucs), 6),
            "macro_ap": round(np.mean(aps), 6),
            "macro_f1": round(macro_f1, 6)
        }
        for idx, t in enumerate(TARGET_TRAITS):
            rec[f"auc_{t}"] = round(aucs[idx], 6)
            rec[f"ap_{t}"] = round(aps[idx], 6)
        pipe_a_records.append(rec)
    timings["pipe_a_rf_sec"] = time.perf_counter() - t0_rf_a
    pipe_a_df = pd.DataFrame(pipe_a_records)

    # 7. Pipeline B (Elastic Net Reranking -> RF)
    t0_rf_b = time.perf_counter()
    scaler = StandardScaler()
    X_tr_std = scaler.fit_transform(X_tr)

    pipe_b_all_records = []
    pipe_b_prob_dict = {}

    for C_val in EN_C_GRID:
        trait_coefs = np.zeros((len(TARGET_TRAITS), 50))
        for t_idx in range(len(TARGET_TRAITS)):
            clf = LogisticRegression(
                penalty="elasticnet", l1_ratio=0.5, C=C_val, solver="saga",
                random_state=20261017, max_iter=5000, tol=1e-4
            )
            clf.fit(X_tr_std, Y_tr[:, t_idx])
            assert clf.n_iter_[0] < 5000, f"EN non-converged at C={C_val}, trait={TARGET_TRAITS[t_idx]}"
            trait_coefs[t_idx, :] = clf.coef_[0]

        snp_scores = np.mean(np.abs(trait_coefs), axis=0)
        rerank_indices = sorted(range(50), key=lambda i: (-snp_scores[i], i))

        for k in K_GRID:
            chosen_sub = sorted(rerank_indices[:k]) # Re-sort to GWAS order before fitting RF
            n_zeros = int(sum(snp_scores[i] == 0 for i in chosen_sub))
            rf = RandomForestClassifier(n_estimators=150, max_depth=12, random_state=20261017, n_jobs=threads)
            rf.fit(X_tr[:, chosen_sub], Y_tr)
            proba = np.column_stack([p[:, 1] for p in rf.predict_proba(X_ev[:, chosen_sub])])
            pipe_b_prob_dict[(k, C_val)] = proba

            aucs = [roc_auc_score(Y_ev[:, i], proba[:, i]) for i in range(len(TARGET_TRAITS))]
            aps = [average_precision_score(Y_ev[:, i], proba[:, i]) for i in range(len(TARGET_TRAITS))]
            macro_f1 = f1_score(Y_ev, (proba >= 0.5).astype(int), average='macro', zero_division=0)

            rec = {
                "pipeline": "B_ElasticNet", "K": k, "C": C_val,
                "macro_auc": round(np.mean(aucs), 6),
                "macro_ap": round(np.mean(aps), 6),
                "macro_f1": round(macro_f1, 6),
                "zero_coef_snps_included": n_zeros
            }
            for idx, t in enumerate(TARGET_TRAITS):
                rec[f"auc_{t}"] = round(aucs[idx], 6)
                rec[f"ap_{t}"] = round(aps[idx], 6)
            pipe_b_all_records.append(rec)
    timings["pipe_b_en_rf_sec"] = time.perf_counter() - t0_rf_b
    pipe_b_df = pd.DataFrame(pipe_b_all_records)

    # Negative control at K=50: exactly 0 difference
    max_k50_diff = np.max(np.abs(pipe_a_prob_dict[50] - pipe_b_prob_dict[(50, EN_C_GRID[0])]))
    assert max_k50_diff < 1e-12, f"Negative control failed at K=50: diff = {max_k50_diff}"

    # Save summary tables
    pipe_a_df.to_csv(os.path.join(scan_dir, "metrics_pipeline_A.tsv"), sep="\t", index=False)
    pipe_b_df.to_csv(os.path.join(scan_dir, "metrics_pipeline_B_all_C.tsv"), sep="\t", index=False)

    # Save OOF prediction matrices (IID, trait_probabilities)
    for k in [20, 30, 40, 50]:
        # Pipeline A
        df_pA = pd.DataFrame(pipe_a_prob_dict[k], columns=[f"prob_{t}" for t in TARGET_TRAITS])
        df_pA.insert(0, "IID", ev_iids)
        df_pA.insert(1, "repeat", repeat)
        df_pA.insert(2, "outer_fold", outer_fold)
        df_pA.insert(3, "inner_fold", inner_fold if is_inner else -1)
        df_pA.insert(4, "method", "A_GWAS")
        df_pA.insert(5, "K", k)
        df_pA.to_csv(os.path.join(scan_dir, f"oof_preds_A_K{k}.tsv"), sep="\t", index=False)

        # Pipeline B for each C
        for C_val in EN_C_GRID:
            df_pB = pd.DataFrame(pipe_b_prob_dict[(k, C_val)], columns=[f"prob_{t}" for t in TARGET_TRAITS])
            df_pB.insert(0, "IID", ev_iids)
            df_pB.insert(1, "repeat", repeat)
            df_pB.insert(2, "outer_fold", outer_fold)
            df_pB.insert(3, "inner_fold", inner_fold if is_inner else -1)
            df_pB.insert(4, "method", f"B_EN_C{C_val}")
            df_pB.insert(5, "K", k)
            df_pB.to_csv(os.path.join(scan_dir, f"oof_preds_B_C{C_val}_K{k}.tsv"), sep="\t", index=False)

    total_time = time.perf_counter() - t0_scan
    summary_data = {
        "status": "SUCCESS",
        "tag": tag,
        "is_inner": is_inner,
        "repeat": repeat,
        "outer_fold": outer_fold,
        "inner_fold": inner_fold,
        "n_train": len(tr_df),
        "n_eval": len(ev_df),
        "n_qc_snps": n_qc_snps,
        "total_time_sec": round(total_time, 2),
        "total_time_min": round(total_time / 60.0, 2),
        "timings": {k: round(v, 2) for k, v in timings.items()},
        "negative_control_passed": True,
        "max_k50_diff": float(f"{max_k50_diff:.2e}")
    }
    with open(completion_marker, "w") as f:
        json.dump(summary_data, f, indent=2)

    print(f"[*] Scan {tag} completed successfully in {total_time/60.0:.2f} minutes.")
    return summary_data

def main():
    parser = argparse.ArgumentParser(description="Run single nested CV training scan")
    parser.add_argument("--repeat", type=int, required=True)
    parser.add_argument("--outer_fold", type=int, required=True)
    parser.add_argument("--inner_fold", type=int, default=None)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--memory", type=int, default=14000)
    args = parser.parse_args()

    execute_scan(
        repeat=args.repeat,
        outer_fold=args.outer_fold,
        inner_fold=args.inner_fold,
        threads=args.threads,
        memory_mb=args.memory
    )

if __name__ == "__main__":
    main()
