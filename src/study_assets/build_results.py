"""Reproduce manuscript results from frozen OOF predictions; no model refitting.

Adds explicitly post-hoc paired safeguard contrasts and descriptive annotation.
Source files are read only. Bootstrap uses exact tie-aware, weighted metrics.
"""
from pathlib import Path
import ast
import collections
import hashlib
import itertools
import json
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import (roc_auc_score, average_precision_score, f1_score,
                             roc_curve, precision_recall_curve)

import os
ASSETS = Path(__file__).resolve().parent
SRC = Path(os.environ['DOG_COAT_RESULTS'])
PAPER = Path(os.environ['DOG_COAT_OUTPUT'])
OUT = PAPER / 'results_analysis'
TAB = PAPER / 'tables'
FIG = PAPER / 'figures'
for folder in [OUT, TAB, FIG]:
    folder.mkdir(parents=True, exist_ok=True)
TRAITS = ['white_or_cream', 'black', 'red_liver_brown_tan', 'yellow', 'grey_blue', 'single_color']
LABELS = ['White / cream', 'Black', 'Red / liver / brown / tan', 'Yellow', 'Grey / blue', 'Single color']
PREFIXES = [f'{p}_{k}' for p in ['A', 'B'] for k in ['K20', 'K30', 'K40', 'K50', 'adapt_joint', 'adapt_macro']]
PAIRS = [(f'B_K{k}_minus_A_K{k}', f'B_K{k}', f'A_K{k}') for k in [20, 30, 40, 50]]
PAIRS += [('B_K30_minus_A_K50', 'B_K30', 'A_K50')]
PAIRS += [(f'B_adapt_{rule}_minus_A_adapt_{rule}', f'B_adapt_{rule}', f'A_adapt_{rule}') for rule in ['joint', 'macro']]
PAIRS += [(f'{p}_joint_minus_{p}_macro', f'{p}_adapt_joint', f'{p}_adapt_macro') for p in ['A', 'B']]
PAIRS += [(f'{p}_joint_minus_{p}_K50', f'{p}_adapt_joint', f'{p}_K50') for p in ['A', 'B']]
PAIRS += [(f'{p}_joint_minus_{p}_K30', f'{p}_adapt_joint', f'{p}_K30') for p in ['A', 'B']]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read(name):
    return pd.read_csv(SRC / name, sep='\t', float_precision='round_trip', dtype={'IID': str})

def save(df, name):
    df.to_csv(TAB / name, sep='\t', index=False)

OOF = read('pooled_oof_predictions_all_repeats.tsv')
PANELS = read('selected_panel_manifest_all_repeats.tsv')
DEC = read('adaptive_decisions_all_repeats.tsv')
SOURCE_HASH = sha(SRC / 'pooled_oof_predictions_all_repeats.tsv')

def prob(g, prefix):
    return g[[f'prob_{prefix}_{t}' for t in TRAITS]].to_numpy()

def direct(y, p):
    return np.array([np.mean([roc_auc_score(y[:, j], p[:, j]) for j in range(6)]),
                     np.mean([average_precision_score(y[:, j], p[:, j]) for j in range(6)]),
                     f1_score(y, p >= .5, average='macro', zero_division=0), np.mean((y-p)**2)])

def weighted(info, weight):
    """Exact AUC/AP with tied scores and integer bootstrap multiplicities."""
    values = []
    for inverse, n_groups, y, pred, error in info:
        pos = np.bincount(inverse, weights=weight*y, minlength=n_groups)
        neg = np.bincount(inverse, weights=weight*(1-y), minlength=n_groups)
        n_pos, n_neg = pos.sum(), neg.sum()
        if not n_pos or not n_neg:
            return np.full(4, np.nan)
        auc = np.sum(pos*(np.cumsum(neg)-.5*neg))/(n_pos*n_neg)
        cum_pos = np.cumsum(pos[::-1]); cum_n = np.cumsum((pos+neg)[::-1])
        precision = np.divide(cum_pos, cum_n, out=np.zeros_like(cum_pos), where=cum_n > 0)
        ap = np.sum(pos[::-1]*precision)/n_pos
        tp = np.sum(weight*y*pred); fp = np.sum(weight*(1-y)*pred)
        fn = np.sum(weight*y*(1-pred)); denominator = 2*tp+fp+fn
        f1 = 2*tp/denominator if denominator else 0.
        values.append([auc, ap, f1, np.sum(weight*error)/np.sum(weight)])
    return np.mean(values, axis=0)

def compute():
    metrics, per_trait, contrasts, validation = [], [], [], []
    for rep, sub in OOF.groupby('repeat', sort=False):
        sub = sub.reset_index(drop=True); y = sub[TRAITS].to_numpy()
        assert len(sub) == sub.IID.nunique() == 1924
        assert sub.groupby('family_id').outer_fold.nunique().max() == 1
        families = sub.family_id.unique(); assert len(families) == 1898
        fm = {f: i for i, f in enumerate(families)}; fam_index = sub.family_id.map(fm).to_numpy()
        info, estimates = {}, {}
        for prefix in PREFIXES:
            pr = prob(sub, prefix); assert np.isfinite(pr).all() and ((pr >= 0) & (pr <= 1)).all()
            estimates[prefix] = direct(y, pr)
            info[prefix] = []
            for j, trait in enumerate(TRAITS):
                _, inv = np.unique(pr[:, j], return_inverse=True)
                info[prefix].append((inv, inv.max()+1, y[:, j], (pr[:, j] >= .5).astype(int), (pr[:, j]-y[:, j])**2))
                per_trait.append(dict(repeat=rep, config=prefix, trait=trait,
                    auc=roc_auc_score(y[:, j], pr[:, j]), ap=average_precision_score(y[:, j], pr[:, j]),
                    f1=f1_score(y[:, j], pr[:, j] >= .5, zero_division=0), brier=np.mean((pr[:, j]-y[:, j])**2)))
            assert np.allclose(weighted(info[prefix], np.ones(len(sub))), estimates[prefix], atol=1e-12)
            metrics.append(dict(repeat=rep, config=prefix, **dict(zip(['auc', 'ap', 'f1', 'brier'], estimates[prefix]))))
        # Independently compare nonuniform integer multiplicities with actual
        # duplicated rows passed to sklearn, including all four metric types.
        test_rng = np.random.default_rng(20261017)
        test_counts = np.bincount(test_rng.integers(0, len(families), size=len(families)), minlength=len(families))
        test_weights = test_counts[fam_index]
        test_indices = np.repeat(np.arange(len(sub)), test_weights)
        for prefix in PREFIXES:
            expected = direct(y[test_indices], prob(sub, prefix)[test_indices])
            assert np.allclose(weighted(info[prefix], test_weights), expected, atol=1e-12)
        cache = OUT / f'bootstrap_repeat_{rep}.npz'
        valid_cache = False
        if cache.exists():
            old = np.load(cache)
            valid_cache = str(old['source_hash']) == SOURCE_HASH and str(old['algorithm']) == 'weighted_ties_v1'
        if valid_cache:
            draws = {p: old[p] for p in PREFIXES}
        else:
            draws = {p: np.empty((1000, 4)) for p in PREFIXES}
            rng = np.random.default_rng(20261017)
            for iteration in range(1000):
                counts = np.bincount(rng.integers(0, len(families), size=len(families)), minlength=len(families))
                w = counts[fam_index]
                for prefix in PREFIXES:
                    draws[prefix][iteration] = weighted(info[prefix], w)
            assert all(np.isfinite(v).all() for v in draws.values()), 'Invalid bootstrap resample: investigate explicitly'
            np.savez_compressed(cache, **draws, source_hash=SOURCE_HASH, algorithm='weighted_ties_v1')
        for name, left, right in PAIRS:
            delta = estimates[left] - estimates[right]
            lo, hi = np.percentile(draws[left]-draws[right], [2.5, 97.5], axis=0)
            contrasts.append(dict(repeat=rep, contrast=name, **{f'{met}_{key}': float(v) for j, met in enumerate(['auc', 'ap', 'f1', 'brier']) for key, v in [('delta', delta[j]), ('lower', lo[j]), ('upper', hi[j])]}))
        validation.append(dict(repeat=rep, unique_dogs=len(sub), families=len(families), all_1000_draws_valid=True,
            weighted_metrics_match_sklearn=True, duplicated_bootstrap_rows_match_sklearn=True))
        print(f'Repeat {rep}: metrics and exact paired bootstrap complete.', flush=True)
    save(pd.DataFrame(metrics), 'S1_metrics_all_repeats.tsv')
    save(pd.DataFrame(per_trait), 'S2_per_trait_all_repeats.tsv')
    save(pd.DataFrame(contrasts), 'S3_all_paired_contrasts_corrected.tsv')
    save(pd.DataFrame(validation), 'S0_validation.tsv')
    stability = []
    for key, sub in PANELS.groupby(['repeat', 'pipeline', 'config_type', 'K'], dropna=False):
        if key[2] != 'fixed':
            continue
        sets = [set(v.split(',')) for v in sub.selected_snps]; assert len(sets) == 5
        j = [len(a&b)/len(a|b) for a,b in itertools.combinations(sets, 2)]
        stability.append(dict(repeat=key[0], pipeline=key[1], config_type='fixed', K_mean=key[3],
            jaccard=np.mean(j), union_size=len(set.union(*sets)), shared_all=len(set.intersection(*sets))))
    for key, sub in PANELS[PANELS.config_type != 'fixed'].groupby(['repeat', 'pipeline', 'config_type']):
        sets = [set(v.split(',')) for v in sub.selected_snps]; assert len(sets) == 5
        stability.append(dict(repeat=key[0], pipeline=key[1], config_type=key[2], K_mean=sub.K.mean(),
            jaccard=np.mean([len(a&b)/len(a|b) for a,b in itertools.combinations(sets,2)]),
            union_size=len(set.union(*sets)), shared_all=len(set.intersection(*sets))))
    save(pd.DataFrame(stability), 'S4_stability_deduplicated.tsv')
    save(DEC, 'S5_adaptive_decisions.tsv')
    annotation()
    provenance = dict(source_directory=str(SRC), input_oof_sha256=SOURCE_HASH,
        code_sha256=sha(Path(__file__)), bootstrap=dict(B=1000, seed=20261017, unit='family clusters',
        stratification='none', ties='exact weighted AUC and AP groups', inference='conditional on fitted predictions'),
        additional_analyses=['paired joint-minus-macro-only contrasts', 'post-hoc selection recurrence annotation'],
        unchanged=['cohort', 'splits', 'GWAS', 'candidate pools', 'RF/EN settings', 'model predictions'])
    (OUT/'provenance.json').write_text(json.dumps(provenance, indent=2), encoding='utf-8')

def annotation():
    """Map recurrent SNPs to saved RefSeq annotation; no new functional claim."""
    source = ASSETS / 'authentic_canfam4_snp_annotations.tsv'
    existing = pd.read_csv(source, sep='\t').drop_duplicates('variant_id').set_index('variant_id')
    genes = json.loads((ASSETS / 'canonical_loci.json').read_text())
    rows = []
    for key, sub in PANELS.groupby(['pipeline', 'config_type', 'K'], dropna=False):
        if key[1] != 'fixed':
            continue
        rows += recurrence(sub, key[0], key[1], key[2], genes, existing)
    for key, sub in PANELS[PANELS.config_type != 'fixed'].groupby(['pipeline', 'config_type']):
        rows += recurrence(sub, key[0], key[1], None, genes, existing)
    save(pd.DataFrame(rows), 'S6_marker_recurrence_annotation.tsv')
    gene_table = pd.DataFrame([dict(gene=g, **v) for g,v in genes.items()])
    save(gene_table, 'S7_annotation_reference_coordinates.tsv')

def recurrence(sub, pipeline, kind, K, genes, existing):
    assert len(sub) == 15
    counts = collections.Counter(v for cell in sub.selected_snps for v in cell.split(','))
    by_repeat = {r: collections.Counter(v for cell in q.selected_snps for v in cell.split(',')) for r,q in sub.groupby('repeat')}
    rows = []
    for snp, count in counts.items():
        chrom, pos, ref, alt = snp.split(':'); chrom = chrom.removeprefix('chr'); pos = int(pos)
        nearby = []
        for gene, spec in genes.items():
            if spec['chrom'] == chrom:
                dist = max(spec['start']-pos, pos-spec['end'], 0)
                if dist <= 250000:
                    nearby.append((dist, gene))
        nearby.sort()
        row = dict(pipeline=pipeline, config_type=kind, K=K, SNP=snp, selection_count_15=count,
            repeat1_count=by_repeat[1][snp], repeat2_count=by_repeat[2][snp], repeat3_count=by_repeat[3][snp],
            canonical_context=nearby[0][1] if nearby else 'No match among eight canonical genes within 250 kb',
            distance_to_canonical_gene_bp=nearby[0][0] if nearby else np.nan,
            reference_assembly='NCBI RefSeq GCF_011100685.1 UU_Cfam_GSD_1.0', annotation_scope='post-hoc descriptive proximity')
        if snp in existing.index:
            a = existing.loc[snp]
            row.update(saved_nearest_gene=a.nearest_gene_name, saved_genomic_context=a.genomic_context,
                       saved_distance_bp=a.distance_to_gene_bp)
        rows.append(row)
    return rows

if __name__ == '__main__':
    compute()
