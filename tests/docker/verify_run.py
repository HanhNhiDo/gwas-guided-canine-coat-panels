"""Verify a fresh container training run; all inputs are synthetic."""
from pathlib import Path
import json
import sys
import joblib
import numpy as np
import pandas as pd
from dog_coat.portable import ranking

run = Path(sys.argv[1])
pred = pd.read_csv(run/'evaluation/oof_predictions.tsv', sep='\t')
assert len(pred) == 360 and pred.IID.nunique() == 360
assert pred.groupby('family_id').outer_fold.nunique().max() == 1
prob = pred.filter(regex='^prob_').to_numpy()
assert np.isfinite(prob).all() and ((prob >= 0) & (prob <= 1)).all()
models = 0
max_error = 0.
for folder in sorted(run.glob('r??_o??_fit')):
    oof = pd.read_csv(folder/'oof.tsv', sep='\t')
    scan = folder.with_name(folder.name.replace('_fit', '_scan'))
    dosage = pd.read_csv(scan/'dosage.tsv', sep='\t').set_index('IID')
    roles = json.loads((scan/'sample_roles.json').read_text())
    for path in folder.glob('*.joblib'):
        b = joblib.load(path)
        means = dosage.loc[roles['training'], b['snps']].to_numpy(dtype=np.float32)
        np.testing.assert_array_equal(b['imputation_mean'], np.nanmean(means, axis=0))
        x = dosage.loc[oof.IID, b['snps']].to_numpy(dtype=np.float32)
        x = np.where(np.isnan(x), b['imputation_mean'], x)
        p = np.column_stack([v[:, list(cl).index(1)] for v, cl in zip(b['model'].predict_proba(x), b['model'].classes_)])
        expected = oof[[f'prob_{path.stem}_{t}' for t in b['traits']]].to_numpy()
        error = float(abs(p-expected).max())
        assert error < 1e-14
        max_error = max(max_error, error)
        models += 1
    decisions = pd.read_csv(folder/'decisions.tsv', sep='\t')
    assert set(decisions.pipeline) == {'A', 'B'}
    assert decisions.loc[decisions.pipeline == 'B', 'C'].isin([.1, 1.]).all()
assert models == 16
for t in b['traits']:
    np.testing.assert_array_equal(pred['prob_A_K50_'+t], pred['prob_B_K50_'+t])
rng = np.random.default_rng(92)
x = rng.normal(size=(600, 12))
y = np.column_stack([x[:,7] > 0, x[:,7] > .3]).astype(int)
assert ranking(x,y,1.,42)[0] == 7
x[:,7] *= 1000
assert ranking(x,y,1.,42)[0] == 7
report = dict(synthetic_dogs=360, saved_models=models, prediction_max_error=max_error,
              training_only_imputation=True, family_disjoint=True, complete_oof=True,
              K50_exact_identity=True, reranking_signal_and_scale_checks=True)
Path('/work/docker_validation.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
