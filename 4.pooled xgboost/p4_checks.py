"""Independent checks of the P4 outputs (run after p4_report.py)."""
import json
import sys

import numpy as np
import pandas as pd

import intraday_prep_v3 as prep
from p4_pooled_xgb import OUT

ok = True


def check(cond, msg):
    global ok
    print(('PASS ' if cond else 'FAIL ') + msg)
    ok &= bool(cond)


zip_path = sys.argv[1] if len(sys.argv) > 1 else 'intraday.zip'
data = prep.build_panel(zip_path, verbose=False)
p = data['panel']
pred = pd.concat([pd.read_parquet(OUT / 'predictions' / f'p4_predictions_{k}.parquet') for k in ('main', 'individual_ref', 'loao')])
check(list(pred.columns) == ['asset', 'timestamp', 'horizon', 'model', 'pipeline', 'fold', 'y_true', 'y_pred'],
      'prediction file has the team schema')

# 1. y_true equals the panel target; recompute R2 vs baseline from scratch for the test fold
for h in prep.H:
    ref = p[['asset', 'timestamp', f'y_{h}', f'baseline_{h}']].rename(columns={f'y_{h}': 'y', f'baseline_{h}': 'b'})
    for pipe in ['pooled_noid', 'pooled_id_norm', 'individual_ref']:
        d = pred[(pred.horizon == h) & (pred.pipeline == pipe) & (pred.fold == 'test')].merge(ref, on=['asset', 'timestamp'])
        same = np.allclose(d.y_true, d.y)
        r2 = 1 - ((d.y_pred - d.y) ** 2).sum() / ((d.b - d.y) ** 2).sum()
        tab = pd.read_csv(OUT / 'tables' / 'summary_cv_test.csv')
        t = tab[(tab.pipeline == pipe) & (tab.horizon == h)].test_R2_vs_baseline.iloc[0]
        check(same and np.isclose(r2, t), f'H={h} {pipe}: y_true = panel target; test R2 {r2:.4f} = table {t:.4f}')

# 2. Training data for the July test end before July; CV folds end before their month
for h in prep.H:
    for m in prep.CV_MONTHS + (prep.TEST_MONTH,):
        tr, va = prep.get_split(h, m)
        start = pd.Timestamp(f'2021-{m:02d}-01')
        check(tr[f'label_end_{h}'].max() < start and va.timestamp.min() >= start,
              f'H={h} month {m}: training targets end {tr[f"label_end_{h}"].max()} < validation start')

# 3. Hyper-parameters were chosen on CV folds only
tune = pd.read_csv(OUT / 'tuning_cv.csv')
check(set(tune.fold) == {'cv_03', 'cv_04', 'cv_05', 'cv_06'}, 'tuning used only the four CV folds')
sel = json.loads((OUT / 'selected_params.json').read_text())
best = tune.groupby(['pipeline', 'horizon', 'max_depth']).RMSE.mean().reset_index().sort_values('RMSE') \
    .groupby(['pipeline', 'horizon']).head(1)
check(all(sel[f'{r.pipeline}|{r.horizon}'] == r.max_depth for r in best.itertuples()), 'selected depth = lowest mean CV RMSE')

# 4. Leave-one-asset-out predictions only for the held-out asset, July only
lo = pred[pred.pipeline.str.startswith('loao')]
check((lo.fold == 'test').all() and lo.timestamp.dt.month.eq(7).all(), 'LOAO evaluated on July only')
check(lo.groupby(['pipeline', 'horizon']).asset.nunique().min() == len(data['MODEL_ASSETS']), 'LOAO covers all 15 assets')

print('\nALL CHECKS PASSED' if ok else '\nSOME CHECKS FAILED')
