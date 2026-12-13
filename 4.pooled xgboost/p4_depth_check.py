"""Supplementary CV check: is a tree depth below the grid (2, 3) better than the selected depth 4?

Does not change the selected parameters; writes p4_outputs/tuning_cv_depth_check.csv.
"""
import sys

import pandas as pd

import p4_pooled_xgb as P

zip_path = sys.argv[1] if len(sys.argv) > 1 else 'intraday.zip'
P.CACHE.mkdir(parents=True, exist_ok=True)
panel, data = P.load(zip_path)
F, assets = data['feature_columns'], data['MODEL_ASSETS']
pipes = {'pooled_noid': P.Pipeline('pooled_noid', F),
         'pooled_id_norm': P.Pipeline('pooled_id_norm', F, asset_id=True, normalise=True, assets=assets)}
rows = []
for pname, pipe in pipes.items():
    for h in P.H:
        for depth in (2, 3):
            for m, fold in P.FOLDS[:-1]:
                tr, va = P.prep.get_split(h, m)
                df = P.run_fit(f'tune_{pname}_h{h}_d{depth}_{fold}', pipe, dict(P.BASE_PARAMS, max_depth=depth),
                               tr, va, h, fold, P.regime_cutoffs(tr))
                rows.append(dict(pipeline=pname, horizon=h, max_depth=depth, fold=fold, **P.metrics(df).to_dict()))
            print(pname, h, depth, flush=True)
ext = pd.DataFrame(rows)
full = pd.concat([pd.read_csv(P.OUT / 'tuning_cv.csv'), ext], ignore_index=True)
full.to_csv(P.OUT / 'tuning_cv_depth_check.csv', index=False)
print(full.groupby(['pipeline', 'horizon', 'max_depth']).RMSE.mean().unstack().round(4).to_string())
