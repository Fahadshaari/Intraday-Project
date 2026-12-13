"""Sensitivity: July test with max_depth=2 for the two pooled pipelines (main results use depth 4)."""
import sys
import pandas as pd
import p4_pooled_xgb as P
panel, data = P.load(sys.argv[1] if len(sys.argv) > 1 else 'intraday.zip')
F, assets = data['feature_columns'], data['MODEL_ASSETS']
pipes = {'pooled_noid': P.Pipeline('pooled_noid', F),
         'pooled_id_norm': P.Pipeline('pooled_id_norm', F, asset_id=True, normalise=True, assets=assets)}
rows = []
for pname, pipe in pipes.items():
    for h in P.H:
        tr, va = P.prep.get_split(h, P.TEST_MONTH)
        for d in (2, 4):
            tag = f'test_{pname}_h{h}' if d == 4 else f'test_d2_{pname}_h{h}'
            df = P.run_fit(tag, pipe, dict(P.BASE_PARAMS, max_depth=d), tr, va, h, 'test', P.regime_cutoffs(tr))
            rows.append(dict(pipeline=pname, horizon=h, max_depth=d, **P.metrics(df)[['RMSE', 'R2_vs_baseline', 'QLIKE']].to_dict()))
out = pd.DataFrame(rows)
out.to_csv(P.OUT / 'tables' / 'depth_sensitivity_test.csv', index=False)
print(out.pivot_table(index=['pipeline', 'horizon'], columns='max_depth', values=['RMSE', 'R2_vs_baseline']).round(4).to_string())
