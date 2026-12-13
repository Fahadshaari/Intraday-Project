"""Person 4: pooled XGBoost, leave-one-asset-out and cross-asset ablation (intraday volatility project).

Run (needs intraday_prep_v3.py in the same folder):
    python p4_pooled_xgb.py --zip intraday.zip                 # all stages, results in p4_outputs/
    python p4_pooled_xgb.py --zip intraday.zip --stages tune test

Stages (each caches its fits in p4_outputs/cache, so an interrupted run resumes):
    tune        CV over max_depth for each pipeline and horizon (validation months Mar-Jun)
    test        refit the selected configuration, predict July once
    ablation    with the selected parameters: no cross-asset features; no-ID without scale-dependent features
    loao        leave-one-asset-out on the test split, 15 assets x 3 horizons x 2 variants
    individual  per-asset XGBoost with fixed parameters, a reference for the comparison with Person 3

Pipelines
    pooled_noid      one model for all assets, shared feature set, no asset identifier
    pooled_id_norm   asset one-hot + asset-specific normalisation: own-asset features z-scored with the
                     asset's training mean/sd, target demeaned by the asset's training mean of y
Every fit uses the last 10 training sessions for early stopping and for the variance bias correction
used in QLIKE; nothing from the validation or test month is used for fitting or tuning.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

import intraday_prep_v3 as prep

H = prep.H
CV_MONTHS, TEST_MONTH = prep.CV_MONTHS, prep.TEST_MONTH
FOLDS = [(m, f'cv_{m:02d}') for m in CV_MONTHS] + [(TEST_MONTH, 'test')]
OUT = Path('p4_outputs')
CACHE = OUT / 'cache'
INNER_SESSIONS = 10
SEED = 42
BASE_PARAMS = dict(n_estimators=1500, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                   min_child_weight=20, reg_lambda=1.0, tree_method='hist', max_bin=128,
                   early_stopping_rounds=50, n_jobs=2, random_state=SEED)
DEPTH_GRID = (4, 6, 8)
INDIVIDUAL_PARAMS = dict(BASE_PARAMS, max_depth=4)
CALENDAR = ['minute_of_day', 'day_of_week', 'tod_sin', 'tod_cos', 'tod_bucket']


# ----------------------------------------------------------------------------- data
def load(zip_path):
    data = prep.build_panel(zip_path, verbose=False)
    p = data['panel']
    F = data['feature_columns']
    # market volatility regime input: same-minute mean of rv_past_30 over all assets
    p['market_rv_30'] = p.groupby('timestamp').rv_past_30.transform('mean')
    keep = (['asset', 'timestamp', 'session', 'market_rv_30'] + F
            + [f'{k}_{h}' for h in H for k in ('y', 'baseline', 'label_end', 'future_rv')]
            + [f'n_peers_{c}' for c in prep.CROSS_ASSET_COLS])
    slim = p[keep].copy()
    slim[F] = slim[F].astype('float32')
    del p, data['panel']
    prep._STATE['panel'] = slim
    return slim, data


class Pipeline:
    """Feature set and optional asset ID / asset-specific normalisation."""

    def __init__(self, name, features, asset_id=False, normalise=False, assets=None):
        self.name, self.features, self.asset_id, self.normalise = name, list(features), asset_id, normalise
        self.assets = list(assets or [])
        self.norm_cols = [c for c in self.features if c not in CALENDAR and c != 'no_trade'
                          and not c.startswith('other_assets_')] if normalise else []

    def fit_state(self, train, h, stats_rows=None):
        """Normalisation statistics from training rows (stats_rows: extra rows used only for stats)."""
        if not self.normalise:
            return {}
        parts = [train] if stats_rows is None else [train, stats_rows]
        mu = pd.concat([d.groupby('asset')[self.norm_cols].mean() for d in parts])
        sd = pd.concat([d.groupby('asset')[self.norm_cols].std() for d in parts]).replace(0, 1).fillna(1)
        ymu = pd.concat([d.groupby('asset')[f'y_{h}'].mean() for d in parts])
        return {'mu': mu, 'sd': sd, 'ymu': ymu}

    def X(self, df, state):
        X = df[self.features].to_numpy(np.float32, copy=True)
        if self.normalise:
            idx = [self.features.index(c) for c in self.norm_cols]
            mu = state['mu'].reindex(df.asset).to_numpy(np.float32)
            sd = state['sd'].reindex(df.asset).to_numpy(np.float32)
            X[:, idx] = (X[:, idx] - mu) / sd
        if self.asset_id:
            onehot = (df.asset.to_numpy()[:, None] == np.array(self.assets)[None, :]).astype(np.float32)
            X = np.hstack([X, onehot])
        return X

    def y_offset(self, df, state, h):
        return state['ymu'].reindex(df.asset).to_numpy() if self.normalise else np.zeros(len(df))

    def columns(self):
        return self.features + ([f'asset_{a}' for a in self.assets] if self.asset_id else [])


def inner_split(train):
    sessions = np.sort(train.session.unique())
    cut = sessions[-INNER_SESSIONS]
    return train[train.session < cut], train[train.session >= cut]


def fit_predict(pipe, params, train, h, evals, stats_rows=None):
    """Fit with early stopping on the last training sessions; return predictions on each eval frame."""
    fit, es = inner_split(train)
    state = pipe.fit_state(train, h, stats_rows)
    y = f'y_{h}'
    t0 = time.perf_counter()
    model = xgb.XGBRegressor(**params)
    model.fit(pipe.X(fit, state), fit[y].to_numpy() - pipe.y_offset(fit, state, h),
              eval_set=[(pipe.X(es, state), es[y].to_numpy() - pipe.y_offset(es, state, h))], verbose=False)
    fit_s = time.perf_counter() - t0
    pred_es = model.predict(pipe.X(es, state)) + pipe.y_offset(es, state, h)
    smear = float(np.mean(np.exp(2 * (es[y].to_numpy() - pred_es))))
    smear_base = float(np.mean(np.exp(2 * (es[y].to_numpy() - es[f'baseline_{h}'].to_numpy()))))
    t1 = time.perf_counter()
    preds = {k: model.predict(pipe.X(v, state)) + pipe.y_offset(v, state, h) for k, v in evals.items()}
    info = dict(best_iteration=int(model.best_iteration), fit_s=round(fit_s, 2),
                predict_s=round(time.perf_counter() - t1, 2), n_fit=len(fit), n_es=len(es),
                smear=smear, smear_base=smear_base)
    return preds, info, model


# ----------------------------------------------------------------------------- metrics
def regime_cutoffs(train):
    return np.nanquantile(train.market_rv_30.to_numpy(), [1 / 3, 2 / 3])


def frame(val, h, y_pred, smear, smear_base, cuts, pipeline, fold, model='xgboost'):
    """Prediction frame with the team schema plus the columns needed for evaluation."""
    out = pd.DataFrame({
        'asset': val.asset.to_numpy(), 'timestamp': val.timestamp.to_numpy(), 'horizon': h,
        'model': model, 'pipeline': pipeline, 'fold': fold,
        'y_true': val[f'y_{h}'].to_numpy(), 'y_pred': np.asarray(y_pred, dtype='float64'),
        'baseline': val[f'baseline_{h}'].to_numpy(),
        'var_true': np.maximum(val[f'future_rv_{h}'].to_numpy() ** 2, prep.EPS ** 2),
        'minute_of_day': val.minute_of_day.to_numpy(),
        'regime': np.select([val.market_rv_30.isna(), val.market_rv_30 <= cuts[0], val.market_rv_30 <= cuts[1]],
                            ['na', 'low', 'mid'], 'high'),
    })
    out['var_pred'] = np.exp(2 * out.y_pred) * smear
    out['var_base'] = np.exp(2 * out.baseline) * smear_base
    return out


def _qlike(v, vhat):
    r = v / vhat
    return r - np.log(r) - 1


def metrics(df):
    e, eb = df.y_pred - df.y_true, df.baseline - df.y_true
    sse, sse_b = float((e ** 2).sum()), float((eb ** 2).sum())
    per_asset = pd.Series([g.y_pred.rank().corr(g.y_true.rank()) for _, g in df.groupby('asset', observed=True)],
                          dtype=float)
    return pd.Series({
        'n': len(df), 'MAE': e.abs().mean(), 'RMSE': np.sqrt((e ** 2).mean()),
        'R2_vs_baseline': 1 - sse / sse_b if sse_b > 0 else np.nan,
        'QLIKE': _qlike(df.var_true, df.var_pred).mean(), 'QLIKE_baseline': _qlike(df.var_true, df.var_base).mean(),
        'Spearman': df.y_pred.rank().corr(df.y_true.rank()), 'Spearman_within_asset': per_asset.mean(),
        'MAE_baseline': eb.abs().mean(), 'RMSE_baseline': np.sqrt((eb ** 2).mean()),
    })


def grouped(df, by):
    by = [by] if isinstance(by, str) else list(by)
    rows = [dict(zip(by, k if isinstance(k, tuple) else (k,)), **metrics(g).to_dict()) for k, g in df.groupby(by)]
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- stages
def cache_path(tag):
    return CACHE / f'{tag}.parquet'


def run_fit(tag, pipe, params, train, val, h, fold, cuts, stats_rows=None, model='xgboost', pipeline=None,
            save_model=False):
    path = cache_path(tag)
    if path.exists():
        return pd.read_parquet(path)
    preds, info, booster = fit_predict(pipe, params, train, h, {'val': val}, stats_rows)
    if save_model:
        booster.get_booster().save_model(str(CACHE / f'{tag}.json'))
    df = frame(val, h, preds['val'], info['smear'], info['smear_base'], cuts, pipeline or pipe.name, fold, model)
    for k, v in info.items():
        df[k] = v
    for c in ('y_true', 'y_pred', 'baseline', 'var_true', 'var_pred', 'var_base'):
        df[c] = df[c].astype('float64')
    df.to_parquet(path, index=False, compression='zstd')
    return df


def stage_tune(ctx):
    rows = []
    for pname, pipe in ctx['pipes'].items():
        for h in H:
            for depth in DEPTH_GRID:
                params = dict(BASE_PARAMS, max_depth=depth)
                for m, fold in FOLDS[:-1]:
                    tr, va = prep.get_split(h, m)
                    df = run_fit(f'tune_{pname}_h{h}_d{depth}_{fold}', pipe, params, tr, va, h, fold, regime_cutoffs(tr))
                    r = metrics(df)
                    rows.append(dict(pipeline=pname, horizon=h, max_depth=depth, fold=fold,
                                     best_iteration=int(df.best_iteration.iloc[0]), fit_s=float(df.fit_s.iloc[0]),
                                     **r.to_dict()))
                    print(f'tune {pname} H={h} depth={depth} {fold}: RMSE {r.RMSE:.4f} R2 {r.R2_vs_baseline:.3f} '
                          f'trees {rows[-1]["best_iteration"]}', flush=True)
    tune = pd.DataFrame(rows)
    tune.to_csv(OUT / 'tuning_cv.csv', index=False)
    best = (tune.groupby(['pipeline', 'horizon', 'max_depth']).RMSE.mean().reset_index()
            .sort_values('RMSE').groupby(['pipeline', 'horizon']).head(1))
    sel = {f'{r.pipeline}|{r.horizon}': int(r.max_depth) for r in best.itertuples()}
    (OUT / 'selected_params.json').write_text(json.dumps(sel, indent=2))
    return sel


def selected(pname, h):
    sel = json.loads((OUT / 'selected_params.json').read_text())
    return dict(BASE_PARAMS, max_depth=sel[f'{pname}|{h}'])


def stage_test(ctx):
    for pname, pipe in ctx['pipes'].items():
        for h in H:
            tr, va = prep.get_split(h, TEST_MONTH)
            df = run_fit(f'test_{pname}_h{h}', pipe, selected(pname, h), tr, va, h, 'test', regime_cutoffs(tr),
                         save_model=True)
            print(f'test {pname} H={h}: RMSE {np.sqrt(((df.y_pred - df.y_true) ** 2).mean()):.4f}', flush=True)
            imp_path = OUT / f'importance_{pname}_h{h}.csv'
            if not imp_path.exists():
                booster = xgb.Booster()
                booster.load_model(str(CACHE / f'test_{pname}_h{h}.json'))
                gain = booster.get_score(importance_type='gain')
                cols = pipe.columns()
                pd.DataFrame({'feature': [cols[int(k[1:])] for k in gain], 'gain': list(gain.values())}) \
                    .sort_values('gain', ascending=False).to_csv(imp_path, index=False)


def stage_ablation(ctx):
    F, cross = ctx['F'], [c for c in ctx['F'] if c.startswith('other_assets_')]
    variants = {
        'pooled_noid_nocross': ('pooled_noid', Pipeline('pooled_noid_nocross', [c for c in F if c not in cross])),
        'pooled_id_norm_nocross': ('pooled_id_norm', Pipeline('pooled_id_norm_nocross', [c for c in F if c not in cross],
                                                              asset_id=True, normalise=True, assets=ctx['assets'])),
        'pooled_noid_noscale': ('pooled_noid', Pipeline('pooled_noid_noscale', [c for c in F if c not in ctx['scale']])),
    }
    for vname, (base, pipe) in variants.items():
        for h in H:
            for m, fold in FOLDS:
                tr, va = prep.get_split(h, m)
                df = run_fit(f'abl_{vname}_h{h}_{fold}', pipe, selected(base, h), tr, va, h, fold, regime_cutoffs(tr))
            print(f'ablation {vname} H={h} done', flush=True)


def stage_loao(ctx):
    F = ctx['F']
    variants = {
        'loao_noid': ('pooled_noid', Pipeline('loao_noid', F)),
        'loao_norm': ('pooled_id_norm', Pipeline('loao_norm', F, normalise=True)),   # no asset ID
    }
    for h in H:
        tr_all, va_all = prep.get_split(h, TEST_MONTH)
        cuts = regime_cutoffs(tr_all)
        for held in ctx['assets']:
            if (va_all.asset == held).sum() == 0:
                continue
            tr = prep.other_assets_without(tr_all[tr_all.asset != held], held)
            va = va_all[va_all.asset == held]
            for vname, (base, pipe) in variants.items():
                stats = tr_all[tr_all.asset == held] if pipe.normalise else None   # its own past, never fitted on
                run_fit(f'loao_{vname}_h{h}_{held}', pipe, selected(base, h), tr, va, h, 'test', cuts, stats_rows=stats)
            print(f'loao H={h} {held} done', flush=True)


def stage_individual(ctx):
    F = ctx['F']
    for h in H:
        for m, fold in FOLDS:
            tr_all, va_all = prep.get_split(h, m)
            cuts = regime_cutoffs(tr_all)
            for a in sorted(va_all.asset.unique()):
                tr, va = tr_all[tr_all.asset == a], va_all[va_all.asset == a]
                run_fit(f'ind_h{h}_{fold}_{a}', Pipeline('individual_ref', F), INDIVIDUAL_PARAMS, tr, va, h, fold, cuts)
        print(f'individual reference H={h} done', flush=True)


STAGES = {'tune': stage_tune, 'test': stage_test, 'ablation': stage_ablation, 'loao': stage_loao,
          'individual': stage_individual}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--zip', default='intraday.zip')
    ap.add_argument('--stages', nargs='*', default=list(STAGES))
    args = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    panel, data = load(args.zip)
    F = data['feature_columns']
    assets = data['MODEL_ASSETS']
    ctx = dict(F=F, assets=assets, scale=data['SCALE_DEPENDENT_FEATURES'], pipes={
        'pooled_noid': Pipeline('pooled_noid', F),
        'pooled_id_norm': Pipeline('pooled_id_norm', F, asset_id=True, normalise=True, assets=assets),
    })
    print(f'panel ready in {time.time() - t0:.0f}s; {len(F)} features, {len(assets)} model assets', flush=True)
    for s in args.stages:
        t = time.time()
        STAGES[s](ctx)
        print(f'== stage {s} finished in {time.time() - t:.0f}s', flush=True)


if __name__ == '__main__':
    main()
