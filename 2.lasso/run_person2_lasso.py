from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import time
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Lasso, lasso_path
from sklearn.exceptions import ConvergenceWarning


ALPHAS = np.array([3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4], dtype=float)
PIPELINES = ("individual", "pooled", "pooled_asset_norm")
FEATURE_SETS = ("trade_only", "trade_quote")
ZERO_TOL = 1e-10

warnings.filterwarnings("ignore", category=ConvergenceWarning)


def load_prep_module(path: Path):
    spec = importlib.util.spec_from_file_location("intraday_prep_v3", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class FoldPreprocessor:
    """Training-fold-only imputation, scaling and optional asset ID encoding."""

    def __init__(self, feature_names: list[str], mode: str):
        if mode not in {"global", "asset_norm"}:
            raise ValueError(mode)
        self.feature_names = list(feature_names)
        self.mode = mode

    @staticmethod
    def _stats(X: np.ndarray):
        with np.errstate(all="ignore"):
            med = np.nanmedian(X, axis=0)
        med = np.where(np.isfinite(med), med, 0.0)
        Xi = np.where(np.isfinite(X), X, med)
        mean = Xi.mean(axis=0, dtype=np.float64)
        std = Xi.std(axis=0, dtype=np.float64)
        std = np.where(np.isfinite(std) & (std > 1e-12), std, 1.0)
        return med.astype(np.float32), mean.astype(np.float32), std.astype(np.float32)

    def fit(self, frame: pd.DataFrame):
        X = frame[self.feature_names].to_numpy(dtype=np.float32, copy=True)
        self.global_stats = self._stats(X)
        self.asset_levels = sorted(frame.asset.unique().tolist())
        self.asset_stats = {}
        if self.mode == "asset_norm":
            assets = frame.asset.to_numpy()
            for asset in self.asset_levels:
                self.asset_stats[asset] = self._stats(X[assets == asset])
            if len(self.asset_levels) > 1:
                dummies = np.column_stack([(assets == a).astype(np.float32) for a in self.asset_levels[1:]])
                self.dummy_mean = dummies.mean(axis=0, dtype=np.float64).astype(np.float32)
                self.dummy_std = dummies.std(axis=0, dtype=np.float64).astype(np.float32)
                self.dummy_std[self.dummy_std <= 1e-12] = 1.0
            else:
                self.dummy_mean = np.empty(0, dtype=np.float32)
                self.dummy_std = np.empty(0, dtype=np.float32)
        return self

    @staticmethod
    def _apply_stats(X: np.ndarray, stats):
        med, mean, std = stats
        X = np.where(np.isfinite(X), X, med)
        return ((X - mean) / std).astype(np.float32, copy=False)

    def transform(self, frame: pd.DataFrame):
        X = frame[self.feature_names].to_numpy(dtype=np.float32, copy=True)
        if self.mode == "global":
            return self._apply_stats(X, self.global_stats)

        assets = frame.asset.to_numpy()
        out = np.empty_like(X, dtype=np.float32)
        for asset in np.unique(assets):
            mask = assets == asset
            out[mask] = self._apply_stats(X[mask], self.asset_stats.get(asset, self.global_stats))
        if len(self.asset_levels) > 1:
            dummies = np.column_stack([(assets == a).astype(np.float32) for a in self.asset_levels[1:]])
            dummies = (dummies - self.dummy_mean) / self.dummy_std
            out = np.column_stack([out, dummies]).astype(np.float32, copy=False)
        return out

    @property
    def output_names(self):
        if self.mode == "asset_norm":
            return self.feature_names + [f"asset_ID__{a}" for a in self.asset_levels[1:]]
        return self.feature_names


def alpha_path_sse(train: pd.DataFrame, valid: pd.DataFrame, features: list[str], mode: str, horizon: int):
    prep = FoldPreprocessor(features, mode).fit(train)
    Xtr = prep.transform(train)
    Xva = prep.transform(valid)
    ytr = train[f"y_{horizon}"].to_numpy(dtype=np.float64)
    yva = valid[f"y_{horizon}"].to_numpy(dtype=np.float64)
    ybar = float(ytr.mean())
    _, coefs, _ = lasso_path(
        Xtr,
        ytr - ybar,
        alphas=ALPHAS,
        max_iter=12000,
        tol=1e-3,
        selection="random",
        random_state=20261211,
    )
    pred = Xva @ coefs + ybar
    sse = ((pred - yva[:, None]) ** 2).sum(axis=0)
    del Xtr, Xva, coefs, pred
    return sse, len(valid)


def select_alpha(sse: np.ndarray, n: int):
    mse = sse / max(n, 1)
    idx = int(np.nanargmin(mse))
    return float(ALPHAS[idx]), mse


def tune_individual(prep, panel, features_by_set, model_assets):
    records = []
    selected = {}
    for feature_set, features in features_by_set.items():
        for h in prep.H:
            fold_indices = {}
            for month in prep.CV_MONTHS:
                train, valid = prep.get_split(h, month, panel=panel)
                for asset in model_assets:
                    tr_idx = train.index[train.asset == asset].to_numpy()
                    va_idx = valid.index[valid.asset == asset].to_numpy()
                    fold_indices[(month, asset)] = (tr_idx, va_idx)
                del train, valid
            for asset in model_assets:
                total_sse = np.zeros(len(ALPHAS), dtype=np.float64)
                total_n = 0
                used_folds = []
                for month in prep.CV_MONTHS:
                    tr_idx, va_idx = fold_indices[(month, asset)]
                    tr = panel.loc[tr_idx]
                    va = panel.loc[va_idx]
                    if tr.empty or va.empty:
                        continue
                    sse, n = alpha_path_sse(tr, va, features, "global", h)
                    total_sse += sse
                    total_n += n
                    used_folds.append(month)
                if total_n == 0:
                    continue
                best, mse = select_alpha(total_sse, total_n)
                selected[(feature_set, h, asset)] = best
                for alpha, score in zip(ALPHAS, mse):
                    records.append({
                        "pipeline": "individual",
                        "feature_set": feature_set,
                        "horizon": h,
                        "asset": asset,
                        "alpha": float(alpha),
                        "cv_mse": float(score),
                        "cv_rows": total_n,
                        "cv_folds": ",".join(map(str, used_folds)),
                        "selected": bool(alpha == best),
                    })
                print(f"tuned individual {feature_set} H={h:2d} {asset:5s}: alpha={best:g} folds={used_folds}", flush=True)
            del fold_indices
            gc.collect()
    return pd.DataFrame(records), selected


def tune_pooled(prep, panel, features_by_set):
    records = []
    selected = {}
    for pipeline, mode in (("pooled", "global"), ("pooled_asset_norm", "asset_norm")):
        for feature_set, features in features_by_set.items():
            for h in prep.H:
                total_sse = np.zeros(len(ALPHAS), dtype=np.float64)
                total_n = 0
                used_folds = []
                for month in prep.CV_MONTHS:
                    train, valid = prep.get_split(h, month, panel=panel)
                    if train.empty or valid.empty:
                        continue
                    sse, n = alpha_path_sse(train, valid, features, mode, h)
                    total_sse += sse
                    total_n += n
                    used_folds.append(month)
                    gc.collect()
                best, mse = select_alpha(total_sse, total_n)
                selected[(pipeline, feature_set, h)] = best
                for alpha, score in zip(ALPHAS, mse):
                    records.append({
                        "pipeline": pipeline,
                        "feature_set": feature_set,
                        "horizon": h,
                        "asset": "ALL",
                        "alpha": float(alpha),
                        "cv_mse": float(score),
                        "cv_rows": total_n,
                        "cv_folds": ",".join(map(str, used_folds)),
                        "selected": bool(alpha == best),
                    })
                print(f"tuned {pipeline} {feature_set} H={h:2d}: alpha={best:g}", flush=True)
                gc.collect()
    return pd.DataFrame(records), selected


def fit_lasso(train, test, features, mode, horizon, alpha):
    prep = FoldPreprocessor(features, mode).fit(train)
    Xtr = prep.transform(train)
    Xte = prep.transform(test)
    model = Lasso(
        alpha=alpha,
        max_iter=100000,
        tol=1e-3,
        selection="random",
        random_state=20261211,
    )
    model.fit(Xtr, train[f"y_{horizon}"].to_numpy(dtype=np.float64))
    pred = model.predict(Xte)
    names = prep.output_names
    coefficients = pd.DataFrame({"feature": names, "coefficient": model.coef_.astype(float)})
    del Xtr, Xte
    return pred, coefficients, int(model.n_iter_)


def qlike(y_true_log, y_pred_log, eps=1e-5):
    rv = np.maximum(np.exp(y_true_log) - eps, 0.0)
    rv_hat = np.maximum(np.exp(y_pred_log) - eps, 0.0)
    v = np.maximum(rv * rv, 1e-12)
    vhat = np.maximum(rv_hat * rv_hat, 1e-12)
    ratio = v / vhat
    return float(np.mean(ratio - np.log(ratio) - 1.0))


def metrics(y, pred, baseline):
    err = pred - y
    base_err = baseline - y
    sse = float(np.dot(err, err))
    base_sse = float(np.dot(base_err, base_err))
    rho = spearmanr(y, pred, nan_policy="omit").statistic
    return {
        "n": int(len(y)),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(sse / len(y))),
        "oos_r2_vs_baseline": float(1.0 - sse / base_sse),
        "qlike": qlike(y, pred),
        "spearman": float(rho),
        "baseline_rmse": float(np.sqrt(base_sse / len(y))),
        "baseline_qlike": qlike(y, baseline),
    }


def add_metric_rows(rows, per_asset_rows, frame, pred, pipeline, feature_set, horizon):
    y = frame[f"y_{horizon}"].to_numpy(dtype=np.float64)
    base = frame[f"baseline_{horizon}"].to_numpy(dtype=np.float64)
    rows.append({"pipeline": pipeline, "feature_set": feature_set, "horizon": horizon, **metrics(y, pred, base)})
    assets = frame.asset.to_numpy()
    for asset in sorted(np.unique(assets)):
        mask = assets == asset
        per_asset_rows.append({
            "pipeline": pipeline,
            "feature_set": feature_set,
            "horizon": horizon,
            "asset": asset,
            **metrics(y[mask], pred[mask], base[mask]),
        })


def evaluate_final(prep, panel, features_by_set, model_assets, individual_alpha, pooled_alpha):
    metric_rows, asset_metric_rows, coef_rows, sparsity_rows = [], [], [], []
    for feature_set, features in features_by_set.items():
        for h in prep.H:
            train, test = prep.get_split(h, prep.TEST_MONTH, panel=panel)
            # Individual models
            predictions = np.empty(len(test), dtype=np.float64)
            for asset in sorted(test.asset.unique()):
                tr = train.loc[train.asset == asset]
                te_mask = test.asset.to_numpy() == asset
                te = test.loc[te_mask]
                alpha = individual_alpha[(feature_set, h, asset)]
                pred, coef, n_iter = fit_lasso(tr, te, features, "global", h, alpha)
                predictions[te_mask] = pred
                nz = np.abs(coef.coefficient.to_numpy()) > ZERO_TOL
                sparsity_rows.append({
                    "pipeline": "individual", "feature_set": feature_set, "horizon": h,
                    "asset": asset, "alpha": alpha, "n_features": len(coef),
                    "n_nonzero": int(nz.sum()), "zero_share": float(1 - nz.mean()), "n_iter": n_iter,
                })
                coef["pipeline"] = "individual"
                coef["feature_set"] = feature_set
                coef["horizon"] = h
                coef["asset"] = asset
                coef["alpha"] = alpha
                coef_rows.append(coef)
            add_metric_rows(metric_rows, asset_metric_rows, test, predictions, "individual", feature_set, h)
            print(f"evaluated individual {feature_set} H={h}", flush=True)

            # Pooled variants
            for pipeline, mode in (("pooled", "global"), ("pooled_asset_norm", "asset_norm")):
                alpha = pooled_alpha[(pipeline, feature_set, h)]
                pred, coef, n_iter = fit_lasso(train, test, features, mode, h, alpha)
                add_metric_rows(metric_rows, asset_metric_rows, test, pred, pipeline, feature_set, h)
                nz = np.abs(coef.coefficient.to_numpy()) > ZERO_TOL
                sparsity_rows.append({
                    "pipeline": pipeline, "feature_set": feature_set, "horizon": h,
                    "asset": "ALL", "alpha": alpha, "n_features": len(coef),
                    "n_nonzero": int(nz.sum()), "zero_share": float(1 - nz.mean()), "n_iter": n_iter,
                })
                coef["pipeline"] = pipeline
                coef["feature_set"] = feature_set
                coef["horizon"] = h
                coef["asset"] = "ALL"
                coef["alpha"] = alpha
                coef_rows.append(coef)
                print(f"evaluated {pipeline} {feature_set} H={h}", flush=True)
                gc.collect()
    return (
        pd.DataFrame(metric_rows),
        pd.DataFrame(asset_metric_rows),
        pd.concat(coef_rows, ignore_index=True),
        pd.DataFrame(sparsity_rows),
    )


def feature_family(name: str):
    if name.startswith("asset_ID__"):
        return "asset_id"
    if name.startswith(("bid_", "ask_", "spread", "mid_return", "imbalance_")):
        return "quote"
    if name.startswith("other_assets_"):
        return "cross_asset"
    if name.startswith(("trade_volume", "trade_value", "trade_ticks", "volume_", "no_trade")):
        return "activity"
    if name in {"minute_of_day", "day_of_week", "tod_sin", "tod_cos", "tod_bucket"}:
        return "calendar"
    return "price_volatility"


def save_outputs(outdir: Path, tables):
    outdir.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(outdir / f"{name}.csv", index=False)

    metrics_df = tables["test_metrics"]
    sparsity_df = tables["sparsity"]
    coefs = tables["coefficients"].copy()
    coefs["abs_coefficient"] = coefs.coefficient.abs()
    coefs["selected"] = coefs.abs_coefficient > ZERO_TOL
    coefs["family"] = coefs.feature.map(feature_family)

    best = metrics_df.sort_values(["horizon", "rmse"]).groupby("horizon", as_index=False).first()
    ablation = metrics_df.pivot_table(
        index=["pipeline", "horizon"], columns="feature_set", values="rmse"
    ).reset_index()
    ablation["quote_rmse_change_pct"] = 100 * (
        ablation["trade_quote"] / ablation["trade_only"] - 1
    )
    family = (
        coefs.groupby(["pipeline", "feature_set", "horizon", "family"], as_index=False)
        .agg(selected_count=("selected", "sum"), mean_abs_coefficient=("abs_coefficient", "mean"))
    )
    top = (
        coefs.loc[coefs.selected]
        .sort_values("abs_coefficient", ascending=False)
        .groupby(["pipeline", "feature_set", "horizon"], group_keys=False)
        .head(12)
    )
    best.to_csv(outdir / "best_models_by_horizon.csv", index=False)
    ablation.to_csv(outdir / "ablation_summary.csv", index=False)
    family.to_csv(outdir / "coefficient_family_summary.csv", index=False)
    top.to_csv(outdir / "top_coefficients.csv", index=False)

    summary = {
        "alpha_grid": ALPHAS.tolist(),
        "best_models": best.to_dict(orient="records"),
        "ablation": ablation.to_dict(orient="records"),
        "mean_zero_share": (
            sparsity_df.groupby(["pipeline", "feature_set", "horizon"]).zero_share.mean().reset_index().to_dict(orient="records")
        ),
    }
    (outdir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", type=Path, required=True)
    parser.add_argument("--prep", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=None)
    args = parser.parse_args()
    started = time.time()

    prep = load_prep_module(args.prep)
    cache_meta = args.cache.with_suffix(".json") if args.cache else None
    if args.cache and args.cache.exists() and cache_meta and cache_meta.exists():
        panel = pd.read_feather(args.cache)
        cached = json.loads(cache_meta.read_text(encoding="utf-8"))
        model_assets = cached["model_assets"]
        all_features = cached["all_features"]
        quote_features = set(cached["quote_features"])
        prep._STATE.update(panel=panel, MODEL_ASSETS=model_assets)
        print(f"loaded cached panel: {args.cache}", flush=True)
    else:
        data = prep.build_panel(args.zip, verbose=True)
        prep.run_checks(data)
        panel = data["panel"]
        model_assets = data["MODEL_ASSETS"]
        all_features = data["feature_columns"]
        quote_features = set(data["QUOTE_FEATURES"])
        keep = {
            "asset", "timestamp", "session",
            *all_features,
            *[f"y_{h}" for h in prep.H],
            *[f"baseline_{h}" for h in prep.H],
            *[f"label_end_{h}" for h in prep.H],
        }
        panel.drop(columns=[c for c in panel.columns if c not in keep], inplace=True)
        if args.cache and cache_meta:
            args.cache.parent.mkdir(parents=True, exist_ok=True)
            panel.reset_index(drop=True).to_feather(args.cache, compression="zstd")
            cache_meta.write_text(json.dumps({
                "model_assets": model_assets,
                "all_features": all_features,
                "quote_features": sorted(quote_features),
            }, indent=2), encoding="utf-8")
            print(f"saved cached panel: {args.cache}", flush=True)
        del data
        gc.collect()
    features_by_set = {
        "trade_only": [c for c in all_features if c not in quote_features],
        "trade_quote": list(all_features),
    }
    print("feature counts", {k: len(v) for k, v in features_by_set.items()}, flush=True)

    individual_cv, individual_alpha = tune_individual(prep, panel, features_by_set, model_assets)
    pooled_cv, pooled_alpha = tune_pooled(prep, panel, features_by_set)
    metrics_df, asset_metrics, coefficients, sparsity = evaluate_final(
        prep, panel, features_by_set, model_assets, individual_alpha, pooled_alpha
    )
    cv = pd.concat([individual_cv, pooled_cv], ignore_index=True)
    save_outputs(args.outdir, {
        "cv_results": cv,
        "test_metrics": metrics_df,
        "per_asset_metrics": asset_metrics,
        "coefficients": coefficients,
        "sparsity": sparsity,
    })
    metadata = {
        "zip_path": str(args.zip),
        "rows": int(len(panel)),
        "assets": model_assets,
        "feature_counts": {k: len(v) for k, v in features_by_set.items()},
        "elapsed_seconds": time.time() - started,
    }
    (args.outdir / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(metrics_df.to_string(index=False), flush=True)
    print(f"completed in {metadata['elapsed_seconds'] / 60:.1f} minutes", flush=True)


if __name__ == "__main__":
    main()
