"""Run the historical baseline and Ridge experiments on intraday.zip."""

from __future__ import annotations

import argparse
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits


PROJECT = Path(__file__).resolve().parent
RIDGE_MODELS = ('individual_ridge', 'pooled_ridge', 'pooled_asset_ridge')
BASELINE = 'historical_baseline'
MODELS = (BASELINE, *RIDGE_MODELS)
ALPHAS = np.logspace(-2, 6, 17)
POOLED = 'all_assets'


def load_preprocessing():
    spec = spec_from_file_location('intraday_prep_v3', PROJECT / 'intraday_prep_v3 (1).py')
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def standardize(train, validation):
    """Median imputation and z-scoring using the training portion only."""
    available = ~np.isnan(train).all(axis=0)
    median = np.zeros(train.shape[1])
    median[available] = np.nanmedian(train[:, available], axis=0)
    np.copyto(train, median, where=np.isnan(train))
    np.copyto(validation, median, where=np.isnan(validation))
    mean = train.mean(axis=0)
    scale = train.std(axis=0)
    varying = np.ptp(train, axis=0) > 0
    scale[~varying] = 1.0
    train -= mean
    train /= scale
    validation -= mean
    validation /= scale
    train[:, ~varying] = 0.0
    validation[:, ~varying] = 0.0


def prepare_design(features, train, validation, model):
    x_train = features[train.index]
    x_val = features[validation.index]
    if model != 'pooled_asset_ridge':
        standardize(x_train, x_val)
        return x_train, x_val, []

    train_assets = train.asset.to_numpy()
    val_assets = validation.asset.to_numpy()
    assets = np.unique(train_assets)
    if not np.isin(val_assets, assets).all():
        raise ValueError('An evaluation asset is missing from the training set')
    for asset in assets:
        train_mask = train_assets == asset
        val_mask = val_assets == asset
        train_block, val_block = x_train[train_mask], x_val[val_mask]
        standardize(train_block, val_block)
        x_train[train_mask], x_val[val_mask] = train_block, val_block

    train_id = train_assets[:, None] == assets
    val_id = val_assets[:, None] == assets
    return (np.column_stack((x_train, train_id)), np.column_stack((x_val, val_id)),
            [f'asset_id_{asset}' for asset in assets])


def ridge_path(x_train, y_train, alphas):
    """Solve ||y - X beta - intercept||² + alpha ||beta||² for each alpha."""
    x_mean, y_mean = x_train.mean(axis=0), y_train.mean()
    x_train -= x_mean
    gram = x_train.T @ x_train
    cross = x_train.T @ (y_train - y_mean)
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    denominators = np.maximum(eigenvalues, 0)[:, None] + alphas
    coefficients = eigenvectors @ ((eigenvectors.T @ cross)[:, None] / denominators)
    return coefficients, y_mean - x_mean @ coefficients


def model_splits(model, train, validation):
    if model == 'individual_ridge':
        for asset, val_asset in validation.groupby('asset', sort=True):
            yield asset, train[train.asset == asset], val_asset
    else:
        yield POOLED, train, validation


def tune_alpha(prep, panel, features, assets, horizon):
    y_col = f'y_{horizon}'
    rows = []
    for month in prep.CV_MONTHS:
        train, validation = prep.get_split(horizon, month, assets=assets, panel=panel)
        assert train[f'label_end_{horizon}'].max() < validation.timestamp.min()
        assert validation.timestamp.max().month == month
        for model in RIDGE_MODELS:
            for asset, tr, va in model_splits(model, train, validation):
                x, xv, _ = prepare_design(features, tr, va, model)
                coefficients, intercepts = ridge_path(x, tr[y_col].to_numpy(), ALPHAS)
                errors = (xv @ coefficients + intercepts) - va[y_col].to_numpy()[:, None]
                sse = np.einsum('ij,ij->j', errors, errors)
                rows.extend((horizon, model, asset, month, alpha, len(tr), len(va), loss)
                            for alpha, loss in zip(ALPHAS, sse))
        print(f'H={horizon:2d} | finished validation month {month:02d}', flush=True)

    keys = ['horizon', 'model', 'model_asset', 'alpha']
    folds = pd.DataFrame(rows, columns=[*keys[:3], 'validation_month', 'alpha', 'n_train',
                                        'n_validation', 'sse_log_rv'])
    aggregate = (folds.groupby(keys, as_index=False)
                 .agg(n_validation=('n_validation', 'sum'), sse_log_rv=('sse_log_rv', 'sum'),
                      n_folds=('validation_month', 'size')))
    aggregate['rmse_log_rv'] = np.sqrt(aggregate.sse_log_rv / aggregate.n_validation)
    best = aggregate.groupby(keys[:3]).rmse_log_rv.idxmin()
    aggregate['selected'] = aggregate.index.isin(best)
    selections = aggregate.loc[best].set_index(['model', 'model_asset']).alpha.to_dict()
    folds['rmse_log_rv'] = np.sqrt(folds.sse_log_rv / folds.n_validation)
    return selections, folds, aggregate


def fit_and_predict(train, test, features, feature_names, horizon, selections):
    y_col = f'y_{horizon}'
    predictions = test[['timestamp', 'asset', 'minute_of_day', y_col, f'future_rv_{horizon}',
                        f'baseline_{horizon}']].rename(columns={y_col: 'actual_log_rv',
                            f'future_rv_{horizon}': 'actual_rv', f'baseline_{horizon}': BASELINE})
    predictions.insert(0, 'horizon', horizon)
    coefficient_rows = []
    for model in RIDGE_MODELS:
        for asset, tr, te in model_splits(model, train, test):
            alpha = selections[model, asset]
            x, xt, id_names = prepare_design(features, tr, te, model)
            coefficients, intercepts = ridge_path(x, tr[y_col].to_numpy(), np.array([alpha]))
            weights, intercept = coefficients[:, 0], intercepts[0]
            predictions.loc[te.index, model] = xt @ weights + intercept
            names = [*feature_names, *id_names, '(intercept)']
            coefficient_rows.extend((horizon, model, asset, len(tr), alpha, name, value)
                                    for name, value in zip(names, np.r_[weights, intercept]))
    assert np.isfinite(predictions[list(MODELS)].to_numpy()).all()
    coefficients = pd.DataFrame(coefficient_rows, columns=['horizon', 'model', 'model_asset',
                                'n_train', 'alpha', 'feature', 'coefficient'])
    return predictions, coefficients


def market_volatility(panel, year, test_month):
    """Mean past 30-minute RV across available assets, evaluated once per timestamp."""
    market_rv = panel.groupby('timestamp').rv_past_30.mean()
    development = market_rv.loc[market_rv.index < pd.Timestamp(year, test_month, 1)].dropna()
    return market_rv, development.quantile([1 / 3, 2 / 3]).to_numpy()


def label_test_groups(predictions, market_rv, cutoffs):
    predictions['time_of_day'] = np.select(
        [predictions.minute_of_day < 60, predictions.minute_of_day < 330],
        ['open', 'midday'], default='close')
    predictions['market_rv_past_30'] = predictions.timestamp.map(market_rv)
    market = predictions.market_rv_past_30
    predictions['market_regime'] = np.select(
        [market.isna(), market <= cutoffs[0], market <= cutoffs[1]],
        ['unavailable', 'low', 'medium'], default='high')


def score_group(group, eps):
    actual = group.actual_log_rv.to_numpy()
    actual_rv = group.actual_rv.to_numpy()
    actual_var = actual_rv ** 2
    baseline_mse = np.mean((group[BASELINE].to_numpy() - actual) ** 2)
    for model in MODELS:
        prediction = group[model].to_numpy()
        error = prediction - actual
        mse = np.mean(error ** 2)
        with np.errstate(over='raise', invalid='raise'):
            predicted_rv = np.maximum(np.exp(prediction) - eps, 0)
            predicted_var = np.maximum(predicted_rv ** 2, eps ** 2)
        spearman = spearmanr(actual, prediction).statistic if (
            np.ptp(actual) > 0 and np.ptp(prediction) > 0) else np.nan
        yield dict(model=model, n=len(group), mae_log_rv=np.mean(np.abs(error)),
                   rmse_log_rv=np.sqrt(mse), mae_rv=np.mean(np.abs(predicted_rv - actual_rv)),
                   r2_vs_baseline=1 - mse / baseline_mse if baseline_mse else np.nan,
                   qlike_variance=np.mean(np.log(predicted_var) + actual_var / predicted_var),
                   spearman=spearman)


def evaluate(predictions, eps):
    rows = []
    for horizon, subset in predictions.groupby('horizon'):
        for dimension in ('overall', 'asset', 'time_of_day', 'market_regime'):
            groups = [(POOLED, subset)] if dimension == 'overall' else subset.groupby(dimension)
            for group_name, group in groups:
                rows.extend(dict(horizon=horizon, dimension=dimension, group=group_name, **score)
                            for score in score_group(group, eps))
    return pd.DataFrame(rows)


def save_comparison_figure(metrics, path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import PercentFormatter

    fig = Figure(figsize=(11, 4.2), layout='constrained')
    FigureCanvasAgg(fig)
    left, right = fig.subplots(1, 2, width_ratios=(3, 5), sharey=True)
    horizons = sorted(metrics.horizon.unique())
    subgroup_order = ['open', 'midday', 'close', 'low', 'medium', 'high']
    overall = metrics[metrics.dimension == 'overall'].pivot(
        index='horizon', columns='model', values='r2_vs_baseline')
    longest = metrics[(metrics.horizon == horizons[-1]) & metrics.dimension.isin(
        ['time_of_day', 'market_regime'])].pivot(index='group', columns='model', values='r2_vs_baseline')
    bars = []
    labels = ['Individual Ridge', 'Pooled Ridge', 'Pooled + asset ID and scaling']
    palette = ['#1C567A', '#B65A37', '#4B8874']
    width = 0.24
    for offset, model, color in zip((-width, 0, width), RIDGE_MODELS, palette):
        bars.append(left.bar(np.arange(len(horizons)) + offset, overall.loc[horizons, model], width,
                             color=color))
        right.bar(np.arange(len(subgroup_order)) + offset, longest.loc[subgroup_order, model], width,
                  color=color)
    left.set_title('All July forecasts')
    left.set_xticks(np.arange(len(horizons)), [f'{h} min' for h in horizons])
    left.set_ylabel('Reduction in log-volatility MSE vs. historical baseline')
    right.set_title(f'{horizons[-1]}-minute forecasts by time of day and market regime')
    right.set_xticks(np.arange(len(subgroup_order)), [name.title() for name in subgroup_order])
    right.axvline(2.5, color='#B3BBC2', lw=1, ls='--')
    for axis in (left, right):
        axis.axhline(0, color='#48545D', lw=0.9)
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        axis.grid(axis='y', color='#DCE2E6', lw=0.7)
        axis.set_axisbelow(True)
        axis.spines[['top', 'right']].set_visible(False)
    fig.legend(bars, labels, loc='outside upper center', ncol=3, frameon=False)
    fig.savefig(path, dpi=180)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--zip', type=Path, default=PROJECT / 'intraday.zip')
    parser.add_argument('--out', type=Path, default=PROJECT / 'ridge_results')
    args = parser.parse_args()

    prep = load_preprocessing()
    data = prep.build_panel(args.zip)
    prep.run_checks(data)
    panel = data['panel']
    feature_names = data['feature_columns']
    assets = data['MODEL_ASSETS']
    features = panel[feature_names].to_numpy()
    market_rv, cutoffs = market_volatility(panel, prep.YEAR, prep.TEST_MONTH)
    split_columns = ['asset', 'timestamp', 'session', 'minute_of_day']
    for h in prep.H:
        split_columns.extend(f'{stem}_{h}' for stem in ('y', 'future_rv', 'baseline', 'label_end'))
    split_panel = panel[split_columns]
    cv_results, fitted = [], []
    with threadpool_limits(limits=2, user_api='blas'):
        for h in prep.H:
            cv_results.append(tune_alpha(prep, split_panel, features, assets, h))
        for h, (selections, _, _) in zip(prep.H, cv_results):
            train, test = prep.get_split(h, prep.TEST_MONTH, assets=assets, panel=split_panel)
            assert train[f'label_end_{h}'].max() < test.timestamp.min()
            assert test.timestamp.dt.month.eq(prep.TEST_MONTH).all()
            fitted.append(fit_and_predict(train, test, features, feature_names, h, selections))
            print(f'H={h:2d} | fitted {len(train):,} rows and predicted {len(test):,} July rows', flush=True)

    predictions = pd.concat([pred for pred, _ in fitted], ignore_index=True)
    label_test_groups(predictions, market_rv, cutoffs)
    metrics = evaluate(predictions, prep.EPS)
    args.out.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.out / 'test_metrics.csv', index=False)
    pd.concat([coef for _, coef in fitted]).to_csv(args.out / 'coefficients.csv', index=False)
    pd.concat([folds for _, folds, _ in cv_results]).to_csv(args.out / 'cv_folds.csv', index=False)
    pd.concat([summary for _, _, summary in cv_results]).to_csv(args.out / 'cv_summary.csv', index=False)
    predictions.to_csv(args.out / 'test_predictions.csv.gz', index=False)
    save_comparison_figure(metrics, args.out / 'july_ridge_comparison.png')
    print(f'Development market RV cutoffs {cutoffs[0]:.8f}, {cutoffs[1]:.8f}')
    print(metrics.loc[metrics.dimension == 'overall'].to_string(index=False))


if __name__ == '__main__':
    main()
