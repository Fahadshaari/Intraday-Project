"""Person 4: collect cached fits into prediction files, tables and figures.

python p4_report.py                       # after p4_pooled_xgb.py
python p4_report.py --p3 p3_predictions.parquet   # add Person 3's individual XGBoost to the comparison

Outputs in p4_outputs/: predictions/, tables/*.csv, tables/summary.md, figures/*.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from p4_pooled_xgb import CACHE, OUT, H, metrics  # noqa: E402

TAB, FIG, PRED = OUT / 'tables', OUT / 'figures', OUT / 'predictions'
SCHEMA = ['asset', 'timestamp', 'horizon', 'model', 'pipeline', 'fold', 'y_true', 'y_pred']
LABEL = {'baseline': 'Historical baseline', 'pooled_noid': 'Pooled, no asset ID',
         'pooled_id_norm': 'Pooled, asset ID + normalisation', 'individual_ref': 'Individual (reference)',
         'individual_p3': 'Individual (Person 3)', 'loao_noid': 'Leave-one-out, raw',
         'loao_norm': 'Leave-one-out, normalised', 'pooled_noid_nocross': 'No ID, no cross-asset',
         'pooled_id_norm_nocross': 'ID + norm, no cross-asset', 'pooled_noid_noscale': 'No ID, no scale features'}
COLOR = {'baseline': '#666666', 'pooled_noid': '#257de0', 'pooled_id_norm': '#f47230',
         'individual_ref': '#00b894', 'individual_p3': '#008a17', 'loao_noid': '#f2a600', 'loao_norm': '#ee7fac'}
TEXT2, GRID = '#666666', '#e6e6e6'


def style():
    plt.rcParams.update({'figure.dpi': 150, 'savefig.dpi': 200, 'savefig.bbox': 'tight', 'font.size': 9,
                         'axes.titlesize': 10, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
                         'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': GRID,
                         'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
                         'xtick.color': TEXT2, 'ytick.color': TEXT2, 'axes.labelcolor': TEXT2,
                         'xtick.major.size': 0, 'ytick.major.size': 0, 'legend.frameon': False,
                         'legend.fontsize': 8, 'lines.linewidth': 1.6})


# ----------------------------------------------------------------------------- collect
READ_COLS = ['asset', 'timestamp', 'horizon', 'model', 'pipeline', 'fold', 'y_true', 'y_pred', 'baseline',
             'var_true', 'var_pred', 'var_base', 'minute_of_day', 'regime']
INFO_COLS = ['smear', 'smear_base', 'best_iteration', 'fit_s']
CATS = ['asset', 'model', 'pipeline', 'fold', 'regime']


def _read(f, info):
    d = pd.read_parquet(f, columns=READ_COLS + INFO_COLS)
    info.append(d[['pipeline', 'horizon', 'fold'] + INFO_COLS].iloc[:1].assign(asset=d.asset.iloc[0], file=f.stem))
    d = d[READ_COLS]
    for c in ('var_true', 'var_pred', 'var_base'):
        d[c] = d[c].astype('float32')
    d['minute_of_day'] = d.minute_of_day.astype('int16')
    d['horizon'] = d.horizon.astype('int16')
    return d


def collect():
    sel = json.loads((OUT / 'selected_params.json').read_text())
    files = []
    for key, depth in sel.items():
        pname, h = key.split('|')
        files += sorted(CACHE.glob(f'tune_{pname}_h{h}_d{depth}_cv_*.parquet')) + [CACHE / f'test_{pname}_h{h}.parquet']
    for pattern in ('abl_*.parquet', 'loao_*.parquet', 'ind_*.parquet'):
        files += sorted(CACHE.glob(pattern))
    info = []
    df = pd.concat([_read(f, info) for f in files], ignore_index=True)
    for c in CATS:
        df[c] = df[c].astype('category')
    df['timestamp'] = pd.to_datetime(df.timestamp)
    pd.concat(info).to_csv(PRED / 'p4_fit_info.csv', index=False)
    return df, sel


def add_p3(df, path):
    p3 = pd.read_parquet(path)
    p3 = p3[p3.model.str.lower().str.contains('xgb')] if 'model' in p3 else p3
    ref = df[df.pipeline == 'individual_ref'].drop(columns=['y_pred', 'pipeline'])
    m = ref.merge(p3[['asset', 'timestamp', 'horizon', 'fold', 'y_pred']], on=['asset', 'timestamp', 'horizon', 'fold'])
    m['pipeline'] = 'individual_p3'
    # P3's variance bias correction is unknown here: reuse the reference model's factor, noted in the report
    return pd.concat([df, m], ignore_index=True)


def export_predictions(df):
    """Team schema; one file per experiment family to keep files small."""
    fam = np.select([df.pipeline.astype(str).str.startswith('loao'), df.pipeline.astype(str).str.contains('nocross|noscale'),
                     df.pipeline.astype(str).str.startswith('individual')], ['loao', 'ablation', 'individual_ref'], 'main')
    for name in ('main', 'ablation', 'loao', 'individual_ref'):
        out = df.loc[fam == name, SCHEMA].copy()
        for c in ('asset', 'model', 'pipeline', 'fold'):
            out[c] = out[c].astype(str)
        out.to_parquet(PRED / f'p4_predictions_{name}.parquet', index=False, compression='zstd')


# ----------------------------------------------------------------------------- tables
def baseline_rows(df, pipeline='pooled_noid'):
    b = df[df.pipeline == pipeline].copy()
    b['pipeline'], b['y_pred'], b['var_pred'] = 'baseline', b['baseline'].to_numpy(), b['var_base'].to_numpy()
    return b


def summary_tables(df):
    main = ['pooled_noid', 'pooled_id_norm', 'individual_ref'] + (['individual_p3'] if (df.pipeline == 'individual_p3').any() else [])
    d = pd.concat([df[df.pipeline.isin(main)], baseline_rows(df)], ignore_index=True)
    # identical rows check: same (asset, timestamp) keys for every pipeline within each horizon and fold
    hk = pd.util.hash_pandas_object(d[['asset', 'timestamp']].astype({'asset': str}), index=False)
    sig = d.assign(k=hk.to_numpy()).groupby(['horizon', 'fold', 'pipeline'], observed=True).k.agg(['size', 'sum'])
    sig = sig.drop(index='individual_p3', level='pipeline', errors='ignore')
    assert sig.groupby(level=['horizon', 'fold']).nunique().max().max() == 1, 'pipelines not evaluated on identical rows'
    rows = []
    for (p, h, f), g in d.groupby(['pipeline', 'horizon', 'fold'], observed=True):
        rows.append(dict(pipeline=p, horizon=h, fold=f, **metrics(g).to_dict()))
    per_fold = pd.DataFrame(rows)
    per_fold.to_csv(TAB / 'metrics_by_fold.csv', index=False)
    cols = ['MAE', 'RMSE', 'R2_vs_baseline', 'QLIKE', 'Spearman_within_asset']
    cv = per_fold[per_fold.fold != 'test'].groupby(['pipeline', 'horizon'])[cols].agg(['mean', 'std'])
    cv.columns = [f'cv_{a}_{b}' for a, b in cv.columns]
    test = per_fold[per_fold.fold == 'test'].set_index(['pipeline', 'horizon'])[cols + ['n']].add_prefix('test_')
    summ = cv.join(test).reset_index()
    summ.to_csv(TAB / 'summary_cv_test.csv', index=False)

    t = d[d.fold == 'test']
    dict_rows(t, ['pipeline', 'horizon', 'asset']).to_csv(TAB / 'test_by_asset.csv', index=False)
    t = t.assign(tod=(t.minute_of_day // 30).astype(int))
    dict_rows(t, ['pipeline', 'horizon', 'tod']).to_csv(TAB / 'test_by_time_of_day.csv', index=False)
    dict_rows(t, ['pipeline', 'horizon', 'regime']).to_csv(TAB / 'test_by_regime.csv', index=False)
    return summ, per_fold


def dict_rows(d, by):
    return pd.DataFrame([dict(zip(by, k), **metrics(g).to_dict()) for k, g in d.groupby(by, observed=True)])


def ablation_table(df, per_fold):
    rows = []
    pairs = [('pooled_noid', 'pooled_noid_nocross', 'cross-asset features removed'),
             ('pooled_id_norm', 'pooled_id_norm_nocross', 'cross-asset features removed'),
             ('pooled_noid', 'pooled_noid_noscale', 'scale-dependent features removed')]
    pf = pd.concat([per_fold, pd.DataFrame([dict(pipeline=p, horizon=h, fold=f, **metrics(g).to_dict())
                                           for (p, h, f), g in df[df.pipeline.astype(str).str.contains('nocross|noscale')]
                                           .groupby(['pipeline', 'horizon', 'fold'], observed=True)])])
    for base, var, what in pairs:
        for h in H:
            for part in ('cv', 'test'):
                sel = (pf.fold == 'test') if part == 'test' else (pf.fold != 'test')
                b = pf[sel & (pf.pipeline == base) & (pf.horizon == h)].set_index('fold')
                v = pf[sel & (pf.pipeline == var) & (pf.horizon == h)].set_index('fold')
                rows.append(dict(base=base, variant=var, change=what, horizon=h, sample=part,
                                 RMSE_base=b.RMSE.mean(), RMSE_variant=v.RMSE.mean(),
                                 dRMSE=(v.RMSE - b.RMSE).mean(), R2_base=b.R2_vs_baseline.mean(),
                                 R2_variant=v.R2_vs_baseline.mean(), dQLIKE=(v.QLIKE - b.QLIKE).mean(),
                                 folds_worse=int((v.RMSE > b.RMSE).sum()), folds=len(v)))
    ab = pd.DataFrame(rows)
    ab.to_csv(TAB / 'ablation.csv', index=False)
    return ab


def loao_table(df):
    lo = df[df.pipeline.isin(['loao_noid', 'loao_norm'])]
    ref = df[(df.fold == 'test') & df.pipeline.isin(['pooled_noid', 'pooled_id_norm', 'individual_ref'])]
    rows = []
    for (h, a), g in lo.groupby(['horizon', 'asset'], observed=True):
        keys = g[['timestamp']].drop_duplicates()
        r = dict(horizon=h, asset=a, n=len(keys))
        for p, gp in pd.concat([g, ref[(ref.horizon == h) & (ref.asset == a)]]).groupby('pipeline', observed=True):
            m = metrics(gp)
            r[f'R2_{p}'], r[f'RMSE_{p}'] = m.R2_vs_baseline, m.RMSE
        rows.append(r)
    t = pd.DataFrame(rows)
    t.to_csv(TAB / 'loao_by_asset.csv', index=False)
    return t


def importance_tables():
    rows = []
    for f in sorted(OUT.glob('importance_*.csv')):
        pname, h = f.stem.replace('importance_', '').rsplit('_h', 1)
        imp = pd.read_csv(f)
        imp['share'] = imp.gain / imp.gain.sum()
        imp['group'] = imp.feature.map(feature_group)
        for g, s in imp.groupby('group').share.sum().items():
            rows.append(dict(pipeline=pname, horizon=int(h), group=g, gain_share=s))
        imp.head(15).assign(pipeline=pname, horizon=int(h)).to_csv(TAB / f'top_features_{pname}_h{h}.csv', index=False)
    g = pd.DataFrame(rows)
    g.to_csv(TAB / 'importance_by_group.csv', index=False)
    return g


def feature_group(c):
    if c.startswith('asset_'):
        return 'asset ID'
    if c.startswith('other_assets_'):
        return 'cross-asset'
    if c.startswith(('bid_', 'ask_', 'spread', 'mid_return', 'imbalance_')):   # same rule as QUOTE_FEATURES
        return 'quote'
    if c in ('minute_of_day', 'day_of_week', 'tod_sin', 'tod_cos', 'tod_bucket'):
        return 'calendar'
    if c.startswith(('trade_', 'volume_', 'no_trade')):
        return 'activity'
    return 'price / volatility'


# ----------------------------------------------------------------------------- figures
def fig_r2_by_horizon(summ):
    ps = [p for p in ['pooled_noid', 'pooled_id_norm', 'individual_ref', 'individual_p3'] if p in set(summ.pipeline)]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    x = np.arange(len(H))
    w = 0.8 / len(ps)
    for ax, part, col in [(axes[0], 'CV (Mar-Jun, mean of folds)', 'cv_R2_vs_baseline_mean'),
                          (axes[1], 'Test (July)', 'test_R2_vs_baseline')]:
        for i, p in enumerate(ps):
            v = summ[summ.pipeline == p].set_index('horizon')[col].reindex(H)
            ax.bar(x + (i - (len(ps) - 1) / 2) * w, v.values, width=w * 0.92, color=COLOR[p], label=LABEL[p])
            for xi, vi in zip(x, v.values):
                ax.text(xi + (i - (len(ps) - 1) / 2) * w, vi + 0.005, f'{vi:.2f}', ha='center', fontsize=6.5)
        ax.set_xticks(x, [f'H = {h} min' for h in H])
        ax.set_title(part)
        ax.grid(axis='x', visible=False)
    axes[0].set_ylabel('Out-of-sample R² vs historical baseline')
    axes[1].legend(loc='upper center', bbox_to_anchor=(-0.05, -0.12), ncol=len(ps))
    fig.savefig(FIG / 'fig1_r2_by_horizon.png'); plt.close(fig)


def fig_r2_by_asset(df, h=15):
    t = df[(df.fold == 'test') & (df.horizon == h)]
    ps = ['pooled_noid', 'pooled_id_norm', 'individual_ref', 'loao_noid']
    vals = {p: pd.Series({a: metrics(g).R2_vs_baseline for a, g in t[t.pipeline == p].groupby('asset', observed=True)}) for p in ps}
    order = vals['pooled_id_norm'].sort_values().index
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(order) + 1.2))
    y = np.arange(len(order))
    for p, mk in zip(ps, ['o', 's', 'D', '^']):
        ax.scatter(vals[p].reindex(order), y, s=22, marker=mk, color=COLOR[p], label=LABEL[p], zorder=3,
                   edgecolor='white', linewidth=0.6)
    ax.axvline(0, color=TEXT2, lw=0.8)
    ax.set_yticks(y, order)
    ax.set_xlabel(f'Test R² vs historical baseline (H = {h} min)')
    ax.set_title(f'July test accuracy by asset, H = {h}')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=2)
    fig.savefig(FIG / f'fig2_r2_by_asset_h{h}.png'); plt.close(fig)


def fig_time_of_day(df, h=15):
    t = df[(df.fold == 'test') & (df.horizon == h)]
    t = pd.concat([t[t.pipeline.isin(['pooled_noid', 'pooled_id_norm', 'individual_ref'])],
                   baseline_rows(t)]).assign(tod=lambda x: (x.minute_of_day // 30).astype(int))
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for p in ['baseline', 'pooled_noid', 'pooled_id_norm', 'individual_ref']:
        r = pd.Series({k: np.sqrt(((g.y_pred - g.y_true) ** 2).mean()) for k, g in t[t.pipeline == p].groupby('tod')})
        ax.plot(r.index, r.values, marker='o', ms=3.5, color=COLOR[p], label=LABEL[p])
    labels = [f'{9 + (30 + 30 * k) // 60}:{(30 + 30 * k) % 60:02d}' for k in range(13)]
    ax.set_xticks(range(13), labels, fontsize=7.5)
    ax.set_xlabel('Start of 30-minute bucket (forecast time t)')
    ax.set_ylabel('RMSE of log RV')
    ax.set_ylim(bottom=0)
    ax.set_title(f'Test error by time of day, H = {h}')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=4)
    fig.savefig(FIG / f'fig3_time_of_day_h{h}.png'); plt.close(fig)


def fig_loao(lt, h=15):
    t = lt[lt.horizon == h].set_index('asset').sort_values('R2_pooled_noid')
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(t) + 1.2))
    y = np.arange(len(t))
    for p, mk in [('pooled_noid', 'o'), ('loao_noid', '^'), ('loao_norm', 's')]:
        ax.scatter(t[f'R2_{p}'], y, s=24, marker=mk, color=COLOR[p], label=LABEL[p] if p != 'pooled_noid'
                   else 'Pooled, asset in training', zorder=3, edgecolor='white', linewidth=0.6)
    for yi, (a, r) in zip(y, t.iterrows()):
        ax.plot([r.R2_loao_noid, r.R2_pooled_noid], [yi, yi], color=GRID, lw=1.2, zorder=1)
    ax.axvline(0, color=TEXT2, lw=0.8)
    ax.set_yticks(y, t.index)
    ax.set_xlabel(f'Test R² vs historical baseline (H = {h} min)')
    ax.set_title(f'Leave-one-asset-out vs pooled training, H = {h}')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.1), ncol=3)
    fig.savefig(FIG / f'fig4_loao_h{h}.png'); plt.close(fig)


def fig_importance(g, h=15):
    groups = ['price / volatility', 'activity', 'quote', 'cross-asset', 'calendar', 'asset ID']
    gc = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#6a4ce2']
    ps = ['pooled_noid', 'pooled_id_norm']
    fig, ax = plt.subplots(figsize=(8, 1.9))
    for i, p in enumerate(ps):
        s = g[(g.pipeline == p) & (g.horizon == h)].set_index('group').gain_share.reindex(groups).fillna(0)
        left = 0
        for grp, c in zip(groups, gc):
            ax.barh(i, s[grp], left=left, color=c, height=0.6, edgecolor='white', linewidth=1,
                    label=grp if i == 0 else None)
            if s[grp] > 0.05:
                ax.text(left + s[grp] / 2, i, f'{s[grp]:.0%}', ha='center', va='center', fontsize=7, color='white')
            left += s[grp]
    ax.set_yticks(range(len(ps)), [LABEL[p] for p in ps])
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:.0%}'))
    ax.grid(False)
    ax.set_title(f'Share of total split gain by feature group, H = {h}')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.25), ncol=6)
    fig.savefig(FIG / f'fig5_importance_groups_h{h}.png'); plt.close(fig)


# ----------------------------------------------------------------------------- markdown
def md_table(df, fmt='{:.3f}'):
    head = '| ' + ' | '.join(map(str, df.columns)) + ' |'
    sep = '|' + '---|' * len(df.columns)
    body = ['| ' + ' | '.join(fmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r) + ' |'
            for r in df.itertuples(index=False)]
    return '\n'.join([head, sep, *body])


def write_summary(summ, ab, lt, ig, sel):
    s = summ.copy()
    s['pipeline'] = s.pipeline.map(LABEL)
    main = s[['pipeline', 'horizon', 'cv_RMSE_mean', 'cv_R2_vs_baseline_mean', 'cv_R2_vs_baseline_std',
              'test_RMSE', 'test_R2_vs_baseline', 'test_QLIKE', 'test_Spearman_within_asset', 'test_n']]
    lo = lt.groupby('horizon')[[c for c in lt.columns if c.startswith('R2_')]].median().reset_index()
    parts = ['# P4 results summary', '', f'Selected max_depth (CV mean RMSE): {sel}', '',
             '## CV and test, identical rows', '', md_table(main.sort_values(['horizon', 'pipeline'])), '',
             '## Ablations (positive dRMSE = removing the features hurts)', '', md_table(ab), '',
             '## Leave-one-asset-out, median over assets of test R2 vs baseline', '', md_table(lo), '',
             '## Gain share by feature group', '',
             md_table(ig.pivot_table(index=['pipeline', 'horizon'], columns='group', values='gain_share').reset_index())]
    (TAB / 'summary.md').write_text('\n'.join(parts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--p3', default=None, help="Person 3 predictions (team schema), optional")
    args = ap.parse_args()
    for d in (TAB, FIG, PRED):
        d.mkdir(parents=True, exist_ok=True)
    style()
    df, sel = collect()
    if args.p3:
        df = add_p3(df, args.p3)
    export_predictions(df)
    df['pipeline'] = df.pipeline.astype(str)
    summ, per_fold = summary_tables(df)
    ab = ablation_table(df, per_fold)
    lt = loao_table(df)
    ig = importance_tables()
    write_summary(summ, ab, lt, ig, sel)
    fig_r2_by_horizon(summ)
    for h in H:
        fig_r2_by_asset(df, h)
        fig_loao(lt, h)
    fig_time_of_day(df, 15)
    fig_importance(ig, 15)
    import p4_report_figures
    p4_report_figures.main()
    print((TAB / 'summary.md').read_text())


if __name__ == '__main__':
    main()
