"""Rebuild the report figures from the exported July evaluation tables."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent / "p4_outputs"
OUT = ROOT / "report_figures"
raw, norm = "pooled_noid", "pooled_id_norm"


def read(name):
    return pd.read_csv(ROOT / "tables" / (name + ".csv"))


def plot(fig, name, dpi=240):
    fig.savefig(OUT / (name + ".png"), dpi=dpi)
    plt.close(fig)

def style(ax):
    ax.grid(axis='y', color='#DFE7EB')
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=8, colors='#213645')
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1), ncol=3, fontsize=8, frameon=False)

def importance():
    g = read('importance_by_group').query('horizon==15').pivot(index='group', columns='pipeline', values='gain_share').reindex(['price / volatility', 'activity', 'cross-asset', 'quote', 'calendar', 'asset ID']).fillna(0)
    fig, ax = plt.subplots(figsize=(7, 1.87))
    fig.subplots_adjust(left=0.2, right=0.94, bottom=0.04, top=0.81)
    y = np.arange(6)
    for i, (k, c, label) in enumerate([(raw, '#486593', 'Raw'), (norm, '#00786E', 'Normalized + ID')]):
        v = g[k].values * 100
        ax.barh(y + (i - 0.5) * 0.4, v, 0.34, color=c, label=label)
        for j, b in enumerate(v):
            ax.text(b + 1, j + (i - 0.5) * 0.4, '%.1f' % b if b else '—', va='center', fontsize=7, color='#17334B')
    ax.set_yticks(y, ['Price / volatility', 'Trading activity', 'Peer averages', 'Quotes', 'Calendar', 'Stock ID'])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xticks([])
    style(ax)
    ax.grid(False)
    plot(fig, 'fig1_importance_h15')

def transfer():
    l = read('loao_by_asset')
    a = l[l.horizon == 15].sort_values('R2_loao_norm')
    fig, ax = plt.subplots(figsize=(7, 1.99))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.17, top=0.82)
    x = np.arange(len(a))
    ax.vlines(x, a.R2_loao_noid, a.R2_loao_norm, color='#A4B8C4', lw=2)
    for k, c, t in [('noid', '#BB5828', 'Raw'), ('norm', '#00786E', 'Normalized')]:
        ax.scatter(x, a['R2_loao_' + k], s=30, color=c, label=t, zorder=4)
    ax.set_xticks(x, a.asset)
    ax.set_yticks([0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_xlim(-0.6, 14.6)
    style(ax)
    plot(fig, 'fig2_loao_h15')

def time_and_regime():
    def subset(f):
        return read('test_by_' + f).query("pipeline=='pooled_id_norm' and horizon==15")
    a = subset('time_of_day').sort_values('tod')
    b = subset('regime').set_index('regime').loc[['low', 'mid', 'high']]
    fig, (l, r) = plt.subplots(1, 2, figsize=(7, 2.16), gridspec_kw={'width_ratios': [1.55, 1]})
    fig.subplots_adjust(left=0.059, right=0.992, top=0.702, bottom=0.156, wspace=0.16)
    for ax, title in zip([l, r], ['A   Half-hour start time (Eastern)', 'B   Market volatility']):
        ax.set_title(title, fontsize=9, loc='left', color='#17334B', weight='bold', pad=6)
        ax.set_ylim(0, 0.5)
        ax.set_yticks(np.arange(0, 0.51, 0.1))
        ax.tick_params(labelsize=7.8, length=0, colors='#284156', pad=3)
        ax.grid(axis='y', color='#DFE7EB', lw=0.65)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
    for j, (k, t, c) in enumerate([('RMSE_baseline', 'Historical baseline', '#112949'), ('RMSE', 'Pooled XGBoost (normalized + ID)', '#B64E1B')]):
        l.plot(a.tod, a[k], color=c, marker='o', ms=3.3, lw=1.6)
        bars = r.bar(np.arange(3) + (j - 0.5) * 0.41, b[k], width=0.395, color=c, label=t)
        r.bar_label(bars, fmt='%.3f', fontsize=7, padding=2, color=c)
    l.set_xticks(range(0, 13, 2), [str(h) + ':30' for h in range(9, 16)])
    l.set_xlim(-0.36, 12.36)
    r.set_xticks(range(3), ['Low', 'Medium', 'High'])
    fig.legend(loc='upper center', frameon=False, ncol=2, fontsize=8.5, bbox_to_anchor=(0.5, 1.02))
    plot(fig, 'supplement_rmse_h15', 320)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with plt.style.context("default"):
        importance()
        transfer()
        time_and_regime()


if __name__ == "__main__":
    main()
