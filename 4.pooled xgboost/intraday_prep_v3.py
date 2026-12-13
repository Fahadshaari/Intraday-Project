"""Intraday volatility project: shared data cleaning and feature construction (v3).

Usage
    python intraday_prep_v3.py --zip intraday.zip                  # build, check, print summary
    python intraday_prep_v3.py --zip intraday.zip --out panel.parquet

    # in a notebook
    from intraday_prep_v3 import *
    data = build_panel('intraday.zip')
    panel, feature_columns = data['panel'], data['feature_columns']
    train, val = get_split(5, 3)          # H=5, validation month = March

Cleaning rules
  1. Each CSV holds three blocks (trade / bid / ask) side by side; they are parsed separately and
     merged on timestamp, never by row. Two timestamp formats are accepted; unparseable rows
     (e.g. '#NAME?') are dropped. Prices must be > 0, activity >= 0.
  2. Regular hours only: 9:30-15:59 bars (390 per day). The 16:00 closing-auction bar, pre/post
     market, weekend and non-whole-minute stamps are dropped. Duplicated timestamps are dropped.
  3. Each asset-session is expanded to the full 390-minute grid. The trade price is carried
     forward within the session (previous tick); a minute without a trade has return 0 and zero
     volume/value/ticks, flagged by `no_trade`. Nothing is carried across the close.
  4. Crossed quotes (bid > ask) are removed; bid and ask are then carried forward within the session.
  5. Targets: y_h = log(RV_{t,h} + EPS), RV over the returns of minutes t+1..t+h, all inside the same
     session. Baseline: log(RV over the h minutes up to t + EPS).
  6. Rolling RV / return / activity / spread features use trading time (sessions joined end to end,
     overnight return excluded), so the open has features; high-low range features stay within the day.
  7. Cross-asset features: same-minute mean over the other assets (own asset excluded).
     Peer counts are kept as diagnostics (`n_peers_*`), not as features.
  8. TGP and USX are too illiquid to model; they only enter the cross-asset means.
"""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------- settings
H = (5, 15, 30)                 # forecast horizons in minutes
EPS = 1e-5                      # floor inside log(RV)
N_MIN = 390                     # regular-hours bars per session (9:30-15:59)
FIELDS = ['open', 'close', 'high', 'low', 'value', 'volume', 'ticks']
PRICE_FIELDS, ACTIVITY_FIELDS = FIELDS[:4], FIELDS[4:]
BLOCKS = [(0, 'trade'), (9, 'bid'), (18, 'ask')]     # column offset of each block in the CSV
CROSS_ASSET_COLS = ['return_1', 'rv_past_5', 'rv_past_15', 'rv_past_30']
EXCLUDED_ASSETS = {'TGP', 'USX'}
MIN_TRAIN_SESSIONS = 15
CV_MONTHS = (3, 4, 5, 6)
TEST_MONTH = 7
YEAR = 2021

_STATE: dict = {}               # filled by build_panel(); used by get_split() / fold_coverage()


# ----------------------------------------------------------------------------- parsing
def parse_block(raw: pd.DataFrame, offset: int, prefix: str) -> tuple[pd.DataFrame, int]:
    """Parse one trade/bid/ask block; keep regular-hours whole-minute bars only."""
    d = raw.iloc[:, offset:offset + 8].copy()
    d.columns = ['timestamp'] + [f'{prefix}_{c}' for c in FIELDS]
    s = d.timestamp.astype('string').str.strip()
    t = pd.to_datetime(s, format='%Y-%m-%d %H:%M:%S', errors='coerce')
    for fmt in ['%m/%d/%y %H:%M', '%m/%d/%y %H:%M:%S']:
        t = t.fillna(pd.to_datetime(s, format=fmt, errors='coerce'))
    d['timestamp'] = t
    for c in FIELDS:
        col = f'{prefix}_{c}'
        x = pd.to_numeric(d[col].astype(str).str.replace(',', '', regex=False), errors='coerce').astype('float64')
        d[col] = x.where(x > 0) if c in PRICE_FIELDS else x.where(x >= 0)
    minute = t.dt.hour * 60 + t.dt.minute
    d = d[minute.between(570, 959) & t.dt.second.eq(0) & t.dt.dayofweek.lt(5)]
    dup = int(d.timestamp.duplicated(keep=False).sum())
    return d.drop_duplicates('timestamp', keep=False), dup


def read_asset(z: zipfile.ZipFile, name: str) -> tuple[pd.DataFrame, list[int]]:
    """Read one CSV from the zip and merge its three blocks on timestamp."""
    with z.open(name) as f:
        raw = pd.read_csv(f, skiprows=4, header=None, low_memory=False)
    parts, dups = [], []
    for off, prefix in BLOCKS:
        b, n = parse_block(raw, off, prefix)
        parts.append(b)
        dups.append(n)
    d = (parts[0].merge(parts[1], on='timestamp', how='outer', validate='one_to_one')
                 .merge(parts[2], on='timestamp', how='outer', validate='one_to_one'))
    return d, dups


# ----------------------------------------------------------------------------- one asset
def _lag_cols(A: np.ndarray, k: int = 1) -> np.ndarray:
    """Column t-k aligned to column t inside each session (NaN for the first k minutes)."""
    out = np.full_like(A, np.nan)
    out[:, k:] = A[:, :-k]
    return out


def asset_frame(d: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Regular grid (sessions x 390 minutes), previous-tick prices, features and targets for one asset."""
    d = d.sort_values('timestamp')
    sessions = pd.DatetimeIndex(np.sort(d.timestamp.dt.normalize().unique()))
    S = len(sessions)
    offsets = pd.to_timedelta(np.arange(570, 570 + N_MIN), unit='min').to_numpy()
    grid = (sessions.to_numpy()[:, None] + offsets[None, :]).ravel()
    g = pd.DataFrame({'timestamp': grid}).merge(d, on='timestamp', how='left', validate='one_to_one')
    assert len(g) == S * N_MIN and d.timestamp.isin(g.timestamp).all()

    M = lambda x: np.asarray(x, dtype='float64').reshape(S, N_MIN)       # session x minute
    F = lambda A: np.asarray(A, dtype='float64').reshape(-1)
    tt = lambda x, k, op: getattr(pd.Series(x).rolling(k, min_periods=k), op)().to_numpy()      # trading time
    ws = lambda A, k, op: getattr(pd.DataFrame(A.T).rolling(k, min_periods=k), op)().to_numpy().T  # in session
    f: dict[str, np.ndarray] = {}

    # calendar
    g['session'] = g.timestamp.dt.normalize()
    mod = np.tile(np.arange(N_MIN), S)
    f['minute_of_day'] = mod
    f['day_of_week'] = g.timestamp.dt.dayofweek.to_numpy()
    f['tod_sin'] = np.sin(2 * np.pi * mod / N_MIN)
    f['tod_cos'] = np.cos(2 * np.pi * mod / N_MIN)
    f['tod_bucket'] = mod // 30

    # previous-tick trade price, carried forward within the session only
    C, O = M(g.trade_close), M(g.trade_open)
    traded = ~np.isnan(C)
    P = pd.DataFrame(C).ffill(axis=1).to_numpy()
    with np.errstate(divide='ignore', invalid='ignore'):
        lp = np.log(P)
        R = lp - _lag_cols(lp)                       # minute return; 0 when there was no trade
        first = traded & np.isnan(_lag_cols(P))      # first trade bar of the session
        R = np.where(first, np.log(C / O), R)        # its own open-to-close return
    f['no_trade'] = F(~traded)
    for p in ('trade', 'bid', 'ask'):
        for c in ACTIVITY_FIELDS:
            g[f'{p}_{c}'] = g[f'{p}_{c}'].fillna(0.0)    # no bar = no activity in that minute

    # price and volatility features
    r, r2 = F(R), F(R ** 2)
    HI = np.where(np.isnan(M(g.trade_high)), P, M(g.trade_high))   # no trade: the carried price
    LO = np.where(np.isnan(M(g.trade_low)), P, M(g.trade_low))
    for h in (1, 5, 15, 30):
        f[f'return_{h}'] = tt(r, h, 'sum')
        f[f'rv_past_{h}'] = np.sqrt(tt(r2, h, 'sum'))
        hi, lo = ws(HI, h, 'max'), ws(LO, h, 'min')
        with np.errstate(divide='ignore', invalid='ignore'):
            f[f'range_{h}'] = F((hi - lo) / P)
            f[f'dist_high_{h}'] = F(P / hi - 1)
            f[f'dist_low_{h}'] = F(P / lo - 1)

    # targets: sum of r^2 over t+1..t+h in the same session, every minute priced
    R2 = R ** 2
    fin = np.isfinite(R2)
    cs = np.zeros((S, N_MIN + 1)); cs[:, 1:] = np.cumsum(np.where(fin, R2, 0.0), axis=1)
    cn = np.zeros((S, N_MIN + 1)); cn[:, 1:] = np.cumsum(fin, axis=1)
    for h in H:
        fut = np.full((S, N_MIN), np.nan)
        tot = cs[:, h + 1:] - cs[:, 1:N_MIN - h + 1]
        cnt = cn[:, h + 1:] - cn[:, 1:N_MIN - h + 1]
        fut[:, :N_MIN - h] = np.where(cnt == h, np.maximum(tot, 0.0), np.nan)
        f[f'future_rv_{h}'] = F(np.sqrt(fut))
        f[f'y_{h}'] = np.log(f[f'future_rv_{h}'] + EPS)
        f[f'baseline_{h}'] = np.log(f[f'rv_past_{h}'] + EPS)
    f['rv_ratio_5_30'] = f['rv_past_5'] / (f['rv_past_30'] + EPS)

    # trading activity
    for c in ['trade_volume', 'trade_value', 'trade_ticks']:
        x = g[c].to_numpy()
        for h in H:
            f[f'{c}_sum_{h}'] = tt(x, h, 'sum')
            f[f'{c}_mean_{h}'] = tt(x, h, 'mean')
    for h in H:
        f[f'no_trade_share_{h}'] = tt(f['no_trade'], h, 'mean')
    f['volume_acceleration'] = g.trade_volume.to_numpy() / (f['trade_volume_mean_30'] + EPS) - 1
    V = M(g.trade_volume)
    prior = np.full_like(V, np.nan)
    prior[1:] = np.cumsum(V, axis=0)[:-1] / np.arange(1, S)[:, None]   # mean over earlier sessions
    prior[:5] = np.nan                                                  # need >= 5 earlier sessions
    f['volume_relative_tod'] = F(V / (prior + EPS))

    # quotes: crossed quotes removed, then carried forward within the session
    bid_c, ask_c = M(g.bid_close), M(g.ask_close)
    crossed = bid_c > ask_c
    if crossed.any():
        g.loc[F(crossed).astype(bool), [f'{p}_{c}' for p in ('bid', 'ask') for c in PRICE_FIELDS]] = np.nan
    B = pd.DataFrame(np.where(crossed, np.nan, bid_c)).ffill(axis=1).to_numpy()
    A = pd.DataFrame(np.where(crossed, np.nan, ask_c)).ffill(axis=1).to_numpy()
    with np.errstate(divide='ignore', invalid='ignore'):
        MID = (A + B) / 2
        SP = np.where(A >= B, (A - B) / MID, np.nan)
        f['spread'] = F(SP)
        f['spread_change'] = F(SP - _lag_cols(SP))
        f['mid_return'] = F(np.log(MID) - _lag_cols(np.log(MID)))
    for h in H:
        f[f'spread_mean_{h}'] = tt(f['spread'], h, 'mean')
        f[f'spread_std_{h}'] = tt(f['spread'], h, 'std')
    for c in ['volume', 'value', 'ticks']:
        b, a = g[f'bid_{c}'].to_numpy(), g[f'ask_{c}'].to_numpy()
        f[f'imbalance_{c}'] = (b - a) / (b + a + EPS)

    # previous session and overnight gap (overnight known from the session's first trade onwards)
    with np.errstate(divide='ignore', invalid='ignore'):
        prev_last = np.r_[np.nan, P[:-1, -1]]
        has_trade = traded.any(axis=1)
        first_col = np.where(has_trade, traded.argmax(axis=1), N_MIN)
        first_open = np.where(has_trade, O[np.arange(S), np.minimum(first_col, N_MIN - 1)], np.nan)
        known = np.arange(N_MIN)[None, :] >= first_col[:, None]
        f['overnight_return'] = F(np.where(known, np.log(first_open / prev_last)[:, None], np.nan))
        n_prev = np.r_[0, fin[:-1].sum(axis=1)]
        prev_rv = np.r_[np.nan, np.sqrt(np.nansum(R2[:-1], axis=1))]
        f['prev_session_rv'] = F(np.repeat(np.where(n_prev > 0, prev_rv, np.nan)[:, None], N_MIN, axis=1))

    g = pd.concat([g, pd.DataFrame(f, index=g.index)], axis=1)
    info = dict(sessions=S, grid_rows=len(g), trade_bars=int(traded.sum()),
                no_trade_minutes=int((~traded).sum()),
                minutes_before_first_trade=int(np.isnan(P).sum()), crossed_quotes=int(crossed.sum()))
    return g, info


# ----------------------------------------------------------------------------- full panel
def add_cross_asset(d: pd.DataFrame) -> pd.DataFrame:
    """Same-minute mean over the other assets with a value (own asset excluded)."""
    for c in CROSS_ASSET_COLS:
        grp = d.groupby('timestamp')[c]
        n = grp.transform('count') - d[c].notna().astype(int)
        d[f'other_assets_{c}'] = (grp.transform('sum') - d[c].fillna(0)) / n.replace(0, np.nan)
        d[f'n_peers_{c}'] = n                  # diagnostic only, not a feature
    return d


def build_panel(zip_path: str | Path = 'intraday.zip', verbose: bool = True) -> dict:
    """Parse all assets, build features/targets, and return the shared objects."""
    chunks, audit = [], []
    with zipfile.ZipFile(zip_path) as z:
        for name in sorted(z.namelist()):
            if not name.lower().endswith('.csv') or '__MACOSX' in name:
                continue
            asset = Path(name).stem
            d, dups = read_asset(z, name)
            g, info = asset_frame(d)
            g['asset'] = asset
            n_valid = {h: int(g[f'y_{h}'].notna().sum()) for h in H}
            audit.append(dict(asset=asset, duplicate_trade_rows=dups[0], duplicate_bid_rows=dups[1],
                              duplicate_ask_rows=dups[2], **info,
                              **{f'valid_y_{h}': n_valid[h] for h in H},
                              **{f'zero_rv_share_{h}': round(float((g[f'future_rv_{h}'] == 0).sum() / max(n_valid[h], 1)), 4)
                                 for h in H}))
            chunks.append(g)
            if verbose:
                print(f'{asset:5s} {len(g):6d} rows', flush=True)

    d = add_cross_asset(pd.concat(chunks, ignore_index=True))
    d = d.replace([np.inf, -np.inf], np.nan)
    d['month'] = d.timestamp.dt.strftime('%Y-%m')
    d['sample_role'] = np.select([d.timestamp.lt(f'{YEAR}-07-01'), d.timestamp.lt(f'{YEAR}-08-01')],
                                 ['development', 'test'], default='unused_august')
    for h in H:
        d[f'label_end_{h}'] = (d.timestamp + pd.Timedelta(minutes=h)).where(d[f'y_{h}'].notna())
    d = d.sort_values(['timestamp', 'asset']).reset_index(drop=True)

    excluded = {'asset', 'timestamp', 'session', 'month', 'sample_role'}
    price_levels = {f'{p}_{c}' for p in ('trade', 'bid', 'ask') for c in PRICE_FIELDS}
    features = [c for c in d if c not in excluded | price_levels
                and not c.startswith(('future_rv_', 'y_', 'label_end_', 'baseline_', 'n_peers_'))]
    d[features] = d[features].astype('float64')
    out = dict(
        panel=d,
        feature_columns=features,
        audit_df=pd.DataFrame(audit),
        MODEL_ASSETS=sorted(set(d.asset) - EXCLUDED_ASSETS),
        # level features that act as a hidden asset ID in a pooled model without asset ID
        SCALE_DEPENDENT_FEATURES=[c for c in features if c.startswith(('trade_volume', 'trade_value', 'trade_ticks'))
                                  or c in {f'{p}_{a}' for p in ('bid', 'ask') for a in ACTIVITY_FIELDS}],
        # drop these for the trade-only ablation
        QUOTE_FEATURES=[c for c in features if c.startswith(('bid_', 'ask_', 'spread', 'mid_return', 'imbalance_'))],
    )
    _STATE.update(out)
    if verbose:
        print('Total rows:', len(d), '| valid targets:', {h: int(d[f'y_{h}'].notna().sum()) for h in H},
              '| features:', len(features), flush=True)
    return out


# ----------------------------------------------------------------------------- splits
def _panel(panel):
    if panel is not None:
        return panel
    assert 'panel' in _STATE, 'run build_panel() first or pass panel='
    return _STATE['panel']


def _raw_split(h, validation_month, assets, panel):
    assert h in H
    start = pd.Timestamp(f'{YEAR}-{validation_month:02d}-01')
    end = start + pd.offsets.MonthBegin(1)
    valid = panel[f'y_{h}'].notna() & panel[f'baseline_{h}'].notna() & panel.asset.isin(assets)
    train = panel.loc[valid & (panel[f'label_end_{h}'] < start)]
    val = panel.loc[valid & (panel.timestamp >= start) & (panel.timestamp < end) & (panel[f'label_end_{h}'] < end)]
    return train, val


def _kept_assets(train, val, assets, min_sessions):
    n_tr, n_va = train.groupby('asset').session.nunique(), val.asset.value_counts()
    return [a for a in assets if n_tr.get(a, 0) >= min_sessions and n_va.get(a, 0) > 0]


def get_split(h, validation_month, assets=None, min_sessions=MIN_TRAIN_SESSIONS, panel=None):
    """Expanding-window split; training targets end before the validation month starts.
    Assets lacking history in a fold are dropped from both sides."""
    panel = _panel(panel)
    assets = _STATE.get('MODEL_ASSETS') if assets is None else list(assets)
    train, val = _raw_split(h, validation_month, assets, panel)
    keep = _kept_assets(train, val, assets, min_sessions)
    return train[train.asset.isin(keep)], val[val.asset.isin(keep)]


def fold_coverage(assets=None, min_sessions=MIN_TRAIN_SESSIONS, panel=None) -> pd.DataFrame:
    """Train/validation rows per asset, horizon and fold; `kept` = used by get_split."""
    panel = _panel(panel)
    assets = _STATE.get('MODEL_ASSETS') if assets is None else list(assets)
    rows = []
    for h in H:
        for m in CV_MONTHS + (TEST_MONTH,):
            train, val = _raw_split(h, m, assets, panel)
            keep = set(_kept_assets(train, val, assets, min_sessions))
            n_tr, n_va = train.asset.value_counts(), val.asset.value_counts()
            n_s = train.groupby('asset').session.nunique()
            for a in assets:
                rows.append(dict(horizon=h, fold='test' if m == TEST_MONTH else f'cv_{m:02d}', asset=a,
                                 train_rows=int(n_tr.get(a, 0)), train_sessions=int(n_s.get(a, 0)),
                                 val_rows=int(n_va.get(a, 0)), kept=a in keep))
    return pd.DataFrame(rows)


def other_assets_without(df: pd.DataFrame, held_out: str, panel=None) -> pd.DataFrame:
    """Leave-one-asset-out: recompute other_assets_* for rows of df as if `held_out` were absent."""
    panel = _panel(panel)
    out = df.copy()
    for c in CROSS_ASSET_COLS:
        xb = out.timestamp.map(panel.loc[panel.asset == held_out].set_index('timestamp')[c])
        has = (xb.notna() & (out.asset != held_out)).to_numpy()
        n = out[f'n_peers_{c}'].to_numpy(dtype='float64')
        total = out[f'other_assets_{c}'].to_numpy() * n
        with np.errstate(divide='ignore', invalid='ignore'):
            new = np.where(n - 1 > 0, (total - xb.fillna(0).to_numpy()) / (n - 1), np.nan)
        out[f'other_assets_{c}'] = np.where(has, new, out[f'other_assets_{c}'].to_numpy())
        out[f'n_peers_{c}'] = n - has
    return out


# ----------------------------------------------------------------------------- checks
def run_checks(data: dict) -> None:
    """Structural checks; raises AssertionError on failure."""
    p, feats = data['panel'], data['feature_columns']
    assert not p.duplicated(['asset', 'timestamp']).any(), 'duplicate (asset, timestamp)'
    assert not any(c in feats for c in ['trade_close', 'bid_close', 'ask_close']), 'price levels in features'
    assert not any(c.startswith(('y_', 'future_rv_', 'label_end_', 'baseline_', 'n_peers_')) for c in feats)
    assert all(p[c].dtype == 'float64' for c in feats), 'features must be float64'
    for h in H:
        last = p.loc[p[f'y_{h}'].notna(), 'minute_of_day'].max()
        assert last == N_MIN - 1 - h, f'target for H={h} crosses the close'
        le = p[f'label_end_{h}'].dropna()
        assert (le.dt.normalize() == p.loc[le.index, 'session']).all(), f'label_end_{h} leaves the session'


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--zip', default='intraday.zip', help='path to intraday.zip')
    ap.add_argument('--out', default=None, help='optional .parquet path to save the panel')
    args = ap.parse_args()
    data = build_panel(args.zip)
    run_checks(data)
    pd.set_option('display.width', 200)
    pd.set_option('display.max_columns', 30)
    print('\nAudit\n', data['audit_df'].to_string(index=False))
    cov = fold_coverage()
    print('\nSkipped (asset, fold, horizon):\n', cov[~cov.kept].to_string(index=False))
    m = data['MODEL_ASSETS']
    p = data['panel']
    usable = {h: int((p.asset.isin(m) & p[f'y_{h}'].notna() & p[f'baseline_{h}'].notna()).sum()) for h in H}
    print('\nUsable rows (model assets, target and baseline present):', usable)
    if args.out:
        p.to_parquet(args.out, index=False)
        print('Saved', args.out)
    print('All checks passed.')


if __name__ == '__main__':
    main()
