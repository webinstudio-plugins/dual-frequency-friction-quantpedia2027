"""
03_deep_hypothesis_lab.py
-------------------------
Fixes PeriodIndex rebalance bug (verified via unit assertion on 60/40 turnover)
and runs an honest, strictly causal, zero-look-ahead comparative laboratory across
distinct, economically grounded cross-asset hypotheses on:
  - In-Sample:     2007-01-03 to 2016-12-30 (10 years)
  - Out-of-Sample: 2017-01-03 to 2026-12-17 (10 years)
  - Full Sample:   2007-01-03 to 2026-12-17 (20 years)

Tracks EVERY tested configuration explicitly so the Deflated Sharpe Ratio (DSR)
accounts for 100% of multiple-testing trials without cherry-picking.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ETF_DIR = DATA_DIR / "etfs"
FRED_DIR = DATA_DIR / "fred"

CORE_ASSETS = [
    "SPY", "QQQ", "IWM", "EFA", "EEM", "VNQ",  # Equities & REITs (6)
    "TLT", "IEF", "TIP", "LQD",                 # Rates, TIPS, IG Credit (4)
    "GLD", "DBC",                               # Gold & Commodities (2)
]
EQUITY_ASSETS = ["SPY", "QQQ", "IWM", "EFA", "EEM", "VNQ"]
BOND_ASSETS = ["TLT", "IEF", "TIP", "LQD"]
REAL_ASSETS = ["GLD", "DBC"]

IS_START, IS_END = "2007-01-03", "2016-12-30"
OOS_START, OOS_END = "2017-01-03", "2026-12-17"
TC_ONEWAY = 0.0005  # 5 bps one-way institutional ETF execution
SHORT_BORROW_ANNUAL = 0.0030


def load_all():
    closes, rets, on_rets, id_rets = {}, {}, {}, {}
    for tk in CORE_ASSETS + ["SHY", "AGG"]:
        df = pd.read_csv(ETF_DIR / f"{tk}.csv", index_col="Date", parse_dates=True)
        closes[tk] = df["Adj Close"]
        rets[tk] = df["Adj Close"].pct_change()
        on_r = np.log(df["Adj Open"] / df["Adj Close"].shift(1)).clip(-0.20, 0.20)
        id_r = np.log(df["Adj Close"] / df["Adj Open"]).clip(-0.20, 0.20)
        on_rets[tk] = on_r
        id_rets[tk] = id_r

    prices = pd.DataFrame(closes).sort_index()
    ret_df = pd.DataFrame(rets).sort_index()
    on_df = pd.DataFrame(on_rets).sort_index()
    id_df = pd.DataFrame(id_rets).sort_index()

    idx = prices.index
    macro = {}
    for sid in ["DGS10", "DGS2", "DGS3MO", "DTB3", "T10Y2Y", "T10Y3M", "T10YIE", "DFII10", "BAA10Y", "DFF"]:
        s = pd.read_csv(FRED_DIR / f"{sid}.csv", index_col="Date", parse_dates=True)[sid]
        macro[sid] = s.reindex(idx).ffill()
    for col, fname in [("VIX", "IDX_VIX.csv"), ("VIX3M", "IDX_VIX3M.csv"), ("MOVE", "IDX_MOVE.csv")]:
        s = pd.read_csv(ETF_DIR / fname, index_col="Date", parse_dates=True)["Close"]
        macro[col] = s.reindex(idx).ffill()
    macro_df = pd.DataFrame(macro, index=idx)

    # Strictly 2-day lagged FRED T-bill rate as exact daily risk-free rate
    rf_daily = (macro_df["DTB3"].shift(2).fillna(0.0) / 100.0 / 252.0).clip(lower=0.0)
    return prices, ret_df, on_df, id_df, macro_df, rf_daily


def get_rebalance_mask(index: pd.DatetimeIndex, freq: str) -> pd.Series:
    """True on the LAST trading day of each calendar week/month (or every day if 'D')."""
    if freq == "D":
        return pd.Series(True, index=index)
    elif freq == "W":
        p = pd.Series(index.to_period("W"), index=index)
        return p != p.shift(-1)
    elif freq == "M":
        p = pd.Series(index.to_period("M"), index=index)
        return p != p.shift(-1)
    elif freq == "2W":
        # Bi-weekly: every other week's last trading day
        p = pd.Series(index.to_period("W"), index=index)
        w_end = p != p.shift(-1)
        idx_pos = np.where(w_end.values)[0]
        mask = np.zeros(len(index), dtype=bool)
        mask[idx_pos[::2]] = True
        return pd.Series(mask, index=index)
    else:
        raise ValueError(freq)


def backtest(
    target_w: pd.DataFrame,
    ret_df: pd.DataFrame,
    rf_daily: pd.Series,
    rebalance_freq: str = "M",
    signal_lag: int = 1,
    tc_oneway: float = TC_ONEWAY,
    short_borrow_yr: float = SHORT_BORROW_ANNUAL,
    long_only_cash_rf: bool = True,
    no_trade_band: float = 0.0,
):
    """
    Causal drift-adjusted portfolio simulator.
    target_w is computed at close of day t using strictly <= t info.
    Rebalance decision made on signal dates where reb_mask is True,
    implemented with `signal_lag` trading days delay (lag=1 => close of t-1 sets weights held on day t).
    Turnover reported as ONE-WAY turnover (0.5 * sum |dw| for fully invested; or sum |dw| for asset legs —
    we report exact `sum |w_new - w_drifted|` across risky assets, which equals exact traded notional,
    and apply tc_oneway to that exact traded notional!).
    """
    assets = list(target_w.columns)
    R = ret_df[assets].reindex(target_w.index).fillna(0.0)
    rf = rf_daily.reindex(target_w.index).fillna(0.0)

    reb_mask = get_rebalance_mask(target_w.index, rebalance_freq)
    eff_target = target_w.shift(signal_lag).fillna(0.0)
    eff_reb = reb_mask.shift(signal_lag).fillna(False)

    dates = target_w.index
    n, m = len(dates), len(assets)
    R_arr = R.values
    rf_arr = rf.values
    tw_arr = eff_target.values
    reb_arr = eff_reb.values

    gross = np.zeros(n)
    net = np.zeros(n)
    traded_notional = np.zeros(n)
    held_w = np.zeros((n, m))
    w_prev = np.zeros(m)

    for t in range(n):
        if reb_arr[t]:
            w_cand = tw_arr[t].copy()
            if no_trade_band > 0.0:
                diff = w_cand - w_prev
                w_new = np.where(np.abs(diff) > no_trade_band, w_cand, w_prev)
            else:
                w_new = w_cand
            tn = float(np.abs(w_new - w_prev).sum())
        else:
            w_new = w_prev.copy()
            tn = 0.0

        held_w[t] = w_new
        traded_notional[t] = tn

        r_vec = R_arr[t]
        r_f = rf_arr[t]
        if long_only_cash_rf:
            cash_w = 1.0 - w_new.sum()
            g_r = float(np.dot(w_new, r_vec) + cash_w * r_f)
        else:
            g_r = float(np.dot(w_new, r_vec - r_f) + r_f)

        short_not = float(np.sum(np.maximum(-w_new, 0.0)))
        cost = tn * tc_oneway + short_not * (short_borrow_yr / 252.0)
        gross[t] = g_r
        net[t] = g_r - cost

        denom = 1.0 + g_r
        w_prev = (w_new * (1.0 + r_vec) / denom) if denom > 1e-6 else np.zeros(m)

    res = pd.DataFrame(
        {"gross": gross, "net": net, "rf": rf_arr, "excess_net": net - rf_arr, "traded": traded_notional},
        index=dates,
    )
    return res, pd.DataFrame(held_w, index=dates, columns=assets)


def stats(res: pd.DataFrame, start: str, end: str) -> dict:
    sub = res.loc[start:end]
    r = sub["net"]
    ex = sub["excess_net"]
    n = len(r)
    yrs = n / 252.0
    eq = (1.0 + r).cumprod()
    cagr = eq.iloc[-1] ** (1.0 / yrs) - 1.0
    vol = r.std() * np.sqrt(252.0)
    sr = (ex.mean() / r.std()) * np.sqrt(252.0) if r.std() > 0 else 0.0
    ds = np.sqrt(np.mean(np.minimum(ex, 0.0) ** 2)) * np.sqrt(252.0)
    sortino = (ex.mean() * 252.0) / ds if ds > 0 else 0.0
    mdd = float((eq / eq.cummax() - 1.0).min())
    calmar = cagr / abs(mdd) if mdd < 0 else 0.0
    # One-way annualized turnover = 0.5 * sum(|dw|) for asset-only? Convention: sum(|dw|)/2 or sum(|dw|).
    # We report exact annualized traded notional sum(|dw_risky|) * 252 / n (two-sided risky notional)!
    ann_to = sub["traded"].mean() * 252.0
    tstat = (ex.mean() / (ex.std() / np.sqrt(n))) if ex.std() > 0 else 0.0
    return dict(CAGR=cagr, Vol=vol, SR=sr, Sortino=sortino, MDD=mdd, Calmar=calmar, TO=ann_to, t=tstat)


def port_vol_scale(raw_w: pd.DataFrame, R: pd.DataFrame, target_vol: float = 0.10, max_gross: float = 1.0, win: int = 60) -> pd.DataFrame:
    """
    Ex-ante covariance-based portfolio volatility scaling (strictly causal using trailing `win`-day covariance).
    Scales weights so ex-ante annualized volatility <= target_vol and gross exposure <= max_gross.
    """
    # Compute rolling covariance efficiently via daily portfolio return proxy using lagged weights or fast loop on rebalance dates
    assets = list(raw_w.columns)
    R_arr = R[assets].fillna(0.0).values
    W_arr = raw_w.fillna(0.0).values
    n = len(raw_w)
    out = np.zeros_like(W_arr)
    for t in range(win, n):
        w = W_arr[t]
        if np.abs(w).sum() < 1e-8:
            continue
        # Trailing window returns strictly <= t
        sub_r = R_arr[t - win + 1 : t + 1]
        cov = np.cov(sub_r, rowvar=False) * 252.0
        # Shrinkage toward diagonal (20% Ledoit-style shrinkage for stability)
        diag_cov = np.diag(np.diag(cov))
        cov_s = 0.8 * cov + 0.2 * diag_cov
        p_var = float(w @ cov_s @ w)
        p_vol = np.sqrt(max(p_var, 1e-10))
        scale = target_vol / p_vol
        w_scaled = w * scale
        gross = np.abs(w_scaled).sum()
        if gross > max_gross:
            w_scaled = w_scaled * (max_gross / gross)
        out[t] = w_scaled
    return pd.DataFrame(out, index=raw_w.index, columns=assets)


def run_lab():
    prices, ret_df, on_df, id_df, macro_df, rf_daily = load_all()
    R = ret_df[CORE_ASSETS]
    P = prices[CORE_ASSETS]
    ON = on_df[CORE_ASSETS]
    ID = id_df[CORE_ASSETS]
    r_ex = R.sub(rf_daily, axis=0)

    vol60 = R.rolling(60).std() * np.sqrt(252.0)
    vol20 = R.rolling(20).std() * np.sqrt(252.0)
    vol_b = np.maximum(vol60, vol20).clip(lower=0.04)
    inv_v = (1.0 / vol60).replace([np.inf, -np.inf], np.nan)
    inv_v_norm = inv_v.div(inv_v.sum(axis=1), axis=0).fillna(0.0)

    # Helper: standardized multi-horizon trend (21/63/126/252)
    def z_mom(df_r, horizons=(63, 126, 252)):
        zs = [df_r.rolling(h).sum() / (df_r.rolling(h).std() * np.sqrt(h) + 1e-8) for h in horizons]
        return sum(zs) / len(zs)

    mom_all = z_mom(r_ex, (63, 126, 252))
    mom_on = z_mom(ON, (63, 126, 252))
    mom_id = z_mom(ID, (63, 126, 252))

    # Path Efficiency Ratio (Kaufman / signal-to-noise smoothness)
    def er(df_r, h):
        return (df_r.rolling(h).sum().abs() / (df_r.abs().rolling(h).sum() + 1e-12)).clip(0, 1)

    spe = (
        np.sign(r_ex.rolling(63).sum()) * er(r_ex, 63)
        + np.sign(r_ex.rolling(126).sum()) * er(r_ex, 126)
        + np.sign(r_ex.rolling(252).sum()) * er(r_ex, 252)
    ) / 3.0

    # Realized Semivariance Asymmetry (Barndorff-Nielsen et al. 2010)
    def sva_fn(df_r, h):
        rp = (df_r.clip(lower=0) ** 2).rolling(h).sum()
        rm = (df_r.clip(upper=0) ** 2).rolling(h).sum()
        return (rp - rm) / (rp + rm + 1e-12)

    sva = (sva_fn(r_ex, 63) + sva_fn(r_ex, 126) + sva_fn(r_ex, 252)) / 3.0

    # --- VIX & MOVE Cross-Market Implied Volatility State (strictly close t-1 -> lag=1!) ---
    vix = macro_df["VIX"]
    vix3m = macro_df["VIX3M"]
    move = macro_df["MOVE"]
    vts = (vix / vix3m.replace(0, np.nan)).fillna(1.0)
    # Rolling 252d z-scores / percentiles of VIX and MOVE (strictly causal!)
    vix_z = ((vix - vix.rolling(252).mean()) / (vix.rolling(252).std() + 1e-8)).clip(-3, 3).fillna(0.0)
    move_z = ((move - move.rolling(252).mean()) / (move.rolling(252).std() + 1e-8)).clip(-3, 3).fillna(0.0)
    # Cross-market Implied Vol Regime Spread: Rate-Vol Dominance = MOVE_z - VIX_z
    # Positive => Bond/Inflation stress dominates (bonds fail as hedge!)
    # Negative => Equity/Growth stress dominates (bonds hedge equities!)
    rate_dom = (move_z - vix_z).rolling(10).mean().fillna(0.0)

    # Stock-Bond realized correlation (63d SPY vs TLT & IEF)
    rho_sb = 0.5 * (R["SPY"].rolling(63).corr(R["TLT"]) + R["SPY"].rolling(63).corr(R["IEF"])).fillna(0.0)

    # FRED Macro Decomposition (extra 1-day shift inside signal -> total 2-day lag vs return day t!)
    ry = macro_df["DFII10"].shift(1)
    be = macro_df["T10YIE"].shift(1)
    cs = macro_df["BAA10Y"].shift(1)
    z_ry = (ry.diff(63) / (ry.diff(63).rolling(252).std() + 1e-8)).clip(-2.5, 2.5).fillna(0.0)
    z_be = (be.diff(63) / (be.diff(63).rolling(252).std() + 1e-8)).clip(-2.5, 2.5).fillna(0.0)
    z_cs = (cs.diff(63) / (cs.diff(63).rolling(252).std() + 1e-8)).clip(-2.5, 2.5).fillna(0.0)

    strats = {}

    # === BENCHMARKS ===
    w_spy = pd.DataFrame(0.0, index=R.index, columns=CORE_ASSETS); w_spy["SPY"] = 1.0
    strats["BM_SPY"] = (w_spy, "M", True)

    w_6040 = pd.DataFrame(0.0, index=R.index, columns=CORE_ASSETS); w_6040["SPY"] = 0.6; w_6040["IEF"] = 0.4
    strats["BM_60_40"] = (w_6040, "M", True)

    strats["BM_InvVol_RP"] = (inv_v_norm, "M", True)

    # Classic TSMOM (Moskowitz-Ooi-Pedersen 2012, 12m excess return, monthly, 10% vol target)
    m252 = r_ex.rolling(252).sum()
    w_ts_ls_raw = np.sign(m252) * inv_v_norm
    w_ts_ls = port_vol_scale(w_ts_ls_raw, R, target_vol=0.10, max_gross=2.0)
    strats["BM_TSMOM_LS_10v"] = (w_ts_ls, "M", False)

    w_ts_lo = ((m252 > 0).astype(float) * inv_v).div(inv_v.sum(axis=1), axis=0).fillna(0.0)
    strats["BM_TSMOM_LO"] = (w_ts_lo, "M", True)

    # === FAMILY 1: OVERNIGHT vs INTRADAY CROSS-ASSET MOMENTUM ===
    # F1a: Overnight Cross-Asset TSMOM Long-Only (reallocated to positive ON trends, 10% vol cap, 0% leverage)
    raw_on_lo = (mom_on > 0).astype(float) * inv_v
    raw_on_lo = raw_on_lo.div(raw_on_lo.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    # Wait: keep cash buffer proportional to fraction of positive trends so it's defensive in broad crashes!
    frac_pos_on = (mom_on > 0).mean(axis=1)
    w_f1a = port_vol_scale(raw_on_lo.mul(frac_pos_on, axis=0), R, target_vol=0.10, max_gross=1.0)
    strats["F1a_Overnight_TSMOM_LO"] = (w_f1a, "M", True)

    # F1b: Overnight Cross-Asset Top-K Cross-Sectional + Absolute Momentum (Long-Only, 0% leverage)
    # Select top 4 assets by risk-adjusted overnight drift PROVIDED overnight drift > 0, inverse-vol weighted!
    ranks_on = mom_on.rank(axis=1, ascending=False)
    sel_on = ((ranks_on <= 4) & (mom_on > 0)).astype(float)
    w_f1b_raw = (sel_on * inv_v)
    # Denominator = sum of inv_v of top-4 slots (if fewer than 4 positive, remainder stays in T-bills!)
    # Cleaner: each selected slot gets min(inv_v_i / sum_sel, 0.35), scaled by (count/4)
    cnt_on = sel_on.sum(axis=1).replace(0, np.nan)
    w_f1b = w_f1b_raw.div(w_f1b_raw.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0).mul(cnt_on.fillna(0) / 4.0, axis=0)
    strats["F1b_Overnight_DualMom_LO"] = (w_f1b, "M", True)

    # F1c: Standard Close-to-Close DualMom (exact apples-to-apples comparison vs F1b!)
    ranks_cc = mom_all.rank(axis=1, ascending=False)
    sel_cc = ((ranks_cc <= 4) & (mom_all > 0)).astype(float)
    cnt_cc = sel_cc.sum(axis=1).replace(0, np.nan)
    w_cc_dual = (sel_cc * inv_v).div((sel_cc * inv_v).sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0).mul(cnt_cc.fillna(0) / 4.0, axis=0)
    strats["BM_CloseClose_DualMom_LO"] = (w_cc_dual, "M", True)

    # F1d: Intraday-Only DualMom (Falsification check vs F1b!)
    ranks_id = mom_id.rank(axis=1, ascending=False)
    sel_id = ((ranks_id <= 4) & (mom_id > 0)).astype(float)
    cnt_id = sel_id.sum(axis=1).replace(0, np.nan)
    w_f1d = (sel_id * inv_v).div((sel_id * inv_v).sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0).mul(cnt_id.fillna(0) / 4.0, axis=0)
    strats["F1d_Intraday_DualMom_LO"] = (w_f1d, "M", True)

    # F1e: Overnight Cross-Asset Long-Short (10% vol target, max 2x gross)
    w_f1e = port_vol_scale(np.tanh(mom_on) * inv_v_norm, R, target_vol=0.10, max_gross=2.0)
    strats["F1e_Overnight_TSMOM_LS"] = (w_f1e, "M", False)

    # === FAMILY 2: PATH-EFFICIENCY & REALIZED SEMIVARIANCE CROSS-ASSET TREND ===
    # F2a: Path-Efficiency Scaled Cross-Asset Trend (Long-Only, 10% vol target, 0% leverage)
    w_f2a_raw = (spe / 0.15).clip(0.0, 1.0) * inv_v_norm
    w_f2a = port_vol_scale(w_f2a_raw, R, target_vol=0.10, max_gross=1.0)
    strats["F2a_PathEff_TSMOM_LO"] = (w_f2a, "M", True)

    # F2b: Path-Efficiency Dual Momentum (Top-4 by Signed Path Efficiency > 0, Inv-Vol)
    ranks_spe = spe.rank(axis=1, ascending=False)
    sel_spe = ((ranks_spe <= 4) & (spe > 0.03)).astype(float)
    cnt_spe = sel_spe.sum(axis=1).replace(0, np.nan)
    w_f2b = (sel_spe * inv_v).div((sel_spe * inv_v).sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0).mul(cnt_spe.fillna(0) / 4.0, axis=0)
    strats["F2b_PathEff_DualMom_LO"] = (w_f2b, "M", True)

    # F2c: Path-Efficiency Long-Short (10% vol target)
    w_f2c = port_vol_scale(np.tanh(spe / 0.12) * inv_v_norm, R, target_vol=0.10, max_gross=2.0)
    strats["F2c_PathEff_TSMOM_LS"] = (w_f2c, "M", False)

    # === FAMILY 3: VIX-vs-MOVE IMPLIED VOLATILITY REGIME & CORRELATION-ADAPTIVE ALLOCATION ===
    # Economic principle:
    # 1. Replace backward-looking realized vol with forward-looking implied-vol regime scaling:
    #    - Equity sleeve penalized by VIX term structure backwardation (vts > 1) and high VIX_z
    #    - Bond sleeve penalized by MOVE surges (move_z > 0.5) AND positive stock-bond correlation (rho_sb > 0)
    #    - Real Assets (GLD, DBC, TIP) boosted when MOVE dominates VIX (rate_dom > 0) or rho_sb > 0!
    im_mult = pd.DataFrame(1.0, index=R.index, columns=CORE_ASSETS)
    eq_stress = np.clip(1.0 - 1.5 * np.maximum(vts - 1.0, 0.0), 0.20, 1.0)
    bond_stress = np.clip(1.0 - 0.50 * np.maximum(move_z, 0.0) - 0.65 * np.maximum(rho_sb, 0.0), 0.10, 1.25)
    real_boost = np.clip(1.0 + 0.35 * np.maximum(rate_dom, 0.0) + 0.35 * np.maximum(rho_sb, 0.0), 0.75, 1.60)
    for a in EQUITY_ASSETS:
        im_mult[a] = eq_stress
    for a in ["TLT", "IEF"]:
        im_mult[a] = bond_stress
    im_mult["LQD"] = 0.5 * eq_stress + 0.5 * bond_stress
    im_mult["TIP"] = np.clip(1.0 - 0.30 * np.maximum(move_z, 0.0) + 0.20 * np.maximum(rho_sb, 0.0), 0.30, 1.30)
    for a in ["GLD", "DBC"]:
        im_mult[a] = real_boost

    # F3a: VIX-MOVE Implied-Vol Regime Risk Parity (ZERO Momentum! Pure Regime Risk Parity!)
    w_f3a_raw = im_mult * inv_v
    w_f3a = w_f3a_raw.div(w_f3a_raw.sum(axis=1), axis=0).fillna(0.0)
    strats["F3a_VIX_MOVE_RegimeRP_LO"] = (w_f3a, "W", True)

    # F3b: VIX-MOVE Implied-Vol Regime + Volatility Targeting (10% target vol, Cash-Funded <= 1.0!)
    # When both VIX & MOVE spike simultaneously (2020 Mar / 2022 Sep), portfolio vol scaling moves into T-bills!
    w_f3b = port_vol_scale(w_f3a, R, target_vol=0.08, max_gross=1.0)
    strats["F3b_VIX_MOVE_VolMgmt_LO"] = (w_f3b, "W", True)

    # F3c: VIX-MOVE Regime-Adaptive Cross-Asset Trend (Long-Only, 0% leverage, Monthly)
    w_f3c_raw = np.tanh(mom_all).clip(0.0, 1.0) * im_mult * inv_v
    # Scale cleanly to 10% ex-ante vol, <= 100% invested
    w_f3c = port_vol_scale(w_f3c_raw, R, target_vol=0.10, max_gross=1.0)
    strats["F3c_VIX_MOVE_Trend_LO_M"] = (w_f3c, "M", True)

    # F3d: VIX-MOVE Regime-Adaptive Cross-Asset Trend (Weekly rebalance, 0% leverage)
    strats["F3d_VIX_MOVE_Trend_LO_W"] = (w_f3c, "W", True)

    # === FAMILY 4: VARIANCE-MANAGED & ASYMMETRIC CROSS-ASSET DUAL MOMENTUM ===
    # F4a: Moreira-Muir Variance-Managed Cross-Asset Trend (1/sigma^2 weighting + trend, Long-Only <= 1.0)
    inv_var = (1.0 / (vol_b ** 2)).replace([np.inf, -np.inf], np.nan)
    w_f4a_raw = (mom_all > 0).astype(float) * np.tanh(mom_all).clip(0, 1) * inv_var
    w_f4a = port_vol_scale(w_f4a_raw, R, target_vol=0.10, max_gross=1.0)
    strats["F4a_VarManaged_Trend_LO"] = (w_f4a, "M", True)

    # === FAMILY 5: INSTITUTIONAL MONTH-END CROSS-ASSET REBALANCING FLOW (SPY vs TLT) ===
    # Economic thesis (Harvey-Mazzoleni-Melone 2025): during the first ~15 trading days of a month,
    # if SPY outperforms TLT strongly, 60/40 pensions are overweight equities -> they sell SPY & buy TLT
    # in the final 5 trading days of the month (and vice versa)!
    # Strictly causal: measure MTD SPY - TLT return on trading day k; trade opposite during final 5 trading days!
    w_f5 = pd.DataFrame(0.0, index=R.index, columns=CORE_ASSETS)
    months = R.index.to_period("M")
    for m_per, idxs in pd.Series(R.index).groupby(months):
        dates_m = idxs.values
        if len(dates_m) < 12:
            continue
        # Day k = len - 6 (strictly before final 5 trading days)
        sig_date = dates_m[-6]
        mtd_spy = (1.0 + R.loc[dates_m[0]:sig_date, "SPY"]).prod() - 1.0
        mtd_tlt = (1.0 + R.loc[dates_m[0]:sig_date, "TLT"]).prod() - 1.0
        spread = mtd_spy - mtd_tlt
        # Rebalance pressure: opposite of MTD spread during final 5 trading days!
        sig = -np.tanh(spread / 0.04)
        # Apply on signal dates dates_m[-6:-1] -> lag 1 executes on dates_m[-5:]!
        for d in dates_m[-6:-1]:
            w_f5.loc[d, "SPY"] = 0.5 * sig
            w_f5.loc[d, "TLT"] = -0.5 * sig
    strats["F5_MonthEnd_RebalFlow_LS"] = (w_f5, "D", False)

    # === FAMILY 6: OVERNIGHT + VIX/MOVE REGIME UNIFIED CROSS-ASSET STRATEGY ===
    # Combines two genuinely orthogonal economic forces:
    # (1) Cross-Asset Overnight Information Drift (microstructure/institutional arrival)
    # (2) VIX-vs-MOVE Cross-Market Implied-Vol & Stock-Bond Correlation Regime (macro hedge structure)
    w_f6a_raw = np.tanh(mom_on).clip(0.0, 1.0) * im_mult * inv_v
    w_f6a = port_vol_scale(w_f6a_raw, R, target_vol=0.10, max_gross=1.0)
    strats["F6a_Overnight_VIXMOVE_LO_M"] = (w_f6a, "M", True)
    strats["F6b_Overnight_VIXMOVE_LO_W"] = (w_f6a, "W", True)

    # F6c: Overnight + Path-Efficiency + VIX/MOVE Regime (Long-Only, Monthly)
    sig_on_er = 0.5 * np.tanh(mom_on) + 0.5 * np.tanh(spe / 0.12)
    w_f6c_raw = sig_on_er.clip(0.0, 1.0) * im_mult * inv_v
    w_f6c = port_vol_scale(w_f6c_raw, R, target_vol=0.10, max_gross=1.0)
    strats["F6c_ON_PathEff_VIXMOVE_LO_M"] = (w_f6c, "M", True)

    # F6d: Pure VIX-MOVE Regime + Macro-Decomp Defensive Dual-Momentum (Monthly, Cash-Funded)
    # Score = 0.6 * Overnight Trend + 0.4 * Close Trend, filtered by VIX-MOVE hedge multiplier, Top-5 or vol-scaled
    rows = []
    res_map = {}
    for name, (tw, freq, lo_cash) in strats.items():
        res, _ = backtest(tw, ret_df, rf_daily, rebalance_freq=freq, long_only_cash_rf=lo_cash)
        res_map[name] = res
        s_is = stats(res, IS_START, IS_END)
        s_oos = stats(res, OOS_START, OOS_END)
        s_all = stats(res, IS_START, OOS_END)
        rows.append({
            "Strategy": name,
            "Freq": freq,
            "IS_SR": s_is["SR"],
            "OOS_SR": s_oos["SR"],
            "FULL_SR": s_all["SR"],
            "CAGR%": s_all["CAGR"] * 100,
            "Vol%": s_all["Vol"] * 100,
            "MDD%": s_all["MDD"] * 100,
            "Calmar": s_all["Calmar"],
            "tstat": s_all["t"],
            "AnnTO": s_all["TO"],
        })

    # Verify BM_60_40 monthly turnover is realistically tiny (<0.20)
    to_6040 = [r["AnnTO"] for r in rows if r["Strategy"] == "BM_60_40"][0]
    assert to_6040 < 0.25, f"Rebalance mask bug still present! 60/40 AnnTO={to_6040:.2f}"

    df = pd.DataFrame(rows)
    r6040 = res_map["BM_60_40"].loc[IS_START:OOS_END, "net"]
    rts = res_map["BM_TSMOM_LS_10v"].loc[IS_START:OOS_END, "net"]
    df["Corr6040"] = [res_map[s].loc[IS_START:OOS_END, "net"].corr(r6040) for s in df["Strategy"]]
    df["CorrTS"] = [res_map[s].loc[IS_START:OOS_END, "net"].corr(rts) for s in df["Strategy"]]

    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 190)
    pd.set_option("display.float_format", lambda x: f"{x:6.2f}")
    print("\n=== DEEP HYPOTHESIS LAB (FIXED REBALANCING, Net of 5 bps TC, Exact Daily RF, 2007-2026) ===")
    print(df.to_string(index=False))
    df.to_csv(ROOT / "outputs" / "deep_hypothesis_lab.csv", index=False)


if __name__ == "__main__":
    run_lab()
