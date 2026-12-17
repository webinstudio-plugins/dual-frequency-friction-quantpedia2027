"""
02_hypothesis_screening.py
--------------------------
Rigorous, zero-look-ahead empirical screening of 4 distinct, economically motivated
systematic cross-asset strategies against institutional benchmarks on a strict
10-year In-Sample (2007-2016) / 10-year Out-of-Sample (2017-2026) protocol.

All signals are strictly lagged (t-1 close -> t return for ETFs; t-2 -> t for FRED
macro series to respect H.15 / Moody's reporting delay).
All returns include exact drift-adjusted transaction costs (5 bps one-way default)
and exact daily risk-free rate on uninvested cash (FRED DTB3).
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
    "TLT", "IEF", "TIP", "LQD",                 # Sovereign Rates, TIPS, IG Credit (4)
    "GLD", "DBC",                               # Gold & Broad Commodities (2)
]
RISK_ASSETS = ["SPY", "QQQ", "IWM", "EFA", "EEM", "VNQ", "LQD", "DBC"]
SAFE_RATES = ["TLT", "IEF"]
INFLATION_HEDGES = ["GLD", "TIP", "DBC"]

IS_START, IS_END = "2007-01-03", "2016-12-30"
OOS_START, OOS_END = "2017-01-03", "2026-12-17"
TC_ONEWAY = 0.0005  # 5 bps one-way institutional ETF execution cost
SHORT_BORROW_ANNUAL = 0.0030  # 30 bps/yr borrow cost on short notional


def load_data():
    closes, opens, adj_opens, rets, on_rets, id_rets = {}, {}, {}, {}, {}, {}
    for tk in CORE_ASSETS + ["SHY"]:
        df = pd.read_csv(ETF_DIR / f"{tk}.csv", index_col="Date", parse_dates=True)
        closes[tk] = df["Adj Close"]
        opens[tk] = df["Open"]
        adj_opens[tk] = df["Adj Open"]
        rets[tk] = df["Adj Close"].pct_change()
        # Clean overnight vs intraday log returns
        on_r = np.log(df["Adj Open"] / df["Adj Close"].shift(1))
        id_r = np.log(df["Adj Close"] / df["Adj Open"])
        # Guard against any raw data anomaly (>30% single open jump)
        on_r = on_r.clip(-0.25, 0.25)
        id_r = id_r.clip(-0.25, 0.25)
        on_rets[tk] = on_r
        id_rets[tk] = id_r

    prices = pd.DataFrame(closes).sort_index()
    ret_df = pd.DataFrame(rets).sort_index()
    on_df = pd.DataFrame(on_rets).sort_index()
    id_df = pd.DataFrame(id_rets).sort_index()

    # Load volatility indices
    vix = pd.read_csv(ETF_DIR / "IDX_VIX.csv", index_col="Date", parse_dates=True)["Close"]
    vix3m = pd.read_csv(ETF_DIR / "IDX_VIX3M.csv", index_col="Date", parse_dates=True)["Close"]
    move = pd.read_csv(ETF_DIR / "IDX_MOVE.csv", index_col="Date", parse_dates=True)["Close"]

    # Load FRED macro series aligned to ETF trading calendar (ffill only past observations!)
    idx = prices.index
    fred = {}
    for sid in ["DGS10", "DGS2", "DGS3MO", "DTB3", "T10Y2Y", "T10Y3M", "T10YIE", "DFII10", "BAA10Y", "DFF"]:
        s = pd.read_csv(FRED_DIR / f"{sid}.csv", index_col="Date", parse_dates=True)[sid]
        fred[sid] = s.reindex(idx).ffill()
    fred_df = pd.DataFrame(fred)
    fred_df["VIX"] = vix.reindex(idx).ffill()
    fred_df["VIX3M"] = vix3m.reindex(idx).ffill()
    fred_df["MOVE"] = move.reindex(idx).ffill()

    # Exact daily risk-free rate from lagged DTB3 (2-day lag to avoid any H.15 timing leak)
    rf_daily = (fred_df["DTB3"].shift(2).fillna(0.0) / 100.0) / 252.0
    rf_daily = rf_daily.clip(lower=0.0)

    return prices, ret_df, on_df, id_df, fred_df, rf_daily


def backtest_weights(
    target_w: pd.DataFrame,
    ret_df: pd.DataFrame,
    rf_daily: pd.Series,
    tc_oneway: float = TC_ONEWAY,
    short_borrow_yr: float = SHORT_BORROW_ANNUAL,
    signal_lag: int = 1,
    rebalance_freq: str = "W-FRI",  # 'D', 'W-FRI', 'ME'
    long_only_cash_rf: bool = True,
):
    """
    Strictly causal drift-adjusted portfolio backtester.
    target_w: target weights indexed by signal date t (computed strictly from info <= t).
    signal_lag=1 means signal at close of t-1 sets position held during day t (return r_t).
    If rebalance_freq != 'D', target weights are only updated on rebalance dates and drift in between!
    """
    assets = list(target_w.columns)
    R = ret_df[assets].reindex(target_w.index).fillna(0.0)
    rf = rf_daily.reindex(target_w.index).fillna(0.0)

    # Determine rebalance mask on signal dates
    if rebalance_freq == "D":
        reb_mask = pd.Series(True, index=target_w.index)
    elif rebalance_freq == "W-FRI":
        # Rebalance on last trading day of each calendar week
        wk = target_w.index.to_period("W")
        reb_mask = pd.Series(wk != wk.shift(-1), index=target_w.index)
    elif rebalance_freq == "ME":
        mo = target_w.index.to_period("M")
        reb_mask = pd.Series(mo != mo.shift(-1), index=target_w.index)
    else:
        raise ValueError(rebalance_freq)

    # Apply signal lag: decision made at close of t-signal_lag takes effect for return on day t
    eff_target = target_w.shift(signal_lag).fillna(0.0)
    eff_reb = reb_mask.shift(signal_lag).fillna(False)

    dates = target_w.index
    n = len(dates)
    m = len(assets)
    R_arr = R.values
    rf_arr = rf.values
    tw_arr = eff_target.values
    reb_arr = eff_reb.values

    port_ret_gross = np.zeros(n)
    port_ret_net = np.zeros(n)
    turnovers = np.zeros(n)
    held_w = np.zeros((n, m))

    w_prev = np.zeros(m)  # drifted weights entering day t BEFORE rebalance

    for t in range(n):
        if reb_arr[t]:
            w_new = tw_arr[t].copy()
            to = np.abs(w_new - w_prev).sum()
        else:
            w_new = w_prev.copy()
            to = 0.0

        held_w[t] = w_new
        turnovers[t] = to

        # Compute return on day t
        r_vec = R_arr[t]
        r_f = rf_arr[t]
        if long_only_cash_rf:
            # Cash balance = 1 - sum(w_new) earns risk-free rate (or pays rf if leveraged > 1)
            cash_w = 1.0 - w_new.sum()
            gross_r = float(np.dot(w_new, r_vec) + cash_w * r_f)
        else:
            # Self-financing futures/excess-return overlay on top of T-bill collateral:
            # Each long/short weight earns (r_i - rf), plus 100% collateral earns rf!
            gross_r = float(np.dot(w_new, r_vec - r_f) + r_f)

        short_notional = float(np.sum(np.maximum(-w_new, 0.0)))
        borrow_cost = short_notional * (short_borrow_yr / 252.0)
        tc_cost = to * tc_oneway

        net_r = gross_r - tc_cost - borrow_cost
        port_ret_gross[t] = gross_r
        port_ret_net[t] = net_r

        # Update drifted weights at end of day t
        denom = 1.0 + gross_r
        if denom > 1e-6:
            w_prev = w_new * (1.0 + r_vec) / denom
        else:
            w_prev = np.zeros(m)

    res = pd.DataFrame(
        {
            "gross": port_ret_gross,
            "net": port_ret_net,
            "rf": rf_arr,
            "excess_net": port_ret_net - rf_arr,
            "turnover": turnovers,
        },
        index=dates,
    )
    w_df = pd.DataFrame(held_w, index=dates, columns=assets)
    return res, w_df


def perf_stats(res: pd.DataFrame, start: str, end: str) -> dict:
    sub = res.loc[start:end]
    r = sub["net"]
    ex = sub["excess_net"]
    n = len(r)
    yrs = n / 252.0
    eq = (1.0 + r).cumprod()
    cagr = eq.iloc[-1] ** (1.0 / yrs) - 1.0
    vol = r.std() * np.sqrt(252.0)
    sharpe = (ex.mean() / r.std()) * np.sqrt(252.0) if r.std() > 0 else 0.0
    downside = np.sqrt(np.mean(np.minimum(ex, 0.0) ** 2)) * np.sqrt(252.0)
    sortino = (ex.mean() * 252.0) / downside if downside > 0 else 0.0
    dd = eq / eq.cummax() - 1.0
    mdd = float(dd.min())
    calmar = cagr / abs(mdd) if mdd < 0 else 0.0
    ann_to = sub["turnover"].mean() * 252.0  # one-way annualized turnover
    t_stat = (ex.mean() / (ex.std() / np.sqrt(n))) if ex.std() > 0 else 0.0
    return {
        "CAGR": cagr,
        "Vol": vol,
        "Sharpe": sharpe,
        "Sortino": sortino,
        "MaxDD": mdd,
        "Calmar": calmar,
        "AnnTO": ann_to,
        "tstat": t_stat,
    }


def inverse_vol_weights(rets: pd.DataFrame, vol_win: int = 60, cap: float = 0.25) -> pd.DataFrame:
    vol = rets.rolling(vol_win).std() * np.sqrt(252.0)
    inv_v = 1.0 / vol.replace(0, np.nan)
    w = inv_v.div(inv_v.sum(axis=1), axis=0).fillna(0.0)
    return w.clip(upper=cap)


# ---------------------------------------------------------------------------
# BENCHMARKS & 4 HYPOTHESIS FAMILIES
# ---------------------------------------------------------------------------
def build_strategies(prices, ret_df, on_df, id_df, fred_df, rf_daily):
    R = ret_df[CORE_ASSETS]
    P = prices[CORE_ASSETS]
    vol60 = R.rolling(60).std() * np.sqrt(252.0)
    vol20 = R.rolling(20).std() * np.sqrt(252.0)
    # Blend fast/slow vol (max of 20d and 60d avoids underestimating crisis vol)
    vol_blend = np.maximum(vol60, vol20).clip(lower=0.04)

    strategies = {}

    # --- BENCHMARK 1: SPY Buy & Hold ---
    w_spy = pd.DataFrame(0.0, index=R.index, columns=CORE_ASSETS)
    w_spy["SPY"] = 1.0
    strategies["BM_SPY"] = (w_spy, "ME", True)

    # --- BENCHMARK 2: 60/40 SPY / IEF ---
    w_6040 = pd.DataFrame(0.0, index=R.index, columns=CORE_ASSETS)
    w_6040["SPY"] = 0.60
    w_6040["IEF"] = 0.40
    strategies["BM_60_40"] = (w_6040, "ME", True)

    # --- BENCHMARK 3: Equal Risk Contribution (Inverse-Vol Risk Parity, Long-Only) ---
    inv_v = (1.0 / vol60).replace([np.inf, -np.inf], np.nan)
    w_rp = inv_v.div(inv_v.sum(axis=1), axis=0).fillna(0.0)
    strategies["BM_InvVol_RP"] = (w_rp, "ME", True)

    # --- BENCHMARK 4: Classic TSMOM (Moskowitz-Ooi-Pedersen 2012, 12m, Long-Short 10% vol target) ---
    mom252 = P.pct_change(252) - rf_daily.rolling(252).sum().values[:, None]
    sig_tsmom = np.sign(mom252)
    w_tsmom_ls = (sig_tsmom * (0.10 / vol60) / len(CORE_ASSETS)).clip(-0.35, 0.35)
    # Scale to 10% ex-ante diagonal vol approx, cap gross <= 2.0
    gross = w_tsmom_ls.abs().sum(axis=1).replace(0, np.nan)
    scale_cap = np.minimum(1.0, 2.0 / gross).fillna(1.0)
    w_tsmom_ls = w_tsmom_ls.mul(scale_cap, axis=0)
    strategies["BM_Classic_TSMOM_LS"] = (w_tsmom_ls, "ME", False)

    # --- BENCHMARK 5: Classic Dual/TSMOM Long-Only (12m > 0, Inv-Vol weighted, rest Cash) ---
    pos_mom = (mom252 > 0).astype(float)
    w_tsmom_lo = (pos_mom * inv_v).div(inv_v.sum(axis=1), axis=0).fillna(0.0)
    strategies["BM_Classic_TSMOM_LO"] = (w_tsmom_lo, "ME", True)

    # =========================================================================
    # HYPOTHESIS 1: Cross-Asset Overnight vs. Intraday Information Momentum
    # (Lou, Polk & Skouras 2019 extended to Multi-Asset ETFs)
    # =========================================================================
    ON = on_df[CORE_ASSETS]
    ID = id_df[CORE_ASSETS]
    # Multi-horizon overnight cumulative log-return (63d, 126d, 252d)
    on_mom = (ON.rolling(63).sum() + ON.rolling(126).sum() + ON.rolling(252).sum()) / 3.0
    id_mom = (ID.rolling(63).sum() + ID.rolling(126).sum() + ID.rolling(252).sum()) / 3.0
    # H1a: Overnight-only Long-Only (allocate to assets with positive overnight drift, inv-vol)
    w_h1a = ((on_mom > 0).astype(float) * inv_v).div(inv_v.sum(axis=1), axis=0).fillna(0.0)
    strategies["H1a_Overnight_MOM_LO"] = (w_h1a, "W-FRI", True)

    # H1b: Overnight-only Long-Short (vol-targeted)
    z_on = np.tanh(on_mom / (ON.rolling(126).std() * np.sqrt(126) + 1e-8))
    w_h1b = (z_on * (0.12 / vol_blend) / len(CORE_ASSETS)).clip(-0.35, 0.35)
    g1b = w_h1b.abs().sum(axis=1).replace(0, np.nan)
    w_h1b = w_h1b.mul(np.minimum(1.0, 2.0 / g1b).fillna(1.0), axis=0)
    strategies["H1b_Overnight_MOM_LS"] = (w_h1b, "W-FRI", False)

    # H1c: Overnight-minus-Intraday Tug-of-War (long positive ON, fade overextended ID)
    on_z = on_mom / (ON.rolling(126).std() * np.sqrt(126) + 1e-8)
    id_z = id_mom / (ID.rolling(126).std() * np.sqrt(126) + 1e-8)
    tow = np.tanh(0.75 * on_z - 0.25 * id_z)
    w_h1c = (tow * (0.12 / vol_blend) / len(CORE_ASSETS)).clip(-0.35, 0.35)
    g1c = w_h1c.abs().sum(axis=1).replace(0, np.nan)
    w_h1c = w_h1c.mul(np.minimum(1.0, 2.0 / g1c).fillna(1.0), axis=0)
    strategies["H1c_Overnight_TugOfWar_LS"] = (w_h1c, "W-FRI", False)

    # H1d: Overnight vs Intraday Diagnostic (Intraday-only MOM LO as falsification!)
    w_h1_id = ((id_mom > 0).astype(float) * inv_v).div(inv_v.sum(axis=1), axis=0).fillna(0.0)
    strategies["H1_Diag_Intraday_MOM_LO"] = (w_h1_id, "W-FRI", True)

    # =========================================================================
    # HYPOTHESIS 2: Path-Efficiency & Signed-Semivariance Cross-Asset Trend
    # =========================================================================
    # Multi-horizon trend t-stat (63d, 126d, 252d)
    r_ex = R.sub(rf_daily, axis=0)
    def er_ratio(df_r, L):
        num = df_r.rolling(L).sum().abs()
        den = df_r.abs().rolling(L).sum().replace(0, np.nan)
        return (num / den).clip(0.0, 1.0)

    def semivar_asym(df_r, L):
        rv_p = (df_r.clip(lower=0.0) ** 2).rolling(L).sum()
        rv_m = (df_r.clip(upper=0.0) ** 2).rolling(L).sum()
        return ((rv_p - rv_m) / (rv_p + rv_m + 1e-12)).clip(-1.0, 1.0)

    # Signed Path Efficiency = sign(cum_ret) * ER(L) -> smoothly zero in whipsaws, +-1 in clean trends!
    spe_63 = np.sign(r_ex.rolling(63).sum()) * er_ratio(r_ex, 63)
    spe_126 = np.sign(r_ex.rolling(126).sum()) * er_ratio(r_ex, 126)
    spe_252 = np.sign(r_ex.rolling(252).sum()) * er_ratio(r_ex, 252)
    spe = (spe_63 + spe_126 + spe_252) / 3.0

    sva = (semivar_asym(r_ex, 63) + semivar_asym(r_ex, 126) + semivar_asym(r_ex, 252)) / 3.0

    # H2a: Path-Efficiency Trend (Long-Only, smooth conviction scaling)
    # Note typical ER of a random walk over L=126 is ~0.07; trend > 0.12-0.25 -> rescale cleanly
    conv_lo = (spe / 0.15).clip(0.0, 1.0)
    w_h2a = (conv_lo * inv_v).div(inv_v.sum(axis=1), axis=0).fillna(0.0)
    strategies["H2a_PathEfficiency_LO"] = (w_h2a, "W-FRI", True)

    # H2b: Signed-Semivariance + Path-Efficiency Combined (Long-Only)
    combo_pq = 0.5 * (spe / 0.15).clip(-1.5, 1.5) + 0.5 * (sva / 0.20).clip(-1.5, 1.5)
    w_h2b = (combo_pq.clip(0.0, 1.0) * inv_v).div(inv_v.sum(axis=1), axis=0).fillna(0.0)
    strategies["H2b_PathSemivar_LO"] = (w_h2b, "W-FRI", True)

    # H2c: Path-Efficiency + Semivariance Long-Short (vol-targeted)
    w_h2c = (np.tanh(combo_pq) * (0.14 / vol_blend) / len(CORE_ASSETS)).clip(-0.35, 0.35)
    g2c = w_h2c.abs().sum(axis=1).replace(0, np.nan)
    w_h2c = w_h2c.mul(np.minimum(1.0, 2.0 / g2c).fillna(1.0), axis=0)
    strategies["H2c_PathSemivar_LS"] = (w_h2c, "W-FRI", False)

    # =========================================================================
    # HYPOTHESIS 3: Real-Rate vs. Breakeven Inflation & Credit-Regime GTAA
    # (Campbell-Pflueger-Viceira 2020 decomposition, STRICTLY lagged FRED t-2!)
    # =========================================================================
    # Remember: backtest_weights shifts target_w by signal_lag=1.
    # So shifting FRED inside signal by 1 additional day gives total 2-day lag vs return day t!
    ry = fred_df["DFII10"].shift(1)      # 10Y Real Yield
    be = fred_df["T10YIE"].shift(1)      # 10Y Breakeven Inflation
    cs = fred_df["BAA10Y"].shift(1)      # Moody's Baa - 10Y UST Credit Spread

    # Z-scores of 63-day (1-quarter) macro momentum shocks (standardized by 252d rolling std)
    d_ry = ry.diff(63)
    z_ry = (d_ry / d_ry.rolling(252).std().replace(0, np.nan)).clip(-2.5, 2.5).fillna(0.0)
    d_be = be.diff(63)
    z_be = (d_be / d_be.rolling(252).std().replace(0, np.nan)).clip(-2.5, 2.5).fillna(0.0)
    d_cs = cs.diff(63)
    z_cs = (d_cs / d_cs.rolling(252).std().replace(0, np.nan)).clip(-2.5, 2.5).fillna(0.0)

    # Economic sign-mapping matrix (a priori economic theory, ZERO fitted betas!):
    # Equities (SPY,QQQ,IWM,EFA,EEM,VNQ): hurt by rising real rates (-z_ry) and widening credit (-z_cs)
    # Nominal Treasuries (TLT,IEF): hurt by rising real rates (-z_ry) AND rising breakeven (-z_be), helped by credit stress (+0.5*z_cs)
    # TIPS (TIP): hurt by rising real rates (-z_ry), insulated from breakeven (+0.25*z_be)
    # IG Credit (LQD): hurt by rising real rates (-0.7*z_ry) and widening credit (-z_cs)
    # Gold (GLD): helped by falling real rates (-z_ry), rising inflation (+0.5*z_be), credit stress (+0.5*z_cs)
    # Commodities (DBC): helped by rising breakeven (+z_be), hurt by severe credit stress (-0.5*z_cs)
    macro_score = pd.DataFrame(0.0, index=R.index, columns=CORE_ASSETS)
    for a in ["SPY", "QQQ", "IWM", "EFA", "EEM", "VNQ"]:
        macro_score[a] = -0.5 * z_ry - 0.5 * z_cs
    for a in ["TLT", "IEF"]:
        macro_score[a] = -0.6 * z_ry - 0.6 * z_be + 0.4 * z_cs
    macro_score["TIP"] = -0.8 * z_ry + 0.3 * z_be + 0.2 * z_cs
    macro_score["LQD"] = -0.5 * z_ry - 0.3 * z_be - 0.6 * z_cs
    macro_score["GLD"] = -0.7 * z_ry + 0.4 * z_be + 0.4 * z_cs
    macro_score["DBC"] = +0.8 * z_be - 0.4 * z_cs

    # H3a: Pure Macro-Decomposed GTAA (Long-Only, zero price momentum!)
    w_h3a = ( (macro_score > 0).astype(float) * (0.5 + 0.5 * np.tanh(macro_score)) * inv_v )
    w_h3a = w_h3a.div(inv_v.sum(axis=1), axis=0).fillna(0.0)
    strategies["H3a_Pure_MacroDecomp_LO"] = (w_h3a, "W-FRI", True)

    # H3b: Pure Macro-Decomposed Long-Short (zero price momentum!)
    w_h3b = (np.tanh(macro_score) * (0.12 / vol_blend) / len(CORE_ASSETS)).clip(-0.35, 0.35)
    g3b = w_h3b.abs().sum(axis=1).replace(0, np.nan)
    w_h3b = w_h3b.mul(np.minimum(1.0, 2.0 / g3b).fillna(1.0), axis=0)
    strategies["H3b_Pure_MacroDecomp_LS"] = (w_h3b, "W-FRI", False)

    # H3c: Macro-Confirmed Trend (combines theoretical macro regime + price trend)
    mom_blend = (
        R.rolling(63).sum() / (R.rolling(63).std() * np.sqrt(63) + 1e-8)
        + R.rolling(126).sum() / (R.rolling(126).std() * np.sqrt(126) + 1e-8)
        + R.rolling(252).sum() / (R.rolling(252).std() * np.sqrt(252) + 1e-8)
    ) / 3.0
    combo_m = 0.5 * np.tanh(macro_score) + 0.5 * np.tanh(mom_blend)
    w_h3c = (combo_m.clip(0.0, 1.0) * inv_v).div(inv_v.sum(axis=1), axis=0).fillna(0.0)
    strategies["H3c_MacroConfirmed_Trend_LO"] = (w_h3c, "W-FRI", True)

    w_h3d = (combo_m * (0.14 / vol_blend) / len(CORE_ASSETS)).clip(-0.35, 0.35)
    g3d = w_h3d.abs().sum(axis=1).replace(0, np.nan)
    w_h3d = w_h3d.mul(np.minimum(1.0, 2.0 / g3d).fillna(1.0), axis=0)
    strategies["H3d_MacroConfirmed_Trend_LS"] = (w_h3d, "W-FRI", False)

    # =========================================================================
    # HYPOTHESIS 4: Stock-Bond Correlation-Regime & Volatility-Structure Adaptive Allocation
    # =========================================================================
    # Realized 63-day stock-bond correlation (SPY vs IEF/TLT)
    rho_sb = R["SPY"].rolling(63).corr(R["TLT"]).fillna(0.0)
    # VIX term structure ratio (strictly close t-1 -> already lagged by signal_lag=1!)
    vts = (fred_df["VIX"] / fred_df["VIX3M"].replace(0, np.nan)).fillna(1.0)
    # Smooth stress dampener when VIX term structure inverts (vts > 1.0)
    eq_vol_mult = np.where(vts > 1.0, np.clip(1.0 - 1.5 * (vts - 1.0), 0.25, 1.0), 1.0)
    eq_vol_mult = pd.Series(eq_vol_mult, index=R.index)

    # Dynamic hedge regime:
    # When rho_sb < 0 (growth-shock regime): duration (TLT, IEF) is an active hedge
    # When rho_sb > 0 (inflation/rate-shock regime): duration loses hedge power -> penalize duration & boost GLD/TIP/DBC!
    hedge_mult = pd.DataFrame(1.0, index=R.index, columns=CORE_ASSETS)
    pos_rho = rho_sb.clip(lower=0.0)  # 0 when neg corr, up to +1 when pos corr
    neg_rho = (-rho_sb).clip(lower=0.0)
    for a in ["SPY", "QQQ", "IWM", "EFA", "EEM", "VNQ"]:
        hedge_mult[a] = eq_vol_mult * (1.0 - 0.35 * pos_rho)
    for a in ["TLT", "IEF"]:
        # Cut duration exposure strongly when stock-bond corr turns positive!
        hedge_mult[a] = (1.0 - 0.85 * pos_rho).clip(0.10, 1.25) + 0.25 * neg_rho
    for a in ["GLD", "DBC", "TIP"]:
        # Boost real-asset hedges when stock-bond corr turns positive!
        hedge_mult[a] = 1.0 + 0.50 * pos_rho

    # H4a: Correlation-Regime Adaptive Risk-Budgeted Trend (Long-Only, Cash-Funded)
    # Multi-horizon trend conviction + correlation-regime hedge budget
    trend_lo = np.tanh(mom_blend).clip(0.0, 1.0)
    raw_h4a = trend_lo * hedge_mult * inv_v
    # Normalize against full inverse-vol budget so uninvested risk sits in T-bills!
    denom_h4a = (hedge_mult * inv_v).sum(axis=1).replace(0, np.nan)
    w_h4a = raw_h4a.div(denom_h4a, axis=0).fillna(0.0)
    # Cap total weight at 1.0 (strictly 0% leverage!)
    s4a = w_h4a.sum(axis=1).replace(0, np.nan)
    w_h4a = w_h4a.mul(np.minimum(1.0, 1.0 / s4a).fillna(1.0), axis=0)
    strategies["H4a_CorrRegime_VTS_LO"] = (w_h4a, "W-FRI", True)

    # H4b: Correlation-Regime + Macro-Decomposed + Path-Efficiency (Synergy check, Long-Only)
    # Clean 3-pillar score: (1) Path-Quality Trend, (2) Real-Rate/Inflation/Credit Macro State, (3) Corr-Regime Hedge Budget
    w_h4b_raw = (0.5 * np.tanh(combo_pq).clip(0.0, 1.0) + 0.5 * np.tanh(macro_score).clip(0.0, 1.0)) * hedge_mult * inv_v
    w_h4b = w_h4b_raw.div(denom_h4a, axis=0).fillna(0.0)
    s4b = w_h4b.sum(axis=1).replace(0, np.nan)
    w_h4b = w_h4b.mul(np.minimum(1.0, 1.0 / s4b).fillna(1.0), axis=0)
    strategies["H4b_Macro_Path_CorrRegime_LO"] = (w_h4b, "W-FRI", True)

    return strategies


def main():
    prices, ret_df, on_df, id_df, fred_df, rf_daily = load_data()
    print(f"Loaded core universe ({len(CORE_ASSETS)} assets): {prices.dropna().index.min().date()} -> {prices.dropna().index.max().date()}")

    strategies = build_strategies(prices, ret_df, on_df, id_df, fred_df, rf_daily)

    rows = []
    res_map = {}
    for name, (tw, freq, lo_cash) in strategies.items():
        res, w_df = backtest_weights(tw, ret_df, rf_daily, rebalance_freq=freq, long_only_cash_rf=lo_cash)
        res_map[name] = res
        s_is = perf_stats(res, IS_START, IS_END)
        s_oos = perf_stats(res, OOS_START, OOS_END)
        s_all = perf_stats(res, IS_START, OOS_END)
        # Correlation with 60/40 and Classic TSMOM LS
        rows.append({
            "Strategy": name,
            "IS_SR": s_is["Sharpe"],
            "OOS_SR": s_oos["Sharpe"],
            "FULL_SR": s_all["Sharpe"],
            "FULL_CAGR": s_all["CAGR"] * 100,
            "FULL_Vol": s_all["Vol"] * 100,
            "FULL_MDD": s_all["MaxDD"] * 100,
            "FULL_Calmar": s_all["Calmar"],
            "FULL_t": s_all["tstat"],
            "AnnTO": s_all["AnnTO"],
        })

    df_out = pd.DataFrame(rows)
    # Add correlation with BM_60_40 and BM_Classic_TSMOM_LS
    r6040 = res_map["BM_60_40"].loc[IS_START:OOS_END, "net"]
    rtsmom = res_map["BM_Classic_TSMOM_LS"].loc[IS_START:OOS_END, "net"]
    df_out["Corr_6040"] = [res_map[s].loc[IS_START:OOS_END, "net"].corr(r6040) for s in df_out["Strategy"]]
    df_out["Corr_TSMOM"] = [res_map[s].loc[IS_START:OOS_END, "net"].corr(rtsmom) for s in df_out["Strategy"]]

    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 180)
    pd.set_option("display.float_format", lambda x: f"{x:6.2f}")
    print("\n=== HYPOTHESIS SCREENING RESULTS (Net of 5 bps one-way TC, Exact Daily RF, 2007-2026) ===")
    print(df_out.to_string(index=False))

    # Save screening summary for transparent DSR accounting
    out_dir = ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)
    df_out.to_csv(out_dir / "hypothesis_screening_table.csv", index=False)


if __name__ == "__main__":
    main()
