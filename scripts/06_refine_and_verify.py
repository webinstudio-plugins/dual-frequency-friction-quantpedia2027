"""
06_refine_and_verify.py
-----------------------
Tests exact structural properties before locking the final Dual-Friction strategy:
  1. True Information-Cutoff Delay test (MTD measured at T-5, T-6, T-7, T-8) for Month-End Rebalancing
  2. Subperiod breakdown (2003-2006, 2007-2016 IS, 2017-2026 OOS) of:
       (a) Month-End Rebalancing Push (T-4..T)
       (b) Day-1 Post-Rebalancing Snapback (T+1)
       (c) International Out-of-Universe check (EWJ, EWG, EWU vs IEF, AGG)
  3. Clean low-turnover Sleeve 1 (Path-Efficient Cross-Asset Momentum, smooth/buffered)
  4. Clean capped-leverage Unified Dual-Friction Strategy (both Long-Bias GTAA & Absolute-Return LS)
     with exact TC breakeven (0..40 bps) and Fama-French 5 + Momentum + TSMOM spanning regression!
"""

import os
import sys
from pathlib import Path
from importlib import import_module

import numpy as np
import pandas as pd
import statsmodels.api as sm

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ETF_DIR = DATA_DIR / "etfs"
FF_DIR = DATA_DIR / "french_factors"

sys.path.insert(0, str(ROOT / "scripts"))
lab = import_module("03_deep_hypothesis_lab")
deep = import_module("04_vein_deep_dive")

CORE_ASSETS = lab.CORE_ASSETS
IS_START, IS_END = lab.IS_START, lab.IS_END
OOS_START, OOS_END = lab.OOS_START, lab.OOS_END


def build_rebal_calendar(
    R: pd.DataFrame,
    eq_list,
    bd_list,
    meas_offset: int = 5,   # Measure MTD through T - meas_offset (e.g. 5 => close of T-5, 1d before T-4..T; 6 => T-6, 2d before!)
    hold_days: int = 5,     # Hold rebalancing flow during final `hold_days` of month (T-(hold_days-1) .. T)
    include_t1_snap: bool = False,  # Also capture Day T+1 post-rebalance reversal (1 day only!)
    snap_mult: float = 0.75,
    drift_thresh: float = 0.0,
    scale_denom: float = 0.04,
    leg_vol_target: float = 0.16,
    max_gross_sleeve: float = 1.50,
):
    """
    Strictly causal institutional calendar rebalancing flow engine.
    Notice:
      - Information cutoff is `meas_offset` trading days before Month-End T.
      - Position is entered at close of T - hold_days (so held on T-(hold_days-1) ... T).
      - Because `meas_offset >= hold_days`, there is ALWAYS >= (meas_offset - hold_days + 1) trading day(s)
        of causal separation between measuring MTD drift and earning returns!
      - Returns target weights indexed by EXECUTION signal date (so backtest with signal_lag=1 executes cleanly).
    """
    assert meas_offset >= hold_days, "meas_offset must be >= hold_days to preserve causality!"
    assets = list(R.columns)
    w = pd.DataFrame(0.0, index=R.index, columns=assets)
    vol60 = (R.rolling(60).std() * np.sqrt(252.0)).clip(lower=0.04)

    months = R.index.to_period("M")
    m_groups = [idxs.values for _, idxs in pd.Series(R.index).groupby(months)]

    for gi, dm in enumerate(m_groups):
        if len(dm) < meas_offset + 5:
            continue
        # Cutoff day: dm[-1 - meas_offset] (e.g., meas_offset=5 -> dm[-6] = T-5)
        cutoff_date = dm[-1 - meas_offset]
        sub_eq = R.loc[dm[0]:cutoff_date, eq_list].mean(axis=1)
        sub_bd = R.loc[dm[0]:cutoff_date, bd_list].mean(axis=1)
        mtd_eq = float((1.0 + sub_eq).prod() - 1.0)
        mtd_bd = float((1.0 + sub_bd).prod() - 1.0)
        spread = mtd_eq - mtd_bd

        if abs(spread) < drift_thresh:
            continue

        sig = -np.tanh(spread / scale_denom)  # counter-trend to MTD drift

        v_eq = vol60.loc[cutoff_date, eq_list]
        v_bd = vol60.loc[cutoff_date, bd_list]
        if v_eq.isna().any() or v_bd.isna().any():
            continue

        eq_inv = (1.0 / v_eq) / (1.0 / v_eq).sum()
        bd_inv = (1.0 / v_bd) / (1.0 / v_bd).sum()
        leg_vol_eq = float((eq_inv * v_eq).sum())
        leg_vol_bd = float((bd_inv * v_bd).sum())
        eq_not = np.clip(0.5 * (leg_vol_target / max(leg_vol_eq, 0.05)), 0.15, 0.85)
        bd_not = np.clip(0.5 * (leg_vol_target / max(leg_vol_bd, 0.05)), 0.15, 0.85)

        # Cap gross notional of sleeve
        tot_not = abs(sig) * (eq_not + bd_not)
        if tot_not > max_gross_sleeve:
            cap_s = max_gross_sleeve / tot_not
            eq_not *= cap_s
            bd_not *= cap_s

        # Signal dates: dm[-1 - hold_days : -1] (length = hold_days)
        # With signal_lag=1 in backtest(), these earn returns on dm[-hold_days:] (final `hold_days` of month)!
        for d in dm[-1 - hold_days : -1]:
            for a in eq_list:
                w.loc[d, a] = sig * eq_not * eq_inv[a]
            for a in bd_list:
                w.loc[d, a] = -sig * bd_not * bd_inv[a]

        # Optional Day T+1 Post-Rebalancing Snapback (1 day only!):
        # Signal placed at close of Month-End dm[-1] -> with lag=1, earns return ONLY on Day 1 of next month!
        if include_t1_snap:
            d_me = dm[-1]
            for a in eq_list:
                w.loc[d_me, a] = -snap_mult * sig * eq_not * eq_inv[a]
            for a in bd_list:
                w.loc[d_me, a] = +snap_mult * sig * bd_not * bd_inv[a]

    return w


def test_subperiods_and_international(ret_df, rf_daily):
    print("=== 1. SUBPERIOD BREAKDOWN: MONTH-END PUSH (T-4..T) vs DAY T+1 SNAPBACK & INTERNATIONAL ===")
    # Load extra international ETFs
    extra = {}
    for tk in ["EWJ", "EWG", "EWU"]:
        df = pd.read_csv(ETF_DIR / f"{tk}.csv", index_col="Date", parse_dates=True)
        extra[tk] = df["Adj Close"].pct_change()
    R_all = pd.concat([ret_df, pd.DataFrame(extra)], axis=1).sort_index()

    configs = [
        ("US+Dev Core (SPY,IWM,EFA vs TLT,IEF,LQD)", ["SPY", "IWM", "EFA"], ["TLT", "IEF", "LQD"], "2003-01-02"),
        ("Global 60/40 (SPY,IWM,EFA,EEM vs TLT,IEF,LQD)", ["SPY", "IWM", "EFA", "EEM"], ["TLT", "IEF", "LQD"], "2004-01-02"),
        ("INTL Out-of-Univ (EWJ,EWG,EWU vs AGG,IEF)", ["EWJ", "EWG", "EWU"], ["AGG", "IEF"], "2004-01-02"),
    ]
    for title, eq_l, bd_l, s0 in configs:
        print(f"\n  [{title}]")
        R_sub = R_all[eq_l + bd_l].dropna()
        w_push = build_rebal_calendar(R_sub, eq_l, bd_l, meas_offset=5, hold_days=5, include_t1_snap=False)
        w_both = build_rebal_calendar(R_sub, eq_l, bd_l, meas_offset=5, hold_days=5, include_t1_snap=True, snap_mult=0.80)
        # Pure T+1 Snapback only (for isolated test!)
        w_snap = w_both - w_push
        for nm, w in [("Push_Only (T-4..T)", w_push), ("Snap_Only (T+1)  ", w_snap), ("Push + T+1 Snap  ", w_both)]:
            res, _ = lab.backtest(w, R_sub, rf_daily, rebalance_freq="D", long_only_cash_rf=False)
            sp = lab.stats(res, s0, "2006-12-29")
            si = lab.stats(res, IS_START, IS_END)
            so = lab.stats(res, OOS_START, OOS_END)
            sa = lab.stats(res, IS_START, OOS_END)
            print(f"    {nm} | Pre03-06={sp['SR']:5.2f} | IS(07-16)={si['SR']:5.2f} | OOS(17-26)={so['SR']:5.2f} | 20yr SR={sa['SR']:5.2f} (t={sa['t']:4.2f}, MDD={sa['MDD']*100:5.2f}%, TO={sa['TO']:4.1f})")


def test_information_cutoff_lag(ret_df, rf_daily):
    print("\n=== 2. TRUE INFORMATION-CUTOFF DELAY TEST (Fixed Execution Window T-4..T, Varying Cutoff T-k) ===")
    eq_l = ["SPY", "IWM", "EFA", "EEM"]
    bd_l = ["TLT", "IEF", "LQD"]
    R = ret_df[CORE_ASSETS]
    for snap in [False, True]:
        print(f"\n  [include_t1_snap={snap}]")
        for m_off in [5, 6, 7, 8]:
            w = build_rebal_calendar(R, eq_l, bd_l, meas_offset=m_off, hold_days=5, include_t1_snap=snap, snap_mult=0.80)
            res, _ = lab.backtest(w, R, rf_daily, rebalance_freq="D", long_only_cash_rf=False)
            si = lab.stats(res, IS_START, IS_END)
            so = lab.stats(res, OOS_START, OOS_END)
            sa = lab.stats(res, IS_START, OOS_END)
            delay_days = m_off - 5 + 1
            print(f"    Cutoff T-{m_off} (Info->Exec delay = {delay_days}d) | IS={si['SR']:5.2f} | OOS={so['SR']:5.2f} | FULL={sa['SR']:5.2f} | CAGR={sa['CAGR']*100:5.2f}% | MDD={sa['MDD']*100:5.2f}%")


def test_smooth_sleeve1_and_unified(ret_df, rf_daily):
    print("\n=== 3. LOW-TURNOVER SLEEVE 1 (SPE) & UNIFIED DUAL-FRICTION ARCHITECTURES + FF5+MOM ALPHA ===")
    R = ret_df[CORE_ASSETS]
    r_ex = R.sub(rf_daily, axis=0)
    vol60 = (R.rolling(60).std() * np.sqrt(252.0)).clip(lower=0.04)
    inv_v = 1.0 / vol60
    inv_v_norm = inv_v.div(inv_v.sum(axis=1), axis=0).fillna(0.0)
    spe, _, z_raw, _ = deep.compute_path_metrics(r_ex, horizons=(63, 126, 252))

    # Compare Sleeve 1 designs (Long-Only, 0% leverage, Monthly):
    # (a) Hard Top-4 SPE > 0.03
    rk_spe = spe.rank(axis=1, ascending=False)
    sel4 = ((rk_spe <= 4) & (spe > 0.03)).astype(float)
    w_s1_hard4 = (sel4 * inv_v).div((sel4 * inv_v).sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0).mul(sel4.sum(axis=1) / 4.0, axis=0)

    # (b) Smooth Continuous SPE Conviction Weighting (NO hard rank cutoff! Zero discontinuity!)
    # Every asset with SPE > 0 gets weight proportional to max(SPE, 0) * inv_v, normalized to total <= 1.0
    # and cash buffer = 1 - frac_positive_or_vol_cap!
    pos_spe = spe.clip(lower=0.0)
    raw_smooth = pos_spe * inv_v
    # Keep proportional cash defense when few assets trend smoothly:
    # sum(pos_spe) / (12 * 0.10) capped at 1.0 (since average SPE of a trending asset ~0.12-0.18!)
    invest_frac = (pos_spe.sum(axis=1) / 0.70).clip(0.0, 1.0)
    w_s1_smooth = raw_smooth.div(raw_smooth.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0).mul(invest_frac, axis=0)

    # (c) Smooth Power-2 SPE (emphasizes cleanest smooth trends without hard top-K discontinuity!)
    raw_sq = (pos_spe ** 2) * inv_v
    w_s1_sq = raw_sq.div(raw_sq.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0).mul(invest_frac, axis=0)

    # (d) Top-5 SPE > 0.02 (slightly broader diversification, lower turnover!)
    sel5 = ((rk_spe <= 5) & (spe > 0.02)).astype(float)
    w_s1_hard5 = (sel5 * inv_v).div((sel5 * inv_v).sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0).mul(sel5.sum(axis=1) / 5.0, axis=0)

    # (e) Long-Short Smooth SPE (10% vol target, monthly)
    w_s1_ls = lab.port_vol_scale(np.tanh(spe / 0.10) * inv_v_norm, R, target_vol=0.10, max_gross=1.80)

    # Freeze monthly weights for clean daily combination with Sleeve 2
    m_mask = lab.get_rebalance_mask(R.index, "M")
    w_s1_hard4_m = w_s1_hard4.where(m_mask).ffill().fillna(0.0)
    w_s1_sq_m = w_s1_sq.where(m_mask).ffill().fillna(0.0)
    w_s1_ls_m = w_s1_ls.where(m_mask).ffill().fillna(0.0)

    # Sleeve 2 variants (strictly causal cutoff T-5 -> 1 full day before T-4..T, max gross <= 1.25 or 1.50!)
    eq_bask = ["SPY", "IWM", "EFA", "EEM"]
    bd_bask = ["TLT", "IEF", "LQD"]
    w_s2_push = build_rebal_calendar(R, eq_bask, bd_bask, meas_offset=5, hold_days=5, include_t1_snap=False, leg_vol_target=0.22, max_gross_sleeve=1.50)
    w_s2_push_snap = build_rebal_calendar(R, eq_bask, bd_bask, meas_offset=5, hold_days=5, include_t1_snap=True, snap_mult=0.80, leg_vol_target=0.20, max_gross_sleeve=1.50)
    w_s2_push_t6 = build_rebal_calendar(R, eq_bask, bd_bask, meas_offset=6, hold_days=5, include_t1_snap=True, snap_mult=0.80, leg_vol_target=0.20, max_gross_sleeve=1.50)

    cands = {
        "S1_HardTop4_LO": (w_s1_hard4, "M", True),
        "S1_HardTop5_LO": (w_s1_hard5, "M", True),
        "S1_SmoothLin_LO": (w_s1_smooth, "M", True),
        "S1_SmoothQuad_LO": (w_s1_sq, "M", True),
        "S1_Smooth_LS": (w_s1_ls, "M", False),
        "S2_PushOnly": (w_s2_push, "D", False),
        "S2_Push_Plus_T1Snap": (w_s2_push_snap, "D", False),
        "S2_Push_Snap_LagT6": (w_s2_push_t6, "D", False),
        # Unified Dual-Friction Candidates (strictly <= 2.2x peak gross, ~50/50 risk parity between S1 & S2!)
        "DF_QuadLO_PushOnly": (0.75 * w_s1_sq_m + 1.00 * w_s2_push, "D", False),
        "DF_QuadLO_PushSnap": (0.75 * w_s1_sq_m + 0.90 * w_s2_push_snap, "D", False),
        "DF_Top4LO_PushSnap": (0.70 * w_s1_hard4_m + 0.90 * w_s2_push_snap, "D", False),
        "DF_LS_PushOnly": (0.65 * w_s1_ls_m + 1.00 * w_s2_push, "D", False),
        "DF_LS_PushSnap": (0.65 * w_s1_ls_m + 0.90 * w_s2_push_snap, "D", False),
    }

    # Load Kenneth French Daily 5 Factors + Momentum for immediate alpha spanning check!
    ff5 = pd.read_csv(FF_DIR / "ff5_daily.csv", index_col="Date", parse_dates=True)
    mom = pd.read_csv(FF_DIR / "mom_daily.csv", index_col="Date", parse_dates=True)
    ff6 = ff5.join(mom, how="inner")

    # Classic TSMOM LS for 7th factor (CTA trend benchmark!)
    w_ts_ls = lab.port_vol_scale(np.sign(r_ex.rolling(252).sum()) * inv_v_norm, R, target_vol=0.10, max_gross=2.0)
    res_ts, _ = lab.backtest(w_ts_ls, ret_df, rf_daily, rebalance_freq="M", long_only_cash_rf=False)
    res_6040, _ = lab.backtest(
        pd.DataFrame({"SPY": 0.6, "IEF": 0.4}, index=R.index).reindex(columns=CORE_ASSETS).fillna(0.0),
        ret_df, rf_daily, rebalance_freq="M", long_only_cash_rf=True
    )

    print(f"  {'Strategy':22s} | {'IS_SR':>5s} | {'OOS_SR':>6s} | {'FULL':>5s} | {'CAGR%':>6s} | {'Vol%':>5s} | {'MDD%':>6s} | {'Calm':>5s} | {'AnnTO':>5s} | {'MaxGr':>5s} | {'FF6a%':>6s} | {'t(a)':>5s} | {'C6040':>5s} | {'CTSM':>5s}")
    for nm, (tw, freq, lo_cash) in cands.items():
        res, held = lab.backtest(tw, ret_df, rf_daily, rebalance_freq=freq, long_only_cash_rf=lo_cash)
        si = lab.stats(res, IS_START, IS_END)
        so = lab.stats(res, OOS_START, OOS_END)
        sa = lab.stats(res, IS_START, OOS_END)
        mg = float(held.loc[IS_START:OOS_END].abs().sum(axis=1).max())

        # FF5 + Momentum + TSMOM spanning regression (Newey-West HAC, 5 lags)
        reg_df = pd.concat([
            res["excess_net"].rename("Y"),
            ff6[["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"]],
            res_ts["excess_net"].rename("TSMOM"),
        ], axis=1).loc[IS_START:OOS_END].dropna()
        X = sm.add_constant(reg_df[["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom", "TSMOM"]])
        fit = sm.OLS(reg_df["Y"], X).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        alpha_ann = fit.params["const"] * 252.0 * 100.0
        alpha_t = fit.tvalues["const"]
        c6040 = res.loc[IS_START:OOS_END, "net"].corr(res_6040.loc[IS_START:OOS_END, "net"])
        ctsm = res.loc[IS_START:OOS_END, "net"].corr(res_ts.loc[IS_START:OOS_END, "net"])

        print(f"  {nm:22s} | {si['SR']:5.2f} | {so['SR']:6.2f} | {sa['SR']:5.2f} | {sa['CAGR']*100:6.2f} | {sa['Vol']*100:5.2f} | {sa['MDD']*100:6.2f} | {sa['Calmar']:5.2f} | {sa['TO']:5.1f} | {mg:5.2f} | {alpha_ann:6.2f} | {alpha_t:5.2f} | {c6040:5.2f} | {ctsm:5.2f}")

    # TC Breakeven table for top unified strategies
    print("\n=== 4. TRANSACTION COST SENSITIVITY (One-Way bps, 2007-2026) ===")
    for nm in ["S1_SmoothQuad_LO", "S2_Push_Plus_T1Snap", "DF_QuadLO_PushSnap", "DF_LS_PushSnap", "DF_QuadLO_PushOnly"]:
        tw, freq, lo_cash = cands[nm]
        parts = []
        for bps in [0, 2, 5, 10, 15, 20, 30, 40]:
            res_tc, _ = lab.backtest(tw, ret_df, rf_daily, rebalance_freq=freq, tc_oneway=bps/10000.0, long_only_cash_rf=lo_cash)
            sa = lab.stats(res_tc, IS_START, OOS_END)
            parts.append(f"{bps:2d}bp:{sa['SR']:4.2f}")
        print(f"  {nm:22s} | " + " | ".join(parts))


def main():
    prices, ret_df, on_df, id_df, macro_df, rf_daily = lab.load_all()
    test_subperiods_and_international(ret_df, rf_daily)
    test_information_cutoff_lag(ret_df, rf_daily)
    test_smooth_sleeve1_and_unified(ret_df, rf_daily)


if __name__ == "__main__":
    main()
