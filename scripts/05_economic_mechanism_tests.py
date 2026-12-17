"""
05_economic_mechanism_tests.py
------------------------------
Deep economic mechanism verification & out-of-universe falsification tests for:
  Pillar 1: Path-Efficient Cross-Asset Momentum (SPE = sum(r)/sum(|r|))
  Pillar 2: Global Institutional Month-End Rebalancing Flow (Equity vs Bond Drift)

Tests performed:
  1. Event study of Rebalancing Flow by day-of-month relative to month-end (T-8 .. T+5)
  2. Quarter-End vs Non-Quarter-End institutional rebalancing intensity check
  3. True Pre-Sample test of Rebalancing Flow on 2003-2006 (before DBC existed, using SPY/IWM/EFA vs TLT/IEF/LQD)
  4. Independent Out-of-Universe 27-year test (2000-2026) of Smooth (SPE) vs Discrete-Jump Momentum on 9 SPDR Sectors
  5. Equal-Risk (50/50 Vol-Balanced) Unified Dual-Friction Portfolio (Long-Only+Overlay & Absolute-Return LS)
  6. Implementation-lag check (T+1 vs T+2) and TC breakeven check (0..30 bps one-way)
"""

import os
import sys
from pathlib import Path
from importlib import import_module

import numpy as np
import pandas as pd

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ETF_DIR = DATA_DIR / "etfs"
FRED_DIR = DATA_DIR / "fred"

sys.path.insert(0, str(ROOT / "scripts"))
lab = import_module("03_deep_hypothesis_lab")
deep = import_module("04_vein_deep_dive")

CORE_ASSETS = lab.CORE_ASSETS
IS_START, IS_END = lab.IS_START, lab.IS_END
OOS_START, OOS_END = lab.OOS_START, lab.OOS_END


def test_rebal_event_study(ret_df):
    print("\n=== TEST 1: INSTITUTIONAL REBALANCING FLOW EVENT STUDY (2003-2026) ===")
    eq_list = ["SPY", "IWM", "EFA"]  # all live since 2001-08-27
    bd_list = ["TLT", "IEF", "LQD"]  # all live since 2002-07-30
    R = ret_df[eq_list + bd_list].loc["2003-01-02":"2026-12-17"].dropna()

    months = R.index.to_period("M")
    m_groups = [idxs.values for _, idxs in pd.Series(R.index).groupby(months)]

    # Measure MTD spread through T-7 (strictly before T-6..T window!)
    # Record daily return of (-sign(spread) * (r_eq - r_bd)) for offsets k in -6..0 (current month) and +1..+5 (next month)
    records = {k: [] for k in range(-6, 6)}
    qtr_recs = {"QtrEnd_5d": [], "NonQtr_5d": []}

    for gi in range(len(m_groups) - 1):
        dm = m_groups[gi]
        dn = m_groups[gi + 1]
        if len(dm) < 14 or len(dn) < 6:
            continue
        # Measure MTD drift from day 0 through day len(dm)-8 (strictly before T-6!)
        cutoff = dm[-8]
        r_eq_m = R.loc[dm[0]:cutoff, eq_list].mean(axis=1)
        r_bd_m = R.loc[dm[0]:cutoff, bd_list].mean(axis=1)
        spread = float((1 + r_eq_m).prod() - (1 + r_bd_m).prod())
        if abs(spread) < 1e-6:
            continue
        direction = -np.sign(spread)  # contrarian to MTD drift (institutional rebalancing flow!)
        mag = np.tanh(abs(spread) / 0.04)

        # Daily returns for k = -6..0 (where 0 = last trading day of month)
        cum5 = 0.0
        for k in range(-6, 1):
            d = dm[k - 1]  # wait: k=0 -> dm[-1], k=-1 -> dm[-2], ..., k=-6 -> dm[-7]
            re = float(R.loc[d, eq_list].mean())
            rb = float(R.loc[d, bd_list].mean())
            ret_k = direction * mag * (re - rb)
            records[k].append(ret_k)
            if k >= -4:  # final 5 trading days: k in {-4, -3, -2, -1, 0}
                cum5 += ret_k

        m_num = pd.Timestamp(dm[-1]).month
        if m_num in (3, 6, 9, 12):
            qtr_recs["QtrEnd_5d"].append(cum5)
        else:
            qtr_recs["NonQtr_5d"].append(cum5)

        # Next month days +1..+5
        for k in range(1, 6):
            d = dn[k - 1]
            re = float(R.loc[d, eq_list].mean())
            rb = float(R.loc[d, bd_list].mean())
            records[k].append(direction * mag * (re - rb))

    print("  Offset (0 = Month-End) | Mean (bps/day) | t-stat | WinRate% | N_months")
    for k in range(-6, 6):
        arr = np.array(records[k])
        mean_bps = arr.mean() * 10000
        tstat = arr.mean() / (arr.std(ddof=1) / np.sqrt(len(arr)))
        wr = (arr > 0).mean() * 100
        lbl = f"T{k:+d}" if k != 0 else "T (ME)"
        print(f"  {lbl:22s} | {mean_bps:14.2f} | {tstat:6.2f} | {wr:8.1f} | {len(arr):8d}")

    print("\n  Quarter-End vs Non-Quarter-End (Cumulative Final-5-Day Rebalancing Return):")
    for lbl, vals in qtr_recs.items():
        arr = np.array(vals)
        tstat = arr.mean() / (arr.std(ddof=1) / np.sqrt(len(arr)))
        print(f"  {lbl:15s} | Mean = {arr.mean()*10000:6.1f} bps/mo | t = {tstat:5.2f} | Hit = {(arr>0).mean()*100:5.1f}% | N = {len(arr)}")


def test_presample_rebal(ret_df, rf_daily):
    print("\n=== TEST 2: TRUE PRE-SAMPLE (2003-2006) & EXTENDED 24-YEAR (2003-2026) REBALANCING FLOW ===")
    eq_list = ["SPY", "IWM", "EFA"]
    bd_list = ["TLT", "IEF", "LQD"]
    R_ext = ret_df[eq_list + bd_list].loc["2002-07-30":"2026-12-17"].dropna()
    w = deep.build_rebal_flow_weights(R_ext, eq_list, bd_list, pre_days=5, post_days=0, drift_thresh=0.0, qtr_boost=1.0, vol_target_sleeve=0.14)
    res, _ = lab.backtest(w, R_ext, rf_daily, rebalance_freq="D", long_only_cash_rf=False)
    for lbl, s, e in [
        ("Pre-Sample (2003-2006)", "2003-01-02", "2006-12-29"),
        ("In-Sample  (2007-2016)", IS_START, IS_END),
        ("Out-Sample (2017-2026)", OOS_START, OOS_END),
        ("Full 24yr  (2003-2026)", "2003-01-02", OOS_END),
    ]:
        st = lab.stats(res, s, e)
        print(f"  {lbl} | SR={st['SR']:5.2f} | CAGR={st['CAGR']*100:5.2f}% | Vol={st['Vol']*100:4.2f}% | MDD={st['MDD']*100:6.2f}% | Calmar={st['Calmar']:5.2f} | t={st['t']:5.2f}")


def test_out_of_universe_sectors(rf_daily):
    print("\n=== TEST 3: OUT-OF-UNIVERSE 27-YEAR CHECK — 9 SPDR SECTORS (2000-2026) ===")
    sectors = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
    rets = {}
    for s in sectors:
        df = pd.read_csv(ETF_DIR / f"{s}.csv", index_col="Date", parse_dates=True)
        rets[s] = df["Adj Close"].pct_change()
    R_sec = pd.DataFrame(rets).dropna()
    r_ex = R_sec.sub(rf_daily.reindex(R_sec.index).fillna(0.0), axis=0)
    vol60 = (R_sec.rolling(60).std() * np.sqrt(252.0)).clip(lower=0.05)
    inv_v = 1.0 / vol60
    spe, sc, z_raw, jst = deep.compute_path_metrics(r_ex, horizons=(63, 126, 252))

    # Compare on 2000-01-03 to 2026-12-17 (27 FULL YEARS, including 2000-2002 Dot-Com Crash!)
    tests = {}
    # 1. Equal-weight 9 sectors B&H
    tests["Sec_EW_BH"] = pd.DataFrame(1.0 / 9.0, index=R_sec.index, columns=sectors)
    # 2. Standard Raw Multi-Horizon DualMom Top-3
    rk_z = z_raw.rank(axis=1, ascending=False)
    sel_z = ((rk_z <= 3) & (z_raw > 0)).astype(float)
    tests["Sec_RawMom_Top3"] = (sel_z * inv_v).div((sel_z * inv_v).sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0).mul(sel_z.sum(axis=1) / 3.0, axis=0)
    # 3. Signed Path Efficiency (SPE) Top-3
    rk_spe = spe.rank(axis=1, ascending=False)
    sel_spe = ((rk_spe <= 3) & (spe > 0.03)).astype(float)
    tests["Sec_SPE_Top3"] = (sel_spe * inv_v).div((sel_spe * inv_v).sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0).mul(sel_spe.sum(axis=1) / 3.0, axis=0)
    # 4. Smooth winners among z_raw > 0 (Top-3 highest SPE)
    rk_sm = spe.where(z_raw > 0, np.nan).rank(axis=1, ascending=False)
    sel_sm = (rk_sm <= 3).astype(float)
    tests["Sec_SmoothWinners_Top3"] = (sel_sm * inv_v).div((sel_sm * inv_v).sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0).mul(sel_sm.sum(axis=1) / 3.0, axis=0)
    # 5. FALSIFICATION: Discrete-Jump winners among z_raw > 0 (Top-3 lowest SPE)
    rk_dj = spe.where(z_raw > 0, np.nan).rank(axis=1, ascending=True)
    sel_dj = (rk_dj <= 3).astype(float)
    tests["Sec_FALSIFY_Discrete_Top3"] = (sel_dj * inv_v).div((sel_dj * inv_v).sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0).mul(sel_dj.sum(axis=1) / 3.0, axis=0)

    for nm, tw in tests.items():
        res, _ = lab.backtest(tw, R_sec, rf_daily, rebalance_freq="M", long_only_cash_rf=True)
        s00 = lab.stats(res, "2000-01-03", "2006-12-29")
        s_is = lab.stats(res, IS_START, IS_END)
        s_oos = lab.stats(res, OOS_START, OOS_END)
        s_all = lab.stats(res, "2000-01-03", OOS_END)
        print(f"  {nm:26s} | 00-06 SR={s00['SR']:5.2f} | IS SR={s_is['SR']:5.2f} | OOS SR={s_oos['SR']:5.2f} | 27yr SR={s_all['SR']:5.2f} | CAGR={s_all['CAGR']*100:5.2f}% | MDD={s_all['MDD']*100:6.2f}%")


def test_unified_architecture(prices, ret_df, rf_daily):
    print("\n=== TEST 4: EQUAL-RISK DUAL-FRICTION ARCHITECTURE & STRESS TESTS (2007-2026) ===")
    R = ret_df[CORE_ASSETS]
    r_ex = R.sub(rf_daily, axis=0)
    vol60 = (R.rolling(60).std() * np.sqrt(252.0)).clip(lower=0.04)
    inv_v = 1.0 / vol60
    inv_v_norm = inv_v.div(inv_v.sum(axis=1), axis=0).fillna(0.0)
    spe, _, _, _ = deep.compute_path_metrics(r_ex, horizons=(63, 126, 252))

    # --- SLEEVE 1A (Long-Only): SPE Dual-Momentum Top-4 (0% leverage, monthly) ---
    rk_spe = spe.rank(axis=1, ascending=False)
    sel_spe = ((rk_spe <= 4) & (spe > 0.03)).astype(float)
    w_s1_lo = (sel_spe * inv_v).div((sel_spe * inv_v).sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0).mul(sel_spe.sum(axis=1) / 4.0, axis=0)

    # --- SLEEVE 1B (Long-Short): SPE Cross-Asset TSMOM (10% vol target, monthly) ---
    w_s1_ls = lab.port_vol_scale(np.tanh(spe / 0.10) * inv_v_norm, R, target_vol=0.10, max_gross=2.0)

    # --- SLEEVE 2: Global Institutional Month-End Rebalancing Flow ---
    # Test clean institutional scaling: vol_target_sleeve=0.22 (so realized annual vol ~5-6%, matching 50/50 risk parity with Sleeve 1!)
    # Check both raw and quarter-end boosted (1.25x at Mar/Jun/Sep/Dec, which is economically grounded!)
    eq_bask = ["SPY", "IWM", "EFA", "EEM"]
    bd_bask = ["TLT", "IEF", "LQD"]
    w_s2_base = deep.build_rebal_flow_weights(R, eq_bask, bd_bask, pre_days=5, post_days=0, drift_thresh=0.0, qtr_boost=1.0, vol_target_sleeve=0.20)
    w_s2_qtr = deep.build_rebal_flow_weights(R, eq_bask, bd_bask, pre_days=5, post_days=0, drift_thresh=0.0, qtr_boost=1.35, vol_target_sleeve=0.20)

    # Freeze monthly sleeve between month-ends so combined daily execution has zero spurious drift rebalancing!
    m_mask = lab.get_rebalance_mask(R.index, "M")
    w_s1_lo_m = w_s1_lo.where(m_mask).ffill().fillna(0.0)
    w_s1_ls_m = w_s1_ls.where(m_mask).ffill().fillna(0.0)

    # Note: Sleeve 1 realized vol ~10.4% (LO) / 11.7% (LS).
    # Sleeve 2 (vol_target_sleeve=0.20) realized vol ~4.4% -> 1.5x Sleeve 2 ~ 6.6% vol -> 0.70*S1 + 1.5*S2 gives ~50/50 risk budget (~9.5% portfolio vol!)
    # Let's check clean, round, non-fitted weights (e.g., 0.75 S1 + 1.50 S2, or exact causal volatility parity between Sleeve 1 and Sleeve 2!)
    combos = {
        "S1_SPE_LO_Standalone": (w_s1_lo, "M", True),
        "S1_SPE_LS_Standalone": (w_s1_ls, "M", False),
        "S2_RebalFlow_Standalone": (w_s2_base, "D", False),
        "S2_RebalFlow_QtrBoost": (w_s2_qtr, "D", False),
        "UNIFIED_LO_plus_Rebal_RP": (0.65 * w_s1_lo_m + 1.40 * w_s2_base, "D", False),
        "UNIFIED_LO_plus_RebalQtr_RP": (0.65 * w_s1_lo_m + 1.30 * w_s2_qtr, "D", False),
        "UNIFIED_LS_plus_Rebal_RP": (0.60 * w_s1_ls_m + 1.40 * w_s2_base, "D", False),
        "UNIFIED_LS_plus_RebalQtr_RP": (0.60 * w_s1_ls_m + 1.30 * w_s2_qtr, "D", False),
    }

    print(f"  {'Strategy':28s} | {'IS_SR':>5s} | {'OOS_SR':>6s} | {'FULL':>5s} | {'CAGR%':>6s} | {'Vol%':>5s} | {'MDD%':>6s} | {'Calm':>5s} | {'tstat':>5s} | {'AnnTO':>6s} | {'MaxGr':>5s}")
    res_map = {}
    for nm, (tw, freq, lo_cash) in combos.items():
        res, held = lab.backtest(tw, ret_df, rf_daily, rebalance_freq=freq, long_only_cash_rf=lo_cash)
        res_map[nm] = (res, held)
        si = lab.stats(res, IS_START, IS_END)
        so = lab.stats(res, OOS_START, OOS_END)
        sa = lab.stats(res, IS_START, OOS_END)
        max_gr = float(held.loc[IS_START:OOS_END].abs().sum(axis=1).max())
        print(f"  {nm:28s} | {si['SR']:5.2f} | {so['SR']:6.2f} | {sa['SR']:5.2f} | {sa['CAGR']*100:6.2f} | {sa['Vol']*100:5.2f} | {sa['MDD']*100:6.2f} | {sa['Calmar']:5.2f} | {sa['t']:5.2f} | {sa['TO']:6.2f} | {max_gr:5.2f}")

    # Execution Lag & TC Stress Test on UNIFIED_LO_plus_Rebal_RP and UNIFIED_LS_plus_Rebal_RP!
    print("\n--- Stress Test: Implementation Lag & Transaction Cost Breakeven ---")
    for nm in ["UNIFIED_LO_plus_Rebal_RP", "UNIFIED_LS_plus_Rebal_RP", "S2_RebalFlow_Standalone"]:
        tw, freq, lo_cash = combos[nm]
        print(f"\n  [{nm}]")
        for lag in [1, 2]:
            res_l, _ = lab.backtest(tw, ret_df, rf_daily, rebalance_freq=freq, signal_lag=lag, tc_oneway=0.0005, long_only_cash_rf=lo_cash)
            si = lab.stats(res_l, IS_START, IS_END)
            so = lab.stats(res_l, OOS_START, OOS_END)
            sa = lab.stats(res_l, IS_START, OOS_END)
            print(f"    Lag={lag}d (5 bps TC): IS_SR={si['SR']:5.2f} | OOS_SR={so['SR']:5.2f} | FULL_SR={sa['SR']:5.2f} | CAGR={sa['CAGR']*100:5.2f}% | MDD={sa['MDD']*100:6.2f}%")
        tc_line = []
        for bps in [0, 2, 5, 10, 15, 20, 30]:
            res_tc, _ = lab.backtest(tw, ret_df, rf_daily, rebalance_freq=freq, signal_lag=1, tc_oneway=bps/10000.0, long_only_cash_rf=lo_cash)
            sa = lab.stats(res_tc, IS_START, OOS_END)
            tc_line.append(f"{bps}bp:{sa['SR']:.2f}")
        print("    TC Sensitivity (1-way): " + " | ".join(tc_line))


def main():
    prices, ret_df, on_df, id_df, macro_df, rf_daily = lab.load_all()
    test_rebal_event_study(ret_df)
    test_presample_rebal(ret_df, rf_daily)
    test_out_of_universe_sectors(rf_daily)
    test_unified_architecture(prices, ret_df, rf_daily)


if __name__ == "__main__":
    main()
