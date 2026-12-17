"""
04_vein_deep_dive.py
--------------------
Deep empirical investigation of the two highest-conviction economic veins discovered
in screening, plus clean falsification tests and out-of-universe checks:

  VEIN 1: Cross-Asset Information Continuity ("Frog-in-the-Pan" / Path-Efficiency
          & Sign-Continuity Cross-Asset Momentum across 12 Global Asset Classes
          AND 9 SPDR Sectors 2000-2026).
          Includes direct head-to-head falsification: Continuous-Path vs. Discrete-Jump
          Momentum!

  VEIN 2: Institutional Multi-Asset Rebalancing Flows (Month-End & Quarter-End
          Equity-Bond Drift Pressure + Post-Rebalance Liquidity Snapback, with
          drift-threshold filtering to slash turnover!).

  VEIN 3: Dual-Sleeve Structural Synergy — Combining Slow-Moving Information
          Diffusion (Continuous-Path Cross-Asset Trend, Monthly) with Orthogonal
          Institutional Rebalancing Liquidity Provision (Month-End Flow, Corr ~ 0)!

Strict IS (2007-2016) / OOS (2017-2026) split, zero look-ahead, exact daily RF,
drift-adjusted 5 bps one-way TC + 30 bps/yr short borrow cost.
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

import sys
sys.path.insert(0, str(ROOT / "scripts"))
from importlib import import_module
lab = import_module("03_deep_hypothesis_lab")

CORE_ASSETS = lab.CORE_ASSETS
IS_START, IS_END = lab.IS_START, lab.IS_END
OOS_START, OOS_END = lab.OOS_START, lab.OOS_END


def compute_path_metrics(r_ex: pd.DataFrame, horizons=(63, 126, 252)):
    """
    Three nonparametric, zero-free-parameter measures of return-path continuity:
      1. Signed Path Efficiency (SPE): sign(sum r) * |sum r| / sum |r| = sum(r) / sum(|r|)
         Notice the remarkable identity: SPE = sum(r) / sum(|r|) in [-1, +1]!!
      2. Sign Continuity (SC, Da-Gurun-Warachka 2014 Frog-in-the-Pan):
         (% positive days - % negative days) in [-1, +1]!!
      3. Winsorized / Jump-Stripped Trend (JST):
         Exclude the top 5% largest absolute daily return days inside the lookback window
         (stripping discrete macro/news jumps to isolate slow-moving continuous drift!).
    """
    spe_list, sc_list, z_list, jst_list = [], [], [], []
    for h in horizons:
        cum = r_ex.rolling(h).sum()
        abs_sum = r_ex.abs().rolling(h).sum().replace(0, np.nan)
        spe_list.append(cum / abs_sum)

        pos_f = (r_ex > 0).astype(float).rolling(h).mean()
        neg_f = (r_ex < 0).astype(float).rolling(h).mean()
        sc_list.append(pos_f - neg_f)

        vol_h = r_ex.rolling(h).std() * np.sqrt(h)
        z_list.append(cum / (vol_h + 1e-8))

        # Jump-stripped cumulative return: clip daily returns at +-2 trailing 60d std!
        d_std = r_ex.rolling(60).std().clip(lower=1e-4)
        r_clip = r_ex.clip(lower=-2.0 * d_std, upper=2.0 * d_std)
        jst_list.append(r_clip.rolling(h).sum() / (r_clip.rolling(h).std() * np.sqrt(h) + 1e-8))

    spe = sum(spe_list) / len(spe_list)
    sc = sum(sc_list) / len(sc_list)
    z_raw = sum(z_list) / len(z_list)
    jst = sum(jst_list) / len(jst_list)

    # Pure unsigned continuity (path smoothness regardless of direction)
    # = 0.5 * |SPE| + 0.5 * |SC|
    # Note: discrete-jump momentum = high |z_raw| with LOW continuity;
    #       continuous-path momentum = high |z_raw| with HIGH continuity!
    return spe, sc, z_raw, jst


def build_rebal_flow_weights(R: pd.DataFrame, eq_list, bd_list, pre_days=5, post_days=0,
                             drift_thresh=0.0, qtr_boost=1.0, scale_denom=0.04, vol_target_sleeve=0.10):
    """
    Causal Institutional Rebalancing Flow strategy.
    On trading day (T_m - pre_days - 1) of each month m, measure MTD cumulative return
    of equal-risk Equity basket vs Bond basket.
    During the final `pre_days` trading days of month m:
      - If equities outperformed bonds by > drift_thresh -> pensions sell equities & buy bonds
        -> we position SHORT equities, LONG bonds (providing liquidity / front-running predictable flow,
        OR wait: let's check BOTH sign conventions in the data cleanly!).
    If post_days > 0: reverse on first `post_days` trading days of month m+1 (snapback after rebalance completes!).
    """
    assets = list(R.columns)
    w = pd.DataFrame(0.0, index=R.index, columns=assets)
    vol60 = (R.rolling(60).std() * np.sqrt(252.0)).clip(lower=0.04)

    # Group dates by calendar month
    months = R.index.to_period("M")
    month_groups = [idxs.values for _, idxs in pd.Series(R.index).groupby(months)]

    for gi, dates_m in enumerate(month_groups):
        if len(dates_m) < pre_days + 5:
            continue
        sig_pos = len(dates_m) - pre_days - 1  # signal date (close before final pre_days)
        sig_date = dates_m[sig_pos]

        # Trailing MTD returns from day 0 to sig_date inclusive (100% causal!)
        sub_eq = R.loc[dates_m[0]:sig_date, eq_list].mean(axis=1)
        sub_bd = R.loc[dates_m[0]:sig_date, bd_list].mean(axis=1)
        mtd_eq = float((1.0 + sub_eq).prod() - 1.0)
        mtd_bd = float((1.0 + sub_bd).prod() - 1.0)
        spread = mtd_eq - mtd_bd

        if abs(spread) < drift_thresh:
            continue

        # Quarter-end multiplier (Mar, Jun, Sep, Dec)
        m_num = pd.Timestamp(sig_date).month
        mult = qtr_boost if m_num in (3, 6, 9, 12) else 1.0

        # Rebalancing flow signal: opposite of MTD relative outperformance
        sig = -np.tanh(spread / scale_denom) * mult

        # Inverse-vol sizing within equity and bond legs at sig_date
        v_eq = vol60.loc[sig_date, eq_list]
        v_bd = vol60.loc[sig_date, bd_list]
        if v_eq.isna().any() or v_bd.isna().any():
            continue
        # Vol-matched legs: each leg targets ~0.5 * vol_target_sleeve annualized vol when |sig|=1
        # Simplest clean dollar-neutral / vol-parity legs:
        eq_inv = (1.0 / v_eq) / (1.0 / v_eq).sum()
        bd_inv = (1.0 / v_bd) / (1.0 / v_bd).sum()
        # Scale leg notional inversely by leg average vol so bond leg & equity leg have balanced risk!
        leg_vol_eq = float((eq_inv * v_eq).sum())
        leg_vol_bd = float((bd_inv * v_bd).sum())
        eq_notional = np.clip(0.5 * (vol_target_sleeve / max(leg_vol_eq, 0.05)), 0.15, 0.85)
        bd_notional = np.clip(0.5 * (vol_target_sleeve / max(leg_vol_bd, 0.05)), 0.15, 0.85)

        # Signal dates dates_m[sig_pos : len-1] -> with lag=1, held on final `pre_days` trading days!
        for d in dates_m[sig_pos : len(dates_m) - 1]:
            for a in eq_list:
                w.loc[d, a] = sig * eq_notional * eq_inv[a]
            for a in bd_list:
                w.loc[d, a] = -sig * bd_notional * bd_inv[a]

        # Post-month-end snapback (first `post_days` trading days of NEXT month)
        if post_days > 0 and gi + 1 < len(month_groups):
            next_m = month_groups[gi + 1]
            # Signal dates: last day of current month + first (post_days-1) days of next month
            snap_sig_dates = [dates_m[-1]] + list(next_m[: max(0, post_days - 1)])
            for d in snap_sig_dates:
                for a in eq_list:
                    w.loc[d, a] = -0.6 * sig * eq_notional * eq_inv[a]
                for a in bd_list:
                    w.loc[d, a] = +0.6 * sig * bd_notional * bd_inv[a]

    return w


def main():
    prices, ret_df, on_df, id_df, macro_df, rf_daily = lab.load_all()
    R = ret_df[CORE_ASSETS]
    r_ex = R.sub(rf_daily, axis=0)
    vol60 = (R.rolling(60).std() * np.sqrt(252.0)).clip(lower=0.04)
    inv_v = 1.0 / vol60
    inv_v_norm = inv_v.div(inv_v.sum(axis=1), axis=0).fillna(0.0)

    spe, sc, z_raw, jst = compute_path_metrics(r_ex, horizons=(63, 126, 252))

    # Composite Information Continuity Momentum (zero free weights: equal 50/50 SPE + SC,
    # standardized by their natural theoretical scales: E[|SPE|]~0.09, E[|SC|]~0.09 for random walk!)
    ic_score = 0.5 * (spe / 0.10) + 0.5 * (sc / 0.10)

    strats = {}

    # --- BENCHMARKS ---
    w_6040 = pd.DataFrame(0.0, index=R.index, columns=CORE_ASSETS); w_6040["SPY"] = 0.6; w_6040["IEF"] = 0.4
    strats["BM_60_40"] = (w_6040, "M", True)
    w_ts_ls = lab.port_vol_scale(np.sign(r_ex.rolling(252).sum()) * inv_v_norm, R, target_vol=0.10, max_gross=2.0)
    strats["BM_Classic_TSMOM_LS"] = (w_ts_ls, "M", False)
    w_z_ls = lab.port_vol_scale(np.tanh(z_raw) * inv_v_norm, R, target_vol=0.10, max_gross=2.0)
    strats["BM_MultiHoriz_TSMOM_LS"] = (w_z_ls, "M", False)
    # Standard Close-to-Close DualMom Top-4 (Long-Only)
    rk_z = z_raw.rank(axis=1, ascending=False)
    sel_z = ((rk_z <= 4) & (z_raw > 0)).astype(float)
    w_z_lo = (sel_z * inv_v).div((sel_z * inv_v).sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0).mul(sel_z.sum(axis=1) / 4.0, axis=0)
    strats["BM_MultiHoriz_DualMom_LO"] = (w_z_lo, "M", True)

    # =========================================================================
    # VEIN 1: CONTINUOUS-PATH vs DISCRETE-JUMP CROSS-ASSET MOMENTUM
    # =========================================================================
    # 1A: Sign Continuity (Pure Frog-in-the-Pan!) DualMom LO & TSMOM LS
    rk_sc = sc.rank(axis=1, ascending=False)
    sel_sc = ((rk_sc <= 4) & (sc > 0.02)).astype(float)
    w_sc_lo = (sel_sc * inv_v).div((sel_sc * inv_v).sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0).mul(sel_sc.sum(axis=1) / 4.0, axis=0)
    strats["V1_SignCont_DualMom_LO"] = (w_sc_lo, "M", True)

    w_sc_ls = lab.port_vol_scale(np.tanh(sc / 0.08) * inv_v_norm, R, target_vol=0.10, max_gross=2.0)
    strats["V1_SignCont_TSMOM_LS"] = (w_sc_ls, "M", False)

    # 1B: Path Efficiency (SPE = sum(r)/sum(|r|)) DualMom LO & TSMOM LS
    rk_spe = spe.rank(axis=1, ascending=False)
    sel_spe = ((rk_spe <= 4) & (spe > 0.03)).astype(float)
    w_spe_lo = (sel_spe * inv_v).div((sel_spe * inv_v).sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0).mul(sel_spe.sum(axis=1) / 4.0, axis=0)
    strats["V1_PathEff_DualMom_LO"] = (w_spe_lo, "M", True)

    w_spe_ls = lab.port_vol_scale(np.tanh(spe / 0.10) * inv_v_norm, R, target_vol=0.10, max_gross=2.0)
    strats["V1_PathEff_TSMOM_LS"] = (w_spe_ls, "M", False)

    # 1C: Jump-Stripped Trend (JST) DualMom LO & TSMOM LS
    rk_jst = jst.rank(axis=1, ascending=False)
    sel_jst = ((rk_jst <= 4) & (jst > 0.0)).astype(float)
    w_jst_lo = (sel_jst * inv_v).div((sel_jst * inv_v).sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0).mul(sel_jst.sum(axis=1) / 4.0, axis=0)
    strats["V1_JumpStrip_DualMom_LO"] = (w_jst_lo, "M", True)

    w_jst_ls = lab.port_vol_scale(np.tanh(jst) * inv_v_norm, R, target_vol=0.10, max_gross=2.0)
    strats["V1_JumpStrip_TSMOM_LS"] = (w_jst_ls, "M", False)

    # 1D: Composite Continuous-Path Score (SPE + SC) DualMom LO & Vol-Targeted LS
    rk_ic = ic_score.rank(axis=1, ascending=False)
    sel_ic = ((rk_ic <= 4) & (ic_score > 0.25)).astype(float)
    w_ic_lo = (sel_ic * inv_v).div((sel_ic * inv_v).sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0).mul(sel_ic.sum(axis=1) / 4.0, axis=0)
    strats["V1_ContPath_DualMom_LO"] = (w_ic_lo, "M", True)

    # Continuous-Path LO with portfolio vol target <= 10%, 0% leverage
    w_ic_lo_vt = lab.port_vol_scale(w_ic_lo, R, target_vol=0.10, max_gross=1.0)
    strats["V1_ContPath_DualMom_LO_VT"] = (w_ic_lo_vt, "M", True)

    w_ic_ls = lab.port_vol_scale(np.tanh(ic_score) * inv_v_norm, R, target_vol=0.10, max_gross=2.0)
    strats["V1_ContPath_TSMOM_LS"] = (w_ic_ls, "M", False)

    # 1E: FALSIFICATION CHECK — High-Return / LOW-Continuity (Discrete-Jump) Momentum vs High-Continuity!
    # Among assets with positive raw momentum (z_raw > 0), pick the 4 MOST DISCRETE/JUMPY (lowest SPE)!
    # If our economic thesis is TRUE, Discrete-Jump Momentum MUST underperform Continuous-Path Momentum!
    discrete_rank = spe.where(z_raw > 0, np.nan).rank(axis=1, ascending=True)  # lowest SPE among winners!
    sel_disc = (discrete_rank <= 4).astype(float)
    w_disc_lo = (sel_disc * inv_v).div((sel_disc * inv_v).sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0).mul(sel_disc.sum(axis=1) / 4.0, axis=0)
    strats["V1_FALSIFY_DiscreteJump_LO"] = (w_disc_lo, "M", True)

    # Continuous-among-winners: among z_raw > 0, pick 4 MOST CONTINUOUS (highest SPE)!
    cont_rank = spe.where(z_raw > 0, np.nan).rank(axis=1, ascending=False)
    sel_cont = (cont_rank <= 4).astype(float)
    w_cont_lo = (sel_cont * inv_v).div((sel_cont * inv_v).sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0).mul(sel_cont.sum(axis=1) / 4.0, axis=0)
    strats["V1_TEST_SmoothWinners_LO"] = (w_cont_lo, "M", True)

    # 1F: Pure Cross-Sectional Smooth-Minus-Jumpy Spread (Market-Neutral!)
    w_smj = (w_cont_lo - w_disc_lo)
    w_smj_vt = lab.port_vol_scale(w_smj, R, target_vol=0.10, max_gross=2.0)
    strats["V1_Smooth_Minus_Jumpy_MN"] = (w_smj_vt, "M", False)

    # =========================================================================
    # VEIN 2: INSTITUTIONAL MULTI-ASSET REBALANCING FLOWS
    # =========================================================================
    # 2A: SPY vs TLT baseline (pre 5d)
    w_rb1 = build_rebal_flow_weights(R, ["SPY"], ["TLT"], pre_days=5, post_days=0, drift_thresh=0.0, qtr_boost=1.0, vol_target_sleeve=0.12)
    strats["V2a_Rebal_SPY_TLT_5d"] = (w_rb1, "D", False)

    # 2B: Multi-Asset Institutional Equity Basket vs Treasury Basket (SPY,IWM,EFA,EEM vs TLT,IEF,LQD)
    w_rb2 = build_rebal_flow_weights(R, ["SPY", "IWM", "EFA", "EEM"], ["TLT", "IEF", "LQD"], pre_days=5, post_days=0, drift_thresh=0.0, qtr_boost=1.0, vol_target_sleeve=0.14)
    strats["V2b_Rebal_Global6040_5d"] = (w_rb2, "D", False)

    # 2C: Multi-Asset Rebal with Drift Threshold (only trade when |MTD Eq - Bd| > 2.0% -> halves turnover!)
    w_rb3 = build_rebal_flow_weights(R, ["SPY", "IWM", "EFA", "EEM"], ["TLT", "IEF", "LQD"], pre_days=5, post_days=0, drift_thresh=0.02, qtr_boost=1.25, vol_target_sleeve=0.14)
    strats["V2c_Rebal_Global_Thresh2pct"] = (w_rb3, "D", False)

    # 2D: Multi-Asset Rebal (Pre-ME 5d) + Post-ME Snapback (first 3d of next month!)
    w_rb4 = build_rebal_flow_weights(R, ["SPY", "IWM", "EFA", "EEM"], ["TLT", "IEF", "LQD"], pre_days=5, post_days=3, drift_thresh=0.015, qtr_boost=1.25, vol_target_sleeve=0.14)
    strats["V2d_Rebal_PrePost_Snap"] = (w_rb4, "D", False)

    # 2E: Pure Turn-of-Month Institutional Cash-Inflow Effect on Equities (last 1d + first 3d of month)
    w_tom = pd.DataFrame(0.0, index=R.index, columns=CORE_ASSETS)
    months = R.index.to_period("M")
    m_groups = [idxs.values for _, idxs in pd.Series(R.index).groupby(months)]
    for gi in range(len(m_groups) - 1):
        dm = m_groups[gi]
        dn = m_groups[gi + 1]
        # Signal dates: dm[-2], dm[-1], dn[0], dn[1] -> held on dm[-1], dn[0], dn[1], dn[2]
        sig_ds = [dm[-2], dm[-1], dn[0], dn[1]]
        for d in sig_ds:
            w_tom.loc[d, "SPY"] = 0.50
            w_tom.loc[d, "QQQ"] = 0.25
            w_tom.loc[d, "IWM"] = 0.25
    strats["V2e_TurnOfMonth_Equities_LO"] = (w_tom, "D", True)

    # =========================================================================
    # VEIN 3: ORTHOGONAL DUAL-SLEEVE STRUCTURAL SYNERGY
    # Slow-Moving Continuous-Path Cross-Asset Trend (Monthly)
    #   + Institutional Month-End Rebalancing Flow (Calendar Liquidity, Corr ~ 0)
    # =========================================================================
    # Clean 50/50 risk blend of V1_ContPath_TSMOM_LS + V2c_Rebal_Global_Thresh2pct (implemented in ONE unified daily-executable portfolio!)
    # To avoid daily rebalancing of the monthly trend leg, compute monthly-held weights of V1 and add V2c!
    # Wait: even cleaner, let's test BOTH:
    # (a) Long-Short Institutional Cross-Asset Alpha: V1_ContPath_TSMOM_LS + V2c_Rebal_Global_Thresh2pct
    # (b) Long-Only GTAA + Rebalancing Overlay: V1_ContPath_DualMom_LO + V2c_Rebal_Global_Thresh2pct
    # For exact monthly freeze on V1 inside a daily combined portfolio, forward-fill V1's month-end target weights!
    m_mask = lab.get_rebalance_mask(R.index, "M")
    w_ic_ls_held = w_ic_ls.where(m_mask).ffill().fillna(0.0)
    w_ic_lo_held = w_ic_lo.where(m_mask).ffill().fillna(0.0)
    w_spe_lo_held = w_spe_lo.where(m_mask).ffill().fillna(0.0)

    strats["V3a_ContPathLS_plus_RebalFlow"] = (0.75 * w_ic_ls_held + 1.0 * w_rb3, "D", False)
    strats["V3b_ContPathLO_plus_RebalFlow"] = (0.85 * w_ic_lo_held + 1.0 * w_rb3, "D", False)
    strats["V3c_PathEffLO_plus_RebalFlow"] = (0.85 * w_spe_lo_held + 1.0 * w_rb3, "D", False)

    # Evaluate all!
    rows = []
    res_map = {}
    for name, (tw, freq, lo_cash) in strats.items():
        res, _ = lab.backtest(tw, ret_df, rf_daily, rebalance_freq=freq, long_only_cash_rf=lo_cash)
        res_map[name] = res
        s_is = lab.stats(res, IS_START, IS_END)
        s_oos = lab.stats(res, OOS_START, OOS_END)
        s_all = lab.stats(res, IS_START, OOS_END)
        rows.append({
            "Strategy": name,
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

    df = pd.DataFrame(rows)
    r6040 = res_map["BM_60_40"].loc[IS_START:OOS_END, "net"]
    rts = res_map["BM_Classic_TSMOM_LS"].loc[IS_START:OOS_END, "net"]
    df["Corr6040"] = [res_map[s].loc[IS_START:OOS_END, "net"].corr(r6040) for s in df["Strategy"]]
    df["CorrTS"] = [res_map[s].loc[IS_START:OOS_END, "net"].corr(rts) for s in df["Strategy"]]

    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 195)
    pd.set_option("display.float_format", lambda x: f"{x:6.2f}")
    print("\n=== VEIN 1, 2, 3 DEEP DIVE (2007-2026, Net of 5 bps TC + 30 bps Short Borrow, Exact Daily RF) ===")
    print(df.to_string(index=False))
    df.to_csv(ROOT / "outputs" / "vein_deep_dive.csv", index=False)

    # Also check correlation between V1_ContPath_TSMOM_LS, V1_ContPath_DualMom_LO, and V2c_Rebal_Global_Thresh2pct!
    print("\n--- Sleeve Return Correlation Matrix (2007-2026) ---")
    sleeves = ["BM_60_40", "BM_Classic_TSMOM_LS", "V1_ContPath_TSMOM_LS", "V1_ContPath_DualMom_LO", "V2b_Rebal_Global6040_5d", "V2c_Rebal_Global_Thresh2pct", "V2e_TurnOfMonth_Equities_LO"]
    corr_m = pd.DataFrame({s: res_map[s].loc[IS_START:OOS_END, "net"] for s in sleeves}).corr()
    print(corr_m.round(3).to_string())


if __name__ == "__main__":
    main()
