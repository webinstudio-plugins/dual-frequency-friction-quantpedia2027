"""
01_download_data.py
-------------------
Reproducible acquisition of real, free, publicly verifiable daily market, macro,
volatility, and academic factor datasets for Quantpedia Awards 2027 research.

Sources:
  1. Yahoo Finance (via yfinance): Institutional ETF OHLCV + Adjusted Close, VIX/VIX3M/MOVE
  2. Federal Reserve Economic Data (FRED): Daily Treasury yields, real yields (DFII10),
     breakeven inflation (T10YIE), credit OAS (BAMLH0A0HYM2, BAMLC0A0CM), risk-free rate (DGS3MO/DTB3)
  3. Kenneth R. French Data Library (Dartmouth): Fama-French 5 Factors + Momentum (daily & monthly)

All downloaded files are cached in ./data/ with a SHA-256 provenance manifest.
Strictly CPU-only.
"""

import hashlib
import io
import json
import os
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ETF_DIR = DATA_DIR / "etfs"
FRED_DIR = DATA_DIR / "fred"
FF_DIR = DATA_DIR / "french_factors"

for d in (DATA_DIR, ETF_DIR, FRED_DIR, FF_DIR):
    d.mkdir(parents=True, exist_ok=True)

START_DATE = "1998-01-01"
END_DATE = "2026-12-18"  # exclusive in yfinance -> through latest available trading day

ETF_TICKERS = {
    # Core Cross-Asset Universe (liquid institutional ETFs)
    "SPY": "US Large-Cap Equity (S&P 500)",
    "QQQ": "US Growth / Tech Equity (Nasdaq 100)",
    "IWM": "US Small-Cap Equity (Russell 2000)",
    "EFA": "Developed ex-US Equity (MSCI EAFE)",
    "EEM": "Emerging Markets Equity (MSCI EM)",
    "VNQ": "US Real Estate (REITs)",
    "TLT": "US Long-Term Treasury (20+Y)",
    "IEF": "US Intermediate Treasury (7-10Y)",
    "SHY": "US Short-Term Treasury (1-3Y)",
    "TIP": "US Inflation-Protected Treasury (TIPS)",
    "LQD": "US Investment-Grade Corporate Credit",
    "HYG": "US High-Yield Corporate Credit",
    "GLD": "Gold Bullion",
    "SLV": "Silver Bullion",
    "DBC": "Broad Commodities Basket",
    "USO": "WTI Crude Oil",
    "FXE": "Euro Currency Trust",
    "UUP": "US Dollar Index Bullish",
    "BIL": "US 1-3M Treasury Bill ETF",
    "AGG": "US Aggregate Bond Index",
    "EWJ": "Japan Equity (MSCI Japan)",
    "EWG": "Germany Equity (MSCI Germany)",
    "EWU": "UK Equity (MSCI United Kingdom)",
    # Secondary Universe: 9 SPDR Select Sectors (1998-present)
    "XLB": "US Materials Sector",
    "XLE": "US Energy Sector",
    "XLF": "US Financials Sector",
    "XLI": "US Industrials Sector",
    "XLK": "US Technology Sector",
    "XLP": "US Consumer Staples Sector",
    "XLU": "US Utilities Sector",
    "XLV": "US Health Care Sector",
    "XLY": "US Consumer Discretionary Sector",
    # Market & Volatility Indices
    "^VIX": "CBOE Volatility Index (30d)",
    "^VIX3M": "CBOE 3-Month Volatility Index (93d)",
    "^MOVE": "ICE BofA MOVE Bond Volatility Index",
    "^GSPC": "S&P 500 Price Index",
}

FRED_SERIES = {
    "DGS10": "10-Year Treasury Constant Maturity Rate (%)",
    "DGS2": "2-Year Treasury Constant Maturity Rate (%)",
    "DGS3MO": "3-Month Treasury Constant Maturity Rate (%)",
    "DTB3": "3-Month Treasury Bill Secondary Market Rate (%)",
    "DFF": "Effective Federal Funds Rate (%)",
    "T10Y2Y": "10-Year Minus 2-Year Treasury Spread (%)",
    "T10Y3M": "10-Year Minus 3-Month Treasury Spread (%)",
    "T10YIE": "10-Year Breakeven Inflation Rate (%)",
    "DFII10": "10-Year Treasury Inflation-Indexed Real Yield (%)",
    "BAA10Y": "Moody's Seasoned Baa Corporate Bond Minus 10Y Treasury (%)",
    "DBAA": "Moody's Seasoned Baa Corporate Bond Yield (%)",
    "DAAA": "Moody's Seasoned Aaa Corporate Bond Yield (%)",
    "BAMLH0A0HYM2": "ICE BofA US High Yield Index OAS (%)",
    "BAMLC0A0CM": "ICE BofA US Corporate IG Index OAS (%)",
    "DTWEXBGS": "Nominal Broad US Dollar Index",
}

FRENCH_FILES = {
    "ff5_daily": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_5_Factors_2x3_daily_CSV.zip",
    "mom_daily": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Momentum_Factor_daily_CSV.zip",
    "ff5_monthly": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_5_Factors_2x3_CSV.zip",
    "mom_monthly": "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Momentum_Factor_CSV.zip",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_fname(ticker: str) -> str:
    return ticker.replace("^", "IDX_")


def download_etfs(manifest: dict):
    print("\n=== 1. Downloading Yahoo Finance ETF & Index Data ===")
    for ticker, desc in ETF_TICKERS.items():
        fname = f"{safe_fname(ticker)}.csv"
        out_path = ETF_DIR / fname
        try:
            df = yf.download(
                ticker,
                start=START_DATE,
                end=END_DATE,
                auto_adjust=False,
                actions=True,
                progress=False,
                threads=False,
            )
            if df is None or df.empty:
                print(f"  [WARN] Empty data for {ticker}")
                continue
            # Flatten MultiIndex columns if present (yfinance >= 0.2.50)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = [c[0] for c in df.columns]
            df.index = pd.to_datetime(df.index).tz_localize(None)
            df.index.name = "Date"
            df = df.sort_index()
            df = df[~df.index.duplicated(keep="last")]
            # Compute adjusted Open/High/Low cleanly using Adj Close / Close ratio
            if "Adj Close" in df.columns and "Close" in df.columns:
                adj_factor = (df["Adj Close"] / df["Close"]).replace([np.inf, -np.inf], np.nan)
                for col in ["Open", "High", "Low"]:
                    if col in df.columns:
                        df[f"Adj {col}"] = df[col] * adj_factor
            df.to_csv(out_path)
            manifest["files"][f"etfs/{fname}"] = {
                "source": f"yfinance:{ticker}",
                "description": desc,
                "rows": int(len(df)),
                "start": str(df.index.min().date()),
                "end": str(df.index.max().date()),
                "sha256": sha256_file(out_path),
            }
            print(
                f"  [OK] {ticker:6s} | {len(df):5d} rows | "
                f"{df.index.min().date()} -> {df.index.max().date()}"
            )
        except Exception as e:
            print(f"  [ERR] {ticker}: {e}")
        time.sleep(0.15)


def download_fred(manifest: dict):
    print("\n=== 2. Downloading FRED Daily Macro Series ===")
    session = requests.Session()
    session.headers.update({"User-Agent": "QuantResearch/1.0"})
    for sid, desc in FRED_SERIES.items():
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
        out_path = FRED_DIR / f"{sid}.csv"
        try:
            r = session.get(url, timeout=30)
            r.raise_for_status()
            df = pd.read_csv(io.StringIO(r.text))
            date_col = df.columns[0]
            val_col = df.columns[1]
            df = df.rename(columns={date_col: "Date", val_col: sid})
            df["Date"] = pd.to_datetime(df["Date"])
            df[sid] = pd.to_numeric(df[sid], errors="coerce")
            df = df.dropna(subset=["Date"]).set_index("Date").sort_index()
            df.to_csv(out_path)
            valid = df[sid].dropna()
            manifest["files"][f"fred/{sid}.csv"] = {
                "source": url,
                "description": desc,
                "rows": int(len(df)),
                "valid_rows": int(len(valid)),
                "start": str(valid.index.min().date()) if len(valid) else None,
                "end": str(valid.index.max().date()) if len(valid) else None,
                "sha256": sha256_file(out_path),
            }
            print(
                f"  [OK] {sid:14s} | {len(valid):5d} valid | "
                f"{valid.index.min().date()} -> {valid.index.max().date()}"
            )
        except Exception as e:
            print(f"  [ERR] {sid}: {e}")
        time.sleep(0.15)


def parse_french_csv(raw_text: str, freq: str) -> pd.DataFrame:
    lines = raw_text.splitlines()
    # Find header line
    start_idx = None
    for i, ln in enumerate(lines):
        if ("Mkt-RF" in ln or "Mom" in ln) and "," in ln:
            start_idx = i
            break
    if start_idx is None:
        raise ValueError("Could not find header in French CSV")

    data_lines = [lines[start_idx]]
    for ln in lines[start_idx + 1 :]:
        s = ln.strip()
        if not s:
            if len(data_lines) > 5:
                break
            continue
        first_tok = s.split(",")[0].strip()
        if freq == "daily" and len(first_tok) == 8 and first_tok.isdigit():
            data_lines.append(ln)
        elif freq == "monthly" and len(first_tok) == 6 and first_tok.isdigit():
            data_lines.append(ln)
        elif len(data_lines) > 5:
            break

    df = pd.read_csv(io.StringIO("\n".join(data_lines)), index_col=False)
    df = df.rename(columns={df.columns[0]: "Date"})
    df.columns = [c.strip() for c in df.columns]
    if freq == "daily":
        df["Date"] = pd.to_datetime(df["Date"].astype(str).str.strip(), format="%Y%m%d")
    else:
        df["Date"] = pd.to_datetime(df["Date"].astype(str).str.strip(), format="%Y%m") + pd.offsets.MonthEnd(0)
    df = df.set_index("Date").sort_index()
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce") / 100.0  # convert % to decimal
    df = df.replace([-0.9999, -9.99], np.nan)
    return df


def download_french(manifest: dict):
    print("\n=== 3. Downloading Kenneth French Factor Library ===")
    session = requests.Session()
    session.headers.update({"User-Agent": "QuantResearch/1.0"})
    for key, url in FRENCH_FILES.items():
        freq = "daily" if "daily" in key else "monthly"
        out_path = FF_DIR / f"{key}.csv"
        try:
            r = session.get(url, timeout=30)
            r.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
                csv_name = [n for n in zf.namelist() if n.lower().endswith(".csv")][0]
                raw_text = zf.read(csv_name).decode("latin-1")
            df = parse_french_csv(raw_text, freq=freq)
            df.to_csv(out_path)
            manifest["files"][f"french_factors/{key}.csv"] = {
                "source": url,
                "rows": int(len(df)),
                "columns": list(df.columns),
                "start": str(df.index.min().date()),
                "end": str(df.index.max().date()),
                "sha256": sha256_file(out_path),
            }
            print(
                f"  [OK] {key:14s} | {len(df):5d} rows | "
                f"{df.index.min().date()} -> {df.index.max().date()} | cols={list(df.columns)}"
            )
        except Exception as e:
            print(f"  [ERR] {key}: {e}")


def main():
    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "start_requested": START_DATE,
        "end_requested": END_DATE,
        "files": {},
    }
    download_etfs(manifest)
    download_fred(manifest)
    download_french(manifest)

    manifest_path = DATA_DIR / "manifest_sha256.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nSaved SHA-256 provenance manifest to {manifest_path} ({len(manifest['files'])} files).")


if __name__ == "__main__":
    main()
