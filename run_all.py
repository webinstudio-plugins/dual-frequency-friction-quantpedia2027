"""
run_all.py
----------
One-command CPU-only deterministic verification & reproduction entrypoint for:
  "Two Frequencies of Institutional Friction: Path-Efficient Cross-Asset Momentum
   and Month-End Rebalancing Flows" (Quantpedia Awards 2027)

Usage:
  python run_all.py                 # Verify SHA-256 manifest, run full research pipeline, regenerate 6 figures
  python run_all.py --verify-only   # Verify SHA-256 provenance manifest and artifact integrity only
  python run_all.py --redownload    # Re-fetch live data from Yahoo Finance, FRED, and Kenneth French first
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
SCRIPTS_DIR = ROOT / "scripts"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest() -> int:
    mp = DATA_DIR / "manifest_sha256.json"
    if not mp.exists():
        raise FileNotFoundError(f"Missing manifest: {mp}")
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    files = manifest["files"]
    ok = 0
    for rel, meta in files.items():
        fpath = DATA_DIR / rel
        if not fpath.exists():
            raise FileNotFoundError(f"Missing cached data file: {fpath}")
        actual = sha256_file(fpath)
        if actual != meta["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {rel}: expected {meta['sha256']}, got {actual}")
        ok += 1
    print(f"[OK] Verified SHA-256 integrity for all {ok}/{len(files)} cached data files.")
    return ok


def run_step(script_name: str):
    cmd = [sys.executable, str(SCRIPTS_DIR / script_name)]
    print(f"\n>>> Running {script_name} ...")
    res = subprocess.run(cmd, cwd=str(ROOT), env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    if res.returncode != 0:
        raise RuntimeError(f"{script_name} exited with code {res.returncode}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", action="store_true", help="Only verify SHA-256 manifest and compiled PDF.")
    parser.add_argument("--redownload", action="store_true", help="Re-download raw data before running pipeline.")
    args = parser.parse_args()

    if args.redownload:
        run_step("01_download_data.py")

    verify_manifest()

    if args.verify_only:
        pdf = ROOT / "paper" / "quantpedia_2027_paper.pdf"
        res_json = ROOT / "outputs" / "master_results.json"
        assert pdf.exists(), f"Missing PDF: {pdf}"
        assert res_json.exists(), f"Missing master results: {res_json}"
        print(f"[OK] Verified PDF ({pdf.stat().st_size / 1e6:.2f} MB) and master_results.json.")
        return

    run_step("07_full_research_pipeline.py")
    run_step("08_generate_figures.py")
    print("\n[DONE] Full econometric pipeline and all 6 publication figures reproduced cleanly.")


if __name__ == "__main__":
    main()
