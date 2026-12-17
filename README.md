# Two Frequencies of Institutional Friction: Path-Efficient Cross-Asset Momentum and Month-End Rebalancing Flows

**Author:** Juhan Lee (Webin Studio, `apdlvmfapap@gmail.com`)  
**Target Competition:** Quantpedia Awards 2027 (Submission Deadline: December 31, 2026, 23:59 UTC / January 1, 2027, 08:59 KST)  
**Working Paper PDF:** `paper/quantpedia_2027_paper.pdf` (17 pages, compiled cleanly via Tectonic XeLaTeX with zero warnings)

---

## Executive Summary

This repository contains the complete, 100%-reproducible empirical research pipeline, SHA-256-verified public market/macro/factor datasets, publication figures, and LaTeX manuscript for our Quantpedia Awards 2027 entry.

We show that two transparent, mandate-driven institutional frictions operate at orthogonal frequencies across 12 ultra-liquid cross-asset ETFs ($86.3B daily ADV) and generate statistically independent return streams (`rho = -0.02` over 2007–2026):

1. **Low-Frequency Friction (`Pillar 1: SPE-LO`)** — Slow-moving capital underreacts to steady macroeconomic trends while rapidly arbitraging discrete jumps. Measuring trend strictly via parameter-free **Signed Path Efficiency** ($\text{SPE}_{i,t}(L) = \sum r^{\text{ex}} / \sum |r^{\text{ex}}| \in [-1, 1]$), smooth-path winners deliver **0.77 Net Sharpe** (0.79 OOS in 2017–2026), whereas discrete-jump winners with identical positive raw momentum collapse to **0.21 Net Sharpe** (0.10 OOS, HAC $t = 0.99$) — a 3.7x separation.
2. **High-Frequency Calendar Friction (`Pillar 2: MERF`)** — Mechanical month-end equity–bond policy rebalancing by pensions, target-date funds, and balanced 60/40 mandates creates predictable counter-drift flows during the final 5 trading days of each month ($T-4\dots T$), delivering **0.79 Net Sharpe** (0.77 IS, **0.85 OOS**, HAC $t = 4.01$, `-4.98%` MaxDD, $R^2 = 0.01$ against 8 factors). Crucially, our 287-month event study (2003–2026) documents that the unconstrained $T+1$ snapback was arbitraged away post-2016 (`0.88 -> 0.02`), whereas the mandatory $T-4\dots T$ push remained intact and holds internationally (`EWJ/EWG/EWU` vs `AGG/IEF`).

## Headline Performance (2007–2026, Net of 5 bps 1-Way TC & 30 bps/yr Short Borrow, Exact Daily FRED DTB3)

| Strategy | IS SR (07–16) | OOS SR (17–26) | Full Net SR | CAGR | Vol | MaxDD | Calmar | HAC $t$ | DSR ($N{=}64$) | 8-Factor Alpha |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `BM_SPY` | 0.39 | 0.68 | 0.53 | 10.47% | 19.59% | -55.19% | 0.19 | 2.65 | — | — |
| `BM_60_40` | 0.57 | 0.62 | 0.60 | 7.85% | 11.00% | -32.60% | 0.24 | 2.89 | 79.87% | — |
| `BM_Classic_TSMOM` | 0.65 | 0.42 | 0.54 | 6.81% | 10.29% | -19.96% | 0.34 | 2.50 | 71.49% | — |
| `Falsify_DiscreteJump` | 0.31 | 0.10 | 0.21 | 3.31% | 10.22% | -23.91% | 0.14 | 0.99 | — | — |
| `Pillar1_SPE_LO` (0% Lev) | 0.74 | 0.79 | 0.77 | 8.97% | 9.77% | -15.18% | 0.59 | 3.55 | 94.14% | +2.27% ($t=1.64$) |
| `Pillar2_MERF` (Push Only) | 0.77 | 0.85 | 0.79 | 4.93% | 4.19% | -4.98% | 0.99 | 4.01 | 96.01% | +3.01% ($t=3.68$) |
| **`DF-LO` (UCITS 0%-Lev)** | **1.01** | **0.93** | **0.97** | **11.48%** | **10.05%** | **-13.56%** | **0.85** | **4.47** | **99.37%** | **+4.21% ($t=2.89$)** |
| **`DF-CA` (Primary)** | **1.05** | **1.16** | **1.11** | **10.68%** | **8.03%** | **-10.69%** | **1.00** | **5.22** | **99.91%** | **+5.07% ($t=3.76$)** |
| **`DF-AR` (Abs. Return)** | **1.11** | **0.92** | **1.02** | **9.70%** | **7.86%** | **-8.51%** | **1.14** | **4.94** | **99.65%** | **+5.15% ($t=3.94$)** |

## Reproduction

```bash
# Verify SHA-256 manifest integrity only (instant)
python run_all.py --verify-only

# Reproduce all econometric diagnostics, tables, and 6 vector/PNG figures from cached data (CPU-only, ~2 min)
python run_all.py

# Compile paper PDF
tectonic paper/quantpedia_2027_paper.tex
```

## Directory Structure

- `data/` — 55 cached public CSVs (Yahoo Finance ETFs/indices, FRED daily macro/rates, Kenneth French 5-Factor + Momentum) + `manifest_sha256.json`
- `scripts/` — Modular data download (`01`), exploratory screening log (`02`–`06`), master econometric pipeline (`07`), and figure generator (`08`)
- `outputs/` — Verified `master_results.json`, parameter stability surfaces, event study, TC breakevens, correlation matrix, and daily returns panel
- `paper/` — `quantpedia_2027_paper.tex`, compiled `quantpedia_2027_paper.pdf` (17 pages), `figures/` (6 PDF + 300 DPI PNG figures), and `page_renders/`
- `SSRN_SUBMISSION_PACKET.md` — Ready-to-submit SSRN metadata, JEL codes, author bio, and `awards@quantpedia.com` email draft
