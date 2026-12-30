# Early-Entry Stochastic-MHD & Coherence-Gated Probabilistic $B_z$ Forecasting at L1

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25705950.svg)](https://doi.org/10.5281/zenodo.25705950)

A reproducible, laptop-scale (Apple Silicon M3) astrophysics benchmark and live operational space weather forecaster that predicts the **next 6–12 hours of southward interplanetary magnetic field ($B_{z,\text{GSM}}$)** from the first 1–4 hours of a Coronal Mass Ejection (CME) at L1.

---

## Highlights (Zero Temporal Leakage: SC23+24 [1995–2019] $\to$ Held-Out SC25 [2020–2025] & 30-Yr LOSCO-CV)
* **Online Lundquist + Gold–Hoyle BMA & Universal OU Turbulence (Zero ML):** Adding **front magnetic erosion** ($u_0 \in [-1.0, -0.35]$), a universal solar-cycle-invariant **Ornstein–Uhlenbeck MHD turbulence envelope** ($\tau_{\text{corr}} \approx 21\text{ min}$, $\sigma_{\text{meso}} / \overline{|B|} \approx 0.16$ across SC23, SC24, and SC25), and **online Bayesian Model Averaging (BMA)** across constant-$\alpha$ Lundquist and uniform-twist Gold–Hoyle ropes eliminates the `+2.4 to +3.2 nT` Jensen bias of deterministic fits, reveals that **40.0%** of 1 AU ICMEs favor Gold–Hoyle over Lundquist, and lifts 12-cell Zero-ML physics $R^2$ to **`+0.352`** (CRPS `3.03 nT`).
* **BMA Coherence-Gated Hybrid — 12/12 CRPS Clean Sweep on Held-Out SC25:**
  * **12-Cell Mean MAE:** Persistence `5.13 nT` $\to$ Zero-ML BMA `4.17 nT` $\to$ PyTorch 1D-CNN `3.98 nT` $\to$ Pure Tabular ML `3.44 nT` $\to$ **BMA Gated Hybrid `3.35 nT`** ($R^2 = \mathbf{+0.570}$; beats Pure ML **10/12 MAE, 10/12 $R^2$**, 1D-CNN **12/12**)
  * **Probabilistic CRPS:** Zero-ML BMA `3.03` $\to$ 1D-CNN `2.93` $\to$ Pure ML `2.51` $\to$ **BMA Gated Hybrid `2.42 nT`** (**12/12 clean sweep** over Pure ML and 1D-CNN)
  * **30-Year 3-Fold Leave-One-Solar-Cycle-Out CV ($N=513$):** Wins **6/6 cycle–horizon folds** ($p = 3.7\times 10^{-4}$ MAE, $p = 3.1\times 10^{-8}$ CRPS; triples to **`-0.55 nT`** on severe storms $\le -15\text{ nT}$, $p = 0.010$).
* **Zero-Shot Cross-Spacecraft Generalization (Wind $\to$ STEREO-A, Exact RTN):** Evaluated untouched (**zero STEREO-A training**) across **153 SC25 STEREO-A ICMEs (2020–2025)**:
  * Zero-ML Stoch-MHD reaches **`MAE = 3.44 nT` ($R^2 = +0.697$, 79% coverage)** vs. `5.20 nT` persistence at $T=1\text{h}$.
  * Magnetometer-only **Wind-BMA-Gate** (trained strictly on Wind 1995–2019) beats Wind-trained Pure ML on $R^2$ in **4/4 horizons** and achieves **`MAE = 2.92 nT`, `$R^2 = +0.749$`, `CRPS = 2.31 nT`, `ROC15 = 0.924`** at $T=2\text{h}$ completely zero-shot!
* **End-to-End Automated Causal MO Detector (Zero Human Timestamps):** Tested across all 154 SC25 Wind ICMEs with an SEP-resilient $|B|/\beta/$Richardson–Cane $T_p/T_{\mathrm{exp}}$ trigger: **100.0% recall (28/28)** on severe storms ($\le -15\text{ nT}$), `-0.28 h` median onset error, and end-to-end Zero-ML BMA `MAE = 4.79` vs. `7.82 nT` persistence (**$R^2 = +0.600$, 80% coverage**).
* **Storm Intensity, SEP Resilience & Live NOAA RTSW Feed:** Predicts Next-18h $\min\mathrm{SYM\text{-}H}$ to **$R^2 = 0.82$** (`ROC(≤ -100 nT) = 0.934`), loses only `0.04–0.18 nT` under **100% plasma dropouts**, and runs live against NOAA SWPC's 2026 RTSW DSCOVR/ACE feeds in **~540–580 ms** on Apple Silicon.

---

## Quick Start

```bash
# 1. Activate environment
source .venv/bin/activate

# 2. Run the LIVE NOAA SWPC L1 Space Weather Forecaster right now
python src/live_l1_monitor.py
python src/live_l1_monitor.py --force-hours 2.0

# 3. Replay famous Solar Cycle 25 storms as if live (offline!)
python src/live_l1_monitor.py --replay ICME_Wind_MOESTL_20241010_01 --t-obs 2.0   # Oct 2024 G4 (-37.5/-37.0 vs -37.4 nT actual!)
python src/live_l1_monitor.py --replay ICME_Wind_MOESTL_20220201_01 --t-obs 2.0   # Feb 2022 Starlink Sleeper
python src/live_l1_monitor.py --replay ICME_Wind_MOESTL_20240510_01 --t-obs 1.0   # May 2024 G5 Gannon
```

## Reproduce the Full Scientific Benchmark (from Scratch)
```bash
python src/fetch_omni_events.py            # Fetch 5-min NASA OMNI for 551 Wind ICMEs (~65s)
python src/build_dataset.py                # Align Timeshift, clean fills, validate vs ICMECAT (~10s)
python src/audit_and_baselines.py          # Phase 1 physics audit & sleeper storm plot (~12s)
python src/run_lundquist_fits.py           # Fit 2,049 online BMA (Lundquist+Gold-Hoyle) ensembles (~120s on M3)
python src/evaluate_final_benchmark.py     # 6-model SC25 benchmark incl. PyTorch 1D-CNN (~80s)
python src/remedy_physics_and_onset.py     # 2x2 ablation, onset jitter, exact-RTN STEREO-A (~90s)
python src/remedy_losco_and_storms.py      # 30-yr LOSCO-CV, SYM-H, plasma-dropout stress test (~45s)
python src/evaluate_v4_upgrades.py         # Unified BMA 12-cell, auto detector, Wind->STEREO-A Hybrid (~67s)
python src/train_production_model.py       # Serialize BMA models/production_forecaster.joblib (~35s)
```

## Project Layout
```text
cme-bz-forecast/
├── paper/
│   ├── main.tex                          # Publication two-column LaTeX manuscript
│   ├── main.pdf                          # Compiled PDF manuscript (5 figures, 3 tables)
│   ├── references.bib                    # 20 DOI-verified BibTeX references
│   ├── agu_submission_metadata.md        # AGU Key Points, Plain Language Summary, Cover Letter
│   └── arxiv_submission.tar.gz           # Standalone arXiv / ESSOAr submission bundle
├── src/
│   ├── lundquist.py                      # Erosion-aware Stochastic-MHD BMA (Lundquist + Gold-Hoyle) engine
│   ├── fetch_omni_events.py              # NASA CDAWeb HAPI OMNI_HRO_5MIN batch downloader
│   ├── build_dataset.py                  # L1-BSN Timeshift alignment & ICMECAT validation
│   ├── audit_and_baselines.py            # Phase 1 U-shaped J1 & sleeper storm audit
│   ├── run_lundquist_fits.py             # Parallel online BMA fitting across all 550 Wind ICMEs
│   ├── evaluate_final_benchmark.py       # 6-model SC25 benchmark (incl. PyTorch 1D-CNN)
│   ├── remedy_physics_and_onset.py       # 2x2 ablation, Gold-Hoyle, onset jitter, exact-RTN STEREO-A
│   ├── remedy_losco_and_storms.py        # 30-yr LOSCO-CV, SYM-H, southward flux, SEP plasma dropout
│   ├── evaluate_v4_upgrades.py           # Unified BMA, end-to-end automated detector, Wind->STEREO-A Hybrid
│   ├── train_production_model.py         # Production BMA model trainer & serializer
│   └── live_l1_monitor.py                # Live NOAA SWPC RTSW L1 operational forecaster
├── models/
│   └── production_forecaster.joblib      # Serialized 6h/12h operational BMA forecaster bundle
├── data/                                 # HELIO4CAST ICMECAT v2.3, OMNI, STEREO-A, processed parquets
├── results/                              # Publication figures, benchmark CSVs, live/replay plots
└── requirements.txt
```

## Citation
If you use this benchmark, Stochastic-MHD BMA flux-rope engine, or live NOAA L1 forecaster, please cite the Zenodo archive (Concept DOI `10.5281/zenodo.25705950` always resolves to the latest release; `v1.1.0` snapshot DOI: `10.5281/zenodo.25811065`):

```bibtex
@software{cme_bz_forecast_2026,
  author    = {Timbrell, Daniel},
  title     = {Bridging the L1 Space Weather Blind Spot: Erosion-Aware Stochastic-MHD Flux-Rope Fitting and Coherence-Gated Probabilistic Bz Forecasting},
  year      = {2026},
  version   = {v1.1.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25705950},
  url       = {https://doi.org/10.5281/zenodo.25705950}
}
```
