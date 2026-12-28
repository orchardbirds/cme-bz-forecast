# Early-Entry Stochastic-MHD & Coherence-Gated Probabilistic $B_z$ Forecasting at L1

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25705951.svg)](https://doi.org/10.5281/zenodo.25705951)

A reproducible, laptop-scale (Apple Silicon M3) astrophysics benchmark and live operational space weather forecaster that predicts the **next 6–12 hours of southward interplanetary magnetic field ($B_{z,\text{GSM}}$)** from the first 1–4 hours of a Coronal Mass Ejection (CME) at L1.

---

## Highlights (Strict Zero-Leakage: Trained on SC23+24 [1995–2019] → Tested on Held-Out SC25 [2020–2025])
* **Zero-ML Pure Physics Breakthrough:** Adding **front magnetic erosion** ($u_0 \in [-1.0, -0.35]$) and a SC23+24-calibrated **Ornstein–Uhlenbeck MHD turbulence envelope** ($\tau_{\text{corr}} = 20\text{ min}$, $\sigma_{\text{meso}} / \overline{|B|} = 0.163$) to online Bayesian Lundquist fitting eliminates the `+2.4 to +3.2 nT` Jensen's-inequality bias down to `-0.27 to +0.07 nT` and beats persistence in **12 / 12** `(track × horizon)` cells.
* **Zero-Shot Cross-Spacecraft Generalization (STEREO-A):** Applied untouched (**zero retraining**) to **152 Solar Cycle 25 STEREO-A ICMEs (2020–2025)** in RTN coordinates, our pure Stochastic-MHD engine achieves **Next-12h MAE = 3.40 nT** (vs. `5.20 nT` persistence), **$R^2 = +0.717$**, and **exact 80% interval coverage**.
* **Coherence-Gated Hybrid Beats Pure ML & Deep Learning:** Across all **12 (track × horizon)** held-out Solar Cycle 25 cells:
  * **Mean MAE:** Persistence `5.13 nT` → Pure Stoch-MHD `4.19 nT` → PyTorch 1D-CNN `3.98 nT` → Pure Tabular ML `3.44 nT` → **Coherence-Gated Hybrid `3.38 nT`** (beats Pure ML **10/12**, 1D-CNN **12/12**)
  * **Probabilistic CRPS:** Pure Stoch-MHD `3.07` → 1D-CNN `2.93` → Pure ML `2.51` → **Coherence-Gated Hybrid `2.44 nT`** (beats Pure ML **11/12**, 1D-CNN **12/12**)
  * **Calibration:** **81.7%** empirical coverage on nominal 80% conformal prediction intervals across unseen SC25 storms
  * **Severe Storms ($\le -15\text{ nT}$):** Next-6h `ROC-AUC = 0.96–0.98`, `BSS = +0.52 to +0.61`; Next-12h `ROC-AUC = 0.91–0.94`, `BSS = +0.43 to +0.52`
* **Live NOAA SWPC L1 Operational Tool:** Polls live NOAA RTSW DSCOVR/ACE 1-minute JSON feeds and issues calibrated 6h/12h $B_z$ forecasts + trajectory plots in **~540 ms** on a Mac M3.

---

## Quick Start

```bash
# 1. Activate environment
source .venv/bin/activate

# 2. Run the LIVE NOAA SWPC L1 Space Weather Forecaster right now
python src/live_l1_monitor.py

# 3. Replay famous Solar Cycle 25 storms as if live (offline!)
python src/live_l1_monitor.py --replay ICME_Wind_MOESTL_20241010_01 --t-obs 2.0   # Oct 2024 G4
python src/live_l1_monitor.py --replay ICME_Wind_MOESTL_20220201_01 --t-obs 2.0   # Feb 2022 Starlink Sleeper
python src/live_l1_monitor.py --replay ICME_Wind_MOESTL_20240510_01 --t-obs 1.0   # May 2024 G5 Gannon
```

## Reproduce the Full Scientific Benchmark (from Scratch)
```bash
python src/fetch_omni_events.py            # Fetch 5-min NASA OMNI for 551 Wind ICMEs (~65s)
python src/build_dataset.py                # Align Timeshift, clean fills, validate vs ICMECAT (~10s)
python src/audit_and_baselines.py          # Phase 1 physics audit & sleeper storm plot (~12s)
python src/run_lundquist_fits.py           # Fit 2,049 online Bayesian Lundquist ensembles (~88s on M3)
python src/evaluate_final_benchmark.py     # 6-model SC25 benchmark incl. PyTorch 1D-CNN (~80s)
python src/verify_stereo_transfer.py       # Zero-shot transfer on 153 SC25 STEREO-A ICMEs (~2 min)
python src/train_production_model.py       # Serialize models/production_forecaster.joblib (~38s)
```

## Project Layout
```text
cme-bz-forecast/
├── paper/
│   └── manuscript.md                     # ArXiv / Space Weather structured manuscript draft
├── src/
│   ├── lundquist.py                      # Erosion-aware stochastic-MHD Bayesian Lundquist engine
│   ├── fetch_omni_events.py              # NASA CDAWeb HAPI OMNI_HRO_5MIN batch downloader
│   ├── build_dataset.py                  # L1-BSN Timeshift alignment & ICMECAT validation
│   ├── audit_and_baselines.py            # Phase 1 U-shaped J1 & sleeper storm audit
│   ├── run_lundquist_fits.py             # Parallel online fitting across all 550 Wind ICMEs
│   ├── evaluate_final_benchmark.py       # Final 6-model SC25 benchmark (incl. PyTorch 1D-CNN)
│   ├── verify_stereo_transfer.py         # Zero-shot STEREO-A cross-spacecraft test
│   ├── train_production_model.py         # Production model trainer & serializer
│   └── live_l1_monitor.py                # Live NOAA SWPC RTSW L1 operational forecaster
├── models/
│   └── production_forecaster.joblib      # Serialized 6h/12h operational forecaster bundle
├── data/                                 # HELIO4CAST ICMECAT v2.3, OMNI, STEREO-A, processed parquets
├── results/                              # Publication figures, benchmark CSVs, live/replay plots
└── requirements.txt
```

## Citation
If you use this benchmark, Stochastic-MHD flux-rope engine, or live NOAA L1 forecaster, please cite the archived release via Zenodo:

```bibtex
@software{cme_bz_forecast_2026,
  author    = {Timbrell, Daniel},
  title     = {Bridging the L1 Space Weather Blind Spot: Erosion-Aware Stochastic-MHD Flux-Rope Fitting and Coherence-Gated Probabilistic Bz Forecasting},
  year      = {2026},
  version   = {v1.0.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25705951},
  url       = {https://doi.org/10.5281/zenodo.25705951}
}
```
