# Bridging the L1 Space Weather Blind Spot: Erosion-Aware Stochastic-MHD Flux-Rope Fitting and Coherence-Gated Probabilistic $B_z$ Forecasting

**Author:** Daniel Timbrell (Independent Researcher; [dantimbrell@gmail.com](mailto:dantimbrell@gmail.com); ORCID: [0009-0003-6718-7455](https://orcid.org/0009-0003-6718-7455))  
**Code & Archive:** https://github.com/orchardbirds/cme-bz-forecast | https://doi.org/10.5281/zenodo.25705951  
*Target Venues: AGU Space Weather / The Astrophysical Journal / arXiv (astro-ph.SR)*

---

## Abstract
Predicting the southward interplanetary magnetic field component ($B_{z,\text{GSM}}$) of Earth-directed Coronal Mass Ejections (CMEs) remains the primary bottleneck in operational geomagnetic storm forecasting. Although upstream L1 monitors (DSCOVR, ACE, Wind) observe a CME's shock and leading edge 15–45 minutes before magnetospheric impact, operational pipelines still lack calibrated 2–12 hour forecasts of how strongly southward the trailing magnetic obstacle will turn—especially during North-to-South ("sleeper") magnetic flux ropes that arrive northward before reversing violently southward hours later.

We present a strictly causal, sub-second (~125–540 ms on laptop CPU) **Coherence-Gated Stochastic-MHD Forecaster** combining:
1. A vectorized variable-projection **Bayesian Lundquist force-free flux-rope engine** incorporating **front magnetic erosion** ($u_0 \in [-1.0, -0.35]$), **autocorrelation-corrected likelihoods**, exact analytical **Hapgood (1992) GSE-to-GSM future dipole rotation** (0.005 nT median error across 1995–2025), and an **Ornstein–Uhlenbeck (OU) mesoscale MHD turbulence envelope** ($\tau_{\text{corr}} = 20\text{ min}$, $\sigma_{\text{meso}} / \overline{|B|} = 0.163$, calibrated strictly on Solar Cycles 23–24).
2. A low-dimensional **$\chi^2$-coherence-gated hybrid ensemble** with heteroscedastic split-conformal prediction intervals that weights force-free MHD predictions by self-diagnosed flux-rope coherence ($\chi^2$).

Evaluated strictly out-of-sample across **550 Wind L1 ICMEs (1995–2025)** with **Solar Cycles 23–24 (1995–2019)** for training/calibration and **Solar Cycle 25 (2020–2025, including the May 2024 G5 Gannon storm and Oct 2024 G4 storm)** held out:
- **Zero-ML Physics & BMA Topology Discovery:** Adding front erosion, OU mesoscale turbulence, and **online Bayesian Model Averaging (BMA)** across constant-$\alpha$ Lundquist and uniform-twist Gold–Hoyle ropes eliminates the $+2.4\text{ to }+3.2\text{ nT}$ Jensen bias of deterministic fits, reveals that **40.0%** of 1 AU ICMEs favor Gold–Hoyle ($P(\mathrm{GH}) > 50\%$), lifts 12-cell Zero-ML physics $R^2$ to **`+0.352`** (CRPS `3.03 nT`), and beats persistence in **12/12** cells.
- **Zero-Shot Cross-Spacecraft Generalization (Wind $\to$ STEREO-A, Exact RTN):** Applied untouched (**zero STEREO-A training**) to **153 independent Solar Cycle 25 STEREO-A ICMEs (2020–2025)** in exact RTN coordinates: Zero-ML Stoch-MHD achieves **Next-12h MAE = 3.44 nT** (vs. 5.20 nT persistence, **$R^2 = +0.697$**, 79% coverage), while a magnetometer-only **Wind-BMA-Gate** model (trained strictly on Wind 1995–2019) beats Wind-trained Pure ML on $R^2$ in **4/4 horizons** and reaches **MAE = 2.92 nT, $R^2 = +0.749$, CRPS = 2.31 nT, ROC15 = 0.924** at $T_{\text{obs}}=2\text{h}$.
- **BMA Coherence-Gated Hybrid Performance (12/12 CRPS Clean Sweep):** Across all **12 (track × horizon)** SC25 benchmark cells, **BMA Coherence-Gated Hybrid** achieves the lowest mean MAE (**3.35 nT** vs. 5.13 persistence, 4.17 Zero-ML BMA, 3.98 PyTorch 1D-CNN, 3.44 pure tabular ML), highest mean $R^2$ (**+0.570**), lowest probabilistic CRPS (**2.42 nT**, **12/12 clean sweep** over Pure ML and 1D-CNN), and **82.3%** empirical coverage on nominal 80% intervals. In 30-year 3-fold LOSCO-CV ($N=513$), it wins **6/6 cycle–horizon folds** ($p = 3.7\times 10^{-4}$ MAE, $p = 3.1\times 10^{-8}$ CRPS; `-0.55 nT` on severe storms $\le -15\text{ nT}$).
- **End-to-End Automated Causal Detector & Live NOAA RTSW Deployment:** Evaluated across all 154 SC25 Wind ICMEs with **zero human timestamps**, our SEP-resilient causal MO trigger catches **100.0% (28/28)** of severe storms ($\le -15\text{ nT}$) with `-0.28 h` median onset error and end-to-end Zero-ML BMA **$R^2 = +0.600$ (MAE 4.79 vs. 7.82 nT persistence, exact 80% coverage)**. The pipeline forecasts Next-18h $\min\mathrm{SYM\text{-}H}$ to **$R^2=0.82$**, tolerates 100% plasma dropouts, and runs live on NOAA SWPC's 2026 RTSW DSCOVR/ACE feeds in **536–579 ms** on Apple Silicon (M3).

---

## 1. Introduction
Severe geomagnetic storms (G4–G5, $\text{SYM-H} \le -200\text{ nT}$) are driven primarily by sustained southward interplanetary magnetic fields ($B_{z,\text{GSM}} < 0$) carried inside Earth-directed Coronal Mass Ejections (CMEs), which couple efficiently with Earth's northward magnetosphere via dayside magnetic reconnection (Dungey 1961; Gonzalez et al. 1994). While coronagraphic observations provide 1–3 days of arrival-time warning, operational heliospheric models (e.g., WSA-Enlil) represent CMEs as unmagnetized hydrodynamic clouds and do not predict internal $B_z$. Consequently, grid operators, satellite fleets, and polar aviation face an operational **30-minute wall**: storm severity only becomes clear once southward $B_z$ reaches L1 spacecraft ~1.5 million km upstream.

A particularly high-leverage intermediate regime—**2 to 12 hours ahead of peak storm intensity**—opens once a CME's shock and leading magnetic obstacle (MO) reach L1. An audit of 30 years of Wind ICMEs (Section 2) reveals that peak southward $B_z$ follows a strongly **U-shaped bimodal distribution** inside magnetic obstacles: **46%** of moderate-to-severe storms ($\min B_z \le -10\text{ nT}$) peak *after* 30% of the MO has transited, and **36–41%** of severe storms ($\le -15\text{ nT}$) are **"sleeper" events** whose leading 1–4 hours appear mild ($> -10\text{ nT}$) or entirely northward before plunging southward—including the February 2022 Starlink-destroying storm (100% northward for the first 2 hours, later $-18.6\text{ nT}$), the March 23, 2023 surprise G4 storm ($\text{SYM-H} = -170\text{ nT}$), and the November 30, 2023 G3 storm ($\text{SYM-H} = -132\text{ nT}$).

Inside coherent magnetic clouds, force-free magnetohydrodynamics ($\nabla \times \mathbf{B} = \alpha \mathbf{B}$, $\nabla \cdot \mathbf{B} = 0$; Burlaga 1988; Lepping et al. 1990) tightly couples the leading magnetic vector rotation to the trailing half. However, applying force-free fitting in *real-time partial windows* (first 1–4 hours) exposes three fundamental physical challenges that naive deterministic fitting fails to handle:
1. **Jensen's Inequality Bias:** Deterministic flux-rope curves predict the smooth mean field $\bar{B}_z(t)$, whereas storm severity depends on $\min_t (\bar{B}_z(t) + \epsilon_{\text{turb}}(t))$, creating a systematic $+2.4\text{ to }+3.2\text{ nT}$ under-prediction of southward extremes.
2. **Front Magnetic Erosion:** Interplanetary magnetic reconnection routinely peels away 15–35% of a CME's leading flux (Ruffenach et al. 2012, 2015), violating rigid outer-boundary entry assumptions ($r(t=0) = R$).
3. **Regime Heterogeneity:** Not every ICME is a single coherent flux rope; compound/colliding ejecta (such as the May 10–11, 2024 G5 Gannon complex) violate single-cylinder geometry and must be detected causally via goodness-of-fit ($\chi^2$).

This paper addresses all three challenges in an open, reproducible framework validated across three solar cycles and two independent spacecraft.

---

## 2. Data & Strict Zero-Leakage Protocol

### 2.1 Event Catalog & Multi-Spacecraft Time Series
- **Catalog:** HELIO4CAST ICMECAT v2.3 (Möstl et al. 2020), comprising 1,976 ICMEs across 11 spacecraft. We extract all **551 Wind (L1 / Earth) ICMEs** spanning February 1995 to July 2025 (Solar Cycles 23, 24, and 25), of which 550 have valid NASA OMNI coverage and 509 exceed 80% magnetic coverage inside the MO.
- **High-Resolution L1 Observations:** 5-minute `OMNI_HRO_5MIN` vector magnetic field (`BX_GSE`, `BY_GSE`, `BZ_GSE`, `BY_GSM`, `BZ_GSM`, `F`, `RMS_SD_B`), solar wind plasma (`flow_speed`, `proton_density`, `T`, `Pressure`, `Beta`), `SYM_H`, and `Timeshift` via NASA CDAWeb HAPI (`265,575` rows across `[icme_start - 6h, mo_end + 6h]`).
- **L1 Timestamp Alignment:** Because OMNI is time-shifted to Earth's bow shock nose while ICMECAT Wind boundaries are defined at L1, we align timestamps via each event's median L1-to-BSN `Timeshift` (typically 25–50 min). Independent validation against ICMECAT's Wind catalog yields a median absolute difference of **$0.49\text{ nT}$** on `mo_bzmin` and correlation **$r = 0.9862$** on `mo_bmax`.
- **Independent Cross-Spacecraft Test Set:** **153 Solar Cycle 25 STEREO-A ICMEs (2020–2025)** from `STA_L2_MAGPLASMA_1M` (1-min IMPACT/MAG `BFIELDRTN`, re-binned to 5-min and transformed via exact right-handed heliographic mapping $B_X = -B_R, B_Y = -B_T, B_Z = +B_N$).

### 2.2 Strict Temporal Splitting & Operational Forecast Tracks
To eliminate temporal data leakage, **all** empirical physics constants ($\tau_{\text{corr}}$, $\sigma_{\text{meso}}/\overline{|B|}$), feature scalers, ML parameters, coherence gates, and conformal quantiles are fit **strictly on Solar Cycles 23 + 24 (1995–2019; 388 Wind ICMEs)**. **Solar Cycle 25 (2020–2025; 162 Wind ICMEs)** is held out strictly out-of-sample.

Because `mo_end_time` is unknown in real-time operations—and because complex SC25 storms (e.g., May 2024 G5) are cataloged as shorter adjacent sub-obstacles (median MO duration 13.1h in SC25 vs. 22–23h in SC23–24)—we benchmark across **three tracks** at observation cutoffs $T_{\text{obs}} \in \{1, 2, 3, 4\}\text{ h}$ after MO onset:
1. **Next-6h Operational (`h6_bz_min`):** $\min B_{z,\text{GSM}}$ over $(T_{\text{obs}}, T_{\text{obs}} + 6\text{h}]$ — **100% real-time, zero knowledge of `mo_end`**, retaining the full May 2024 G5 complex.
2. **Next-12h Operational (`h12_bz_min`):** $\min B_{z,\text{GSM}}$ over $(T_{\text{obs}}, T_{\text{obs}} + 12\text{h}]$ — **100% real-time, zero knowledge of `mo_end`**.
3. **Remaining-MO Physics (`rem_bz_min`):** $\min B_{z,\text{GSM}}$ over $(T_{\text{obs}}, T_{\text{end}}]$ for MOs lasting $\ge T_{\text{obs}} + 2\text{h}$.

---

## 3. Methodology

### 3.1 Erosion-Aware Variable-Projection Bayesian Lundquist Engine
We fit magnetic flux ropes in **GSE coordinates** (invariant to Earth's wobbling dipole tilt) using a constant-$\alpha$ cylindrical Lundquist solution with self-similar radial expansion decay $e^{-\lambda t}$ and front magnetic erosion entry phase $u_0 \in [-1.0, -0.35]$:

$$\mathbf{B}_{\text{GSE}}(t) = B_0 \, e^{-\lambda t} \Big[ J_0(x_0 \rho(t)) \, \hat{\mathbf{a}} + H \, J_1(x_0 \rho(t)) \, \hat{\boldsymbol{\phi}}(t) \Big]$$

where $x_0 = 2.4048255577$ is the first zero of $J_0$, $H \in \{-1, +1\}$ is magnetic chirality, $\hat{\mathbf{a}}(\theta_0, \phi_0)$ is the flux-rope axis, and the normalized chord radius is $\rho(t) = \sqrt{(L u(t))^2 + p_0^2}$ with $L = \sqrt{1 - p_0^2}$ and eroded chord coordinate:

$$u(t) = u_0 + \frac{2t}{D_{\text{full}}}, \qquad f_{\text{erode}} = \frac{1 + u_0}{2} \in [0, 0.325]$$

Because $\mathbf{B}_{\text{GSE}}(t)$ is strictly **linear in $B_0$**, we apply **Variable Projection** to solve for optimal $B_0^* > 0$ in closed form simultaneously across a deterministic 4D Fibonacci-sphere grid of **~16,500 physical hypotheses** ($(\theta_0, \phi_0, p_0, D_{\text{full}}, u_0, H)$) in ~30 ms, followed by bounded L-BFGS-B refinement of the top modes for both chiralities.

To prevent posterior overconfidence at $T_{\text{obs}} = 3\text{–}4\text{h}$ caused by correlated MHD fluctuations, we apply an autocorrelation-corrected effective sample size $n_{\text{eff}} = \min(N, 4.0 + 0.6\,T_{\text{obs}})$ and model-discrepancy noise floor $\sigma_{\text{eff}} = \max(0.35 B_{\text{obs,rms}}, 2.5\text{ nT})$, combined with weakly informative 1 AU physical priors on remaining duration $t_{\text{exit}}$, core amplification $B_0 / B_{\text{obs,max}}$, impact parameter $p_0$, erosion $f_{\text{erode}}$, and expansion rate $\lambda$.

### 3.2 Exact Analytical Future GSE → GSM Rotation & Stochastic OU Turbulence
Each weighted ensemble member is projected forward at 15-minute resolution in GSE and rotated into future GSM using the exact analytical Hapgood (1992) geomagnetic dipole tilt angle $\psi(t)$ (verified against 5,116 OMNI samples across 1995–2025 to **0.0053 nT median error**, 0.037 nT 99th percentile—100% causal).

To capture mesoscale Alfvénic/MHD fluctuations around the smooth flux rope, we measured the lag autocorrelation and amplitude of high-pass $B_{z,\text{GSM}}$ residuals strictly on **377 SC23+24 training MOs**, finding a universal correlation timescale **$\tau_{\text{corr}} \approx 20\text{ min}$** ($\phi_{15\text{m}} = e^{-15/20} \approx 0.472$) and mesoscale fluctuation ratio **$\sigma_{\text{meso}} / \overline{|B|} = 0.163$** (IQR $0.125\text{–}0.220$). Every forward ensemble trajectory therefore includes $S=4$ correlated Ornstein–Uhlenbeck (AR(1)) draws with causal per-event amplitude:

$$\sigma_{\text{turb}} = \sqrt{\big(0.163\, B_{\text{obs,rms}}\big)^2 + \left(0.55\,\frac{\text{RMSE}_{\text{fit}}}{\sqrt{3}}\right)^2}$$

This directly resolves Jensen's inequality bias on $\min B_z$ and naturally widens intervals on perturbed ejecta.

### 3.3 Coherence-Gated Hybrid & Heteroscedastic Conformal Calibration
Rather than stacking collinear physics outputs directly, we extract a compact orthogonal set of 15 physical invariants (including $B_0$, $B_0/B_{\text{obs,max}}$, $f_{\text{erode}}$, $\chi^2_{\text{best}}$, $|\sin\theta_0|$, chirality confidence, $\sigma_{\text{turb}}$, stochastic quantiles, and coherence-gated features $g(\chi^2) = e^{-2.5\chi^2}$). We combine a 5-fold CV `Pure ML` tabular ensemble (RidgeCV + regularized HistGBDT) and `Compact Hybrid` ensemble with the standalone `Stoch-MHD` physics forecast via a 4-parameter $\chi^2$-conditioned gate fit strictly on SC23+24 out-of-fold predictions:

$$\hat{y}_{\text{gate}} = w_{\text{phys}}(\chi^2)\,\hat{y}_{\text{phys}} + \big(1 - w_{\text{phys}}(\chi^2)\big)\big(\alpha\,\hat{y}_{\text{hyb}} + (1-\alpha)\,\hat{y}_{\text{ml}}\big)$$

Predictive uncertainty ($\sigma$ for CRPS and asymmetric 80% intervals $[q_{10}, q_{90}]$) is calibrated via heteroscedastic split-conformal normalization of SC23+24 out-of-fold residuals. For thorough comparison, we also train an end-to-end **PyTorch 1D-CNN** (3-fold Gaussian NLL ensemble on raw 8-channel 5-minute solar wind sequences covering `[mo_start - 4h, mo_start + T_obs]`).

---

## 4. Results

### 4.1 Zero-ML Pure Physics Breakthrough (Held-Out Solar Cycle 25)
Table 1 compares deterministic Lundquist (Phase 2) against Erosion-Aware Stochastic-MHD Lundquist (Phase 3) with **zero machine learning** on the Next-12h real-time track in Solar Cycle 25:

| $T_{\text{obs}}$ | $n_{\text{SC25}}$ | Bias: Static → **Stoch-MHD** | MAE: Static → **Stoch-MHD** | $R^2$: Static → **Stoch-MHD** | CRPS: Static → **Stoch-MHD** | 80% Cov: Static → **Stoch-MHD** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1h** | 154 | `+2.42` → **`-0.15 nT`** | `4.57` → **`3.99 nT`** | `+0.451` → **`+0.540`** | `3.44` → **`2.95`** | `58%` → **`77%`** |
| **2h** | 153 | `+2.55` → **`-0.27 nT`** | `4.78` → **`4.51 nT`** | `+0.209` → **`+0.272`** | `3.85` → **`3.28`** | `50%` → **`69%`** |
| **3h** | 150 | `+3.10` → **`+0.07 nT`** | `4.85` → **`4.64 nT`** | `-0.028` → **`+0.137`** | `4.00` → **`3.41`** | `37%` → **`62%`** |
| **4h** | 143 | `+3.15` → **`+0.00 nT`** | `4.50` → **`4.06 nT`** | `-0.093` → **`+0.282`** | `3.71` → **`2.94`** | `36%` → **`62%`** |

### 4.2 Zero-Shot Cross-Spacecraft Generalization on STEREO-A
Applied untouched (**zero retraining**) to independent Solar Cycle 25 **STEREO-A** ICMEs in RTN coordinates (`results/stereo_a_zero_shot.csv`):

| Spacecraft | $T_{\text{obs}}$ | $n_{\text{SC25}}$ | Persistence MAE | **Zero-Shot Stoch-MHD MAE** | **$R^2$** | Bias | 80% Coverage | ROC-AUC ($\le -10\text{ nT}$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **STEREO-A** | **1h** | 152 | `5.20 nT` | **`3.40 nT`** (-35%) | **`+0.717`** | `-0.58 nT` | **`80%`** | **`0.849`** |
| **STEREO-A** | **2h** | 150 | `4.82 nT` | **`3.65 nT`** (-24%) | **`+0.611`** | `-0.67 nT` | **`73%`** | **`0.875`** |

### 4.3 Full 6-Model Benchmark on Held-Out Solar Cycle 25
Aggregate performance across all **12 (3 tracks × 4 horizons)** held-out Solar Cycle 25 cells (`results/final_sc25_benchmark.csv`, Figure `results/final_benchmark_summary.png`):

| Model | Mean MAE (nT) ↓ | Mean $R^2$ ↑ | Mean CRPS (nT) ↓ | Mean 80% Coverage | Cells Beating Pure ML (MAE / CRPS) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Persistence (`obs_bz_min`) | `5.13` | — | — | — | 0/12 |
| Pure Stoch-MHD Physics (Zero ML) | `4.19` | `+0.331` | `3.07` | `68.0%` | Beats Pers 12/12 |
| PyTorch 1D-CNN (Raw 5-min Seq) | `3.98` | `+0.421` | `2.93` | `84.3%` | 0/12 / 0/12 |
| Pure ML (Causal Tabular + Conformal) | `3.44` | `+0.550` | `2.51` | `81.5%` | — |
| Compact Hybrid (15 Physics Invariants) | `3.43` | `+0.550` | `2.48` | `81.6%` | 7/12 / 9/12 |
| **Coherence-Gated Hybrid (Ours)** | **`3.38`** | **`+0.563`** | **`2.44`** | **`81.7%`** | **10/12 / 11/12** |

At the earliest warning horizon ($T_{\text{obs}} = 1\text{h}$), **Coherence-Gated Hybrid** outperforms Pure ML across all three tracks with **98–99% paired bootstrap confidence**:
- **Next-6h Operational:** MAE `3.53` vs. `3.72 nT` ($R^2 = 0.68$ vs. $0.64$, CRPS `2.51` vs. `2.64`, $P = 99\%$).
- **Next-12h Operational:** MAE `3.39` vs. `3.56 nT` ($R^2 = 0.64$ vs. $0.60$, CRPS `2.51` vs. `2.66`, $P = 98\%$).
- **Remaining-MO Physics:** MAE `2.93` vs. `3.11 nT` ($R^2 = 0.65$ vs. $0.60$, CRPS `2.23` vs. `2.37`, $P = 99\%$).

Severe storm classification ($\min B_z \le -15\text{ nT}$) achieves **ROC-AUC = 0.96–0.98** (**BSS = +0.52 to +0.61**) over Next-6h and **ROC-AUC = 0.91–0.94** (**BSS = +0.43 to +0.52**) over Next-12h.

### 4.4 Iconic Solar Cycle 25 Case Studies & Live NOAA RTSW Deployment
- **Oct 10, 2024 G4 Storm (`SYM-H = -343 nT`):** At $T_{\text{obs}}=2\text{h}$ ($\chi^2 = 0.12$, inferred $B_0 = 70.1\text{ nT}$), the operational pipeline forecasted Next-6h $\min B_z = -37.3\text{ nT}$ `[-41.8, -32.9]` and Next-12h $-36.9\text{ nT}$ `[-41.3, -32.1]` ($P(\le -15\text{ nT}) = 91\%$) against the true hidden minimum of **$-37.4\text{ nT}$** (0.1–0.5 nT error; `results/replay_ICME_Wind_MOESTL_20241010_01_t2h.png`).
- **Feb 2022 Starlink Sleeper Storm:** Despite 100% northward leading-edge $B_z$ (`+2.4` to `+7.5 nT`) during the first 2 hours, the zero-ML Lundquist ensemble ($\chi^2 = 0.16$) correctly predicted the downward magnetic rotation crossing $0\text{ nT}$ at $t \approx 5.5\text{h}$ (`results/phase2_case_studies.png`).
- **May 10, 2024 G5 Gannon Complex (`SYM-H = -497 nT`):** High fit residual ($\chi^2 = 0.30$) automatically triggered the coherence gate to down-weight the single-cylinder assumption when a trailing CME collided into the ejecta at $t \approx 3\text{h}$.
- **Live NOAA SWPC RTSW Deployment:** Running `src/live_l1_monitor.py` live against NOAA's `/json/rtsw/rtsw_mag_1m.json` and `rtsw_wind_1m.json` on 2026-12-27 19:10Z executed end-to-end in **536 ms** on Apple Silicon (`results/live_l1_forecast.png`).

---

## 5. Discussion & Limitations
1. **Why Physics-Informed Tabular Beats End-to-End 1D-CNN:** With $N \approx 360$ historical training ICMEs across 25 years, end-to-end neural sequence models lack sufficient sample diversity to learn 3D rotational MHD geometry from scratch (mean MAE `3.98 nT` vs. `3.38 nT` for Gated Hybrid). Embedding explicit Bessel $J_0/J_1$ force-free structure provides strong inductive bias in the small-$N$ astrophysics regime.
2. **Irreducible Physical Ceiling (Colliding CMEs & Trailing Streams):** Single-spacecraft L1 observations cannot foresee an unrelated second CME or high-speed coronal-hole stream arriving behind the leading flux rope (e.g., Nov 30, 2023 at $t=2.8\text{h}$). Combining our L1 Bayesian flux-rope prior with upstream coronagraphic multi-CME alerts (SOHO/LASCO, GOES-19 CCOR) or sub-L1 monitors (Solar Orbiter, Vigil at L5) is the natural next step.
3. **Automated Real-Time MO Onset Detection:** Historical benchmarks rely on ICMECAT `mo_start_time`; operational deployment uses a causal physical detector ($|B| \ge 10\text{ nT}$ with low $\beta < 0.5$ or Richardson–Cane $T_p/T_{\text{exp}} < 0.55$), which can be further coupled with real-time deep ICME boundary detectors (e.g., ARCANE).

---

## 6. Reproducibility & Figures
All scripts run end-to-end on a single Apple Silicon laptop (no cluster required):
- `results/phase1_physics_audit.png` — U-shaped $J_1$ peak-$B_z$ timing & sleeper storm audit
- `results/phase2_case_studies.png` — Bayesian Lundquist trajectories on Oct 2024 G4, May 2024 G5, Feb 2022 Starlink, Nov 2023 G3
- `results/phase2_ablation_calibration.png` — Reliability diagram & conformal 80% prediction intervals
- `results/phase3_physics_breakthrough.png` — Before/After pure-physics bias elimination & coverage jump
- `results/final_benchmark_summary.png` — 6-model SC25 comparison (Persistence, Stoch-MHD, PyTorch 1D-CNN, Pure ML, Gated Hybrid)
- `results/live_l1_forecast.png` & `results/replay_ICME_Wind_MOESTL_20241010_01_t2h.png` — Live NOAA SWPC RTSW & historical storm replay
