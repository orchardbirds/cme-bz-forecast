# AGU *Space Weather* & arXiv Submission Package

## 1. AGU Key Points (Each Strictly $\le 140$ Characters)

1. Online Lundquist+Gold-Hoyle BMA with OU turbulence removes +2.4-3.2 nT bias and transfers zero-shot to STEREO-A (R2=0.75, MAE=2.92 nT). *(135 chars)*
2. Across 30 years of Wind ICMEs (N=513), a chi2-gated hybrid beats pure ML in every solar cycle (p<4e-4) and beats a 1D-CNN in 12/12 tests. *(137 chars)*
3. A causal L1 detector catches 100% of severe SC25 storms (<=-15 nT), runs live on NOAA RTSW in <1s, and predicts SYM-H to R2=0.82. *(128 chars)*

---

## 2. Plain Language Summary (148 Words — AGU Limit: 200 Words)

Severe geomagnetic storms—capable of damaging power grids, disrupting GPS navigation, and causing satellite losses—occur when an Earth-directed solar eruption carries a strong southward magnetic field ($B_z$). Today, operators often have only 30 minutes of warning once southward fields reach monitoring satellites upstream of Earth. Worse, over a third of severe storms arrive pointing northward before flipping violently southward hours later.

We built an open-source forecasting system that reads the first 1 to 4 hours of an arriving solar storm and predicts how strongly southward its magnetic field will turn over the next 6 to 12 hours. By combining physical magnetic-rope models with realistic solar-wind turbulence and machine learning, our system cuts forecast errors across 30 years of space weather data, transfers without retraining to a second spacecraft (STEREO-A), detects 100% of severe storms automatically, and runs in under one second on live NOAA satellite telemetry.

---

## 3. Cover Letter / arXiv (`astro-ph.SR` / `physics.space-ph`) Endorsement Pitch

**Subject:** Manuscript Submission / Endorsement Request: *Bridging the L1 Space Weather Blind Spot: Erosion-Aware Stochastic-MHD Flux-Rope Fitting and Coherence-Gated Probabilistic $B_z$ Forecasting*

Dear Editor / Colleague,

Please consider our manuscript introducing an open-source, sub-second (**~125–540 ms** on laptop CPU) **Coherence-Gated Stochastic-MHD Forecaster** for early-entry (2–12 hour lead time) probabilistic prediction of the southward interplanetary magnetic field ($B_{z,\mathrm{GSM}}$) inside Earth-directed ICMEs at L1.

**Why this work is timely and novel:**
1. **Resolving the Jensen Bias of Real-Time Force-Free Fitting (Zero ML):** Adding front magnetic erosion and a universal, solar-cycle-invariant Ornstein–Uhlenbeck mesoscale MHD turbulence envelope ($\tau_{\mathrm{corr}} \approx 21\text{ min}$, $\sigma_{\mathrm{meso}}/\overline{|B|} \approx 0.16$ across SC23, SC24, and SC25) to online Bayesian Model Averaging (BMA) over Lundquist and Gold–Hoyle flux ropes eliminates the $+2.4\text{--}3.2\text{ nT}$ positive bias of deterministic fits and reveals that **40.0%** of 1 AU ICMEs favor uniform-twist Gold–Hoyle over constant-$\alpha$ Lundquist profiles.
2. **Rigorous 30-Year & Multi-Spacecraft Validation:** Evaluated with zero temporal leakage across **550 Wind L1 ICMEs (1995–2025)** and **153 independent SC25 STEREO-A ICMEs (2020–2025)**, our BMA Coherence-Gated Hybrid achieves **12/12 CRPS wins** over Pure Tabular ML on held-out SC25 (mean MAE `3.35 nT`, $R^2=+0.570$, CRPS `2.42 nT`), beats an end-to-end PyTorch 1D-CNN in **12/12 cells**, wins **6/6** 30-year Leave-One-Solar-Cycle-Out CV folds ($p = 3.7\times 10^{-4}$ MAE, $p = 3.1\times 10^{-8}$ CRPS), and transfers **zero-shot** from Wind to STEREO-A up to **$R^2 = +0.749$ (MAE `2.92 nT`)** at $T_{\mathrm{obs}}=2\text{ h}$.
3. **End-to-End Operational Readiness:** We validate a fully automated, SEP-resilient causal MO detector with **zero human timestamps** across all held-out SC25 ICMEs (**100% recall [28/28]** on severe storms $\le -15\text{ nT}$, `-0.28 h` median onset error, end-to-end Zero-ML BMA $R^2 = +0.600$ and 80% coverage), verify direct Next-18h $\min\mathrm{SYM\text{-}H}$ forecasting ($R^2 = 0.82$), and provide a live operational CLI running against NOAA SWPC's real-time DSCOVR/ACE RTSW feed.

All code, benchmark tables, LaTeX source, and the serialized forecaster are openly archived under an MIT license at **https://github.com/orchardbirds/cme-bz-forecast** and permanently minted via Zenodo (**https://doi.org/10.5281/zenodo.25705950**).

Best regards,  
**Daniel Timbrell**  
Independent Researcher  
ORCID: https://orcid.org/0009-0003-6718-7455  
Email: dantimbrell@gmail.com
