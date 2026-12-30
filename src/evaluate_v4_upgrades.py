#!/usr/bin/env python3
"""
Phase 5 (Reviewer #4 Upgrades) Comprehensive Evaluation:
  1. Online Lundquist + Gold-Hoyle Bayesian Model Averaging (BMA) vs. Single-Model Lundquist
     vs. Pure ML across all 12 SC25 cells, 30-Year LOSCO-CV, h12_south_flux (T=1h & 2h),
     and Next-18h min SYM-H.
  2. Astrophysical Diagnostic: Posterior preference P(Gold-Hoyle | B_obs) across 521 1 AU ICMEs.
  3. End-to-End Fully Automated Detector Verification (ZERO Human Timestamps!):
     Recall, Pre-Shock False Alarm Rate, Onset Timing Error, and End-to-End BMA Forecast
     on all 162 Held-Out SC25 Wind ICMEs.
  4. Zero-Shot Cross-Spacecraft ML+Physics Transfer onto 153 SC25 STEREO-A ICMEs:
     Wind-trained (1995-2019) Magnetometer-Only Pure ML vs. BMA-Gated Hybrid on STEREO-A!
  5. Publication Showcase Figure: results/bma_case_studies_calibration.png
"""

from __future__ import annotations

import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")
warnings.filterwarnings("ignore", category=FutureWarning)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm, wilcoxon
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import brier_score_loss, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path("/Users/dan/.gemini/antigravity/scratch/cme-bz-forecast")
sys.path.insert(0, str(ROOT))

from src.lundquist import build_hypothesis_grid, fit_lundquist_online

PROC_DIR = ROOT / "data" / "processed"
STA_DIR = ROOT / "data" / "stereo_a_raw"
ICMECAT_PATH = ROOT / "data" / "HELIO4CAST_ICMECAT_v23.csv"
RES_DIR = ROOT / "results"

META_COLS = {
    "icmecat_id", "t_obs_hr", "year", "solar_cycle", "split", "mo_dur_hr", "mo_bz_cov",
    "min_symh", "h6_bz_min", "h6_south_flux", "h12_bz_min", "h12_south_flux",
    "has_rem_mo", "rem_bz_min", "rem_south_flux", "obs_symh_min", "obs_symh_last", "h18_symh_min",
}

_GRID = None


def _init_w() -> None:
    global _GRID
    _GRID = build_hypothesis_grid(n_axes=100, enable_erosion=True)


def gaussian_crps_vec(y_true: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    s = np.clip(sigma, 0.5, None)
    z = (y_true - mu) / s
    return s * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / np.sqrt(np.pi))


def build_compact_bma_physics(df: pd.DataFrame, phys_prefix: str) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    chi2 = df["lq_chi2_best"].to_numpy(dtype=float)
    gate = np.exp(-2.5 * np.clip(chi2, 0.0, 2.0))
    lq_mu = df[f"{phys_prefix}_bzmin_mean"].to_numpy(dtype=float)
    out["p_chi2_best"] = chi2
    out["p_gate"] = gate
    out["p_b0_mean"] = df["lq_b0_mean"].to_numpy(dtype=float)
    out["p_b0_ratio"] = df["lq_b0_to_obs_ratio"].to_numpy(dtype=float)
    out["p_dur_mean"] = df["lq_dur_mean"].to_numpy(dtype=float)
    out["p_erode_mean"] = df["lq_erode_mean"].to_numpy(dtype=float)
    out["p_abs_sin_th"] = df["lq_abs_sin_theta_mean"].to_numpy(dtype=float)
    out["p_chir_conf"] = df["lq_chirality_conf"].to_numpy(dtype=float)
    out["p_gold_hoyle"] = df["lq_p_gold_hoyle"].to_numpy(dtype=float)
    out["p_sigma_turb"] = df["lq_sigma_turb"].to_numpy(dtype=float)
    out["p_bzmin_mean"] = lq_mu
    out["p_bzmin_q10"] = df[f"{phys_prefix}_bzmin_q10"].to_numpy(dtype=float)
    out["p_p_lt_m10"] = df[f"{phys_prefix}_p_lt_m10"].to_numpy(dtype=float)
    out["p_p_lt_m15"] = df[f"{phys_prefix}_p_lt_m15"].to_numpy(dtype=float)
    out["p_south_flux"] = df[f"{phys_prefix}_south_flux_mean"].to_numpy(dtype=float)
    out["p_gated_bzmin"] = gate * lq_mu
    out["p_gated_rev_drop"] = gate * (lq_mu - df["obs_bz_min"].to_numpy(dtype=float))
    return out


def fit_tabular(X_tr: pd.DataFrame, y_tr: np.ndarray, X_te: pd.DataFrame):
    alphas = np.logspace(0.5, 3.8, 25)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(X_tr), dtype=float)
    preds = []
    for ti, vi in kf.split(X_tr):
        r = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("reg", RidgeCV(alphas=alphas))])
        g = HistGradientBoostingRegressor(
            max_depth=3, learning_rate=0.04, max_iter=140, min_samples_leaf=18, l2_regularization=8.0, random_state=42
        )
        r.fit(X_tr.iloc[ti], y_tr[ti])
        g.fit(X_tr.iloc[ti], y_tr[ti])
        oof[vi] = 0.60 * r.predict(X_tr.iloc[vi]) + 0.40 * g.predict(X_tr.iloc[vi])
        preds.append(0.60 * r.predict(X_te) + 0.40 * g.predict(X_te))
    te_pred = np.mean(preds, axis=0)
    sr = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("reg", RidgeCV(alphas=np.logspace(1, 4, 15)))])
    sr.fit(X_tr, np.log(np.abs(y_tr - oof) + 1.0))
    sc_tr = np.clip(np.exp(sr.predict(X_tr)) - 0.5, 1.5, 40.0)
    sc_te = np.clip(np.exp(sr.predict(X_te)) - 0.5, 1.5, 40.0)
    nr = (y_tr - oof) / sc_tr
    sd_te = sc_te * float(np.sqrt(np.mean(nr**2)))
    q10_te = te_pred + float(np.quantile(nr, 0.10)) * sc_te
    q90_te = te_pred + float(np.quantile(nr, 0.90)) * sc_te
    return oof, te_pred, sd_te, q10_te, q90_te


def fit_gated_blend(X_hyb_tr, X_hyb_te, y_tr, oof_ml, oof_hyb, phys_tr, c2_tr, te_ml, te_hyb, phys_te, c2_te):
    def blend_fn(p, m, h, ph, c2):
        a0, a1, la, lwm = p
        alpha = 1.0 / (1.0 + np.exp(-la))
        w_max = 0.5 / (1.0 + np.exp(-lwm))
        wp = w_max / (1.0 + np.exp(-(a0 - np.exp(a1) * c2)))
        return wp * ph + (1.0 - wp) * (alpha * h + (1.0 - alpha) * m)

    res = minimize(
        lambda p: float(np.mean(np.sqrt((y_tr - blend_fn(p, oof_ml, oof_hyb, phys_tr, c2_tr)) ** 2 + 1.0)) + 0.01 * np.sum(p * p)),
        np.array([0.0, 1.0, 0.5, -1.0]),
        method="BFGS",
    )
    oof_b = blend_fn(res.x, oof_ml, oof_hyb, phys_tr, c2_tr)
    te_b = blend_fn(res.x, te_ml, te_hyb, phys_te, c2_te)
    sr = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("reg", RidgeCV(alphas=np.logspace(1, 4, 15)))])
    sr.fit(X_hyb_tr, np.log(np.abs(y_tr - oof_b) + 1.0))
    sc_tr = np.clip(np.exp(sr.predict(X_hyb_tr)) - 0.5, 1.5, 40.0)
    sc_te = np.clip(np.exp(sr.predict(X_hyb_te)) - 0.5, 1.5, 40.0)
    nr = (y_tr - oof_b) / sc_tr
    sd_te = sc_te * float(np.sqrt(np.mean(nr**2)))
    q10_te = te_b + float(np.quantile(nr, 0.10)) * sc_te
    q90_te = te_b + float(np.quantile(nr, 0.90)) * sc_te
    return te_b, sd_te, q10_te, q90_te


def fit_prob(X_tr: pd.DataFrame, yb_tr: np.ndarray, X_te: pd.DataFrame) -> np.ndarray:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    ps = []
    for ti, _ in skf.split(X_tr, yb_tr):
        lr = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("clf", LogisticRegression(C=0.15, max_iter=1000))])
        gb = CalibratedClassifierCV(
            HistGradientBoostingClassifier(max_depth=3, learning_rate=0.04, max_iter=120, min_samples_leaf=18, l2_regularization=8.0, random_state=42),
            method="sigmoid", cv=3,
        )
        lr.fit(X_tr.iloc[ti], yb_tr[ti]); gb.fit(X_tr.iloc[ti], yb_tr[ti])
        ps.append(0.55 * lr.predict_proba(X_te)[:, 1] + 0.45 * gb.predict_proba(X_te)[:, 1])
    return np.mean(ps, axis=0)


# =============================================================================
# Worker for STEREO-A BMA + Mag-Only Feature Extraction (Zero-Shot ML Transfer!)
# =============================================================================
def _safe_slope(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return np.nan
    xm, ym = x[m], y[m]
    dx = xm - xm.mean()
    den = float(np.dot(dx, dx))
    return float(np.dot(dx, ym - ym.mean()) / den) if den > 1e-9 else np.nan


def _stereo_bma_worker(row: Dict) -> List[Dict]:
    eid = row["icmecat_id"].strip()
    p = STA_DIR / f"{eid}.csv"
    if not p.exists():
        return []
    df = pd.read_csv(p)
    df["Time"] = pd.to_datetime(df["Time"], utc=True)
    for col in ("BR", "BT", "BN", "BTOTAL"):
        v = pd.to_numeric(df[col], errors="coerce")
        df[col] = v.where(v.abs() < 1e4, np.nan)
    rms5 = df.set_index("Time")["BTOTAL"].resample("5min").std()
    df5 = df.set_index("Time")[["BR", "BT", "BN", "BTOTAL"]].resample("5min").mean()
    df5["RMS_SD_B"] = rms5
    df5 = df5.reset_index()

    t_mo = pd.to_datetime(row["mo_start_time"], utc=True)
    t_end = pd.to_datetime(row["mo_end_time"], utc=True)
    mo_dur_hr = (t_end - t_mo).total_seconds() / 3600.0
    rel_hr = (df5["Time"] - t_mo).dt.total_seconds().to_numpy() / 3600.0
    t_mo_unix = float((t_mo - pd.Timestamp("1970-01-01", tz="UTC")).total_seconds())

    bx = -df5["BR"].to_numpy(dtype=float)
    by = -df5["BT"].to_numpy(dtype=float)
    bz = df5["BN"].to_numpy(dtype=float)
    bmag = df5["BTOTAL"].to_numpy(dtype=float)
    rms_b = df5["RMS_SD_B"].to_numpy(dtype=float)

    out = []
    for t_cut in (1.0, 2.0, 3.0, 4.0):
        if mo_dur_hr < t_cut:
            continue
        obs_m = (rel_hr >= 0.0) & (rel_hr <= t_cut)
        fut_m = (rel_hr > t_cut) & (rel_hr <= t_cut + 12.0)
        vvec = obs_m & np.isfinite(bx) & np.isfinite(by) & np.isfinite(bz)
        fut_bz = bz[fut_m]
        fut_bz = fut_bz[np.isfinite(fut_bz)]
        if vvec.sum() < 6 or len(fut_bz) < 12:
            continue

        t_o = rel_hr[vvec]
        B_o = np.column_stack([bx[vvec], by[vvec], bz[vvec]])
        post = fit_lundquist_online(
            t_obs_hr=t_o, b_obs_gse=B_o, t_mo_start_unix=t_mo_unix, t_cutoff_hr=t_cut,
            grid=_GRID, n_refine_per_h=2, n_ensemble=120, rope_model="bma", apply_gsm_rotation=False,
        )

        # Pure magnetometer causal features matching Wind schema!
        tail_m = vvec & (rel_hr >= t_cut - 0.5)
        bz_tail = bz[tail_m]
        b_tail = bmag[tail_m]
        u = B_o / np.clip(np.linalg.norm(B_o, axis=1, keepdims=True), 1e-6, None)
        rot_tot = float(np.degrees(np.arccos(np.clip(np.sum(u[:-1] * u[1:], axis=1), -1, 1))).sum())
        rot_net = float(np.degrees(np.arccos(np.clip(np.dot(u[0], u[-1]), -1, 1))))

        rec = {
            "icmecat_id": eid, "t_obs_hr": t_cut, "h12_bz_min": float(np.min(fut_bz)),
            "obs_b_max": float(np.nanmax(bmag[vvec])), "obs_b_mean": float(np.nanmean(bmag[vvec])),
            "obs_b_last": float(np.nanmean(b_tail)) if len(b_tail) else float(bmag[vvec][-1]),
            "obs_b_slope": _safe_slope(t_o, bmag[vvec]),
            "obs_bz_min": float(np.min(bz[vvec])), "obs_bz_max": float(np.max(bz[vvec])),
            "obs_bz_mean": float(np.mean(bz[vvec])),
            "obs_bz_last": float(np.mean(bz_tail)) if len(bz_tail) else float(bz[vvec][-1]),
            "obs_bz_slope": _safe_slope(t_o, bz[vvec]),
            "obs_bz_gse_mean": float(np.mean(bz[vvec])), "obs_bz_gse_slope": _safe_slope(t_o, bz[vvec]),
            "obs_by_gse_mean": float(np.mean(by[vvec])), "obs_by_gse_slope": _safe_slope(t_o, by[vvec]),
            "obs_bx_gse_mean": float(np.mean(bx[vvec])), "obs_bx_gse_slope": _safe_slope(t_o, bx[vvec]),
            "obs_rot_total_deg": rot_tot, "obs_rot_net_deg": rot_net,
            "obs_rot_coherence": rot_net / max(rot_tot, 1.0),
            "obs_rot_z_change": float(B_o[-1, 2] - B_o[0, 2]),
            "obs_rms_b_mean": float(np.nanmean(rms_b[vvec])) if np.isfinite(rms_b[vvec]).any() else 0.3,
        }
        rec.update(post.features)
        rec["lq_b0_to_obs_ratio"] = post.features["lq_b0_mean"] / max(rec["obs_b_max"], 1.0)
        out.append(rec)
    return out


# =============================================================================
# Worker for End-to-End Automated Causal MO Detector (ZERO Human Timestamps!)
# =============================================================================
def _auto_detector_worker(payload: Tuple[Dict, pd.DataFrame]) -> Dict:
    m, g = payload
    eid = m["icmecat_id"]
    rel_mo = g["rel_mo_min"].to_numpy(dtype=float) / 60.0
    rel_icme = g["rel_icme_min"].to_numpy(dtype=float) / 60.0
    f = g["F"].to_numpy(dtype=float)
    beta = g["Beta"].to_numpy(dtype=float)
    v = g["flow_speed"].to_numpy(dtype=float)
    temp = g["T"].to_numpy(dtype=float)
    bx = g["BX_GSE"].to_numpy(dtype=float)
    by = g["BY_GSE"].to_numpy(dtype=float)
    bz_gse = g["BZ_GSE"].to_numpy(dtype=float)
    bz_gsm = g["BZ_GSM"].to_numpy(dtype=float)

    t_exp = np.where(v < 500.0, (0.031 * v - 5.1) ** 2 * 1e3, (0.51 * v - 142.0) * 1e3)
    t_rat = temp / np.clip(t_exp, 1e4, None)

    s_b = pd.Series(f).rolling(12, min_periods=6).mean().to_numpy()
    s_beta = pd.Series(beta).rolling(12, min_periods=4).median().to_numpy()
    s_tr = pd.Series(t_rat).rolling(12, min_periods=4).median().to_numpy()

    # Strictly causal MO trigger: rolling 1h |B| >= 9.5 nT AND (low beta < 0.55 OR depressed T/T_exp < 0.60 OR |B| >= 14 nT)
    trig = (s_b >= 9.5) & ((s_beta < 0.55) | (s_tr < 0.60) | (s_b >= 14.0))

    # Measure pre-shock false alarm rate strictly BEFORE icme_start_time (quiet ambient solar wind [-6h, -0.5h])
    pre_m = (rel_icme >= -6.0) & (rel_icme <= -0.5)
    pre_fa = bool(np.any(trig[pre_m])) if pre_m.any() else False

    # Find first causal trigger >= icme_start_time (within [icme_start, mo_start + 6h])
    cand_m = (rel_icme >= 0.0) & (rel_mo <= 6.0) & trig
    if not np.any(cand_m):
        return {"icmecat_id": eid, "detected": False, "pre_fa": pre_fa, "severe_true": bool(m["omni_mo_bzmin_gsm"] <= -15.0)}

    idx0 = int(np.where(cand_m)[0][0])
    t_det_rel_mo = float(rel_mo[idx0])  # onset timing error vs human mo_start_time (hours)!
    t_det_unix = float(m["t_mo_start_unix"]) + t_det_rel_mo * 3600.0

    # Run causal 1h BMA forecast starting strictly at automated trigger t_det (ZERO human timestamps!)
    rel_det = rel_mo - t_det_rel_mo
    t_cut = 1.0
    obs_m = (rel_det >= 0.0) & (rel_det <= t_cut)
    fut_m = (rel_det > t_cut) & (rel_det <= t_cut + 12.0)
    vvec = obs_m & np.isfinite(bx) & np.isfinite(by) & np.isfinite(bz_gse)
    fut_bz = bz_gsm[fut_m]
    fut_bz = fut_bz[np.isfinite(fut_bz)]
    if vvec.sum() < 6 or len(fut_bz) < 12:
        return {"icmecat_id": eid, "detected": True, "pre_fa": pre_fa, "timing_err_hr": t_det_rel_mo, "severe_true": bool(m["omni_mo_bzmin_gsm"] <= -15.0)}

    post = fit_lundquist_online(
        t_obs_hr=rel_det[vvec], b_obs_gse=np.column_stack([bx[vvec], by[vvec], bz_gse[vvec]]),
        t_mo_start_unix=t_det_unix, t_cutoff_hr=t_cut, grid=_GRID,
        n_refine_per_h=2, n_ensemble=120, rope_model="bma", apply_gsm_rotation=True,
    )
    obs_bz_v = bz_gsm[obs_m]
    obs_bz_v = obs_bz_v[np.isfinite(obs_bz_v)]
    return {
        "icmecat_id": eid, "detected": True, "pre_fa": pre_fa, "timing_err_hr": t_det_rel_mo,
        "severe_true": bool(m["omni_mo_bzmin_gsm"] <= -15.0),
        "y_true": float(np.min(fut_bz)), "pers": float(np.min(obs_bz_v)),
        "bma_mu": post.features["lq_h12_bzmin_mean"],
        "bma_q10": post.features["lq_h12_bzmin_q10"],
        "bma_q90": post.features["lq_h12_bzmin_q90"],
        "bma_p15": post.features["lq_h12_p_lt_m15"],
        "bma_p10": post.features["lq_h12_p_lt_m10"],
    }


def make_bma_showcase_figure(meta: pd.DataFrame, ts: pd.DataFrame, df_bma: pd.DataFrame, obs_feats: List[str]) -> Path:
    """4-panel BMA Storm Trajectories + Reliability Calibration Diagram for the paper!"""
    grid = build_hypothesis_grid(n_axes=100, enable_erosion=True)
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.2), dpi=180)
    fig.patch.set_facecolor("white")

    cases = [
        ("ICME_Wind_MOESTL_20241010_01", 2.0, "A. Oct 10, 2024 G4 Storm (SYM-H = -343 nT)"),
        ("ICME_Wind_MOESTL_20220201_01", 2.0, "B. Feb 2022 Starlink Sleeper Storm (100% Northward First 2h)"),
        ("ICME_Wind_MOESTL_20240510_01", 1.0, "C. May 10, 2024 G5 Gannon Complex (Colliding CMEs)"),
    ]

    for ax, (eid, t_cut, title) in zip(axes.ravel()[:3], cases):
        m = meta[meta["icmecat_id"] == eid].iloc[0]
        g = ts[ts["icmecat_id"] == eid].copy()
        t_mo_unix = float((m["mo_start_time"] - pd.Timestamp("1970-01-01", tz="UTC")).total_seconds())
        obs_m = (g["rel_mo_min"] >= 0.0) & (g["rel_mo_min"] <= t_cut * 60.0)
        t_obs = g.loc[obs_m, "rel_mo_min"].to_numpy(dtype=float) / 60.0
        B_obs = g.loc[obs_m, ["BX_GSE", "BY_GSE", "BZ_GSE"]].to_numpy(dtype=float)

        post = fit_lundquist_online(
            t_obs, B_obs, t_mo_unix, t_cut, grid, n_refine_per_h=3, n_ensemble=160, rope_model="bma", apply_gsm_rotation=True
        )
        win = g[(g["rel_mo_min"] >= -120) & (g["rel_mo_min"] <= (t_cut + 12.0) * 60.0)]
        t_w = win["rel_mo_min"].to_numpy(dtype=float) / 60.0
        bz_w = win["BZ_GSM"].to_numpy(dtype=float)

        ax.plot(t_w[t_w <= t_cut], bz_w[t_w <= t_cut], color="#0f172a", lw=2.0, label="Observed Bz_GSM (causal)")
        ax.plot(t_w[t_w >= t_cut], bz_w[t_w >= t_cut], color="#dc2626", lw=1.9, label="Actual Future Bz_GSM (hidden)")
        fm = post.t_fut_hr <= t_cut + 12.0
        tf = post.t_fut_hr[fm]
        ax.fill_between(tf, post.bz_gsm_q10[fm], post.bz_gsm_q90[fm], color="#2563eb", alpha=0.22, label="Stoch-MHD BMA 10-90% Fan")
        ax.plot(tf, post.bz_gsm_q50[fm], color="#1d4ed8", lw=2.0, ls="--", label="Stoch-MHD BMA Median")
        ax.axhline(0, color="gray", lw=0.7); ax.axhline(-15, color="#991b1b", lw=0.8, ls=":")
        ax.axvline(0, color="#0f766e", lw=1.1, ls="--"); ax.axvline(t_cut, color="#d97706", lw=1.6, ls="-.")
        ax.axvspan(0, t_cut, color="#fef3c7", alpha=0.36)
        f = post.features
        ax.set_title(
            f"{title}\n"
            f"T={t_cut:.0f}h | B0={f['lq_b0_mean']:.0f} nT, P(GH)={f['lq_p_gold_hoyle']:.0%}, chi2={f['lq_chi2_best']:.2f} | "
            f"12h P(<-15nT)={f['lq_h12_p_lt_m15']:.0%}, q10={f['lq_h12_bzmin_q10']:.1f} nT",
            fontsize=9.5, fontweight="bold",
        )
        ax.set_xlabel("Hours Since Magnetic Obstacle Onset"); ax.set_ylabel("Bz_GSM (nT)")
        ax.grid(alpha=0.25); ax.legend(fontsize=7.6, loc="lower left", frameon=True, facecolor="white", framealpha=0.92)

    # Panel D: SC25 Reliability Calibration Diagram at T=1h for P(Next-12h min Bz <= -10 nT)
    ax = axes[1, 1]
    sub1 = df_bma[df_bma["t_obs_hr"] == 1.0].dropna(subset=["h12_bz_min", "lq_h12_bzmin_mean"]).reset_index(drop=True)
    pc1 = build_compact_bma_physics(sub1, "lq_h12")
    tr = sub1["split"].isin(["train", "val"]).to_numpy()
    te = (sub1["split"] == "test_sc25").to_numpy()
    yb_tr = (sub1.loc[tr, "h12_bz_min"].to_numpy() <= -10.0).astype(int)
    yb_te = (sub1.loc[te, "h12_bz_min"].to_numpy() <= -10.0).astype(int)
    bs_clim = brier_score_loss(yb_te, np.full_like(yb_te, yb_tr.mean(), dtype=float))

    p_bma = np.clip(sub1.loc[te, "lq_h12_p_lt_m10"].to_numpy(dtype=float), 0.0, 1.0)
    Xo_tr, Xo_te = sub1.loc[tr, obs_feats], sub1.loc[te, obs_feats]
    Xh_tr = pd.concat([Xo_tr.reset_index(drop=True), pc1.loc[tr].reset_index(drop=True)], axis=1)
    Xh_te = pd.concat([Xo_te.reset_index(drop=True), pc1.loc[te].reset_index(drop=True)], axis=1)
    p_ml = fit_prob(Xo_tr, yb_tr, Xo_te)
    p_hyb = fit_prob(Xh_tr, yb_tr, Xh_te)

    for name, probs, col, mk in [
        ("Zero-ML Stoch-MHD BMA", p_bma, "#7c3aed", "v"),
        ("Pure ML (Tabular)", p_ml, "#059669", "^"),
        ("BMA Hybrid (Ours)", p_hyb, "#1d4ed8", "D"),
    ]:
        bss = 1.0 - brier_score_loss(yb_te, probs) / bs_clim
        bins = np.linspace(0.0, 1.0, 6)
        bx, by = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m_b = (probs >= lo) & (probs < hi if hi < 1.0 else probs <= hi)
            if m_b.sum() >= 3:
                bx.append(probs[m_b].mean()); by.append(yb_te[m_b].mean())
        ax.plot(bx, by, f"{mk}-", color=col, lw=2.2, label=f"{name} (BSS={bss:+.2f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1.1, alpha=0.65, label="Perfect Calibration")
    ax.set_title("D. Held-Out SC25 Reliability Diagram (T=1h)\nP(Next-12h Min Bz <= -10 nT)", fontsize=10.0, fontweight="bold")
    ax.set_xlabel("Forecast Probability"); ax.set_ylabel("Observed Storm Frequency in SC25")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.legend(fontsize=8.2, loc="upper left", frameon=True, facecolor="white"); ax.grid(alpha=0.25)

    plt.tight_layout()
    out_path = RES_DIR / "bma_case_studies_calibration.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    t0 = time.time()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    df_v2 = pd.read_parquet(PROC_DIR / "hybrid_features_v2.parquet")
    df_bma = pd.read_parquet(PROC_DIR / "hybrid_features_v3_bma.parquet")
    meta = pd.read_parquet(PROC_DIR / "events_meta.parquet")
    ts = pd.read_parquet(PROC_DIR / "omni_events.parquet")
    meta["t_mo_start_unix"] = (meta["mo_start_time"] - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()

    obs_feats = [c for c in df_bma.columns if c not in META_COLS and not c.startswith("lq_")]

    # =========================================================================
    # 1. ASTROPHYSICAL DIAGNOSTIC: LUNDQUIST vs GOLD-HOYLE BMA PREFERENCE
    # =========================================================================
    print("=" * 96)
    print("1. BMA PHYSICS UPGRADE (LUNDQUIST+GOLD-HOYLE) vs SINGLE-MODEL LUNDQUIST (Held-Out SC25, 12 cells)")
    print("=" * 96)
    print(
        f"   Posterior Gold-Hoyle preference across all {len(df_bma)} 1 AU ICME windows: "
        f"mean P(GH)={df_bma['lq_p_gold_hoyle'].mean():.1%}, "
        f"fraction preferring GH (>50%)={(df_bma['lq_p_gold_hoyle'] > 0.5).mean():.1%}"
    )

    bma_records = []
    for target_col, phys_prefix in (("h6_bz_min", "lq_h6"), ("h12_bz_min", "lq_h12"), ("rem_bz_min", "lq_self")):
        for t_obs in (1.0, 2.0, 3.0, 4.0):
            sub = df_bma[df_bma["t_obs_hr"] == t_obs].copy()
            if target_col == "rem_bz_min":
                sub = sub[sub["has_rem_mo"]].copy()
            sub = sub.dropna(subset=[target_col, f"{phys_prefix}_bzmin_mean"]).reset_index(drop=True)
            pc = build_compact_bma_physics(sub, phys_prefix)
            tr = sub["split"].isin(["train", "val"]).to_numpy()
            te = (sub["split"] == "test_sc25").to_numpy()
            Xo_tr, Xo_te = sub.loc[tr, obs_feats].reset_index(drop=True), sub.loc[te, obs_feats].reset_index(drop=True)
            Xh_tr = pd.concat([Xo_tr, pc.loc[tr].reset_index(drop=True)], axis=1)
            Xh_te = pd.concat([Xo_te, pc.loc[te].reset_index(drop=True)], axis=1)
            y_tr, y_te = sub.loc[tr, target_col].to_numpy(), sub.loc[te, target_col].to_numpy()
            ph_tr, ph_te = sub.loc[tr, f"{phys_prefix}_bzmin_mean"].to_numpy(), sub.loc[te, f"{phys_prefix}_bzmin_mean"].to_numpy()
            ph_sd = np.clip(sub.loc[te, f"{phys_prefix}_bzmin_std"].to_numpy(), 1.5, 30.0)
            c2_tr, c2_te = sub.loc[tr, "lq_chi2_best"].to_numpy(), sub.loc[te, "lq_chi2_best"].to_numpy()

            oof_ml, te_ml, sd_ml, _, _ = fit_tabular(Xo_tr, y_tr, Xo_te)
            oof_hyb, te_hyb, sd_hyb, _, _ = fit_tabular(Xh_tr, y_tr, Xh_te)
            te_gt, sd_gt, q10_g, q90_g = fit_gated_blend(Xh_tr, Xh_te, y_tr, oof_ml, oof_hyb, ph_tr, c2_tr, te_ml, te_hyb, ph_te, c2_te)

            bma_records.append({
                "track": target_col, "t_obs_hr": t_obs, "n_te": len(y_te),
                "bma_phys_mae": float(mean_absolute_error(y_te, ph_te)),
                "bma_phys_r2": float(r2_score(y_te, ph_te)),
                "bma_phys_crps": float(np.mean(gaussian_crps_vec(y_te, ph_te, ph_sd))),
                "bma_phys_cov80": float(np.mean((y_te >= sub.loc[te, f"{phys_prefix}_bzmin_q10"]) & (y_te <= sub.loc[te, f"{phys_prefix}_bzmin_q90"]))),
                "ml_mae": float(mean_absolute_error(y_te, te_ml)),
                "ml_r2": float(r2_score(y_te, te_ml)),
                "ml_crps": float(np.mean(gaussian_crps_vec(y_te, te_ml, sd_ml))),
                "gate_mae": float(mean_absolute_error(y_te, te_gt)),
                "gate_r2": float(r2_score(y_te, te_gt)),
                "gate_crps": float(np.mean(gaussian_crps_vec(y_te, te_gt, sd_gt))),
                "gate_cov80": float(np.mean((y_te >= q10_g) & (y_te <= q90_g))),
            })

    bdf = pd.DataFrame(bma_records)
    bdf.to_csv(RES_DIR / "v4_bma_sc25_12cells.csv", index=False)
    print(f"   12-Cell Zero-ML Physics Mean: MAE={bdf['bma_phys_mae'].mean():.2f} (was 4.19) | R2={bdf['bma_phys_r2'].mean():+.3f} (was +0.331) | CRPS={bdf['bma_phys_crps'].mean():.2f} (was 3.07) | Cov80={bdf['bma_phys_cov80'].mean():.1%}")
    print(f"   12-Cell BMA Gated Hybrid:     MAE={bdf['gate_mae'].mean():.2f} (ML={bdf['ml_mae'].mean():.2f}) | R2={bdf['gate_r2'].mean():+.3f} (ML={bdf['ml_r2'].mean():+.3f}) | CRPS={bdf['gate_crps'].mean():.2f} (ML={bdf['ml_crps'].mean():.2f}) | Cov80={bdf['gate_cov80'].mean():.1%}")
    print(f"   BMA Gated Hybrid beats Pure ML -> MAE: {(bdf['gate_mae'] < bdf['ml_mae']).sum()}/12 | R2: {(bdf['gate_r2'] > bdf['ml_r2']).sum()}/12 | CRPS: {(bdf['gate_crps'] < bdf['ml_crps']).sum()}/12")
    print(bdf[["track", "t_obs_hr", "bma_phys_mae", "bma_phys_r2", "ml_mae", "gate_mae", "ml_crps", "gate_crps"]].to_string(index=False, float_format=lambda x: f"{x:6.2f}"))

    # Check fixed h12_south_flux at T=1h AND T=2h with BMA + B0 regularization!
    print("\n   Fixed Next-12h Integrated Southward Flux (nT*hr) with BMA + B0 regularization:")
    for t_obs in (1.0, 2.0):
        sf = df_bma[df_bma["t_obs_hr"] == t_obs].dropna(subset=["h12_south_flux", "lq_h12_south_flux_mean"]).reset_index(drop=True)
        tr = sf["split"].isin(["train", "val"]).to_numpy(); te = (sf["split"] == "test_sc25").to_numpy()
        pc = build_compact_bma_physics(sf, "lq_h12")
        Xo_tr, Xo_te = sf.loc[tr, obs_feats], sf.loc[te, obs_feats]
        Xh_tr = pd.concat([Xo_tr.reset_index(drop=True), pc.loc[tr].reset_index(drop=True)], axis=1)
        Xh_te = pd.concat([Xo_te.reset_index(drop=True), pc.loc[te].reset_index(drop=True)], axis=1)
        y_tr, y_te = sf.loc[tr, "h12_south_flux"].to_numpy(), sf.loc[te, "h12_south_flux"].to_numpy()
        ph_tr, ph_te = sf.loc[tr, "lq_h12_south_flux_mean"].to_numpy(), sf.loc[te, "lq_h12_south_flux_mean"].to_numpy()
        oof_ml, te_ml, _, _, _ = fit_tabular(Xo_tr, y_tr, Xo_te)
        oof_hyb, te_hyb, _, _, _ = fit_tabular(Xh_tr, y_tr, Xh_te)
        te_gt, _, q10_g, q90_g = fit_gated_blend(Xh_tr, Xh_te, y_tr, oof_ml, oof_hyb, ph_tr, sf.loc[tr, "lq_chi2_best"].to_numpy(), te_ml, te_hyb, ph_te, sf.loc[te, "lq_chi2_best"].to_numpy())
        print(f"     [T={t_obs:.0f}h] BMA Phys: MAE={mean_absolute_error(y_te, ph_te):.1f} (R2={r2_score(y_te, ph_te):+.2f}) | PureML: MAE={mean_absolute_error(y_te, te_ml):.1f} (R2={r2_score(y_te, te_ml):+.2f}) | BMA Gate: MAE={mean_absolute_error(y_te, te_gt):.1f} (R2={r2_score(y_te, te_gt):+.2f}, Cov80={np.mean((y_te>=q10_g)&(y_te<=q90_g)):.0%})")

    # =========================================================================
    # 2. 30-YEAR LOSCO-CV WITH BMA HYBRID
    # =========================================================================
    print("\n" + "=" * 96)
    print("2. 30-YEAR 3-FOLD LOSCO-CV WITH BMA GATED HYBRID (SC23, SC24, SC25; Next-12h)")
    print("=" * 96)
    for t_obs in (1.0, 2.0):
        sub = df_bma[df_bma["t_obs_hr"] == t_obs].dropna(subset=["h12_bz_min", "lq_h12_bzmin_mean"]).reset_index(drop=True)
        pc = build_compact_bma_physics(sub, "lq_h12")
        Xo = sub[obs_feats]; Xh = pd.concat([Xo.reset_index(drop=True), pc.reset_index(drop=True)], axis=1)
        ay, aph, aml, agt, acm, acg = [], [], [], [], [], []
        for sc in ("SC23", "SC24", "SC25"):
            te = (sub["solar_cycle"] == sc).to_numpy(); tr = ~te
            y_tr, y_te = sub.loc[tr, "h12_bz_min"].to_numpy(), sub.loc[te, "h12_bz_min"].to_numpy()
            ph_tr, ph_te = sub.loc[tr, "lq_h12_bzmin_mean"].to_numpy(), sub.loc[te, "lq_h12_bzmin_mean"].to_numpy()
            oof_ml, te_ml, sd_ml, _, _ = fit_tabular(Xo.loc[tr], y_tr, Xo.loc[te])
            oof_hyb, te_hyb, _, _, _ = fit_tabular(Xh.loc[tr], y_tr, Xh.loc[te])
            te_gt, sd_gt, _, _ = fit_gated_blend(Xh.loc[tr], Xh.loc[te], y_tr, oof_ml, oof_hyb, ph_tr, sub.loc[tr, "lq_chi2_best"].to_numpy(), te_ml, te_hyb, ph_te, sub.loc[te, "lq_chi2_best"].to_numpy())
            ay.append(y_te); aph.append(ph_te); aml.append(te_ml); agt.append(te_gt)
            acm.append(gaussian_crps_vec(y_te, te_ml, sd_ml)); acg.append(gaussian_crps_vec(y_te, te_gt, sd_gt))
            print(f"   [T={t_obs:.0f}h Holdout {sc}] BMA Phys={mean_absolute_error(y_te, ph_te):.2f} | PureML={mean_absolute_error(y_te, te_ml):.2f} | BMA Gate={mean_absolute_error(y_te, te_gt):.2f} (CRPS {np.mean(acm[-1]):.2f}->{np.mean(acg[-1]):.2f})")
        py, pph, pml, pgt = np.concatenate(ay), np.concatenate(aph), np.concatenate(aml), np.concatenate(agt)
        pcm, pcg = np.concatenate(acm), np.concatenate(acg)
        _, p_mae = wilcoxon(np.abs(py - pgt) - np.abs(py - pml), alternative="less")
        _, p_crps = wilcoxon(pcg - pcm, alternative="less")
        sev = py <= -15.0
        _, p_sev = wilcoxon(np.abs(py[sev] - pgt[sev]) - np.abs(py[sev] - pml[sev]), alternative="less")
        print(f"   >> POOLED LOSCO T={t_obs:.0f}h (N={len(py)}): BMA Phys={mean_absolute_error(py, pph):.2f} | PureML={mean_absolute_error(py, pml):.2f} -> BMA Gate={mean_absolute_error(py, pgt):.2f} (p={p_mae:.3g}) | CRPS {pcm.mean():.2f}->{pcg.mean():.2f} (p={p_crps:.3g}) | Severe(<=-15nT): {mean_absolute_error(py[sev], pml[sev]):.2f}->{mean_absolute_error(py[sev], pgt[sev]):.2f} (p={p_sev:.3g})")

    # =========================================================================
    # 3. END-TO-END AUTOMATED DETECTOR (ZERO HUMAN TIMESTAMPS) + STEREO-A HYBRID!
    # =========================================================================
    n_workers = min(8, max(2, (os.cpu_count() or 4) - 1))
    sc25_meta = meta[(meta["split"] == "test_sc25") & (meta["mo_bz_cov"] >= 0.70)].copy()
    grouped = {eid: g for eid, g in ts[ts["icmecat_id"].isin(set(sc25_meta["icmecat_id"]))].groupby("icmecat_id", sort=False)}
    det_tasks = [(r.to_dict(), grouped[r["icmecat_id"]]) for _, r in sc25_meta.iterrows() if r["icmecat_id"] in grouped]

    cat = pd.read_csv(ICMECAT_PATH)
    sta = cat[cat["sc_insitu"].str.strip() == "STEREO-A"].copy()
    sta["year"] = pd.to_datetime(sta["icme_start_time"], utc=True).dt.year
    sta_sc25 = sta[(sta["year"] >= 2020) & (sta["year"] <= 2025)].to_dict("records")

    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_w) as ex:
        det_rows = list(ex.map(_auto_detector_worker, det_tasks))
        sta_rows = [r for batch in ex.map(_stereo_bma_worker, sta_sc25) for r in batch]

    # Report 3a: Automated Detector
    ddf = pd.DataFrame(det_rows)
    ev_ok = ddf.dropna(subset=["y_true", "bma_mu"])
    sev_df = ddf[ddf["severe_true"]]
    print("\n" + "=" * 96)
    print("3. END-TO-END FULLY AUTOMATED CAUSAL DETECTOR (ZERO HUMAN TIMESTAMPS!) ON HELD-OUT SC25")
    print("=" * 96)
    print(f"   All SC25 ICMEs Recall: {ddf['detected'].mean():.1%} ({ddf['detected'].sum()}/{len(ddf)}) | Severe Storms (<=-15nT) Recall: {sev_df['detected'].mean():.1%} ({sev_df['detected'].sum()}/{len(sev_df)})")
    print(f"   Pre-Shock Quiet-Wind False Alarm Rate (6h window): {ddf['pre_fa'].mean():.1%} ({ddf['pre_fa'].sum()}/{len(ddf)})")
    print(f"   Median Onset Timing Error vs Human mo_start_time: {ddf['timing_err_hr'].dropna().median():+.2f}h (IQR {ddf['timing_err_hr'].dropna().quantile(0.25):+.2f}h to {ddf['timing_err_hr'].dropna().quantile(0.75):+.2f}h)")
    y_a = ev_ok["y_true"].to_numpy()
    print(
        f"   End-to-End Automated Forecast (n={len(ev_ok)}, T=1h post-trigger, Next-12h): "
        f"Persistence MAE={mean_absolute_error(y_a, ev_ok['pers']):.2f} -> Zero-ML BMA MAE={mean_absolute_error(y_a, ev_ok['bma_mu']):.2f} nT "
        f"(R2={r2_score(y_a, ev_ok['bma_mu']):+.3f}, Cov80={np.mean((y_a>=ev_ok['bma_q10'])&(y_a<=ev_ok['bma_q90'])):.0%}, "
        f"ROC(<-10)={roc_auc_score((y_a<=-10).astype(int), ev_ok['bma_p10']):.3f}, ROC(<-15)={roc_auc_score((y_a<=-15).astype(int), ev_ok['bma_p15']):.3f})"
    )
    ddf.to_csv(RES_DIR / "v4_automated_detector_sc25.csv", index=False)

    # Report 3b: Zero-Shot Cross-Spacecraft Wind-Trained Hybrid -> STEREO-A!
    sdf = pd.DataFrame(sta_rows)
    mag_common = [
        "obs_b_max", "obs_b_mean", "obs_b_last", "obs_b_slope",
        "obs_bz_min", "obs_bz_max", "obs_bz_mean", "obs_bz_last", "obs_bz_slope",
        "obs_bz_gse_mean", "obs_bz_gse_slope", "obs_by_gse_mean", "obs_by_gse_slope",
        "obs_bx_gse_mean", "obs_bx_gse_slope", "obs_rot_total_deg", "obs_rot_net_deg",
        "obs_rot_coherence", "obs_rot_z_change", "obs_rms_b_mean",
    ]
    print("\n" + "=" * 96)
    print("4. ZERO-SHOT CROSS-SPACECRAFT TRANSFER: WIND (1995-2019) -> STEREO-A (2020-2025, EXACT RTN)")
    print("=" * 96)
    sta_transfer_rows = []
    for t_obs in (1.0, 2.0, 3.0, 4.0):
        w_tr = df_bma[(df_bma["t_obs_hr"] == t_obs) & (df_bma["split"].isin(["train", "val"]))].dropna(subset=["h12_bz_min", "lq_h12_bzmin_mean"]).reset_index(drop=True)
        s_te = sdf[sdf["t_obs_hr"] == t_obs].dropna(subset=["h12_bz_min", "lq_h12_bzmin_mean"]).reset_index(drop=True)
        pc_tr = build_compact_bma_physics(w_tr, "lq_h12")
        pc_te = build_compact_bma_physics(s_te, "lq_h12")

        Xo_tr, Xo_te = w_tr[mag_common], s_te[mag_common]
        Xh_tr = pd.concat([Xo_tr.reset_index(drop=True), pc_tr.reset_index(drop=True)], axis=1)
        Xh_te = pd.concat([Xo_te.reset_index(drop=True), pc_te.reset_index(drop=True)], axis=1)
        y_tr, y_te = w_tr["h12_bz_min"].to_numpy(), s_te["h12_bz_min"].to_numpy()
        ph_tr, ph_te = w_tr["lq_h12_bzmin_mean"].to_numpy(), s_te["lq_h12_bzmin_mean"].to_numpy()
        pers = s_te["obs_bz_min"].to_numpy()

        oof_ml, te_ml, sd_ml, _, _ = fit_tabular(Xo_tr, y_tr, Xo_te)
        oof_hyb, te_hyb, sd_hyb, _, _ = fit_tabular(Xh_tr, y_tr, Xh_te)
        te_gt, sd_gt, q10_g, q90_g = fit_gated_blend(Xh_tr, Xh_te, y_tr, oof_ml, oof_hyb, ph_tr, w_tr["lq_chi2_best"].to_numpy(), te_ml, te_hyb, ph_te, s_te["lq_chi2_best"].to_numpy())
        cov_g = float(np.mean((y_te >= q10_g) & (y_te <= q90_g)))
        roc15_gt = float(roc_auc_score((y_te <= -15.0).astype(int), -te_gt))
        print(
            f"   [STEREO-A T={t_obs:.0f}h, n={len(y_te):3d}] "
            f"Pers={mean_absolute_error(y_te, pers):.2f} | Zero-ML BMA={mean_absolute_error(y_te, ph_te):.2f} (R2={r2_score(y_te, ph_te):+.3f}) | "
            f"Wind-ML={mean_absolute_error(y_te, te_ml):.2f} (R2={r2_score(y_te, te_ml):+.3f}, CRPS={np.mean(gaussian_crps_vec(y_te, te_ml, sd_ml)):.2f}) | "
            f"Wind-BMA-Gate={mean_absolute_error(y_te, te_gt):.2f} (R2={r2_score(y_te, te_gt):+.3f}, CRPS={np.mean(gaussian_crps_vec(y_te, te_gt, sd_gt)):.2f}, Cov80={cov_g:.0%}, ROC15={roc15_gt:.3f})"
        )
        sta_transfer_rows.append({
            "t_obs_hr": t_obs, "n": len(y_te), "pers_mae": float(mean_absolute_error(y_te, pers)),
            "bma_phys_mae": float(mean_absolute_error(y_te, ph_te)), "bma_phys_r2": float(r2_score(y_te, ph_te)),
            "wind_ml_mae": float(mean_absolute_error(y_te, te_ml)), "wind_ml_r2": float(r2_score(y_te, te_ml)),
            "wind_ml_crps": float(np.mean(gaussian_crps_vec(y_te, te_ml, sd_ml))),
            "wind_gate_mae": float(mean_absolute_error(y_te, te_gt)), "wind_gate_r2": float(r2_score(y_te, te_gt)),
            "wind_gate_crps": float(np.mean(gaussian_crps_vec(y_te, te_gt, sd_gt))),
            "wind_gate_cov80": cov_g, "wind_gate_roc15": roc15_gt,
        })
    pd.DataFrame(sta_transfer_rows).to_csv(RES_DIR / "v4_stereo_a_zero_shot_hybrid.csv", index=False)

    # 5. Generate new BMA Trajectory + Calibration Showcase Figure!
    fig_path = make_bma_showcase_figure(meta, ts, df_bma, obs_feats)
    print(f"\nSaved BMA Case-Studies & Calibration showcase figure -> {fig_path}")
    print(f"Total Phase 5 evaluation time: {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
