#!/usr/bin/env python3
"""
Real-Time Operational L1 CME Bz Forecaster (NOAA SWPC DSCOVR/ACE Live Feed).

Connects directly to NOAA SWPC live solar wind magnetometer & plasma JSON feeds,
re-bins to 5-minute cadence, converts live GSM vectors to GSE via exact inverse
Hapgood (1992) rotation, detects active ICME magnetic obstacles (or runs in
manual/replay mode), and issues calibrated 6h & 12h southward Bz forecasts in ~150 ms
on Apple Silicon.

Usage:
  # Live NOAA SWPC L1 monitoring:
  python src/live_l1_monitor.py
  python src/live_l1_monitor.py --force-hours 2.0

  # Replay a historical Solar Cycle 25 storm as if live:
  python src/live_l1_monitor.py --replay ICME_Wind_MOESTL_20241010_01 --t-obs 2.0
  python src/live_l1_monitor.py --replay ICME_Wind_MOESTL_20220201_01 --t-obs 2.0
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, Optional, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")
warnings.filterwarnings("ignore", category=FutureWarning)

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

ROOT = Path("/Users/dan/.gemini/antigravity/scratch/cme-bz-forecast")
sys.path.insert(0, str(ROOT))

from src.lundquist import (
    build_hypothesis_grid,
    fit_lundquist_online,
    gse_to_gsm_angle_rad_from_unix,
)
from src.train_production_model import build_compact_physics_features

MODEL_PATH = ROOT / "models" / "production_forecaster.joblib"
PROC_DIR = ROOT / "data" / "processed"
RES_DIR = ROOT / "results"

NOAA_MAG_URL = "https://services.swpc.noaa.gov/json/rtsw/rtsw_mag_1m.json"
NOAA_PLASMA_URL = "https://services.swpc.noaa.gov/json/rtsw/rtsw_wind_1m.json"


def safe_slope(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 3:
        return np.nan
    xm, ym = x[m], y[m]
    dx = xm - xm.mean()
    den = float(np.dot(dx, dx))
    return float(np.dot(dx, ym - ym.mean()) / den) if den > 1e-9 else np.nan


def _stat(arr: np.ndarray, fn: str) -> float:
    v = arr[np.isfinite(arr)]
    if len(v) == 0:
        return np.nan
    return float(getattr(np, fn)(v))


def richardson_cane_t_exp(v_kms: np.ndarray) -> np.ndarray:
    """Expected ambient solar wind proton temperature T_exp(V) in K (Richardson & Cane 1995)."""
    return np.where(
        v_kms < 500.0,
        (0.031 * v_kms - 5.1) ** 2 * 1e3,
        (0.51 * v_kms - 142.0) * 1e3,
    )


def fetch_noaa_live_5min() -> pd.DataFrame:
    """Fetch live 1-minute NOAA SWPC RTSW L1 magnetometer & plasma JSON and re-bin to 5-min."""
    r_mag = requests.get(NOAA_MAG_URL, timeout=20)
    r_mag.raise_for_status()
    r_pls = requests.get(NOAA_PLASMA_URL, timeout=20)
    r_pls.raise_for_status()

    df_mag = pd.DataFrame(r_mag.json())
    df_pls = pd.DataFrame(r_pls.json())

    # Filter to active primary L1 spacecraft stream (DSCOVR / ACE / SWFO-L1)
    if "active" in df_mag.columns and df_mag["active"].any():
        df_mag = df_mag[df_mag["active"] == True].copy()
    if "active" in df_pls.columns and df_pls["active"].any():
        df_pls = df_pls[df_pls["active"] == True].copy()

    df_mag["Time"] = pd.to_datetime(df_mag["time_tag"], utc=True)
    df_pls["Time"] = pd.to_datetime(df_pls["time_tag"], utc=True)

    for c in ("bx_gse", "by_gse", "bz_gse", "bx_gsm", "by_gsm", "bz_gsm", "bt"):
        if c in df_mag.columns:
            df_mag[c] = pd.to_numeric(df_mag[c], errors="coerce")
    for c in ("proton_density", "proton_speed", "proton_temperature"):
        if c in df_pls.columns:
            df_pls[c] = pd.to_numeric(df_pls[c], errors="coerce")

    df_mag = df_mag.sort_values("Time").drop_duplicates("Time")
    df_pls = df_pls.sort_values("Time").drop_duplicates("Time")

    mag_cols = [c for c in ("bx_gse", "by_gse", "bz_gse", "bx_gsm", "by_gsm", "bz_gsm", "bt") if c in df_mag.columns]
    m5 = df_mag.set_index("Time")[mag_cols].resample("5min").mean()
    m5["RMS_SD_B"] = df_mag.set_index("Time")["bt"].resample("5min").std()
    p5 = df_pls.set_index("Time")[["proton_density", "proton_speed", "proton_temperature"]].resample("5min").mean()

    df = m5.join(p5, how="outer").reset_index().sort_values("Time").reset_index(drop=True)
    t_unix = (df["Time"] - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy()
    psi = gse_to_gsm_angle_rad_from_unix(t_unix)

    df["F"] = df["bt"]
    df["BY_GSM"] = df["by_gsm"]
    df["BZ_GSM"] = df["bz_gsm"]
    if "bx_gse" in df.columns and df["bx_gse"].notna().any():
        df["BX_GSE"] = df["bx_gse"]
        df["BY_GSE"] = df["by_gse"]
        df["BZ_GSE"] = df["bz_gse"]
    else:
        df["BX_GSE"] = df["bx_gsm"]
        df["BY_GSE"] = df["by_gsm"] * np.cos(psi) + df["bz_gsm"] * np.sin(psi)
        df["BZ_GSE"] = -df["by_gsm"] * np.sin(psi) + df["bz_gsm"] * np.cos(psi)

    df["flow_speed"] = df["proton_speed"]
    df["proton_density"] = df["proton_density"]
    df["T"] = df["proton_temperature"]
    df["Pressure"] = 1.6726e-6 * df["proton_density"] * (df["flow_speed"] ** 2)
    df["Beta"] = 3.47e-5 * df["proton_density"] * df["T"] / np.clip(df["F"] ** 2, 0.25, None)
    df["gse_to_gsm_rad"] = psi
    return df


def detect_icme_onset(df: pd.DataFrame) -> Tuple[bool, Optional[pd.Timestamp], str]:
    """
    Causal physical ICME Magnetic Obstacle detector on recent L1 5-min data:
      - Elevated magnetic field: rolling 1h mean |B| >= 9.5 nT
      - Low plasma beta (< 0.55) OR depressed proton temperature (T / T_exp < 0.60)
        OR strong-field fallback (|B| >= 14.0 nT, resilient to 100% SEP plasma dropouts)
    """
    d = df.copy()
    d["b_roll"] = d["F"].rolling(12, min_periods=6).mean()
    d["beta_roll"] = d["Beta"].rolling(12, min_periods=4).median()
    t_exp = richardson_cane_t_exp(d["flow_speed"].to_numpy(dtype=float))
    d["t_ratio"] = (d["T"].to_numpy(dtype=float) / np.clip(t_exp, 1e4, None))
    d["tr_roll"] = pd.Series(d["t_ratio"]).rolling(12, min_periods=4).median().to_numpy()

    is_mo = (d["b_roll"] >= 9.5) & ((d["beta_roll"] < 0.55) | (d["tr_roll"] < 0.60) | (d["b_roll"] >= 14.0))
    if bool(is_mo.iloc[-6:].any()):
        # Walk backward from end to find contiguous MO onset
        idx_true = np.where(is_mo.to_numpy())[0]
        last = idx_true[-1]
        start = last
        while start > 0 and (is_mo.iloc[start - 1] or (last - start < 6 and d["F"].iloc[start - 1] >= 9.0)):
            start -= 1
        t_onset = d["Time"].iloc[start]
        dur_so_far = (d["Time"].iloc[-1] - t_onset).total_seconds() / 3600.0
        return True, t_onset, f"ACTIVE ICME/MO DETECTED (started {t_onset.strftime('%Y-%m-%d %H:%MZ')}, {dur_so_far:.1f}h elapsed)"

    b_now = float(d["F"].dropna().iloc[-1]) if d["F"].notna().any() else np.nan
    bz_now = float(d["BZ_GSM"].dropna().iloc[-1]) if d["BZ_GSM"].notna().any() else np.nan
    v_now = float(d["flow_speed"].dropna().iloc[-1]) if d["flow_speed"].notna().any() else np.nan
    return False, None, f"QUIET / AMBIENT SOLAR WIND (|B|={b_now:.1f} nT, Bz={bz_now:+.1f} nT, V={v_now:.0f} km/s)"


def run_live_forecast(
    df: pd.DataFrame,
    t_mo_start: pd.Timestamp,
    t_now: pd.Timestamp,
    bundle: Dict,
    grid: Dict[str, np.ndarray],
    t_icme_start: Optional[pd.Timestamp] = None,
) -> Dict:
    """Run strictly causal Bayesian Lundquist + Coherence-Gated Hybrid inference."""
    t0 = time.time()
    elapsed_hr = (t_now - t_mo_start).total_seconds() / 3600.0
    # Snap to nearest trained horizon in {1, 2, 3, 4} hr
    t_obs_key = float(min((1.0, 2.0, 3.0, 4.0), key=lambda h: abs(h - elapsed_hr)))

    if t_icme_start is None:
        t_icme_start = t_mo_start - pd.Timedelta(hours=3)
    sheath_dur_hr = max(0.0, (t_mo_start - t_icme_start).total_seconds() / 3600.0)

    # Strictly causal slices <= t_now
    g = df[df["Time"] <= t_now].copy()
    pre = g[(g["Time"] < t_icme_start) & (g["Time"] >= t_icme_start - pd.Timedelta(hours=6))]
    sheath = g[(g["Time"] >= t_icme_start) & (g["Time"] < t_mo_start)]
    obs_mo = g[(g["Time"] >= t_mo_start) & (g["Time"] <= t_now)]

    t_hr = (obs_mo["Time"] - t_mo_start).dt.total_seconds().to_numpy(dtype=float) / 3600.0
    bx = obs_mo["BX_GSE"].to_numpy(dtype=float)
    by = obs_mo["BY_GSE"].to_numpy(dtype=float)
    bz_gse = obs_mo["BZ_GSE"].to_numpy(dtype=float)
    bz_gsm = obs_mo["BZ_GSM"].to_numpy(dtype=float)
    bmag = obs_mo["F"].to_numpy(dtype=float)
    v = obs_mo["flow_speed"].to_numpy(dtype=float)

    B_obs_gse = np.column_stack([bx, by, bz_gse])
    obs_v_slope = safe_slope(t_hr, v)
    t_mo_unix = float((t_mo_start - pd.Timestamp("1970-01-01", tz="UTC")).total_seconds())

    post = fit_lundquist_online(
        t_obs_hr=t_hr,
        b_obs_gse=B_obs_gse,
        t_mo_start_unix=t_mo_unix,
        t_cutoff_hr=max(elapsed_hr, 0.5),
        grid=grid,
        v_obs_slope=obs_v_slope,
        n_refine_per_h=3,
        n_ensemble=140,
        rope_model="bma",
    )

    tail = obs_mo[obs_mo["Time"] >= t_now - pd.Timedelta(minutes=30)]
    bz_valid = bz_gsm[np.isfinite(bz_gsm)]
    b_valid = bmag[np.isfinite(bmag)]
    obs_bz_last = _stat(tail["BZ_GSM"].to_numpy(dtype=float), "mean")
    if not np.isfinite(obs_bz_last) and len(bz_valid):
        obs_bz_last = float(bz_valid[-1])
    obs_b_last = _stat(tail["F"].to_numpy(dtype=float), "mean")
    if not np.isfinite(obs_b_last) and len(b_valid):
        obs_b_last = float(b_valid[-1])

    vvec = np.all(np.isfinite(B_obs_gse), axis=1) & (np.linalg.norm(B_obs_gse, axis=1) > 0.5)
    rot_total = rot_net = rot_coh = rot_z = np.nan
    if np.sum(vvec) >= 4:
        vm = B_obs_gse[vvec]
        u = vm / np.clip(np.linalg.norm(vm, axis=1, keepdims=True), 1e-6, None)
        rot_total = float(np.degrees(np.arccos(np.clip(np.sum(u[:-1] * u[1:], axis=1), -1, 1))).sum())
        rot_net = float(np.degrees(np.arccos(np.clip(np.dot(u[0], u[-1]), -1, 1))))
        rot_coh = rot_net / max(rot_total, 1.0)
        rot_z = float(vm[-1, 2] - vm[0, 2])

    psi_now = float(obs_mo["gse_to_gsm_rad"].dropna().iloc[-1]) if obs_mo["gse_to_gsm_rad"].notna().any() else 0.0
    doy = int(t_mo_start.day_of_year)
    t_mean = _stat(obs_mo["T"].to_numpy(dtype=float), "mean")
    beta_mean = _stat(obs_mo["Beta"].to_numpy(dtype=float), "mean")
    pre_v = _stat(pre["flow_speed"].to_numpy(dtype=float), "mean")
    obs_v_max = _stat(v, "max")

    row: Dict[str, float] = {
        "sheath_dur_hr": sheath_dur_hr,
        "pre_v_mean": pre_v,
        "pre_b_mean": _stat(pre["F"].to_numpy(dtype=float), "mean"),
        "pre_n_mean": _stat(pre["proton_density"].to_numpy(dtype=float), "mean"),
        "has_sheath": float(sheath_dur_hr > 0.25),
        "sheath_b_max": _stat(sheath["F"].to_numpy(dtype=float), "max"),
        "sheath_b_mean": _stat(sheath["F"].to_numpy(dtype=float), "mean"),
        "sheath_bz_min": _stat(sheath["BZ_GSM"].to_numpy(dtype=float), "min"),
        "sheath_bz_mean": _stat(sheath["BZ_GSM"].to_numpy(dtype=float), "mean"),
        "sheath_v_max": _stat(sheath["flow_speed"].to_numpy(dtype=float), "max"),
        "sheath_v_mean": _stat(sheath["flow_speed"].to_numpy(dtype=float), "mean"),
        "sheath_pdyn_max": _stat(sheath["Pressure"].to_numpy(dtype=float), "max"),
        "sheath_rms_b_mean": _stat(sheath["RMS_SD_B"].to_numpy(dtype=float), "mean"),
        "obs_b_max": _stat(bmag, "max"),
        "obs_b_mean": _stat(bmag, "mean"),
        "obs_b_last": obs_b_last,
        "obs_b_slope": safe_slope(t_hr, bmag),
        "obs_bz_min": _stat(bz_gsm, "min"),
        "obs_bz_max": _stat(bz_gsm, "max"),
        "obs_bz_mean": _stat(bz_gsm, "mean"),
        "obs_bz_last": obs_bz_last,
        "obs_bz_slope": safe_slope(t_hr, bz_gsm),
        "obs_bz_gse_mean": _stat(bz_gse, "mean"),
        "obs_bz_gse_slope": safe_slope(t_hr, bz_gse),
        "obs_by_gse_mean": _stat(by, "mean"),
        "obs_by_gse_slope": safe_slope(t_hr, by),
        "obs_by_gsm_mean": _stat(obs_mo["BY_GSM"].to_numpy(dtype=float), "mean"),
        "obs_bx_gse_mean": _stat(bx, "mean"),
        "obs_bx_gse_slope": safe_slope(t_hr, bx),
        "obs_rot_total_deg": rot_total,
        "obs_rot_net_deg": rot_net,
        "obs_rot_coherence": rot_coh,
        "obs_rot_z_change": rot_z,
        "obs_rms_b_mean": _stat(obs_mo["RMS_SD_B"].to_numpy(dtype=float), "mean"),
        "obs_v_max": obs_v_max,
        "obs_v_mean": _stat(v, "mean"),
        "obs_v_slope": obs_v_slope,
        "obs_n_mean": _stat(obs_mo["proton_density"].to_numpy(dtype=float), "mean"),
        "obs_t_log_mean": float(np.log10(max(t_mean, 1.0))) if np.isfinite(t_mean) else np.nan,
        "obs_beta_log_mean": float(np.log10(max(beta_mean, 1e-4))) if np.isfinite(beta_mean) else np.nan,
        "obs_pdyn_mean": _stat(obs_mo["Pressure"].to_numpy(dtype=float), "mean"),
        "dv_shock": obs_v_max - pre_v if (np.isfinite(obs_v_max) and np.isfinite(pre_v)) else np.nan,
        "psi_now_sin": float(np.sin(psi_now)),
        "psi_now_cos": float(np.cos(psi_now)),
        "doy_sin": float(np.sin(2.0 * np.pi * doy / 365.25)),
        "doy_cos": float(np.cos(2.0 * np.pi * doy / 365.25)),
    }
    row.update(post.features)
    row["lq_b0_to_obs_ratio"] = post.features["lq_b0_mean"] / max(float(row["obs_b_max"]) if np.isfinite(row["obs_b_max"]) else 5.0, 1.0)

    df_one = pd.DataFrame([row])
    obs_feats = bundle["obs_feats"]
    X_obs = df_one[obs_feats]

    forecasts = {}
    for target_col, label in (("h6_bz_min", "Next 6 Hours"), ("h12_bz_min", "Next 12 Hours")):
        m = bundle["models"][(target_col, t_obs_key)]
        phys_c = build_compact_physics_features(df_one, m["phys_prefix"])
        X_hyb = pd.concat([X_obs.reset_index(drop=True), phys_c.reset_index(drop=True)], axis=1)[m["hyb_cols"]]

        ml_p = float(np.mean([0.60 * r.predict(X_obs)[0] + 0.40 * g_m.predict(X_obs)[0] for r, g_m in m["ml_models"]]))
        hyb_p = float(np.mean([0.60 * r.predict(X_hyb)[0] + 0.40 * g_m.predict(X_hyb)[0] for r, g_m in m["hyb_models"]]))
        ph_p = float(post.features[f"{m['phys_prefix']}_bzmin_mean"])
        c2 = float(post.features["lq_chi2_best"])

        a0, a1, logit_a, logit_wm = m["gate_params"]
        alpha = 1.0 / (1.0 + np.exp(-logit_a))
        w_max = 0.5 / (1.0 + np.exp(-logit_wm))
        gate = 1.0 / (1.0 + np.exp(-(a0 - np.exp(a1) * c2)))
        wp = w_max * gate
        pred_mu = float(wp * ph_p + (1.0 - wp) * (alpha * hyb_p + (1.0 - alpha) * ml_p))

        raw_s = float(np.clip(np.exp(m["sig_reg"].predict(X_hyb)[0]) - 0.5, 1.5, 22.0))
        q10 = pred_mu + m["q10_mult"] * raw_s
        q90 = pred_mu + m["q90_mult"] * raw_s

        p_m10 = float(np.mean([0.55 * lr.predict_proba(X_hyb)[0, 1] + 0.45 * gb.predict_proba(X_hyb)[0, 1] for lr, gb in m["clf_m10"]]))
        p_m15 = float(np.mean([0.55 * lr.predict_proba(X_hyb)[0, 1] + 0.45 * gb.predict_proba(X_hyb)[0, 1] for lr, gb in m["clf_m15"]]))

        forecasts[target_col] = {
            "label": label,
            "pred_mu": pred_mu,
            "q10": float(q10),
            "q90": float(q90),
            "p_m10": p_m10,
            "p_m15": p_m15,
            "phys_mu": ph_p,
            "gate_weight": float(wp),
        }

    latency_ms = (time.time() - t0) * 1000.0
    return {
        "t_obs_used_hr": t_obs_key,
        "elapsed_hr": elapsed_hr,
        "latency_ms": latency_ms,
        "post": post,
        "row": row,
        "forecasts": forecasts,
    }


def alert_level(p15: float, p10: float) -> str:
    if p15 >= 0.50:
        return "SEVERE STORM WARNING (G3-G5 Risk)"
    if p15 >= 0.20 or p10 >= 0.60:
        return "MODERATE STORM WATCH (G2-G3 Risk)"
    if p10 >= 0.25:
        return "ELEVATED ACTIVITY (G1 Risk)"
    return "NOMINAL / LOW SOUTHWARD RISK"


def save_forecast_plot(
    df: pd.DataFrame,
    t_mo_start: pd.Timestamp,
    t_now: pd.Timestamp,
    out: Dict,
    title_prefix: str,
    save_path: Path,
    show_truth: bool = False,
) -> None:
    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=150)
    fig.patch.set_facecolor("white")

    rel_hr = (df["Time"] - t_mo_start).dt.total_seconds().to_numpy(dtype=float) / 3600.0
    t_cut = (t_now - t_mo_start).total_seconds() / 3600.0
    obs_m = (rel_hr >= -6.0) & (rel_hr <= t_cut)
    ax.plot(rel_hr[obs_m], df["BZ_GSM"].to_numpy()[obs_m], color="#0f172a", lw=2.0, label="Observed L1 Bz_GSM (causal)")
    ax.plot(rel_hr[obs_m], df["F"].to_numpy()[obs_m], color="#64748b", lw=1.1, alpha=0.6, label="Observed |B| (nT)")

    if show_truth:
        fut_m = (rel_hr >= t_cut) & (rel_hr <= t_cut + 12.0)
        ax.plot(rel_hr[fut_m], df["BZ_GSM"].to_numpy()[fut_m], color="#dc2626", lw=2.0, label="Actual Future Bz_GSM (hidden)")

    post = out["post"]
    fm = post.t_fut_hr <= t_cut + 12.0
    tf = post.t_fut_hr[fm]
    ax.fill_between(tf, post.bz_gsm_q10[fm], post.bz_gsm_q90[fm], color="#2563eb", alpha=0.22, label="Stoch-MHD 10–90% Trajectory Band")
    ax.plot(tf, post.bz_gsm_q50[fm], color="#1d4ed8", lw=2.0, ls="--", label="Stoch-MHD Median Trajectory")

    # Show Gated Hybrid 12h min Bz bar at right side
    f12 = out["forecasts"]["h12_bz_min"]
    ax.errorbar(
        [t_cut + 12.6],
        [f12["pred_mu"]],
        yerr=[[max(0.0, f12["pred_mu"] - f12["q10"])], [max(0.0, f12["q90"] - f12["pred_mu"])]],
        fmt="D",
        ms=7,
        color="#059669",
        ecolor="#059669",
        capsize=5,
        lw=2.0,
        label=f"Gated Hybrid 12h Min Bz: {f12['pred_mu']:.1f} nT [{f12['q10']:.1f}, {f12['q90']:.1f}]",
    )

    ax.axhline(0, color="gray", lw=0.8)
    ax.axhline(-10, color="#d97706", lw=0.9, ls=":")
    ax.axhline(-15, color="#dc2626", lw=1.0, ls=":")
    ax.axvline(0, color="#0f766e", lw=1.2, ls="--", label="MO Onset (t=0)")
    ax.axvline(t_cut, color="#d97706", lw=1.6, ls="-.", label=f"Now / Forecast Time (t={t_cut:.1f}h)")
    ax.axvspan(0, t_cut, color="#fef3c7", alpha=0.35)

    p = post.features
    ax.set_title(
        f"{title_prefix} | Latency: {out['latency_ms']:.0f} ms | B0={p['lq_b0_mean']:.0f} nT, chi2={p['lq_chi2_best']:.2f}\n"
        f"Next-12h Risk: P(Bz <= -10 nT) = {f12['p_m10']:.0%} | P(Bz <= -15 nT) = {f12['p_m15']:.0%} -> {alert_level(f12['p_m15'], f12['p_m10'])}",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.set_xlabel("Hours Since Magnetic Obstacle Onset")
    ax.set_ylabel("Magnetic Field (nT)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.0, loc="lower left", frameon=True, facecolor="white", framealpha=0.92)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, bbox_inches="tight")
    plt.close(fig)


def print_bulletin(header: str, out: Dict, truth_6h: Optional[float] = None, truth_12h: Optional[float] = None) -> None:
    p = out["post"].features
    r = out["row"]
    print("\n" + "=" * 82)
    print(f"  REAL-TIME L1 SPACE WEATHER FORECAST BULLETIN — {header}")
    print("=" * 82)
    print(f"  Observed Window: {out['elapsed_hr']:.2f}h (model horizon T={out['t_obs_used_hr']:.0f}h) | Inference Latency: {out['latency_ms']:.0f} ms")
    print(f"  Current Leading-Edge L1 State: |B|_max={r['obs_b_max']:.1f} nT | Bz_min={r['obs_bz_min']:+.1f} nT | Bz_now={r['obs_bz_last']:+.1f} nT | V={r['obs_v_mean']:.0f} km/s")
    print(f"  Inferred MHD Flux Rope (BMA): B0={p['lq_b0_mean']:.1f} nT | Erosion={p['lq_erode_mean']:.0%} | Est. Dur={p['lq_dur_mean']:.1f}h | P(RH)={p['lq_p_right_handed']:.0%} | P(GH)={p.get('lq_p_gold_hoyle', 0.5):.0%} | chi2={p['lq_chi2_best']:.2f}")
    print("-" * 82)
    for k, truth in (("h6_bz_min", truth_6h), ("h12_bz_min", truth_12h)):
        f = out["forecasts"][k]
        t_str = f"  | ACTUAL: {truth:+.1f} nT" if truth is not None else ""
        print(
            f"  {f['label']:13s} | Min Bz = {f['pred_mu']:+5.1f} nT  (80% PI: [{f['q10']:+5.1f}, {f['q90']:+5.1f}]) "
            f"| P(<=-10nT)={f['p_m10']:4.0%} | P(<=-15nT)={f['p_m15']:4.0%}{t_str}"
        )
    f12 = out["forecasts"]["h12_bz_min"]
    print("-" * 82)
    print(f"  STATUS: {alert_level(f12['p_m15'], f12['p_m10'])}")
    print("=" * 82)


def main() -> int:
    ap = argparse.ArgumentParser(description="Live NOAA SWPC L1 CME Bz Forecaster")
    ap.add_argument("--replay", type=str, default=None, help="ICMECAT event ID to replay (e.g. ICME_Wind_MOESTL_20241010_01)")
    ap.add_argument("--t-obs", type=float, default=2.0, help="Observation cutoff hours after MO onset (for replay or --force-hours)")
    ap.add_argument("--force-hours", type=float, default=None, help="Force forecast assuming MO onset N hours ago even during quiet wind")
    args = ap.parse_args()

    bundle = joblib.load(MODEL_PATH)
    grid = build_hypothesis_grid(n_axes=120)

    if args.replay:
        meta = pd.read_parquet(PROC_DIR / "events_meta.parquet")
        ts = pd.read_parquet(PROC_DIR / "omni_events.parquet")
        m = meta[meta["icmecat_id"] == args.replay].iloc[0]
        g = ts[ts["icmecat_id"] == args.replay].copy()
        # Shift OMNI timestamps back to L1 time consistently
        shift_td = pd.to_timedelta(float(m["median_timeshift_min"]), unit="m")
        g["Time"] = g["Time"] - shift_td
        t_mo = m["mo_start_time"]
        t_icme = m["icme_start_time"]
        t_now = t_mo + pd.Timedelta(hours=args.t_obs)

        out = run_live_forecast(g, t_mo, t_now, bundle, grid, t_icme_start=t_icme)
        h6_m = (g["Time"] > t_now) & (g["Time"] <= t_now + pd.Timedelta(hours=6))
        h12_m = (g["Time"] > t_now) & (g["Time"] <= t_now + pd.Timedelta(hours=12))
        t6 = float(g.loc[h6_m, "BZ_GSM"].min()) if g.loc[h6_m, "BZ_GSM"].notna().any() else None
        t12 = float(g.loc[h12_m, "BZ_GSM"].min()) if g.loc[h12_m, "BZ_GSM"].notna().any() else None

        print_bulletin(f"REPLAY {args.replay}", out, truth_6h=t6, truth_12h=t12)
        out_png = RES_DIR / f"replay_{args.replay}_t{int(args.t_obs)}h.png"
        save_forecast_plot(g, t_mo, t_now, out, f"REPLAY: {args.replay}", out_png, show_truth=True)
        print(f"Saved replay plot -> {out_png}")
        return 0

    # Live NOAA SWPC Mode
    df_live = fetch_noaa_live_5min()
    t_now = df_live["Time"].iloc[-1]
    is_active, t_onset, msg = detect_icme_onset(df_live)
    print(f"[NOAA SWPC LIVE @ {t_now.strftime('%Y-%m-%d %H:%MZ')}] {msg}")

    if not is_active and args.force_hours is None:
        print("No active ICME Magnetic Obstacle at L1 right now. Running diagnostic forecast on last 2.0h window (--force-hours 2.0)...")
        t_onset = t_now - pd.Timedelta(hours=2.0)
    elif args.force_hours is not None:
        t_onset = t_now - pd.Timedelta(hours=args.force_hours)

    out = run_live_forecast(df_live, t_onset, t_now, bundle, grid)
    print_bulletin(f"LIVE NOAA DSCOVR/L1 ({t_now.strftime('%Y-%m-%d %H:%MZ')})", out)
    out_png = RES_DIR / "live_l1_forecast.png"
    save_forecast_plot(df_live, t_onset, t_now, out, f"LIVE NOAA L1 ({t_now.strftime('%Y-%m-%d %H:%MZ')})", out_png, show_truth=False)
    print(f"Saved live L1 forecast plot -> {out_png}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
