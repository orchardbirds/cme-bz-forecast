#!/usr/bin/env python3
"""
Run online partial-window Bayesian Lundquist flux-rope fitting across all 550 Wind
ICMEs (1995-2025) at forecast horizons T_obs in {1h, 2h, 3h, 4h} after MO onset.

Extracts BOTH:
  - Strictly causal baseline features (ambient wind, sheath, leading MO kinematics & B)
  - Strictly causal Bayesian Lundquist posterior features (inferred core field B0,
    duration D, chirality P(H=+1), inclination |sin theta|, goodness-of-fit chi2,
    effective sample size, and projected future Bz_GSM quantiles & storm probabilities
    via exact analytical GSE -> GSM rotation)

Computes BOTH:
  - Operational real-time targets (zero knowledge of mo_end): next 6h & next 12h
  - Physics target: remaining magnetic obstacle (T_obs, mo_end]

Saves unified table to data/processed/hybrid_features.parquet.
"""

from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path("/Users/dan/.gemini/antigravity/scratch/cme-bz-forecast")
sys.path.insert(0, str(ROOT))

from src.lundquist import build_hypothesis_grid, fit_lundquist_online

PROC_DIR = ROOT / "data" / "processed"
CUTOFFS_HR = (1.0, 2.0, 3.0, 4.0)

# Worker-local grid cache
_GRID = None


def _init_worker() -> None:
    global _GRID
    _GRID = build_hypothesis_grid(n_axes=100, enable_erosion=True)


def safe_slope(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return np.nan
    xm, ym = x[mask], y[mask]
    dx = xm - xm.mean()
    denom = float(np.dot(dx, dx))
    if denom <= 1e-9:
        return np.nan
    return float(np.dot(dx, ym - ym.mean()) / denom)


def _stat(arr: np.ndarray, fn: str) -> float:
    v = arr[np.isfinite(arr)]
    if len(v) == 0:
        return np.nan
    if fn == "mean":
        return float(np.mean(v))
    if fn == "min":
        return float(np.min(v))
    if fn == "max":
        return float(np.max(v))
    if fn == "std":
        return float(np.std(v))
    return np.nan


def process_one_event(payload: Tuple[Dict, pd.DataFrame]) -> List[Dict]:
    meta_row, g = payload
    eid = meta_row["icmecat_id"]
    mo_dur_hr = float(meta_row["mo_dur_hr"])
    t_mo_start_unix = float(meta_row["t_mo_start_unix"])
    doy = int(meta_row["doy"])

    rel_mo_min = g["rel_mo_min"].to_numpy(dtype=np.float64)
    phase = g["phase"].to_numpy()
    bx = g["BX_GSE"].to_numpy(dtype=np.float64)
    by = g["BY_GSE"].to_numpy(dtype=np.float64)
    bz_gse = g["BZ_GSE"].to_numpy(dtype=np.float64)
    by_gsm = g["BY_GSM"].to_numpy(dtype=np.float64)
    bz_gsm = g["BZ_GSM"].to_numpy(dtype=np.float64)
    bmag = g["F"].to_numpy(dtype=np.float64)
    rms_b = g["RMS_SD_B"].to_numpy(dtype=np.float64)
    v = g["flow_speed"].to_numpy(dtype=np.float64)
    n_p = g["proton_density"].to_numpy(dtype=np.float64)
    temp = g["T"].to_numpy(dtype=np.float64)
    pdyn = g["Pressure"].to_numpy(dtype=np.float64)
    beta = g["Beta"].to_numpy(dtype=np.float64)
    psi = g["gse_to_gsm_rad"].to_numpy(dtype=np.float64)

    pre_m = phase == "pre_shock"
    sh_m = phase == "sheath"

    # Pre-shock & sheath causal summaries (independent of t_obs)
    pre_v_mean = _stat(v[pre_m], "mean")
    pre_b_mean = _stat(bmag[pre_m], "mean")
    pre_n_mean = _stat(n_p[pre_m], "mean")
    has_sheath = float(meta_row["sheath_dur_hr"] > 0.25)
    sheath_b_max = _stat(bmag[sh_m], "max")
    sheath_b_mean = _stat(bmag[sh_m], "mean")
    sheath_bz_min = _stat(bz_gsm[sh_m], "min")
    sheath_bz_mean = _stat(bz_gsm[sh_m], "mean")
    sheath_v_max = _stat(v[sh_m], "max")
    sheath_v_mean = _stat(v[sh_m], "mean")
    sheath_pdyn_max = _stat(pdyn[sh_m], "max")
    sheath_rms_b_mean = _stat(rms_b[sh_m], "mean")

    out_rows: List[Dict] = []

    for t_obs_hr in CUTOFFS_HR:
        t_obs_min = t_obs_hr * 60.0
        # For real-time operational mode, we require the CME to have lasted at least t_obs_hr
        # (so we are genuinely still inside or just exiting the MO at t_obs) OR we only fit
        # while t_obs_hr <= mo_dur_hr (you wouldn't start an MO forecast after the MO already ended).
        if mo_dur_hr < t_obs_hr:
            continue

        obs_m = (rel_mo_min >= 0.0) & (rel_mo_min <= t_obs_min)
        n_valid_vec = int(np.sum(obs_m & np.isfinite(bx) & np.isfinite(by) & np.isfinite(bz_gse)))
        if n_valid_vec < max(4, int(t_obs_min / 12)):
            continue

        # Operational fixed-horizon future masks (ZERO knowledge of mo_end!)
        h6_m = (rel_mo_min > t_obs_min) & (rel_mo_min <= t_obs_min + 360.0)
        h12_m = (rel_mo_min > t_obs_min) & (rel_mo_min <= t_obs_min + 720.0)
        # Physics remaining-MO mask
        rem_m = (phase == "mo") & (rel_mo_min > t_obs_min)

        h6_bz = bz_gsm[h6_m]
        h6_bz = h6_bz[np.isfinite(h6_bz)]
        h12_bz = bz_gsm[h12_m]
        h12_bz = h12_bz[np.isfinite(h12_bz)]
        rem_bz = bz_gsm[rem_m]
        rem_bz = rem_bz[np.isfinite(rem_bz)]

        if len(h6_bz) < 6:
            continue

        t_hr_obs = rel_mo_min[obs_m] / 60.0
        B_obs_gse = np.column_stack([bx[obs_m], by[obs_m], bz_gse[obs_m]])
        obs_bz_gsm = bz_gsm[obs_m]
        obs_bmag = bmag[obs_m]
        obs_v = v[obs_m]

        # Tail (last 30 min up to t_obs)
        tail_m = obs_m & (rel_mo_min >= t_obs_min - 30.0)
        bz_tail = bz_gsm[tail_m]
        bz_tail = bz_tail[np.isfinite(bz_tail)]
        bz_valid_obs = obs_bz_gsm[np.isfinite(obs_bz_gsm)]
        obs_bz_last = float(np.mean(bz_tail)) if len(bz_tail) > 0 else float(bz_valid_obs[-1])

        b_tail = bmag[tail_m]
        b_tail = b_tail[np.isfinite(b_tail)]
        b_valid_obs = obs_bmag[np.isfinite(obs_bmag)]
        obs_b_last = float(np.mean(b_tail)) if len(b_tail) > 0 else (float(b_valid_obs[-1]) if len(b_valid_obs) else np.nan)

        # Angular rotation rate & planar coherence in GSE
        vvec = np.all(np.isfinite(B_obs_gse), axis=1) & (np.linalg.norm(B_obs_gse, axis=1) > 0.5)
        rot_total_deg = np.nan
        rot_net_deg = np.nan
        rot_coherence = np.nan
        rot_z_change = np.nan
        if np.sum(vvec) >= 4:
            vm = B_obs_gse[vvec]
            u = vm / np.clip(np.linalg.norm(vm, axis=1, keepdims=True), 1e-6, None)
            cos_step = np.clip(np.sum(u[:-1] * u[1:], axis=1), -1.0, 1.0)
            rot_total_deg = float(np.degrees(np.arccos(cos_step)).sum())
            cos_net = float(np.clip(np.dot(u[0], u[-1]), -1.0, 1.0))
            rot_net_deg = float(np.degrees(np.arccos(cos_net)))
            rot_coherence = rot_net_deg / max(rot_total_deg, 1.0)  # ~1 = smooth rotation, ~0 = turbulent!
            rot_z_change = float(vm[-1, 2] - vm[0, 2])

        obs_v_slope = safe_slope(t_hr_obs, obs_v)

        # Run our Online Bayesian Force-Free Lundquist Fitter (strictly causal!)
        post = fit_lundquist_online(
            t_obs_hr=t_hr_obs,
            b_obs_gse=B_obs_gse,
            t_mo_start_unix=t_mo_start_unix,
            t_cutoff_hr=t_obs_hr,
            grid=_GRID,
            v_obs_slope=obs_v_slope,
            t_end_eval_hr=None,  # 100% causal! Never peeks at mo_end!
            n_refine_per_h=2,
            n_ensemble=140,
            rope_model="bma",
        )

        psi_valid = psi[obs_m]
        psi_valid = psi_valid[np.isfinite(psi_valid)]
        psi_now = float(psi_valid[-1]) if len(psi_valid) > 0 else 0.0

        t_mean = _stat(temp[obs_m], "mean")
        beta_mean = _stat(beta[obs_m], "mean")
        obs_v_max = _stat(obs_v, "max")

        rec: Dict[str, object] = {
            "icmecat_id": eid,
            "t_obs_hr": float(t_obs_hr),
            "year": int(meta_row["year"]),
            "solar_cycle": meta_row["solar_cycle"],
            "split": meta_row["split"],
            "mo_dur_hr": mo_dur_hr,
            "mo_bz_cov": float(meta_row["mo_bz_cov"]),
            "sheath_dur_hr": float(meta_row["sheath_dur_hr"]),
            "min_symh": float(meta_row["min_symh"]) if pd.notna(meta_row["min_symh"]) else np.nan,
            # Operational fixed-horizon targets (100% real-time, no mo_end needed!)
            "h6_bz_min": float(np.min(h6_bz)),
            "h6_south_flux": float(np.sum(np.maximum(0.0, -h6_bz)) / 12.0),
            "h12_bz_min": float(np.min(h12_bz)) if len(h12_bz) >= 12 else np.nan,
            "h12_south_flux": float(np.sum(np.maximum(0.0, -h12_bz)) / 12.0) if len(h12_bz) >= 12 else np.nan,
            # Physics remaining-MO target (valid when mo_dur_hr >= t_obs_hr + 2h)
            "has_rem_mo": bool((mo_dur_hr >= t_obs_hr + 2.0) and (len(rem_bz) >= 6)),
            "rem_bz_min": float(np.min(rem_bz)) if len(rem_bz) >= 6 else np.nan,
            "rem_south_flux": float(np.sum(np.maximum(0.0, -rem_bz)) / 12.0) if len(rem_bz) >= 6 else np.nan,
            # Causal ambient + sheath features
            "pre_v_mean": pre_v_mean,
            "pre_b_mean": pre_b_mean,
            "pre_n_mean": pre_n_mean,
            "has_sheath": has_sheath,
            "sheath_b_max": sheath_b_max,
            "sheath_b_mean": sheath_b_mean,
            "sheath_bz_min": sheath_bz_min,
            "sheath_bz_mean": sheath_bz_mean,
            "sheath_v_max": sheath_v_max,
            "sheath_v_mean": sheath_v_mean,
            "sheath_pdyn_max": sheath_pdyn_max,
            "sheath_rms_b_mean": sheath_rms_b_mean,
            # Causal leading-MO features
            "obs_b_max": _stat(obs_bmag, "max"),
            "obs_b_mean": _stat(obs_bmag, "mean"),
            "obs_b_last": obs_b_last,
            "obs_b_slope": safe_slope(t_hr_obs, obs_bmag),
            "obs_bz_min": _stat(obs_bz_gsm, "min"),
            "obs_bz_max": _stat(obs_bz_gsm, "max"),
            "obs_bz_mean": _stat(obs_bz_gsm, "mean"),
            "obs_bz_last": obs_bz_last,
            "obs_bz_slope": safe_slope(t_hr_obs, obs_bz_gsm),
            "obs_bz_gse_mean": _stat(bz_gse[obs_m], "mean"),
            "obs_bz_gse_slope": safe_slope(t_hr_obs, bz_gse[obs_m]),
            "obs_by_gse_mean": _stat(by[obs_m], "mean"),
            "obs_by_gse_slope": safe_slope(t_hr_obs, by[obs_m]),
            "obs_by_gsm_mean": _stat(by_gsm[obs_m], "mean"),
            "obs_bx_gse_mean": _stat(bx[obs_m], "mean"),
            "obs_bx_gse_slope": safe_slope(t_hr_obs, bx[obs_m]),
            "obs_rot_total_deg": rot_total_deg,
            "obs_rot_net_deg": rot_net_deg,
            "obs_rot_coherence": rot_coherence,
            "obs_rot_z_change": rot_z_change,
            "obs_rms_b_mean": _stat(rms_b[obs_m], "mean"),
            "obs_v_max": obs_v_max,
            "obs_v_mean": _stat(obs_v, "mean"),
            "obs_v_slope": obs_v_slope,
            "obs_n_mean": _stat(n_p[obs_m], "mean"),
            "obs_t_log_mean": float(np.log10(max(t_mean, 1.0))) if np.isfinite(t_mean) else np.nan,
            "obs_beta_log_mean": float(np.log10(max(beta_mean, 1e-4))) if np.isfinite(beta_mean) else np.nan,
            "obs_pdyn_mean": _stat(pdyn[obs_m], "mean"),
            "dv_shock": obs_v_max - pre_v_mean if (np.isfinite(obs_v_max) and np.isfinite(pre_v_mean)) else np.nan,
            "psi_now_sin": float(np.sin(psi_now)),
            "psi_now_cos": float(np.cos(psi_now)),
            "doy_sin": float(np.sin(2.0 * np.pi * doy / 365.25)),
            "doy_cos": float(np.cos(2.0 * np.pi * doy / 365.25)),
        }
        # Merge all Bayesian Lundquist physics posterior features!
        rec.update(post.features)
        # Explicit physics reversal gap feature: how much MORE southward does the flux-rope
        # physics predict compared to what we've seen so far?
        rec["lq_h6_reversal_drop"] = post.features["lq_h6_bzmin_mean"] - rec["obs_bz_min"]
        rec["lq_h12_reversal_drop"] = post.features["lq_h12_bzmin_mean"] - rec["obs_bz_min"]
        rec["lq_self_reversal_drop"] = post.features["lq_self_bzmin_mean"] - rec["obs_bz_min"]
        # Inferred core amplification ratio B0 / obs_b_max
        rec["lq_b0_to_obs_ratio"] = post.features["lq_b0_mean"] / max(float(rec["obs_b_max"]), 1.0)
        out_rows.append(rec)

    return out_rows


def main() -> None:
    t0 = time.time()
    meta = pd.read_parquet(PROC_DIR / "events_meta.parquet")
    ts = pd.read_parquet(PROC_DIR / "omni_events.parquet")

    # Pre-compute Unix timestamp for mo_start_time (pandas 3 safe!)
    meta["t_mo_start_unix"] = (
        meta["mo_start_time"] - pd.Timestamp("1970-01-01", tz="UTC")
    ).dt.total_seconds()
    meta["doy"] = meta["mo_start_time"].dt.day_of_year

    grouped = {eid: g for eid, g in ts.groupby("icmecat_id", sort=False)}
    tasks = []
    for _, row in meta.iterrows():
        eid = row["icmecat_id"]
        if eid in grouped and row["mo_bz_cov"] >= 0.70:
            tasks.append((row.to_dict(), grouped[eid]))

    n_workers = min(8, max(2, (os.cpu_count() or 4) - 1))
    print(f"Fitting online Bayesian Lundquist ensembles for {len(tasks)} ICMEs x {len(CUTOFFS_HR)} horizons on {n_workers} workers...", flush=True)

    all_rows: List[Dict] = []
    done = 0
    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as ex:
        futs = [ex.submit(process_one_event, t) for t in tasks]
        for fut in as_completed(futs):
            all_rows.extend(fut.result())
            done += 1
            if done % 100 == 0 or done == len(tasks):
                print(f"  [{done:3d}/{len(tasks)}] rows={len(all_rows)} ({time.time() - t0:.1f}s)", flush=True)

    df = pd.DataFrame(all_rows).sort_values(["t_obs_hr", "year", "icmecat_id"]).reset_index(drop=True)
    out_path = PROC_DIR / "hybrid_features_v3_bma.parquet"
    df.to_parquet(out_path, index=False)
    print(f"\nSaved {len(df)} event-horizon records ({len(df.columns)} columns) -> {out_path} in {time.time() - t0:.1f}s")
    print(df.groupby(["t_obs_hr", "split"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
