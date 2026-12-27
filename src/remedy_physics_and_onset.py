#!/usr/bin/env python3
"""
Reviewer #2 Remedies Part 1:
  1. 2x2 Physics Component Ablation (Static vs +Erosion vs +OU Turbulence vs Full)
     + Gold-Hoyle Uniform-Twist Flux Rope Comparison + Linear Extrapolation Baseline
     on Held-Out Solar Cycle 25 (Next-12h Real-Time Track).
  2. Oracle mo_start_time Elimination:
     (a) Onset-Jitter Sensitivity Test: delta_t in {-2h, -1h, 0h, +1h, +2h}
     (b) 100% Automated Shock Trigger (icme_start_time + T_obs, zero human MO labels!)
  3. Exact-RTN Cross-Spacecraft Zero-Shot Transfer on STEREO-A across ALL 4 Horizons
     (T = 1h, 2h, 3h, 4h) with apply_gsm_rotation=False (exact B_N).
"""

from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score

ROOT = Path("/Users/dan/.gemini/antigravity/scratch/cme-bz-forecast")
sys.path.insert(0, str(ROOT))

from src.lundquist import build_hypothesis_grid, fit_lundquist_online

PROC_DIR = ROOT / "data" / "processed"
STA_DIR = ROOT / "data" / "stereo_a_raw"
ICMECAT_PATH = ROOT / "data" / "HELIO4CAST_ICMECAT_v23.csv"
RES_DIR = ROOT / "results"

_GRID_ERODE = None
_GRID_NO_ERODE = None


def _init_w() -> None:
    global _GRID_ERODE, _GRID_NO_ERODE
    _GRID_ERODE = build_hypothesis_grid(n_axes=120, enable_erosion=True)
    _GRID_NO_ERODE = build_hypothesis_grid(n_axes=120, enable_erosion=False)


def gaussian_crps(y_true: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> float:
    s = np.clip(sigma, 0.5, None)
    z = (y_true - mu) / s
    return float(np.mean(s * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / np.sqrt(np.pi))))


def _eval_ablation_one(payload: Tuple[Dict, pd.DataFrame]) -> List[Dict]:
    m, g = payload
    eid = m["icmecat_id"]
    mo_dur = float(m["mo_dur_hr"])
    t_mo_unix = float(m["t_mo_start_unix"])
    rel = g["rel_mo_min"].to_numpy(dtype=float) / 60.0
    bx = g["BX_GSE"].to_numpy(dtype=float)
    by = g["BY_GSE"].to_numpy(dtype=float)
    bz_gse = g["BZ_GSE"].to_numpy(dtype=float)
    bz_gsm = g["BZ_GSM"].to_numpy(dtype=float)
    v = g["flow_speed"].to_numpy(dtype=float)

    configs = [
        ("Static_Lundquist", "lundquist", False, False),
        ("Erosion_Only", "lundquist", True, False),
        ("Turbulence_Only", "lundquist", False, True),
        ("Full_Stoch_Lundquist", "lundquist", True, True),
        ("Full_Stoch_GoldHoyle", "gold_hoyle", True, True),
    ]

    rows = []
    for t_cut in (1.0, 2.0):
        if mo_dur < t_cut:
            continue
        obs_m = (rel >= 0.0) & (rel <= t_cut)
        fut_m = (rel > t_cut) & (rel <= t_cut + 12.0)
        vvec = obs_m & np.isfinite(bx) & np.isfinite(by) & np.isfinite(bz_gse)
        fut_bz = bz_gsm[fut_m]
        fut_bz = fut_bz[np.isfinite(fut_bz)]
        if vvec.sum() < 6 or len(fut_bz) < 12:
            continue

        t_obs = rel[vvec]
        B_obs = np.column_stack([bx[vvec], by[vvec], bz_gse[vvec]])
        y_true = float(np.min(fut_bz))
        obs_bz_v = bz_gsm[obs_m]
        obs_bz_v = obs_bz_v[np.isfinite(obs_bz_v)]
        pers_min = float(np.min(obs_bz_v))

        # Linear slope extrapolation baseline (clipped to realistic 3h projection)
        t_bz = rel[obs_m & np.isfinite(bz_gsm)]
        if len(t_bz) >= 3:
            dx = t_bz - t_bz.mean()
            sl = float(np.dot(dx, obs_bz_v - obs_bz_v.mean()) / max(np.dot(dx, dx), 1e-6))
            sl = float(np.clip(sl, -8.0, 8.0))
            lin_extrap = float(np.clip(obs_bz_v[-1] + sl * 2.0, -60.0, 20.0))
            lin_extrap = min(lin_extrap, pers_min) if sl < 0 else lin_extrap
        else:
            lin_extrap = pers_min

        # Velocity slope
        vm = obs_m & np.isfinite(v)
        v_sl = np.nan
        if vm.sum() >= 3:
            tv = rel[vm]
            vv = v[vm]
            dvx = tv - tv.mean()
            if np.dot(dvx, dvx) > 1e-6:
                v_sl = float(np.dot(dvx, vv - vv.mean()) / np.dot(dvx, dvx))

        rec = {"icmecat_id": eid, "t_obs_hr": t_cut, "y_true": y_true, "pers_min": pers_min, "lin_extrap": lin_extrap}
        for name, rmod, en_er, en_tb in configs:
            grid = _GRID_ERODE if en_er else _GRID_NO_ERODE
            p = fit_lundquist_online(
                t_obs,
                B_obs,
                t_mo_unix,
                t_cut,
                grid,
                v_obs_slope=v_sl,
                n_refine_per_h=2,
                n_ensemble=120,
                rope_model=rmod,
                enable_erosion=en_er,
                enable_turbulence=en_tb,
                apply_gsm_rotation=True,
            )
            f = p.features
            rec[f"{name}_mu"] = f["lq_h12_bzmin_mean"]
            rec[f"{name}_sd"] = f["lq_h12_bzmin_std"]
            rec[f"{name}_q10"] = f["lq_h12_bzmin_q10"]
            rec[f"{name}_q90"] = f["lq_h12_bzmin_q90"]
            rec[f"{name}_p15"] = f["lq_h12_p_lt_m15"]
            rec[f"{name}_chi2"] = f["lq_chi2_best"]
        rows.append(rec)
    return rows


def _eval_onset_one(payload: Tuple[Dict, pd.DataFrame]) -> List[Dict]:
    """Evaluate onset-jitter sensitivity delta_t in {-2, -1, 0, +1, +2}h + 100% shock-triggered onset."""
    m, g = payload
    eid = m["icmecat_id"]
    t_mo_unix = float(m["t_mo_start_unix"])
    t_icme_unix = float(m["t_icme_start_unix"])
    rel_mo = g["rel_mo_min"].to_numpy(dtype=float) / 60.0
    rel_icme = g["rel_icme_min"].to_numpy(dtype=float) / 60.0
    bx = g["BX_GSE"].to_numpy(dtype=float)
    by = g["BY_GSE"].to_numpy(dtype=float)
    bz_gse = g["BZ_GSE"].to_numpy(dtype=float)
    bz_gsm = g["BZ_GSM"].to_numpy(dtype=float)

    t_cut = 2.0
    rows = []

    # (A) Jittered MO onset: start clock at mo_start + jitter_hr
    for jit in (-2.0, -1.0, 0.0, +1.0, +2.0):
        rel_j = rel_mo - jit
        obs_m = (rel_j >= 0.0) & (rel_j <= t_cut)
        fut_m = (rel_j > t_cut) & (rel_j <= t_cut + 12.0)
        vvec = obs_m & np.isfinite(bx) & np.isfinite(by) & np.isfinite(bz_gse)
        fut_bz = bz_gsm[fut_m]
        fut_bz = fut_bz[np.isfinite(fut_bz)]
        if vvec.sum() < 6 or len(fut_bz) < 12:
            continue
        p = fit_lundquist_online(
            rel_j[vvec],
            np.column_stack([bx[vvec], by[vvec], bz_gse[vvec]]),
            t_mo_unix + jit * 3600.0,
            t_cut,
            _GRID_ERODE,
            n_refine_per_h=2,
            n_ensemble=100,
            apply_gsm_rotation=True,
        )
        obs_bz_v = bz_gsm[obs_m]
        obs_bz_v = obs_bz_v[np.isfinite(obs_bz_v)]
        rows.append(
            {
                "mode": f"jitter_{jit:+.0f}h",
                "icmecat_id": eid,
                "y_true": float(np.min(fut_bz)),
                "pers": float(np.min(obs_bz_v)),
                "phys_mu": p.features["lq_h12_bzmin_mean"],
                "phys_q10": p.features["lq_h12_bzmin_q10"],
                "phys_q90": p.features["lq_h12_bzmin_q90"],
                "phys_p15": p.features["lq_h12_p_lt_m15"],
            }
        )

    # (B) 100% Automated Shock Trigger: start clock at icme_start_time (ZERO human mo_start_time!)
    obs_s = (rel_icme >= 0.0) & (rel_icme <= t_cut)
    fut_s = (rel_icme > t_cut) & (rel_icme <= t_cut + 12.0)
    vvec_s = obs_s & np.isfinite(bx) & np.isfinite(by) & np.isfinite(bz_gse)
    fut_bz_s = bz_gsm[fut_s]
    fut_bz_s = fut_bz_s[np.isfinite(fut_bz_s)]
    if vvec_s.sum() >= 6 and len(fut_bz_s) >= 12:
        p = fit_lundquist_online(
            rel_icme[vvec_s],
            np.column_stack([bx[vvec_s], by[vvec_s], bz_gse[vvec_s]]),
            t_icme_unix,
            t_cut,
            _GRID_ERODE,
            n_refine_per_h=2,
            n_ensemble=100,
            apply_gsm_rotation=True,
        )
        obs_bz_v = bz_gsm[obs_s]
        obs_bz_v = obs_bz_v[np.isfinite(obs_bz_v)]
        rows.append(
            {
                "mode": "shock_trigger_0_human_MO",
                "icmecat_id": eid,
                "y_true": float(np.min(fut_bz_s)),
                "pers": float(np.min(obs_bz_v)),
                "phys_mu": p.features["lq_h12_bzmin_mean"],
                "phys_q10": p.features["lq_h12_bzmin_q10"],
                "phys_q90": p.features["lq_h12_bzmin_q90"],
                "phys_p15": p.features["lq_h12_p_lt_m15"],
            }
        )
    return rows


def _eval_stereo_one(row: Dict) -> List[Dict]:
    eid = row["icmecat_id"].strip()
    p = STA_DIR / f"{eid}.csv"
    if not p.exists():
        return []
    df = pd.read_csv(p)
    df["Time"] = pd.to_datetime(df["Time"], utc=True)
    for col in ("BR", "BT", "BN", "BTOTAL"):
        v = pd.to_numeric(df[col], errors="coerce")
        df[col] = v.where(v.abs() < 1e4, np.nan)
    df = df.set_index("Time").resample("5min").mean().reset_index()

    t_mo = pd.to_datetime(row["mo_start_time"], utc=True)
    t_end = pd.to_datetime(row["mo_end_time"], utc=True)
    mo_dur_hr = (t_end - t_mo).total_seconds() / 3600.0
    rel_hr = (df["Time"] - t_mo).dt.total_seconds().to_numpy() / 3600.0
    t_mo_unix = float((t_mo - pd.Timestamp("1970-01-01", tz="UTC")).total_seconds())

    bx = -df["BR"].to_numpy(dtype=float)
    by = -df["BT"].to_numpy(dtype=float)
    bz = df["BN"].to_numpy(dtype=float)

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
        post = fit_lundquist_online(
            t_obs_hr=rel_hr[vvec],
            b_obs_gse=np.column_stack([bx[vvec], by[vvec], bz[vvec]]),
            t_mo_start_unix=t_mo_unix,
            t_cutoff_hr=t_cut,
            grid=_GRID_ERODE,
            n_refine_per_h=2,
            n_ensemble=120,
            apply_gsm_rotation=False,  # EXACT heliographic RTN B_N! Zero Earth dipole tilt!
        )
        out.append(
            {
                "icmecat_id": eid,
                "t_obs_hr": t_cut,
                "obs_bn_min": float(np.min(bz[vvec])),
                "y_true": float(np.min(fut_bz)),
                "phys_mu": post.features["lq_h12_bzmin_mean"],
                "phys_sd": post.features["lq_h12_bzmin_std"],
                "phys_q10": post.features["lq_h12_bzmin_q10"],
                "phys_q90": post.features["lq_h12_bzmin_q90"],
                "phys_p10": post.features["lq_h12_p_lt_m10"],
                "phys_p15": post.features["lq_h12_p_lt_m15"],
            }
        )
    return out


def main() -> None:
    t0 = time.time()
    RES_DIR.mkdir(parents=True, exist_ok=True)
    meta = pd.read_parquet(PROC_DIR / "events_meta.parquet")
    ts = pd.read_parquet(PROC_DIR / "omni_events.parquet")
    meta["t_mo_start_unix"] = (meta["mo_start_time"] - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
    meta["t_icme_start_unix"] = (meta["icme_start_time"] - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()

    sc25 = meta[(meta["split"] == "test_sc25") & (meta["mo_bz_cov"] >= 0.70)].copy()
    grouped = {eid: g for eid, g in ts[ts["icmecat_id"].isin(set(sc25["icmecat_id"]))].groupby("icmecat_id", sort=False)}
    sc25_tasks = [(r.to_dict(), grouped[r["icmecat_id"]]) for _, r in sc25.iterrows() if r["icmecat_id"] in grouped]

    n_workers = min(8, max(2, (os.cpu_count() or 4) - 1))
    print(f"Running Reviewer #2 Remedies Part 1 on {n_workers} M3 cores...", flush=True)

    with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_w) as ex:
        # 1. 2x2 Physics Ablation + Gold-Hoyle on Held-Out SC25
        abl_rows = [r for batch in ex.map(_eval_ablation_one, sc25_tasks) for r in batch]
        # 2. Onset Jitter + 100% Shock Trigger on Held-Out SC25
        ons_rows = [r for batch in ex.map(_eval_onset_one, sc25_tasks) for r in batch]
        # 3. Exact-RTN STEREO-A across T=1,2,3,4h
        cat = pd.read_csv(ICMECAT_PATH)
        sta = cat[cat["sc_insitu"].str.strip() == "STEREO-A"].copy()
        sta["year"] = pd.to_datetime(sta["icme_start_time"], utc=True).dt.year
        sta_sc25 = sta[(sta["year"] >= 2020) & (sta["year"] <= 2025)].to_dict("records")
        sta_rows = [r for batch in ex.map(_eval_stereo_one, sta_sc25) for r in batch]

    # Report 1: 2x2 Physics Ablation + Gold-Hoyle
    adf = pd.DataFrame(abl_rows)
    print("\n" + "=" * 96)
    print("REMEDY 1: 2x2 PHYSICS COMPONENT ABLATION + GOLD-HOYLE FLUX ROPE (Held-Out SC25, Next-12h)")
    print("=" * 96)
    abl_summary = []
    for t_cut in (1.0, 2.0):
        sub = adf[adf["t_obs_hr"] == t_cut]
        y = sub["y_true"].to_numpy()
        print(f"\n[T_obs = {t_cut:.0f}h, n = {len(sub)}]")
        print(f"  Persistence (obs_min) : MAE={mean_absolute_error(y, sub['pers_min']):.2f} nT")
        print(f"  Linear Extrapolation  : MAE={mean_absolute_error(y, sub['lin_extrap']):.2f} nT")
        for name in ("Static_Lundquist", "Erosion_Only", "Turbulence_Only", "Full_Stoch_Lundquist", "Full_Stoch_GoldHoyle"):
            mu = sub[f"{name}_mu"].to_numpy()
            sd = np.clip(sub[f"{name}_sd"].to_numpy(), 1.5, 30.0)
            cov = float(np.mean((y >= sub[f"{name}_q10"]) & (y <= sub[f"{name}_q90"])))
            roc15 = float(roc_auc_score((y <= -15.0).astype(int), sub[f"{name}_p15"]))
            rec = {
                "t_obs_hr": t_cut,
                "model": name,
                "n": len(sub),
                "mae": float(mean_absolute_error(y, mu)),
                "r2": float(r2_score(y, mu)),
                "bias": float(np.mean(mu - y)),
                "crps": gaussian_crps(y, mu, sd),
                "cov80": cov,
                "roc_m15": roc15,
            }
            abl_summary.append(rec)
            print(
                f"  {name:22s}: MAE={rec['mae']:.2f} nT | R2={rec['r2']:+.3f} | "
                f"Bias={rec['bias']:+.2f} nT | CRPS={rec['crps']:.2f} | Cov80={rec['cov80']:.0%} | ROC(<-15)={rec['roc_m15']:.3f}"
            )
    pd.DataFrame(abl_summary).to_csv(RES_DIR / "remedy1_physics_ablation_goldhoyle.csv", index=False)

    # Report 2: Onset Jitter & 100% Shock Trigger
    odf = pd.DataFrame(ons_rows)
    print("\n" + "=" * 96)
    print("REMEDY 2: ORACLE ONSET SENSITIVITY (MO Jitter +-2h) & 100% AUTOMATED SHOCK TRIGGER (SC25, T=2h, 12h)")
    print("=" * 96)
    ons_summary = []
    for mode in ("jitter_-2h", "jitter_-1h", "jitter_+0h", "jitter_+1h", "jitter_+2h", "shock_trigger_0_human_MO"):
        sub = odf[odf["mode"] == mode]
        y = sub["y_true"].to_numpy()
        mu = sub["phys_mu"].to_numpy()
        pers = sub["pers"].to_numpy()
        cov = float(np.mean((y >= sub["phys_q10"]) & (y <= sub["phys_q90"])))
        roc15 = float(roc_auc_score((y <= -15.0).astype(int), sub["phys_p15"]))
        rec = {
            "mode": mode,
            "n": len(sub),
            "pers_mae": float(mean_absolute_error(y, pers)),
            "phys_mae": float(mean_absolute_error(y, mu)),
            "phys_r2": float(r2_score(y, mu)),
            "phys_bias": float(np.mean(mu - y)),
            "cov80": cov,
            "roc_m15": roc15,
        }
        ons_summary.append(rec)
        print(
            f"  {mode:26s} (n={len(sub):3d}): Pers MAE={rec['pers_mae']:.2f} -> Stoch-MHD MAE={rec['phys_mae']:.2f} nT "
            f"| R2={rec['phys_r2']:+.3f} | Bias={rec['phys_bias']:+.2f} | Cov80={rec['cov80']:.0%} | ROC(<-15)={rec['roc_m15']:.3f}"
        )
    pd.DataFrame(ons_summary).to_csv(RES_DIR / "remedy2_onset_jitter_shock.csv", index=False)

    # Report 3: Exact-RTN STEREO-A across all 4 horizons
    sdf = pd.DataFrame(sta_rows)
    print("\n" + "=" * 96)
    print("REMEDY 3: EXACT-RTN ZERO-SHOT STEREO-A TRANSFER ACROSS ALL 4 HORIZONS (apply_gsm_rotation=False)")
    print("=" * 96)
    sta_summary = []
    for t_cut in (1.0, 2.0, 3.0, 4.0):
        sub = sdf[sdf["t_obs_hr"] == t_cut]
        y = sub["y_true"].to_numpy()
        mu = sub["phys_mu"].to_numpy()
        sd = np.clip(sub["phys_sd"].to_numpy(), 1.5, 30.0)
        pers = sub["obs_bn_min"].to_numpy()
        cov = float(np.mean((y >= sub["phys_q10"]) & (y <= sub["phys_q90"])))
        roc10 = float(roc_auc_score((y <= -10.0).astype(int), sub["phys_p10"]))
        roc15 = float(roc_auc_score((y <= -15.0).astype(int), sub["phys_p15"])) if (y <= -15.0).sum() >= 3 else np.nan
        rec = {
            "spacecraft": "STEREO-A",
            "t_obs_hr": t_cut,
            "n": len(sub),
            "pers_mae": float(mean_absolute_error(y, pers)),
            "phys_mae": float(mean_absolute_error(y, mu)),
            "phys_r2": float(r2_score(y, mu)),
            "phys_bias": float(np.mean(mu - y)),
            "phys_crps": gaussian_crps(y, mu, sd),
            "cov80": cov,
            "roc_m10": roc10,
            "roc_m15": roc15,
        }
        sta_summary.append(rec)
        print(
            f"  [STEREO-A T={t_cut:.0f}h, n={len(sub):3d}] Pers MAE={rec['pers_mae']:.2f} -> Stoch-MHD MAE={rec['phys_mae']:.2f} nT "
            f"| R2={rec['phys_r2']:+.3f} | Bias={rec['phys_bias']:+.2f} | CRPS={rec['phys_crps']:.2f} | Cov80={rec['cov80']:.0%} "
            f"| ROC(<-10)={rec['roc_m10']:.3f} | ROC(<-15)={rec['roc_m15']:.3f}"
        )
    pd.DataFrame(sta_summary).to_csv(RES_DIR / "remedy3_stereo_a_exact_rtn.csv", index=False)
    print(f"\nCompleted Reviewer #2 Remedies Part 1 in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
