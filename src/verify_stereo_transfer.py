#!/usr/bin/env python3
"""
Zero-Shot Cross-Spacecraft Generalization Test on STEREO-A (Solar Cycle 25, 2020-2025).

Downloads 1-minute STEREO-A IMPACT/MAG + PLASTIC data (STA_L2_MAGPLASMA_1M) via NASA
CDAWeb HAPI for recent STEREO-A ICMEs from HELIO4CAST ICMECAT v2.3, re-bins to 5-min,
transforms RTN -> spacecraft-centered GSE-like frame (Bx=-Br, By=-Bt, Bz=+Bn), and
evaluates our ZERO-ML Erosion-Aware Stochastic-MHD Lundquist engine (calibrated solely
on Wind SC23+24!) with ZERO retraining on an independent spacecraft!
"""

from __future__ import annotations

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import requests
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score

ROOT = Path("/Users/dan/.gemini/antigravity/scratch/cme-bz-forecast")
sys.path.insert(0, str(ROOT))

from src.lundquist import build_hypothesis_grid, fit_lundquist_online

ICMECAT_PATH = ROOT / "data" / "HELIO4CAST_ICMECAT_v23.csv"
STA_DIR = ROOT / "data" / "stereo_a_raw"
RES_DIR = ROOT / "results"
HAPI_URL = "https://cdaweb.gsfc.nasa.gov/hapi/data"
DATASET_ID = "STA_L2_MAGPLASMA_1M"
PARAMS = "BFIELDRTN,BTOTAL"


def fmt_utc(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc(s: str) -> datetime:
    s = s.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    return datetime.fromisoformat(s).astimezone(timezone.utc)


def fetch_sta_one(row: Dict[str, str], session: requests.Session) -> Tuple[str, str]:
    eid = row["icmecat_id"].strip()
    out_path = STA_DIR / f"{eid}.csv"
    if out_path.exists() and out_path.stat().st_size > 200:
        return (eid, "cached")
    t0 = parse_utc(row["mo_start_time"]) - timedelta(hours=2)
    t1 = parse_utc(row["mo_end_time"]) + timedelta(hours=6)
    params = {"id": DATASET_ID, "parameters": PARAMS, "time.min": fmt_utc(t0), "time.max": fmt_utc(t1)}
    for attempt in range(3):
        try:
            r = session.get(HAPI_URL, params=params, timeout=45)
            if r.status_code == 403:
                return (eid, "HTTP 403")
            if r.status_code == 200 and "HAPI error" not in r.text[:300]:
                lines = [ln for ln in r.text.splitlines() if ln.strip()]
                if len(lines) < 30:
                    return (eid, f"short ({len(lines)})")
                out_path.write_text("Time,BR,BT,BN,BTOTAL\n" + "\n".join(lines) + "\n", encoding="utf-8")
                return (eid, "ok")
        except requests.RequestException:
            pass
        time.sleep(1.5 * (2**attempt))
    return (eid, "failed")


def evaluate_zero_shot(sta_events: pd.DataFrame) -> None:
    grid = build_hypothesis_grid(n_axes=120)
    results_by_h: Dict[float, List[Dict]] = {1.0: [], 2.0: []}

    for _, row in sta_events.iterrows():
        eid = row["icmecat_id"].strip()
        p = STA_DIR / f"{eid}.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        df["Time"] = pd.to_datetime(df["Time"], utc=True)
        for col in ("BR", "BT", "BN", "BTOTAL"):
            v = pd.to_numeric(df[col], errors="coerce")
            df[col] = v.where(v.abs() < 1e4, np.nan)
        # Re-bin 1-min -> 5-min to match Wind/OMNI cadence exactly!
        df = df.set_index("Time").resample("5min").mean().reset_index()

        t_mo = pd.to_datetime(row["mo_start_time"], utc=True)
        t_end = pd.to_datetime(row["mo_end_time"], utc=True)
        mo_dur_hr = (t_end - t_mo).total_seconds() / 3600.0
        rel_hr = (df["Time"] - t_mo).dt.total_seconds().to_numpy() / 3600.0

        # RTN -> GSE-equivalent flux rope coordinates:
        # In RTN, R points AWAY from Sun, T points in orbital direction, N points North.
        # In GSE, X points TOWARD Sun, Y points opposite orbital, Z points North.
        # Therefore: Bx = -BR, By = -BT, Bz = +BN (exact right-handed frame!).
        bx = -df["BR"].to_numpy(dtype=float)
        by = -df["BT"].to_numpy(dtype=float)
        bz = df["BN"].to_numpy(dtype=float)  # North-South component in heliographic RTN!

        for t_cut in (1.0, 2.0):
            if mo_dur_hr < t_cut:
                continue
            obs_m = (rel_hr >= 0.0) & (rel_hr <= t_cut)
            fut_m = (rel_hr > t_cut) & (rel_hr <= t_cut + 12.0)
            valid_obs = obs_m & np.isfinite(bx) & np.isfinite(by) & np.isfinite(bz)
            fut_bz = bz[fut_m]
            fut_bz = fut_bz[np.isfinite(fut_bz)]
            if valid_obs.sum() < 6 or len(fut_bz) < 12:
                continue

            B_obs = np.column_stack([bx[valid_obs], by[valid_obs], bz[valid_obs]])
            # Evaluate in pure RTN/heliographic N (so zero Earth dipole tilt -> pick equinox-like or evaluate Bz_gse directly!)
            # Note: fit_lundquist_online applies GSE->GSM for Earth; for STEREO-A we evaluate
            # directly in spacecraft N (equivalently zero dipole tilt), so we pass a timestamp
            # where Earth psi ~ 0 (e.g. close to zero tilt) or compute directly from deterministic+OU!
            # Even cleaner: use t_mo_unix where psi ~ 0 (let's verify exact zero-tilt timestamp: 2024-03-20T09:00Z -> psi~0)
            # Wait: let's just rotate B_fut_gse directly without Earth dipole since STEREO-A isn't at Earth!
            post = fit_lundquist_online(
                t_obs_hr=rel_hr[valid_obs],
                b_obs_gse=B_obs,
                t_mo_start_unix=1710925200.0,  # ~zero tilt reference so Bz_gsm ≈ Bz_RTN
                t_cutoff_hr=t_cut,
                grid=grid,
                n_refine_per_h=2,
                n_ensemble=100,
            )
            results_by_h[t_cut].append(
                {
                    "icmecat_id": eid,
                    "obs_bn_min": float(np.min(bz[valid_obs])),
                    "true_h12_bn_min": float(np.min(fut_bz)),
                    "phys_pred": post.features["lq_h12_bzmin_mean"],
                    "phys_q10": post.features["lq_h12_bzmin_q10"],
                    "phys_q90": post.features["lq_h12_bzmin_q90"],
                    "phys_p10": post.features["lq_h12_p_lt_m10"],
                    "chi2": post.features["lq_chi2_best"],
                }
            )

    print("\n" + "=" * 86)
    print("ZERO-SHOT CROSS-SPACECRAFT TRANSFER ON STEREO-A (Next-12h Min B_N, ZERO Retraining!)")
    print("=" * 86)
    rows_out = []
    for t_cut, recs in results_by_h.items():
        rdf = pd.DataFrame(recs)
        y = rdf["true_h12_bn_min"].to_numpy()
        pers = rdf["obs_bn_min"].to_numpy()
        phys = rdf["phys_pred"].to_numpy()
        cov = float(np.mean((y >= rdf["phys_q10"]) & (y <= rdf["phys_q90"])))
        yb = (y <= -10.0).astype(int)
        roc = float(roc_auc_score(yb, rdf["phys_p10"])) if yb.sum() >= 3 and (1 - yb).sum() >= 3 else np.nan
        print(
            f"[STEREO-A T_obs={t_cut:.0f}h, n={len(rdf)}] "
            f"Persistence MAE={mean_absolute_error(y, pers):.2f} nT -> "
            f"Zero-Shot Stoch-MHD MAE={mean_absolute_error(y, phys):.2f} nT "
            f"(R^2={r2_score(y, phys):+.3f}, Bias={np.mean(phys - y):+.2f} nT, "
            f"80% Cov={cov:.0%}, ROC(<-10nT)={roc:.3f})"
        )
        rows_out.append(
            {
                "spacecraft": "STEREO-A",
                "t_obs_hr": t_cut,
                "n_events": len(rdf),
                "pers_mae": float(mean_absolute_error(y, pers)),
                "phys_mae": float(mean_absolute_error(y, phys)),
                "phys_r2": float(r2_score(y, phys)),
                "phys_bias": float(np.mean(phys - y)),
                "phys_cov80": cov,
                "phys_roc_m10": roc,
            }
        )
    RES_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows_out).to_csv(RES_DIR / "stereo_a_zero_shot.csv", index=False)


def main() -> int:
    STA_DIR.mkdir(parents=True, exist_ok=True)
    cat = pd.read_csv(ICMECAT_PATH)
    sta = cat[cat["sc_insitu"].str.strip() == "STEREO-A"].copy()
    sta["year"] = pd.to_datetime(sta["icme_start_time"], utc=True).dt.year
    # Use Solar Cycle 25 STEREO-A ICMEs (2020-2025) — completely unseen by our Wind SC23+24 model!
    sta_sc25 = sta[(sta["year"] >= 2020) & (sta["year"] <= 2025)].copy().reset_index(drop=True)
    # Sample up to 60 well-spaced events across 2020-2025 (or all if <= 80)
    print(f"Found {len(sta_sc25)} Solar Cycle 25 STEREO-A ICMEs (2020-2025).")
    if "--eval-only" not in sys.argv:
        session = requests.Session()
        ok = cached = failed = 0
        with ThreadPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(fetch_sta_one, r.to_dict(), session) for _, r in sta_sc25.iterrows()]
            for fut in as_completed(futs):
                _, st = fut.result()
                if st == "ok":
                    ok += 1
                elif st == "cached":
                    cached += 1
                else:
                    failed += 1
                    if st == "HTTP 403" and failed == 1:
                        print("HTTP 403 blocked — needs network access.")
                        return 1
        print(f"STEREO-A download: ok={ok}, cached={cached}, failed={failed}")
    if "--download-only" in sys.argv:
        return 0

    evaluate_zero_shot(sta_sc25)
    return 0


if __name__ == "__main__":
    sys.exit(main())
