#!/usr/bin/env python3
"""
Build the aligned, cleaned benchmark dataset from HELIO4CAST ICMECAT v2.3
(Wind L1 events, 1995-2025) and 5-minute NASA OMNI_HRO_5MIN time series.

Outputs:
  - data/processed/omni_events.parquet   (long-form 5-min time series with event_id,
                                          rel_mo_min, phase label, cleaned fields)
  - data/processed/events_meta.parquet   (per-event metadata, solar cycle split,
                                          quality metrics, ICMECAT validation stats)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path("/Users/dan/.gemini/antigravity/scratch/cme-bz-forecast")
ICMECAT_PATH = ROOT / "data" / "HELIO4CAST_ICMECAT_v23.csv"
RAW_DIR = ROOT / "data" / "omni_raw"
OUT_DIR = ROOT / "data" / "processed"

# Exact fill thresholds derived from CDAWeb HAPI /info for OMNI_HRO_5MIN
FILL_MAX: Dict[str, float] = {
    "Timeshift": 99999.0,
    "F": 9999.0,
    "BX_GSE": 9999.0,
    "BY_GSE": 9999.0,
    "BZ_GSE": 9999.0,
    "BY_GSM": 9999.0,
    "BZ_GSM": 9999.0,
    "RMS_SD_B": 9999.0,
    "RMS_SD_fld_vec": 9999.0,
    "flow_speed": 99990.0,
    "Vx": 99990.0,
    "Vy": 99990.0,
    "Vz": 99990.0,
    "proton_density": 999.0,
    "T": 9999990.0,
    "Pressure": 99.0,
    "Beta": 999.0,
    "Mach_num": 999.0,
    "SYM_H": 99990.0,
}


def assign_split(year: int) -> str:
    """Strict solar-cycle temporal split with zero data leakage."""
    if year <= 2015:
        return "train"  # SC23 + early/peak SC24 (1995-2015)
    elif year <= 2019:
        return "val"  # declining/min SC24 (2016-2019)
    else:
        return "test_sc25"  # held-out Solar Cycle 25 (2020-2025)


def assign_solar_cycle(year: int) -> str:
    if year <= 2008:
        return "SC23"
    elif year <= 2019:
        return "SC24"
    else:
        return "SC25"


def clean_event_df(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["Time"] = pd.to_datetime(df["Time"], utc=True)
    for col, max_val in FILL_MAX.items():
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce")
            vals = vals.where(vals.abs() < max_val, np.nan)
            df[col] = vals.astype("float32")
    return df


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cat = pd.read_csv(ICMECAT_PATH)
    wind = cat[cat["sc_insitu"].str.strip() == "Wind"].copy().reset_index(drop=True)
    print(f"Processing {len(wind)} Wind ICMEs...")

    all_ts: List[pd.DataFrame] = []
    meta_rows: List[Dict] = []

    for _, row in wind.iterrows():
        eid = str(row["icmecat_id"]).strip()
        raw_path = RAW_DIR / f"{eid}.csv"
        if not raw_path.exists():
            continue

        df = clean_event_df(raw_path)
        t_icme = pd.to_datetime(row["icme_start_time"], utc=True)
        t_mo_start = pd.to_datetime(row["mo_start_time"], utc=True)
        t_mo_end = pd.to_datetime(row["mo_end_time"], utc=True)

        # Estimate L1 -> Bow Shock Nose timeshift around MO arrival (fallback: overall event median, else 40 min)
        near_mask = (df["Time"] >= t_icme - pd.Timedelta(hours=1)) & (
            df["Time"] <= t_mo_end + pd.Timedelta(hours=2)
        )
        ts_vals = df.loc[near_mask, "Timeshift"].dropna()
        if len(ts_vals) == 0:
            ts_vals = df["Timeshift"].dropna()
        median_shift_sec = float(ts_vals.median()) if len(ts_vals) > 0 else 2400.0
        # Guard against rare pathological shifts
        median_shift_sec = float(np.clip(median_shift_sec, 0.0, 7200.0))

        # Approximate L1 arrival time corresponding to each OMNI (BSN) timestamp
        # Using event-level median shift preserves uniform 5-min grid spacing cleanly
        shift_td = pd.to_timedelta(median_shift_sec, unit="s")
        t_l1_approx = df["Time"] - shift_td

        rel_icme_min = (t_l1_approx - t_icme).dt.total_seconds() / 60.0
        rel_mo_min = (t_l1_approx - t_mo_start).dt.total_seconds() / 60.0
        mo_dur_min = (t_mo_end - t_mo_start).total_seconds() / 60.0
        sheath_dur_min = (t_mo_start - t_icme).total_seconds() / 60.0

        # Assign phase: pre_shock, sheath, mo, post_mo
        phase = np.full(len(df), "post_mo", dtype=object)
        phase[t_l1_approx < t_icme] = "pre_shock"
        phase[(t_l1_approx >= t_icme) & (t_l1_approx < t_mo_start)] = "sheath"
        phase[(t_l1_approx >= t_mo_start) & (t_l1_approx <= t_mo_end)] = "mo"

        # Compute GSE -> GSM clock rotation angle phi_gsm (exact from OMNI's own vectors!)
        # B_y_gsm = B_y_gse cos(psi) - B_z_gse sin(psi)
        # B_z_gsm = B_y_gse sin(psi) + B_z_gse cos(psi)
        # So psi = atan2(By_gse*Bz_gsm - Bz_gse*By_gsm, By_gse*By_gsm + Bz_gse*Bz_gsm)
        num = df["BY_GSE"] * df["BZ_GSM"] - df["BZ_GSE"] * df["BY_GSM"]
        den = df["BY_GSE"] * df["BY_GSM"] + df["BZ_GSE"] * df["BZ_GSM"]
        gse_to_gsm_rad = np.arctan2(num, den).astype("float32")

        mo_mask = phase == "mo"
        mo_df = df.loc[mo_mask]
        sheath_df = df.loc[phase == "sheath"]

        n_mo_total = int(mo_mask.sum())
        n_mo_bz_valid = int(mo_df["BZ_GSM"].notna().sum())
        n_mo_v_valid = int(mo_df["flow_speed"].notna().sum())
        mo_bz_cov = n_mo_bz_valid / n_mo_total if n_mo_total > 0 else 0.0
        mo_v_cov = n_mo_v_valid / n_mo_total if n_mo_total > 0 else 0.0

        # Also compare unshifted vs shifted MO Bz_min against ICMECAT mo_bzmin
        unshifted_mo = df[(df["Time"] >= t_mo_start) & (df["Time"] <= t_mo_end)]
        omni_mo_bzmin_gsm = float(mo_df["BZ_GSM"].min()) if n_mo_bz_valid > 0 else np.nan
        omni_mo_bzmin_gse = float(mo_df["BZ_GSE"].min()) if n_mo_bz_valid > 0 else np.nan
        omni_mo_bmax = float(mo_df["F"].max()) if mo_df["F"].notna().any() else np.nan
        unshifted_bzmin_gse = (
            float(unshifted_mo["BZ_GSE"].min())
            if unshifted_mo["BZ_GSE"].notna().any()
            else np.nan
        )
        sheath_bzmin_gsm = (
            float(sheath_df["BZ_GSM"].min())
            if sheath_df["BZ_GSM"].notna().any()
            else np.nan
        )
        min_symh = (
            float(df.loc[t_l1_approx >= t_icme, "SYM_H"].min())
            if df.loc[t_l1_approx >= t_icme, "SYM_H"].notna().any()
            else np.nan
        )

        # Timing of minimum Bz_GSM within MO
        if n_mo_bz_valid > 0:
            idx_min = mo_df["BZ_GSM"].idxmin()
            t_min_bz_rel_mo_min = float(rel_mo_min.loc[idx_min])
            t_min_bz_frac = t_min_bz_rel_mo_min / mo_dur_min if mo_dur_min > 0 else np.nan
        else:
            t_min_bz_rel_mo_min = np.nan
            t_min_bz_frac = np.nan

        year = int(t_icme.year)
        meta_rows.append(
            {
                "icmecat_id": eid,
                "year": year,
                "solar_cycle": assign_solar_cycle(year),
                "split": assign_split(year),
                "icme_start_time": t_icme,
                "mo_start_time": t_mo_start,
                "mo_end_time": t_mo_end,
                "sheath_dur_hr": sheath_dur_min / 60.0,
                "mo_dur_hr": mo_dur_min / 60.0,
                "median_timeshift_min": median_shift_sec / 60.0,
                "n_mo_pts": n_mo_total,
                "mo_bz_cov": mo_bz_cov,
                "mo_v_cov": mo_v_cov,
                "cat_mo_bzmin": float(row["mo_bzmin"]) if pd.notna(row["mo_bzmin"]) else np.nan,
                "cat_mo_bmax": float(row["mo_bmax"]) if pd.notna(row["mo_bmax"]) else np.nan,
                "omni_mo_bzmin_gsm": omni_mo_bzmin_gsm,
                "omni_mo_bzmin_gse": omni_mo_bzmin_gse,
                "omni_mo_bzmin_gse_unshifted": unshifted_bzmin_gse,
                "omni_mo_bmax": omni_mo_bmax,
                "sheath_bzmin_gsm": sheath_bzmin_gsm,
                "min_symh": min_symh,
                "t_min_bz_hr": t_min_bz_rel_mo_min / 60.0,
                "t_min_bz_frac": t_min_bz_frac,
            }
        )

        out_df = df.copy()
        out_df.insert(0, "icmecat_id", eid)
        out_df["rel_icme_min"] = rel_icme_min.astype("float32")
        out_df["rel_mo_min"] = rel_mo_min.astype("float32")
        out_df["phase"] = phase
        out_df["gse_to_gsm_rad"] = gse_to_gsm_rad
        all_ts.append(out_df)

    meta_df = pd.DataFrame(meta_rows)
    ts_df = pd.concat(all_ts, ignore_index=True)

    meta_path = OUT_DIR / "events_meta.parquet"
    ts_path = OUT_DIR / "omni_events.parquet"
    meta_df.to_parquet(meta_path, index=False)
    ts_df.to_parquet(ts_path, index=False)

    print(f"Saved {len(meta_df)} events -> {meta_path}")
    print(f"Saved {len(ts_df):,} 5-min rows -> {ts_path}")

    # Quick alignment check vs ICMECAT
    valid = meta_df.dropna(subset=["cat_mo_bzmin", "omni_mo_bzmin_gse", "omni_mo_bzmin_gse_unshifted"])
    err_shifted = (valid["omni_mo_bzmin_gse"] - valid["cat_mo_bzmin"]).abs().median()
    err_unshifted = (valid["omni_mo_bzmin_gse_unshifted"] - valid["cat_mo_bzmin"]).abs().median()
    corr_bmax = valid["omni_mo_bmax"].corr(valid["cat_mo_bmax"])
    print(f"\nICMECAT Validation (n={len(valid)}):")
    print(f"  Median |OMNI_Bz_GSE_min - ICMECAT_mo_bzmin| (Timeshift-aligned): {err_shifted:.2f} nT")
    print(f"  Median |OMNI_Bz_GSE_min - ICMECAT_mo_bzmin| (Unshifted):         {err_unshifted:.2f} nT")
    print(f"  Correlation(OMNI_mo_bmax, ICMECAT_mo_bmax):                      {corr_bmax:.4f}")
    print("\nEvents by split:")
    print(meta_df["split"].value_counts().to_string())
    print(f"\nEvents with >=80% MO magnetic coverage: {(meta_df['mo_bz_cov'] >= 0.8).sum()}/{len(meta_df)}")


if __name__ == "__main__":
    main()
