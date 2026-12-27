#!/usr/bin/env python3
"""
Phase 1 Physics Audit & Strict Out-of-Sample Day-1 Baselines.

Evaluates early-entry forecasting of remaining southward Bz_GSM in Wind L1 ICMEs
under a strict solar-cycle split:
  - Train/CV: Solar Cycles 23 + 24 (1995-2019)
  - Held-Out Test: Solar Cycle 25 (2020-2025)

Generates summary metrics and a 4-panel diagnostic figure in results/.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path("/Users/dan/.gemini/antigravity/scratch/cme-bz-forecast")
PROC_DIR = ROOT / "data" / "processed"
RES_DIR = ROOT / "results"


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


def build_feature_table(
    meta: pd.DataFrame, ts: pd.DataFrame, t_obs_hr: float, min_rem_hr: float = 2.0
) -> pd.DataFrame:
    """
    Construct strictly causal features available at t = mo_start + t_obs_hr
    and targets over the remaining MO window (t_obs_hr, mo_end].
    """
    t_obs_min = t_obs_hr * 60.0
    grouped = {eid: g for eid, g in ts.groupby("icmecat_id", sort=False)}
    rows: List[Dict] = []

    for _, m in meta.iterrows():
        eid = m["icmecat_id"]
        if eid not in grouped:
            continue
        if m["mo_dur_hr"] < (t_obs_hr + min_rem_hr):
            continue
        if m["mo_bz_cov"] < 0.70:
            continue

        g = grouped[eid]
        # Strictly causal slices
        pre = g[g["phase"] == "pre_shock"]
        sheath = g[g["phase"] == "sheath"]
        obs_mo = g[(g["phase"] == "mo") & (g["rel_mo_min"] <= t_obs_min)]
        rem_mo = g[(g["phase"] == "mo") & (g["rel_mo_min"] > t_obs_min)]

        if obs_mo["BZ_GSM"].notna().sum() < max(4, int(t_obs_min / 10)):
            continue
        if rem_mo["BZ_GSM"].notna().sum() < 6:
            continue

        t_hr = obs_mo["rel_mo_min"].to_numpy(dtype=float) / 60.0
        bx = obs_mo["BX_GSE"].to_numpy(dtype=float)
        by = obs_mo["BY_GSE"].to_numpy(dtype=float)
        bz_gse = obs_mo["BZ_GSE"].to_numpy(dtype=float)
        bz_gsm = obs_mo["BZ_GSM"].to_numpy(dtype=float)
        bmag = obs_mo["F"].to_numpy(dtype=float)
        v = obs_mo["flow_speed"].to_numpy(dtype=float)

        # Last 30-min state right at forecast time t_obs (fallback to last valid obs_mo value)
        tail = obs_mo[obs_mo["rel_mo_min"] >= t_obs_min - 30.0]
        obs_bz_valid_series = obs_mo["BZ_GSM"].dropna()
        obs_b_valid_series = obs_mo["F"].dropna()
        obs_bz_last_val = (
            float(tail["BZ_GSM"].dropna().mean())
            if tail["BZ_GSM"].notna().any()
            else float(obs_bz_valid_series.iloc[-1])
        )
        obs_b_last_val = (
            float(tail["F"].dropna().mean())
            if tail["F"].notna().any()
            else (float(obs_b_valid_series.iloc[-1]) if len(obs_b_valid_series) else np.nan)
        )

        # Angular rotation rate of magnetic field vector in GSE over [0, t_obs]
        valid_vec = np.isfinite(bx) & np.isfinite(by) & np.isfinite(bz_gse) & (bmag > 0.5)
        rot_total_deg = np.nan
        rot_z_change = np.nan
        if valid_vec.sum() >= 4:
            vmat = np.column_stack([bx[valid_vec], by[valid_vec], bz_gse[valid_vec]])
            norms = np.linalg.norm(vmat, axis=1, keepdims=True)
            u = vmat / np.clip(norms, 1e-6, None)
            cos_step = np.clip(np.sum(u[:-1] * u[1:], axis=1), -1.0, 1.0)
            rot_total_deg = float(np.degrees(np.arccos(cos_step)).sum())
            rot_z_change = float(bz_gse[valid_vec][-1] - bz_gse[valid_vec][0])

        # Targets over remaining MO (strictly > t_obs_min)
        rem_bz = rem_mo["BZ_GSM"].dropna().to_numpy(dtype=float)
        rem_bz_min = float(np.min(rem_bz))
        rem_bz_mean = float(np.mean(rem_bz))
        # Integrated southward flux in nT * hr (5 min = 1/12 hr)
        rem_south_flux = float(np.sum(np.maximum(0.0, -rem_bz)) / 12.0)

        # Known deterministic GSE->GSM angle at forecast time (and seasonal cos/sin)
        doy = m["mo_start_time"].day_of_year
        psi_now = float(obs_mo["gse_to_gsm_rad"].dropna().iloc[-1]) if obs_mo["gse_to_gsm_rad"].notna().any() else 0.0

        def _stat(s: pd.Series, fn: str) -> float:
            s = s.dropna()
            if len(s) == 0:
                return np.nan
            return float(getattr(s, fn)())

        feat = {
            "icmecat_id": eid,
            "year": int(m["year"]),
            "solar_cycle": m["solar_cycle"],
            "split": m["split"],
            "mo_dur_hr": float(m["mo_dur_hr"]),
            "sheath_dur_hr": float(m["sheath_dur_hr"]),
            "min_symh": float(m["min_symh"]) if pd.notna(m["min_symh"]) else np.nan,
            # Targets
            "rem_bz_min": rem_bz_min,
            "rem_bz_mean": rem_bz_mean,
            "rem_south_flux": rem_south_flux,
            # Pre-shock ambient wind
            "pre_v_mean": _stat(pre["flow_speed"], "mean"),
            "pre_b_mean": _stat(pre["F"], "mean"),
            "pre_n_mean": _stat(pre["proton_density"], "mean"),
            # Sheath features (causal: sheath happened before MO!)
            "has_sheath": float(m["sheath_dur_hr"] > 0.25),
            "sheath_b_max": _stat(sheath["F"], "max"),
            "sheath_b_mean": _stat(sheath["F"], "mean"),
            "sheath_bz_min": _stat(sheath["BZ_GSM"], "min"),
            "sheath_bz_mean": _stat(sheath["BZ_GSM"], "mean"),
            "sheath_v_max": _stat(sheath["flow_speed"], "max"),
            "sheath_v_mean": _stat(sheath["flow_speed"], "mean"),
            "sheath_pdyn_max": _stat(sheath["Pressure"], "max"),
            "sheath_rms_b_mean": _stat(sheath["RMS_SD_B"], "mean"),
            # Leading MO magnetic features [0, t_obs]
            "obs_b_max": _stat(obs_mo["F"], "max"),
            "obs_b_mean": _stat(obs_mo["F"], "mean"),
            "obs_b_last": obs_b_last_val,
            "obs_b_slope": safe_slope(t_hr, bmag),
            "obs_bz_min": _stat(obs_mo["BZ_GSM"], "min"),
            "obs_bz_max": _stat(obs_mo["BZ_GSM"], "max"),
            "obs_bz_mean": _stat(obs_mo["BZ_GSM"], "mean"),
            "obs_bz_last": obs_bz_last_val,
            "obs_bz_slope": safe_slope(t_hr, bz_gsm),
            "obs_bz_gse_mean": _stat(obs_mo["BZ_GSE"], "mean"),
            "obs_bz_gse_slope": safe_slope(t_hr, bz_gse),
            "obs_by_gse_mean": _stat(obs_mo["BY_GSE"], "mean"),
            "obs_by_gse_slope": safe_slope(t_hr, by),
            "obs_by_gsm_mean": _stat(obs_mo["BY_GSM"], "mean"),
            "obs_bx_gse_mean": _stat(obs_mo["BX_GSE"], "mean"),
            "obs_bx_gse_slope": safe_slope(t_hr, bx),
            "obs_rot_total_deg": rot_total_deg,
            "obs_rot_z_change": rot_z_change,
            "obs_rms_b_mean": _stat(obs_mo["RMS_SD_B"], "mean"),
            # Leading MO plasma features [0, t_obs]
            "obs_v_max": _stat(obs_mo["flow_speed"], "max"),
            "obs_v_mean": _stat(obs_mo["flow_speed"], "mean"),
            "obs_v_slope": safe_slope(t_hr, v),  # negative = radial expansion!
            "obs_n_mean": _stat(obs_mo["proton_density"], "mean"),
            "obs_t_log_mean": float(np.log10(max(_stat(obs_mo["T"], "mean"), 1.0)))
            if np.isfinite(_stat(obs_mo["T"], "mean"))
            else np.nan,
            "obs_beta_log_mean": float(np.log10(max(_stat(obs_mo["Beta"], "mean"), 1e-4)))
            if np.isfinite(_stat(obs_mo["Beta"], "mean"))
            else np.nan,
            "obs_pdyn_mean": _stat(obs_mo["Pressure"], "mean"),
            # Velocity jump across shock/leading edge
            "dv_shock": _stat(obs_mo["flow_speed"], "max") - _stat(pre["flow_speed"], "mean"),
            # Known orbital/dipole phase (Russell-McPherron effect)
            "psi_now_sin": float(np.sin(psi_now)),
            "psi_now_cos": float(np.cos(psi_now)),
            "doy_sin": float(np.sin(2 * np.pi * doy / 365.25)),
            "doy_cos": float(np.cos(2 * np.pi * doy / 365.25)),
        }
        rows.append(feat)

    return pd.DataFrame(rows)


def evaluate_cutoff(df: pd.DataFrame, t_obs_hr: float) -> Dict:
    meta_cols = {
        "icmecat_id",
        "year",
        "solar_cycle",
        "split",
        "mo_dur_hr",
        "min_symh",
        "rem_bz_min",
        "rem_bz_mean",
        "rem_south_flux",
    }
    feat_cols = [c for c in df.columns if c not in meta_cols]

    tr = df[df["split"].isin(["train", "val"])].reset_index(drop=True)
    te = df[df["split"] == "test_sc25"].reset_index(drop=True)

    X_tr, y_tr = tr[feat_cols], tr["rem_bz_min"].to_numpy()
    X_te, y_te = te[feat_cols], te["rem_bz_min"].to_numpy()

    # 1. Climatology
    pred_clim = np.full_like(y_te, float(np.mean(y_tr)))
    # 2. Persistence (last observed Bz or min observed Bz)
    pred_pers_min = te["obs_bz_min"].to_numpy()
    pred_pers_last = te["obs_bz_last"].to_numpy()

    # 3. Ridge regression
    ridge = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("reg", Ridge(alpha=50.0)),
        ]
    )
    ridge.fit(X_tr, y_tr)
    pred_ridge = ridge.predict(X_te)

    # 4. HistGradientBoostingRegressor
    gbdt = HistGradientBoostingRegressor(
        max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=15, l2_regularization=5.0, random_state=42
    )
    gbdt.fit(X_tr, y_tr)
    pred_gbdt = gbdt.predict(X_te)

    # Classification for severe southward event: rem_bz_min <= -10 nT and <= -15 nT
    clf_metrics = {}
    for thresh in (-10.0, -15.0):
        yt_tr = (y_tr <= thresh).astype(int)
        yt_te = (y_te <= thresh).astype(int)
        base_rate = float(yt_tr.mean())
        bs_clim = brier_score_loss(yt_te, np.full_like(yt_te, base_rate, dtype=float))

        # Logistic baseline
        lr = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("clf", LogisticRegression(C=0.2, max_iter=1000)),
            ]
        )
        lr.fit(X_tr, yt_tr)
        p_lr = lr.predict_proba(X_te)[:, 1]

        # GBDT classifier
        gclf = HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=120, min_samples_leaf=15, l2_regularization=5.0, random_state=42
        )
        gclf.fit(X_tr, yt_tr)
        p_gb = gclf.predict_proba(X_te)[:, 1]

        # Persistence score (higher -obs_bz_min => higher risk)
        s_pers = -te["obs_bz_min"].to_numpy()

        clf_metrics[thresh] = {
            "n_pos_tr": int(yt_tr.sum()),
            "n_pos_te": int(yt_te.sum()),
            "pers_roc": float(roc_auc_score(yt_te, s_pers)),
            "pers_pr": float(average_precision_score(yt_te, s_pers)),
            "lr_roc": float(roc_auc_score(yt_te, p_lr)),
            "lr_pr": float(average_precision_score(yt_te, p_lr)),
            "lr_bss": float(1.0 - brier_score_loss(yt_te, p_lr) / bs_clim),
            "gb_roc": float(roc_auc_score(yt_te, p_gb)),
            "gb_pr": float(average_precision_score(yt_te, p_gb)),
            "gb_bss": float(1.0 - brier_score_loss(yt_te, p_gb) / bs_clim),
        }

    # Sleeper storm analysis: obs_bz_min > -10 nT in first t_obs_hr, but rem_bz_min <= -15 nT
    sleepers_all = df[(df["obs_bz_min"] > -10.0) & (df["rem_bz_min"] <= -15.0)]
    severe_all = df[df["rem_bz_min"] <= -15.0]
    sleepers_10 = df[(df["obs_bz_min"] > -5.0) & (df["rem_bz_min"] <= -10.0)]
    mod_all = df[df["rem_bz_min"] <= -10.0]

    return {
        "t_obs_hr": t_obs_hr,
        "n_tr": len(tr),
        "n_te": len(te),
        "clim_mae": float(mean_absolute_error(y_te, pred_clim)),
        "pers_min_mae": float(mean_absolute_error(y_te, pred_pers_min)),
        "pers_last_mae": float(mean_absolute_error(y_te, pred_pers_last)),
        "ridge_mae": float(mean_absolute_error(y_te, pred_ridge)),
        "ridge_rmse": float(root_mean_squared_error(y_te, pred_ridge)),
        "ridge_r2": float(r2_score(y_te, pred_ridge)),
        "gbdt_mae": float(mean_absolute_error(y_te, pred_gbdt)),
        "gbdt_rmse": float(root_mean_squared_error(y_te, pred_gbdt)),
        "gbdt_r2": float(r2_score(y_te, pred_gbdt)),
        "n_severe_all": len(severe_all),
        "n_sleepers_15": len(sleepers_all),
        "n_mod_all": len(mod_all),
        "n_sleepers_10": len(sleepers_10),
        "clf": clf_metrics,
        "te_df": te.assign(pred_ridge=pred_ridge, pred_gbdt=pred_gbdt),
        "all_df": df,
    }


def make_diagnostic_figure(meta: pd.DataFrame, ts: pd.DataFrame, results: List[Dict]) -> Path:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    res_2h = [r for r in results if r["t_obs_hr"] == 2.0][0]
    df2 = res_2h["all_df"]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5), dpi=160)
    fig.patch.set_facecolor("white")

    # Panel A: Fractional timing of peak southward Bz inside Magnetic Obstacle
    ax = axes[0, 0]
    valid_meta = meta[(meta["mo_bz_cov"] >= 0.7) & (meta["omni_mo_bzmin_gsm"] <= -10.0)]
    ax.hist(
        valid_meta["t_min_bz_frac"].clip(0, 1),
        bins=10,
        color="#2563eb",
        alpha=0.82,
        edgecolor="white",
    )
    later_frac = (valid_meta["t_min_bz_frac"] >= 0.3).mean() * 100
    ax.axvline(0.3, color="#dc2626", ls="--", lw=1.6, label=f"{later_frac:.0f}% occur after 30% of MO")
    ax.set_title("A. When Peak Southward Bz Hits Inside the Magnetic Obstacle\n(Events with min Bz <= -10 nT)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Normalized Position Inside Magnetic Obstacle (0 = start, 1 = end)")
    ax.set_ylabel("Number of Storms")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)

    # Panel B: First-2h observed min Bz vs Remaining min Bz (Sleeper Quadrant!)
    ax = axes[0, 1]
    sc2324 = df2[df2["split"] != "test_sc25"]
    sc25 = df2[df2["split"] == "test_sc25"]
    ax.axvspan(-10, 15, ymin=0, ymax=1, color="#fef2f2", alpha=0.0)
    # Shade sleeper zone: obs_bz_min > -10 and rem_bz_min <= -15
    ax.fill_between([-10, 15], -65, -15, color="#fee2e2", alpha=0.65, label="Sleeper Zone (mild first 2h -> severe <= -15 nT)")
    ax.scatter(sc2324["obs_bz_min"], sc2324["rem_bz_min"], s=22, alpha=0.55, color="#64748b", label="SC23+24 (Train/Val)")
    ax.scatter(sc25["obs_bz_min"], sc25["rem_bz_min"], s=34, alpha=0.9, color="#dc2626", edgecolors="white", lw=0.4, label="SC25 (Held-Out Test)")
    ax.plot([-60, 15], [-60, 15], "k--", lw=1.0, alpha=0.5, label="Persistence (y = x)")
    ax.axhline(-15, color="#991b1b", ls=":", lw=1.0)
    ax.axvline(-10, color="#991b1b", ls=":", lw=1.0)
    ax.set_xlim(-55, 12)
    ax.set_ylim(-62, 10)
    ax.set_title("B. Persistence Fails on 'Sleeper' North-to-South Storms (T_obs = 2h)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Min Bz_GSM Observed in First 2 Hours (nT)")
    ax.set_ylabel("Min Bz_GSM in Remaining Magnetic Obstacle (nT)")
    ax.legend(fontsize=8, loc="lower right", frameon=True, facecolor="white", framealpha=0.9)
    ax.grid(alpha=0.25)

    # Panel C: Real SC25 North-to-South sleeper example
    ax = axes[1, 0]
    sc25_sleepers = sc25[(sc25["obs_bz_min"] > -8.0) & (sc25["rem_bz_min"] <= -15.0)].sort_values("rem_bz_min")
    if len(sc25_sleepers) == 0:
        sc25_sleepers = df2[(df2["obs_bz_min"] > -8.0) & (df2["rem_bz_min"] <= -15.0)].sort_values("rem_bz_min")
    if len(sc25_sleepers) > 0:
        ex_row = sc25_sleepers.iloc[0]
        ex_id = ex_row["icmecat_id"]
        g = ts[ts["icmecat_id"] == ex_id]
        g = g[(g["rel_mo_min"] >= -360) & (g["rel_mo_min"] <= ex_row["mo_dur_hr"] * 60 + 180)]
        t_h = g["rel_mo_min"] / 60.0
        ax.plot(t_h, g["F"], color="#1e293b", lw=1.3, label="|B| (nT)")
        ax.plot(t_h, g["BZ_GSM"], color="#dc2626", lw=1.8, label="Bz_GSM (nT)")
        ax.plot(t_h, g["BY_GSE"], color="#2563eb", lw=1.1, alpha=0.7, label="By_GSE (nT)")
        ax.axhline(0, color="gray", lw=0.8)
        ax.axvline(0, color="#0f766e", ls="--", lw=1.3, label="MO Start (t=0)")
        ax.axvline(2.0, color="#d97706", ls="-.", lw=1.6, label="Forecast Cutoff (t=2h)")
        ax.axvline(ex_row["mo_dur_hr"], color="#0f766e", ls=":", lw=1.1)
        ax.axvspan(0, 2.0, color="#fef3c7", alpha=0.45)
        ax.set_title(
            f"C. Real Sleeper Storm Example: {ex_id}\n"
            f"(First 2h min Bz={ex_row['obs_bz_min']:.1f} nT -> Later min Bz={ex_row['rem_bz_min']:.1f} nT, SYM-H={ex_row['min_symh']:.0f} nT)",
            fontsize=10.5,
            fontweight="bold",
        )
        ax.set_xlabel("Hours Since Magnetic Obstacle Onset")
        ax.set_ylabel("Magnetic Field (nT)")
        ax.legend(fontsize=8, loc="lower left", ncol=2, frameon=True, facecolor="white")
        ax.grid(alpha=0.25)

    # Panel D: Day-1 Baseline MAE across observation horizons on Held-Out SC25
    ax = axes[1, 1]
    horizons = [r["t_obs_hr"] for r in results]
    ax.plot(horizons, [r["clim_mae"] for r in results], "o--", color="#64748b", lw=1.8, label="Climatology")
    ax.plot(horizons, [r["pers_min_mae"] for r in results], "s--", color="#dc2626", lw=1.8, label="Persistence (obs min Bz)")
    ax.plot(horizons, [r["ridge_mae"] for r in results], "^-", color="#2563eb", lw=2.2, label="Day-1 Ridge (causal features)")
    ax.plot(horizons, [r["gbdt_mae"] for r in results], "D-", color="#059669", lw=2.2, label="Day-1 GBDT (causal features)")
    ax.set_title("D. Held-Out Solar Cycle 25 Baselines (MAE on Remaining Min Bz)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Observation Window After MO Onset (Hours)")
    ax.set_ylabel("MAE on Remaining Min Bz_GSM (nT)  [Lower = Better]")
    ax.set_xticks(horizons)
    ax.legend(fontsize=8.5, frameon=True, facecolor="white")
    ax.grid(alpha=0.25)

    plt.tight_layout()
    out_path = RES_DIR / "phase1_physics_audit.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    meta = pd.read_parquet(PROC_DIR / "events_meta.parquet")
    ts = pd.read_parquet(PROC_DIR / "omni_events.parquet")

    print("=== DATASET OVERVIEW ===")
    for sc in ["SC23", "SC24", "SC25"]:
        sub = meta[meta["solar_cycle"] == sc]
        sev10 = (sub["omni_mo_bzmin_gsm"] <= -10).sum()
        sev15 = (sub["omni_mo_bzmin_gsm"] <= -15).sum()
        cov80 = (sub["mo_bz_cov"] >= 0.8).sum()
        print(
            f"  {sc}: n={len(sub):3d} | >=80% cov={cov80:3d} | med MO dur={sub['mo_dur_hr'].median():4.1f}h "
            f"| Bz<=-10nT: {sev10:3d} | Bz<=-15nT: {sev15:2d}"
        )

    print("\n=== STRICT OUT-OF-SAMPLE BENCHMARK (Train: SC23+24 1995-2019 -> Test: SC25 2020-2025) ===")
    results = []
    for t_obs in (1.0, 2.0, 3.0, 4.0):
        df_t = build_feature_table(meta, ts, t_obs_hr=t_obs, min_rem_hr=2.0)
        res = evaluate_cutoff(df_t, t_obs)
        results.append(res)
        c10 = res["clf"][-10.0]
        c15 = res["clf"][-15.0]
        print(
            f"\n[T_obs = {t_obs:.0f}h] n_train={res['n_tr']}, n_test_SC25={res['n_te']} | "
            f"Sleepers (obs>-10 -> rem<=-15): {res['n_sleepers_15']}/{res['n_severe_all']} "
            f"({100*res['n_sleepers_15']/max(res['n_severe_all'],1):.0f}% of severe storms!)"
        )
        print(
            f"  Reg MAE (nT) -> Clim: {res['clim_mae']:.2f} | Pers(min): {res['pers_min_mae']:.2f} | "
            f"Pers(last): {res['pers_last_mae']:.2f} | Ridge: {res['ridge_mae']:.2f} (R2={res['ridge_r2']:.3f}) | "
            f"GBDT: {res['gbdt_mae']:.2f} (R2={res['gbdt_r2']:.3f})"
        )
        print(
            f"  P(rem Bz<=-10nT) [pos={c10['n_pos_te']}] -> "
            f"Pers ROC={c10['pers_roc']:.3f} PR={c10['pers_pr']:.3f} | "
            f"LR ROC={c10['lr_roc']:.3f} PR={c10['lr_pr']:.3f} BSS={c10['lr_bss']:+.3f} | "
            f"GBDT ROC={c10['gb_roc']:.3f} PR={c10['gb_pr']:.3f} BSS={c10['gb_bss']:+.3f}"
        )
        print(
            f"  P(rem Bz<=-15nT) [pos={c15['n_pos_te']}] -> "
            f"Pers ROC={c15['pers_roc']:.3f} PR={c15['pers_pr']:.3f} | "
            f"LR ROC={c15['lr_roc']:.3f} PR={c15['lr_pr']:.3f} BSS={c15['lr_bss']:+.3f} | "
            f"GBDT ROC={c15['gb_roc']:.3f} PR={c15['gb_pr']:.3f} BSS={c15['gb_bss']:+.3f}"
        )

    # Save top SC25 sleeper storms table for inspection
    res_2h = [r for r in results if r["t_obs_hr"] == 2.0][0]
    te2 = res_2h["te_df"]
    sleepers_sc25 = te2[(te2["obs_bz_min"] > -10.0) & (te2["rem_bz_min"] <= -15.0)].sort_values("rem_bz_min")
    print(f"\n=== HELD-OUT SOLAR CYCLE 25 SLEEPER STORMS AT T_obs=2h (n={len(sleepers_sc25)}) ===")
    if len(sleepers_sc25) > 0:
        cols = ["icmecat_id", "mo_dur_hr", "obs_bz_min", "obs_bz_mean", "rem_bz_min", "pred_ridge", "pred_gbdt", "min_symh"]
        print(sleepers_sc25[cols].to_string(index=False, float_format=lambda x: f"{x:6.1f}"))

    fig_path = make_diagnostic_figure(meta, ts, results)
    print(f"\nSaved diagnostic figure -> {fig_path}")


if __name__ == "__main__":
    main()
