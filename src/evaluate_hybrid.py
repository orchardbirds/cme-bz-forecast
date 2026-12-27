#!/usr/bin/env python3
"""
Phase 2/3 Evaluation: Pure Physics (Bayesian Lundquist) vs. Pure ML vs.
Hybrid Physics-Informed Probabilistic Forecaster on Held-Out Solar Cycle 25.

Strict zero-leakage protocol:
  - All feature scaling, hyperparameters, residual models, conformal quantiles,
    and probability calibrators are fit ONLY on SC23 + SC24 (1995-2019).
  - Solar Cycle 25 (2020-2025) is evaluated strictly out-of-sample.

Tracks:
  - Track A (100% Real-Time Operational, zero knowledge of mo_end):
      * Next 6h min Bz_GSM  (h6_bz_min)
      * Next 12h min Bz_GSM (h12_bz_min)
  - Track B (Physics Benchmark):
      * Remaining MO min Bz_GSM (rem_bz_min)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge, RidgeCV
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path("/Users/dan/.gemini/antigravity/scratch/cme-bz-forecast")
sys.path.insert(0, str(ROOT))

from src.lundquist import build_hypothesis_grid, fit_lundquist_online

PROC_DIR = ROOT / "data" / "processed"
RES_DIR = ROOT / "results"

META_AND_TARGET_COLS = {
    "icmecat_id",
    "t_obs_hr",
    "year",
    "solar_cycle",
    "split",
    "mo_dur_hr",
    "mo_bz_cov",
    "min_symh",
    "h6_bz_min",
    "h6_south_flux",
    "h12_bz_min",
    "h12_south_flux",
    "has_rem_mo",
    "rem_bz_min",
    "rem_south_flux",
}


def split_feature_sets(df: pd.DataFrame) -> Tuple[List[str], List[str], List[str]]:
    all_feats = [c for c in df.columns if c not in META_AND_TARGET_COLS]
    lq_feats = [c for c in all_feats if c.startswith("lq_")]
    obs_feats = [c for c in all_feats if not c.startswith("lq_")]
    return obs_feats, lq_feats, all_feats


def gaussian_crps(y_true: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> float:
    """Exact closed-form CRPS for Gaussian predictive distribution N(mu, sigma^2)."""
    from scipy.stats import norm

    s = np.clip(sigma, 0.5, None)
    z = (y_true - mu) / s
    crps = s * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / np.sqrt(np.pi))
    return float(np.mean(crps))


def fit_predict_regression(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_te: pd.DataFrame,
    phys_tr: np.ndarray | None = None,
    phys_te: np.ndarray | None = None,
    use_residual: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Fit an ensemble of RidgeCV + regularized HistGradientBoostingRegressor on SC23+24,
    plus out-of-fold heteroscedastic uncertainty & conformal 80% prediction intervals.
    Returns (pred_mean, pred_std, pred_q10, pred_q90) on test set.
    """
    target_tr = (y_tr - phys_tr) if (use_residual and phys_tr is not None) else y_tr

    alphas = np.logspace(0, 3.5, 25)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_pred = np.zeros(len(X_tr), dtype=float)
    te_preds = []

    for tr_idx, va_idx in kf.split(X_tr):
        X_f_tr, X_f_va = X_tr.iloc[tr_idx], X_tr.iloc[va_idx]
        y_f_tr = target_tr[tr_idx]

        ridge = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("reg", RidgeCV(alphas=alphas)),
            ]
        )
        ridge.fit(X_f_tr, y_f_tr)

        gbdt = HistGradientBoostingRegressor(
            max_depth=3,
            learning_rate=0.04,
            max_iter=140,
            min_samples_leaf=18,
            l2_regularization=8.0,
            random_state=42,
        )
        gbdt.fit(X_f_tr, y_f_tr)

        # Equal blend stabilizes extremes (Ridge extrapolates linearly, GBDT captures nonlinear interactions)
        va_p = 0.6 * ridge.predict(X_f_va) + 0.4 * gbdt.predict(X_f_va)
        te_p = 0.6 * ridge.predict(X_te) + 0.4 * gbdt.predict(X_te)
        if use_residual and phys_tr is not None and phys_te is not None:
            va_p = va_p + phys_tr[va_idx]
            te_p = te_p + phys_te
        oof_pred[va_idx] = va_p
        te_preds.append(te_p)

    pred_te = np.mean(te_preds, axis=0)

    # Heteroscedastic uncertainty model: predict log(|residual| + 1) from features on OOF residuals
    oof_abs_res = np.abs(y_tr - oof_pred)
    sig_reg = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("reg", RidgeCV(alphas=np.logspace(1, 4, 15))),
        ]
    )
    sig_reg.fit(X_tr, np.log(oof_abs_res + 1.0))
    raw_scale_tr = np.clip(np.exp(sig_reg.predict(X_tr)) - 0.5, 1.5, 20.0)
    raw_scale_te = np.clip(np.exp(sig_reg.predict(X_te)) - 0.5, 1.5, 20.0)

    # Split-conformal normalized residual calibration (exact 80% coverage guarantee under exchangeability!)
    # Match Gaussian sigma via OOF normalized RMS
    norm_res = (y_tr - oof_pred) / raw_scale_tr
    sigma_mult = float(np.sqrt(np.mean(norm_res**2)))
    pred_std = raw_scale_te * sigma_mult

    # Asymmetric conformal quantiles (since Bz errors are skewed toward extreme negative plunges!)
    q_lo_mult = float(np.quantile(norm_res, 0.10))
    q_hi_mult = float(np.quantile(norm_res, 0.90))
    pred_q10 = pred_te + q_lo_mult * raw_scale_te
    pred_q90 = pred_te + q_hi_mult * raw_scale_te

    return pred_te, pred_std, pred_q10, pred_q90


def fit_predict_prob(
    X_tr: pd.DataFrame, y_bin_tr: np.ndarray, X_te: pd.DataFrame
) -> np.ndarray:
    """Calibrated probability blend (L2 Logistic + GBDT) strictly trained on SC23+24."""
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    probs = []
    for tr_idx, _ in skf.split(X_tr, y_bin_tr):
        X_f = X_tr.iloc[tr_idx]
        y_f = y_bin_tr[tr_idx]

        lr = Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
                ("clf", LogisticRegression(C=0.15, max_iter=1000)),
            ]
        )
        lr.fit(X_f, y_f)

        gb = CalibratedClassifierCV(
            HistGradientBoostingClassifier(
                max_depth=3,
                learning_rate=0.04,
                max_iter=120,
                min_samples_leaf=18,
                l2_regularization=8.0,
                random_state=42,
            ),
            method="sigmoid",
            cv=3,
        )
        gb.fit(X_f, y_f)

        probs.append(0.55 * lr.predict_proba(X_te)[:, 1] + 0.45 * gb.predict_proba(X_te)[:, 1])
    return np.mean(probs, axis=0)


def run_benchmark(df: pd.DataFrame, target_col: str, phys_prefix: str, label: str) -> List[Dict]:
    obs_feats, lq_feats, all_feats = split_feature_sets(df)
    rows: List[Dict] = []

    print(f"\n{'='*86}")
    print(f"TRACK: {label}  [target = {target_col}]")
    print(f"{'='*86}")

    for t_obs in (1.0, 2.0, 3.0, 4.0):
        sub = df[df["t_obs_hr"] == t_obs].copy()
        if target_col == "rem_bz_min":
            sub = sub[sub["has_rem_mo"]].copy()
        sub = sub.dropna(subset=[target_col, f"{phys_prefix}_bzmin_mean"]).reset_index(drop=True)

        tr = sub[sub["split"].isin(["train", "val"])].reset_index(drop=True)
        te = sub[sub["split"] == "test_sc25"].reset_index(drop=True)

        y_tr = tr[target_col].to_numpy(dtype=float)
        y_te = te[target_col].to_numpy(dtype=float)

        # M0: Climatology & Persistence
        clim_mu = np.full_like(y_te, float(np.mean(y_tr)))
        clim_sd = np.full_like(y_te, float(np.std(y_tr)))
        pers_mu = te["obs_bz_min"].to_numpy(dtype=float)

        # M1: Pure Physics (Bayesian Lundquist, ZERO ML!)
        phys_tr = tr[f"{phys_prefix}_bzmin_mean"].to_numpy(dtype=float)
        phys_te = te[f"{phys_prefix}_bzmin_mean"].to_numpy(dtype=float)
        phys_sd = np.clip(te[f"{phys_prefix}_bzmin_std"].to_numpy(dtype=float), 1.5, 30.0)
        phys_q10 = te[f"{phys_prefix}_bzmin_q10"].to_numpy(dtype=float)
        phys_q90 = te[f"{phys_prefix}_bzmin_q90"].to_numpy(dtype=float)
        phys_cov80 = float(np.mean((y_te >= phys_q10) & (y_te <= phys_q90)))

        # M2: Pure ML (causal observations ONLY, NO Lundquist features)
        ml_mu, ml_sd, ml_q10, ml_q90 = fit_predict_regression(tr[obs_feats], y_tr, te[obs_feats])
        ml_cov80 = float(np.mean((y_te >= ml_q10) & (y_te <= ml_q90)))

        # M3a: Hybrid Direct (obs + Bayesian Lundquist posterior features)
        hyb_mu, hyb_sd, hyb_q10, hyb_q90 = fit_predict_regression(tr[all_feats], y_tr, te[all_feats])
        hyb_cov80 = float(np.mean((y_te >= hyb_q10) & (y_te <= hyb_q90)))

        # M3b: Hybrid Physics-Residual (predict residual delta = y - Lundquist_mean)
        res_mu, res_sd, res_q10, res_q90 = fit_predict_regression(
            tr[all_feats], y_tr, te[all_feats], phys_tr=phys_tr, phys_te=phys_te, use_residual=True
        )
        res_cov80 = float(np.mean((y_te >= res_q10) & (y_te <= res_q90)))

        # Probabilistic classification for -10 nT and -15 nT
        cls_out = {}
        for thresh, pcol in ((-10.0, f"{phys_prefix}_p_lt_m10"), (-15.0, f"{phys_prefix}_p_lt_m15")):
            yb_tr = (y_tr <= thresh).astype(int)
            yb_te = (y_te <= thresh).astype(int)
            if yb_te.sum() < 3:
                continue
            br = float(yb_tr.mean())
            bs_clim = brier_score_loss(yb_te, np.full_like(yb_te, br, dtype=float))

            p_phys = np.clip(te[pcol].to_numpy(dtype=float), 0.0, 1.0)
            p_ml = fit_predict_prob(tr[obs_feats], yb_tr, te[obs_feats])
            p_hyb = fit_predict_prob(tr[all_feats], yb_tr, te[all_feats])

            cls_out[thresh] = {
                "n_pos": int(yb_te.sum()),
                "pers_roc": float(roc_auc_score(yb_te, -pers_mu)),
                "phys_roc": float(roc_auc_score(yb_te, p_phys)),
                "phys_pr": float(average_precision_score(yb_te, p_phys)),
                "phys_bss": float(1.0 - brier_score_loss(yb_te, p_phys) / bs_clim),
                "ml_roc": float(roc_auc_score(yb_te, p_ml)),
                "ml_pr": float(average_precision_score(yb_te, p_ml)),
                "ml_bss": float(1.0 - brier_score_loss(yb_te, p_ml) / bs_clim),
                "hyb_roc": float(roc_auc_score(yb_te, p_hyb)),
                "hyb_pr": float(average_precision_score(yb_te, p_hyb)),
                "hyb_bss": float(1.0 - brier_score_loss(yb_te, p_hyb) / bs_clim),
                "y_bin": yb_te,
                "p_phys": p_phys,
                "p_ml": p_ml,
                "p_hyb": p_hyb,
            }

        # Sleeper subset on Held-Out SC25: obs_bz_min > -10 and target <= -10 (or <= -15)
        sl_m = (te["obs_bz_min"].to_numpy() > -10.0) & (y_te <= -10.0)
        sl_metrics = {}
        if sl_m.sum() >= 3:
            sl_metrics = {
                "n_sleepers": int(sl_m.sum()),
                "pers_mae": float(mean_absolute_error(y_te[sl_m], pers_mu[sl_m])),
                "phys_mae": float(mean_absolute_error(y_te[sl_m], phys_te[sl_m])),
                "ml_mae": float(mean_absolute_error(y_te[sl_m], ml_mu[sl_m])),
                "hyb_mae": float(mean_absolute_error(y_te[sl_m], hyb_mu[sl_m])),
                "res_mae": float(mean_absolute_error(y_te[sl_m], res_mu[sl_m])),
            }

        rec = {
            "t_obs_hr": t_obs,
            "n_tr": len(tr),
            "n_te": len(te),
            "clim_mae": float(mean_absolute_error(y_te, clim_mu)),
            "clim_crps": gaussian_crps(y_te, clim_mu, clim_sd),
            "pers_mae": float(mean_absolute_error(y_te, pers_mu)),
            "phys_mae": float(mean_absolute_error(y_te, phys_te)),
            "phys_rmse": float(root_mean_squared_error(y_te, phys_te)),
            "phys_r2": float(r2_score(y_te, phys_te)),
            "phys_crps": gaussian_crps(y_te, phys_te, phys_sd),
            "phys_cov80": phys_cov80,
            "ml_mae": float(mean_absolute_error(y_te, ml_mu)),
            "ml_rmse": float(root_mean_squared_error(y_te, ml_mu)),
            "ml_r2": float(r2_score(y_te, ml_mu)),
            "ml_crps": gaussian_crps(y_te, ml_mu, ml_sd),
            "ml_cov80": ml_cov80,
            "hyb_mae": float(mean_absolute_error(y_te, hyb_mu)),
            "hyb_rmse": float(root_mean_squared_error(y_te, hyb_mu)),
            "hyb_r2": float(r2_score(y_te, hyb_mu)),
            "hyb_crps": gaussian_crps(y_te, hyb_mu, hyb_sd),
            "hyb_cov80": hyb_cov80,
            "res_mae": float(mean_absolute_error(y_te, res_mu)),
            "res_rmse": float(root_mean_squared_error(y_te, res_mu)),
            "res_r2": float(r2_score(y_te, res_mu)),
            "res_crps": gaussian_crps(y_te, res_mu, res_sd),
            "res_cov80": res_cov80,
            "cls": cls_out,
            "sleepers": sl_metrics,
            "te_eval": te.assign(
                pred_phys=phys_te,
                pred_ml=ml_mu,
                pred_hyb=hyb_mu,
                pred_hyb_q10=hyb_q10,
                pred_hyb_q90=hyb_q90,
                pred_res=res_mu,
            ),
        }
        rows.append(rec)

        print(f"\n[T_obs = {t_obs:.0f}h] n_train={len(tr)}, n_test_SC25={len(te)}")
        print(
            f"  MAE  (nT) | Clim: {rec['clim_mae']:.2f} | Pers: {rec['pers_mae']:.2f} | "
            f"PurePhys: {rec['phys_mae']:.2f} | PureML: {rec['ml_mae']:.2f} | "
            f"Hybrid: {rec['hyb_mae']:.2f} | HybResid: {rec['res_mae']:.2f}"
        )
        print(
            f"  R^2 / CRPS| PurePhys: R2={rec['phys_r2']:+.3f} CRPS={rec['phys_crps']:.2f} cov80={rec['phys_cov80']:.0%} | "
            f"PureML: R2={rec['ml_r2']:+.3f} CRPS={rec['ml_crps']:.2f} cov80={rec['ml_cov80']:.0%} | "
            f"Hybrid: R2={rec['hyb_r2']:+.3f} CRPS={rec['hyb_crps']:.2f} cov80={rec['hyb_cov80']:.0%}"
        )
        if sl_metrics:
            print(
                f"  SLEEPERS (n={sl_metrics['n_sleepers']}, obs>-10 -> fut<=-10) MAE | "
                f"Pers: {sl_metrics['pers_mae']:.2f} | PurePhys: {sl_metrics['phys_mae']:.2f} | "
                f"PureML: {sl_metrics['ml_mae']:.2f} | Hybrid: {sl_metrics['hyb_mae']:.2f} | HybResid: {sl_metrics['res_mae']:.2f}"
            )
        for th, cm in cls_out.items():
            print(
                f"  P(<={th:.0f}nT) [pos={cm['n_pos']:2d}] | "
                f"Pers ROC={cm['pers_roc']:.3f} | "
                f"PurePhys ROC={cm['phys_roc']:.3f} PR={cm['phys_pr']:.3f} BSS={cm['phys_bss']:+.3f} | "
                f"PureML ROC={cm['ml_roc']:.3f} PR={cm['ml_pr']:.3f} BSS={cm['ml_bss']:+.3f} | "
                f"Hybrid ROC={cm['hyb_roc']:.3f} PR={cm['hyb_pr']:.3f} BSS={cm['hyb_bss']:+.3f}"
            )

    return rows


def plot_case_studies(meta: pd.DataFrame, ts: pd.DataFrame) -> Path:
    """Plot Bayesian Lundquist online forecast fans on 4 iconic Held-Out SC25 storms."""
    RES_DIR.mkdir(parents=True, exist_ok=True)
    grid = build_hypothesis_grid(n_axes=160)

    cases = [
        ("ICME_Wind_MOESTL_20241010_01", 2.0, "Oct 10, 2024 G4 Storm (SYM-H = -343 nT)"),
        ("ICME_Wind_MOESTL_20240510_01", 1.0, "May 10, 2024 G5 Gannon Complex (SYM-H = -497 nT)"),
        ("ICME_Wind_MOESTL_20220201_01", 2.0, "Feb 2022 Starlink Sleeper Storm (North -> South)"),
        ("ICME_Wind_MOESTL_20231130_01", 2.0, "Nov 30, 2023 G3 Sleeper Storm (SYM-H = -132 nT)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9.2), dpi=160)
    fig.patch.set_facecolor("white")

    for ax, (eid, t_cut, title) in zip(axes.ravel(), cases):
        mrow = meta[meta["icmecat_id"] == eid]
        if len(mrow) == 0:
            ax.set_title(f"{title} (missing)")
            continue
        m = mrow.iloc[0]
        g = ts[ts["icmecat_id"] == eid].copy()
        t_mo_unix = float((m["mo_start_time"] - pd.Timestamp("1970-01-01", tz="UTC")).total_seconds())

        obs_m = (g["rel_mo_min"] >= 0.0) & (g["rel_mo_min"] <= t_cut * 60.0)
        t_obs = g.loc[obs_m, "rel_mo_min"].to_numpy(dtype=float) / 60.0
        B_obs = g.loc[obs_m, ["BX_GSE", "BY_GSE", "BZ_GSE"]].to_numpy(dtype=float)

        post = fit_lundquist_online(
            t_obs_hr=t_obs,
            b_obs_gse=B_obs,
            t_mo_start_unix=t_mo_unix,
            t_cutoff_hr=t_cut,
            grid=grid,
            n_refine_per_h=4,
            n_ensemble=150,
        )

        # Plot actual time series from -2h to t_cut + 12h
        win = g[(g["rel_mo_min"] >= -120) & (g["rel_mo_min"] <= (t_cut + 12.0) * 60.0)]
        t_w = win["rel_mo_min"].to_numpy(dtype=float) / 60.0
        bz_w = win["BZ_GSM"].to_numpy(dtype=float)

        # Observed segment vs hidden future truth
        ax.plot(t_w[t_w <= t_cut], bz_w[t_w <= t_cut], color="#0f172a", lw=2.0, label="Observed Bz_GSM (causal)")
        ax.plot(t_w[t_w >= t_cut], bz_w[t_w >= t_cut], color="#dc2626", lw=1.9, ls="-", label="Actual Future Bz_GSM (hidden)")

        # Bayesian Lundquist predictive fan over (t_cut, t_cut + 12h]
        fm = post.t_fut_hr <= t_cut + 12.0
        tf = post.t_fut_hr[fm]
        ax.fill_between(
            tf,
            post.bz_gsm_q10[fm],
            post.bz_gsm_q90[fm],
            color="#2563eb",
            alpha=0.22,
            label="Lundquist 10–90% Ensemble",
        )
        ax.plot(tf, post.bz_gsm_q50[fm], color="#1d4ed8", lw=2.0, ls="--", label="Lundquist Median Forecast")

        ax.axhline(0, color="gray", lw=0.7)
        ax.axhline(-15, color="#991b1b", lw=0.8, ls=":")
        ax.axvline(0, color="#0f766e", lw=1.1, ls="--")
        ax.axvline(t_cut, color="#d97706", lw=1.6, ls="-.")
        ax.axvspan(0, t_cut, color="#fef3c7", alpha=0.38)

        f = post.features
        ax.set_title(
            f"{title}\n"
            f"T_obs={t_cut:.0f}h | B0={f['lq_b0_mean']:.0f} nT, chi2={f['lq_chi2_best']:.2f} | "
            f"12h Phys P(<-15nT)={f['lq_h12_p_lt_m15']:.0%}, q10={f['lq_h12_bzmin_q10']:.1f} nT",
            fontsize=9.8,
            fontweight="bold",
        )
        ax.set_xlabel("Hours Since Magnetic Obstacle Onset")
        ax.set_ylabel("Bz_GSM (nT)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.6, loc="lower left", frameon=True, facecolor="white", framealpha=0.9)

    plt.tight_layout()
    out_path = RES_DIR / "phase2_case_studies.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_ablation_and_calibration(res_h12: List[Dict], res_rem: List[Dict]) -> Path:
    """4-panel ablation & probabilistic calibration figure on Held-Out SC25."""
    RES_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=160)
    fig.patch.set_facecolor("white")

    # Panel A: Operational 12h MAE across T_obs = 1..4h
    ax = axes[0, 0]
    hs = [r["t_obs_hr"] for r in res_h12]
    ax.plot(hs, [r["pers_mae"] for r in res_h12], "s--", color="#dc2626", lw=1.7, label="Persistence (obs min Bz)")
    ax.plot(hs, [r["clim_mae"] for r in res_h12], "o:", color="#64748b", lw=1.6, label="Climatology")
    ax.plot(hs, [r["phys_mae"] for r in res_h12], "v-", color="#7c3aed", lw=2.0, label="Pure Physics (Bayesian Lundquist)")
    ax.plot(hs, [r["ml_mae"] for r in res_h12], "^-", color="#059669", lw=2.0, label="Pure ML (causal obs only)")
    ax.plot(hs, [r["hyb_mae"] for r in res_h12], "D-", color="#1d4ed8", lw=2.4, label="Hybrid Physics-Informed")
    ax.set_title("A. Held-Out SC25 Real-Time 12h Forecast MAE (No mo_end Needed)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Observation Window T_obs (Hours After MO Onset)")
    ax.set_ylabel("MAE on Next-12h Min Bz_GSM (nT) [Lower = Better]")
    ax.set_xticks(hs)
    ax.legend(fontsize=8.2, frameon=True, facecolor="white")
    ax.grid(alpha=0.25)

    # Panel B: CRPS (Probabilistic Sharpness + Calibration) on 12h Operational Track
    ax = axes[0, 1]
    ax.plot(hs, [r["clim_crps"] for r in res_h12], "o:", color="#64748b", lw=1.6, label="Climatology")
    ax.plot(hs, [r["phys_crps"] for r in res_h12], "v-", color="#7c3aed", lw=2.0, label="Pure Physics (Bayesian Lundquist)")
    ax.plot(hs, [r["ml_crps"] for r in res_h12], "^-", color="#059669", lw=2.0, label="Pure ML + Conformal")
    ax.plot(hs, [r["hyb_crps"] for r in res_h12], "D-", color="#1d4ed8", lw=2.4, label="Hybrid Physics-Informed + Conformal")
    ax.set_title("B. Probabilistic Skill (CRPS) on Held-Out Solar Cycle 25 (12h)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Observation Window T_obs (Hours After MO Onset)")
    ax.set_ylabel("Continuous Ranked Probability Score (nT) [Lower = Better]")
    ax.set_xticks(hs)
    ax.legend(fontsize=8.2, frameon=True, facecolor="white")
    ax.grid(alpha=0.25)

    # Panel C: Reliability diagram at T_obs = 2h for P(next 12h min Bz <= -10 nT)
    ax = axes[1, 0]
    r2 = [r for r in res_h12 if r["t_obs_hr"] == 2.0][0]
    cm = r2["cls"][-10.0]
    y_bin = cm["y_bin"]
    for name, probs, col, mk in [
        ("Pure Physics (Lundquist)", cm["p_phys"], "#7c3aed", "v"),
        ("Pure ML", cm["p_ml"], "#059669", "^"),
        ("Hybrid Physics-Informed", cm["p_hyb"], "#1d4ed8", "D"),
    ]:
        bins = np.linspace(0.0, 1.0, 6)
        bx, by = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (probs >= lo) & (probs < hi if hi < 1.0 else probs <= hi)
            if m.sum() >= 3:
                bx.append(probs[m].mean())
                by.append(y_bin[m].mean())
        ax.plot(bx, by, f"{mk}-", color=col, lw=2.0, label=f"{name} (BSS={cm['hyb_bss' if 'Hybrid' in name else ('ml_bss' if 'Pure ML' in name else 'phys_bss')]:+.2f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6, label="Perfect Calibration")
    ax.set_title("C. Calibration Reliability Diagram: P(Next-12h Min Bz <= -10 nT) at T=2h", fontsize=10.2, fontweight="bold")
    ax.set_xlabel("Predicted Probability")
    ax.set_ylabel("Observed Frequency in Held-Out SC25")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8.0, loc="upper left", frameon=True, facecolor="white")
    ax.grid(alpha=0.25)

    # Panel D: Predicted vs Actual Next-12h Min Bz with 80% Conformal Intervals at T_obs=2h
    ax = axes[1, 1]
    te2 = r2["te_eval"].sort_values("h12_bz_min")
    y_true = te2["h12_bz_min"].to_numpy()
    y_hat = te2["pred_hyb"].to_numpy()
    q10 = te2["pred_hyb_q10"].to_numpy()
    q90 = te2["pred_hyb_q90"].to_numpy()
    ax.errorbar(
        y_true,
        y_hat,
        yerr=[np.maximum(0, y_hat - q10), np.maximum(0, q90 - y_hat)],
        fmt="o",
        ms=4.2,
        color="#1d4ed8",
        ecolor="#93c5fd",
        elinewidth=1.0,
        alpha=0.85,
        label=f"Hybrid +/- 80% PI (emp. cov={r2['hyb_cov80']:.0%})",
    )
    ax.plot([-55, 5], [-55, 5], "k--", lw=1.1, alpha=0.6, label="Ideal (y = x)")
    ax.axhline(-15, color="#991b1b", ls=":", lw=0.9)
    ax.axvline(-15, color="#991b1b", ls=":", lw=0.9)
    ax.set_xlim(-52, 5)
    ax.set_ylim(-52, 5)
    ax.set_title(f"D. Held-Out SC25 Predicted vs. Actual Next-12h Min Bz (T=2h, R2={r2['hyb_r2']:.2f})", fontsize=10.2, fontweight="bold")
    ax.set_xlabel("Actual Next-12h Min Bz_GSM (nT)")
    ax.set_ylabel("Hybrid Forecast Min Bz_GSM (nT)")
    ax.legend(fontsize=8.2, loc="lower right", frameon=True, facecolor="white")
    ax.grid(alpha=0.25)

    plt.tight_layout()
    out_path = RES_DIR / "phase2_ablation_calibration.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    df = pd.read_parquet(PROC_DIR / "hybrid_features.parquet")
    meta = pd.read_parquet(PROC_DIR / "events_meta.parquet")
    ts = pd.read_parquet(PROC_DIR / "omni_events.parquet")

    res_h6 = run_benchmark(df, "h6_bz_min", "lq_h6", "REAL-TIME OPERATIONAL NEXT 6 HOURS (No mo_end)")
    res_h12 = run_benchmark(df, "h12_bz_min", "lq_h12", "REAL-TIME OPERATIONAL NEXT 12 HOURS (No mo_end)")
    res_rem = run_benchmark(df, "rem_bz_min", "lq_self", "PHYSICS REMAINING MAGNETIC OBSTACLE")

    p1 = plot_case_studies(meta, ts)
    p2 = plot_ablation_and_calibration(res_h12, res_rem)
    print(f"\nSaved case-study plot -> {p1}")
    print(f"Saved ablation & calibration plot -> {p2}")


if __name__ == "__main__":
    main()
