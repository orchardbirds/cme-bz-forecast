#!/usr/bin/env python3
"""
Train and serialize the production Coherence-Gated Stochastic-MHD Forecaster
across all 550 Wind ICMEs (1995-2025) for live real-time NOAA L1 deployment.

Saves models/production_forecaster.joblib containing:
  - Feature schema & imputation pipelines
  - Trained models for T_obs in {1h, 2h, 3h, 4h} x Horizons {Next-6h, Next-12h}
  - Coherence-gated meta-blenders & heteroscedastic conformal intervals (80% PI)
  - Calibrated storm probability classifiers P(min Bz <= -10 nT) & P(min Bz <= -15 nT)
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict

warnings.filterwarnings("ignore", category=FutureWarning)

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path("/Users/dan/.gemini/antigravity/scratch/cme-bz-forecast")
PROC_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"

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


def build_compact_physics_features(df: pd.DataFrame, phys_prefix: str) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    chi2 = df["lq_chi2_best"].to_numpy(dtype=float)
    gate = np.exp(-2.5 * np.clip(chi2, 0.0, 2.0))
    lq_mu = df[f"{phys_prefix}_bzmin_mean"].to_numpy(dtype=float)
    lq_q10 = df[f"{phys_prefix}_bzmin_q10"].to_numpy(dtype=float)
    lq_p15 = df[f"{phys_prefix}_p_lt_m15"].to_numpy(dtype=float)
    lq_p10 = df[f"{phys_prefix}_p_lt_m10"].to_numpy(dtype=float)
    rev_drop = lq_mu - df["obs_bz_min"].to_numpy(dtype=float)

    out["p_chi2_best"] = chi2
    out["p_gate"] = gate
    out["p_b0_mean"] = df["lq_b0_mean"].to_numpy(dtype=float)
    out["p_b0_ratio"] = df["lq_b0_to_obs_ratio"].to_numpy(dtype=float)
    out["p_dur_mean"] = df["lq_dur_mean"].to_numpy(dtype=float)
    out["p_erode_mean"] = df["lq_erode_mean"].to_numpy(dtype=float)
    out["p_abs_sin_th"] = df["lq_abs_sin_theta_mean"].to_numpy(dtype=float)
    out["p_chir_conf"] = df["lq_chirality_conf"].to_numpy(dtype=float)
    out["p_gold_hoyle"] = df["lq_p_gold_hoyle"].to_numpy(dtype=float) if "lq_p_gold_hoyle" in df.columns else 0.5
    out["p_sigma_turb"] = df["lq_sigma_turb"].to_numpy(dtype=float)
    out["p_bzmin_mean"] = lq_mu
    out["p_bzmin_q10"] = lq_q10
    out["p_p_lt_m10"] = lq_p10
    out["p_p_lt_m15"] = lq_p15
    out["p_south_flux"] = df[f"{phys_prefix}_south_flux_mean"].to_numpy(dtype=float)
    out["p_gated_bzmin"] = gate * lq_mu
    out["p_gated_rev_drop"] = gate * rev_drop
    return out


def fit_ensemble_reg(X: pd.DataFrame, y: np.ndarray):
    alphas = np.logspace(0.5, 3.8, 25)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(X), dtype=float)
    models = []
    for tr_i, va_i in kf.split(X):
        r = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("reg", RidgeCV(alphas=alphas))])
        g = HistGradientBoostingRegressor(
            max_depth=3, learning_rate=0.04, max_iter=140, min_samples_leaf=18, l2_regularization=8.0, random_state=42
        )
        r.fit(X.iloc[tr_i], y[tr_i])
        g.fit(X.iloc[tr_i], y[tr_i])
        oof[va_i] = 0.60 * r.predict(X.iloc[va_i]) + 0.40 * g.predict(X.iloc[va_i])
        models.append((r, g))
    return models, oof


def fit_ensemble_clf(X: pd.DataFrame, y_bin: np.ndarray):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = []
    for tr_i, _ in skf.split(X, y_bin):
        lr = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("clf", LogisticRegression(C=0.15, max_iter=1000))])
        gb = CalibratedClassifierCV(
            HistGradientBoostingClassifier(
                max_depth=3, learning_rate=0.04, max_iter=120, min_samples_leaf=18, l2_regularization=8.0, random_state=42
            ),
            method="sigmoid",
            cv=3,
        )
        lr.fit(X.iloc[tr_i], y_bin[tr_i])
        gb.fit(X.iloc[tr_i], y_bin[tr_i])
        models.append((lr, gb))
    return models


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(PROC_DIR / "hybrid_features_v3_bma.parquet")
    obs_feats = [c for c in df.columns if c not in META_AND_TARGET_COLS and not c.startswith("lq_")]

    bundle: Dict = {"obs_feats": obs_feats, "models": {}}

    for target_col, phys_prefix in (("h6_bz_min", "lq_h6"), ("h12_bz_min", "lq_h12")):
        for t_obs in (1.0, 2.0, 3.0, 4.0):
            sub = df[df["t_obs_hr"] == t_obs].dropna(subset=[target_col, f"{phys_prefix}_bzmin_mean"]).reset_index(drop=True)
            phys_c = build_compact_physics_features(sub, phys_prefix)
            X_obs = sub[obs_feats].reset_index(drop=True)
            X_hyb = pd.concat([X_obs, phys_c.reset_index(drop=True)], axis=1)
            y = sub[target_col].to_numpy(dtype=float)
            phys_v = sub[f"{phys_prefix}_bzmin_mean"].to_numpy(dtype=float)
            chi2_v = sub["lq_chi2_best"].to_numpy(dtype=float)

            ml_models, oof_ml = fit_ensemble_reg(X_obs, y)
            hyb_models, oof_hyb = fit_ensemble_reg(X_hyb, y)

            # Fit 4-parameter coherence gate on OOF
            def blend_fn(params, m_p, h_p, ph_p, c2):
                a0, a1, logit_a, logit_wm = params
                alpha = 1.0 / (1.0 + np.exp(-logit_a))
                w_max = 0.5 / (1.0 + np.exp(-logit_wm))
                gate = 1.0 / (1.0 + np.exp(-(a0 - np.exp(a1) * c2)))
                wp = w_max * gate
                return wp * ph_p + (1.0 - wp) * (alpha * h_p + (1.0 - alpha) * m_p)

            res = minimize(
                lambda p: float(np.mean(np.sqrt((y - blend_fn(p, oof_ml, oof_hyb, phys_v, chi2_v)) ** 2 + 1.0)) + 0.01 * np.sum(p * p)),
                np.array([0.0, 1.0, 0.5, -1.0]),
                method="BFGS",
            )
            oof_gate = blend_fn(res.x, oof_ml, oof_hyb, phys_v, chi2_v)

            # Heteroscedastic conformal scale
            sig_reg = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("reg", RidgeCV(alphas=np.logspace(1, 4, 15)))])
            sig_reg.fit(X_hyb, np.log(np.abs(y - oof_gate) + 1.0))
            raw_s = np.clip(np.exp(sig_reg.predict(X_hyb)) - 0.5, 1.5, 22.0)
            nr = (y - oof_gate) / raw_s

            clf_m10 = fit_ensemble_clf(X_hyb, (y <= -10.0).astype(int))
            clf_m15 = fit_ensemble_clf(X_hyb, (y <= -15.0).astype(int))

            key = (target_col, float(t_obs))
            bundle["models"][key] = {
                "phys_prefix": phys_prefix,
                "hyb_cols": list(X_hyb.columns),
                "ml_models": ml_models,
                "hyb_models": hyb_models,
                "gate_params": res.x,
                "sig_reg": sig_reg,
                "q10_mult": float(np.quantile(nr, 0.10)),
                "q90_mult": float(np.quantile(nr, 0.90)),
                "sigma_mult": float(np.sqrt(np.mean(nr**2))),
                "clf_m10": clf_m10,
                "clf_m15": clf_m15,
                "n_train": len(sub),
            }
            print(f"Trained production model {key} (n={len(sub)}, OOF MAE={np.mean(np.abs(y - oof_gate)):.2f} nT)")

    out_path = MODEL_DIR / "production_forecaster.joblib"
    joblib.dump(bundle, out_path, compress=3)
    print(f"\nSaved production bundle -> {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
