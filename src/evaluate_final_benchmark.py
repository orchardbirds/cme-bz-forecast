#!/usr/bin/env python3
"""
Phase 4 Final Publication Benchmark on Held-Out Solar Cycle 25 (2020-2025).

Compares 6 strictly causal models trained ONLY on SC23 + SC24 (1995-2019):
  1. Persistence          (obs_bz_min)
  2. Pure Stoch-MHD Phys  (Zero-ML Erosion-Aware Bayesian Lundquist + OU Turbulence)
  3. PyTorch 1D-CNN       (End-to-end deep sequence model on raw 5-min multivariate L1 series)
  4. Pure ML (Tabular)    (5-fold CV RidgeCV + HistGBDT + Heteroscedastic Conformal)
  5. Compact Hybrid       (Causal obs + 15 orthogonal physics invariants)
  6. Coherence-Gated Hyb  (Chi2-gated meta-blend + Heteroscedastic Conformal Uncertainty)

Outputs:
  - results/final_sc25_benchmark.csv
  - results/final_benchmark_summary.png
"""

from __future__ import annotations

import os
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")
warnings.filterwarnings("ignore", category=FutureWarning)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path("/Users/dan/.gemini/antigravity/scratch/cme-bz-forecast")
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


def gaussian_crps(y_true: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> float:
    s = np.clip(sigma, 0.5, None)
    z = (y_true - mu) / s
    crps = s * (z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / np.sqrt(np.pi))
    return float(np.mean(crps))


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
    out["p_sigma_turb"] = df["lq_sigma_turb"].to_numpy(dtype=float)
    out["p_bzmin_mean"] = lq_mu
    out["p_bzmin_q10"] = lq_q10
    out["p_p_lt_m10"] = lq_p10
    out["p_p_lt_m15"] = lq_p15
    out["p_gated_bzmin"] = gate * lq_mu
    out["p_gated_rev_drop"] = gate * rev_drop
    return out


# =============================================================================
# PyTorch 1D-CNN Sequence Baseline (End-to-End Deep Learning on Raw 5-min Data)
# =============================================================================
class SolarWindCNN1D(nn.Module):
    def __init__(self, in_ch: int = 8):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(in_ch, 24, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(24, 32, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Conv1d(32, 32, kernel_size=3, padding=1),
            nn.GELU(),
        )
        # Global avg + max + last-step pooling -> captures both trends & extreme spikes!
        self.head = nn.Sequential(
            nn.Linear(32 * 3, 32),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(32, 2),  # outputs [mu, log_sigma] for Gaussian NLL!
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.conv(x)  # (B, 32, L)
        h_avg = h.mean(dim=-1)
        h_max = h.max(dim=-1).values
        h_last = h[:, :, -1]
        feat = torch.cat([h_avg, h_max, h_last], dim=-1)
        out = self.head(feat)
        mu = out[:, 0]
        sigma = torch.nn.functional.softplus(out[:, 1]) + 1.5
        return mu, sigma


def build_sequence_tensors(
    sub: pd.DataFrame, grouped_ts: Dict[str, pd.DataFrame], t_obs_hr: float
) -> np.ndarray:
    """
    Build fixed-length strictly causal 5-min multivariate sequences over
    [mo_start - 4h (sheath context), mo_start + t_obs_hr] -> shape (N_events, 8, L).
    Channels: F, BX_GSE, BY_GSE, BZ_GSE, BZ_GSM, flow_speed, log10(n_p), log10(Beta).
    """
    t_grid_min = np.arange(-240.0, t_obs_hr * 60.0 + 1e-6, 5.0)
    L = len(t_grid_min)
    X_seq = np.zeros((len(sub), 8, L), dtype=np.float32)

    for i, eid in enumerate(sub["icmecat_id"]):
        g = grouped_ts[eid]
        g_c = g[(g["rel_mo_min"] >= -245.0) & (g["rel_mo_min"] <= t_obs_hr * 60.0 + 1.0)]
        t_src = g_c["rel_mo_min"].to_numpy(dtype=float)
        if len(t_src) < 2:
            continue

        raw_ch = [
            g_c["F"].to_numpy(dtype=float),
            g_c["BX_GSE"].to_numpy(dtype=float),
            g_c["BY_GSE"].to_numpy(dtype=float),
            g_c["BZ_GSE"].to_numpy(dtype=float),
            g_c["BZ_GSM"].to_numpy(dtype=float),
            g_c["flow_speed"].to_numpy(dtype=float),
            np.log10(np.clip(g_c["proton_density"].to_numpy(dtype=float), 0.1, 200.0)),
            np.log10(np.clip(g_c["Beta"].to_numpy(dtype=float), 1e-3, 100.0)),
        ]
        for c, arr in enumerate(raw_ch):
            m = np.isfinite(arr)
            if m.sum() >= 2:
                X_seq[i, c] = np.interp(t_grid_min, t_src[m], arr[m])
            elif m.sum() == 1:
                X_seq[i, c] = arr[m][0]
    return X_seq


def fit_predict_pytorch_cnn(
    X_seq_tr: np.ndarray, y_tr: np.ndarray, X_seq_te: np.ndarray, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Train 3-seed ensemble of 1D-CNN with Gaussian NLL strictly on SC23+24."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Channel-wise standardization using training set stats ONLY
    ch_mean = X_seq_tr.mean(axis=(0, 2), keepdims=True)
    ch_std = np.clip(X_seq_tr.std(axis=(0, 2), keepdims=True), 1e-4, None)
    X_tr_n = (X_seq_tr - ch_mean) / ch_std
    X_te_n = (X_seq_te - ch_mean) / ch_std

    xt_te = torch.tensor(X_te_n, dtype=torch.float32)
    kf = KFold(n_splits=3, shuffle=True, random_state=seed)
    oof_mu = np.zeros(len(y_tr), dtype=float)
    oof_sd = np.zeros(len(y_tr), dtype=float)
    te_mus, te_sds = [], []

    for fold, (tr_i, va_i) in enumerate(kf.split(X_tr_n)):
        torch.manual_seed(seed + fold)
        model = SolarWindCNN1D(in_ch=X_tr_n.shape[1])
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-2)

        xt_tr = torch.tensor(X_tr_n[tr_i], dtype=torch.float32)
        yt_tr = torch.tensor(y_tr[tr_i], dtype=torch.float32)
        xt_va = torch.tensor(X_tr_n[va_i], dtype=torch.float32)
        yt_va = torch.tensor(y_tr[va_i], dtype=torch.float32)

        best_val = float("inf")
        best_state = None
        for ep in range(90):
            model.train()
            opt.zero_grad()
            mu, sd = model(xt_tr)
            # Gaussian NLL + small Huber L1 anchor
            nll = 0.5 * torch.log(sd * sd) + 0.5 * ((yt_tr - mu) / sd) ** 2
            loss = nll.mean() + 0.1 * torch.nn.functional.smooth_l1_loss(mu, yt_tr)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            if (ep + 1) % 5 == 0:
                model.eval()
                with torch.no_grad():
                    vmu, vsd = model(xt_va)
                    vloss = float((0.5 * torch.log(vsd * vsd) + 0.5 * ((yt_va - vmu) / vsd) ** 2).mean())
                if vloss < best_val:
                    best_val = vloss
                    best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            vmu, vsd = model(xt_va)
            oof_mu[va_i] = vmu.numpy()
            oof_sd[va_i] = vsd.numpy()
            tmu, tsd = model(xt_te)
            te_mus.append(tmu.numpy())
            te_sds.append(tsd.numpy())

    mu_te = np.mean(te_mus, axis=0)
    sd_te = np.sqrt(np.mean(np.square(te_sds), axis=0) + np.var(te_mus, axis=0))
    # Conformalize on OOF
    nr = (y_tr - oof_mu) / np.clip(oof_sd, 1.0, None)
    q10 = mu_te + float(np.quantile(nr, 0.10)) * sd_te
    q90 = mu_te + float(np.quantile(nr, 0.90)) * sd_te
    return mu_te, sd_te, q10, q90


def fit_heteroscedastic_conformal(
    X_tr: pd.DataFrame, y_tr: np.ndarray, oof_pred: np.ndarray, X_te: pd.DataFrame, te_pred: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Consistent heteroscedastic conformal calibration used for ALL tabular/gated models."""
    oof_abs_res = np.abs(y_tr - oof_pred)
    sig_reg = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("reg", RidgeCV(alphas=np.logspace(1, 4, 15))),
        ]
    )
    sig_reg.fit(X_tr, np.log(oof_abs_res + 1.0))
    raw_scale_tr = np.clip(np.exp(sig_reg.predict(X_tr)) - 0.5, 1.5, 22.0)
    raw_scale_te = np.clip(np.exp(sig_reg.predict(X_te)) - 0.5, 1.5, 22.0)

    norm_res = (y_tr - oof_pred) / raw_scale_tr
    sigma_mult = float(np.sqrt(np.mean(norm_res**2)))
    pred_std = raw_scale_te * sigma_mult
    q10 = te_pred + float(np.quantile(norm_res, 0.10)) * raw_scale_te
    q90 = te_pred + float(np.quantile(norm_res, 0.90)) * raw_scale_te
    return pred_std, q10, q90


def fit_predict_tabular(
    X_tr: pd.DataFrame, y_tr: np.ndarray, X_te: pd.DataFrame
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    alphas = np.logspace(0.5, 3.8, 25)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_pred = np.zeros(len(X_tr), dtype=float)
    te_preds = []

    for tr_idx, va_idx in kf.split(X_tr):
        X_f_tr, X_f_va = X_tr.iloc[tr_idx], X_tr.iloc[va_idx]
        y_f_tr = y_tr[tr_idx]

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

        oof_pred[va_idx] = 0.60 * ridge.predict(X_f_va) + 0.40 * gbdt.predict(X_f_va)
        te_preds.append(0.60 * ridge.predict(X_te) + 0.40 * gbdt.predict(X_te))

    pred_te = np.mean(te_preds, axis=0)
    sd_te, q10_te, q90_te = fit_heteroscedastic_conformal(X_tr, y_tr, oof_pred, X_te, pred_te)
    return oof_pred, pred_te, sd_te, q10_te, q90_te


def fit_coherence_gated_blender(
    X_hyb_tr: pd.DataFrame,
    X_hyb_te: pd.DataFrame,
    y_tr: np.ndarray,
    oof_ml: np.ndarray,
    oof_hyb: np.ndarray,
    phys_tr: np.ndarray,
    chi2_tr: np.ndarray,
    te_ml: np.ndarray,
    te_hyb: np.ndarray,
    phys_te: np.ndarray,
    chi2_te: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Coherence-gated meta-blend + matched heteroscedastic conformal uncertainty!"""

    def blend_fn(params: np.ndarray, ml_p: np.ndarray, hyb_p: np.ndarray, ph_p: np.ndarray, c2: np.ndarray) -> np.ndarray:
        a0, a1, logit_alpha, logit_wmax = params
        alpha = 1.0 / (1.0 + np.exp(-logit_alpha))
        w_max = 0.5 / (1.0 + np.exp(-logit_wmax))
        gate = 1.0 / (1.0 + np.exp(-(a0 - np.exp(a1) * c2)))
        w_p = w_max * gate
        base = alpha * hyb_p + (1.0 - alpha) * ml_p
        return w_p * ph_p + (1.0 - w_p) * base

    def loss(params: np.ndarray) -> float:
        pred = blend_fn(params, oof_ml, oof_hyb, phys_tr, chi2_tr)
        err = y_tr - pred
        return float(np.mean(np.sqrt(err * err + 1.0)) + 0.01 * np.sum(params * params))

    res = minimize(loss, np.array([0.0, 1.0, 0.5, -1.0]), method="BFGS")
    oof_blend = blend_fn(res.x, oof_ml, oof_hyb, phys_tr, chi2_tr)
    te_blend = blend_fn(res.x, te_ml, te_hyb, phys_te, chi2_te)

    # Use the EXACT same heteroscedastic conformal calibration as Pure ML / CompactHyb!
    sd_te, q10_te, q90_te = fit_heteroscedastic_conformal(X_hyb_tr, y_tr, oof_blend, X_hyb_te, te_blend)
    return te_blend, sd_te, q10_te, q90_te


def paired_bootstrap_diff(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, n_boot: int = 2000) -> Tuple[float, float]:
    rng = np.random.default_rng(123)
    d = np.abs(y_true - pred_a) - np.abs(y_true - pred_b)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    return float(d.mean()), float(np.mean(means < 0.0))


def main() -> None:
    df = pd.read_parquet(PROC_DIR / "hybrid_features_v2.parquet")
    ts = pd.read_parquet(PROC_DIR / "omni_events.parquet")
    grouped_ts = {eid: g for eid, g in ts.groupby("icmecat_id", sort=False)}
    obs_feats = [c for c in df.columns if c not in META_AND_TARGET_COLS and not c.startswith("lq_")]

    tracks = [
        ("h6_bz_min", "lq_h6", "Next-6h Operational"),
        ("h12_bz_min", "lq_h12", "Next-12h Operational"),
        ("rem_bz_min", "lq_self", "Remaining MO Physics"),
    ]

    records: List[Dict] = []
    for target_col, phys_prefix, label in tracks:
        print(f"\n{'='*94}")
        print(f"FINAL BENCHMARK TRACK: {label} [{target_col}]  (Train: SC23+24 -> Test: SC25)")
        print(f"{'='*94}")
        for t_obs in (1.0, 2.0, 3.0, 4.0):
            sub = df[df["t_obs_hr"] == t_obs].copy()
            if target_col == "rem_bz_min":
                sub = sub[sub["has_rem_mo"]].copy()
            sub = sub.dropna(subset=[target_col, f"{phys_prefix}_bzmin_mean"]).reset_index(drop=True)

            phys_compact = build_compact_physics_features(sub, phys_prefix)
            tr_m = sub["split"].isin(["train", "val"]).to_numpy()
            te_m = (sub["split"] == "test_sc25").to_numpy()

            X_obs_tr = sub.loc[tr_m, obs_feats].reset_index(drop=True)
            X_obs_te = sub.loc[te_m, obs_feats].reset_index(drop=True)
            X_hyb_tr = pd.concat([X_obs_tr, phys_compact.loc[tr_m].reset_index(drop=True)], axis=1)
            X_hyb_te = pd.concat([X_obs_te, phys_compact.loc[te_m].reset_index(drop=True)], axis=1)

            y_tr = sub.loc[tr_m, target_col].to_numpy(dtype=float)
            y_te = sub.loc[te_m, target_col].to_numpy(dtype=float)
            pers_te = sub.loc[te_m, "obs_bz_min"].to_numpy(dtype=float)
            phys_tr = sub.loc[tr_m, f"{phys_prefix}_bzmin_mean"].to_numpy(dtype=float)
            phys_te = sub.loc[te_m, f"{phys_prefix}_bzmin_mean"].to_numpy(dtype=float)
            phys_sd = np.clip(sub.loc[te_m, f"{phys_prefix}_bzmin_std"].to_numpy(dtype=float), 1.5, 30.0)
            phys_q10 = sub.loc[te_m, f"{phys_prefix}_bzmin_q10"].to_numpy(dtype=float)
            phys_q90 = sub.loc[te_m, f"{phys_prefix}_bzmin_q90"].to_numpy(dtype=float)
            chi2_tr = sub.loc[tr_m, "lq_chi2_best"].to_numpy(dtype=float)
            chi2_te = sub.loc[te_m, "lq_chi2_best"].to_numpy(dtype=float)

            # 1. PyTorch 1D-CNN end-to-end sequence baseline
            X_seq = build_sequence_tensors(sub, grouped_ts, t_obs)
            cnn_mu, cnn_sd, cnn_q10, cnn_q90 = fit_predict_pytorch_cnn(X_seq[tr_m], y_tr, X_seq[te_m])

            # 2. Pure ML (Tabular)
            oof_ml, te_ml, sd_ml, q10_ml, q90_ml = fit_predict_tabular(X_obs_tr, y_tr, X_obs_te)

            # 3. Compact Hybrid
            oof_hyb, te_hyb, sd_hyb, q10_hyb, q90_hyb = fit_predict_tabular(X_hyb_tr, y_tr, X_hyb_te)

            # 4. Coherence-Gated Hybrid (with matched heteroscedastic conformal CRPS!)
            te_gate, sd_gate, q10_gate, q90_gate = fit_coherence_gated_blender(
                X_hyb_tr, X_hyb_te, y_tr, oof_ml, oof_hyb, phys_tr, chi2_tr, te_ml, te_hyb, phys_te, chi2_te
            )

            d_mae, p_win = paired_bootstrap_diff(y_te, te_gate, te_ml)

            rec = {
                "track": target_col,
                "t_obs_hr": t_obs,
                "n_tr": len(y_tr),
                "n_te": len(y_te),
                "pers_mae": float(mean_absolute_error(y_te, pers_te)),
                "phys_mae": float(mean_absolute_error(y_te, phys_te)),
                "phys_r2": float(r2_score(y_te, phys_te)),
                "phys_crps": gaussian_crps(y_te, phys_te, phys_sd),
                "phys_cov80": float(np.mean((y_te >= phys_q10) & (y_te <= phys_q90))),
                "cnn_mae": float(mean_absolute_error(y_te, cnn_mu)),
                "cnn_r2": float(r2_score(y_te, cnn_mu)),
                "cnn_crps": gaussian_crps(y_te, cnn_mu, cnn_sd),
                "cnn_cov80": float(np.mean((y_te >= cnn_q10) & (y_te <= cnn_q90))),
                "ml_mae": float(mean_absolute_error(y_te, te_ml)),
                "ml_r2": float(r2_score(y_te, te_ml)),
                "ml_crps": gaussian_crps(y_te, te_ml, sd_ml),
                "ml_cov80": float(np.mean((y_te >= q10_ml) & (y_te <= q90_ml))),
                "hyb_mae": float(mean_absolute_error(y_te, te_hyb)),
                "hyb_r2": float(r2_score(y_te, te_hyb)),
                "hyb_crps": gaussian_crps(y_te, te_hyb, sd_hyb),
                "hyb_cov80": float(np.mean((y_te >= q10_hyb) & (y_te <= q90_hyb))),
                "gate_mae": float(mean_absolute_error(y_te, te_gate)),
                "gate_r2": float(r2_score(y_te, te_gate)),
                "gate_crps": gaussian_crps(y_te, te_gate, sd_gate),
                "gate_cov80": float(np.mean((y_te >= q10_gate) & (y_te <= q90_gate))),
                "p_gate_beats_ml": p_win,
            }
            records.append(rec)
            print(
                f"[T={t_obs:.0f}h] MAE: Pers={rec['pers_mae']:.2f} | StochPhys={rec['phys_mae']:.2f} | "
                f"1D-CNN={rec['cnn_mae']:.2f} (R2={rec['cnn_r2']:+.2f}) | "
                f"PureML={rec['ml_mae']:.2f} (CRPS={rec['ml_crps']:.2f}) | "
                f"GatedHyb={rec['gate_mae']:.2f} (R2={rec['gate_r2']:+.2f}, CRPS={rec['gate_crps']:.2f}, cov={rec['gate_cov80']:.0%}) "
                f"[P<ML={p_win:.0%}]"
            )

    res_df = pd.DataFrame(records)
    RES_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RES_DIR / "final_sc25_benchmark.csv"
    res_df.to_csv(csv_path, index=False)

    print("\n" + "=" * 94)
    print("FINAL 6-MODEL AGGREGATE ON HELD-OUT SOLAR CYCLE 25 (ALL 12 TRACK x HORIZON CELLS):")
    print(f"  Mean MAE  | Pers: {res_df['pers_mae'].mean():.2f} | StochPhys: {res_df['phys_mae'].mean():.2f} | 1D-CNN: {res_df['cnn_mae'].mean():.2f} | PureML: {res_df['ml_mae'].mean():.2f} | CompactHyb: {res_df['hyb_mae'].mean():.2f} | GatedHyb: {res_df['gate_mae'].mean():.2f} nT")
    print(f"  Mean R^2  | StochPhys: {res_df['phys_r2'].mean():+.3f} | 1D-CNN: {res_df['cnn_r2'].mean():+.3f} | PureML: {res_df['ml_r2'].mean():+.3f} | CompactHyb: {res_df['hyb_r2'].mean():+.3f} | GatedHyb: {res_df['gate_r2'].mean():+.3f}")
    print(f"  Mean CRPS | StochPhys: {res_df['phys_crps'].mean():.2f} | 1D-CNN: {res_df['cnn_crps'].mean():.2f} | PureML: {res_df['ml_crps'].mean():.2f} | CompactHyb: {res_df['hyb_crps'].mean():.2f} | GatedHyb: {res_df['gate_crps'].mean():.2f} nT")
    print(f"  Mean Cov  | StochPhys: {res_df['phys_cov80'].mean():.1%} | 1D-CNN: {res_df['cnn_cov80'].mean():.1%} | PureML: {res_df['ml_cov80'].mean():.1%} | GatedHyb: {res_df['gate_cov80'].mean():.1%}")
    print(f"  GatedHyb beats PureML -> MAE: {(res_df['gate_mae'] < res_df['ml_mae']).sum()}/12 | R^2: {(res_df['gate_r2'] > res_df['ml_r2']).sum()}/12 | CRPS: {(res_df['gate_crps'] < res_df['ml_crps']).sum()}/12")
    print(f"  GatedHyb beats 1D-CNN -> MAE: {(res_df['gate_mae'] < res_df['cnn_mae']).sum()}/12 | CRPS: {(res_df['gate_crps'] < res_df['cnn_crps']).sum()}/12")
    print("=" * 94)

    # Final summary bar + horizon chart
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), dpi=160)
    fig.patch.set_facecolor("white")

    models = ["Persistence", "Stoch-MHD\n(Zero ML)", "PyTorch\n1D-CNN", "Pure ML\n(Tabular)", "Gated Hybrid\n(Ours)"]
    colors = ["#dc2626", "#7c3aed", "#f59e0b", "#059669", "#1d4ed8"]

    # Panel 1: 12-cell Mean MAE
    ax = axes[0]
    vals = [res_df["pers_mae"].mean(), res_df["phys_mae"].mean(), res_df["cnn_mae"].mean(), res_df["ml_mae"].mean(), res_df["gate_mae"].mean()]
    bars = ax.bar(models, vals, color=colors, width=0.62)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", fontsize=9, fontweight="bold")
    ax.set_title("A. 12-Cell Mean MAE on Held-Out SC25\n(Lower = Better)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Mean Absolute Error (nT)")
    ax.set_ylim(0, max(vals) * 1.16)
    ax.grid(alpha=0.25, axis="y")

    # Panel 2: 12-cell Mean CRPS (Probabilistic Skill)
    ax = axes[1]
    m_prob = models[1:]
    c_prob = colors[1:]
    v_crps = [res_df["phys_crps"].mean(), res_df["cnn_crps"].mean(), res_df["ml_crps"].mean(), res_df["gate_crps"].mean()]
    bars = ax.bar(m_prob, v_crps, color=c_prob, width=0.58)
    for b, v in zip(bars, v_crps):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.2f}", ha="center", fontsize=9, fontweight="bold")
    ax.set_title("B. Probabilistic Skill (Mean CRPS)\n(Lower = Better)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("CRPS (nT)")
    ax.set_ylim(0, max(v_crps) * 1.18)
    ax.grid(alpha=0.25, axis="y")

    # Panel 3: T=1h Earliest Warning Window R^2 across all 3 tracks
    ax = axes[2]
    t1 = res_df[res_df["t_obs_hr"] == 1.0].reset_index(drop=True)
    x = np.arange(3)
    w = 0.20
    ax.bar(x - 1.5 * w, t1["phys_r2"], width=w, color="#7c3aed", label="Stoch-MHD (Zero ML)")
    ax.bar(x - 0.5 * w, t1["cnn_r2"], width=w, color="#f59e0b", label="PyTorch 1D-CNN")
    ax.bar(x + 0.5 * w, t1["ml_r2"], width=w, color="#059669", label="Pure ML")
    ax.bar(x + 1.5 * w, t1["gate_r2"], width=w, color="#1d4ed8", label="Gated Hybrid (Ours)")
    ax.set_xticks(x)
    ax.set_xticklabels(["Next 6h\n(Real-Time)", "Next 12h\n(Real-Time)", "Remaining MO\n(Physics)"])
    ax.set_ylabel("Held-Out SC25 R^2 (Higher = Better)")
    ax.set_title("C. Earliest Warning Window (T_obs = 1h)\nAcross All 3 Evaluation Tracks", fontsize=10.5, fontweight="bold")
    ax.set_ylim(0, 0.80)
    ax.legend(fontsize=7.8, loc="upper right", frameon=True, facecolor="white")
    ax.grid(alpha=0.25, axis="y")

    plt.tight_layout()
    fig_path = RES_DIR / "final_benchmark_summary.png"
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)
    print(f"\nSaved final benchmark CSV -> {csv_path}")
    print(f"Saved final summary figure -> {fig_path}")


if __name__ == "__main__":
    main()
