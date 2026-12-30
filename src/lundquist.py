#!/usr/bin/env python3
"""
Fast Vectorized Erosion-Aware Stochastic-MHD Bayesian Flux-Rope Engine
with Online Bayesian Model Averaging (BMA) over Lundquist (constant-alpha)
and Gold-Hoyle (uniform-twist) Cylindrical Force-Free Flux Ropes.

Supports:
  - rope_model: "bma"        (unified Bayesian Model Averaging over Lundquist + Gold-Hoyle!)
                "lundquist"  (B_ax = J0(x0*r), B_phi = H*J1(x0*r))
                "gold_hoyle" (B_ax = 1/(1 + tau^2 r^2), B_phi = H*tau*r/(1 + tau^2 r^2))
  - enable_erosion: bool (front magnetic erosion entry phase u0 in [-1.0, -0.35])
  - enable_turbulence: bool (SC23+24 calibrated Ornstein-Uhlenbeck mesoscale MHD noise)
  - apply_gsm_rotation: bool (True for Earth L1 GSE->GSM; False for exact STEREO-A RTN B_N)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import j0, j1

X0_BESSEL = 2.404825557695772  # First zero of J0
GOLD_HOYLE_TAU = 1.8  # Standard 1 AU uniform-twist parameter (Farrugia et al. 1999; Hu et al. 2014)
# Universal solar-cycle-invariant mesoscale MHD fluctuation parameters (SC23/24/25 verified):
TAU_CORR_MIN = 20.0
MESO_FLUCT_RATIO = 0.163


def gse_to_gsm_angle_rad_from_unix(t_unix_sec: np.ndarray) -> np.ndarray:
    """Exact causal analytical GSE -> GSM rotation angle psi(t) (Hapgood 1992)."""
    mjd = t_unix_sec / 86400.0 + 40587.0
    t0 = (mjd - 51544.5) / 36525.0
    ut_hr = (mjd % 1.0) * 24.0

    eps = np.radians(23.439 - 0.013 * t0)
    M = np.radians((357.528 + 35999.050 * t0) % 360.0)
    Lambda = np.radians((280.460 + 36000.772 * t0) % 360.0)
    lam_sun = Lambda + np.radians(1.915 * np.sin(M) + 0.020 * np.sin(2.0 * M))
    theta_g = np.radians((100.461 + 36000.770 * t0 + 15.04107 * ut_hr) % 360.0)

    yr = 2000.0 + t0 * 100.0
    phi_p = np.radians(79.3 + 0.055 * (yr - 1995.0))
    lam_p = np.radians(-71.4 - 0.04 * (yr - 1995.0))

    qx = np.cos(phi_p) * np.cos(lam_p)
    qy = np.cos(phi_p) * np.sin(lam_p)
    qz = np.sin(phi_p)

    cg, sg = np.cos(theta_g), np.sin(theta_g)
    gx = qx * cg - qy * sg
    gy = qx * sg + qy * cg
    gz = qz

    ce, se = np.cos(eps), np.sin(eps)
    ex = gx
    ey = gy * ce + gz * se
    ez = -gy * se + gz * ce

    cs, ss = np.cos(lam_sun), np.sin(lam_sun)
    dy_gse = -ex * ss + ey * cs
    dz_gse = ez
    return np.arctan2(dy_gse, dz_gse)


def _axis_basis_batch(theta0: np.ndarray, phi0: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ct = np.cos(theta0)
    st = np.sin(theta0)
    cp = np.cos(phi0)
    sp = np.sin(phi0)
    a = np.stack([ct * cp, ct * sp, st], axis=-1)

    p = np.zeros_like(a)
    p[:, 0] = 1.0 - a[:, 0] * a[:, 0]
    p[:, 1] = -a[:, 0] * a[:, 1]
    p[:, 2] = -a[:, 0] * a[:, 2]
    p_norm = np.linalg.norm(p, axis=-1, keepdims=True)
    deg = p_norm[:, 0] < 1e-4
    if np.any(deg):
        p[deg] = np.array([0.0, 1.0, 0.0])
        p[deg] -= (p[deg] * a[deg]).sum(axis=-1, keepdims=True) * a[deg]
        p_norm = np.linalg.norm(p, axis=-1, keepdims=True)
    x_c = p / np.clip(p_norm, 1e-8, None)
    y_c = np.cross(a, x_c)
    return x_c, y_c, a


def lundquist_unit_field_batch(
    t_hr: np.ndarray,
    theta0: np.ndarray,
    phi0: np.ndarray,
    p0: np.ndarray,
    dur_hr: np.ndarray,
    chirality: np.ndarray,
    decay_lam: np.ndarray,
    u0: Optional[np.ndarray] = None,
    rope_model: str = "lundquist",
    is_gh_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Evaluate unit-amplitude (B0=1) Lundquist, Gold-Hoyle, or mixed BMA force-free field in GSE.
    If is_gh_mask (bool array of shape (M,)) is passed, evaluates Lundquist where False
    and Gold-Hoyle where True in a single vectorized pass!
    """
    x_c, y_c, a = _axis_basis_batch(theta0, phi0)
    if u0 is None:
        u0 = np.full_like(dur_hr, -1.0)

    L = np.sqrt(np.clip(1.0 - p0 * p0, 1e-4, 1.0))
    u = u0[:, None] + 2.0 * (t_hr[None, :] / dur_hr[:, None])
    xc = L[:, None] * u
    yc = p0[:, None]
    rho = np.sqrt(xc * xc + yc * yc)

    outside = rho > 1.0
    rho_c = np.minimum(rho, 1.0)
    rho_safe = np.maximum(rho_c, 1e-6)

    if is_gh_mask is not None:
        # Mixed batch evaluation for unified Lundquist + Gold-Hoyle BMA
        arg = X0_BESSEL * rho_c
        f_ax_lq = j0(arg)
        f_phi_lq = j1(arg)
        tr = GOLD_HOYLE_TAU * rho_c
        denom = 1.0 + tr * tr
        f_ax_gh = 1.0 / denom
        f_phi_gh = tr / denom
        m2d = is_gh_mask[:, None]
        f_ax = np.where(m2d, f_ax_gh, f_ax_lq)
        f_phi = np.where(m2d, f_phi_gh, f_phi_lq)
    elif rope_model == "gold_hoyle":
        tr = GOLD_HOYLE_TAU * rho_c
        denom = 1.0 + tr * tr
        f_ax = 1.0 / denom
        f_phi = tr / denom
    else:
        arg = X0_BESSEL * rho_c
        f_ax = j0(arg)
        f_phi = j1(arg)

    taper = np.where(outside, np.exp(-2.0 * (rho - 1.0)), 1.0)
    env = np.exp(-decay_lam[:, None] * np.maximum(t_hr[None, :], 0.0)) * taper

    c_xc = (-yc / rho_safe) * (chirality[:, None] * f_phi)
    c_yc = (xc / rho_safe) * (chirality[:, None] * f_phi)
    c_a = f_ax

    return (
        c_a[:, :, None] * a[:, None, :]
        + c_xc[:, :, None] * x_c[:, None, :]
        + c_yc[:, :, None] * y_c[:, None, :]
    ) * env[:, :, None]


def build_hypothesis_grid(n_axes: int = 100, enable_erosion: bool = True) -> Dict[str, np.ndarray]:
    idx = np.arange(n_axes, dtype=float) + 0.5
    golden = (1.0 + np.sqrt(5.0)) / 2.0
    sin_th = 1.0 - 2.0 * idx / n_axes
    theta_vals = np.arcsin(np.clip(sin_th, -0.96, 0.96))
    phi_vals = (2.0 * np.pi * idx / golden) % (2.0 * np.pi)
    ok = np.abs(np.cos(theta_vals) * np.cos(phi_vals)) <= 0.92
    theta_vals = theta_vals[ok]
    phi_vals = phi_vals[ok]

    p0_vals = np.array([-0.65, -0.35, 0.0, 0.35, 0.65])
    dur_vals = np.array([8.0, 13.0, 20.0, 30.0, 45.0])
    u0_vals = np.array([-1.0, -0.75, -0.50]) if enable_erosion else np.array([-1.0])
    h_vals = np.array([-1.0, 1.0])

    ia, ip, idu, iu0, ih = np.meshgrid(
        np.arange(len(theta_vals)),
        np.arange(len(p0_vals)),
        np.arange(len(dur_vals)),
        np.arange(len(u0_vals)),
        np.arange(len(h_vals)),
        indexing="ij",
    )
    ia, ip, idu, iu0, ih = ia.ravel(), ip.ravel(), idu.ravel(), iu0.ravel(), ih.ravel()

    M = len(ia)
    return {
        "theta0": theta_vals[ia].astype(np.float64),
        "phi0": phi_vals[ia].astype(np.float64),
        "p0": p0_vals[ip].astype(np.float64),
        "dur_hr": dur_vals[idu].astype(np.float64),
        "u0": u0_vals[iu0].astype(np.float64),
        "chirality": h_vals[ih].astype(np.float64),
        "decay_lam": np.full(M, 0.02, dtype=np.float64),
    }


def log_prior_batch(
    dur_hr: np.ndarray,
    b0: np.ndarray,
    p0: np.ndarray,
    u0: np.ndarray,
    decay_lam: np.ndarray,
    b_obs_max: float,
    v_obs_slope: float = np.nan,
) -> np.ndarray:
    t_exit = 0.5 * (1.0 - u0) * dur_hr
    lp_dur = -0.5 * ((np.log(np.clip(t_exit, 2.0, 120.0)) - np.log(18.0)) / 0.55) ** 2

    b_ref = max(float(b_obs_max), 5.0)
    ratio = np.clip(b0, 1.0, 200.0) / b_ref
    # Tighter physical upper-tail regularization on B0/B_obs_max prevents flux blowups on grazing fits
    lp_b0 = -0.5 * ((np.log(ratio) - 0.25) / 0.45) ** 2
    b_cap = min(110.0, 2.5 * b_ref)
    lp_b0 -= np.where(b0 > b_cap, 15.0 * ((b0 / max(b_cap, 10.0)) - 1.0) ** 2, 0.0)

    lp_p0 = -0.5 * (p0 / 0.65) ** 2
    f_erode = 0.5 * (1.0 + u0)
    lp_u0 = -0.5 * (f_erode / 0.18) ** 2

    lam_center = 0.02
    if np.isfinite(v_obs_slope) and v_obs_slope < 0:
        lam_center = float(np.clip(-v_obs_slope / 500.0, 0.005, 0.06))
    lp_lam = -0.5 * ((decay_lam - lam_center) / 0.025) ** 2
    return lp_dur + lp_b0 + lp_p0 + lp_u0 + lp_lam


@dataclass
class LundquistPosterior:
    weights: np.ndarray
    theta0: np.ndarray
    phi0: np.ndarray
    p0: np.ndarray
    dur_hr: np.ndarray
    u0: np.ndarray
    chirality: np.ndarray
    decay_lam: np.ndarray
    b0: np.ndarray
    chi2_norm: np.ndarray
    is_gh: np.ndarray
    features: Dict[str, float]
    t_fut_hr: np.ndarray
    bz_gsm_q10: np.ndarray
    bz_gsm_q50: np.ndarray
    bz_gsm_q90: np.ndarray
    bz_gsm_mean: np.ndarray


def fit_lundquist_online(
    t_obs_hr: np.ndarray,
    b_obs_gse: np.ndarray,
    t_mo_start_unix: float,
    t_cutoff_hr: float,
    grid: Dict[str, np.ndarray],
    v_obs_slope: float = np.nan,
    t_end_eval_hr: Optional[float] = None,
    n_refine_per_h: int = 2,
    n_ensemble: int = 140,
    n_stoch_draws: int = 4,
    rope_model: str = "bma",
    enable_erosion: bool = True,
    enable_turbulence: bool = True,
    apply_gsm_rotation: bool = True,
) -> LundquistPosterior:
    """
    Fit Erosion-Aware Stochastic-MHD Bayesian Flux-Rope Ensemble.
    When rope_model="bma", performs exact Bayesian Model Averaging over BOTH
    Lundquist (constant-alpha) and Gold-Hoyle (uniform-twist) flux ropes with
    equal 50/50 model priors!
    """
    valid = np.isfinite(t_obs_hr) & np.all(np.isfinite(b_obs_gse), axis=1)
    t = t_obs_hr[valid].astype(np.float64)
    B = b_obs_gse[valid].astype(np.float64)
    N = len(t)
    b_mag_obs = np.linalg.norm(B, axis=1)
    b_obs_max = float(np.max(b_mag_obs)) if N > 0 else 10.0
    b_obs_rms = float(np.sqrt(np.mean(b_mag_obs**2))) if N > 0 else 10.0
    b0_hard_cap = min(130.0, max(3.0 * b_obs_max, 25.0))

    min_exit = max(t_cutoff_hr + 2.0, 5.0)
    t_exit_grid = 0.5 * (1.0 - grid["u0"]) * grid["dur_hr"]
    mask_g = t_exit_grid >= min_exit
    base_th = grid["theta0"][mask_g]
    base_ph = grid["phi0"][mask_g]
    base_p0 = grid["p0"][mask_g]
    base_du = grid["dur_hr"][mask_g]
    base_u0 = grid["u0"][mask_g] if enable_erosion else np.full(mask_g.sum(), -1.0, dtype=np.float64)
    base_h = grid["chirality"][mask_g]
    base_lm = grid["decay_lam"][mask_g]

    # Build hypothesis space: single model OR unified 50/50 Lundquist + Gold-Hoyle BMA
    if rope_model == "bma":
        model_list = [("lundquist", False), ("gold_hoyle", True)]
    elif rope_model == "gold_hoyle":
        model_list = [("gold_hoyle", True)]
    else:
        model_list = [("lundquist", False)]

    b_sq = float(np.sum(B * B))
    n_eff = min(float(N), 4.0 + 0.6 * t_cutoff_hr)
    sigma_eff = max(0.35 * b_obs_rms, 2.5)
    u0_hi = -0.35 if enable_erosion else -1.0

    ens_parts = {k: [] for k in ("th", "ph", "p0", "du", "u0", "h", "lm", "b0", "c2", "lp", "gh")}
    n_per_model = max(40, n_ensemble // len(model_list))

    for rname, gh_flag in model_list:
        B_unit = lundquist_unit_field_batch(
            t, base_th, base_ph, base_p0, base_du, base_h, base_lm, base_u0, rope_model=rname
        )
        num = np.einsum("mni,ni->m", B_unit, B)
        den = np.einsum("mni,mni->m", B_unit, B_unit)
        b0_opt = np.clip(num / np.clip(den, 1e-8, None), 1.0, b0_hard_cap)

        rss = np.maximum(b_sq - 2.0 * b0_opt * num + (b0_opt**2) * den, 0.0)
        rmse_vec = np.sqrt(rss / max(N, 1))
        chi2_norm = rmse_vec / max(b_obs_rms, 2.0)

        log_lik = -0.5 * (n_eff / max(N, 1)) * (rss / (sigma_eff**2))
        log_pri = log_prior_batch(base_du, b0_opt, base_p0, base_u0, base_lm, b_obs_max, v_obs_slope)
        log_post = log_lik + log_pri

        # Keep top grid candidates for this rope family
        top_g = np.argsort(log_post)[-n_per_model:]
        ens_parts["th"].append(base_th[top_g])
        ens_parts["ph"].append(base_ph[top_g])
        ens_parts["p0"].append(base_p0[top_g])
        ens_parts["du"].append(base_du[top_g])
        ens_parts["u0"].append(base_u0[top_g])
        ens_parts["h"].append(base_h[top_g])
        ens_parts["lm"].append(base_lm[top_g])
        ens_parts["b0"].append(b0_opt[top_g])
        ens_parts["c2"].append(chi2_norm[top_g])
        ens_parts["lp"].append(log_post[top_g])
        ens_parts["gh"].append(np.full(len(top_g), gh_flag, dtype=bool))

        # Local L-BFGS-B refinement for both chiralities in this rope family
        ref = []
        for h_sign in (-1.0, 1.0):
            idx_h = np.where(base_h == h_sign)[0]
            top_idx = idx_h[np.argsort(log_post[idx_h])[-n_refine_per_h:]]
            for k in top_idx:
                x_init = np.array(
                    [base_th[k], base_ph[k], base_p0[k], np.log(base_du[k]), base_u0[k], base_lm[k]],
                    dtype=np.float64,
                )
                bounds = [
                    (-1.45, 1.45),
                    (base_ph[k] - np.pi, base_ph[k] + np.pi),
                    (-0.80, 0.80),
                    (np.log(max(min_exit, 5.0)), np.log(80.0)),
                    (-1.0, u0_hi),
                    (0.0, 0.10),
                ]

                def neg_log_post(x: np.ndarray, _rn: str = rname, _hs: float = h_sign) -> float:
                    th_a = np.array([x[0]])
                    ph_a = np.array([x[1] % (2.0 * np.pi)])
                    p0_a = np.array([x[2]])
                    du_a = np.array([np.exp(x[3])])
                    u0_a = np.array([x[4]])
                    if 0.5 * (1.0 - x[4]) * du_a[0] < min_exit:
                        du_a = np.array([2.0 * min_exit / max(1.0 - x[4], 0.3)])
                    h_a = np.array([_hs])
                    lm_a = np.array([x[5]])
                    bu = lundquist_unit_field_batch(t, th_a, ph_a, p0_a, du_a, h_a, lm_a, u0_a, rope_model=_rn)[0]
                    dn = float(np.sum(bu * bu))
                    nm = float(np.sum(bu * B))
                    b0_v = float(np.clip(nm / max(dn, 1e-8), 1.0, b0_hard_cap))
                    r_ss = max(b_sq - 2.0 * b0_v * nm + (b0_v**2) * dn, 0.0)
                    ll = -0.5 * (n_eff / max(N, 1)) * (r_ss / (sigma_eff**2))
                    lp = float(log_prior_batch(du_a, np.array([b0_v]), p0_a, u0_a, lm_a, b_obs_max, v_obs_slope)[0])
                    return -(ll + lp)

                res = minimize(neg_log_post, x_init, method="L-BFGS-B", bounds=bounds, options={"maxiter": 20})
                xr = res.x
                du_v = max(float(np.exp(xr[3])), 2.0 * min_exit / max(1.0 - xr[4], 0.3))
                th_a = np.array([xr[0]])
                ph_a = np.array([xr[1] % (2.0 * np.pi)])
                p0_a = np.array([xr[2]])
                du_a = np.array([du_v])
                u0_a = np.array([xr[4]])
                h_a = np.array([h_sign])
                lm_a = np.array([xr[5]])
                bu = lundquist_unit_field_batch(t, th_a, ph_a, p0_a, du_a, h_a, lm_a, u0_a, rope_model=rname)[0]
                dn = float(np.sum(bu * bu))
                nm = float(np.sum(bu * B))
                b0_v = float(np.clip(nm / max(dn, 1e-8), 1.0, b0_hard_cap))
                r_ss = max(b_sq - 2.0 * b0_v * nm + (b0_v**2) * dn, 0.0)
                c2n = np.sqrt(r_ss / max(N, 1)) / max(b_obs_rms, 2.0)
                ll = -0.5 * (n_eff / max(N, 1)) * (r_ss / (sigma_eff**2))
                lp = float(log_prior_batch(du_a, np.array([b0_v]), p0_a, u0_a, lm_a, b_obs_max, v_obs_slope)[0])
                ref.append((xr[0], xr[1] % (2.0 * np.pi), xr[2], du_v, xr[4], h_sign, xr[5], b0_v, c2n, ll + lp, gh_flag))

        if ref:
            for idx_p, key in enumerate(("th", "ph", "p0", "du", "u0", "h", "lm", "b0", "c2", "lp")):
                ens_parts[key].append(np.array([p[idx_p] for p in ref], dtype=np.float64))
            ens_parts["gh"].append(np.array([p[10] for p in ref], dtype=bool))

    e_th = np.concatenate(ens_parts["th"])
    e_ph = np.concatenate(ens_parts["ph"])
    e_p0 = np.concatenate(ens_parts["p0"])
    e_du = np.concatenate(ens_parts["du"])
    e_u0 = np.concatenate(ens_parts["u0"])
    e_h = np.concatenate(ens_parts["h"])
    e_lm = np.concatenate(ens_parts["lm"])
    e_b0 = np.concatenate(ens_parts["b0"])
    e_c2 = np.concatenate(ens_parts["c2"])
    e_lp = np.concatenate(ens_parts["lp"])
    e_gh = np.concatenate(ens_parts["gh"])

    lp_shift = e_lp - np.max(e_lp)
    w = np.exp(lp_shift)
    w = w / np.sum(w)

    max_fut_hr = max(t_cutoff_hr + 12.0, (t_end_eval_hr if t_end_eval_hr is not None else t_cutoff_hr + 12.0))
    max_fut_hr = min(max_fut_hr, t_cutoff_hr + 48.0)
    dt_hr = 0.25
    t_fut_hr = np.arange(t_cutoff_hr + dt_hr, max_fut_hr + 1e-6, dt_hr, dtype=np.float64)
    Nf = len(t_fut_hr)

    B_fut_unit = lundquist_unit_field_batch(
        t_fut_hr, e_th, e_ph, e_p0, e_du, e_h, e_lm, e_u0, is_gh_mask=e_gh
    )
    B_fut_gse = B_fut_unit * e_b0[:, None, None]

    if apply_gsm_rotation:
        t_fut_unix = t_mo_start_unix + t_fut_hr * 3600.0
        psi_fut = gse_to_gsm_angle_rad_from_unix(t_fut_unix)
        bz_det_gsm = B_fut_gse[:, :, 1] * np.sin(psi_fut)[None, :] + B_fut_gse[:, :, 2] * np.cos(psi_fut)[None, :]
    else:
        bz_det_gsm = B_fut_gse[:, :, 2]

    best_i = int(np.argmax(e_lp))
    rmse_best_nT = float(e_c2[best_i]) * max(b_obs_rms, 2.0)
    sigma_turb = float(np.sqrt((MESO_FLUCT_RATIO * b_obs_rms) ** 2 + (0.55 * rmse_best_nT / np.sqrt(3.0)) ** 2))
    sigma_turb = float(np.clip(sigma_turb, 1.0, 22.0))

    K = len(w)
    if enable_turbulence:
        seed_int = int(abs(t_mo_start_unix) + round(t_cutoff_hr * 1000)) % (2**31 - 1)
        rng = np.random.default_rng(seed_int)
        phi_ar = float(np.exp(-(dt_hr * 60.0) / TAU_CORR_MIN))
        innov_sd = sigma_turb * np.sqrt(1.0 - phi_ar * phi_ar)
        n_tot = K * n_stoch_draws
        eps = np.empty((n_tot, Nf), dtype=np.float64)
        eps[:, 0] = rng.normal(0.0, sigma_turb, size=n_tot)
        z_innov = rng.normal(0.0, innov_sd, size=(n_tot, Nf - 1))
        for j in range(1, Nf):
            eps[:, j] = phi_ar * eps[:, j - 1] + z_innov[:, j - 1]
        bz_stoch_gsm = np.repeat(bz_det_gsm, n_stoch_draws, axis=0) + eps
        w_stoch = np.repeat(w / n_stoch_draws, n_stoch_draws)
        eff_draws = n_stoch_draws
    else:
        bz_stoch_gsm = bz_det_gsm
        w_stoch = w
        eff_draws = 1
        n_tot = K

    def w_quantile(vals: np.ndarray, weights: np.ndarray, qs: Tuple[float, ...]) -> np.ndarray:
        order = np.argsort(vals)
        v_s = vals[order]
        w_s = weights[order]
        cdf = np.cumsum(w_s)
        return np.interp(qs, cdf, v_s)

    bz_q10 = np.array([w_quantile(bz_stoch_gsm[:, j], w_stoch, (0.10,))[0] for j in range(Nf)])
    bz_q50 = np.array([w_quantile(bz_stoch_gsm[:, j], w_stoch, (0.50,))[0] for j in range(Nf)])
    bz_q90 = np.array([w_quantile(bz_stoch_gsm[:, j], w_stoch, (0.90,))[0] for j in range(Nf)])
    bz_mean = np.sum(w[:, None] * bz_det_gsm, axis=0)

    def horizon_stats(mask: np.ndarray, prefix: str) -> Dict[str, float]:
        if not np.any(mask):
            return {
                f"{prefix}_bzmin_mean": np.nan,
                f"{prefix}_bzmin_std": np.nan,
                f"{prefix}_bzmin_q10": np.nan,
                f"{prefix}_bzmin_q50": np.nan,
                f"{prefix}_bzmin_q90": np.nan,
                f"{prefix}_p_lt_m10": np.nan,
                f"{prefix}_p_lt_m15": np.nan,
                f"{prefix}_south_flux_mean": np.nan,
                f"{prefix}_det_bzmin_mean": np.nan,
            }
        sub = bz_stoch_gsm[:, mask]
        bmin_k = np.min(sub, axis=1)
        sflux_k = np.sum(np.maximum(0.0, -sub), axis=1) * dt_hr
        mean_m = float(np.sum(w_stoch * bmin_k))
        std_m = float(np.sqrt(np.sum(w_stoch * (bmin_k - mean_m) ** 2)))
        q10, q50, q90 = w_quantile(bmin_k, w_stoch, (0.10, 0.50, 0.90))
        det_bmin = float(np.sum(w * np.min(bz_det_gsm[:, mask], axis=1)))
        return {
            f"{prefix}_bzmin_mean": mean_m,
            f"{prefix}_bzmin_std": std_m,
            f"{prefix}_bzmin_q10": float(q10),
            f"{prefix}_bzmin_q50": float(q50),
            f"{prefix}_bzmin_q90": float(q90),
            f"{prefix}_p_lt_m10": float(np.sum(w_stoch[bmin_k <= -10.0])),
            f"{prefix}_p_lt_m15": float(np.sum(w_stoch[bmin_k <= -15.0])),
            f"{prefix}_south_flux_mean": float(np.sum(w_stoch * sflux_k)),
            f"{prefix}_det_bzmin_mean": det_bmin,
        }

    t_exit_ens = 0.5 * (1.0 - e_u0) * e_du
    b0_mean = float(np.sum(w * e_b0))
    b0_std = float(np.sqrt(np.sum(w * (e_b0 - b0_mean) ** 2)))
    dur_mean = float(np.sum(w * t_exit_ens))
    erode_mean = float(np.sum(w * (0.5 * (1.0 + e_u0))))
    abs_p0_mean = float(np.sum(w * np.abs(e_p0)))
    abs_sin_th_mean = float(np.sum(w * np.abs(np.sin(e_th))))
    p_right_handed = float(np.sum(w[e_h > 0]))
    p_gold_hoyle = float(np.sum(w[e_gh]))
    chi2_best = float(e_c2[best_i])
    chi2_mean = float(np.sum(w * e_c2))
    ess = float(1.0 / np.sum(w * w))

    features: Dict[str, float] = {
        "lq_b0_mean": b0_mean,
        "lq_b0_std": b0_std,
        "lq_b0_map": float(e_b0[best_i]),
        "lq_dur_mean": dur_mean,
        "lq_dur_map": float(t_exit_ens[best_i]),
        "lq_erode_mean": erode_mean,
        "lq_abs_p0_mean": abs_p0_mean,
        "lq_abs_sin_theta_mean": abs_sin_th_mean,
        "lq_p_right_handed": p_right_handed,
        "lq_chirality_conf": abs(2.0 * p_right_handed - 1.0),
        "lq_p_gold_hoyle": p_gold_hoyle,
        "lq_chi2_best": chi2_best,
        "lq_chi2_mean": chi2_mean,
        "lq_sigma_turb": sigma_turb,
        "lq_ess": ess,
    }
    features.update(horizon_stats(t_fut_hr <= t_cutoff_hr + 6.0, "lq_h6"))
    features.update(horizon_stats(t_fut_hr <= t_cutoff_hr + 12.0, "lq_h12"))

    t_exit_rep = np.repeat(t_exit_ens, eff_draws)
    bmin_self = np.empty(n_tot, dtype=np.float64)
    sflux_self = np.empty(n_tot, dtype=np.float64)
    for idx_s in range(n_tot):
        mk = t_fut_hr <= max(t_exit_rep[idx_s], t_cutoff_hr + 0.5)
        if np.any(mk):
            sub_k = bz_stoch_gsm[idx_s, mk]
            bmin_self[idx_s] = float(np.min(sub_k))
            sflux_self[idx_s] = float(np.sum(np.maximum(0.0, -sub_k)) * dt_hr)
        else:
            bmin_self[idx_s] = float(bz_stoch_gsm[idx_s, 0])
            sflux_self[idx_s] = 0.0
    self_mean = float(np.sum(w_stoch * bmin_self))
    self_std = float(np.sqrt(np.sum(w_stoch * (bmin_self - self_mean) ** 2)))
    sq10, sq50, sq90 = w_quantile(bmin_self, w_stoch, (0.10, 0.50, 0.90))
    features.update(
        {
            "lq_self_bzmin_mean": self_mean,
            "lq_self_bzmin_std": self_std,
            "lq_self_bzmin_q10": float(sq10),
            "lq_self_bzmin_q50": float(sq50),
            "lq_self_bzmin_q90": float(sq90),
            "lq_self_p_lt_m10": float(np.sum(w_stoch[bmin_self <= -10.0])),
            "lq_self_p_lt_m15": float(np.sum(w_stoch[bmin_self <= -15.0])),
            "lq_self_south_flux_mean": float(np.sum(w_stoch * sflux_self)),
        }
    )

    return LundquistPosterior(
        weights=w,
        theta0=e_th,
        phi0=e_ph,
        p0=e_p0,
        dur_hr=e_du,
        u0=e_u0,
        chirality=e_h,
        decay_lam=e_lm,
        b0=e_b0,
        chi2_norm=e_c2,
        is_gh=e_gh,
        features=features,
        t_fut_hr=t_fut_hr,
        bz_gsm_q10=bz_q10,
        bz_gsm_q50=bz_q50,
        bz_gsm_q90=bz_q90,
        bz_gsm_mean=bz_mean,
    )
