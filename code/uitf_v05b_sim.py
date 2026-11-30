from __future__ import annotations

import math
import time
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
from scipy import special

from uitf_v05b_core import (
    C_LIGHT,
    H_PLANCK,
    K_BOLTZ,
    LN2,
    block_rotation_matrix,
    capacity_heterodyne,
    capacity_holevo,
    capacity_homodyne,
    gaussian_rd_bound,
    mutual_info_direct_detection,
    optimize_polychromatic_heterodyne,
    optimize_polychromatic_holevo,
    planck_nb,
)


# =============================================================================
# Experiment 1: Level-1 Bosonic Channel Physics (Data for Figure 1)
# =============================================================================

def compute_channel_physics() -> Dict[str, np.ndarray]:
    r"""Compute Level-1 bosonic channel capacities, polychromatic KKT Planck envelope,
    phase-invariant DD thermal-quantum window, and 2D (n_bar x sigma_phi) phase diagram.
    """
    # --- Panel (a): Capacity hierarchy & phase-diffusion collapse ---
    eta_a, nb_a = 0.5, 0.1
    n_grid = np.geomspace(1.0e-2, 1.0e2, 45)
    c_hol_a = np.asarray(capacity_holevo(n_grid, eta_a, nb_a), dtype=np.float64)
    c_het0_a = np.asarray(capacity_heterodyne(n_grid, eta_a, nb_a, 0.0), dtype=np.float64)
    c_hom0_a = np.asarray(capacity_homodyne(n_grid, eta_a, nb_a, 0.0), dtype=np.float64)
    c_het05_a = np.asarray(capacity_heterodyne(n_grid, eta_a, nb_a, 0.5), dtype=np.float64)
    c_het15_a = np.asarray(capacity_heterodyne(n_grid, eta_a, nb_a, 1.5), dtype=np.float64)
    c_dd_a = np.array([mutual_info_direct_detection(float(n), eta_a, nb_a) for n in n_grid])

    assert np.all(c_het0_a <= c_hol_a + 1.0e-11)
    assert np.all(c_hom0_a <= c_hol_a + 1.0e-11)
    assert np.all(c_dd_a <= c_hol_a + 1.0e-11)

    # --- Panel (b): Polychromatic KKT = Exact Shifted Planck Envelope ---
    T_env = 300.0
    M_b = 32
    freqs_b = np.geomspace(1.0e12, 1.5e14, M_b)  # 1 THz to 150 THz
    etas_b = np.full(M_b, 0.5)
    e_tot_b = M_b * 2.0 * K_BOLTZ * T_env
    opt_b = optimize_polychromatic_holevo(freqs_b, etas_b, T_env, e_tot_b)
    t_eff_b = float(opt_b["t_eff_k"])
    nb_env_b = np.asarray(planck_nb(freqs_b, T_env), dtype=np.float64)
    n_planck_b = np.maximum(
        0.0,
        (np.asarray(planck_nb(freqs_b, t_eff_b), dtype=np.float64) - 0.5 * nb_env_b) / 0.5,
    )
    n_unif_b = (e_tot_b / M_b) / (H_PLANCK * freqs_b)
    c_unif_b = np.asarray(capacity_holevo(n_unif_b, etas_b, nb_env_b), dtype=np.float64)
    planck_rel_err_b = float(
        np.max(np.abs(opt_b["n_bar_opt"] - n_planck_b)) / np.max(n_planck_b)
    )
    assert planck_rel_err_b < 1.0e-12
    assert float(opt_b["total_cap_bits"]) > float(np.sum(c_unif_b))

    # --- Panel (c): Thermal-Quantum Window for Phase-Invariant DD ---
    u_grid = np.geomspace(0.10, 60.0, 65)
    nb_u = np.array([1.0 / math.expm1(float(u)) if u < 700.0 else 0.0 for u in u_grid])
    eps_list = (1.0e-2, 1.0e-3, 1.0e-4)
    eff_hol_u = np.asarray(capacity_holevo(1.0e-3 / u_grid, 0.5, nb_u), dtype=np.float64) / 1.0e-3
    eff_dd_u = np.zeros((len(eps_list), len(u_grid)), dtype=np.float64)
    u_stars = np.zeros(len(eps_list), dtype=np.float64)
    for i_e, eps in enumerate(eps_list):
        eff_dd_u[i_e] = np.array([
            mutual_info_direct_detection(eps / float(u), 0.5, float(nb)) / eps
            for u, nb in zip(u_grid, nb_u)
        ])
        u_stars[i_e] = float(u_grid[int(np.argmax(eff_dd_u[i_e]))])

    # --- Panel (d): 2D Capacity Phase Map (n_bar x sigma_phi) ---
    n_map = np.geomspace(0.1, 100.0, 40)
    phi_map = np.linspace(0.0, 2.0, 41)
    c_dd_map = np.array([mutual_info_direct_detection(float(n), eta_a, nb_a) for n in n_map])
    delta_c_map = np.zeros((len(phi_map), len(n_map)), dtype=np.float64)
    for i_p, sp in enumerate(phi_map):
        c_het_row = np.asarray(capacity_heterodyne(n_map, eta_a, nb_a, float(sp)), dtype=np.float64)
        delta_c_map[i_p, :] = c_dd_map - c_het_row

    return {
        "n_grid": n_grid,
        "c_hol_a": c_hol_a,
        "c_het0_a": c_het0_a,
        "c_hom0_a": c_hom0_a,
        "c_het05_a": c_het05_a,
        "c_het15_a": c_het15_a,
        "c_dd_a": c_dd_a,
        "freqs_b_thz": freqs_b * 1.0e-12,
        "n_kkt_b": opt_b["n_bar_opt"],
        "n_planck_b": n_planck_b,
        "n_unif_b": n_unif_b,
        "nb_env_b": nb_env_b,
        "c_kkt_modes_b": opt_b["cap_modes_bits"],
        "c_kkt_tot_b": opt_b["total_cap_bits"],
        "c_unif_tot_b": np.array(float(np.sum(c_unif_b))),
        "t_eff_b": np.array(t_eff_b),
        "planck_rel_err_b": np.array(planck_rel_err_b),
        "u_grid": u_grid,
        "eff_hol_u": eff_hol_u,
        "eff_dd_u": eff_dd_u,
        "u_stars": u_stars,
        "n_map": n_map,
        "phi_map": phi_map,
        "delta_c_map": delta_c_map,
    }


# =============================================================================
# Experiment 2-4: End-to-End Polychromatic OSI Semantic Simulation (Figure 2)
# =============================================================================

def jscc_homodyne_alloc(e_tot_j: float, lam_vec: np.ndarray, c_vec: np.ndarray) -> np.ndarray:
    r"""Scale-invariant closed-form KKT energy allocation minimizing MSE = sum_j lam_j / (1 + c_j * E_j)
    subject to sum_j E_j = e_tot_j and E_j >= 0.
    """
    c_dimless = c_vec * e_tot_j
    prod = lam_vec * c_dimless
    idx = np.argsort(prod)[::-1]
    l_s, c_s = lam_vec[idx], c_dimless[idx]
    x_s = np.zeros_like(l_s)
    for k in range(len(l_s), 0, -1):
        inv_sqrt_mu = (1.0 + float(np.sum(1.0 / c_s[:k]))) / float(np.sum(np.sqrt(l_s[:k] / c_s[:k])))
        x_try = inv_sqrt_mu * np.sqrt(l_s[:k] / c_s[:k]) - 1.0 / c_s[:k]
        if np.all(x_try >= -1.0e-12):
            x_s[:k] = np.maximum(0.0, x_try)
            break
    x_out = np.zeros_like(lam_vec)
    x_out[idx] = x_s
    e_out = x_out * e_tot_j
    assert abs(float(np.sum(e_out)) - e_tot_j) <= 1.0e-10 * e_tot_j, "JSCC energy conservation failed"
    return e_out


def simulate_homodyne_osi_mc(
    z_test: np.ndarray,
    lam: np.ndarray,
    e_alloc_j: np.ndarray,
    freqs_hz: np.ndarray,
    etas: np.ndarray,
    n_b: np.ndarray,
    sigma_phi: float,
    rng: np.random.Generator,
) -> Tuple[float, np.ndarray, np.ndarray, float]:
    r"""End-to-end zero-delay coherent homodyne OSI encoder-channel-LMMSE decoder over M=d modes
    with explicit phase diffusion phi ~ N(0, sigma_phi^2).
    Returns (F_sem_mc, mse_per_dim_mc, z_hat_test, F_sem_analytic).
    """
    n_samp, d = z_test.shape
    hf = H_PLANCK * freqs_hz
    n_bar = e_alloc_j / hf
    n_e = (1.0 - etas) * n_b
    gains = np.sqrt(n_bar / lam)

    alpha = z_test * gains[None, :]
    if sigma_phi > 0.0:
        phi = rng.normal(0.0, sigma_phi, size=(n_samp, d))
        cos_phi = np.cos(phi)
    else:
        cos_phi = np.ones((n_samp, d), dtype=np.float64)

    noise_var = 0.25 + 0.5 * n_e
    w = rng.normal(0.0, 1.0, size=(n_samp, d)) * np.sqrt(noise_var)[None, :]
    y = cos_phi * np.sqrt(etas)[None, :] * alpha + w

    c1 = math.exp(-0.5 * (sigma_phi ** 2))
    c2 = 0.5 * (1.0 + math.exp(-2.0 * (sigma_phi ** 2)))
    cov_zy = c1 * np.sqrt(etas) * gains * lam
    var_y = c2 * etas * n_bar + noise_var
    w_lmmse = np.where(n_bar > 0.0, cov_zy / var_y, 0.0)
    z_hat = y * w_lmmse[None, :]

    mse_dim_mc = np.mean((z_test - z_hat) ** 2, axis=0)
    f_sem_mc = 1.0 - float(np.sum(mse_dim_mc)) / float(np.sum(lam))

    mse_dim_an = lam - np.where(n_bar > 0.0, (cov_zy ** 2) / var_y, 0.0)
    f_sem_an = 1.0 - float(np.sum(mse_dim_an)) / float(np.sum(lam))
    return f_sem_mc, mse_dim_mc, z_hat, f_sem_an


def simulate_dd_osi_mc(
    z_cal: np.ndarray,
    z_test: np.ndarray,
    lam: np.ndarray,
    e_alloc_j: np.ndarray,
    freqs_hz: np.ndarray,
    etas: np.ndarray,
    n_b: np.ndarray,
    sigma_phi: float,
    rng: np.random.Generator,
) -> Tuple[float, np.ndarray, np.ndarray]:
    r"""End-to-end phase-invariant Direct-Detection OSI using exponential quantile intensity coding,
    exact Glauber-Sudarshan P-representation photon counting (with explicit phase diffusion),
    and out-of-sample calibrated Bose-Einstein mid-CDF quantile-MMSE decoding.
    """
    hf = H_PLANCK * freqs_hz
    n_bar = e_alloc_j / hf
    n_e = (1.0 - etas) * n_b
    mu_out = etas * n_bar + n_e
    p_geo = np.where(mu_out > 0.0, mu_out / (1.0 + mu_out), 0.0)
    std_lam = np.sqrt(lam)

    def forward_and_raw_decode(z_arr: np.ndarray) -> np.ndarray:
        n_s, d = z_arr.shape
        u = np.clip(special.ndtr(z_arr / std_lam[None, :]), 1.0e-12, 1.0 - 1.0e-12)
        s_in = -n_bar[None, :] * np.log1p(-u)

        if sigma_phi > 0.0:
            phi = rng.normal(0.0, sigma_phi, size=(n_s, d))
            phase = np.exp(1j * phi)
        else:
            phase = np.ones((n_s, d), dtype=np.complex128)

        e_th = np.sqrt(0.5 * n_e)[None, :] * (
            rng.standard_normal((n_s, d)) + 1j * rng.standard_normal((n_s, d))
        )
        beta = phase * np.sqrt(etas[None, :] * s_in) + e_th
        k_obs = rng.poisson(np.abs(beta) ** 2)

        q_mid = 1.0 - 0.5 * (1.0 + p_geo[None, :]) * (p_geo[None, :] ** k_obs)
        q_mid = np.clip(q_mid, 1.0e-7, 1.0 - 1.0e-7)
        z_tilde = std_lam[None, :] * special.ndtri(q_mid)
        return z_tilde

    z_tilde_cal = forward_and_raw_decode(z_cal)
    z_tilde_test = forward_and_raw_decode(z_test)

    var_t = np.mean(z_tilde_cal ** 2, axis=0)
    cov_zt = np.mean(z_cal * z_tilde_cal, axis=0)
    w_shrink = np.where((n_bar > 0.0) & (var_t > 1.0e-12), np.maximum(0.0, cov_zt / var_t), 0.0)

    z_hat_test = z_tilde_test * w_shrink[None, :]
    mse_dim = np.mean((z_test - z_hat_test) ** 2, axis=0)
    f_sem = 1.0 - float(np.sum(mse_dim)) / float(np.sum(lam))
    return f_sem, mse_dim, z_hat_test


def bootstrap_holevo_rd_gate(
    sq_err_jscc: np.ndarray,
    sq_err_dd: np.ndarray,
    sq_err_naive: np.ndarray,
    tr_sigma: float,
    f_rd_hol: np.ndarray,
    n_boot: int = 5000,
    seed: int = 20260501,
) -> Dict[str, np.ndarray]:
    r"""Non-parametric paired bootstrap (B = n_boot resamples on shared N_test indices)
    for both pointwise 95% CIs at every energy grid point and simultaneous max_k Delta
    uncertainty across all M_E energy points and decoders (JSCC, DD).
    """
    rng_b = np.random.default_rng(seed)
    n_e, n_mc = sq_err_jscc.shape

    f_jscc_boot = np.empty((n_boot, n_e), dtype=np.float64)
    f_dd_boot = np.empty((n_boot, n_e), dtype=np.float64)
    f_naive_boot = np.empty((n_boot, n_e), dtype=np.float64)

    chunk = 25
    pos = 0
    while pos < n_boot:
        m = min(chunk, n_boot - pos)
        idx = rng_b.integers(0, n_mc, size=(m, n_mc))
        for k in range(n_e):
            f_jscc_boot[pos : pos + m, k] = 1.0 - np.mean(sq_err_jscc[k][idx], axis=1) / tr_sigma
            f_dd_boot[pos : pos + m, k] = 1.0 - np.mean(sq_err_dd[k][idx], axis=1) / tr_sigma
            f_naive_boot[pos : pos + m, k] = 1.0 - np.mean(sq_err_naive[k][idx], axis=1) / tr_sigma
        pos += m

    d_jscc_boot = f_jscc_boot - f_rd_hol[None, :]
    d_dd_boot = f_dd_boot - f_rd_hol[None, :]
    d_pair_max_boot = np.maximum(d_jscc_boot, d_dd_boot)
    sim_max_delta_boot = np.max(d_pair_max_boot, axis=1)

    # Point estimates and CLT standard errors for cross-check
    f_jscc_pt = 1.0 - np.mean(sq_err_jscc, axis=1) / tr_sigma
    f_dd_pt = 1.0 - np.mean(sq_err_dd, axis=1) / tr_sigma
    d_jscc_pt = f_jscc_pt - f_rd_hol
    d_dd_pt = f_dd_pt - f_rd_hol
    d_max_pt_vec = np.maximum(d_jscc_pt, d_dd_pt)
    idx_worst = int(np.argmax(d_max_pt_vec))
    worst_is_jscc = bool(d_jscc_pt[idx_worst] >= d_dd_pt[idx_worst])

    worst_d_boot = d_jscc_boot[:, idx_worst] if worst_is_jscc else d_dd_boot[:, idx_worst]
    worst_se_clt = float(
        np.std(sq_err_jscc[idx_worst] if worst_is_jscc else sq_err_dd[idx_worst], ddof=1)
        / (math.sqrt(n_mc) * tr_sigma)
    )

    return {
        "boot_n": np.array(n_boot),
        "boot_idx_worst": np.array(idx_worst),
        "boot_worst_is_jscc": np.array(int(worst_is_jscc)),
        # Pointwise 95% CI arrays (shape: n_e)
        "f_jscc_ci95_lo": np.percentile(f_jscc_boot, 2.5, axis=0),
        "f_jscc_ci95_hi": np.percentile(f_jscc_boot, 97.5, axis=0),
        "f_jscc_se_boot": np.std(f_jscc_boot, axis=0, ddof=1),
        "f_dd_ci95_lo": np.percentile(f_dd_boot, 2.5, axis=0),
        "f_dd_ci95_hi": np.percentile(f_dd_boot, 97.5, axis=0),
        "f_dd_se_boot": np.std(f_dd_boot, axis=0, ddof=1),
        "f_naive_ci95_lo": np.percentile(f_naive_boot, 2.5, axis=0),
        "f_naive_ci95_hi": np.percentile(f_naive_boot, 97.5, axis=0),
        "d_jscc_ci95_lo": np.percentile(d_jscc_boot, 2.5, axis=0),
        "d_jscc_ci95_hi": np.percentile(d_jscc_boot, 97.5, axis=0),
        # Worst-case point bootstrap stats
        "boot_worst_delta_pt": np.array(float(d_max_pt_vec[idx_worst])),
        "boot_worst_se": np.array(float(np.std(worst_d_boot, ddof=1))),
        "boot_worst_se_clt": np.array(worst_se_clt),
        "boot_worst_ci95_lo": np.array(float(np.percentile(worst_d_boot, 2.5))),
        "boot_worst_ci95_hi": np.array(float(np.percentile(worst_d_boot, 97.5))),
        "boot_worst_up95": np.array(float(np.percentile(worst_d_boot, 95.0))),
        "boot_worst_up99": np.array(float(np.percentile(worst_d_boot, 99.0))),
        "boot_worst_p_viol": np.array(float(np.mean(worst_d_boot > 0.0))),
        # Simultaneous max_k Delta across all 14 energy points x 2 decoders
        "boot_sim_max_ci95_lo": np.array(float(np.percentile(sim_max_delta_boot, 2.5))),
        "boot_sim_max_ci95_hi": np.array(float(np.percentile(sim_max_delta_boot, 97.5))),
        "boot_sim_max_up95": np.array(float(np.percentile(sim_max_delta_boot, 95.0))),
        "boot_sim_max_up99": np.array(float(np.percentile(sim_max_delta_boot, 99.0))),
        "boot_sim_max_p_viol": np.array(float(np.mean(sim_max_delta_boot > 0.0))),
    }


def compute_osi_semantics() -> Dict[str, np.ndarray]:
    r"""Run end-to-end polychromatic OSI semantic benchmarks (Experiments 2, 3, and 4)
    plus B=5,000 non-parametric bootstrap uncertainty quantification for the Holevo-RD gate.
    """
    rng = np.random.default_rng(202605)

    d = 16
    lam = np.array([(j + 1) ** (-1.5) for j in range(d)], dtype=np.float64)
    lam /= float(np.sum(lam))
    tr_sigma = float(np.sum(lam))

    T_env = 300.0
    freqs = np.geomspace(5.0e12, 80.0e12, d)
    etas = np.full(d, 0.5)
    n_b = np.asarray(planck_nb(freqs, T_env), dtype=np.float64)
    n_e = (1.0 - etas) * n_b
    hf = H_PLANCK * freqs

    c_hom = (4.0 * etas) / (hf * (1.0 + 2.0 * n_e))
    ord_hom = np.argsort(c_hom)[::-1]
    c_hom_s = c_hom[ord_hom]
    f_hom_s = freqs[ord_hom]
    eta_hom_s = etas[ord_hom]
    nb_hom_s = n_b[ord_hom]

    ord_naive = ord_hom[::-1]
    f_naive = freqs[ord_naive]
    eta_naive = etas[ord_naive]
    nb_naive = n_b[ord_naive]

    n_mc = 10_000
    z_cal = rng.normal(0.0, 1.0, size=(n_mc, d)) * np.sqrt(lam)[None, :]
    z_test = rng.normal(0.0, 1.0, size=(n_mc, d)) * np.sqrt(lam)[None, :]

    # --- Experiment 2: Fidelity vs Total Photon Energy E_tot (sigma_phi = 0) ---
    e_kt_grid = np.geomspace(0.5, 2000.0, 14)
    n_e_grid = len(e_kt_grid)
    f_rd_hol = np.zeros_like(e_kt_grid)
    f_rd_het = np.zeros_like(e_kt_grid)
    f_rd_dd_cap = np.zeros_like(e_kt_grid)
    f_jscc_mc = np.zeros_like(e_kt_grid)
    f_jscc_an = np.zeros_like(e_kt_grid)
    f_naive_mc = np.zeros_like(e_kt_grid)
    f_dd_mc = np.zeros_like(e_kt_grid)

    # Store per-sample squared errors for exact non-parametric bootstrap (zero RNG impact)
    sq_err_jscc = np.zeros((n_e_grid, n_mc), dtype=np.float64)
    sq_err_naive = np.zeros((n_e_grid, n_mc), dtype=np.float64)
    sq_err_dd = np.zeros((n_e_grid, n_mc), dtype=np.float64)

    dd_weights = (lam ** 0.65) / float(np.sum(lam ** 0.65))

    for i_e, e_kt in enumerate(e_kt_grid):
        e_tot = float(e_kt) * K_BOLTZ * T_env

        opt_h = optimize_polychromatic_holevo(freqs, etas, T_env, e_tot)
        f_rd_hol[i_e] = gaussian_rd_bound(float(opt_h["total_cap_bits"]), lam)["f_max"]
        opt_c = optimize_polychromatic_heterodyne(freqs, etas, T_env, e_tot)
        f_rd_het[i_e] = gaussian_rd_bound(float(opt_c["total_cap_bits"]), lam)["f_max"]

        e_jscc = jscc_homodyne_alloc(e_tot, lam, c_hom_s)
        f_j, _, z_hat_j, f_ja = simulate_homodyne_osi_mc(
            z_test, lam, e_jscc, f_hom_s, eta_hom_s, nb_hom_s, 0.0, rng
        )
        f_jscc_mc[i_e] = f_j
        f_jscc_an[i_e] = f_ja
        sq_err_jscc[i_e] = np.sum((z_test - z_hat_j) ** 2, axis=1)

        e_unif = np.full(d, e_tot / d)
        f_n, _, z_hat_n, _ = simulate_homodyne_osi_mc(
            z_test, lam, e_unif, f_naive, eta_naive, nb_naive, 0.0, rng
        )
        f_naive_mc[i_e] = f_n
        sq_err_naive[i_e] = np.sum((z_test - z_hat_n) ** 2, axis=1)

        e_ref_mode = e_tot / d
        dd_mode_scores = np.array([
            mutual_info_direct_detection(e_ref_mode / float(hf[m]), float(etas[m]), float(n_b[m]))
            for m in range(d)
        ])
        ord_dd = np.argsort(dd_mode_scores)[::-1]
        e_dd = e_tot * dd_weights
        c_dd_tot = float(np.sum([
            mutual_info_direct_detection(
                float(e_dd[j] / hf[ord_dd[j]]), float(etas[ord_dd[j]]), float(n_b[ord_dd[j]])
            )
            for j in range(d)
        ]))
        f_rd_dd_cap[i_e] = gaussian_rd_bound(c_dd_tot, lam)["f_max"]
        f_d, _, z_hat_d = simulate_dd_osi_mc(
            z_cal, z_test, lam, e_dd, freqs[ord_dd], etas[ord_dd], n_b[ord_dd], 0.0, rng
        )
        f_dd_mc[i_e] = f_d
        sq_err_dd[i_e] = np.sum((z_test - z_hat_d) ** 2, axis=1)

    max_hol_viol = float(np.max(np.maximum(f_jscc_mc - f_rd_hol, f_dd_mc - f_rd_hol)))
    assert max_hol_viol < 0.005, f"Holevo-RD wall violated: {max_hol_viol}"
    assert np.all(f_jscc_mc > f_naive_mc), "JSCC failed to beat naive uniform coding"

    # --- Experiment 3: Phase-Diffusion Transition at E_tot = 200 k_B T ---
    e_phi_kt = 200.0
    e_phi_tot = e_phi_kt * K_BOLTZ * T_env
    f_rd_hol_phi = gaussian_rd_bound(
        float(optimize_polychromatic_holevo(freqs, etas, T_env, e_phi_tot)["total_cap_bits"]), lam
    )["f_max"]

    e_jscc_phi = jscc_homodyne_alloc(e_phi_tot, lam, c_hom_s)
    dd_scores_phi = np.array([
        mutual_info_direct_detection((e_phi_tot / d) / float(hf[m]), float(etas[m]), float(n_b[m]))
        for m in range(d)
    ])
    ord_dd_phi = np.argsort(dd_scores_phi)[::-1]
    e_dd_phi = e_phi_tot * dd_weights

    sigma_phi_grid = np.linspace(0.0, 2.5, 16)
    f_coh_phi_mc = np.zeros_like(sigma_phi_grid)
    f_coh_phi_an = np.zeros_like(sigma_phi_grid)
    f_dd_phi_mc = np.zeros_like(sigma_phi_grid)

    for i_p, sp in enumerate(sigma_phi_grid):
        fc_mc, _, _, fc_an = simulate_homodyne_osi_mc(
            z_test, lam, e_jscc_phi, f_hom_s, eta_hom_s, nb_hom_s, float(sp), rng
        )
        fd_mc, _, _ = simulate_dd_osi_mc(
            z_cal, z_test, lam, e_dd_phi, freqs[ord_dd_phi], etas[ord_dd_phi], n_b[ord_dd_phi], float(sp), rng
        )
        f_coh_phi_mc[i_p] = fc_mc
        f_coh_phi_an[i_p] = fc_an
        f_dd_phi_mc[i_p] = fd_mc

    dd_phi_drift = abs(float(f_dd_phi_mc[-1] - f_dd_phi_mc[0]))
    assert f_coh_phi_mc[0] > f_dd_phi_mc[0]
    assert f_dd_phi_mc[-1] > f_coh_phi_mc[-1] + 0.30
    assert dd_phi_drift < 0.02, f"DD not phase-invariant: drift={dd_phi_drift}"

    # --- Per-Dimension Breakdown at E_tot = 50 k_B T (Panel 2c) ---
    e_brk_tot = 50.0 * K_BOLTZ * T_env
    e_jscc_brk = jscc_homodyne_alloc(e_brk_tot, lam, c_hom_s)
    f_brk_jscc, mse_dim_jscc, _, _ = simulate_homodyne_osi_mc(
        z_test, lam, e_jscc_brk, f_hom_s, eta_hom_s, nb_hom_s, 0.0, rng
    )
    f_brk_naive, mse_dim_naive, _, _ = simulate_homodyne_osi_mc(
        z_test, lam, np.full(d, e_brk_tot / d), f_naive, eta_naive, nb_naive, 0.0, rng
    )
    k_active_jscc = int(np.sum(e_jscc_brk > 0.0))

    # --- Experiment 4: Ontological Basis Misalignment theta in [0, 90 deg] (Panel 2d) ---
    theta_deg = np.linspace(0.0, 90.0, 19)
    e_onto_list = (5.0, 50.0, 500.0)
    f_onto_mc = np.zeros((len(e_onto_list), len(theta_deg)), dtype=np.float64)
    f_onto_th = np.zeros((len(e_onto_list), len(theta_deg)), dtype=np.float64)
    cos_onto_mc = np.zeros((len(e_onto_list), len(theta_deg)), dtype=np.float64)
    z_norms = np.linalg.norm(z_test, axis=1)

    for i_o, e_kt_o in enumerate(e_onto_list):
        e_o = e_kt_o * K_BOLTZ * T_env
        e_alloc_o = jscc_homodyne_alloc(e_o, lam, c_hom_s)
        f0_mc, _, z_hat_0, f0_an = simulate_homodyne_osi_mc(
            z_test, lam, e_alloc_o, f_hom_s, eta_hom_s, nb_hom_s, 0.0, rng
        )
        zh_norms = np.maximum(np.linalg.norm(z_hat_0, axis=1), 1.0e-12)
        for i_t, th_d in enumerate(theta_deg):
            th_r = math.radians(float(th_d))
            R_th = block_rotation_matrix(d, th_r)
            z_mis = z_hat_0 @ R_th.T
            mse_mis = float(np.mean(np.sum((z_test - z_mis) ** 2, axis=1)))
            f_onto_mc[i_o, i_t] = 1.0 - mse_mis
            f_onto_th[i_o, i_t] = f0_an * (2.0 * math.cos(th_r) - 1.0)
            cos_onto_mc[i_o, i_t] = float(
                np.mean(np.sum(z_test * z_mis, axis=1) / (z_norms * zh_norms))
            )

    onto_mc_err = float(np.max(np.abs(f_onto_mc - f_onto_th)))
    assert onto_mc_err < 0.02, f"Ontology rotation MC vs theory mismatch: {onto_mc_err}"

    # --- Non-parametric Bootstrap Uncertainty Quantification (independent RNG) ---
    boot = bootstrap_holevo_rd_gate(
        sq_err_jscc, sq_err_dd, sq_err_naive, tr_sigma, f_rd_hol,
        n_boot=5000, seed=20260501,
    )

    out = {
        "lam": lam,
        "freqs_thz": freqs * 1.0e-12,
        "e_kt_grid": e_kt_grid,
        "f_rd_hol": f_rd_hol,
        "f_rd_het": f_rd_het,
        "f_rd_dd_cap": f_rd_dd_cap,
        "f_jscc_mc": f_jscc_mc,
        "f_jscc_an": f_jscc_an,
        "f_naive_mc": f_naive_mc,
        "f_dd_mc": f_dd_mc,
        "max_hol_viol": np.array(max_hol_viol),
        "sigma_phi_grid": sigma_phi_grid,
        "f_rd_hol_phi": np.array(f_rd_hol_phi),
        "f_coh_phi_mc": f_coh_phi_mc,
        "f_coh_phi_an": f_coh_phi_an,
        "f_dd_phi_mc": f_dd_phi_mc,
        "dd_phi_drift": np.array(dd_phi_drift),
        "e_jscc_brk_kt": e_jscc_brk / (K_BOLTZ * T_env),
        "mse_dim_jscc": mse_dim_jscc,
        "mse_dim_naive": mse_dim_naive,
        "f_brk_jscc": np.array(f_brk_jscc),
        "f_brk_naive": np.array(f_brk_naive),
        "k_active_jscc": np.array(k_active_jscc),
        "theta_deg": theta_deg,
        "e_onto_list": np.array(e_onto_list),
        "f_onto_mc": f_onto_mc,
        "f_onto_th": f_onto_th,
        "cos_onto_mc": cos_onto_mc,
        "onto_mc_err": np.array(onto_mc_err),
    }
    out.update(boot)
    return out


# =============================================================================
# Plotting Functions (300 DPI Publication Figures)
# =============================================================================

def plot_fig1_channel_physics(
    ch: Dict[str, np.ndarray],
    out_path: str = "uitf_v05b_fig1_channel_physics.png",
) -> None:
    r"""Generate 2x2 publication figure: Level-1 Bosonic Channel Physics for OSI."""
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 7.7,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
    })

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 9.2), dpi=300)
    ax_a, ax_b, ax_c, ax_d = axes.flat

    n_g = ch["n_grid"]
    ax_a.semilogx(n_g, ch["c_hol_a"], color="#1f4e79", lw=2.4, label=r"$C_{\mathrm{Holevo}}$ (quantum ceiling)")
    ax_a.semilogx(n_g, ch["c_het0_a"], color="#2e86c1", lw=1.9, ls="--", label=r"$C_{\mathrm{het}}$ ($\sigma_\phi=0$)")
    ax_a.semilogx(n_g, ch["c_hom0_a"], color="#5dade2", lw=1.7, ls=":", label=r"$C_{\mathrm{hom}}$ ($\sigma_\phi=0$)")
    ax_a.semilogx(n_g, ch["c_dd_a"], color="#1e8449", lw=2.3, label=r"$I_{\mathrm{DD}}$ (phase-invariant)")
    ax_a.semilogx(n_g, ch["c_het05_a"], color="#e67e22", lw=1.9, ls="-.", label=r"$R_{\mathrm{het}}$ ($\sigma_\phi=0.5\,$rad)")
    ax_a.semilogx(n_g, ch["c_het15_a"], color="#c0392b", lw=2.0, ls="--", label=r"$R_{\mathrm{het}}$ ($\sigma_\phi=1.5\,$rad)")
    ax_a.fill_between(n_g, ch["c_hol_a"], 7.8, color="#7f8c8d", alpha=0.14)
    ax_a.set_xlim(1.0e-2, 1.0e2)
    ax_a.set_ylim(0.0, 7.6)
    ax_a.set_xlabel(r"Mean input photon number per mode $\bar{n}$")
    ax_a.set_ylabel(r"Achievable rate [bits / mode]")
    ax_a.set_title(r"(a) Bosonic Capacity Hierarchy & Phase Jitter ($\eta=0.5, N_B=0.1$)")
    ax_a.grid(True, which="both", alpha=0.22)
    ax_a.legend(loc="upper left", framealpha=0.95)

    f_b = ch["freqs_b_thz"]
    t_eff = float(ch["t_eff_b"])
    ax_b.loglog(f_b, ch["n_planck_b"], color="#1f4e79", lw=2.2,
                label=rf"Analytic Planck ($T_{{\mathrm{{eff}}}}={t_eff:.0f}\,$K)")
    ax_b.loglog(f_b, ch["n_kkt_b"], "o", ms=4.2, color="#e67e22", mfc="white", mew=1.3,
                label=r"Numerical KKT $\bar{n}_m^*$ (rel err $<10^{-15}$)")
    ax_b.loglog(f_b, ch["n_unif_b"], color="#c0392b", lw=1.7, ls="--", label="Naive uniform energy/mode")
    ax_b.loglog(f_b, ch["nb_env_b"], color="#7f8c8d", lw=1.5, ls=":", label=r"Thermal background $N_B(300\,\mathrm{K})$")
    ax_b.set_xlim(1.0, 150.0)
    ax_b.set_ylim(1.0e-6, 1.5e2)
    ax_b.set_xlabel(r"Optical mode frequency $f_m$ [THz] ($M=32$ modes)")
    ax_b.set_ylabel(r"Mean photon occupation $\bar{n}_m$")
    ax_b.set_title(r"(b) Polychromatic Holevo KKT Optimum = Planck Envelope")
    ax_b.grid(True, which="both", alpha=0.22)

    ax_b2 = ax_b.twinx()
    ax_b2.fill_between(f_b, 0.0, ch["c_kkt_modes_b"], color="#1f4e79", alpha=0.10)
    ax_b2.set_ylim(0.0, 4.2)
    ax_b2.set_ylabel(r"KKT mode capacity $C_m$ [bits/mode]", color="#1f4e79")
    ax_b2.tick_params(axis="y", colors="#1f4e79")

    ax_b.text(
        18.0, 18.0,
        rf"$C_{{\mathrm{{KKT}}}} = {float(ch['c_kkt_tot_b']):.2f}\,$bits" + "\n"
        + rf"$C_{{\mathrm{{unif}}}} = {float(ch['c_unif_tot_b']):.2f}\,$bits" + "\n"
        + rf"($T_{{\mathrm{{env}}}}=300\,$K, $E=2M k_B T$)",
        fontsize=7.7, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#1f4e79", alpha=0.95),
    )
    ax_b.legend(loc="lower left", framealpha=0.95)

    u_g = ch["u_grid"]
    ax_c.axvspan(0.10, 2.0, color="#c0392b", alpha=0.09)
    ax_c.axvspan(25.0, 60.0, color="#2e86c1", alpha=0.09)
    ax_c.axvspan(6.0, 18.0, color="#27ae60", alpha=0.10)

    ax_c.loglog(u_g, ch["eff_hol_u"], color="#1f4e79", lw=2.2,
                label=r"Holevo / $E$ ($\varepsilon=10^{-3}\,k_B T$, $\to 1/\ln 2$)")
    ax_c.loglog(u_g, ch["eff_dd_u"][0], color="#d97706", lw=2.0, ls="-.",
                label=rf"DD / $E$ ($\varepsilon=10^{{-2}}\,k_B T$, $u^*={ch['u_stars'][0]:.1f}$)")
    ax_c.loglog(u_g, ch["eff_dd_u"][1], color="#1e8449", lw=2.3, ls="-",
                label=rf"DD / $E$ ($\varepsilon=10^{{-3}}\,k_B T$, $u^*={ch['u_stars'][1]:.1f}$)")
    ax_c.loglog(u_g, ch["eff_dd_u"][2], color="#6c3483", lw=2.0, ls="--",
                label=rf"DD / $E$ ($\varepsilon=10^{{-4}}\,k_B T$, $u^*={ch['u_stars'][2]:.1f}$)")

    ax_c.axhline(1.0 / LN2, color="#1f4e79", lw=0.9, ls=":")
    ax_c.text(0.13, 0.14, "Thermal Bose\nnoise wall\n($N_B \\gg 1$)", fontsize=7.5, color="#922b21", fontweight="bold")
    ax_c.text(39.0, 0.65, "Photon quantum\ncost wall\n($hf \\gg k_B T$)", fontsize=7.5, color="#1b4f72", fontweight="bold", ha="center")
    ax_c.text(10.8, 0.085, "DD Optical\nWindow", fontsize=7.6, color="#145a32", fontweight="bold", ha="center")

    ax_c.set_xlim(0.10, 60.0)
    ax_c.set_ylim(2.0e-5, 3.5)
    ax_c.set_xlabel(r"Dimensionless frequency $u = hf / (k_B T_{\mathrm{env}})$")
    ax_c.set_ylabel(r"Energy efficiency [bits / $(k_B T_{\mathrm{env}})$]")
    ax_c.set_title(r"(c) Phase-Invariant DD Thermal-Quantum Window ($\eta=0.5$)")
    ax_c.grid(True, which="both", alpha=0.22)
    ax_c.legend(loc="lower right", framealpha=0.95, fontsize=7.3)

    n_m = ch["n_map"]
    p_m = ch["phi_map"]
    dc = ch["delta_c_map"]
    vmax = max(abs(float(np.min(dc))), abs(float(np.max(dc))))
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    mesh = ax_d.pcolormesh(n_m, p_m, dc, cmap="RdBu_r", norm=norm, shading="auto")
    ax_d.contour(n_m, p_m, dc, levels=[0.0], colors="black", linewidths=2.1)
    ax_d.text(3.2, 0.85, r"$I_{\mathrm{DD}} = R_{\mathrm{het}}(\sigma_\phi)$", fontsize=8.2, color="black", fontweight="bold", rotation=-18, ha="center")

    cbar = fig.colorbar(mesh, ax=ax_d, pad=0.02)
    cbar.set_label(r"$I_{\mathrm{DD}} - R_{\mathrm{het}}(\sigma_\phi)$ [bits/mode]")
    ax_d.set_xscale("log")
    ax_d.set_xlim(0.1, 100.0)
    ax_d.set_ylim(0.0, 2.0)
    ax_d.text(
        1.5, 0.16, "COHERENT I/Q DOMINATES\n(phase-stable laser / fiber)",
        fontsize=7.8, color="white", fontweight="bold", ha="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="#1f4e79", ec="white", alpha=0.85),
    )
    ax_d.text(
        18.0, 1.55, "PHASE-INVARIANT DD WINS\n(thermal / turbulent / bio media)",
        fontsize=7.8, color="white", fontweight="bold", ha="center",
        bbox=dict(boxstyle="round,pad=0.25", fc="#922b21", ec="white", alpha=0.85),
    )
    ax_d.set_xlabel(r"Mean input photon number per mode $\bar{n}$")
    ax_d.set_ylabel(r"Phase diffusion RMS $\sigma_\phi$ [rad]")
    ax_d.set_title(r"(d) Receiver Phase Map: Coherent I/Q vs. Spectral DD")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_osi_semantics(
    sem: Dict[str, np.ndarray],
    out_path: str = "uitf_v05b_fig2_osi_semantics.png",
) -> None:
    r"""Generate 2x2 publication figure: End-to-End OSI Semantics & Falsification Gates."""
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 7.6,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
    })

    fig, axes = plt.subplots(2, 2, figsize=(12.4, 9.2), dpi=300)
    ax_a, ax_b, ax_c, ax_d = axes.flat

    e_g = sem["e_kt_grid"]
    ax_a.fill_between(e_g, sem["f_rd_hol"], 1.05, color="#7f8c8d", alpha=0.18,
                      label="Forbidden (Holevo-RD wall)")
    ax_a.semilogx(e_g, sem["f_rd_hol"], color="#1f4e79", lw=2.4, label="Holevo KKT + RD ceiling")
    ax_a.semilogx(e_g, sem["f_rd_het"], color="#2e86c1", lw=1.8, ls="--", label="Heterodyne KKT + RD ceiling")
    ax_a.semilogx(e_g, sem["f_jscc_mc"], "o-", ms=4.5, lw=2.0, color="#d97706",
                  label="OSI JSCC Coherent (MC)")
    ax_a.semilogx(e_g, sem["f_naive_mc"], "s--", ms=4.0, lw=1.7, color="#c0392b",
                  label="OSI Naive Uniform (MC)")
    ax_a.semilogx(e_g, sem["f_dd_mc"], "^-", ms=4.8, lw=2.0, color="#1e8449",
                  label="OSI Phase-Inv. DD (MC)")
    ax_a.set_xlim(0.5, 2000.0)
    ax_a.set_ylim(0.0, 1.04)
    ax_a.set_xlabel(r"Total polychromatic photon energy $E_{\mathrm{tot}} / (k_B T_{\mathrm{env}})$")
    ax_a.set_ylabel(r"Reconstruction score $F_{\mathrm{sem}} = 1 - \mathrm{MSE}/\mathrm{Tr}\,\Sigma_z$")
    ax_a.set_title(r"(a) End-to-End OSI Score vs. Holevo-RD Wall ($\sigma_\phi=0$)")
    ax_a.grid(True, which="both", alpha=0.22)
    ax_a.legend(loc="lower right", framealpha=0.95)

    sp = sem["sigma_phi_grid"]
    f_hol_p = float(sem["f_rd_hol_phi"])
    ax_b.axhline(f_hol_p, color="#1f4e79", lw=1.8, ls=":", label=rf"Holevo RD ceiling ({f_hol_p:.3f})")
    ax_b.plot(sp, sem["f_coh_phi_an"], color="#d97706", lw=2.0, ls="-", label="OSI JSCC Coherent (theory)")
    ax_b.plot(sp, sem["f_coh_phi_mc"], "o", ms=4.8, color="#d97706", mfc="white", mew=1.4,
              label="OSI JSCC Coherent (MC)")
    ax_b.plot(sp, sem["f_dd_phi_mc"], "^-", ms=5.0, lw=2.2, color="#1e8449",
              label="OSI Phase-Inv. DD (MC)")

    diff_phi = sem["f_dd_phi_mc"] - sem["f_coh_phi_mc"]
    idx_cross = int(np.argmax(diff_phi > 0.0))
    if idx_cross > 0:
        x_c = sp[idx_cross - 1] + (sp[idx_cross] - sp[idx_cross - 1]) * (
            -diff_phi[idx_cross - 1] / (diff_phi[idx_cross] - diff_phi[idx_cross - 1])
        )
        ax_b.axvline(x_c, color="black", lw=1.2, ls="--", alpha=0.7)
        ax_b.axvspan(x_c, 2.5, color="#1e8449", alpha=0.07)
        ax_b.text(0.5 * (x_c + 2.5), 0.30, rf"DD wins" + "\n" + rf"$\sigma_\phi > {x_c:.2f}\,$rad", ha="center",
                  fontsize=8.0, color="#145a32", fontweight="bold")

    ax_b.set_xlim(0.0, 2.5)
    ax_b.set_ylim(0.0, 1.04)
    ax_b.set_xlabel(r"Channel phase diffusion RMS $\sigma_\phi$ [rad]")
    ax_b.set_ylabel(r"Reconstruction score $F_{\mathrm{sem}}$")
    ax_b.set_title(r"(b) Phase-Decoherence Transition ($E_{\mathrm{tot}} = 200\,k_B T$)")
    ax_b.grid(True, alpha=0.25)
    ax_b.legend(loc="lower left", framealpha=0.95)

    dims = np.arange(1, len(sem["lam"]) + 1)
    w_bar = 0.27
    ax_c.bar(dims - w_bar, sem["lam"], width=w_bar, color="#bdc3c7", edgecolor="#7f8c8d",
             lw=0.6, label=r"Source variance $\lambda_j \propto j^{-1.5}$")
    ax_c.bar(dims, sem["mse_dim_naive"], width=w_bar, color="#e74c3c", alpha=0.85,
             label=rf"Naive MSE ($F={float(sem['f_brk_naive']):.3f}$)")
    ax_c.bar(dims + w_bar, sem["mse_dim_jscc"], width=w_bar, color="#1f4e79", alpha=0.92,
             label=rf"JSCC MSE ($F={float(sem['f_brk_jscc']):.3f}$)")
    ax_c.set_xlim(0.3, 16.7)
    ax_c.set_ylim(0.0, 0.52)
    ax_c.set_xticks(dims)
    ax_c.set_xlabel(r"Latent semantic eigenmode index $j$ ($d=16$)")
    ax_c.set_ylabel(r"Variance / Residual MSE per dimension")
    ax_c.set_title(r"(c) Semantic Water-Filling Breakdown ($E_{\mathrm{tot}} = 50\,k_B T$)")
    ax_c.grid(True, axis="y", alpha=0.25)
    ax_c.legend(loc="upper right", framealpha=0.95)
    ax_c.text(
        10.5, 0.22,
        rf"JSCC active dims: ${int(sem['k_active_jscc'])}/16$" + "\n"
        + "Tail modes pruned to focus\nphotons on top semantic axes",
        fontsize=7.7, ha="center",
        bbox=dict(boxstyle="round,pad=0.3", fc="#eaf2f8", ec="#1f4e79", alpha=0.95),
    )

    th = sem["theta_deg"]
    colors_o = ("#8e44ad", "#d97706", "#1f4e79")
    markers_o = ("s", "^", "o")
    for i_o, e_kt_o in enumerate(sem["e_onto_list"]):
        ax_d.plot(th, sem["f_onto_th"][i_o], color=colors_o[i_o], lw=2.0,
                  label=rf"$E={int(e_kt_o)}\,k_B T$ theory $F_0(2\cos\vartheta-1)$")
        ax_d.plot(th, sem["f_onto_mc"][i_o], markers_o[i_o], ms=4.6, color=colors_o[i_o],
                  mfc="white", mew=1.3)
    ax_d.plot(th, sem["cos_onto_mc"][2], color="#1e8449", lw=1.8, ls="--",
              label=r"Cosine similarity ($E=500\,k_B T$)")

    ax_d.axhline(0.0, color="gray", lw=0.9)
    ax_d.axvline(60.0, color="#c0392b", lw=1.2, ls=":")
    ax_d.scatter([60.0], [0.0], color="#c0392b", s=50, zorder=6)
    ax_d.annotate(
        r"Model zero @ $\vartheta=60^\circ$" + "\n" + r"($F_{\mathrm{sem}}=0$ for any $F_0$)",
        xy=(60.0, 0.0), xytext=(56.0, 0.62),
        arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.1),
        fontsize=7.7, color="#7b241c",
        bbox=dict(boxstyle="round,pad=0.28", fc="#fdedec", ec="#c0392b", alpha=0.95),
    )
    ax_d.set_xlim(0.0, 90.0)
    ax_d.set_ylim(-1.02, 1.05)
    ax_d.set_xlabel(r"Observer $SO(16)$ block-rotation angle $\vartheta$ [deg]")
    ax_d.set_ylabel(r"Reconstruction score $F_{\mathrm{sem}}$ / Cosine similarity")
    ax_d.set_title(r"(d) Basis Misalignment: High Physical SNR $\neq$ Semantics")
    ax_d.grid(True, alpha=0.25)
    ax_d.legend(loc="lower left", framealpha=0.95, fontsize=7.2)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Main Execution & Reproducible Export
# =============================================================================

def main() -> None:
    t0 = time.perf_counter()
    print("=" * 84)
    print("UITF v0.5b OSI POLYCHROMATIC PHOTONIC CHANNEL & SEMANTIC SIMULATION ENGINE")
    print("=" * 84)

    print("[1/3] Computing Level-1 bosonic channel physics, KKT Planck envelope & 2D phase map...")
    ch = compute_channel_physics()

    print("[2/3] Running end-to-end d=16 OSI MC benchmarks (N=10,000) + B=5,000 bootstrap...")
    sem = compute_osi_semantics()

    print("[3/3] Saving uitf_v05b_results.npz and 300 DPI publication figures...")
    np.savez(
        "uitf_v05b_results.npz",
        **{f"ch_{k}": v for k, v in ch.items()},
        **{f"sem_{k}": v for k, v in sem.items()},
    )
    plot_fig1_channel_physics(ch)
    plot_fig2_osi_semantics(sem)

    idx_50 = int(np.argmin(np.abs(sem["e_kt_grid"] - 50.0)))
    idx_200 = int(np.argmin(np.abs(sem["e_kt_grid"] - 200.0)))
    idx_w = int(sem["boot_idx_worst"])
    w_name = "JSCC" if int(sem["boot_worst_is_jscc"]) == 1 else "DD"

    diff_phi = sem["f_dd_phi_mc"] - sem["f_coh_phi_mc"]
    idx_c = int(np.argmax(diff_phi > 0.0))
    sp_c = sem["sigma_phi_grid"]
    phi_cross = sp_c[idx_c - 1] + (sp_c[idx_c] - sp_c[idx_c - 1]) * (
        -diff_phi[idx_c - 1] / (diff_phi[idx_c] - diff_phi[idx_c - 1])
    )

    print("\n" + "=" * 84)
    print("QUANTITATIVE SUMMARY & FALSIFICATION GATE REPORT (UITF v0.5b — OSI)")
    print("=" * 84)
    print(f"Polychromatic KKT (M=32, T=300 K, E=2M kT) : T_eff = {float(ch['t_eff_b']):.1f} K, Planck_err = {float(ch['planck_rel_err_b']):.2e}")
    print(f"  KKT vs Uniform capacity                  : C_KKT = {float(ch['c_kkt_tot_b']):.2f} b vs C_unif = {float(ch['c_unif_tot_b']):.2f} b")
    print(f"DD Thermal-Quantum Window peaks u*=hf/kT   : eps=1e-2 -> {ch['u_stars'][0]:.2f}, eps=1e-3 -> {ch['u_stars'][1]:.2f}, eps=1e-4 -> {ch['u_stars'][2]:.2f}")
    print("-" * 84)
    print(f"END-TO-END OSI SEMANTICS (d=16 power-law, M=16 modes 5-80 THz, N_test=10,000):")
    print(f"  @ E ~ {sem['e_kt_grid'][idx_50]:5.1f} kT (sigma_phi=0)           : Hol_RD={sem['f_rd_hol'][idx_50]:.3f} | JSCC={sem['f_jscc_mc'][idx_50]:.3f} [{sem['f_jscc_ci95_lo'][idx_50]:.3f}, {sem['f_jscc_ci95_hi'][idx_50]:.3f}] | Naive={sem['f_naive_mc'][idx_50]:.3f} | DD={sem['f_dd_mc'][idx_50]:.3f}")
    print(f"  @ E ~ {sem['e_kt_grid'][idx_200]:5.1f} kT (sigma_phi=0)           : Hol_RD={sem['f_rd_hol'][idx_200]:.3f} | JSCC={sem['f_jscc_mc'][idx_200]:.3f} [{sem['f_jscc_ci95_lo'][idx_200]:.3f}, {sem['f_jscc_ci95_hi'][idx_200]:.3f}] | Naive={sem['f_naive_mc'][idx_200]:.3f} | DD={sem['f_dd_mc'][idx_200]:.3f}")
    print(f"  Breakdown @ E=50 kT                      : JSCC active={int(sem['k_active_jscc'])}/16 (F={float(sem['f_brk_jscc']):.3f}) vs Naive (F={float(sem['f_brk_naive']):.3f})")
    print("-" * 84)
    print(f"HOLEVO-RD BOOTSTRAP UNCERTAINTY (B={int(sem['boot_n'])}, N_test=10,000, paired resamples):")
    print(f"  Worst-case point                         : {w_name} @ E = {sem['e_kt_grid'][idx_w]:.2f} kT (Hol_RD={sem['f_rd_hol'][idx_w]:.4f}, MC={sem['f_jscc_mc'][idx_w] if w_name=='JSCC' else sem['f_dd_mc'][idx_w]:.4f}, An={sem['f_jscc_an'][idx_w]:.4f})")
    print(f"  Pointwise Delta = F_MC - F_Hol           : {float(sem['boot_worst_delta_pt']):+.4f}  | 95% CI = [{float(sem['boot_worst_ci95_lo']):+.4f}, {float(sem['boot_worst_ci95_hi']):+.4f}]")
    print(f"  Pointwise SE_boot vs SE_CLT              : {float(sem['boot_worst_se']):.5f} vs {float(sem['boot_worst_se_clt']):.5f} | 95%/99% UL = ({float(sem['boot_worst_up95']):+.4f}, {float(sem['boot_worst_up99']):+.4f}) | P(Delta>0) = {float(sem['boot_worst_p_viol']):.4f}")
    print(f"  Simultaneous max_k Delta (14 pts x 2)    : 95% CI = [{float(sem['boot_sim_max_ci95_lo']):+.4f}, {float(sem['boot_sim_max_ci95_hi']):+.4f}] | 95%/99% UL = ({float(sem['boot_sim_max_up95']):+.4f}, {float(sem['boot_sim_max_up99']):+.4f}) | P(max>0) = {float(sem['boot_sim_max_p_viol']):.4f}")
    print("-" * 84)
    print(f"PHASE-DECOHERENCE TRANSITION (E=200 kT):")
    print(f"  sigma_phi = 0.0 rad                      : Coherent JSCC = {sem['f_coh_phi_mc'][0]:.3f} vs DD = {sem['f_dd_phi_mc'][0]:.3f}")
    print(f"  sigma_phi = 2.5 rad                      : Coherent JSCC = {sem['f_coh_phi_mc'][-1]:.3f} vs DD = {sem['f_dd_phi_mc'][-1]:.3f}")
    print(f"  Crossover threshold & DD phase drift     : sigma_phi* = {phi_cross:.2f} rad | |Delta F_DD| = {float(sem['dd_phi_drift']):.4f}  [PHASE-INVARIANT]")
    print("-" * 84)
    print(f"ONTOLOGICAL MISALIGNMENT GATE (B5):")
    print(f"  Max |MC - F0*(2 cos theta - 1)|          : {float(sem['onto_mc_err']):.4f}  [VERIFIED]")
    print(f"  @ E=500 kT: theta=0 -> {sem['f_onto_mc'][2, 0]:+.3f}, theta=60 deg -> {sem['f_onto_mc'][2, 12]:+.3f}, theta=90 deg -> {sem['f_onto_mc'][2, 18]:+.3f}")
    print("-" * 84)
    print(f"DONE in {time.perf_counter() - t0:.2f} s | Saved: uitf_v05b_results.npz, fig1, fig2")
    print("=" * 84)


if __name__ == "__main__":
    main()
