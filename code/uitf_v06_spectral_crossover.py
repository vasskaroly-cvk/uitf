from __future__ import annotations

"""UITF v0.6 / Phase 2c: Coupling-accessible spectral gap, unbiased perturbative
exponent audit, and dense 40-seed crossover statistics.

Place beside uitf_v06_core.py and run:
    python uitf_v06_spectral_crossover.py --outdir .
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy
from scipy import linalg, optimize, stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import uitf_v06_core as core


# =============================================================================
# 0. Low-level algebra & statistical helpers
# =============================================================================

_ID2 = np.eye(2, dtype=np.complex128)
_SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_SY = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
_SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)


def _kron_list(ops: Sequence[np.ndarray]) -> np.ndarray:
    r"""Kronecker product of a sequence of 2x2 matrices."""
    out = ops[0]
    for op in ops[1:]:
        out = np.kron(out, op)
    return out


def _embed_1q(op: np.ndarray, site: int, n_tot: int) -> np.ndarray:
    r"""Embed single-qubit operator at site in 0..n_tot-1."""
    ops = [_ID2] * n_tot
    ops[site] = op
    return _kron_list(ops)


def build_dicke_basis_env(n_env: int) -> np.ndarray:
    r"""Orthonormal (N+1) x 2^N basis of the symmetric S=N/2 Dicke subspace on E."""
    dim_e = 2 ** n_env
    counts = np.array([bin(x).count("1") for x in range(dim_e)], dtype=np.int64)
    basis = np.zeros((n_env + 1, dim_e), dtype=np.complex128)
    for k in range(n_env + 1):
        idx = np.where(counts == k)[0]
        basis[k, idx] = 1.0 / math.sqrt(float(idx.size))
    return basis


def build_total_spin_casimir_env(n_env: int) -> np.ndarray:
    r"""Total bath spin Casimir S_E^2 = S_x^2 + S_y^2 + S_z^2 on H_E."""
    dim_e = 2 ** n_env
    sx = np.zeros((dim_e, dim_e), dtype=np.complex128)
    sy = np.zeros((dim_e, dim_e), dtype=np.complex128)
    sz = np.zeros((dim_e, dim_e), dtype=np.complex128)
    for q in range(n_env):
        sx += 0.5 * _embed_1q(_SX, q, n_env)
        sy += 0.5 * _embed_1q(_SY, q, n_env)
        sz += 0.5 * _embed_1q(_SZ, q, n_env)
    return sx @ sx + sy @ sy + sz @ sz


def build_bath_coupling_op_env(n_env: int) -> np.ndarray:
    r"""Build B_E = sum_k g_k sigma_x^(E_k) on H_E such that H_broad = sigma_z^(S) x B_E."""
    dim_e = 2 ** n_env
    b_e = np.zeros((dim_e, dim_e), dtype=np.complex128)
    for k, g_k in enumerate(core.INHOM_COUPLINGS[:n_env]):
        b_e += float(g_k) * _embed_1q(_SX, k, n_env)
    return b_e


def dicke_subspace_weight(psi_se: np.ndarray, dicke_basis: np.ndarray) -> float:
    r"""Compute w_sym = <psi | (I_S x P_sym) | psi>."""
    dim_e = dicke_basis.shape[1]
    psi_mat = np.asarray(psi_se, dtype=np.complex128).reshape(2, dim_e)
    proj = psi_mat @ dicke_basis.conj().T
    return float(np.sum(np.abs(proj) ** 2))


def analyze_bath_spectral_gap(
    n_env: int,
    seed: int,
    dicke_basis: Optional[np.ndarray] = None,
    b_e: Optional[np.ndarray] = None,
    s2_e: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    r"""Compute Delta_sym^(all), coupling-accessible Delta_sym^(acc), and perturbative Gamma_pert."""
    dim_e = 2 ** n_env
    if dicke_basis is None:
        dicke_basis = build_dicke_basis_env(n_env)
    if b_e is None:
        b_e = build_bath_coupling_op_env(n_env)
    if s2_e is None:
        s2_e = build_total_spin_casimir_env(n_env)

    h_ee = core.build_h_ee(n_env, seed=seed)
    h_e = np.asarray(h_ee[:dim_e, :dim_e], dtype=np.complex128)
    evals, evecs = linalg.eigh(h_e)

    # Projection weight of each H_E eigenstate onto the S=N/2 symmetric Dicke sector.
    p_sym_state = np.sum(np.abs(dicke_basis @ evecs) ** 2, axis=0)
    sym_mask = p_sym_state > 0.5
    non_sym_mask = ~sym_mask

    e_sym = float(np.mean(evals[sym_mask]))
    sym_spread = float(np.ptp(evals[sym_mask]))
    gaps = np.abs(evals - e_sym)

    # Coupling matrix elements c_a = || D B_E |v_a> ||_2 from the Dicke sector.
    db_e = dicke_basis @ b_e @ evecs
    c_a = np.linalg.norm(db_e, axis=0)
    c_a0 = np.abs(db_e[0, :])

    acc_mask = non_sym_mask & (c_a > 1.0e-10)
    delta_all = float(np.min(gaps[non_sym_mask]))
    delta_acc = float(np.min(gaps[acc_mask]))

    # Perturbative leakage sums: sum_{a in acc} c_a^2 / (E_a - E_sym)^2.
    gamma_pert = float(np.sum((c_a[acc_mask] ** 2) / (gaps[acc_mask] ** 2)))
    gamma_0 = float(np.sum((c_a0[acc_mask] ** 2) / (gaps[acc_mask] ** 2)))

    s2_vals = np.real(np.diag(evecs.conj().T @ s2_e @ evecs))
    return {
        "e_sym": e_sym,
        "sym_spread": sym_spread,
        "n_sym": int(np.count_nonzero(sym_mask)),
        "n_acc": int(np.count_nonzero(acc_mask)),
        "delta_all": delta_all,
        "delta_acc": delta_acc,
        "gamma_pert": gamma_pert,
        "gamma_0": gamma_0,
        "acc_s2_vals": s2_vals[acc_mask],
        "non_sym_gaps": gaps[non_sym_mask],
        "acc_gaps": gaps[acc_mask],
        "acc_couplings": c_a[acc_mask],
    }


def _fit_power_law_window(x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    r"""Fit log10(y) = slope * log10(x) + intercept; return slope, R^2, RMS and max log-residual."""
    xx = np.asarray(x, dtype=np.float64)
    yy = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(xx) & np.isfinite(yy) & (xx > 0.0) & (yy > 1.0e-16)
    n_pts = int(np.count_nonzero(mask))
    if n_pts < 3:
        return {"n_pts": float(n_pts), "slope": float("nan"), "r2": float("nan"), "rms_log10": float("nan"), "max_log10": float("nan")}
    lx = np.log10(xx[mask])
    ly = np.log10(yy[mask])
    slope, intercept = np.polyfit(lx, ly, 1)
    pred = slope * lx + intercept
    res = ly - pred
    ss_res = float(np.sum(res ** 2))
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1.0e-18 else float("nan")
    rms = float(np.sqrt(np.mean(res ** 2)))
    max_abs = float(np.max(np.abs(res)))
    return {
        "n_pts": float(n_pts),
        "slope": float(slope),
        "r2": float(r2),
        "rms_log10": rms,
        "max_log10": max_abs,
    }


def _bootstrap_mean_ci(
    values: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = 5000,
    alpha: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Bootstrap mean and percentile CI along axis 0."""
    arr = np.asarray(values, dtype=np.float64)
    n_seed = arr.shape[0]
    idx = rng.integers(0, n_seed, size=(int(n_boot), n_seed))
    boot = np.mean(arr[idx], axis=1)
    mean = np.mean(arr, axis=0)
    lo = np.percentile(boot, 100.0 * alpha / 2.0, axis=0)
    hi = np.percentile(boot, 100.0 * (1.0 - alpha / 2.0), axis=0)
    return mean, lo, hi


def _bootstrap_quantile_ci(
    values: np.ndarray,
    q: float,
    rng: np.random.Generator,
    n_boot: int = 5000,
    alpha: float = 0.05,
) -> Tuple[float, float, float]:
    r"""Bootstrap quantile estimate and 95% CI on finite values."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size < 2:
        return float("nan"), float("nan"), float("nan")
    idx = rng.integers(0, arr.size, size=(int(n_boot), arr.size))
    boot_q = np.quantile(arr[idx], q, axis=1)
    est = float(np.quantile(arr, q))
    lo = float(np.percentile(boot_q, 100.0 * alpha / 2.0))
    hi = float(np.percentile(boot_q, 100.0 * (1.0 - alpha / 2.0)))
    return est, lo, hi


def _logistic_fn(x: np.ndarray, x0: float, width: float, pmax: float) -> np.ndarray:
    r"""Three-parameter logistic crossover function."""
    z = np.clip((x - x0) / np.maximum(width, 1.0e-6), -60.0, 60.0)
    return pmax / (1.0 + np.exp(-z))


def fit_logistic_crossover(lambdas: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    r"""Fit P(R=N | lambda) with a logistic crossover model."""
    x = np.asarray(lambdas, dtype=np.float64)
    y = np.asarray(probs, dtype=np.float64)
    p0 = [2.5, 0.5, min(1.0, max(0.55, float(np.max(y))))]
    try:
        popt, _ = optimize.curve_fit(
            _logistic_fn,
            x,
            y,
            p0=p0,
            bounds=([0.0, 0.02, 0.5], [10.0, 5.0, 1.0]),
            maxfev=5000,
        )
        pred = _logistic_fn(x, float(popt[0]), float(popt[1]), float(popt[2]))
        ss_res = float(np.sum((y - pred) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1.0e-18 else float("nan")
        rms = float(np.sqrt(np.mean((y - pred) ** 2)))
        # Half-probability location lambda_50 where P = 0.5 (if pmax > 0.5).
        pmax = float(popt[2])
        if pmax > 0.5:
            lam50 = float(popt[0] - popt[1] * math.log(pmax / 0.5 - 1.0))
        else:
            lam50 = float("nan")
        return {
            "x0": float(popt[0]),
            "width": float(popt[1]),
            "fwhm_iqr_equiv": float(2.0 * math.log(3.0) * popt[1]),
            "pmax": pmax,
            "lam50": lam50,
            "r2": r2,
            "rms": rms,
        }
    except Exception:
        return {"x0": float("nan"), "width": float("nan"), "fwhm_iqr_equiv": float("nan"), "pmax": float("nan"), "lam50": float("nan"), "r2": float("nan"), "rms": float("nan")}


# =============================================================================
# 1. Unit tests for spectral gap & selection rules
# =============================================================================


def run_unit_tests(seed: int = 20261130) -> Dict[str, Tuple[bool, str]]:
    r"""Verify H_E block structure, Dicke degeneracy, and Delta_S = 1 selection rule."""
    tests: Dict[str, Tuple[bool, str]] = {}
    for n_env in (5, 6):
        dim_e = 2 ** n_env
        h_ee = core.build_h_ee(n_env, seed=seed)
        h_e = h_ee[:dim_e, :dim_e]
        block_err = float(linalg.norm(h_ee - np.kron(_ID2, h_e)))

        h_broad = core.build_h_broadcasting(n_env, inhomogeneous=True)
        b_e = build_bath_coupling_op_env(n_env)
        broad_err = float(linalg.norm(h_broad - np.kron(_SZ, b_e)))

        gap_info = analyze_bath_spectral_gap(n_env, seed=seed, b_e=b_e)
        s_target = (0.5 * n_env - 1.0) * (0.5 * n_env)
        s2_err = float(np.max(np.abs(gap_info["acc_s2_vals"] - s_target)))

        tests["T_block_and_selection_N{}".format(n_env)] = (
            block_err < 1.0e-13
            and broad_err < 1.0e-13
            and gap_info["n_sym"] == n_env + 1
            and gap_info["sym_spread"] < 1.0e-12
            and s2_err < 1.0e-11
            and gap_info["delta_acc"] >= gap_info["delta_all"] - 1.0e-12,
            "n_sym={}, sym_spread={:.2e}, acc_S2_err={:.2e}, Delta_all={:.4f}, Delta_acc={:.4f}".format(
                gap_info["n_sym"], gap_info["sym_spread"], s2_err, gap_info["delta_all"], gap_info["delta_acc"]
            ),
        )
    return tests


# =============================================================================
# 2. Part B: Unbiased perturbative exponent audit (lambda >= 5)
# =============================================================================


def run_exponent_audit(
    n_env: int = 5,
    base_seed: int = 20261130,
    n_avg_seeds: int = 12,
) -> Dict[str, Any]:
    r"""Audit leakage (1 - w_sym) and infid_gbar on dense lambda in [5, 32] across multiple windows."""
    lambdas = np.linspace(5.0, 32.0, 55, dtype=np.float64)
    tau_grid = np.linspace(0.60, 1.00, 9, dtype=np.float64)
    idx_tau08 = int(np.argmin(np.abs(tau_grid - 0.80)))

    psi0 = core.build_product_initial_state(n_env)
    dicke = build_dicke_basis_env(n_env)
    h_inhom = core.build_h_broadcasting(n_env, inhomogeneous=True)
    g_bar = float(np.mean(core.INHOM_COUPLINGS[:n_env]))
    pw_gbar = core.PageWoottersUniverse(g_bar * core.build_h_broadcasting(n_env, inhomogeneous=False), psi0)
    psi_gbar_grid = [pw_gbar.conditioned_state(float(t)) for t in tau_grid]

    seeds = np.asarray([base_seed] + [base_seed + 10000 + k for k in range(n_avg_seeds)], dtype=np.int64)
    leak_all = np.zeros((seeds.size, lambdas.size, tau_grid.size), dtype=np.float64)
    infid_all = np.zeros_like(leak_all)

    for iseed, s_val in enumerate(seeds):
        h_ee = core.build_h_ee(n_env, seed=int(s_val))
        for il, lam in enumerate(lambdas):
            pw = core.PageWoottersUniverse(h_inhom + float(lam) * h_ee, psi0)
            for it, tau in enumerate(tau_grid):
                psi = pw.conditioned_state(float(tau))
                leak_all[iseed, il, it] = max(0.0, 1.0 - dicke_subspace_weight(psi, dicke))
                infid_all[iseed, il, it] = max(0.0, 1.0 - abs(complex(np.vdot(psi_gbar_grid[it], psi))) ** 2)

    single_leak_08 = leak_all[0, :, idx_tau08]
    single_leak_tavg = np.mean(leak_all[0, :, :], axis=1)
    ens_leak_08 = np.mean(leak_all[1:, :, idx_tau08], axis=0)
    ens_leak_tavg = np.mean(leak_all[1:, :, :], axis=(0, 2))
    ens_med_tavg = np.median(np.mean(leak_all[1:, :, :], axis=2), axis=0)
    ens_infid_tavg = np.mean(infid_all[1:, :, :], axis=(0, 2))

    windows: Tuple[Tuple[float, float], ...] = (
        (5.0, 8.0),
        (5.0, 10.0),
        (5.0, 16.0),
        (8.0, 16.0),
        (10.0, 24.0),
        (16.0, 32.0),
        (5.0, 32.0),
    )

    series_map = {
        "single_tau08": single_leak_08,
        "single_tavg": single_leak_tavg,
        "ens12_tau08": ens_leak_08,
        "ens12_tavg": ens_leak_tavg,
        "ens12_med_tavg": ens_med_tavg,
        "ens12_infid_tavg": ens_infid_tavg,
    }
    fit_table: Dict[str, Dict[str, Dict[str, float]]] = {}
    for sname, yvals in series_map.items():
        fit_table[sname] = {}
        for lo, hi in windows:
            wmask = (lambdas >= lo - 1.0e-12) & (lambdas <= hi + 1.0e-12)
            key = "{:.0f}_{:.0f}".format(lo, hi)
            fit_table[sname][key] = _fit_power_law_window(lambdas[wmask], yvals[wmask])

    return {
        "lambdas": lambdas,
        "tau_grid": tau_grid,
        "single_leak_08": single_leak_08,
        "single_leak_tavg": single_leak_tavg,
        "ens_leak_08": ens_leak_08,
        "ens_leak_tavg": ens_leak_tavg,
        "ens_med_tavg": ens_med_tavg,
        "ens_infid_tavg": ens_infid_tavg,
        "windows": windows,
        "fit_table": fit_table,
    }


# =============================================================================
# 3. Parts A + C: 40-seed spectral gaps + dense crossover scan (N=5, 6)
# =============================================================================


def run_spectral_and_crossover(
    n_seeds: int = 40,
    base_seed: int = 20261130,
    delta: float = 0.1,
    n_boot: int = 5000,
    tau_eval: float = 0.8,
) -> Dict[str, Any]:
    r"""Measure Delta_sym^(acc) vs leakage/crossover and dense P(R=N) across 40 seeds for N=5, 6."""
    lambdas_n5 = np.asarray(
        [
            0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25,
            3.5, 3.65, 3.8, 3.95, 4.1, 4.25, 4.4, 4.55, 4.7, 4.85, 5.0,
            5.5, 6.0, 7.0,
        ],
        dtype=np.float64,
    )
    lambdas_n6 = np.asarray(
        [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 3.75, 4.0, 4.25, 4.5, 4.75, 5.0, 5.5, 6.0, 7.0],
        dtype=np.float64,
    )

    rng = np.random.default_rng(base_seed + 88888)
    results: Dict[str, Any] = {"n_seeds": n_seeds, "tau_eval": tau_eval}

    for n_env, lambdas, seed_offset in ((5, lambdas_n5, 10000), (6, lambdas_n6, 30000)):
        tag = "n{}".format(n_env)
        seeds = np.asarray([base_seed + seed_offset + k for k in range(n_seeds)], dtype=np.int64)
        psi0 = core.build_product_initial_state(n_env)
        dicke = build_dicke_basis_env(n_env)
        b_e = build_bath_coupling_op_env(n_env)
        s2_e = build_total_spin_casimir_env(n_env)
        h_inhom = core.build_h_broadcasting(n_env, inhomogeneous=True)

        delta_all = np.zeros(n_seeds, dtype=np.float64)
        delta_acc = np.zeros(n_seeds, dtype=np.float64)
        gamma_pert = np.zeros(n_seeds, dtype=np.float64)
        gamma_0 = np.zeros(n_seeds, dtype=np.float64)

        r_pack = np.zeros((n_seeds, lambdas.size), dtype=np.float64)
        j_arrow = np.zeros((n_seeds, lambdas.size), dtype=np.float64)
        xi_buf = np.zeros((n_seeds, lambdas.size), dtype=np.float64)
        w_sym = np.zeros((n_seeds, lambdas.size), dtype=np.float64)

        for iseed, s_val in enumerate(seeds):
            s_int = int(s_val)
            g_info = analyze_bath_spectral_gap(n_env, s_int, dicke_basis=dicke, b_e=b_e, s2_e=s2_e)
            delta_all[iseed] = g_info["delta_all"]
            delta_acc[iseed] = g_info["delta_acc"]
            gamma_pert[iseed] = g_info["gamma_pert"]
            gamma_0[iseed] = g_info["gamma_0"]

            h_ee = core.build_h_ee(n_env, seed=s_int)
            for il, lam in enumerate(lambdas):
                pw = core.PageWoottersUniverse(h_inhom + float(lam) * h_ee, psi0)
                psi = pw.conditioned_state(float(tau_eval))
                m = core.analyze_slice_metrics(psi, n_env, h_ptr=1.0, delta=delta, compute_opt=False)
                r_pack[iseed, il] = float(m["r_pack"])
                j_arrow[iseed, il] = float(m["j_arrow_m1"])
                xi_buf[iseed, il] = float(m["xi_buf"])
                w_sym[iseed, il] = dicke_subspace_weight(psi, dicke)

        full_mask = r_pack >= float(n_env) - 0.5
        p_full, p_full_lo, p_full_hi = _bootstrap_mean_ci(full_mask.astype(np.float64), rng, n_boot=n_boot)

        # Per-seed crossover thresholds: first crossing and sustained lock up to lambda=7.0.
        first_cross = np.full(n_seeds, np.nan, dtype=np.float64)
        sustained_cross = np.full(n_seeds, np.nan, dtype=np.float64)
        for iseed in range(n_seeds):
            hits = np.where(full_mask[iseed])[0]
            if hits.size > 0:
                first_cross[iseed] = float(lambdas[int(hits[0])])
            # Smallest index k such that all j >= k are True.
            for k in range(lambdas.size):
                if np.all(full_mask[iseed, k:]):
                    sustained_cross[iseed] = float(lambdas[k])
                    break

        q25, q25_lo, q25_hi = _bootstrap_quantile_ci(sustained_cross, 0.25, rng, n_boot=n_boot)
        q50, q50_lo, q50_hi = _bootstrap_quantile_ci(sustained_cross, 0.50, rng, n_boot=n_boot)
        q75, q75_lo, q75_hi = _bootstrap_quantile_ci(sustained_cross, 0.75, rng, n_boot=n_boot)
        iqr = q75 - q25

        # Also bootstrap IQR directly across seeds.
        fin_sust = sustained_cross[np.isfinite(sustained_cross)]
        if fin_sust.size >= 2:
            b_idx = rng.integers(0, fin_sust.size, size=(n_boot, fin_sust.size))
            b_iqr = np.quantile(fin_sust[b_idx], 0.75, axis=1) - np.quantile(fin_sust[b_idx], 0.25, axis=1)
            iqr_lo = float(np.percentile(b_iqr, 2.5))
            iqr_hi = float(np.percentile(b_iqr, 97.5))
        else:
            iqr_lo, iqr_hi = float("nan"), float("nan")

        logistic_fit = fit_logistic_crossover(lambdas, p_full)

        # Correlations at lambda=6.0 (or 5.0) between spectral gap predictors and leakage / threshold.
        idx_lam6 = int(np.argmin(np.abs(lambdas - 6.0)))
        leak_lam6 = 1.0 - w_sym[:, idx_lam6]
        inv_gap2 = 1.0 / (delta_acc ** 2)

        r_gap_leak, p_gap_leak = stats.pearsonr(inv_gap2, leak_lam6)
        rho_gap_leak, prho_gap_leak = stats.spearmanr(delta_acc, leak_lam6)
        r_gam_leak, p_gam_leak = stats.pearsonr(gamma_pert, leak_lam6)
        rho_gam_leak, prho_gam_leak = stats.spearmanr(gamma_pert, leak_lam6)

        fin_mask = np.isfinite(sustained_cross)
        if np.count_nonzero(fin_mask) >= 5:
            r_gap_thr, p_gap_thr = stats.pearsonr(1.0 / delta_acc[fin_mask], sustained_cross[fin_mask])
            rho_gap_thr, prho_gap_thr = stats.spearmanr(delta_acc[fin_mask], sustained_cross[fin_mask])
        else:
            r_gap_thr = p_gap_thr = rho_gap_thr = prho_gap_thr = float("nan")

        results[tag] = {
            "n_env": n_env,
            "seeds": seeds,
            "lambdas": lambdas,
            "delta_all": delta_all,
            "delta_acc": delta_acc,
            "gamma_pert": gamma_pert,
            "gamma_0": gamma_0,
            "r_pack": r_pack,
            "j_arrow": j_arrow,
            "xi_buf": xi_buf,
            "w_sym": w_sym,
            "p_full": p_full,
            "p_full_ci_low": p_full_lo,
            "p_full_ci_high": p_full_hi,
            "first_cross": first_cross,
            "sustained_cross": sustained_cross,
            "q25": q25, "q25_ci": (q25_lo, q25_hi),
            "q50": q50, "q50_ci": (q50_lo, q50_hi),
            "q75": q75, "q75_ci": (q75_lo, q75_hi),
            "iqr": iqr, "iqr_ci": (iqr_lo, iqr_hi),
            "logistic_fit": logistic_fit,
            "leak_lam6": leak_lam6,
            "corr_invgap2_leak6": (float(r_gap_leak), float(p_gap_leak)),
            "spearman_gap_leak6": (float(rho_gap_leak), float(prho_gap_leak)),
            "corr_gamma_leak6": (float(r_gam_leak), float(p_gam_leak)),
            "spearman_gamma_leak6": (float(rho_gam_leak), float(prho_gam_leak)),
            "corr_invgap_thresh": (float(r_gap_thr), float(p_gap_thr)),
            "spearman_gap_thresh": (float(rho_gap_thr), float(prho_gap_thr)),
        }

    return results


# =============================================================================
# 4. Publication figure (Fig 4)
# =============================================================================


def make_figure_4(
    path: Path,
    exp_b: Dict[str, Any],
    exp_ac: Dict[str, Any],
) -> None:
    r"""Plot spectral gap causality, unbiased perturbative exponent audit, and dense crossover."""
    fig, axes = plt.subplots(3, 2, figsize=(16.5, 14.2), constrained_layout=True)
    n5 = exp_ac["n5"]
    n6 = exp_ac["n6"]

    # (0,0): Coupling-accessible gap Delta_sym^(acc) vs unfiltered Delta_sym^(all)
    ax = axes[0, 0]
    ax.scatter(n5["delta_all"], n5["delta_acc"], s=34, alpha=0.8, label=r"$N=5$ ($M=40$ seeds)")
    ax.scatter(n6["delta_all"], n6["delta_acc"], s=34, marker="^", alpha=0.8, label=r"$N=6$ ($M=40$ seeds)")
    lim_hi = max(float(np.max(n5["delta_acc"])), float(np.max(n6["delta_acc"]))) * 1.08
    ax.plot([0.0, lim_hi], [0.0, lim_hi], "k--", linewidth=1.1, label=r"$\Delta_{\rm sym}^{\rm acc} = \Delta_{\rm sym}^{\rm all}$")
    ax.set_title(r"A1: Accessible gap $\Delta_{\rm sym}^{\rm acc}$ ($\Delta S=1$) vs unfiltered gap")
    ax.set_xlabel(r"Unfiltered gap $\Delta_{\rm sym}^{\rm all}$")
    ax.set_ylabel(r"Coupling-accessible gap $\Delta_{\rm sym}^{\rm acc}$")
    ax.set_xlim(0.0, lim_hi)
    ax.set_ylim(0.0, lim_hi)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")

    # (0,1): Seed-by-seed causality: leakage (lambda=6) vs perturbative Gamma_pert
    ax = axes[0, 1]
    r5, _ = n5["corr_gamma_leak6"]
    rho5, _ = n5["spearman_gamma_leak6"]
    r6, _ = n6["corr_gamma_leak6"]
    rho6, _ = n6["spearman_gamma_leak6"]
    ax.scatter(n5["gamma_pert"], n5["leak_lam6"], s=34, alpha=0.8, label=r"$N=5$: $r={:.2f},\; \rho={:.2f}$".format(r5, rho5))
    ax.scatter(n6["gamma_pert"], n6["leak_lam6"], s=34, marker="^", alpha=0.8, label=r"$N=6$: $r={:.2f},\; \rho={:.2f}$".format(r6, rho6))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(r"A2: Seed-by-seed Dicke leakage ($\lambda_{EE}=6$) vs $\Gamma_{\rm pert}$")
    ax.set_xlabel(r"Perturbative coupling-to-gap sum $\Gamma_{\rm pert} = \sum c_a^2 / (E_a - E_{\rm sym})^2$")
    ax.set_ylabel(r"Dicke leakage $1 - w_{\rm sym}(\lambda_{EE}=6)$")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")

    # (1,0): Part B — fixed tau=0.8 vs time-averaged & ensemble-averaged leakage (lambda >= 5)
    ax = axes[1, 0]
    lx = exp_b["lambdas"]
    ax.loglog(lx, exp_b["single_leak_08"], "o-", markersize=3.5, linewidth=1.3, alpha=0.8, label=r"Single seed, $\tau_c=0.8$ (Rabi nodes)")
    ax.loglog(lx, exp_b["single_leak_tavg"], "s-", markersize=3.5, linewidth=1.6, label=r"Single seed, $\tau_c \in [0.6, 1.0]$ avg")
    ax.loglog(lx, exp_b["ens_leak_tavg"], "^-", markersize=4.0, linewidth=1.8, label=r"12-seed mean + $\tau$-avg")
    ax.loglog(lx, exp_b["ens_med_tavg"], "d-", markersize=3.8, linewidth=1.6, label=r"12-seed median + $\tau$-avg")
    f_all = exp_b["fit_table"]["ens12_tavg"]["5_32"]
    c_fit = float(exp_b["ens_leak_tavg"][0]) * (float(lx[0]) ** (-f_all["slope"]))
    ax.loglog(lx, c_fit * (lx ** f_all["slope"]), "k:", linewidth=1.5, label=r"Fit [5, 32]: slope={:.2f}, $R^2$={:.3f}".format(f_all["slope"], f_all["r2"]))
    ax.set_title(r"B1: Unbiased perturbative tail ($\lambda_{EE} \in [5, 32]$, $N=5$)")
    ax.set_xlabel(r"Bath coupling $\lambda_{EE}$")
    ax.set_ylabel(r"Dicke leakage $1 - w_{\rm sym}$")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7.5, loc="lower left")

    # (1,1): Part B — local fitted slopes & R^2 across windows
    ax = axes[1, 1]
    win_labels = ["{:.0f}-{:.0f}".format(a, b) for a, b in exp_b["windows"]]
    wx = np.arange(len(win_labels))
    s_08 = [exp_b["fit_table"]["single_tau08"]["{:.0f}_{:.0f}".format(a, b)]["slope"] for a, b in exp_b["windows"]]
    s_tavg = [exp_b["fit_table"]["single_tavg"]["{:.0f}_{:.0f}".format(a, b)]["slope"] for a, b in exp_b["windows"]]
    s_ens = [exp_b["fit_table"]["ens12_tavg"]["{:.0f}_{:.0f}".format(a, b)]["slope"] for a, b in exp_b["windows"]]
    s_med = [exp_b["fit_table"]["ens12_med_tavg"]["{:.0f}_{:.0f}".format(a, b)]["slope"] for a, b in exp_b["windows"]]
    ax.plot(wx, s_08, "o--", linewidth=1.4, label=r"Single seed $\tau_c=0.8$")
    ax.plot(wx, s_tavg, "s-", linewidth=1.6, label=r"Single seed $\tau$-avg")
    ax.plot(wx, s_ens, "^-", linewidth=1.8, label=r"12-seed mean + $\tau$-avg")
    ax.plot(wx, s_med, "d-", linewidth=1.6, label=r"12-seed median + $\tau$-avg")
    ax.axhline(-2.0, color="0.35", linestyle=":", linewidth=1.3, label=r"Perturbative $-2$ reference")
    ax.set_xticks(wx)
    ax.set_xticklabels(win_labels)
    ax.set_title(r"B2: Local fitted log-log slope across $\lambda_{EE}$ windows")
    ax.set_xlabel(r"Fitting window $[\lambda_{\min}, \lambda_{\max}]$")
    ax.set_ylabel("Fitted exponent (slope)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.5, loc="lower right")

    # (2,0): Part C — 40-seed P(R=N) crossover curve
    ax = axes[2, 0]
    for data, label, color_idx in ((n5, r"$N=5$ ($M=40$)", 0), (n6, r"$N=6$ ($M=40$)", 1)):
        lams = data["lambdas"]
        p_m = data["p_full"]
        p_lo = data["p_full_ci_low"]
        p_hi = data["p_full_ci_high"]
        line, = ax.plot(lams, p_m, "o-", markersize=4, linewidth=1.8, label=r"{}: $\lambda_{{50}}={:.2f}$, IQR={:.2f}".format(label, data["q50"], data["iqr"]))
        ax.fill_between(lams, p_lo, p_hi, color=line.get_color(), alpha=0.16)
        lfit = data["logistic_fit"]
        if math.isfinite(lfit["x0"]):
            xfine = np.linspace(0.0, 7.0, 200)
            ax.plot(xfine, _logistic_fn(xfine, lfit["x0"], lfit["width"], lfit["pmax"]), "--", linewidth=1.2, color=line.get_color(), alpha=0.85, label=r"  logistic $R^2={:.3f}$, $w={:.2f}$".format(lfit["r2"], lfit["width"]))
    ax.axvspan(3.5, 5.0, color="0.88", alpha=0.5, label=r"Dense window $[3.5, 5.0]$")
    ax.axhline(0.5, color="0.5", linestyle=":", linewidth=1.0)
    ax.set_title(r"C1: Finite-size crossover $P(R_\delta^{\rm pack} = N)$ (95% bootstrap CI)")
    ax.set_xlabel(r"Bath coupling $\lambda_{EE}$")
    ax.set_ylabel(r"Full-packing probability $P(R_\delta^{\rm pack} = N)$")
    ax.set_ylim(-0.04, 1.06)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.3, loc="lower right")

    # (2,1): Part C+A — Per-seed sustained crossover threshold vs 1 / Delta_sym^(acc)
    ax = axes[2, 1]
    for data, marker, label in ((n5, "o", r"$N=5$"), (n6, "^", r"$N=6$")):
        fin = np.isfinite(data["sustained_cross"])
        r_th, _ = data["corr_invgap_thresh"]
        rho_th, _ = data["spearman_gap_thresh"]
        ax.scatter(
            1.0 / data["delta_acc"][fin],
            data["sustained_cross"][fin],
            s=34,
            marker=marker,
            alpha=0.8,
            label=r"{} ({}/{} locked): $r={:.2f},\; \rho={:.2f}$".format(
                label, int(np.count_nonzero(fin)), int(fin.size), r_th, -rho_th if math.isfinite(rho_th) else float("nan")
            ),
        )
    ax.set_xscale("log")
    ax.set_title(r"C2: Per-seed crossover threshold $\lambda_{\rm lock}$ vs $1/\Delta_{\rm sym}^{\rm acc}$")
    ax.set_xlabel(r"Inverse accessible gap $1 / \Delta_{\rm sym}^{\rm acc}$ (log scale)")
    ax.set_ylabel(r"Sustained locking threshold $\lambda_{\rm lock}$")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.6, loc="upper left")

    fig.suptitle("UITF v0.6 — Accessible spectral gap, perturbative scaling audit & finite-size crossover", fontsize=15)
    fig.savefig(str(path), dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 5. CLI, reporting, export
# =============================================================================


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    r"""Parse CLI options."""
    parser = argparse.ArgumentParser(description="UITF v0.6 spectral gap, exponent audit, and dense crossover")
    parser.add_argument("--outdir", default=".", help="Output directory")
    parser.add_argument("--seed", type=int, default=20261130, help="Base seed")
    parser.add_argument("--ensemble-seeds", type=int, default=40, help="Number of seeds for A+C")
    parser.add_argument("--bootstrap", type=int, default=5000, help="Bootstrap resamples")
    parser.add_argument("--quick", action="store_true", help="Fast smoke test")
    args = parser.parse_args(argv)
    if args.quick:
        args.ensemble_seeds = min(args.ensemble_seeds, 6)
        args.bootstrap = min(args.bootstrap, 400)
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    r"""Execute unit tests and experiments A, B, C; export NPZ and Figure 4."""
    args = parse_args(argv)
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    seed = int(args.seed)

    print("UITF v0.6 / Phase 2c — Spectral Gap, Perturbative Exponent Audit & Crossover")
    print("Python: {} | NumPy: {} | SciPy: {} | Matplotlib: {}".format(
        sys.version.split()[0], np.__version__, scipy.__version__, matplotlib.__version__
    ))

    t_start = time.perf_counter()
    timings: Dict[str, float] = {}

    t0 = time.perf_counter()
    tests = run_unit_tests(seed=seed)
    timings["unit_tests"] = time.perf_counter() - t0
    print("\n" + "=" * 92)
    print("UNIT TESTS (SELECTION RULE & DEGENERACY)")
    print("=" * 92)
    for k, (ok, msg) in tests.items():
        print("[{}] {:30s} | {}".format("PASS" if ok else "FAIL", k, msg))
    tests_ok = all(ok for ok, _ in tests.values())

    t0 = time.perf_counter()
    exp_b = run_exponent_audit(n_env=5, base_seed=seed, n_avg_seeds=12)
    timings["part_B_exponent_audit"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    exp_ac = run_spectral_and_crossover(
        n_seeds=int(args.ensemble_seeds),
        base_seed=seed,
        delta=0.1,
        n_boot=int(args.bootstrap),
        tau_eval=0.8,
    )
    timings["part_AC_spectral_crossover"] = time.perf_counter() - t0

    fig4_path = outdir / "uitf_v06_fig4_spectral_crossover.png"
    npz_path = outdir / "uitf_v06_spectral_crossover_results.npz"

    t0 = time.perf_counter()
    make_figure_4(fig4_path, exp_b, exp_ac)
    timings["figure_4_300dpi"] = time.perf_counter() - t0

    # Flatten for NPZ export.
    payload: Dict[str, Any] = {
        "schema_version": np.asarray("UITF-v0.6-spectral-crossover-1.0"),
        "config_json": np.asarray(json.dumps({
            "base_seed": seed,
            "ensemble_seeds": int(args.ensemble_seeds),
            "bootstrap": int(args.bootstrap),
            "fit_table": exp_b["fit_table"],
        }, sort_keys=True)),
        "b_lambdas": exp_b["lambdas"],
        "b_tau_grid": exp_b["tau_grid"],
        "b_single_leak_08": exp_b["single_leak_08"],
        "b_single_leak_tavg": exp_b["single_leak_tavg"],
        "b_ens_leak_08": exp_b["ens_leak_08"],
        "b_ens_leak_tavg": exp_b["ens_leak_tavg"],
        "b_ens_infid_tavg": exp_b["ens_infid_tavg"],
    }
    for tag in ("n5", "n6"):
        d = exp_ac[tag]
        for key in ("seeds", "lambdas", "delta_all", "delta_acc", "gamma_pert", "gamma_0",
                    "r_pack", "j_arrow", "xi_buf", "w_sym", "p_full", "p_full_ci_low",
                    "p_full_ci_high", "first_cross", "sustained_cross", "leak_lam6"):
            payload["{}_{}".format(tag, key)] = np.asarray(d[key])
        payload["{}_summary_json".format(tag)] = np.asarray(json.dumps({
            "q25": d["q25"], "q25_ci": d["q25_ci"],
            "q50": d["q50"], "q50_ci": d["q50_ci"],
            "q75": d["q75"], "q75_ci": d["q75_ci"],
            "iqr": d["iqr"], "iqr_ci": d["iqr_ci"],
            "logistic_fit": d["logistic_fit"],
            "corr_invgap2_leak6": d["corr_invgap2_leak6"],
            "spearman_gap_leak6": d["spearman_gap_leak6"],
            "corr_gamma_leak6": d["corr_gamma_leak6"],
            "spearman_gamma_leak6": d["spearman_gamma_leak6"],
            "corr_invgap_thresh": d["corr_invgap_thresh"],
            "spearman_gap_thresh": d["spearman_gap_thresh"],
        }, sort_keys=True))
    np.savez_compressed(str(npz_path), **payload)

    print("\n" + "=" * 92)
    print("PART A: SPECTRAL GAP CAUSALITY (M={} SEEDS)".format(int(args.ensemble_seeds)))
    print("=" * 92)
    for tag in ("n5", "n6"):
        d = exp_ac[tag]
        diff_cnt = int(np.count_nonzero(np.abs(d["delta_acc"] - d["delta_all"]) > 1.0e-10))
        print("N={} | Delta_all median={:.4f} [{:.4f}, {:.4f}] | Delta_acc median={:.4f} [{:.4f}, {:.4f}] (diff in {}/{} seeds)".format(
            d["n_env"],
            float(np.median(d["delta_all"])), float(np.min(d["delta_all"])), float(np.max(d["delta_all"])),
            float(np.median(d["delta_acc"])), float(np.min(d["delta_acc"])), float(np.max(d["delta_acc"])),
            diff_cnt, int(args.ensemble_seeds),
        ))
        print("  1/Delta_acc^2 vs leak(lam=6): Pearson r={:.4f} (p={:.2e}) | Spearman(Delta_acc, leak) rho={:.4f} (p={:.2e})".format(
            d["corr_invgap2_leak6"][0], d["corr_invgap2_leak6"][1],
            d["spearman_gap_leak6"][0], d["spearman_gap_leak6"][1],
        ))
        print("  Gamma_pert    vs leak(lam=6): Pearson r={:.4f} (p={:.2e}) | Spearman rho={:.4f} (p={:.2e})".format(
            d["corr_gamma_leak6"][0], d["corr_gamma_leak6"][1],
            d["spearman_gamma_leak6"][0], d["spearman_gamma_leak6"][1],
        ))
        print("  1/Delta_acc   vs lam_lock:    Pearson r={:.4f} (p={:.2e}) | Spearman(Delta_acc, lam_lock) rho={:.4f} (p={:.2e})".format(
            d["corr_invgap_thresh"][0], d["corr_invgap_thresh"][1],
            d["spearman_gap_thresh"][0], d["spearman_gap_thresh"][1],
        ))

    print("\n" + "=" * 92)
    print("PART B: PERTURBATIVE EXPONENT AUDIT (N=5, lambda >= 5)")
    print("=" * 92)
    for sname, label in (
        ("single_tau08", "Single seed, tau=0.8 (leakage)"),
        ("single_tavg",  "Single seed, tau-avg [0.6,1.0] (leakage)"),
        ("ens12_tavg",   "12-seed mean + tau-avg (leakage)"),
        ("ens12_med_tavg", "12-seed median + tau-avg (leakage)"),
        ("ens12_infid_tavg", "12-seed + tau-avg (infid vs g_bar)"),
    ):
        print("  {}:".format(label))
        for lo, hi in exp_b["windows"]:
            key = "{:.0f}_{:.0f}".format(lo, hi)
            st = exp_b["fit_table"][sname][key]
            print("    [{:2.0f}, {:2.0f}] (n={:2.0f}): slope={:7.3f} | R^2={:6.4f} | rms_log10={:.4f} | max_log10={:.4f}".format(
                lo, hi, st["n_pts"], st["slope"], st["r2"], st["rms_log10"], st["max_log10"]
            ))

    print("\n" + "=" * 92)
    print("PART C: DENSE CROSSOVER P(R=N) (M={} SEEDS, tau=0.8)".format(int(args.ensemble_seeds)))
    print("=" * 92)
    for tag in ("n5", "n6"):
        d = exp_ac[tag]
        lf = d["logistic_fit"]
        print("N={}: locked {}/{} seeds by lam=7.0".format(d["n_env"], int(np.count_nonzero(np.isfinite(d["sustained_cross"]))), int(args.ensemble_seeds)))
        print("  Quantiles (sustained): lam_25={:.3f} [{:.3f}, {:.3f}], lam_50={:.3f} [{:.3f}, {:.3f}], lam_75={:.3f} [{:.3f}, {:.3f}]".format(
            d["q25"], d["q25_ci"][0], d["q25_ci"][1],
            d["q50"], d["q50_ci"][0], d["q50_ci"][1],
            d["q75"], d["q75_ci"][0], d["q75_ci"][1],
        ))
        print("  Crossover IQR (lam_75 - lam_25): {:.3f} [{:.3f}, {:.3f}]".format(d["iqr"], d["iqr_ci"][0], d["iqr_ci"][1]))
        print("  Logistic fit: x0={:.3f}, lam50={:.3f}, width w={:.3f} (IQR_eq={:.3f}), P_max={:.3f}, R^2={:.4f}, rms={:.4f}".format(
            lf["x0"], lf["lam50"], lf["width"], lf["fwhm_iqr_equiv"], lf["pmax"], lf["r2"], lf["rms"]
        ))
        print("  Selected P(R=N) points:")
        for lv in (0.5, 1.0, 2.0, 3.0, 3.5, 3.8, 4.1, 4.4, 4.7, 5.0, 6.0, 7.0):
            idx = int(np.argmin(np.abs(d["lambdas"] - lv)))
            print("    lam={:4.2f} -> P={:.3f} [{:.3f}, {:.3f}]".format(
                float(d["lambdas"][idx]), float(d["p_full"][idx]), float(d["p_full_ci_low"][idx]), float(d["p_full_ci_high"][idx])
            ))

    print("\nTimings: total={:.2f}s ({})".format(
        time.perf_counter() - t_start,
        ", ".join("{}: {:.2f}s".format(k, v) for k, v in timings.items()),
    ))
    print("Outputs:\n  {}\n  {}".format(npz_path, fig4_path))
    return 0 if tests_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
