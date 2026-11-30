from __future__ import annotations

"""UITF v0.6 / Phase 2b: Heisenberg Dicke spin-locking mechanism, size scaling (N=5,6,7),
and 40-seed ensemble verification across the critical coupling window.

Place beside uitf_v06_core.py and run:
    python uitf_v06_spinlock_study.py --outdir .
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import scipy
from scipy import linalg

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import uitf_v06_core as core


# =============================================================================
# 0. Low-level Pauli, Dicke-subspace, and anisotropic-bath helpers
# =============================================================================

_ID2 = np.eye(2, dtype=np.complex128)
_SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_SY = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
_SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)


def _kron_list(ops: Sequence[np.ndarray]) -> np.ndarray:
    r"""Kronecker product of a non-empty sequence of 2x2 operators."""
    out = ops[0]
    for op in ops[1:]:
        out = np.kron(out, op)
    return out


def _embed_1q(op: np.ndarray, site: int, n_tot: int) -> np.ndarray:
    r"""Embed single-qubit operator at site in 0..n_tot-1."""
    ops = [_ID2] * n_tot
    ops[site] = op
    return _kron_list(ops)


def _embed_2q(op_a: np.ndarray, site_a: int, op_b: np.ndarray, site_b: int, n_tot: int) -> np.ndarray:
    r"""Embed two-qubit operator on distinct sites in 0..n_tot-1."""
    ops = [_ID2] * n_tot
    ops[site_a] = op_a
    ops[site_b] = op_b
    return _kron_list(ops)


def build_dicke_basis_env(n_env: int) -> np.ndarray:
    r"""Build the (N+1) x 2^N orthonormal basis of the symmetric S=N/2 Dicke subspace on E."""
    dim_e = 2 ** n_env
    counts = np.array([bin(x).count("1") for x in range(dim_e)], dtype=np.int64)
    basis = np.zeros((n_env + 1, dim_e), dtype=np.complex128)
    for k in range(n_env + 1):
        idx = np.where(counts == k)[0]
        basis[k, idx] = 1.0 / math.sqrt(float(idx.size))
    return basis


def build_total_spin_casimir_env(n_env: int) -> np.ndarray:
    r"""Build S_E^2 = S_x^2 + S_y^2 + S_z^2 on the 2^N-dimensional environment Hilbert space."""
    dim_e = 2 ** n_env
    sx = np.zeros((dim_e, dim_e), dtype=np.complex128)
    sy = np.zeros((dim_e, dim_e), dtype=np.complex128)
    sz = np.zeros((dim_e, dim_e), dtype=np.complex128)
    for q in range(n_env):
        sx += 0.5 * _embed_1q(_SX, q, n_env)
        sy += 0.5 * _embed_1q(_SY, q, n_env)
        sz += 0.5 * _embed_1q(_SZ, q, n_env)
    return sx @ sx + sy @ sy + sz @ sz


def dicke_subspace_weight(psi_se: np.ndarray, dicke_basis: np.ndarray) -> float:
    r"""Compute w_sym = <psi | (I_S x P_sym) | psi> in the S=N/2 symmetric Dicke subspace."""
    dim_e = dicke_basis.shape[1]
    psi_mat = np.asarray(psi_se, dtype=np.complex128).reshape(2, dim_e)
    proj = psi_mat @ dicke_basis.conj().T
    return float(np.sum(np.abs(proj) ** 2))


def build_h_ee_aniso(n_env: int, seed: int = 101) -> np.ndarray:
    r"""Build an SU(2)-breaking, time-reversal-invariant bath Hamiltonian on E_1..E_N.

    Normalized to the exact Frobenius norm of core.build_h_ee(n_env, seed=seed) so
    coupling strengths lambda_EE are directly comparable. Strictly commutes with O_S.
    """
    h_iso = core.build_h_ee(n_env, seed=seed)
    norm_iso = float(linalg.norm(h_iso, "fro"))

    rng = np.random.default_rng(int(seed) + 50000)
    n_tot = n_env + 1
    dim = 2 ** n_tot
    h = np.zeros((dim, dim), dtype=np.complex128)
    scale = 1.0 / math.sqrt(max(n_env, 1))
    for i in range(1, n_tot):
        for j in range(i + 1, n_tot):
            j1 = float(rng.normal(0.0, scale))
            j2 = float(rng.normal(0.0, scale))
            h += j1 * (
                _embed_2q(_SX, i, _SX, j, n_tot)
                - 0.8 * _embed_2q(_SY, i, _SY, j, n_tot)
                + 0.4 * _embed_2q(_SZ, i, _SZ, j, n_tot)
            )
            h += j2 * (
                _embed_2q(_SX, i, _SZ, j, n_tot)
                + _embed_2q(_SZ, i, _SX, j, n_tot)
            )
    norm_aniso = float(linalg.norm(h, "fro"))
    if norm_aniso <= 0.0:
        raise FloatingPointError("Anisotropic bath Hamiltonian has zero norm.")
    return h * (norm_iso / norm_aniso)


def _bootstrap_mean_ci(
    values: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = 5000,
    alpha: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Bootstrap ensemble mean and percentile CI along axis 0."""
    arr = np.asarray(values, dtype=np.float64)
    n_seed = arr.shape[0]
    idx = rng.integers(0, n_seed, size=(int(n_boot), n_seed))
    boot = np.mean(arr[idx], axis=1)
    mean = np.mean(arr, axis=0)
    lo = np.percentile(boot, 100.0 * alpha / 2.0, axis=0)
    hi = np.percentile(boot, 100.0 * (1.0 - alpha / 2.0), axis=0)
    return mean, lo, hi


def _safe_log_slope(x: np.ndarray, y: np.ndarray) -> float:
    r"""Fit log(y) = slope * log(x) + intercept on positive finite points."""
    xx = np.asarray(x, dtype=np.float64)
    yy = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(xx) & np.isfinite(yy) & (xx > 0.0) & (yy > 1.0e-18)
    if np.count_nonzero(mask) < 3:
        return float("nan")
    return float(np.polyfit(np.log(xx[mask]), np.log(yy[mask]), 1)[0])


def _assert_finite(name: str, arr: np.ndarray) -> None:
    r"""Raise if any element is NaN or Inf."""
    a = np.asarray(arr)
    if not np.all(np.isfinite(a)):
        raise FloatingPointError("{} contains non-finite values.".format(name))


# =============================================================================
# 1. Unit tests for spin-locking mechanism tooling
# =============================================================================


def run_unit_tests(n_env: int = 5, seed: int = 20261130, delta: float = 0.1) -> Dict[str, Tuple[bool, str]]:
    r"""Verify Dicke projector algebra, homogeneous invariance, and anisotropic norm matching."""
    tests: Dict[str, Tuple[bool, str]] = {}
    dicke = build_dicke_basis_env(n_env)
    p_sym = dicke.conj().T @ dicke
    s2 = build_total_spin_casimir_env(n_env)
    s_max = 0.5 * float(n_env)
    casimir_target = s_max * (s_max + 1.0)

    proj_err = max(
        float(linalg.norm(p_sym - p_sym.conj().T)),
        float(linalg.norm(p_sym @ p_sym - p_sym)),
        abs(float(np.real(np.trace(p_sym))) - float(n_env + 1)),
    )
    casimir_err = float(linalg.norm(s2 @ p_sym - casimir_target * p_sym))
    tests["S0_dicke_projector_algebra"] = (
        proj_err < 1.0e-13 and casimir_err < 1.0e-12,
        "proj_err={:.2e}, casimir_err={:.2e}".format(proj_err, casimir_err),
    )

    psi0 = core.build_product_initial_state(n_env)
    pw_hom = core.PageWoottersUniverse(core.build_h_broadcasting(n_env, inhomogeneous=False), psi0)
    w_hom = dicke_subspace_weight(pw_hom.conditioned_state(0.8), dicke)
    tests["S0_homogeneous_Dicke_invariance"] = (
        abs(w_hom - 1.0) < 1.0e-13,
        "w_sym(hom, tau=0.8)={:.12f}".format(w_hom),
    )

    h_iso = core.build_h_ee(n_env, seed=seed)
    h_aniso = build_h_ee_aniso(n_env, seed=seed)
    norm_diff = abs(float(linalg.norm(h_iso, "fro")) - float(linalg.norm(h_aniso, "fro")))
    herm_diff = float(linalg.norm(h_aniso - h_aniso.conj().T))
    imag_diff = float(np.max(np.abs(h_aniso.imag)))
    sx_s = _embed_1q(_SX, 0, n_env + 1)
    sz_s = _embed_1q(_SZ, 0, n_env + 1)
    comm_err = max(
        float(linalg.norm(h_aniso @ sx_s - sx_s @ h_aniso)),
        float(linalg.norm(h_aniso @ sz_s - sz_s @ h_aniso)),
    )
    tests["S0_anisotropic_bath_invariants"] = (
        norm_diff < 1.0e-12 and herm_diff < 1.0e-13 and imag_diff < 1.0e-13 and comm_err < 1.0e-13,
        "norm_diff={:.2e}, comm_err={:.2e}".format(norm_diff, comm_err),
    )

    # Quick spin-locking monotonicity sanity check at N=5, tau=0.8.
    h_broad = core.build_h_broadcasting(n_env, inhomogeneous=True)
    w_lam0 = dicke_subspace_weight(core.PageWoottersUniverse(h_broad, psi0).conditioned_state(0.8), dicke)
    w_lam8 = dicke_subspace_weight(core.PageWoottersUniverse(h_broad + 8.0 * h_iso, psi0).conditioned_state(0.8), dicke)
    tests["S0_spinlock_Dicke_confinement"] = (
        w_lam0 < 0.90 and w_lam8 > 0.96 and (1.0 - w_lam8) < 0.25 * (1.0 - w_lam0),
        "w_sym(lam=0)={:.4f}, w_sym(lam=8)={:.4f}".format(w_lam0, w_lam8),
    )
    return tests


# =============================================================================
# 2. Experiment S1: Explicit mechanism verification (isotropic vs SU(2)-breaking)
# =============================================================================


def run_mechanism_experiment(
    n_env: int = 5,
    seed: int = 20261130,
    delta: float = 0.1,
    tau_probe: float = 0.8,
) -> Dict[str, np.ndarray]:
    r"""Verify Dicke spin-locking via w_sym, g_bar homogenization infidelity, and SU(2)-breaking counter-test."""
    lambda_grid = np.asarray(
        [0.0, 0.2, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.25, 4.5, 4.75, 5.0, 5.5, 6.0, 7.0, 8.0, 10.0, 12.0, 16.0],
        dtype=np.float64,
    )
    psi0 = core.build_product_initial_state(n_env)
    dicke = build_dicke_basis_env(n_env)
    h_inhom = core.build_h_broadcasting(n_env, inhomogeneous=True)
    h_iso = core.build_h_ee(n_env, seed=seed)
    h_aniso = build_h_ee_aniso(n_env, seed=seed)

    g_bar = float(np.mean(core.INHOM_COUPLINGS[:n_env]))
    h_hom_gbar = g_bar * core.build_h_broadcasting(n_env, inhomogeneous=False)
    psi_hom_gbar = core.PageWoottersUniverse(h_hom_gbar, psi0).conditioned_state(float(tau_probe))

    n_lam = int(lambda_grid.size)
    out: Dict[str, np.ndarray] = {
        "lambda_grid": lambda_grid,
        "tau_probe": np.asarray(float(tau_probe), dtype=np.float64),
        "g_bar": np.asarray(g_bar, dtype=np.float64),
    }

    for tag, h_bath in (("iso", h_iso), ("aniso", h_aniso)):
        j_arr = np.zeros(n_lam, dtype=np.float64)
        xi_arr = np.zeros(n_lam, dtype=np.float64)
        r_arr = np.zeros(n_lam, dtype=np.float64)
        w_arr = np.zeros(n_lam, dtype=np.float64)
        infid_arr = np.zeros(n_lam, dtype=np.float64)
        ss_arr = np.zeros(n_lam, dtype=np.float64)

        for i, lam in enumerate(lambda_grid):
            pw = core.PageWoottersUniverse(h_inhom + float(lam) * h_bath, psi0)
            psi = pw.conditioned_state(float(tau_probe))
            m = core.analyze_slice_metrics(psi, n_env, h_ptr=1.0, delta=delta, compute_opt=False)
            j_arr[i] = float(m["j_arrow_m1"])
            xi_arr[i] = float(m["xi_buf"])
            r_arr[i] = float(m["r_pack"])
            ss_arr[i] = float(m["S_S"])
            w_arr[i] = dicke_subspace_weight(psi, dicke)
            infid_arr[i] = max(0.0, 1.0 - abs(complex(np.vdot(psi_hom_gbar, psi))) ** 2)

        out["{}_j_arrow".format(tag)] = j_arr
        out["{}_xi_buf".format(tag)] = xi_arr
        out["{}_r_pack".format(tag)] = r_arr
        out["{}_S_S".format(tag)] = ss_arr
        out["{}_w_sym".format(tag)] = w_arr
        out["{}_infid_gbar".format(tag)] = infid_arr

    tail_mask = lambda_grid >= 5.0
    out["iso_infid_slope_ge5"] = np.asarray(
        _safe_log_slope(lambda_grid[tail_mask], out["iso_infid_gbar"][tail_mask]),
        dtype=np.float64,
    )
    leak_mask = lambda_grid >= 5.0
    out["iso_leakage_slope_ge5"] = np.asarray(
        _safe_log_slope(lambda_grid[leak_mask], np.maximum(1.0 - out["iso_w_sym"][leak_mask], 1.0e-18)),
        dtype=np.float64,
    )
    return out


# =============================================================================
# 3. Experiment S2: System-size scaling (N = 5, 6, 7)
# =============================================================================


def run_size_scaling_experiment(
    n_env_values: Sequence[int] = (5, 6, 7),
    seed: int = 20261130,
    delta: float = 0.1,
) -> Dict[str, np.ndarray]:
    r"""Scan lambda_EE in [0, 8] for N=5, 6, 7 over the primary IRK time window."""
    lambda_grid = np.asarray(
        [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 3.75, 4.0, 4.25, 4.5, 4.75, 5.0, 5.25, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0],
        dtype=np.float64,
    )
    tau_window = np.linspace(0.55, 1.05, 11, dtype=np.float64)
    n_list = np.asarray(list(n_env_values), dtype=np.int64)
    n_sizes = int(n_list.size)
    n_lam = int(lambda_grid.size)

    peak_j = np.zeros((n_sizes, n_lam), dtype=np.float64)
    peak_xi = np.zeros((n_sizes, n_lam), dtype=np.float64)
    peak_r_frac = np.zeros((n_sizes, n_lam), dtype=np.float64)
    peak_r_pack = np.zeros((n_sizes, n_lam), dtype=np.float64)
    peak_w_sym = np.zeros((n_sizes, n_lam), dtype=np.float64)
    peak_tau = np.zeros((n_sizes, n_lam), dtype=np.float64)
    lambda_full_pack = np.full(n_sizes, np.nan, dtype=np.float64)

    for in_idx, n_env in enumerate(n_list):
        n_int = int(n_env)
        psi0 = core.build_product_initial_state(n_int)
        dicke = build_dicke_basis_env(n_int)
        h_inhom = core.build_h_broadcasting(n_int, inhomogeneous=True)
        h_ee = core.build_h_ee(n_int, seed=seed)

        for il, lam in enumerate(lambda_grid):
            pw = core.PageWoottersUniverse(h_inhom + float(lam) * h_ee, psi0)
            best_j = -1.0
            best_m: Optional[Dict[str, Any]] = None
            best_w = 0.0
            best_t = 0.0
            for tau in tau_window:
                psi = pw.conditioned_state(float(tau))
                m = core.analyze_slice_metrics(psi, n_int, h_ptr=1.0, delta=delta, compute_opt=False)
                j_val = float(m["j_arrow_m1"])
                if j_val > best_j:
                    best_j = j_val
                    best_m = m
                    best_w = dicke_subspace_weight(psi, dicke)
                    best_t = float(tau)
            assert best_m is not None
            peak_j[in_idx, il] = best_j
            peak_xi[in_idx, il] = float(best_m["xi_buf"])
            peak_r_pack[in_idx, il] = float(best_m["r_pack"])
            peak_r_frac[in_idx, il] = float(best_m["r_pack"]) / float(n_int)
            peak_w_sym[in_idx, il] = best_w
            peak_tau[in_idx, il] = best_t

        full_idx = np.where(peak_r_pack[in_idx] >= float(n_int) - 0.5)[0]
        if full_idx.size > 0:
            lambda_full_pack[in_idx] = float(lambda_grid[int(full_idx[0])])

    return {
        "n_env_values": n_list,
        "lambda_grid": lambda_grid,
        "tau_window": tau_window,
        "peak_j_arrow": peak_j,
        "peak_xi_buf": peak_xi,
        "peak_r_pack": peak_r_pack,
        "peak_r_frac": peak_r_frac,
        "peak_w_sym": peak_w_sym,
        "peak_tau": peak_tau,
        "lambda_full_pack": lambda_full_pack,
    }


# =============================================================================
# 4. Experiment S3: 40-seed ensemble in critical transition window [4.5, 7.0]
# =============================================================================


def _run_ensemble_at_n(
    n_env: int,
    lambda_grid: np.ndarray,
    seeds: Sequence[int],
    tau_eval: float,
    delta: float,
    anisotropic: bool,
) -> Dict[str, np.ndarray]:
    r"""Evaluate a multi-seed bath ensemble across lambda_EE at tau_eval."""
    n_seed = len(seeds)
    n_lam = int(lambda_grid.size)
    psi0 = core.build_product_initial_state(n_env)
    dicke = build_dicke_basis_env(n_env)
    h_inhom = core.build_h_broadcasting(n_env, inhomogeneous=True)

    j_arr = np.zeros((n_seed, n_lam), dtype=np.float64)
    xi_arr = np.zeros((n_seed, n_lam), dtype=np.float64)
    r_arr = np.zeros((n_seed, n_lam), dtype=np.float64)
    w_arr = np.zeros((n_seed, n_lam), dtype=np.float64)
    f_arr = np.zeros((n_seed, n_lam), dtype=np.float64)

    for iseed, seed_val in enumerate(seeds):
        s_int = int(seed_val)
        h_bath = build_h_ee_aniso(n_env, seed=s_int) if anisotropic else core.build_h_ee(n_env, seed=s_int)
        for il, lam in enumerate(lambda_grid):
            pw = core.PageWoottersUniverse(h_inhom + float(lam) * h_bath, psi0)
            psi = pw.conditioned_state(float(tau_eval))
            m = core.analyze_slice_metrics(psi, n_env, h_ptr=1.0, delta=delta, compute_opt=False)
            j_arr[iseed, il] = float(m["j_arrow_m1"])
            xi_arr[iseed, il] = float(m["xi_buf"])
            r_arr[iseed, il] = float(m["r_pack"])
            f_arr[iseed, il] = float(m["F"])
            w_arr[iseed, il] = dicke_subspace_weight(psi, dicke)

    return {
        "j_arrow": j_arr,
        "xi_buf": xi_arr,
        "r_pack": r_arr,
        "r_frac": r_arr / float(n_env),
        "F": f_arr,
        "w_sym": w_arr,
    }


def run_critical_ensemble_experiment(
    n_seeds: int = 40,
    seed: int = 20261130,
    delta: float = 0.1,
    n_boot: int = 5000,
    tau_eval: float = 0.8,
) -> Dict[str, np.ndarray]:
    r"""Run M-seed ensembles across lambda_EE in [0.2, 7.0] for N=5 (iso/aniso) and N=6 (iso)."""
    lambdas_n5 = np.asarray([0.2, 1.0, 3.5, 4.0, 4.25, 4.5, 4.75, 5.0, 5.5, 6.0, 7.0], dtype=np.float64)
    lambdas_n6 = np.asarray([0.2, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0], dtype=np.float64)

    seeds_n5_iso = np.asarray([seed + 10000 + k for k in range(n_seeds)], dtype=np.int64)
    seeds_n5_aniso = np.asarray([seed + 20000 + k for k in range(n_seeds)], dtype=np.int64)
    seeds_n6_iso = np.asarray([seed + 30000 + k for k in range(n_seeds)], dtype=np.int64)

    d5_iso = _run_ensemble_at_n(5, lambdas_n5, seeds_n5_iso, tau_eval, delta, anisotropic=False)
    d5_aniso = _run_ensemble_at_n(5, lambdas_n5, seeds_n5_aniso, tau_eval, delta, anisotropic=True)
    d6_iso = _run_ensemble_at_n(6, lambdas_n6, seeds_n6_iso, tau_eval, delta, anisotropic=False)

    rng = np.random.default_rng(seed + 77777)
    out: Dict[str, np.ndarray] = {
        "n_seeds": np.asarray(n_seeds, dtype=np.int64),
        "tau_eval": np.asarray(float(tau_eval), dtype=np.float64),
        "lambdas_n5": lambdas_n5,
        "lambdas_n6": lambdas_n6,
        "seeds_n5_iso": seeds_n5_iso,
        "seeds_n5_aniso": seeds_n5_aniso,
        "seeds_n6_iso": seeds_n6_iso,
    }

    for tag, raw in (("n5_iso", d5_iso), ("n5_aniso", d5_aniso), ("n6_iso", d6_iso)):
        n_env_here = 6 if tag == "n6_iso" else 5
        for key in ("j_arrow", "xi_buf", "r_pack", "r_frac", "w_sym", "F"):
            arr = raw[key]
            out["{}_{}_raw".format(tag, key)] = arr
            mean, lo, hi = _bootstrap_mean_ci(arr, rng, n_boot=n_boot)
            out["{}_{}_mean".format(tag, key)] = mean
            out["{}_{}_ci_low".format(tag, key)] = lo
            out["{}_{}_ci_high".format(tag, key)] = hi
        full_pack_prob = np.mean((raw["r_pack"] >= float(n_env_here) - 0.5).astype(np.float64), axis=0)
        out["{}_full_pack_prob".format(tag)] = full_pack_prob

    return out


# =============================================================================
# 5. Publication figure (Fig 3)
# =============================================================================


def make_figure_3(
    path: Path,
    mech: Dict[str, np.ndarray],
    scaling: Dict[str, np.ndarray],
    ens: Dict[str, np.ndarray],
) -> None:
    r"""Create 300-DPI figure for Dicke spin-locking mechanism, N=5,6,7 scaling, and 40-seed CI."""
    fig, axes = plt.subplots(3, 2, figsize=(16.5, 14.0), constrained_layout=True)

    # Panel (0,0): Dicke symmetric subspace weight w_sym
    ax = axes[0, 0]
    lam_m = mech["lambda_grid"]
    ax.plot(lam_m, mech["iso_w_sym"], "o-", linewidth=1.8, markersize=4, label=r"Isotropic $H_{EE}$ ($SU(2)$-invariant)")
    ax.plot(lam_m, mech["aniso_w_sym"], "s--", linewidth=1.6, markersize=4, label=r"Anisotropic $H_{EE}^{\rm aniso}$ (same $\|H\|_F$)")
    ax.axvline(4.5, color="0.4", linestyle=":", linewidth=1.2, label=r"$\lambda_{EE} \approx 4.5$ locking onset")
    ax.set_title(r"Mechanism test 1: Dicke $S=N/2$ subspace weight ($\tau_c=0.8$, $N=5$)")
    ax.set_xlabel(r"Bath coupling $\lambda_{EE}$")
    ax.set_ylabel(r"$w_{\rm sym} = \langle \mathbb{I}_S \otimes \hat{P}_{\rm sym} \rangle$")
    ax.set_ylim(-0.03, 1.06)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="lower right")

    # Panel (0,1): Perturbative homogenization infidelity vs lambda_EE
    ax = axes[0, 1]
    pos = lam_m > 0.0
    ax.loglog(lam_m[pos], np.maximum(mech["iso_infid_gbar"][pos], 1.0e-15), "o-", linewidth=1.8, label=r"Isotropic $1 - |\langle \psi_{\bar{g}} | \psi(\lambda) \rangle|^2$")
    ax.loglog(lam_m[pos], np.maximum(1.0 - mech["iso_w_sym"][pos], 1.0e-15), "^-", linewidth=1.5, label=r"Isotropic leakage $1 - w_{\rm sym}$")
    ax.loglog(lam_m[pos], np.maximum(mech["aniso_infid_gbar"][pos], 1.0e-15), "s--", linewidth=1.5, label=r"Anisotropic $1 - |\langle \psi_{\bar{g}} | \psi(\lambda) \rangle|^2$")
    ref_x = lam_m[lam_m >= 5.0]
    if ref_x.size >= 2:
        c_ref = float(mech["iso_infid_gbar"][lam_m >= 5.0][0]) * (float(ref_x[0]) ** 2)
        ax.loglog(ref_x, c_ref / (ref_x ** 2), "k:", linewidth=1.4, label=r"$\propto \lambda_{{EE}}^{{-2}}$ reference (slope={:.2f})".format(float(mech["iso_infid_slope_ge5"])))
    ax.set_title(r"Mechanism test 2: $\bar{g}$-homogenization convergence")
    ax.set_xlabel(r"Bath coupling $\lambda_{EE}$")
    ax.set_ylabel("Infidelity / subspace leakage")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7.5, loc="lower left")

    # Panel (1,0): Counter-test J_arrow & Xi_buf (iso vs aniso)
    ax = axes[1, 0]
    l1, = ax.plot(lam_m, mech["iso_j_arrow"], "o-", linewidth=1.8, markersize=4, label=r"Isotropic $\mathcal{J}_{arrow}$")
    ax.plot(lam_m, mech["iso_xi_buf"], "o:", linewidth=1.5, markersize=3.5, color=l1.get_color(), label=r"Isotropic $\Xi_{\rm buf}$")
    l2, = ax.plot(lam_m, mech["aniso_j_arrow"], "s--", linewidth=1.7, markersize=4, label=r"Anisotropic $\mathcal{J}_{arrow}$")
    ax.plot(lam_m, mech["aniso_xi_buf"], "s:", linewidth=1.5, markersize=3.5, color=l2.get_color(), label=r"Anisotropic $\Xi_{\rm buf}$")
    ax.set_title(r"Mechanism test 3: $SU(2)$-breaking counter-test ($\tau_c=0.8$, $N=5$)")
    ax.set_xlabel(r"Bath coupling $\lambda_{EE}$")
    ax.set_ylabel(r"Order parameters $\mathcal{J}_{arrow},\; \Xi_{\rm buf}$")
    ax.set_ylim(-0.04, 1.08)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.8, ncol=2, loc="center right")

    # Panel (1,1): System-size scaling N=5, 6, 7
    ax = axes[1, 1]
    lam_s = scaling["lambda_grid"]
    for idx, n_val in enumerate(scaling["n_env_values"]):
        line, = ax.plot(
            lam_s,
            scaling["peak_j_arrow"][idx],
            "o-",
            linewidth=1.8,
            markersize=4,
            label=r"$N={}$ $\mathcal{{J}}_{{arrow}}^{{\rm peak}}$ ($\lambda_{{\rm full}}={:.2f}$)".format(
                int(n_val), float(scaling["lambda_full_pack"][idx])
            ),
        )
        ax.plot(
            lam_s,
            scaling["peak_r_frac"][idx],
            "--",
            linewidth=1.2,
            color=line.get_color(),
            alpha=0.8,
            label=r"$N={}$ $R_\delta^{{\rm pack}}/N$".format(int(n_val)),
        )
    ax.set_title(r"Size scaling: Dicke locking transition for $N=5, 6, 7$ ($\tau_c \in [0.55, 1.05]$)")
    ax.set_xlabel(r"Bath coupling $\lambda_{EE}$")
    ax.set_ylabel(r"Peak $\mathcal{J}_{arrow}$ / normalized $R_\delta^{\rm pack}/N$")
    ax.set_ylim(-0.04, 1.08)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.0, ncol=2, loc="lower right")

    # Panel (2,0): 40-seed ensemble in critical window [0.2, 7.0]
    ax = axes[2, 0]
    n_seeds = int(ens["n_seeds"])
    for tag, lam_key, label, style in (
        ("n5_iso", "lambdas_n5", r"$N=5$ isotropic $H_{EE}$", "o-"),
        ("n6_iso", "lambdas_n6", r"$N=6$ isotropic $H_{EE}$", "^-"),
        ("n5_aniso", "lambdas_n5", r"$N=5$ anisotropic $H_{EE}^{\rm aniso}$", "s--"),
    ):
        lx = ens[lam_key]
        mean = ens["{}_j_arrow_mean".format(tag)]
        lo = ens["{}_j_arrow_ci_low".format(tag)]
        hi = ens["{}_j_arrow_ci_high".format(tag)]
        line, = ax.plot(lx, mean, style, linewidth=1.8, markersize=4.5, label=label)
        ax.fill_between(lx, lo, hi, color=line.get_color(), alpha=0.16)
    ax.axvspan(4.5, 7.0, color="0.88", alpha=0.5, label=r"Critical window $[4.5, 7.0]$")
    ax.set_title(r"Multi-seed ensemble ($M={}$ seeds, 95% bootstrap CI, $\tau_c=0.8$)".format(n_seeds))
    ax.set_xlabel(r"Bath coupling $\lambda_{EE}$")
    ax.set_ylabel(r"$\mathcal{J}_{arrow}$")
    ax.set_ylim(-0.04, 1.08)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.5, loc="center left")

    # Panel (2,1): 2D (Xi_buf, J_arrow) phase plane
    ax = axes[2, 1]
    ax.scatter(
        ens["n5_iso_xi_buf_raw"][:, 0],
        ens["n5_iso_j_arrow_raw"][:, 0],
        s=26, alpha=0.65, label=r"$N=5$ iso ($\lambda=0.2$, partial IRK)",
    )
    ax.scatter(
        ens["n5_iso_xi_buf_raw"][:, 5],
        ens["n5_iso_j_arrow_raw"][:, 5],
        s=28, alpha=0.65, label=r"$N=5$ iso ($\lambda=4.5$, critical onset)",
    )
    ax.scatter(
        ens["n5_iso_xi_buf_raw"][:, -1],
        ens["n5_iso_j_arrow_raw"][:, -1],
        s=30, alpha=0.75, label=r"$N=5$ iso ($\lambda=7.0$, Dicke locked)",
    )
    ax.scatter(
        ens["n5_aniso_xi_buf_raw"][:, -1],
        ens["n5_aniso_j_arrow_raw"][:, -1],
        s=30, marker="x", alpha=0.80, label=r"$N=5$ aniso ($\lambda=7.0$, collapsed)",
    )
    # Reference coherent-buffer and scrambling regimes for orientation.
    ax.scatter([1.0], [0.0], s=85, marker="*", color="crimson", zorder=5, label="Coherent / IQDC buffer (1.0, 0.0)")
    ax.scatter([0.50], [0.0], s=65, marker="D", color="darkgreen", zorder=5, label="Scrambling zone (~0.5, 0.0)")
    ax.set_title(r"Non-collapsible 2D phase plane: $(\Xi_{\rm buf},\; \mathcal{J}_{arrow})$")
    ax.set_xlabel(r"Coherence-record order parameter $\Xi_{\rm buf}$")
    ax.set_ylabel(r"Local informational arrow $\mathcal{J}_{arrow}$")
    ax.set_xlim(-0.04, 1.08)
    ax.set_ylim(-0.05, 1.08)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.2, loc="upper right")

    fig.suptitle("UITF v0.6 — Heisenberg Dicke spin-locking verification, size scaling & ensemble statistics", fontsize=15)
    fig.savefig(str(path), dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 6. CLI, summary, export
# =============================================================================


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    r"""Parse command-line flags."""
    parser = argparse.ArgumentParser(description="UITF v0.6 spin-locking mechanism, scaling, and ensemble study")
    parser.add_argument("--outdir", default=".", help="Output directory")
    parser.add_argument("--seed", type=int, default=20261130, help="Base deterministic seed")
    parser.add_argument("--ensemble-seeds", type=int, default=40, help="Independent seeds for S3")
    parser.add_argument("--bootstrap", type=int, default=5000, help="Bootstrap resamples")
    parser.add_argument("--quick", action="store_true", help="Reduced smoke-test run")
    args = parser.parse_args(argv)
    if args.quick:
        args.ensemble_seeds = min(args.ensemble_seeds, 6)
        args.bootstrap = min(args.bootstrap, 400)
    if args.ensemble_seeds < 2:
        parser.error("--ensemble-seeds must be >= 2")
    if args.bootstrap < 100:
        parser.error("--bootstrap must be >= 100")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    r"""Execute S0-S3, verify invariants, export NPZ, and plot Figure 3."""
    args = parse_args(argv)
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    seed = int(args.seed)
    delta = 0.1

    print("UITF v0.6 / Phase 2b — Spin-Locking, Size Scaling & Critical Ensemble")
    print("Python: {} | NumPy: {} | SciPy: {} | Matplotlib: {}".format(
        sys.version.split()[0], np.__version__, scipy.__version__, matplotlib.__version__
    ))
    print("ensemble_seeds={} | bootstrap={} | base_seed={}".format(args.ensemble_seeds, args.bootstrap, seed))

    t_total = time.perf_counter()
    timings: Dict[str, float] = {}

    t0 = time.perf_counter()
    tests = run_unit_tests(n_env=5, seed=seed, delta=delta)
    timings["S0_unit_tests"] = time.perf_counter() - t0
    print("\n" + "=" * 90)
    print("S0 REGRESSION & MECHANISM INVARIANTS")
    print("=" * 90)
    for name, (ok, msg) in tests.items():
        print("[{}] {:34s} | {}".format("PASS" if ok else "FAIL", name, msg))
    tests_ok = all(ok for ok, _ in tests.values())
    print("S0 SUMMARY: {}/{} PASSED".format(sum(1 for ok, _ in tests.values() if ok), len(tests)))

    t0 = time.perf_counter()
    mech = run_mechanism_experiment(n_env=5, seed=seed, delta=delta, tau_probe=0.8)
    timings["S1_mechanism_verification"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    scaling = run_size_scaling_experiment(n_env_values=(5, 6, 7), seed=seed, delta=delta)
    timings["S2_size_scaling_N5_6_7"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    ens = run_critical_ensemble_experiment(
        n_seeds=int(args.ensemble_seeds),
        seed=seed,
        delta=delta,
        n_boot=int(args.bootstrap),
        tau_eval=0.8,
    )
    timings["S3_critical_ensemble"] = time.perf_counter() - t0

    # Numerical hygiene check (lambda_full_pack may be NaN only if N never reaches full pack).
    for gname, group in (("mech", mech), ("scaling", scaling), ("ens", ens)):
        for key, val in group.items():
            arr = np.asarray(val)
            if gname == "scaling" and key == "lambda_full_pack":
                continue
            if np.issubdtype(arr.dtype, np.number):
                _assert_finite(gname + "." + key, arr)

    fig3_path = outdir / "uitf_v06_fig3_spinlock_scaling.png"
    npz_path = outdir / "uitf_v06_spinlock_results.npz"

    t0 = time.perf_counter()
    make_figure_3(fig3_path, mech, scaling, ens)
    timings["figure_3_300dpi"] = time.perf_counter() - t0

    config = {
        "version": "UITF v0.6 / Phase 2b",
        "base_seed": seed,
        "delta": delta,
        "ensemble_seeds": int(args.ensemble_seeds),
        "bootstrap": int(args.bootstrap),
        "n_env_scaling": [5, 6, 7],
    }
    payload: Dict[str, Any] = {
        "schema_version": np.asarray("UITF-v0.6-spinlock-1.0"),
        "config_json": np.asarray(json.dumps(config, sort_keys=True)),
        "test_names": np.asarray(list(tests.keys()), dtype="U64"),
        "test_pass": np.asarray([bool(v[0]) for v in tests.values()], dtype=np.bool_),
        "test_messages": np.asarray([v[1] for v in tests.values()], dtype="U256"),
    }
    for prefix, group in (("mech_", mech), ("scaling_", scaling), ("ens_", ens)):
        for key, val in group.items():
            payload[prefix + key] = np.asarray(val)
    payload["timing_names"] = np.asarray(list(timings.keys()), dtype="U32")
    payload["timing_seconds"] = np.asarray(list(timings.values()), dtype=np.float64)
    np.savez_compressed(str(npz_path), **payload)

    elapsed_total = time.perf_counter() - t_total
    print("\n" + "=" * 90)
    print("SUMMARY")
    print("=" * 90)
    for k, v in timings.items():
        print("{:30s} {:8.3f} s".format(k, v))
    print("{:30s} {:8.3f} s".format("TOTAL", elapsed_total))

    print("\nS1 Mechanism (N=5, tau_c=0.8, g_bar={:.4f}):".format(float(mech["g_bar"])))
    lam_m = mech["lambda_grid"]
    for lv in (0.0, 1.0, 4.25, 4.5, 6.0, 8.0, 16.0):
        idx = int(np.argmin(np.abs(lam_m - lv)))
        print("  lam={:5.2f} | iso: J={:.4f}, Xi={:.4f}, R={}, w_sym={:.4f}, infid={:.3e} | aniso: J={:.4f}, w_sym={:.4f}".format(
            float(lam_m[idx]),
            float(mech["iso_j_arrow"][idx]),
            float(mech["iso_xi_buf"][idx]),
            int(mech["iso_r_pack"][idx]),
            float(mech["iso_w_sym"][idx]),
            float(mech["iso_infid_gbar"][idx]),
            float(mech["aniso_j_arrow"][idx]),
            float(mech["aniso_w_sym"][idx]),
        ))
    print("  Log-log slopes (lam >= 5.0): infid_gbar slope = {:.3f}, leakage (1-w_sym) slope = {:.3f} (target: -2.0)".format(
        float(mech["iso_infid_slope_ge5"]), float(mech["iso_leakage_slope_ge5"])
    ))

    print("\nS2 Size scaling (peak over tau_c in [0.55, 1.05]):")
    for idx, n_val in enumerate(scaling["n_env_values"]):
        print("  N={}: lambda_full_pack={:.2f}, J(lam=0)={:.4f}, J(lam=6)={:.4f}, Xi(lam=6)={:.4f}, w_sym(lam=6)={:.4f}".format(
            int(n_val),
            float(scaling["lambda_full_pack"][idx]),
            float(scaling["peak_j_arrow"][idx, 0]),
            float(scaling["peak_j_arrow"][idx, int(np.argmin(np.abs(scaling["lambda_grid"] - 6.0)))]),
            float(scaling["peak_xi_buf"][idx, int(np.argmin(np.abs(scaling["lambda_grid"] - 6.0)))]),
            float(scaling["peak_w_sym"][idx, int(np.argmin(np.abs(scaling["lambda_grid"] - 6.0)))]),
        ))

    print("\nS3 {}-seed ensemble at tau_c=0.8 (selected lambda_EE):".format(int(ens["n_seeds"])))
    for tag, lkey, label in (
        ("n5_iso", "lambdas_n5", "N=5 iso"),
        ("n6_iso", "lambdas_n6", "N=6 iso"),
        ("n5_aniso", "lambdas_n5", "N=5 aniso"),
    ):
        lx = ens[lkey]
        print("  {}:".format(label))
        for lv in (0.2, 4.0, 4.5, 5.0, 6.0, 7.0):
            idx = int(np.argmin(np.abs(lx - lv)))
            print("    lam={:4.2f} | J={:.4f} [{:.4f}, {:.4f}] | Xi={:.4f} | w_sym={:.4f} | P(R=N)={:.2f}".format(
                float(lx[idx]),
                float(ens["{}_j_arrow_mean".format(tag)][idx]),
                float(ens["{}_j_arrow_ci_low".format(tag)][idx]),
                float(ens["{}_j_arrow_ci_high".format(tag)][idx]),
                float(ens["{}_xi_buf_mean".format(tag)][idx]),
                float(ens["{}_w_sym_mean".format(tag)][idx]),
                float(ens["{}_full_pack_prob".format(tag)][idx]),
            ))

    print("\nOutputs:")
    for p in (npz_path, fig3_path):
        print("  {} ({:.2f} MiB)".format(p, p.stat().st_size / (1024.0 * 1024.0)))
    print("=" * 90)
    return 0 if tests_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
