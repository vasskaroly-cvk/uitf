from __future__ import annotations

"""UITF v0.6 / Phase 2: relational Janus-arrow, ensemble, phase-map and IQDC tests.

Place this file beside uitf_v06_core.py and run:
    python uitf_v06_arrow_sim.py

The default run writes:
    uitf_v06_results.npz
    uitf_v06_fig1_janus_arrow.png
    uitf_v06_fig2_phase_magnus.png

A reduced smoke-test run is available with --quick.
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
# 0. Shared constants and low-level helpers
# =============================================================================

MODEL_NAMES: Tuple[str, ...] = (
    "Homogeneous broadcasting",
    "Inhomogeneous + H_EE",
    "Scrambling",
    "Clock-driven IQDC / CPMG",
)

METRIC_NAMES: Tuple[str, ...] = (
    "S_S",
    "F",
    "xi_buf",
    "r_pack",
    "r_rec_avg_ptr",
    "j_arrow_m1",
    "a_rec_ptr_m1",
    "r_pack_minus_r_rec_avg",
)


def _embed_system_pauli(op: np.ndarray, n_env: int) -> np.ndarray:
    r"""Embed a system Pauli operator on S in the S tensor E Hilbert space."""
    return core._embed_1q(op, 0, n_env + 1)


def _metric_vector(metrics: Dict[str, Any]) -> np.ndarray:
    r"""Return the compact set of one-slice metrics used by ensemble analysis."""
    return np.asarray(
        [
            float(metrics["S_S"]),
            float(metrics["F"]),
            float(metrics["xi_buf"]),
            float(metrics["r_pack"]),
            float(metrics["r_rec_avg_ptr"]),
            float(metrics["j_arrow_m1"]),
            float(metrics["a_rec_ptr_avg"][1]),
            float(metrics["r_pack"]) - float(metrics["r_rec_avg_ptr"]),
        ],
        dtype=np.float64,
    )


def _assert_finite(name: str, values: np.ndarray) -> None:
    r"""Fail early if a result array contains NaN or infinity."""
    arr = np.asarray(values)
    if not np.all(np.isfinite(arr)):
        bad = int(arr.size - np.count_nonzero(np.isfinite(arr)))
        raise FloatingPointError("{} contains {} non-finite value(s).".format(name, bad))


def _bootstrap_mean_ci(
    values: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = 5000,
    alpha: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Bootstrap ensemble mean and percentile confidence interval along axis zero."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim < 1 or arr.shape[0] < 2:
        raise ValueError("Bootstrap input must contain at least two independent seeds.")
    if n_boot < 100:
        raise ValueError("Use at least 100 bootstrap resamples.")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be between zero and one.")
    n_seed = arr.shape[0]
    indices = rng.integers(0, n_seed, size=(int(n_boot), n_seed))
    boot_means = np.mean(arr[indices], axis=1)
    mean = np.mean(arr, axis=0)
    lo = np.percentile(boot_means, 100.0 * alpha / 2.0, axis=0)
    hi = np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0), axis=0)
    return mean, lo, hi


def _safe_log_slope(x: np.ndarray, y: np.ndarray) -> float:
    r"""Fit log(y) = slope * log(x) + intercept using positive finite samples."""
    xx = np.asarray(x, dtype=np.float64)
    yy = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(xx) & np.isfinite(yy) & (xx > 0.0) & (yy > 1.0e-18)
    if np.count_nonzero(mask) < 3:
        return float("nan")
    return float(np.polyfit(np.log(xx[mask]), np.log(yy[mask]), 1)[0])


def _get_metrics(
    psi: np.ndarray,
    n_env: int,
    delta: float,
    compute_opt: bool = False,
) -> Dict[str, Any]:
    r"""Call the validated core with the canonical one-bit pointer entropy."""
    return core.analyze_slice_metrics(
        psi,
        n_env,
        h_ptr=None,
        delta=delta,
        compute_opt=compute_opt,
    )


# =============================================================================
# 1. Relational clock-driven CPMG trajectory
# =============================================================================


def cpmg_controlled_state(
    h_se: np.ndarray,
    psi0: np.ndarray,
    tau_c: float,
    n_env: int,
    n_pulses: int = 8,
) -> np.ndarray:
    r"""Evaluate the symmetric CPMG-controlled state at signed relational time tau_c.

    This is the clock-synchronous driven IQDC protocol used as a controlled trajectory
    alongside the static Page-Wootters trajectories. The pulse pattern is palindromic:
    free tau/2, X, free tau, X, free tau/2, repeated n_pulses/2 times.
    For negative tau_c all free-evolution intervals reverse sign. Since the pulse
    sequence is symmetric, the resulting metrics obey the Janus reflection test.
    """
    if n_pulses < 2 or n_pulses % 2 != 0:
        raise ValueError("Symmetric CPMG requires an even pulse count >= 2.")
    h = np.asarray(h_se, dtype=np.complex128)
    state = np.asarray(psi0, dtype=np.complex128)
    if h.shape[0] != h.shape[1] or h.shape[0] != state.size:
        raise ValueError("Hamiltonian and state dimensions are inconsistent.")

    px = _embed_system_pauli(core._SX, n_env)
    tau = float(tau_c) / float(n_pulses)
    u_half = linalg.expm(-1j * h * (0.5 * tau))
    u_full = linalg.expm(-1j * h * tau)
    u_block = u_half @ px @ u_full @ px @ u_half
    u_total = np.linalg.matrix_power(u_block, n_pulses // 2)
    out = u_total @ state
    norm = float(np.linalg.norm(out))
    if norm <= 0.0 or not math.isfinite(norm):
        raise FloatingPointError("CPMG trajectory produced an invalid state norm.")
    return out / norm


# =============================================================================
# 2. Finite-width CPMG and XY-4 pulse simulator
# =============================================================================


def finite_pulse_decoupling_residuals(
    n_env: int,
    lam: float,
    t_buf: float,
    pulse_axes: Sequence[str],
    pulse_fraction: float = 0.05,
    seed_ee: int = 101,
) -> Dict[str, float]:
    r"""Simulate rectangular finite-width pi pulses during the interacting-bath evolution.

    pulse_fraction is the fraction of total buffer duration occupied by all pulses.
    Pulse centers retain the standard CPMG timing: half an interpulse interval at
    each boundary and one full interval between pulse centers. The ideal reference
    factors into the net ideal spin rotation and the freely evolved bath. The spectral
    norm is therefore insensitive to a harmless global phase from the pulse cycle.
    """
    axes = [str(axis).lower() for axis in pulse_axes]
    if not axes or any(axis not in ("x", "y") for axis in axes):
        raise ValueError("pulse_axes must be a non-empty sequence containing only x/y.")
    if not 0.0 < float(pulse_fraction) < 1.0:
        raise ValueError("pulse_fraction must be strictly between zero and one.")
    if abs(float(t_buf)) < 1.0e-14:
        raise ValueError("t_buf must be non-zero for finite-width pulse analysis.")

    n_pulses = len(axes)
    h_broad = core.build_h_broadcasting(n_env, inhomogeneous=True)
    h_ee = core.build_h_ee(n_env, seed=seed_ee)
    h0 = h_broad + float(lam) * h_ee

    t_signed = float(t_buf)
    t_abs = abs(t_signed)
    sign_t = 1.0 if t_signed > 0.0 else -1.0
    t_pi_abs = float(pulse_fraction) * t_abs / float(n_pulses)
    t_pi = sign_t * t_pi_abs
    omega = math.pi / t_pi_abs
    interval = t_signed / float(n_pulses)
    edge_gap = 0.5 * (interval - t_pi)
    inner_gap = interval - t_pi
    gaps = [edge_gap] + [inner_gap] * (n_pulses - 1) + [edge_gap]

    gap_cache = {float(gap_value): linalg.expm(-1j * h0 * float(gap_value)) for gap_value in set(gaps)}
    pauli_map = {"x": core._SX, "y": core._SY}
    pulse_unitaries: Dict[str, np.ndarray] = {}
    spin_rotations: Dict[str, np.ndarray] = {}
    for axis in set(axes):
        p_full = _embed_system_pauli(pauli_map[axis], n_env)
        h_pulse = h0 + 0.5 * omega * p_full
        pulse_unitaries[axis] = linalg.expm(-1j * h_pulse * t_pi)
        spin_rotations[axis] = linalg.expm(-1j * 0.5 * omega * pauli_map[axis] * t_pi)

    # Chronological evolution with pulse centers at (j-1/2) T/N_p.
    u_total = gap_cache[float(gaps[0])].copy()
    for index, axis in enumerate(axes):
        u_total = pulse_unitaries[axis] @ u_total
        u_total = gap_cache[float(gaps[index + 1])] @ u_total

    # Net ideal spin pulse cycle, with the bath evolving independently.
    u_spin = np.eye(2, dtype=np.complex128)
    for axis in axes:
        u_spin = spin_rotations[axis] @ u_spin
    u_bath = linalg.expm(-1j * (float(lam) * h_ee) * t_signed)
    u_spin_full = np.kron(u_spin, np.eye(2 ** n_env, dtype=np.complex128))
    u_ideal = u_spin_full @ u_bath
    eps_op = float(linalg.svdvals(u_total - u_ideal)[0])

    psi0 = core.build_product_initial_state(n_env)
    psi_t = u_total @ psi0
    _, s_s, fidelity = core.system_rho_and_fidelity(psi_t, n_env)
    return {
        "n_pulses": float(n_pulses),
        "pulse_fraction": float(pulse_fraction),
        "pulse_width": float(t_pi_abs),
        "eps_op": eps_op,
        "eps_F": max(0.0, 1.0 - fidelity),
        "S_S": float(s_s),
    }


# =============================================================================
# 3. Experiment A1: four Janus trajectories
# =============================================================================


def run_janus_experiment(
    n_env: int,
    tau_grid: np.ndarray,
    delta: float,
    seed: int,
    iqdc_pulses: int = 8,
) -> Dict[str, np.ndarray]:
    r"""Compute four symmetric relational trajectories over tau_c in [-3,+3]."""
    psi0 = core.build_product_initial_state(n_env)
    h_hom = core.build_h_broadcasting(n_env, inhomogeneous=False)
    h_broad = core.build_h_broadcasting(n_env, inhomogeneous=True)
    h_ee = core.build_h_ee(n_env, seed=seed)
    h_hyb = h_broad + 0.2 * h_ee
    h_scr = core.build_h_scrambling(n_env, seed=seed + 1)

    pw_hom = core.PageWoottersUniverse(h_hom, psi0)
    pw_hyb = core.PageWoottersUniverse(h_hyb, psi0)
    pw_scr = core.PageWoottersUniverse(h_scr, psi0)

    n_models = len(MODEL_NAMES)
    n_tau = int(tau_grid.size)
    out: Dict[str, np.ndarray] = {
        "S_S": np.zeros((n_models, n_tau), dtype=np.float64),
        "F": np.zeros((n_models, n_tau), dtype=np.float64),
        "xi_buf": np.zeros((n_models, n_tau), dtype=np.float64),
        "r_pack": np.zeros((n_models, n_tau), dtype=np.float64),
        "r_rec_avg_ptr": np.zeros((n_models, n_tau), dtype=np.float64),
        "j_arrow_m1": np.zeros((n_models, n_tau), dtype=np.float64),
        "a_rec_ptr_m1": np.zeros((n_models, n_tau), dtype=np.float64),
        "j_arrow_by_m": np.zeros((n_models, n_tau, n_env + 1), dtype=np.float64),
    }

    for it, tau in enumerate(tau_grid):
        states = (
            pw_hom.conditioned_state(float(tau)),
            pw_hyb.conditioned_state(float(tau)),
            pw_scr.conditioned_state(float(tau)),
            cpmg_controlled_state(h_hyb, psi0, float(tau), n_env, n_pulses=iqdc_pulses),
        )
        for im, psi in enumerate(states):
            metrics = _get_metrics(psi, n_env, delta, compute_opt=False)
            out["S_S"][im, it] = float(metrics["S_S"])
            out["F"][im, it] = float(metrics["F"])
            out["xi_buf"][im, it] = float(metrics["xi_buf"])
            out["r_pack"][im, it] = float(metrics["r_pack"])
            out["r_rec_avg_ptr"][im, it] = float(metrics["r_rec_avg_ptr"])
            out["j_arrow_m1"][im, it] = float(metrics["j_arrow_m1"])
            out["a_rec_ptr_m1"][im, it] = float(metrics["a_rec_ptr_avg"][1])
            out["j_arrow_by_m"][im, it, :] = np.asarray(metrics["j_arrow_by_m"], dtype=np.float64)

    out["wdw_residuals"] = np.asarray(
        [pw_hom.wdw_constraint_residual(), pw_hyb.wdw_constraint_residual(), pw_scr.wdw_constraint_residual()],
        dtype=np.float64,
    )
    return out


# =============================================================================
# 4. Experiment A2: multi-seed ensemble robustness
# =============================================================================


def _run_one_ensemble_family(
    family: str,
    seeds: Sequence[int],
    n_env: int,
    tau_grid: np.ndarray,
    tau_opt: float,
    delta: float,
) -> Dict[str, np.ndarray]:
    r"""Evaluate one random-Hamiltonian family over independent seeds and clock times."""
    psi0 = core.build_product_initial_state(n_env)
    n_seed = len(seeds)
    n_tau = int(tau_grid.size)
    data = np.zeros((n_seed, n_tau, len(METRIC_NAMES)), dtype=np.float64)
    opt_ptr = np.zeros(n_seed, dtype=np.float64)
    opt_opt = np.zeros(n_seed, dtype=np.float64)
    opt_ravg_ptr = np.zeros(n_seed, dtype=np.float64)
    opt_ravg_opt = np.zeros(n_seed, dtype=np.float64)
    opt_rpack = np.zeros(n_seed, dtype=np.float64)

    for iseed, seed_value in enumerate(seeds):
        seed_int = int(seed_value)
        if family == "hee":
            h = core.build_h_broadcasting(n_env, inhomogeneous=True)
            h = h + 0.2 * core.build_h_ee(n_env, seed=seed_int)
        elif family == "scrambling":
            h = core.build_h_scrambling(n_env, seed=seed_int)
        else:
            raise ValueError("Unknown ensemble family: {}".format(family))

        pw = core.PageWoottersUniverse(h, psi0)
        for it, tau in enumerate(tau_grid):
            m = _get_metrics(pw.conditioned_state(float(tau)), n_env, delta, compute_opt=False)
            data[iseed, it, :] = _metric_vector(m)

        # Costly projective optimization is performed at one explicitly reported
        # representative positive-time slice, for every independent seed.
        m_opt = _get_metrics(pw.conditioned_state(float(tau_opt)), n_env, delta, compute_opt=True)
        opt_ptr[iseed] = float(m_opt["a_rec_ptr_avg"][1])
        opt_opt[iseed] = float(m_opt["a_rec_opt_avg"][1])
        opt_ravg_ptr[iseed] = float(m_opt["r_rec_avg_ptr"])
        opt_ravg_opt[iseed] = float(m_opt["r_rec_avg_opt"])
        opt_rpack[iseed] = float(m_opt["r_pack"])

    return {
        "metrics": data,
        "opt_a_rec_ptr_m1": opt_ptr,
        "opt_a_rec_opt_m1": opt_opt,
        "opt_r_rec_avg_ptr": opt_ravg_ptr,
        "opt_r_rec_avg_opt": opt_ravg_opt,
        "opt_r_pack": opt_rpack,
        "opt_gap_a_rec_opt_minus_ptr": opt_opt - opt_ptr,
        "opt_gap_r_rec_avg_opt_minus_ptr": opt_ravg_opt - opt_ravg_ptr,
    }


def run_ensemble_experiment(
    n_env: int,
    tau_grid: np.ndarray,
    tau_opt: float,
    n_ensemble: int,
    seed: int,
    delta: float,
    n_boot: int,
) -> Dict[str, np.ndarray]:
    r"""Run independent H_EE and H_scr ensembles and paired-seed bootstrap intervals."""
    if n_ensemble < 2:
        raise ValueError("n_ensemble must be >= 2.")
    seeds_ee = np.asarray([seed + 1000 + k for k in range(n_ensemble)], dtype=np.int64)
    seeds_scr = np.asarray([seed + 2000 + k for k in range(n_ensemble)], dtype=np.int64)
    ee = _run_one_ensemble_family("hee", seeds_ee, n_env, tau_grid, tau_opt, delta)
    scr = _run_one_ensemble_family("scrambling", seeds_scr, n_env, tau_grid, tau_opt, delta)

    peak_idx = int(np.argmin(np.abs(np.asarray(tau_grid, dtype=np.float64) - 0.75)))
    peak_tau = float(tau_grid[peak_idx])

    rng = np.random.default_rng(seed + 9000)
    out: Dict[str, np.ndarray] = {
        "seeds_ee": seeds_ee,
        "seeds_scr": seeds_scr,
        "peak_tau_analyzed": np.asarray(peak_tau, dtype=np.float64),
        "metrics_ee": ee["metrics"],
        "metrics_scr": scr["metrics"],
        "opt_a_rec_ptr_m1_ee": ee["opt_a_rec_ptr_m1"],
        "opt_a_rec_opt_m1_ee": ee["opt_a_rec_opt_m1"],
        "opt_r_rec_avg_ptr_ee": ee["opt_r_rec_avg_ptr"],
        "opt_r_rec_avg_opt_ee": ee["opt_r_rec_avg_opt"],
        "opt_r_pack_ee": ee["opt_r_pack"],
        "opt_gap_a_rec_ee": ee["opt_gap_a_rec_opt_minus_ptr"],
        "opt_gap_r_avg_ee": ee["opt_gap_r_rec_avg_opt_minus_ptr"],
        "opt_a_rec_ptr_m1_scr": scr["opt_a_rec_ptr_m1"],
        "opt_a_rec_opt_m1_scr": scr["opt_a_rec_opt_m1"],
        "opt_r_rec_avg_ptr_scr": scr["opt_r_rec_avg_ptr"],
        "opt_r_rec_avg_opt_scr": scr["opt_r_rec_avg_opt"],
        "opt_r_pack_scr": scr["opt_r_pack"],
        "opt_gap_a_rec_scr": scr["opt_gap_a_rec_opt_minus_ptr"],
        "opt_gap_r_avg_scr": scr["opt_gap_r_rec_avg_opt_minus_ptr"],
    }

    # Metric indices in METRIC_NAMES: S, F, Xi, R_pack, R_avg, J, A_rec_ptr(m=1), R_pack-R_avg.
    for family_name, family_data in (("ee", ee), ("scr", scr)):
        metrics = family_data["metrics"]
        for metric_index, metric_key in (
            (6, "a_rec_ptr"),
            (3, "r_pack"),
            (4, "r_rec_avg_ptr"),
            (5, "j_arrow"),
            (2, "xi_buf"),
            (7, "r_pack_minus_r_avg"),
        ):
            mean, lo, hi = _bootstrap_mean_ci(metrics[:, :, metric_index], rng, n_boot=n_boot)
            out["{}_{}_mean".format(family_name, metric_key)] = mean
            out["{}_{}_ci_low".format(family_name, metric_key)] = lo
            out["{}_{}_ci_high".format(family_name, metric_key)] = hi
        for metric_key in (
            "opt_a_rec_ptr_m1",
            "opt_a_rec_opt_m1",
            "opt_r_rec_avg_ptr",
            "opt_r_rec_avg_opt",
            "opt_r_pack",
            "opt_gap_a_rec_opt_minus_ptr",
            "opt_gap_r_rec_avg_opt_minus_ptr",
        ):
            mean, lo, hi = _bootstrap_mean_ci(family_data[metric_key], rng, n_boot=n_boot)
            out["{}_{}_mean".format(family_name, metric_key)] = np.asarray(mean)
            out["{}_{}_ci_low".format(family_name, metric_key)] = np.asarray(lo)
            out["{}_{}_ci_high".format(family_name, metric_key)] = np.asarray(hi)

        per_seed_redundancy_gap = np.mean(metrics[:, :, 7], axis=1)
        gap_mean, gap_lo, gap_hi = _bootstrap_mean_ci(per_seed_redundancy_gap, rng, n_boot=n_boot)
        out["{}_r_pack_minus_r_avg_time_mean".format(family_name)] = np.asarray(gap_mean)
        out["{}_r_pack_minus_r_avg_time_ci_low".format(family_name)] = np.asarray(gap_lo)
        out["{}_r_pack_minus_r_avg_time_ci_high".format(family_name)] = np.asarray(gap_hi)

        per_seed_abs_gap = np.mean(np.abs(metrics[:, :, 7]), axis=1)
        abs_mean, abs_lo, abs_hi = _bootstrap_mean_ci(per_seed_abs_gap, rng, n_boot=n_boot)
        out["{}_abs_r_pack_minus_r_avg_time_mean".format(family_name)] = np.asarray(abs_mean)
        out["{}_abs_r_pack_minus_r_avg_time_ci_low".format(family_name)] = np.asarray(abs_lo)
        out["{}_abs_r_pack_minus_r_avg_time_ci_high".format(family_name)] = np.asarray(abs_hi)

        peak_diff = metrics[:, peak_idx, 7]
        p_mean, p_lo, p_hi = _bootstrap_mean_ci(peak_diff, rng, n_boot=n_boot)
        out["{}_peak_r_pack_minus_r_avg_mean".format(family_name)] = np.asarray(p_mean)
        out["{}_peak_r_pack_minus_r_avg_ci_low".format(family_name)] = np.asarray(p_lo)
        out["{}_peak_r_pack_minus_r_avg_ci_high".format(family_name)] = np.asarray(p_hi)
    return out


# =============================================================================
# 5. Experiment A3: 2D information-time-arrow phase diagram
# =============================================================================


def run_phase_diagram_experiment(
    n_env: int,
    lambda_grid: np.ndarray,
    tau_grid: np.ndarray,
    seed: int,
    delta: float,
) -> Dict[str, np.ndarray]:
    r"""Map J_arrow and Xi_buf over lambda_EE x relational clock time."""
    psi0 = core.build_product_initial_state(n_env)
    h_broad = core.build_h_broadcasting(n_env, inhomogeneous=True)
    h_ee = core.build_h_ee(n_env, seed=seed)
    shape = (int(lambda_grid.size), int(tau_grid.size))
    j_map = np.zeros(shape, dtype=np.float64)
    xi_map = np.zeros(shape, dtype=np.float64)
    r_pack_map = np.zeros(shape, dtype=np.float64)
    r_avg_map = np.zeros(shape, dtype=np.float64)
    a_ptr_map = np.zeros(shape, dtype=np.float64)

    for il, lam in enumerate(lambda_grid):
        pw = core.PageWoottersUniverse(h_broad + float(lam) * h_ee, psi0)
        for it, tau in enumerate(tau_grid):
            m = _get_metrics(pw.conditioned_state(float(tau)), n_env, delta, compute_opt=False)
            j_map[il, it] = float(m["j_arrow_m1"])
            xi_map[il, it] = float(m["xi_buf"])
            r_pack_map[il, it] = float(m["r_pack"])
            r_avg_map[il, it] = float(m["r_rec_avg_ptr"])
            a_ptr_map[il, it] = float(m["a_rec_ptr_avg"][1])

    # Data-derived candidate ridge: for every active tau (max_lambda J > 0), select
    # the lambda maximizing J. Inactive columns (J == 0 everywhere) are masked to NaN
    # so argmax tie-breaking does not pull the ridge spuriously down to lambda=0.
    max_j_per_tau = np.max(j_map, axis=0)
    ridge_valid = max_j_per_tau > 0.0
    ridge_idx = np.argmax(j_map, axis=0)
    ridge_lambda = np.where(
        ridge_valid,
        np.asarray(lambda_grid, dtype=np.float64)[ridge_idx],
        np.nan,
    )
    ridge_j = max_j_per_tau
    ridge_xi = np.where(
        ridge_valid,
        xi_map[ridge_idx, np.arange(tau_grid.size)],
        np.nan,
    )
    global_max_index = np.asarray(np.unravel_index(int(np.argmax(j_map)), j_map.shape), dtype=np.int64)
    global_max_on_lambda_edge = bool(global_max_index[0] == 0 or global_max_index[0] == lambda_grid.size - 1)
    return {
        "lambda_grid": np.asarray(lambda_grid, dtype=np.float64),
        "tau_grid": np.asarray(tau_grid, dtype=np.float64),
        "j_map": j_map,
        "xi_map": xi_map,
        "r_pack_map": r_pack_map,
        "r_avg_map": r_avg_map,
        "a_ptr_m1_map": a_ptr_map,
        "ridge_valid": np.asarray(ridge_valid, dtype=np.bool_),
        "ridge_lambda": ridge_lambda,
        "ridge_j": ridge_j,
        "ridge_xi": ridge_xi,
        "global_max_index": global_max_index,
        "global_max_on_lambda_edge": np.asarray(global_max_on_lambda_edge, dtype=np.bool_),
    }


# =============================================================================
# 6. Experiment A4: finite Peres clock and Magnus / pulse-width scaling
# =============================================================================


def run_peres_clock_experiment(
    n_env: int,
    seed: int,
    tau_c: float = 1.0,
    dt_clock: float = 0.25,
) -> Dict[str, np.ndarray]:
    r"""Measure finite-dimensional Peres-clock infidelity and WDW quantization residual."""
    psi0 = core.build_product_initial_state(n_env)
    h = core.build_h_broadcasting(n_env, inhomogeneous=True) + 0.2 * core.build_h_ee(n_env, seed=seed)
    pw = core.PageWoottersUniverse(h, psi0)
    d_values = np.asarray([21, 41, 81, 161, 321, 641, 1281], dtype=np.int64)
    psi_exact = pw.conditioned_state(float(tau_c))
    infidelity = np.zeros(d_values.size, dtype=np.float64)
    wdw_residual = np.zeros(d_values.size, dtype=np.float64)
    for i, d_clock in enumerate(d_values):
        psi_peres, residual = pw.finite_peres_clock_state(float(tau_c), int(d_clock), float(dt_clock))
        overlap = abs(complex(np.vdot(psi_exact, psi_peres))) ** 2
        infidelity[i] = max(0.0, 1.0 - float(overlap))
        wdw_residual[i] = float(residual)
    return {
        "d_clock": d_values,
        "tau_c": np.asarray(float(tau_c)),
        "dt_clock": np.asarray(float(dt_clock)),
        "infidelity": infidelity,
        "wdw_residual": wdw_residual,
    }


def run_magnus_experiment(
    n_env: int,
    seed: int,
) -> Dict[str, np.ndarray]:
    r"""Scan core CPMG residuals over pulse count, bath coupling and buffer duration."""
    lambda_values = np.asarray([0.05, 0.10, 0.20, 0.40], dtype=np.float64)
    t_values = np.asarray([1.0, 2.0, 4.0], dtype=np.float64)
    pulse_values = np.asarray([4, 8, 16, 32, 64], dtype=np.int64)
    shape = (lambda_values.size, t_values.size, pulse_values.size)
    eps_f = np.zeros(shape, dtype=np.float64)
    s_s = np.zeros(shape, dtype=np.float64)
    eps_op = np.zeros(shape, dtype=np.float64)
    for il, lam in enumerate(lambda_values):
        for it, t_buf in enumerate(t_values):
            for ip, n_pulses in enumerate(pulse_values):
                result = core.cpmg_magnus_residuals(
                    n_env,
                    lam=float(lam),
                    t_buf=float(t_buf),
                    n_pulses=int(n_pulses),
                    seed_ee=seed,
                )
                eps_f[il, it, ip] = float(result["eps_F"])
                s_s[il, it, ip] = float(result["S_S"])
                eps_op[il, it, ip] = float(result["eps_op"])

    slopes_f = np.zeros((lambda_values.size, t_values.size), dtype=np.float64)
    slopes_op = np.zeros_like(slopes_f)
    idx16 = int(np.where(pulse_values == 16)[0][0])
    idx32 = int(np.where(pulse_values == 32)[0][0])
    ratio_op_16_to_32 = eps_op[:, :, idx16] / np.maximum(eps_op[:, :, idx32], 1.0e-30)
    ratio_f_16_to_32 = eps_f[:, :, idx16] / np.maximum(eps_f[:, :, idx32], 1.0e-30)
    for il in range(lambda_values.size):
        for it in range(t_values.size):
            slopes_f[il, it] = _safe_log_slope(pulse_values, eps_f[il, it, :])
            slopes_op[il, it] = _safe_log_slope(pulse_values, eps_op[il, it, :])
    return {
        "lambda_values": lambda_values,
        "t_values": t_values,
        "pulse_values": pulse_values,
        "eps_F": eps_f,
        "S_S": s_s,
        "eps_op": eps_op,
        "slope_eps_F_vs_Np": slopes_f,
        "slope_eps_op_vs_Np": slopes_op,
        "ratio_eps_op_Np16_to_32": ratio_op_16_to_32,
        "ratio_eps_F_Np16_to_32": ratio_f_16_to_32,
    }


def run_finite_pulse_experiment(
    n_env: int,
    seed: int,
    lam: float = 0.2,
    t_buf: float = 2.0,
) -> Dict[str, np.ndarray]:
    r"""Compare finite-width CPMG pulses and a standard four-pulse XYXY cycle."""
    pulse_values = np.asarray([4, 8, 16, 32, 64], dtype=np.int64)
    pulse_fraction = 0.05
    cpmg_eps_op = np.zeros(pulse_values.size, dtype=np.float64)
    cpmg_eps_f = np.zeros(pulse_values.size, dtype=np.float64)
    cpmg_entropy = np.zeros(pulse_values.size, dtype=np.float64)
    for i, n_pulses in enumerate(pulse_values):
        result = finite_pulse_decoupling_residuals(
            n_env,
            lam,
            t_buf,
            ["x"] * int(n_pulses),
            pulse_fraction=pulse_fraction,
            seed_ee=seed,
        )
        cpmg_eps_op[i] = result["eps_op"]
        cpmg_eps_f[i] = result["eps_F"]
        cpmg_entropy[i] = result["S_S"]

    xy_fraction_grid = np.asarray([0.01, 0.025, 0.05, 0.10], dtype=np.float64)
    xy_eps_op = np.zeros(xy_fraction_grid.size, dtype=np.float64)
    xy_eps_f = np.zeros(xy_fraction_grid.size, dtype=np.float64)
    xy_entropy = np.zeros(xy_fraction_grid.size, dtype=np.float64)
    for i, fraction in enumerate(xy_fraction_grid):
        result = finite_pulse_decoupling_residuals(
            n_env,
            lam,
            t_buf,
            ["x", "y", "x", "y"],
            pulse_fraction=float(fraction),
            seed_ee=seed,
        )
        xy_eps_op[i] = result["eps_op"]
        xy_eps_f[i] = result["eps_F"]
        xy_entropy[i] = result["S_S"]

    return {
        "pulse_values": pulse_values,
        "pulse_fraction": np.asarray(pulse_fraction),
        "cpmg_eps_op": cpmg_eps_op,
        "cpmg_eps_F": cpmg_eps_f,
        "cpmg_S_S": cpmg_entropy,
        "xy4_pulse_fraction": xy_fraction_grid,
        "xy4_eps_op": xy_eps_op,
        "xy4_eps_F": xy_eps_f,
        "xy4_S_S": xy_entropy,
        "xy4_axes": np.asarray(["x", "y", "x", "y"], dtype="U1"),
    }


# =============================================================================
# 7. A5: automated regression / invariance tests
# =============================================================================


def run_unit_tests(n_env: int = 4, seed: int = 20261130, delta: float = 0.1) -> Dict[str, Tuple[bool, str]]:
    r"""Run regression tests for Janus symmetry, CPMG control and numerical invariants."""
    tests: Dict[str, Tuple[bool, str]] = {}
    psi0 = core.build_product_initial_state(n_env)
    h_broad = core.build_h_broadcasting(n_env, inhomogeneous=True)
    h_ee_a = core.build_h_ee(n_env, seed=seed)
    h_ee_b = core.build_h_ee(n_env, seed=seed)
    h_hyb = h_broad + 0.2 * h_ee_a
    h_scr = core.build_h_scrambling(n_env, seed=seed + 1)
    tau = 0.731
    tol = 2.0e-10

    same_seed_err = float(np.linalg.norm(h_ee_a - h_ee_b))
    tests["A5_seed_reproducibility"] = (
        same_seed_err == 0.0,
        "same-seed H_EE difference={:.3e}".format(same_seed_err),
    )

    pw = core.PageWoottersUniverse(h_hyb, psi0)
    wdw_res = float(pw.wdw_constraint_residual())
    tests["A5_static_PW_WDW_constraint"] = (
        wdw_res < 1.0e-11,
        "WDW constraint residual={:.3e}".format(wdw_res),
    )

    m_pos = _get_metrics(pw.conditioned_state(+tau), n_env, delta, compute_opt=False)
    m_neg = _get_metrics(pw.conditioned_state(-tau), n_env, delta, compute_opt=False)
    janus_errors = [
        abs(float(m_pos["S_S"]) - float(m_neg["S_S"])),
        abs(float(m_pos["F"]) - float(m_neg["F"])),
        abs(float(m_pos["xi_buf"]) - float(m_neg["xi_buf"])),
        abs(float(m_pos["j_arrow_m1"]) - float(m_neg["j_arrow_m1"])),
        abs(float(m_pos["r_pack"]) - float(m_neg["r_pack"])),
    ]
    janus_err = max(janus_errors)
    tests["A5_static_PW_Janus_symmetry"] = (
        janus_err < tol,
        "max metric reflection error={:.3e}".format(janus_err),
    )

    iq_pos = cpmg_controlled_state(h_hyb, psi0, +tau, n_env, n_pulses=8)
    iq_neg = cpmg_controlled_state(h_hyb, psi0, -tau, n_env, n_pulses=8)
    mi_pos = _get_metrics(iq_pos, n_env, delta, compute_opt=False)
    mi_neg = _get_metrics(iq_neg, n_env, delta, compute_opt=False)
    iq_err = max(
        abs(float(mi_pos["S_S"]) - float(mi_neg["S_S"])),
        abs(float(mi_pos["F"]) - float(mi_neg["F"])),
        abs(float(mi_pos["xi_buf"]) - float(mi_neg["xi_buf"])),
        abs(float(mi_pos["j_arrow_m1"]) - float(mi_neg["j_arrow_m1"])),
        abs(float(mi_pos["r_pack"]) - float(mi_neg["r_pack"])),
    )
    tests["A5_IQDC_CPMG_Janus_symmetry"] = (
        iq_err < tol,
        "max metric reflection error={:.3e}".format(iq_err),
    )

    finite_pos = finite_pulse_decoupling_residuals(
        n_env, 0.2, +1.25, ["x"] * 8, pulse_fraction=0.05, seed_ee=seed
    )
    finite_neg = finite_pulse_decoupling_residuals(
        n_env, 0.2, -1.25, ["x"] * 8, pulse_fraction=0.05, seed_ee=seed
    )
    finite_err = max(
        abs(finite_pos["eps_op"] - finite_neg["eps_op"]),
        abs(finite_pos["eps_F"] - finite_neg["eps_F"]),
        abs(finite_pos["S_S"] - finite_neg["S_S"]),
    )
    tests["A5_finite_pulse_time_reversal"] = (
        finite_err < 5.0e-9,
        "finite-width CPMG residual reflection error={:.3e}".format(finite_err),
    )

    # Pointer information cannot exceed the projectively optimized value.
    # Tested on both H_hyb (near pointer optimum) and scrambling (positive gap).
    small_opt = _get_metrics(pw.conditioned_state(0.9), n_env, delta, compute_opt=True)
    pw_scr = core.PageWoottersUniverse(h_scr, psi0)
    scr_opt = _get_metrics(pw_scr.conditioned_state(1.5), n_env, delta, compute_opt=True)
    ptr_gap = max(
        float(np.max(small_opt["a_rec_ptr_avg"] - small_opt["a_rec_opt_avg"])),
        float(np.max(scr_opt["a_rec_ptr_avg"] - scr_opt["a_rec_opt_avg"])),
    )
    scr_gain = float(scr_opt["a_rec_opt_avg"][1] - scr_opt["a_rec_ptr_avg"][1])
    tests["A5_pointer_below_projective_optimum"] = (
        ptr_gap <= 1.0e-9 and scr_gain >= 0.0,
        "max(A_rec_ptr - A_rec_opt)={:.3e}, scr gain={:.3e}".format(ptr_gap, scr_gain),
    )

    xy4 = finite_pulse_decoupling_residuals(
        n_env, 0.2, 2.0, ["x", "y", "x", "y"], pulse_fraction=0.01, seed_ee=seed
    )
    xy_values = np.asarray([xy4["eps_op"], xy4["eps_F"], xy4["S_S"]], dtype=np.float64)
    xy_ok = bool(np.all(np.isfinite(xy_values)) and 0.0 <= xy4["eps_F"] <= 1.0 and xy4["eps_op"] < 0.1)
    tests["A5_finite_width_XY4_sanity"] = (
        xy_ok,
        "XY-4 eps_op={:.3e}, eps_F={:.3e}, S_S={:.3e} at 1% duty".format(*xy_values),
    )

    # The canonical order parameters must remain within their mathematical ranges.
    range_ok = (
        -1.0e-12 <= float(small_opt["xi_buf"]) <= 1.0 + 1.0e-12
        and -1.0e-12 <= float(small_opt["j_arrow_m1"]) <= 1.0 + 1.0e-12
        and int(small_opt["r_pack"]) >= 0
    )
    tests["A5_order_parameter_ranges"] = (
        range_ok,
        "Xi={:.6f}, J={:.6f}, R_pack={}".format(
            float(small_opt["xi_buf"]), float(small_opt["j_arrow_m1"]), int(small_opt["r_pack"])
        ),
    )

    # Finite clock convergence is checked in the sequence used by the core T5 gate.
    peres_pw = core.PageWoottersUniverse(h_hyb, psi0)
    psi_exact = peres_pw.conditioned_state(1.0)
    peres_infid = []
    for d_clock in (41, 161, 641):
        psi_p, _ = peres_pw.finite_peres_clock_state(1.0, d_clock, 0.25)
        peres_infid.append(max(0.0, 1.0 - abs(complex(np.vdot(psi_exact, psi_p))) ** 2))
    peres_ok = peres_infid[0] > peres_infid[1] > peres_infid[2]
    tests["A5_finite_Peres_convergence"] = (
        peres_ok,
        "infidelity d_C=41,161,641: ({:.3e}, {:.3e}, {:.3e})".format(*peres_infid),
    )

    # Verify a representative core Magnus call returns finite non-negative errors.
    mag = core.cpmg_magnus_residuals(n_env, lam=0.2, t_buf=2.0, n_pulses=16, seed_ee=seed)
    mag_values = np.asarray([mag["eps_F"], mag["S_S"], mag["eps_op"]], dtype=np.float64)
    mag_ok = bool(np.all(np.isfinite(mag_values)) and np.all(mag_values >= 0.0))
    tests["A5_core_Magnus_finite"] = (
        mag_ok,
        "eps_F={:.3e}, S_S={:.3e}, eps_op={:.3e}".format(*mag_values),
    )

    return tests


# =============================================================================
# 8. Publication figures
# =============================================================================


def make_figure_1(
    path: Path,
    tau_grid: np.ndarray,
    janus: Dict[str, np.ndarray],
    ensemble: Dict[str, np.ndarray],
    tau_ensemble: np.ndarray,
    tau_opt: float,
) -> None:
    r"""Create the 300-DPI Janus trajectories and multi-seed robustness figure."""
    fig, axes = plt.subplots(3, 2, figsize=(16.5, 14.0), constrained_layout=True)

    ax = axes[0, 0]
    for i, name in enumerate(MODEL_NAMES):
        ax.plot(tau_grid, janus["S_S"][i], linewidth=1.7, label=name)
    ax.set_title("Relational system entropy")
    ax.set_xlabel(r"Internal clock time $\tau_c$")
    ax.set_ylabel(r"$S(\rho_S)$ [bits]")
    ax.set_ylim(-0.04, 1.24)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.2, ncol=2, loc="upper center")

    ax = axes[0, 1]
    for i, name in enumerate(MODEL_NAMES):
        ax.plot(tau_grid, janus["xi_buf"][i], linewidth=1.7, label=name)
    ax.set_title(r"Coherence-record order parameter $\Xi_{\rm buf}$")
    ax.set_xlabel(r"Internal clock time $\tau_c$")
    ax.set_ylabel(r"$\Xi_{\rm buf}$")
    ax.set_ylim(-0.04, 1.26)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.2, ncol=2, loc="upper center")

    ax = axes[1, 0]
    for i, name in enumerate(MODEL_NAMES):
        line, = ax.plot(tau_grid, janus["r_pack"][i], linewidth=1.6, label=name + r" $R_\delta^{pack}$")
        ax.plot(
            tau_grid,
            janus["r_rec_avg_ptr"][i],
            linestyle="--",
            linewidth=1.2,
            color=line.get_color(),
            label=name + r" $R_\delta^{rec,avg}$",
        )
    r_max = max(5.0, float(np.max(janus["r_pack"])), float(np.max(janus["r_rec_avg_ptr"])))
    ax.set_title("Exact disjoint packing vs average-fragment redundancy")
    ax.set_xlabel(r"Internal clock time $\tau_c$")
    ax.set_ylabel("Redundancy")
    ax.set_ylim(-0.2, r_max + 1.6)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=6.5, ncol=2, loc="upper center")

    ax = axes[1, 1]
    for i, name in enumerate(MODEL_NAMES):
        ax.plot(tau_grid, janus["j_arrow_m1"][i], linewidth=1.7, label=name)
    ax.set_title(r"Local informational arrow $\mathcal{J}_{arrow}$ ($m_O=1$)")
    ax.set_xlabel(r"Internal clock time $\tau_c$")
    ax.set_ylabel(r"$\mathcal{J}_{arrow}$")
    ax.set_ylim(-0.04, 1.24)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.2, ncol=2, loc="upper center")

    ax = axes[2, 0]
    for family, label in (("ee", r"Random $H_{EE}$"), ("scr", r"Random $H_{scr}$")):
        mean = ensemble[family + "_a_rec_ptr_mean"]
        lo = ensemble[family + "_a_rec_ptr_ci_low"]
        hi = ensemble[family + "_a_rec_ptr_ci_high"]
        line, = ax.plot(tau_ensemble, mean, linewidth=1.8, label=label + r": $\mathcal{A}_{rec,ptr}$")
        ax.fill_between(tau_ensemble, lo, hi, color=line.get_color(), alpha=0.16)
        opt_mean = float(ensemble[family + "_opt_a_rec_opt_m1_mean"])
        opt_lo = float(ensemble[family + "_opt_a_rec_opt_m1_ci_low"])
        opt_hi = float(ensemble[family + "_opt_a_rec_opt_m1_ci_high"])
        ax.errorbar(
            [tau_opt], [opt_mean],
            yerr=[[opt_mean - opt_lo], [opt_hi - opt_mean]],
            fmt="s", markersize=5, capsize=3, color=line.get_color(),
            label=label + r": $\mathcal{{A}}_{{rec,opt}}$ at $\tau={:.2g}$".format(tau_opt),
        )
    ax.set_title(r"Ensemble accessibility: pointer vs optimized measurement")
    ax.set_xlabel(r"Internal clock time $\tau_c$")
    ax.set_ylabel(r"$\mathcal{A}_{rec}$, $m_O=1$")
    ax.set_ylim(-0.03, 1.18)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.0, ncol=2, loc="upper center")

    ax = axes[2, 1]
    for family, label in (("ee", r"Random $H_{EE}$"), ("scr", r"Random $H_{scr}$")):
        for metric, style, suffix in (
            ("r_pack", "-", r"$R_\delta^{pack}$"),
            ("r_rec_avg_ptr", "--", r"$R_\delta^{rec,avg}$"),
        ):
            mean = ensemble[family + "_" + metric + "_mean"]
            lo = ensemble[family + "_" + metric + "_ci_low"]
            hi = ensemble[family + "_" + metric + "_ci_high"]
            line, = ax.plot(tau_ensemble, mean, linestyle=style, linewidth=1.6, label=label + ": " + suffix)
            ax.fill_between(tau_ensemble, lo, hi, color=line.get_color(), alpha=0.12)
    ax.set_title("Multi-seed redundancy robustness (95% bootstrap CI)")
    ax.set_xlabel(r"Internal clock time $\tau_c$")
    ax.set_ylabel("Redundancy")
    ax.set_ylim(-0.2, 6.3)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.0, ncol=2, loc="upper center")

    fig.suptitle("UITF v0.6 — Relational Janus arrow and ensemble robustness", fontsize=15)
    fig.savefig(str(path), dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_figure_2(
    path: Path,
    phase: Dict[str, np.ndarray],
    peres: Dict[str, np.ndarray],
    magnus: Dict[str, np.ndarray],
    finite: Dict[str, np.ndarray],
) -> None:
    r"""Create the 300-DPI phase, finite-clock and dynamical-decoupling figure."""
    fig, axes = plt.subplots(3, 2, figsize=(16.5, 14.0), constrained_layout=True)
    lambda_grid = phase["lambda_grid"]
    tau_grid = phase["tau_grid"]

    ax = axes[0, 0]
    mesh = ax.pcolormesh(tau_grid, lambda_grid, phase["j_map"], shading="auto")
    fig.colorbar(mesh, ax=ax, label=r"$\mathcal{J}_{arrow}$")
    ax.plot(
        tau_grid,
        phase["ridge_lambda"],
        "k--",
        linewidth=1.2,
        marker=".",
        markersize=2.5,
        label=r"argmax over $\lambda$ ($\mathcal{J}>0$)",
    )
    ax.set_title(r"Information-time-arrow phase map: $\mathcal{J}_{arrow}$")
    ax.set_xlabel(r"Internal clock time $\tau_c$")
    ax.set_ylabel(r"Bath coupling $\lambda_{EE}$")
    ax.set_ylim(float(lambda_grid[0]), float(lambda_grid[-1]))
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    mesh = ax.pcolormesh(tau_grid, lambda_grid, phase["xi_map"], shading="auto")
    fig.colorbar(mesh, ax=ax, label=r"$\Xi_{buf}$")
    ax.plot(
        tau_grid,
        phase["ridge_lambda"],
        "k--",
        linewidth=1.2,
        marker=".",
        markersize=2.5,
        label=r"$\mathcal{J}_{arrow}$ ridge ($\mathcal{J}>0$)",
    )
    ax.set_title(r"Information-time-arrow phase map: $\Xi_{buf}$")
    ax.set_xlabel(r"Internal clock time $\tau_c$")
    ax.set_ylabel(r"Bath coupling $\lambda_{EE}$")
    ax.set_ylim(float(lambda_grid[0]), float(lambda_grid[-1]))
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    pidx = int(np.argmin(np.abs(magnus["lambda_values"] - 0.2)))
    tidx = int(np.argmin(np.abs(magnus["t_values"] - 2.0)))
    pulses = magnus["pulse_values"]
    ax.loglog(pulses, magnus["eps_op"][pidx, tidx], "o-", label=r"$\epsilon_{op}$")
    ax.loglog(pulses, magnus["eps_F"][pidx, tidx], "s-", label=r"$\epsilon_F$")
    ax.set_title(r"CPMG Magnus residuals ($\lambda=0.2$, $T_{buf}=2$)")
    ax.set_xlabel(r"Pulse number $N_p$")
    ax.set_ylabel("Residual")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    ax.loglog(peres["d_clock"], np.maximum(peres["infidelity"], 1.0e-18), "o-", label="Infidelity")
    ax.loglog(peres["d_clock"], np.maximum(peres["wdw_residual"], 1.0e-18), "s--", label="WDW quantization residual")
    ax.set_title("Finite Peres-clock convergence")
    ax.set_xlabel(r"Clock dimension $d_C$")
    ax.set_ylabel("Error / residual")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[2, 0]
    ax.loglog(finite["pulse_values"], np.maximum(finite["cpmg_eps_op"], 1.0e-18), "o-", label=r"$\epsilon_{op}$")
    ax.loglog(finite["pulse_values"], np.maximum(finite["cpmg_eps_F"], 1.0e-18), "s-", label=r"$\epsilon_F$")
    duty_pct = 100.0 * float(finite["pulse_fraction"])
    ax.set_title("Rectangular finite-width CPMG pulses ({:.0f}% duty fraction)".format(duty_pct))
    ax.set_xlabel(r"Pulse number $N_p$")
    ax.set_ylabel("Residual")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[2, 1]
    ax.loglog(finite["xy4_pulse_fraction"], np.maximum(finite["xy4_eps_op"], 1.0e-18), "o-", label=r"$\epsilon_{op}$")
    ax.loglog(finite["xy4_pulse_fraction"], np.maximum(finite["xy4_eps_F"], 1.0e-18), "s-", label=r"$\epsilon_F$")
    ax.set_title("Standard XY-4 (X-Y-X-Y): finite pulse-width sensitivity")
    ax.set_xlabel("Total pulse-time fraction")
    ax.set_ylabel("Residual")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8)

    fig.suptitle("UITF v0.6 — IRK phase structure, finite clock and Magnus diagnostics", fontsize=15)
    fig.savefig(str(path), dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 9. Reporting, export and main entry point
# =============================================================================


def _print_test_report(tests: Dict[str, Tuple[bool, str]]) -> bool:
    r"""Print the A5 PASS/FAIL table and return aggregate status."""
    print("\n" + "=" * 94)
    print("UITF v0.6 / PHASE 2 — A5 REGRESSION TESTS")
    print("=" * 94)
    for name, result in tests.items():
        ok, message = result
        print("[{}] {:38s} | {}".format("PASS" if ok else "FAIL", name, message))
    passed = sum(1 for ok, _ in tests.values() if ok)
    print("-" * 94)
    print("A5 SUMMARY: {}/{} PASSED".format(passed, len(tests)))
    print("=" * 94)
    return passed == len(tests)


def _export_results(
    out_path: Path,
    config: Dict[str, Any],
    tau_janus: np.ndarray,
    janus: Dict[str, np.ndarray],
    tau_ensemble: np.ndarray,
    ensemble: Dict[str, np.ndarray],
    phase: Dict[str, np.ndarray],
    peres: Dict[str, np.ndarray],
    magnus: Dict[str, np.ndarray],
    finite: Dict[str, np.ndarray],
    tests: Dict[str, Tuple[bool, str]],
    timings: Dict[str, float],
) -> None:
    r"""Write all numerical outputs, metadata, timings and test statuses to NPZ."""
    payload: Dict[str, Any] = {
        "schema_version": np.asarray("UITF-v0.6-phase2-1.1"),
        "model_names": np.asarray(MODEL_NAMES, dtype="U64"),
        "metric_names": np.asarray(METRIC_NAMES, dtype="U32"),
        "config_json": np.asarray(json.dumps(config, sort_keys=True)),
        "tau_janus": np.asarray(tau_janus, dtype=np.float64),
        "janus_wdw_residuals": janus["wdw_residuals"],
    }
    for key, value in janus.items():
        if key != "wdw_residuals":
            payload["janus_" + key] = np.asarray(value)
    payload["tau_ensemble"] = np.asarray(tau_ensemble, dtype=np.float64)
    for key, value in ensemble.items():
        payload["ensemble_" + key] = np.asarray(value)
    for key, value in phase.items():
        payload["phase_" + key] = np.asarray(value)
    for key, value in peres.items():
        payload["peres_" + key] = np.asarray(value)
    for key, value in magnus.items():
        payload["magnus_" + key] = np.asarray(value)
    for key, value in finite.items():
        payload["finite_pulse_" + key] = np.asarray(value)
    payload["test_names"] = np.asarray(list(tests.keys()), dtype="U64")
    payload["test_pass"] = np.asarray([bool(v[0]) for v in tests.values()], dtype=np.bool_)
    payload["test_messages"] = np.asarray([v[1] for v in tests.values()], dtype="U256")
    payload["timing_names"] = np.asarray(list(timings.keys()), dtype="U32")
    payload["timing_seconds"] = np.asarray(list(timings.values()), dtype=np.float64)
    np.savez_compressed(str(out_path), **payload)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    r"""Parse command-line options for full and reduced test runs."""
    parser = argparse.ArgumentParser(description="UITF v0.6 relational information-arrow simulation")
    parser.add_argument("--outdir", default=".", help="Output directory for NPZ and PNG files")
    parser.add_argument("--seed", type=int, default=20261130, help="Base deterministic random seed")
    parser.add_argument("--n-env", type=int, default=5, help="Number of environment qubits (core baseline: 5)")
    parser.add_argument("--ensemble-seeds", type=int, default=12, help="Independent seeds per ensemble family")
    parser.add_argument("--bootstrap", type=int, default=5000, help="Bootstrap resamples for 95%% confidence intervals")
    parser.add_argument("--janus-points", type=int, default=61, help="A1 time-grid points; must be odd")
    parser.add_argument("--ensemble-points", type=int, default=25, help="A2 ensemble time-grid points; must be odd")
    parser.add_argument("--phase-points", type=int, default=61, help="A3 time-grid points; must be odd")
    parser.add_argument("--phase-lambdas", type=int, default=61, help="A3 lambda-grid points")
    parser.add_argument("--lambda-max", type=float, default=6.0, help="Upper lambda_EE boundary for A3")
    parser.add_argument("--quick", action="store_true", help="Run a smaller smoke-test configuration")
    args = parser.parse_args(argv)
    if args.quick:
        args.n_env = min(args.n_env, 4)
        args.ensemble_seeds = min(args.ensemble_seeds, 3)
        args.bootstrap = min(max(args.bootstrap, 300), 500)
        args.janus_points = 13
        args.ensemble_points = 7
        args.phase_points = 9
        args.phase_lambdas = 5
    if args.n_env < 3:
        parser.error("--n-env must be >= 3 for meaningful fragment redundancy tests")
    if args.ensemble_seeds < 2:
        parser.error("--ensemble-seeds must be >= 2")
    for name in ("janus_points", "ensemble_points", "phase_points"):
        value = int(getattr(args, name))
        if value < 3 or value % 2 == 0:
            parser.error("--{} must be an odd integer >= 3".format(name.replace("_", "-")))
    if args.phase_lambdas < 3:
        parser.error("--phase-lambdas must be >= 3")
    if args.lambda_max <= 0.0:
        parser.error("--lambda-max must be > 0")
    if args.bootstrap < 100:
        parser.error("--bootstrap must be >= 100")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    r"""Run tests, experiments, publication plots and compressed numerical export."""
    args = parse_args(argv)
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    seed = int(args.seed)
    n_env = int(args.n_env)
    delta = 0.1

    print("UITF v0.6 / Phase 2")
    print("Python: {}".format(sys.version.split()[0]))
    print("NumPy: {} | SciPy: {} | Matplotlib: {}".format(np.__version__, scipy.__version__, matplotlib.__version__))
    print("n_env={} | delta={} | base_seed={} | ensemble_seeds={} | bootstrap={}".format(
        n_env, delta, seed, args.ensemble_seeds, args.bootstrap
    ))
    print("Output directory: {}".format(outdir))

    total_start = time.perf_counter()
    timings: Dict[str, float] = {}

    t0 = time.perf_counter()
    tests = run_unit_tests(n_env=min(n_env, 4), seed=seed, delta=delta)
    timings["A5_unit_tests"] = time.perf_counter() - t0
    tests_ok = _print_test_report(tests)

    tau_janus = np.linspace(-3.0, 3.0, int(args.janus_points), dtype=np.float64)
    t0 = time.perf_counter()
    janus = run_janus_experiment(n_env, tau_janus, delta, seed)
    timings["A1_janus_four_regimes"] = time.perf_counter() - t0

    max_wdw_res = float(np.max(janus["wdw_residuals"]))
    if not math.isfinite(max_wdw_res) or max_wdw_res >= 1.0e-10:
        raise FloatingPointError("A1 WDW constraint residual exceeded tolerance: {:.3e}".format(max_wdw_res))

    tau_ensemble = np.linspace(-3.0, 3.0, int(args.ensemble_points), dtype=np.float64)
    tau_opt = 1.5
    if not np.any(np.isclose(tau_ensemble, tau_opt)):
        raise ValueError("tau_opt={} must coincide with a point on tau_ensemble.".format(tau_opt))
    t0 = time.perf_counter()
    ensemble = run_ensemble_experiment(
        n_env=n_env,
        tau_grid=tau_ensemble,
        tau_opt=tau_opt,
        n_ensemble=int(args.ensemble_seeds),
        seed=seed,
        delta=delta,
        n_boot=int(args.bootstrap),
    )
    timings["A2_multi_seed_ensemble"] = time.perf_counter() - t0

    lambda_grid = np.linspace(0.0, float(args.lambda_max), int(args.phase_lambdas), dtype=np.float64)
    tau_phase = np.linspace(-3.0, 3.0, int(args.phase_points), dtype=np.float64)
    t0 = time.perf_counter()
    phase = run_phase_diagram_experiment(n_env, lambda_grid, tau_phase, seed, delta)
    timings["A3_phase_diagram"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    peres = run_peres_clock_experiment(n_env, seed)
    magnus = run_magnus_experiment(n_env, seed)
    finite = run_finite_pulse_experiment(n_env, seed)
    timings["A4_peres_magnus_finite_pulses"] = time.perf_counter() - t0

    # Final numerical hygiene check before writing results.
    valid_ridge = np.asarray(phase["ridge_valid"], dtype=bool)
    for group_name, group in (("janus", janus), ("ensemble", ensemble), ("phase", phase), ("peres", peres), ("magnus", magnus), ("finite", finite)):
        for key, value in group.items():
            arr = np.asarray(value)
            if group_name == "phase" and key in ("ridge_lambda", "ridge_xi"):
                _assert_finite(group_name + "." + key, arr[valid_ridge])
            elif np.issubdtype(arr.dtype, np.number):
                _assert_finite(group_name + "." + key, arr)

    fig1_path = outdir / "uitf_v06_fig1_janus_arrow.png"
    fig2_path = outdir / "uitf_v06_fig2_phase_magnus.png"
    npz_path = outdir / "uitf_v06_results.npz"

    t0 = time.perf_counter()
    make_figure_1(fig1_path, tau_janus, janus, ensemble, tau_ensemble, tau_opt)
    make_figure_2(fig2_path, phase, peres, magnus, finite)
    timings["publication_figures_300dpi"] = time.perf_counter() - t0

    config = {
        "version": "UITF v0.6 / Phase 2",
        "n_env": n_env,
        "delta": delta,
        "base_seed": seed,
        "ensemble_seeds_per_family": int(args.ensemble_seeds),
        "bootstrap_resamples": int(args.bootstrap),
        "confidence_level": 0.95,
        "tau_janus_range": [-3.0, 3.0],
        "tau_ensemble_range": [-3.0, 3.0],
        "tau_opt_projective_measurement": tau_opt,
        "lambda_EE_range": [0.0, float(args.lambda_max)],
        "observer_horizon_m_O": 1,
        "pointer_entropy_h_ptr_bits": 1.0,
        "iqdc_pulses_A1": 8,
        "finite_pulse_fraction_CPMG": float(finite["pulse_fraction"]),
        "xy4_order": "X-Y-X-Y",
        "experiment_taxonomy": {
            "A1_Janus_trajectories": "MOD",
            "A2_multi_seed_ensemble": "MOD",
            "A3_lambda_tau_phase_map": "MOD",
            "A4_finite_Peres_clock": "VERIF",
            "A4_CPMG_Magnus_scaling": "VERIF/MOD",
            "A4_finite_pulse_CPMG_XY4": "MOD",
            "A5_regression_suite": "AZON/VERIF/MOD",
        },
        "verification_categories": ["AZON", "VERIF", "MOD", "EMP"],
        "note": "A1-A4 are numerical model studies; no external empirical data are ingested in Phase 2. The driven IQDC CPMG trajectory is a clock-synchronous control protocol, not an exact static Page-Wootters history state.",
    }
    t0 = time.perf_counter()
    _export_results(npz_path, config, tau_janus, janus, tau_ensemble, ensemble, phase, peres, magnus, finite, tests, timings)
    timings["npz_export"] = time.perf_counter() - t0

    total_elapsed = time.perf_counter() - total_start
    print("\n" + "=" * 94)
    print("UITF v0.6 / PHASE 2 — EXPERIMENT SUMMARY")
    print("=" * 94)
    for name, elapsed in timings.items():
        print("{:34s} {:9.3f} s".format(name, elapsed))
    print("TOTAL (including export):          {:9.3f} s".format(total_elapsed))
    print("\nA1 static PW WDW constraint max residual: {:.3e}".format(max_wdw_res))
    peak_tau = float(ensemble["peak_tau_analyzed"])
    print("\nA2 projective comparison at tau_c={:.3f} (and peak slice tau_c={:.3f}):".format(tau_opt, peak_tau))
    for family, label in (("ee", "H_EE ensemble"), ("scr", "H_scr ensemble")):
        ptr = float(ensemble[family + "_opt_a_rec_ptr_m1_mean"])
        opt = float(ensemble[family + "_opt_a_rec_opt_m1_mean"])
        gap_mean = float(ensemble[family + "_opt_gap_a_rec_opt_minus_ptr_mean"])
        gap_lo = float(ensemble[family + "_opt_gap_a_rec_opt_minus_ptr_ci_low"])
        gap_hi = float(ensemble[family + "_opt_gap_a_rec_opt_minus_ptr_ci_high"])
        r_gap_mean = float(ensemble[family + "_opt_gap_r_rec_avg_opt_minus_ptr_mean"])
        r_gap_lo = float(ensemble[family + "_opt_gap_r_rec_avg_opt_minus_ptr_ci_low"])
        r_gap_hi = float(ensemble[family + "_opt_gap_r_rec_avg_opt_minus_ptr_ci_high"])
        print("  {}: A_rec,ptr={:.6f}, A_rec,opt={:.6f}; paired Delta A={:.6f} [{:.6f}, {:.6f}]".format(label, ptr, opt, gap_mean, gap_lo, gap_hi))
        print("      paired Delta R_rec,avg(opt-ptr)={:.6f} [{:.6f}, {:.6f}]".format(r_gap_mean, r_gap_lo, r_gap_hi))
        r_pack_gap = float(ensemble[family + "_r_pack_minus_r_avg_time_mean"])
        r_pack_gap_lo = float(ensemble[family + "_r_pack_minus_r_avg_time_ci_low"])
        r_pack_gap_hi = float(ensemble[family + "_r_pack_minus_r_avg_time_ci_high"])
        print("      signed time-mean (R_pack - R_rec,avg)={:.6f} [{:.6f}, {:.6f}]".format(r_pack_gap, r_pack_gap_lo, r_pack_gap_hi))
        abs_gap = float(ensemble[family + "_abs_r_pack_minus_r_avg_time_mean"])
        abs_gap_lo = float(ensemble[family + "_abs_r_pack_minus_r_avg_time_ci_low"])
        abs_gap_hi = float(ensemble[family + "_abs_r_pack_minus_r_avg_time_ci_high"])
        print("      abs time-mean |R_pack - R_rec,avg|={:.6f} [{:.6f}, {:.6f}]".format(abs_gap, abs_gap_lo, abs_gap_hi))
        pk_gap = float(ensemble[family + "_peak_r_pack_minus_r_avg_mean"])
        pk_gap_lo = float(ensemble[family + "_peak_r_pack_minus_r_avg_ci_low"])
        pk_gap_hi = float(ensemble[family + "_peak_r_pack_minus_r_avg_ci_high"])
        print("      peak tau={:.3f} (R_pack - R_rec,avg)={:.6f} [{:.6f}, {:.6f}]".format(peak_tau, pk_gap, pk_gap_lo, pk_gap_hi))
    print("\nA3 candidate maximum-J ridge (active J>0 slices: {}/{}):".format(int(np.count_nonzero(valid_ridge)), valid_ridge.size))
    if np.any(valid_ridge):
        print("  lambda_EE range on active ridge: [{:.3f}, {:.3f}]".format(
            float(np.min(phase["ridge_lambda"][valid_ridge])),
            float(np.max(phase["ridge_lambda"][valid_ridge])),
        ))
        print("  Xi_buf range on active ridge: [{:.6f}, {:.6f}]".format(
            float(np.min(phase["ridge_xi"][valid_ridge])),
            float(np.max(phase["ridge_xi"][valid_ridge])),
        ))
    max_ij = np.unravel_index(int(np.argmax(phase["j_map"])), phase["j_map"].shape)
    print("  global grid maximum: J={:.6f} at lambda_EE={:.3f}, tau_c={:.3f}; Xi={:.6f}".format(
        float(phase["j_map"][max_ij]), float(phase["lambda_grid"][max_ij[0]]),
        float(phase["tau_grid"][max_ij[1]]), float(phase["xi_map"][max_ij])
    ))
    if bool(phase["global_max_on_lambda_edge"]):
        print("  NOTE: maximum lies on the lambda_EE boundary (expected for SU(2)-invariant Heisenberg H_EE via Dicke spin-locking above lambda_EE ~ 4.5).")
    print("\nCPMG fitted log-log slopes (reference lambda=0.2, T_buf=2):")
    il = int(np.argmin(np.abs(magnus["lambda_values"] - 0.2)))
    it = int(np.argmin(np.abs(magnus["t_values"] - 2.0)))
    print("  eps_op slope vs Np: {:.4f} (Magnus target approximately -2)".format(float(magnus["slope_eps_op_vs_Np"][il, it])))
    print("  eps_F  slope vs Np: {:.4f} (Magnus target approximately -4)".format(float(magnus["slope_eps_F_vs_Np"][il, it])))
    print("  Np=16->32 ratios: eps_op={:.4f}x, eps_F={:.4f}x (expected approximately 4x / 16x)".format(
        float(magnus["ratio_eps_op_Np16_to_32"][il, it]),
        float(magnus["ratio_eps_F_Np16_to_32"][il, it]),
    ))
    print("\nOutputs:")
    for path in (npz_path, fig1_path, fig2_path):
        print("  {} ({:.2f} MiB)".format(path, path.stat().st_size / (1024.0 * 1024.0)))
    print("=" * 94)

    return 0 if tests_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
