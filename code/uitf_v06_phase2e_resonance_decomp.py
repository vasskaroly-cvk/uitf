from __future__ import annotations

"""UITF v0.6 / Phase 2e — Resonance-Resolved Ensemble Decomposition.

Decomposes the 40-seed N=5 ensemble (plus extended M=160 N=5 and M=40 N=6 cohorts)
into three physically derived spectral-gap classes across lambda in [5, 32]:
  G1. Non-resonant       (Delta_acc >= 2*g_bar / lambda_min)
  G2. Near-resonant      (2*g_bar / lambda_max <= Delta_acc < 2*g_bar / lambda_min)
  G3. Near-degenerate    (Delta_acc < 2*g_bar / lambda_max)

Measures per group: alpha_leak, L_exact / L_Dyson, Delta_acc, Gamma_pert,
fractional contribution C_g(lambda) to the ensemble mean, and leave-group-out
ablation slopes explaining the -0.656 ensemble-mean exponent.

Place beside uitf_v06_core.py and run:
    python uitf_v06_phase2e_resonance_decomp.py --outdir .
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
from scipy import linalg

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import uitf_v06_core as core


# =============================================================================
# 0. Low-level operators and 1st-order Dyson engine
# =============================================================================

_ID2 = np.eye(2, dtype=np.complex128)
_SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)


def _kron_list(ops: Sequence[np.ndarray]) -> np.ndarray:
    r"""Kronecker product of a sequence of 2x2 operators."""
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


def build_sx_total_env(n_env: int) -> np.ndarray:
    r"""Collective S_x = 0.5 * sum_k sigma_x^(E_k) on H_E."""
    dim_e = 2 ** n_env
    sx = np.zeros((dim_e, dim_e), dtype=np.complex128)
    for q in range(n_env):
        sx += 0.5 * _embed_1q(_SX, q, n_env)
    return sx


def build_delta_b_env(couplings: Sequence[float]) -> Tuple[np.ndarray, float]:
    r"""Build delta_B_E = sum_k (g_k - g_bar) sigma_x^(E_k) and return (delta_B_E, g_bar)."""
    n_env = len(couplings)
    dim_e = 2 ** n_env
    g_arr = np.asarray(couplings, dtype=np.float64)
    g_bar = float(np.mean(g_arr))
    db = np.zeros((dim_e, dim_e), dtype=np.complex128)
    for k, g_k in enumerate(g_arr):
        db += float(g_k - g_bar) * _embed_1q(_SX, k, n_env)
    return db, g_bar


def dicke_subspace_weight(psi_se: np.ndarray, dicke_basis: np.ndarray) -> float:
    r"""Compute w_sym = <psi | (I_S x P_sym) | psi>."""
    dim_e = dicke_basis.shape[1]
    psi_mat = np.asarray(psi_se, dtype=np.complex128).reshape(2, dim_e)
    proj = psi_mat @ dicke_basis.conj().T
    return float(np.sum(np.abs(proj) ** 2))


def _fit_power_law(x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    r"""Fit log10(y) = slope * log10(x) + intercept; return slope, R^2, and RMS log10 residual."""
    xx = np.asarray(x, dtype=np.float64)
    yy = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(xx) & np.isfinite(yy) & (xx > 0.0) & (yy > 1.0e-16)
    n_pts = int(np.count_nonzero(mask))
    if n_pts < 3:
        return {"n_pts": float(n_pts), "slope": float("nan"), "r2": float("nan"), "rms_log10": float("nan")}
    lx = np.log10(xx[mask])
    ly = np.log10(yy[mask])
    slope, intercept = np.polyfit(lx, ly, 1)
    pred = slope * lx + intercept
    res = ly - pred
    ss_res = float(np.sum(res ** 2))
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1.0e-18 else float("nan")
    return {"n_pts": float(n_pts), "slope": float(slope), "r2": float(r2), "rms_log10": float(np.sqrt(np.mean(res ** 2)))}


class BathPerturbationModel:
    r"""Simultaneous (H_E, S_x) eigenbasis for exact 1st-order Dyson leakage."""

    def __init__(
        self,
        n_env: int,
        seed: int,
        dicke_basis: np.ndarray,
        sx_e: np.ndarray,
        delta_b_e: np.ndarray,
        g_bar: float,
    ) -> None:
        dim_e = 2 ** n_env
        self.g_bar = float(g_bar)
        h_ee = core.build_h_ee(n_env, seed=seed)
        h_e = np.asarray(h_ee[:dim_e, :dim_e], dtype=np.complex128)
        evals_h, vecs_h = linalg.eigh(h_e)

        vecs_sim = np.zeros_like(vecs_h)
        start = 0
        while start < dim_e:
            end = start + 1
            while end < dim_e and abs(float(evals_h[end] - evals_h[start])) < 1.0e-8:
                end += 1
            block = vecs_h[:, start:end]
            if end - start == 1:
                vecs_sim[:, start:end] = block
            else:
                sx_sub = block.conj().T @ sx_e @ block
                _, u_sub = linalg.eigh(sx_sub)
                vecs_sim[:, start:end] = block @ u_sub
            start = end

        e_vals = np.real(np.diag(vecs_sim.conj().T @ h_e @ vecs_sim))
        mx_vals = np.real(np.diag(vecs_sim.conj().T @ sx_e @ vecs_sim))
        sym_weights = np.sum(np.abs(dicke_basis @ vecs_sim) ** 2, axis=0)
        sym_mask = sym_weights > 0.5
        out_mask = ~sym_mask

        self.e_sym = float(np.mean(e_vals[sym_mask]))
        self.mx_sym = mx_vals[sym_mask]
        self.e_out = e_vals[out_mask]
        self.mx_out = mx_vals[out_mask]
        v_sym = vecs_sim[:, sym_mask]
        v_out = vecs_sim[:, out_mask]

        self.d_sym = v_sym[0, :].conj()
        self.m_trans = v_out.conj().T @ delta_b_e @ v_sym

        gaps = np.abs(self.e_out - self.e_sym)
        c_a = np.linalg.norm(self.m_trans, axis=1)
        acc = c_a > 1.0e-10
        self.delta_acc = float(np.min(gaps[acc]))
        self.gamma_pert = float(np.sum((c_a[acc] ** 2) / (gaps[acc] ** 2)))

    def dyson_leakage(self, lam: float, tau_c: float) -> float:
        r"""1st-order time-dependent Dyson prediction for 1 - w_sym."""
        delta_e = (self.e_out - self.e_sym)[:, None]
        delta_mx = self.mx_out[:, None] - self.mx_sym[None, :]
        total_leak = 0.0
        for s_sign in (1.0, -1.0):
            omega = float(lam) * delta_e + 2.0 * s_sign * self.g_bar * delta_mx
            time_factor = float(tau_c) * np.exp(0.5j * omega * float(tau_c)) * np.sinc(omega * float(tau_c) / (2.0 * math.pi))
            amp_out = -1j * s_sign * np.sum(self.m_trans * time_factor * self.d_sym[None, :], axis=1)
            total_leak += 0.5 * float(np.sum(np.abs(amp_out) ** 2))
        return total_leak


# =============================================================================
# 1. Cohort simulation & resonance-resolved decomposition
# =============================================================================


GROUP_NAMES: Tuple[str, ...] = ("G1_non_resonant", "G2_near_resonant", "G3_near_degenerate")
GROUP_LABELS: Tuple[str, ...] = (
    "G1: Non-resonant",
    "G2: Near-resonant",
    "G3: Near-degenerate",
)


def simulate_cohort(
    n_env: int,
    n_seeds: int,
    seed_offset: int,
    base_seed: int = 20261130,
) -> Dict[str, Any]:
    r"""Simulate leakage and Dyson predictions across lambda in [5, 32] for a cohort of seeds."""
    couplings = core.INHOM_COUPLINGS[:n_env]
    seeds = np.asarray([base_seed + seed_offset + k for k in range(n_seeds)], dtype=np.int64)
    lambdas = np.linspace(5.0, 32.0, 28, dtype=np.float64)
    tau_grid = np.linspace(0.60, 1.00, 9, dtype=np.float64)
    idx_tau08 = int(np.argmin(np.abs(tau_grid - 0.80)))
    idx_lam6 = int(np.argmin(np.abs(lambdas - 6.0)))
    idx_lam32 = int(lambdas.size - 1)

    psi0 = core.build_product_initial_state(n_env)
    dicke = build_dicke_basis_env(n_env)
    sx_e = build_sx_total_env(n_env)
    delta_b_e, g_bar = build_delta_b_env(couplings)
    h_broad = core.build_h_broadcasting(n_env, inhomogeneous=True)

    delta_acc = np.zeros(n_seeds, dtype=np.float64)
    gamma_pert = np.zeros(n_seeds, dtype=np.float64)
    leak_tavg = np.zeros((n_seeds, lambdas.size), dtype=np.float64)
    dyson_tavg = np.zeros((n_seeds, lambdas.size), dtype=np.float64)
    leak_lam6_08 = np.zeros(n_seeds, dtype=np.float64)
    dyson_lam6_08 = np.zeros(n_seeds, dtype=np.float64)
    leak_lam32_08 = np.zeros(n_seeds, dtype=np.float64)
    dyson_lam32_08 = np.zeros(n_seeds, dtype=np.float64)

    seed_alpha_5_32 = np.zeros(n_seeds, dtype=np.float64)
    seed_r2_5_32 = np.zeros(n_seeds, dtype=np.float64)
    seed_alpha_5_16 = np.zeros(n_seeds, dtype=np.float64)
    seed_alpha_16_32 = np.zeros(n_seeds, dtype=np.float64)

    m_5_16 = (lambdas >= 5.0 - 1.0e-12) & (lambdas <= 16.0 + 1.0e-12)
    m_16_32 = (lambdas >= 16.0 - 1.0e-12) & (lambdas <= 32.0 + 1.0e-12)

    for iseed, s_val in enumerate(seeds):
        s_int = int(s_val)
        model = BathPerturbationModel(n_env, s_int, dicke, sx_e, delta_b_e, g_bar)
        delta_acc[iseed] = model.delta_acc
        gamma_pert[iseed] = model.gamma_pert
        leak_lam6_08[iseed] = 0.0
        dyson_lam6_08[iseed] = model.dyson_leakage(6.0, 0.8)
        dyson_lam32_08[iseed] = model.dyson_leakage(32.0, 0.8)

        h_ee = core.build_h_ee(n_env, seed=s_int)
        for il, lam in enumerate(lambdas):
            pw = core.PageWoottersUniverse(h_broad + float(lam) * h_ee, psi0)
            lks = []
            dys = []
            for it, tau in enumerate(tau_grid):
                psi = pw.conditioned_state(float(tau))
                lk = max(0.0, 1.0 - dicke_subspace_weight(psi, dicke))
                lks.append(lk)
                dys.append(model.dyson_leakage(float(lam), float(tau)))
                if il == idx_lam6 and it == idx_tau08:
                    leak_lam6_08[iseed] = lk
                if il == idx_lam32 and it == idx_tau08:
                    leak_lam32_08[iseed] = lk
            leak_tavg[iseed, il] = float(np.mean(lks))
            dyson_tavg[iseed, il] = float(np.mean(dys))

        f_all = _fit_power_law(lambdas, leak_tavg[iseed])
        f_lo = _fit_power_law(lambdas[m_5_16], leak_tavg[iseed, m_5_16])
        f_hi = _fit_power_law(lambdas[m_16_32], leak_tavg[iseed, m_16_32])
        seed_alpha_5_32[iseed] = f_all["slope"]
        seed_r2_5_32[iseed] = f_all["r2"]
        seed_alpha_5_16[iseed] = f_lo["slope"]
        seed_alpha_16_32[iseed] = f_hi["slope"]

    return {
        "n_env": n_env,
        "n_seeds": n_seeds,
        "g_bar": g_bar,
        "seeds": seeds,
        "lambdas": lambdas,
        "delta_acc": delta_acc,
        "gamma_pert": gamma_pert,
        "leak_tavg": leak_tavg,
        "dyson_tavg": dyson_tavg,
        "leak_lam6_08": leak_lam6_08,
        "dyson_lam6_08": dyson_lam6_08,
        "leak_lam32_08": leak_lam32_08,
        "dyson_lam32_08": dyson_lam32_08,
        "seed_alpha_5_32": seed_alpha_5_32,
        "seed_r2_5_32": seed_r2_5_32,
        "seed_alpha_5_16": seed_alpha_5_16,
        "seed_alpha_16_32": seed_alpha_16_32,
    }


def decompose_cohort(cohort: Dict[str, Any], max_seeds: Optional[int] = None) -> Dict[str, Any]:
    r"""Classify seeds into G1 (non-resonant), G2 (near-resonant), G3 (near-degenerate)
    using the exact Dyson frequency threshold Delta_acc vs 2*g_bar / lambda.
    """
    m_tot = int(cohort["n_seeds"]) if max_seeds is None else int(max_seeds)
    lambdas = cohort["lambdas"]
    g_bar = float(cohort["g_bar"])
    delta_lo = (2.0 * g_bar) / float(lambdas[-1])   # 2*g_bar / 32
    delta_hi = (2.0 * g_bar) / float(lambdas[0])    # 2*g_bar / 5

    delta_acc = cohort["delta_acc"][:m_tot]
    gamma_pert = cohort["gamma_pert"][:m_tot]
    leak_tavg = cohort["leak_tavg"][:m_tot]
    dyson_tavg = cohort["dyson_tavg"][:m_tot]

    ratio_6 = cohort["leak_lam6_08"][:m_tot] / np.maximum(cohort["dyson_lam6_08"][:m_tot], 1.0e-15)
    ratio_32 = cohort["leak_lam32_08"][:m_tot] / np.maximum(cohort["dyson_lam32_08"][:m_tot], 1.0e-15)
    ratio_tavg = np.mean(leak_tavg / np.maximum(dyson_tavg, 1.0e-15), axis=1)

    alpha_5_32 = cohort["seed_alpha_5_32"][:m_tot]
    alpha_5_16 = cohort["seed_alpha_5_16"][:m_tot]
    alpha_16_32 = cohort["seed_alpha_16_32"][:m_tot]

    g1 = delta_acc >= delta_hi
    g2 = (delta_acc >= delta_lo) & (delta_acc < delta_hi)
    g3 = delta_acc < delta_lo
    masks = {"G1_non_resonant": g1, "G2_near_resonant": g2, "G3_near_degenerate": g3}

    ens_mean_curve = np.mean(leak_tavg, axis=0)
    ens_med_curve = np.median(leak_tavg, axis=0)
    m_5_16 = (lambdas >= 5.0 - 1.0e-12) & (lambdas <= 16.0 + 1.0e-12)
    m_16_32 = (lambdas >= 16.0 - 1.0e-12) & (lambdas <= 32.0 + 1.0e-12)

    groups_out: Dict[str, Any] = {}
    contrib_matrix = np.zeros((3, lambdas.size), dtype=np.float64)
    for gi, gname in enumerate(GROUP_NAMES):
        mask = masks[gname]
        cnt = int(np.count_nonzero(mask))
        frac = float(cnt) / float(m_tot)
        if cnt > 0:
            g_mean_curve = np.mean(leak_tavg[mask], axis=0)
            contrib_curve = (frac * g_mean_curve) / np.maximum(ens_mean_curve, 1.0e-18)
            contrib_matrix[gi, :] = contrib_curve
            fit_all = _fit_power_law(lambdas, g_mean_curve)
            fit_lo = _fit_power_law(lambdas[m_5_16], g_mean_curve[m_5_16])
            fit_hi = _fit_power_law(lambdas[m_16_32], g_mean_curve[m_16_32])

            def _stats_summary(arr: np.ndarray) -> Dict[str, float]:
                sub = arr[mask]
                return {
                    "median": float(np.median(sub)),
                    "q25": float(np.quantile(sub, 0.25)),
                    "q75": float(np.quantile(sub, 0.75)),
                    "min": float(np.min(sub)),
                    "max": float(np.max(sub)),
                }

            groups_out[gname] = {
                "count": cnt,
                "fraction": frac,
                "mask": mask,
                "mean_curve": g_mean_curve,
                "contrib_curve": contrib_curve,
                "contrib_lam5": float(contrib_curve[0]),
                "contrib_lam10": float(contrib_curve[int(np.argmin(np.abs(lambdas - 10.0)))]),
                "contrib_lam16": float(contrib_curve[int(np.argmin(np.abs(lambdas - 16.0)))]),
                "contrib_lam32": float(contrib_curve[-1]),
                "contrib_integrated": float(np.sum(frac * g_mean_curve) / np.sum(ens_mean_curve)),
                "group_mean_alpha_5_32": fit_all["slope"],
                "group_mean_r2_5_32": fit_all["r2"],
                "group_mean_alpha_5_16": fit_lo["slope"],
                "group_mean_alpha_16_32": fit_hi["slope"],
                "seed_alpha_5_32": _stats_summary(alpha_5_32),
                "seed_alpha_5_16": _stats_summary(alpha_5_16),
                "seed_alpha_16_32": _stats_summary(alpha_16_32),
                "ratio_6": _stats_summary(ratio_6),
                "ratio_32": _stats_summary(ratio_32),
                "ratio_tavg": _stats_summary(ratio_tavg),
                "delta_acc": _stats_summary(delta_acc),
                "gamma_pert": _stats_summary(gamma_pert),
            }
        else:
            groups_out[gname] = {"count": 0, "fraction": 0.0, "mask": mask}

    # Ablation studies on the ensemble arithmetic mean.
    ablation: Dict[str, Any] = {}
    for ab_name, ab_mask in (
        ("all_G1_G2_G3", np.ones(m_tot, dtype=bool)),
        ("drop_G3_G1_G2", g1 | g2),
        ("drop_G2_G1_G3", g1 | g3),
        ("G1_only", g1),
        ("G2_G3_only", g2 | g3),
    ):
        if np.count_nonzero(ab_mask) > 0:
            curve = np.mean(leak_tavg[ab_mask], axis=0)
            f_all = _fit_power_law(lambdas, curve)
            f_lo = _fit_power_law(lambdas[m_5_16], curve[m_5_16])
            f_hi = _fit_power_law(lambdas[m_16_32], curve[m_16_32])
            ablation[ab_name] = {
                "count": int(np.count_nonzero(ab_mask)),
                "curve": curve,
                "alpha_5_32": f_all["slope"],
                "r2_5_32": f_all["r2"],
                "alpha_5_16": f_lo["slope"],
                "alpha_16_32": f_hi["slope"],
            }

    return {
        "n_env": int(cohort["n_env"]),
        "m_tot": m_tot,
        "g_bar": g_bar,
        "delta_lo": delta_lo,
        "delta_hi": delta_hi,
        "lambdas": lambdas,
        "delta_acc": delta_acc,
        "gamma_pert": gamma_pert,
        "ratio_6": ratio_6,
        "ratio_32": ratio_32,
        "seed_alpha_5_32": alpha_5_32,
        "ens_mean_curve": ens_mean_curve,
        "ens_med_curve": ens_med_curve,
        "contrib_matrix": contrib_matrix,
        "groups": groups_out,
        "ablation": ablation,
    }


# =============================================================================
# 2. Unit tests
# =============================================================================


def run_unit_tests(decomp_40: Dict[str, Any]) -> Dict[str, Tuple[bool, str]]:
    r"""Verify exact additive decomposition, Phase 2d slope reproduction, and disjoint ordering."""
    tests: Dict[str, Tuple[bool, str]] = {}
    c_sum = np.sum(decomp_40["contrib_matrix"], axis=0)
    sum_err = float(np.max(np.abs(c_sum - 1.0)))
    tests["E0_exact_additive_decomposition"] = (
        sum_err < 1.0e-13,
        "max|sum_g C_g(lam) - 1| = {:.2e}".format(sum_err),
    )

    slope_40 = float(decomp_40["ablation"]["all_G1_G2_G3"]["alpha_5_32"])
    slope_diff = abs(slope_40 - (-0.656))
    tests["E0_reproduces_phase2d_slope"] = (
        slope_diff < 0.005,
        "M=40 full ensemble mean alpha_[5,32] = {:.4f} (Phase 2d ref: -0.656)".format(slope_40),
    )

    g1 = decomp_40["groups"]["G1_non_resonant"]
    g2 = decomp_40["groups"]["G2_near_resonant"]
    g3 = decomp_40["groups"]["G3_near_degenerate"]
    order_ok = (
        g1["count"] + g2["count"] + g3["count"] == decomp_40["m_tot"]
        and g3["delta_acc"]["max"] < g2["delta_acc"]["min"] <= g2["delta_acc"]["max"] < g1["delta_acc"]["min"]
    )
    tests["E0_disjoint_gap_partition"] = (
        order_ok,
        "counts=({}, {}, {}), boundaries=[{:.4f}, {:.4f}]".format(
            g1["count"], g2["count"], g3["count"], decomp_40["delta_lo"], decomp_40["delta_hi"]
        ),
    )
    return tests


# =============================================================================
# 3. Publication figure (Fig 6)
# =============================================================================


def make_figure_6(
    path: Path,
    dec40: Dict[str, Any],
    dec160: Dict[str, Any],
    dec6_40: Dict[str, Any],
) -> None:
    r"""Plot 6-panel resonance-resolved ensemble decomposition figure."""
    fig, axes = plt.subplots(3, 2, figsize=(16.5, 14.2), constrained_layout=True)
    lx = dec40["lambdas"]
    colors = ("tab:blue", "tab:orange", "tab:red")

    # (0,0): Group-resolved leakage curves vs full ensemble mean (N=5, M=40)
    ax = axes[0, 0]
    for gi, (gname, glabel, col) in enumerate(zip(GROUP_NAMES, GROUP_LABELS, colors)):
        g = dec40["groups"][gname]
        if g["count"] > 0:
            ax.loglog(
                lx,
                g["mean_curve"],
                "o-",
                markersize=3.5,
                linewidth=1.6,
                color=col,
                label=r"{} ($n={}$, $\alpha={:.2f}$)".format(glabel, g["count"], g["group_mean_alpha_5_32"]),
            )
    ab_all = dec40["ablation"]["all_G1_G2_G3"]
    ab_nog3 = dec40["ablation"]["drop_G3_G1_G2"]
    ax.loglog(lx, ab_all["curve"], "k--", linewidth=2.0, label=r"Full mean ($M=40$, $\alpha={:.3f}$)".format(ab_all["alpha_5_32"]))
    ax.loglog(lx, ab_nog3["curve"], "g-.", linewidth=1.8, label=r"Without G3 ($n={}$, $\alpha={:.3f}$)".format(ab_nog3["count"], ab_nog3["alpha_5_32"]))
    ax.set_title(r"1. Group-resolved leakage curves ($N=5$, $M=40$)")
    ax.set_xlabel(r"Bath coupling $\lambda_{EE}$")
    ax.set_ylabel(r"Mean $\tau$-avg leakage $\langle 1 - w_{\rm sym}\rangle$")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7.3, loc="lower left")

    # (0,1): Fractional contribution C_g(lambda) (M=40 & M=160)
    ax = axes[0, 1]
    for gi, (gname, glabel, col) in enumerate(zip(GROUP_NAMES, GROUP_LABELS, colors)):
        c40 = 100.0 * dec40["contrib_matrix"][gi]
        c160 = 100.0 * dec160["contrib_matrix"][gi]
        ax.plot(lx, c40, "o-", markersize=3.5, linewidth=1.8, color=col, label=r"{} ($M=40$: {:.0f}%$\to${:.0f}%)".format(glabel, c40[0], c40[-1]))
        ax.plot(lx, c160, "--", linewidth=1.3, color=col, alpha=0.8, label=r"  $M=160$ check ({:.0f}%$\to${:.0f}%)".format(c160[0], c160[-1]))
    ax.set_title(r"2. Fractional contribution $C_g(\lambda)$ to ensemble arithmetic mean")
    ax.set_xlabel(r"Bath coupling $\lambda_{EE}$")
    ax.set_ylabel(r"Share of ensemble mean $C_g(\lambda)$ [%]")
    ax.set_ylim(-3.0, 105.0)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.0, loc="center right")

    # (1,0): Leave-group-out ablation slopes across fitting windows
    ax = axes[1, 0]
    ab_keys = ("all_G1_G2_G3", "drop_G3_G1_G2", "G1_only", "G2_G3_only")
    ab_labels = (
        "All (G1+G2+G3)",
        "Drop G3 (G1+G2)",
        "G1 only (non-res.)",
        "G2+G3 only",
    )
    x_pos = np.arange(3)
    width = 0.19
    for bi, (ak, al) in enumerate(zip(ab_keys, ab_labels)):
        ab = dec40["ablation"][ak]
        vals = [ab["alpha_5_16"], ab["alpha_16_32"], ab["alpha_5_32"]]
        ax.bar(x_pos + (bi - 1.5) * width, vals, width=width, label="{} (n={})".format(al, ab["count"]))
    ax.axhline(-2.0, color="0.25", linestyle=":", linewidth=1.3, label=r"Perturbative $-2$ ref.")
    ax.axhline(-0.656, color="crimson", linestyle="--", linewidth=1.2, label=r"Phase 2d $-0.656$ ref.")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([r"$[5, 16]$", r"$[16, 32]$", r"$[5, 32]$"])
    ax.set_title(r"3. Ablation test: effect of dropping G3 vs G2 on $\alpha_{\rm leak}$ ($M=40$)")
    ax.set_xlabel(r"Fitting window $[\lambda_{\min}, \lambda_{\max}]$")
    ax.set_ylabel(r"Ensemble-mean exponent $\alpha_{\rm leak}$")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=7.2, loc="lower left")

    # (1,1): L_exact / L_Dyson ratio vs Delta_acc across M=160 (lam=6 and lam=32)
    ax = axes[1, 1]
    d160_acc = dec160["delta_acc"]
    r6_160 = dec160["ratio_6"]
    r32_160 = dec160["ratio_32"]
    ax.scatter(d160_acc, r6_160, s=24, alpha=0.65, label=r"$\lambda_{EE}=6$ ($M=160$)")
    ax.scatter(d160_acc, r32_160, s=24, marker="^", alpha=0.65, label=r"$\lambda_{EE}=32$ ($M=160$)")
    ax.axvline(dec160["delta_lo"], color="tab:red", linestyle="--", linewidth=1.2, label=r"$\Delta_{{\rm lo}}=2\bar{{g}}/32$ ({:.3f})".format(dec160["delta_lo"]))
    ax.axvline(dec160["delta_hi"], color="tab:blue", linestyle="--", linewidth=1.2, label=r"$\Delta_{{\rm hi}}=2\bar{{g}}/5$ ({:.3f})".format(dec160["delta_hi"]))
    ax.axhline(1.0, color="0.2", linestyle=":", linewidth=1.2)
    ax.set_xscale("log")
    ax.set_title(r"4. Dyson accuracy $L_{\rm exact} / L_{\rm Dyson}^{(1)}$ across spectral classes")
    ax.set_xlabel(r"Accessible spectral gap $\Delta_{\rm sym}^{\rm acc}$ (log scale)")
    ax.set_ylabel(r"Ratio $L_{\rm exact} / L_{\rm Dyson}^{(1)}$")
    ax.set_ylim(0.0, 1.35)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7.3, loc="lower right")

    # (2,0): (Delta_acc, Gamma_pert) plane colored by G1/G2/G3 (M=160)
    ax = axes[2, 0]
    for gname, glabel, col in zip(GROUP_NAMES, GROUP_LABELS, colors):
        g = dec160["groups"][gname]
        if g["count"] > 0:
            m = g["mask"]
            ax.scatter(dec160["delta_acc"][m], dec160["gamma_pert"][m], s=30, alpha=0.78, color=col, label="{} (n={})".format(glabel, g["count"]))
    ax.axvline(dec160["delta_lo"], color="tab:red", linestyle="--", linewidth=1.2)
    ax.axvline(dec160["delta_hi"], color="tab:blue", linestyle="--", linewidth=1.2)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(r"5. Spectral landscape $(\Delta_{\rm acc},\; \Gamma_{\rm pert})$ ($N=5$, $M=160$)")
    ax.set_xlabel(r"Accessible spectral gap $\Delta_{\rm sym}^{\rm acc}$")
    ax.set_ylabel(r"Perturbative coupling sum $\Gamma_{\rm pert}$")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7.8, loc="upper right")

    # (2,1): Per-seed alpha_[5,32] vs Gamma_pert for N=5 (M=160) and N=6 (M=40)
    ax = axes[2, 1]
    for gname, glabel, col in zip(GROUP_NAMES, GROUP_LABELS, colors):
        g = dec160["groups"][gname]
        if g["count"] > 0:
            m = g["mask"]
            ax.scatter(dec160["gamma_pert"][m], dec160["seed_alpha_5_32"][m], s=28, alpha=0.75, color=col, label=r"$N=5$ {} (med $\alpha={:.2f}$)".format(glabel, g["seed_alpha_5_32"]["median"]))
    ax.scatter(dec6_40["gamma_pert"], dec6_40["seed_alpha_5_32"], s=26, marker="^", facecolors="none", edgecolors="0.25", alpha=0.85, label=r"$N=6$ ($M=40$)")
    ax.axhline(-2.0, color="0.3", linestyle=":", linewidth=1.2)
    ax.axhline(dec40["ablation"]["all_G1_G2_G3"]["alpha_5_32"], color="crimson", linestyle="--", linewidth=1.2, label=r"$N=5$ $M=40$ mean ($-0.656$)")
    ax.set_xscale("log")
    ax.set_title(r"6. Per-seed $\alpha_{\rm leak}$ vs $\Gamma_{\rm pert}$ ($N=5$ $M=160$, $N=6$ $M=40$)")
    ax.set_xlabel(r"Perturbative sum $\Gamma_{\rm pert}$ (log scale)")
    ax.set_ylabel(r"Per-seed exponent $\alpha_{\rm leak}$ on $[5, 32]$")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7.0, loc="lower left")

    fig.suptitle("UITF v0.6 / Phase 2e — Resonance-resolved ensemble decomposition", fontsize=15)
    fig.savefig(str(path), dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 4. Reporting, export & CLI
# =============================================================================


def _print_group_table(dec: Dict[str, Any], title: str) -> None:
    r"""Print formatted resonance-resolved group breakdown."""
    print("\n" + "=" * 96)
    print("{} (N={}, M={}, g_bar={:.4f}, Delta_lo={:.4f}, Delta_hi={:.4f})".format(
        title, dec["n_env"], dec["m_tot"], dec["g_bar"], dec["delta_lo"], dec["delta_hi"]
    ))
    print("=" * 96)
    for gname, glabel in zip(GROUP_NAMES, GROUP_LABELS):
        g = dec["groups"][gname]
        if g["count"] == 0:
            print("  {:20s} | count=0".format(glabel))
            continue
        print("  {:20s} | n={:3d}/{:<3d} ({:5.1%})".format(glabel, g["count"], dec["m_tot"], g["fraction"]))
        print("    Delta_acc: med={:.4f} [{:.4f}, {:.4f}] | Gamma_pert: med={:.3f} [{:.3f}, {:.3f}]".format(
            g["delta_acc"]["median"], g["delta_acc"]["min"], g["delta_acc"]["max"],
            g["gamma_pert"]["median"], g["gamma_pert"]["min"], g["gamma_pert"]["max"],
        ))
        print("    L_exact/L_Dyson: lam=6 med={:.4f} IQR=[{:.4f},{:.4f}] | lam=32 med={:.4f} IQR=[{:.4f},{:.4f}]".format(
            g["ratio_6"]["median"], g["ratio_6"]["q25"], g["ratio_6"]["q75"],
            g["ratio_32"]["median"], g["ratio_32"]["q25"], g["ratio_32"]["q75"],
        ))
        print("    alpha_leak [5,32]: seed_med={:.3f} IQR=[{:.3f},{:.3f}] | group_mean={:.3f} (R2={:.4f})".format(
            g["seed_alpha_5_32"]["median"], g["seed_alpha_5_32"]["q25"], g["seed_alpha_5_32"]["q75"],
            g["group_mean_alpha_5_32"], g["group_mean_r2_5_32"],
        ))
        print("    alpha_leak subwindows (group_mean): [5,16]={:.3f} | [16,32]={:.3f}".format(
            g["group_mean_alpha_5_16"], g["group_mean_alpha_16_32"]
        ))
        print("    Share C_g(lam) of ensemble mean: lam=5: {:5.1%} | lam=10: {:5.1%} | lam=16: {:5.1%} | lam=32: {:5.1%} | integrated: {:5.1%}".format(
            g["contrib_lam5"], g["contrib_lam10"], g["contrib_lam16"], g["contrib_lam32"], g["contrib_integrated"]
        ))
    print("-" * 96)
    print("  ABLATION (ensemble arithmetic mean slope):")
    for ak, al in (
        ("all_G1_G2_G3", "Full ensemble (G1+G2+G3)"),
        ("drop_G3_G1_G2", "Without G3 (G1+G2 only)"),
        ("drop_G2_G1_G3", "Without G2 (G1+G3 only)"),
        ("G1_only",       "G1 only (non-resonant)"),
        ("G2_G3_only",    "G2+G3 combined"),
    ):
        if ak in dec["ablation"]:
            ab = dec["ablation"][ak]
            print("    {:26s} (n={:3d}): [5,16]={:7.3f} | [16,32]={:7.3f} | [5,32]={:7.3f} (R2={:.4f})".format(
                al, ab["count"], ab["alpha_5_16"], ab["alpha_16_32"], ab["alpha_5_32"], ab["r2_5_32"]
            ))


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    r"""Parse CLI options."""
    parser = argparse.ArgumentParser(description="UITF v0.6 / Phase 2e Resonance-Resolved Ensemble Decomposition")
    parser.add_argument("--outdir", default=".", help="Output directory")
    parser.add_argument("--seed", type=int, default=20261130, help="Base seed")
    parser.add_argument("--m-ext", type=int, default=160, help="Extended N=5 seed count (includes primary M=40)")
    parser.add_argument("--m-n6", type=int, default=40, help="N=6 seed count")
    parser.add_argument("--quick", action="store_true", help="Reduced smoke test")
    args = parser.parse_args(argv)
    if args.quick:
        args.m_ext = 40
        args.m_n6 = 12
    if args.m_ext < 40:
        parser.error("--m-ext must be >= 40 to include the Phase 2d M=40 cohort")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    r"""Run Phase 2e decomposition, unit tests, reporting, NPZ export, and Figure 6."""
    args = parse_args(argv)
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    seed = int(args.seed)

    print("UITF v0.6 / Phase 2e — Resonance-Resolved Ensemble Decomposition")
    print("Python: {} | NumPy: {} | SciPy: {} | Matplotlib: {}".format(
        sys.version.split()[0], np.__version__, scipy.__version__, matplotlib.__version__
    ))

    t_start = time.perf_counter()
    timings: Dict[str, float] = {}

    t0 = time.perf_counter()
    cohort_n5 = simulate_cohort(n_env=5, n_seeds=int(args.m_ext), seed_offset=10000, base_seed=seed)
    timings["sim_N5_M{}".format(args.m_ext)] = time.perf_counter() - t0

    t0 = time.perf_counter()
    cohort_n6 = simulate_cohort(n_env=6, n_seeds=int(args.m_n6), seed_offset=30000, base_seed=seed)
    timings["sim_N6_M{}".format(args.m_n6)] = time.perf_counter() - t0

    dec40 = decompose_cohort(cohort_n5, max_seeds=40)
    dec160 = decompose_cohort(cohort_n5, max_seeds=int(args.m_ext))
    dec6_40 = decompose_cohort(cohort_n6, max_seeds=int(args.m_n6))

    tests = run_unit_tests(dec40)
    print("\n" + "=" * 96)
    print("PHASE 2e UNIT TESTS")
    print("=" * 96)
    for k, (ok, msg) in tests.items():
        print("[{}] {:34s} | {}".format("PASS" if ok else "FAIL", k, msg))
    tests_ok = all(ok for ok, _ in tests.values())

    _print_group_table(dec40, "PRIMARY COHORT (EXACT PHASE 2d MATCH)")
    _print_group_table(dec160, "EXTENDED STATISTICAL COHORT")
    _print_group_table(dec6_40, "SIZE CHECK COHORT")

    fig6_path = outdir / "uitf_v06_fig6_resonance_decomp.png"
    npz_path = outdir / "uitf_v06_phase2e_results.npz"

    t0 = time.perf_counter()
    make_figure_6(fig6_path, dec40, dec160, dec6_40)
    timings["figure_6_300dpi"] = time.perf_counter() - t0

    payload: Dict[str, Any] = {
        "schema_version": np.asarray("UITF-v0.6-phase2e-1.0"),
        "lambdas": cohort_n5["lambdas"],
        "n5_seeds": cohort_n5["seeds"],
        "n5_delta_acc": cohort_n5["delta_acc"],
        "n5_gamma_pert": cohort_n5["gamma_pert"],
        "n5_leak_tavg": cohort_n5["leak_tavg"],
        "n5_dyson_tavg": cohort_n5["dyson_tavg"],
        "n5_leak_lam6_08": cohort_n5["leak_lam6_08"],
        "n5_dyson_lam6_08": cohort_n5["dyson_lam6_08"],
        "n5_leak_lam32_08": cohort_n5["leak_lam32_08"],
        "n5_dyson_lam32_08": cohort_n5["dyson_lam32_08"],
        "n5_seed_alpha_5_32": cohort_n5["seed_alpha_5_32"],
        "n5_dec40_contrib_matrix": dec40["contrib_matrix"],
        "n5_dec160_contrib_matrix": dec160["contrib_matrix"],
        "n6_seeds": cohort_n6["seeds"],
        "n6_delta_acc": cohort_n6["delta_acc"],
        "n6_gamma_pert": cohort_n6["gamma_pert"],
        "n6_leak_tavg": cohort_n6["leak_tavg"],
        "n6_seed_alpha_5_32": cohort_n6["seed_alpha_5_32"],
        "n6_dec_contrib_matrix": dec6_40["contrib_matrix"],
    }
    np.savez_compressed(str(npz_path), **payload)

    print("\nTimings: total={:.2f}s ({})".format(
        time.perf_counter() - t_start,
        ", ".join("{}: {:.2f}s".format(k, v) for k, v in timings.items()),
    ))
    print("Outputs:\n  {}\n  {}".format(npz_path, fig6_path))
    return 0 if tests_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
