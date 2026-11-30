from __future__ import annotations

"""UITF v0.6 / Phase 2d: Rigorous 5-part verification:
  1. Exact 1st-order time-dependent Dyson perturbation theory vs measured leakage
  2. Per-seed vs ensemble-mean perturbative exponent audit (M=40 seeds)
  3. Binomial Wilson / Clopper-Pearson CIs and MLE crossover model comparison
  4. System-size scaling of crossover across N=5, 6, 7, 8 (M=40 seeds each)
  5. Explicit falsification under exact SU(2)-invariant spin-locking (w_sym -> 1, R_pack = 0)

Place beside uitf_v06_core.py and run:
    python uitf_v06_rigorous_verification.py --outdir .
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
# 0. Low-level operators, extended N=8 Hamiltonian, and binomial statistics
# =============================================================================

_ID2 = np.eye(2, dtype=np.complex128)
_SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_SY = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
_SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)

INHOM_COUPLINGS_EXT: Tuple[float, ...] = core.INHOM_COUPLINGS + (0.93,)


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


def build_h_broadcasting_couplings(couplings: Sequence[float]) -> np.ndarray:
    r"""Build pure dephasing spin-star H_broad = sz^(S) x sum_k g_k sx^(E_k)."""
    n_env = len(couplings)
    n_tot = n_env + 1
    dim = 2 ** n_tot
    h = np.zeros((dim, dim), dtype=np.complex128)
    for k, g_k in enumerate(couplings):
        ops = [_ID2] * n_tot
        ops[0] = _SZ
        ops[k + 1] = _SX
        h += float(g_k) * _kron_list(ops)
    return h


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


def build_total_spin_casimir_env(n_env: int) -> np.ndarray:
    r"""Total bath spin Casimir S_E^2 on H_E."""
    dim_e = 2 ** n_env
    sx = np.zeros((dim_e, dim_e), dtype=np.complex128)
    sy = np.zeros((dim_e, dim_e), dtype=np.complex128)
    sz = np.zeros((dim_e, dim_e), dtype=np.complex128)
    for q in range(n_env):
        sx += 0.5 * _embed_1q(_SX, q, n_env)
        sy += 0.5 * _embed_1q(_SY, q, n_env)
        sz += 0.5 * _embed_1q(_SZ, q, n_env)
    return sx @ sx + sy @ sy + sz @ sz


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


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    r"""Wilson score binomial confidence interval."""
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    p = float(k) / float(n)
    denom = 1.0 + (z * z) / float(n)
    center = (p + (z * z) / (2.0 * float(n))) / denom
    half = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * float(n))) / float(n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    r"""Exact Clopper-Pearson binomial confidence interval via Beta quantiles."""
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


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


# =============================================================================
# 1. Exact simultaneous (H_E, S_x) eigenbasis & 1st-order Dyson theory
# =============================================================================


class BathPerturbationModel:
    r"""Exact simultaneous (H_E, S_x) eigendecomposition for 1st-order Dyson leakage."""

    def __init__(
        self,
        n_env: int,
        seed: int,
        couplings: Sequence[float],
        dicke_basis: Optional[np.ndarray] = None,
        sx_e: Optional[np.ndarray] = None,
        delta_b_e: Optional[np.ndarray] = None,
        g_bar: Optional[float] = None,
    ) -> None:
        self.n_env = int(n_env)
        dim_e = 2 ** self.n_env
        if dicke_basis is None:
            dicke_basis = build_dicke_basis_env(self.n_env)
        if sx_e is None:
            sx_e = build_sx_total_env(self.n_env)
        if delta_b_e is None or g_bar is None:
            delta_b_e, g_bar = build_delta_b_env(couplings)
        self.g_bar = float(g_bar)

        h_ee = core.build_h_ee(self.n_env, seed=seed)
        h_e = np.asarray(h_ee[:dim_e, :dim_e], dtype=np.complex128)
        evals_h, vecs_h = linalg.eigh(h_e)

        # Resolve degenerate H_E multiplets into simultaneous S_x eigenstates.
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

        self.vecs_sim = vecs_sim
        self.e_sym = float(np.mean(e_vals[sym_mask]))
        self.mx_sym = mx_vals[sym_mask]
        self.e_out = e_vals[out_mask]
        self.mx_out = mx_vals[out_mask]
        v_sym = vecs_sim[:, sym_mask]
        v_out = vecs_sim[:, out_mask]

        # Initial bath state |0...0>_E in symmetric S_x eigenbasis.
        self.d_sym = v_sym[0, :].conj()
        # Exact transition matrix M_{a, k} = <out_a | delta_B_E | sym_k>.
        self.m_trans = v_out.conj().T @ delta_b_e @ v_sym

        gaps = np.abs(self.e_out - self.e_sym)
        c_a = np.linalg.norm(self.m_trans, axis=1)
        acc = c_a > 1.0e-10
        self.delta_all = float(np.min(gaps))
        self.delta_acc = float(np.min(gaps[acc]))
        self.gamma_pert = float(np.sum((c_a[acc] ** 2) / (gaps[acc] ** 2)))
        self.h_comm_err = float(linalg.norm(h_e @ sx_e - sx_e @ h_e))
        self.diag_h_err = float(linalg.norm(vecs_sim.conj().T @ h_e @ vecs_sim - np.diag(e_vals)))
        self.diag_sx_err = float(linalg.norm(vecs_sim.conj().T @ sx_e @ vecs_sim - np.diag(mx_vals)))

    def dyson_leakage(self, lam: float, tau_c: float) -> float:
        r"""Exact 1st-order time-dependent Dyson prediction for 1 - w_sym at (lam, tau_c)."""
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
# 2. Unit tests (Dyson simultaneous basis + asymptotic convergence + binomial CI)
# =============================================================================


def run_unit_tests(seed: int = 20261130) -> Dict[str, Tuple[bool, str]]:
    r"""Verify simultaneous (H_E, S_x) basis, Dyson asymptotic limit, and binomial CIs."""
    tests: Dict[str, Tuple[bool, str]] = {}
    n_env = 5
    couplings = core.INHOM_COUPLINGS[:n_env]
    model = BathPerturbationModel(n_env, seed, couplings)
    tests["V0_simultaneous_HE_Sx_basis"] = (
        model.h_comm_err < 1.0e-13 and model.diag_h_err < 1.0e-12 and model.diag_sx_err < 1.0e-12,
        "comm={:.2e}, diagH={:.2e}, diagSx={:.2e}".format(model.h_comm_err, model.diag_h_err, model.diag_sx_err),
    )

    # At large lambda (lam=32), 1st-order Dyson must match exact leakage closely.
    psi0 = core.build_product_initial_state(n_env)
    dicke = build_dicke_basis_env(n_env)
    h_full = build_h_broadcasting_couplings(couplings) + 32.0 * core.build_h_ee(n_env, seed=seed)
    psi_exact = core.PageWoottersUniverse(h_full, psi0).conditioned_state(0.8)
    leak_exact = 1.0 - dicke_subspace_weight(psi_exact, dicke)
    leak_dyson = model.dyson_leakage(32.0, 0.8)
    rel_err = abs(leak_exact - leak_dyson) / max(leak_exact, 1.0e-15)
    tests["V0_dyson_asymptotic_lam32"] = (
        rel_err < 0.05,
        "exact={:.4e}, dyson={:.4e}, rel_err={:.3%}".format(leak_exact, leak_dyson, rel_err),
    )

    # Binomial CI edge cases: k=0 must have nonzero upper bound, k=n nonzero gap below 1.
    cp0 = clopper_pearson_ci(0, 40)
    cp40 = clopper_pearson_ci(40, 40)
    wil0 = wilson_ci(0, 40)
    tests["V0_binomial_CI_boundaries"] = (
        cp0[0] == 0.0 and cp0[1] > 0.08 and cp40[0] < 0.92 and cp40[1] == 1.0 and wil0[1] > 0.08,
        "CP(0/40)=[{:.4f},{:.4f}], Wilson(0/40)=[{:.4f},{:.4f}]".format(cp0[0], cp0[1], wil0[0], wil0[1]),
    )
    return tests


# =============================================================================
# 3. Tasks 1 & 2: 40-seed Dyson perturbation vs leakage + per-seed exponent audit
# =============================================================================


def run_dyson_and_per_seed_exponents(
    n_seeds: int = 40,
    base_seed: int = 20261130,
    tau_eval: float = 0.8,
) -> Dict[str, Any]:
    r"""Task 1 (Dyson vs exact at lam=6) and Task 2 (per-seed slopes on lambda in [5, 32])."""
    n_env = 5
    couplings = core.INHOM_COUPLINGS[:n_env]
    seeds = np.asarray([base_seed + 10000 + k for k in range(n_seeds)], dtype=np.int64)
    psi0 = core.build_product_initial_state(n_env)
    dicke = build_dicke_basis_env(n_env)
    sx_e = build_sx_total_env(n_env)
    delta_b_e, g_bar = build_delta_b_env(couplings)
    h_broad = build_h_broadcasting_couplings(couplings)

    # Task 1 arrays at lam=6.0, tau=0.8.
    delta_acc = np.zeros(n_seeds, dtype=np.float64)
    gamma_pert = np.zeros(n_seeds, dtype=np.float64)
    leak6_exact = np.zeros(n_seeds, dtype=np.float64)
    leak6_dyson = np.zeros(n_seeds, dtype=np.float64)

    # Task 2 arrays over lambda in [5, 32], tau-averaged over [0.6, 1.0].
    lambdas_b = np.linspace(5.0, 32.0, 28, dtype=np.float64)
    tau_avg_grid = np.linspace(0.60, 1.00, 9, dtype=np.float64)
    leak_tavg = np.zeros((n_seeds, lambdas_b.size), dtype=np.float64)
    dyson_tavg = np.zeros((n_seeds, lambdas_b.size), dtype=np.float64)

    windows: Tuple[Tuple[float, float], ...] = ((5.0, 16.0), (16.0, 32.0), (5.0, 32.0))
    seed_slopes: Dict[str, np.ndarray] = {"{:.0f}_{:.0f}".format(a, b): np.zeros(n_seeds, dtype=np.float64) for a, b in windows}
    seed_r2: Dict[str, np.ndarray] = {"{:.0f}_{:.0f}".format(a, b): np.zeros(n_seeds, dtype=np.float64) for a, b in windows}

    for iseed, s_val in enumerate(seeds):
        s_int = int(s_val)
        model = BathPerturbationModel(n_env, s_int, couplings, dicke, sx_e, delta_b_e, g_bar)
        delta_acc[iseed] = model.delta_acc
        gamma_pert[iseed] = model.gamma_pert
        leak6_dyson[iseed] = model.dyson_leakage(6.0, tau_eval)

        h_ee = core.build_h_ee(n_env, seed=s_int)
        for il, lam in enumerate(lambdas_b):
            pw = core.PageWoottersUniverse(h_broad + float(lam) * h_ee, psi0)
            leaks_t = []
            dys_t = []
            for tau in tau_avg_grid:
                psi = pw.conditioned_state(float(tau))
                lk = max(0.0, 1.0 - dicke_subspace_weight(psi, dicke))
                leaks_t.append(lk)
                dys_t.append(model.dyson_leakage(float(lam), float(tau)))
                if abs(float(lam) - 6.0) < 1.0e-9 and abs(float(tau) - tau_eval) < 1.0e-9:
                    leak6_exact[iseed] = lk
            leak_tavg[iseed, il] = float(np.mean(leaks_t))
            dyson_tavg[iseed, il] = float(np.mean(dys_t))

        for lo, hi in windows:
            wmask = (lambdas_b >= lo - 1.0e-12) & (lambdas_b <= hi + 1.0e-12)
            fit = _fit_power_law(lambdas_b[wmask], leak_tavg[iseed, wmask])
            wkey = "{:.0f}_{:.0f}".format(lo, hi)
            seed_slopes[wkey][iseed] = fit["slope"]
            seed_r2[wkey][iseed] = fit["r2"]

    ens_mean_tavg = np.mean(leak_tavg, axis=0)
    ens_med_tavg = np.median(leak_tavg, axis=0)
    ens_mean_fits: Dict[str, Dict[str, float]] = {}
    ens_med_fits: Dict[str, Dict[str, float]] = {}
    for lo, hi in windows:
        wmask = (lambdas_b >= lo - 1.0e-12) & (lambdas_b <= hi + 1.0e-12)
        wkey = "{:.0f}_{:.0f}".format(lo, hi)
        ens_mean_fits[wkey] = _fit_power_law(lambdas_b[wmask], ens_mean_tavg[wmask])
        ens_med_fits[wkey] = _fit_power_law(lambdas_b[wmask], ens_med_tavg[wmask])

    r_dys, p_dys = stats.pearsonr(np.log10(leak6_dyson), np.log10(np.maximum(leak6_exact, 1.0e-15)))
    rho_dys, prho_dys = stats.spearmanr(leak6_dyson, leak6_exact)
    nonres = (6.0 * delta_acc) >= 2.0
    ratio_nonres = leak6_exact[nonres] / np.maximum(leak6_dyson[nonres], 1.0e-15)

    r_slope_gap, p_slope_gap = stats.spearmanr(delta_acc, seed_slopes["5_32"])
    return {
        "seeds": seeds,
        "delta_acc": delta_acc,
        "gamma_pert": gamma_pert,
        "leak6_exact": leak6_exact,
        "leak6_dyson": leak6_dyson,
        "corr_log_dyson_exact": (float(r_dys), float(p_dys)),
        "spearman_dyson_exact": (float(rho_dys), float(prho_dys)),
        "nonres_count": int(np.count_nonzero(nonres)),
        "nonres_ratio_median": float(np.median(ratio_nonres)) if ratio_nonres.size > 0 else float("nan"),
        "nonres_ratio_iqr": (
            float(np.quantile(ratio_nonres, 0.25)) if ratio_nonres.size > 0 else float("nan"),
            float(np.quantile(ratio_nonres, 0.75)) if ratio_nonres.size > 0 else float("nan"),
        ),
        "lambdas_b": lambdas_b,
        "leak_tavg": leak_tavg,
        "dyson_tavg": dyson_tavg,
        "ens_mean_tavg": ens_mean_tavg,
        "ens_med_tavg": ens_med_tavg,
        "windows": windows,
        "seed_slopes": seed_slopes,
        "seed_r2": seed_r2,
        "ens_mean_fits": ens_mean_fits,
        "ens_med_fits": ens_med_fits,
        "spearman_delta_slope532": (float(r_slope_gap), float(p_slope_gap)),
    }


# =============================================================================
# 4. Tasks 3 & 4: Crossover N=5,6,7,8 with binomial CIs and MLE model comparison
# =============================================================================


def _fit_binomial_mle(lambdas: np.ndarray, k_hits: np.ndarray, n_trials: int) -> Dict[str, Dict[str, float]]:
    r"""Fit 2-param logistic, 3-param logistic, and 2-param Hill/log-logistic by binomial MLE."""
    x = np.asarray(lambdas, dtype=np.float64)
    k = np.asarray(k_hits, dtype=np.float64)
    n = float(n_trials)

    # Saturated log-likelihood and null log-likelihood.
    p_obs = k / n
    ll_sat = 0.0
    for ki, pi in zip(k, p_obs):
        if ki > 0:
            ll_sat += ki * math.log(pi)
        if n - ki > 0:
            ll_sat += (n - ki) * math.log(1.0 - pi)
    p_null = min(max(float(np.sum(k)) / (n * x.size), 1.0e-12), 1.0 - 1.0e-12)
    ll_null = float(np.sum(k * math.log(p_null) + (n - k) * math.log(1.0 - p_null)))
    dev_null = 2.0 * (ll_sat - ll_null)

    def _eval_model(pred_fn: Any, p0: Sequence[float], bounds: Sequence[Tuple[float, float]], k_par: int) -> Dict[str, float]:
        def neg_ll(params: np.ndarray) -> float:
            p = np.clip(pred_fn(x, params), 1.0e-12, 1.0 - 1.0e-12)
            return -float(np.sum(k * np.log(p) + (n - k) * np.log(1.0 - p)))

        res = optimize.minimize(neg_ll, np.asarray(p0, dtype=np.float64), bounds=bounds, method="L-BFGS-B")
        ll = -float(res.fun)
        dev = max(0.0, 2.0 * (ll_sat - ll))
        aic = 2.0 * float(k_par) - 2.0 * ll
        r2_dev = 1.0 - dev / dev_null if dev_null > 1.0e-12 else float("nan")
        out = {"ll": ll, "deviance": dev, "aic": aic, "r2_dev": r2_dev}
        for idx, val in enumerate(res.x):
            out["p{}".format(idx)] = float(val)
        return out

    def m_log2(xv: np.ndarray, par: np.ndarray) -> np.ndarray:
        z = np.clip((xv - par[0]) / max(float(par[1]), 1.0e-5), -60.0, 60.0)
        return 1.0 / (1.0 + np.exp(-z))

    def m_log3(xv: np.ndarray, par: np.ndarray) -> np.ndarray:
        z = np.clip((xv - par[0]) / max(float(par[1]), 1.0e-5), -60.0, 60.0)
        return par[2] / (1.0 + np.exp(-z))

    def m_hill2(xv: np.ndarray, par: np.ndarray) -> np.ndarray:
        # P(0)=0, P(x0)=0.5, algebraic upper tail 1 - (x0/x)^beta.
        x_safe = np.maximum(xv, 1.0e-15)
        ratio = np.where(xv <= 0.0, 0.0, 1.0 / (1.0 + (max(float(par[0]), 1.0e-5) / x_safe) ** float(par[1])))
        return ratio

    fit_log2 = _eval_model(m_log2, [1.5, 0.6], [(0.05, 8.0), (0.05, 5.0)], 2)
    fit_log2["lam50"] = fit_log2["p0"]
    fit_log2["iqr_eq"] = 2.0 * math.log(3.0) * fit_log2["p1"]

    fit_log3 = _eval_model(m_log3, [1.4, 0.5, 0.92], [(0.05, 8.0), (0.05, 5.0), (0.55, 0.9999)], 3)
    if fit_log3["p2"] > 0.5:
        fit_log3["lam50"] = fit_log3["p0"] - fit_log3["p1"] * math.log(fit_log3["p2"] / 0.5 - 1.0)
    else:
        fit_log3["lam50"] = float("nan")

    fit_hill2 = _eval_model(m_hill2, [1.5, 2.2], [(0.1, 8.0), (0.2, 10.0)], 2)
    fit_hill2["lam50"] = fit_hill2["p0"]
    fit_hill2["iqr_eq"] = fit_hill2["p0"] * (3.0 ** (1.0 / fit_hill2["p1"]) - 3.0 ** (-1.0 / fit_hill2["p1"]))

    return {"logistic_2p": fit_log2, "logistic_3p": fit_log3, "hill_2p": fit_hill2}


def run_size_crossover_n5_to_n8(
    n_seeds: int = 40,
    base_seed: int = 20261130,
    delta: float = 0.1,
    tau_eval: float = 0.8,
) -> Dict[str, Any]:
    r"""Run M-seed crossover across N=5, 6, 7, 8 with exact binomial CIs and MLE fits."""
    lambdas = np.asarray(
        [0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0],
        dtype=np.float64,
    )
    out: Dict[str, Any] = {"n_seeds": n_seeds, "lambdas": lambdas, "tau_eval": tau_eval, "sizes": [5, 6, 7, 8]}

    for n_env in (5, 6, 7, 8):
        couplings = INHOM_COUPLINGS_EXT[:n_env]
        seeds = np.asarray([base_seed + 10000 * (n_env - 4) + k for k in range(n_seeds)], dtype=np.int64)
        psi0 = core.build_product_initial_state(n_env)
        h_broad = build_h_broadcasting_couplings(couplings)

        r_pack = np.zeros((n_seeds, lambdas.size), dtype=np.float64)
        j_arrow = np.zeros((n_seeds, lambdas.size), dtype=np.float64)
        xi_buf = np.zeros((n_seeds, lambdas.size), dtype=np.float64)

        for iseed, s_val in enumerate(seeds):
            h_ee = core.build_h_ee(n_env, seed=int(s_val))
            for il, lam in enumerate(lambdas):
                pw = core.PageWoottersUniverse(h_broad + float(lam) * h_ee, psi0)
                psi = pw.conditioned_state(float(tau_eval))
                m = core.analyze_slice_metrics(psi, n_env, h_ptr=1.0, delta=delta, compute_opt=False)
                r_pack[iseed, il] = float(m["r_pack"])
                j_arrow[iseed, il] = float(m["j_arrow_m1"])
                xi_buf[iseed, il] = float(m["xi_buf"])

        full_mask = r_pack >= float(n_env) - 0.5
        k_hits = np.sum(full_mask, axis=0).astype(np.int64)
        p_hat = k_hits.astype(np.float64) / float(n_seeds)
        cp_lo = np.zeros(lambdas.size, dtype=np.float64)
        cp_hi = np.zeros(lambdas.size, dtype=np.float64)
        wil_lo = np.zeros(lambdas.size, dtype=np.float64)
        wil_hi = np.zeros(lambdas.size, dtype=np.float64)
        for il, kh in enumerate(k_hits):
            cp_lo[il], cp_hi[il] = clopper_pearson_ci(int(kh), n_seeds)
            wil_lo[il], wil_hi[il] = wilson_ci(int(kh), n_seeds)

        sustained = np.full(n_seeds, np.nan, dtype=np.float64)
        for iseed in range(n_seeds):
            for k in range(lambdas.size):
                if np.all(full_mask[iseed, k:]):
                    sustained[iseed] = float(lambdas[k])
                    break

        fin_s = sustained[np.isfinite(sustained)]
        mle_fits = _fit_binomial_mle(lambdas, k_hits, n_seeds)
        out["n{}".format(n_env)] = {
            "n_env": n_env,
            "couplings": np.asarray(couplings, dtype=np.float64),
            "seeds": seeds,
            "r_pack": r_pack,
            "j_arrow": j_arrow,
            "xi_buf": xi_buf,
            "k_hits": k_hits,
            "p_hat": p_hat,
            "cp_lo": cp_lo,
            "cp_hi": cp_hi,
            "wil_lo": wil_lo,
            "wil_hi": wil_hi,
            "sustained_cross": sustained,
            "q25": float(np.quantile(fin_s, 0.25)) if fin_s.size > 0 else float("nan"),
            "q50": float(np.quantile(fin_s, 0.50)) if fin_s.size > 0 else float("nan"),
            "q75": float(np.quantile(fin_s, 0.75)) if fin_s.size > 0 else float("nan"),
            "locked_count": int(fin_s.size),
            "mle_fits": mle_fits,
        }
    return out


# =============================================================================
# 5. Task 5: Explicit falsification under SU(2)-invariant spin-locking
# =============================================================================


def run_falsification_suite(
    n_env: int = 5,
    seed: int = 20261130,
    delta: float = 0.1,
) -> Dict[str, Any]:
    r"""Demonstrate three parameterizations where SU(2)-invariant spin-locking gives w_sym -> 1 yet R_pack = 0."""
    lambdas = np.asarray([0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0], dtype=np.float64)
    psi0 = core.build_product_initial_state(n_env)
    dicke = build_dicke_basis_env(n_env)
    h_ee = core.build_h_ee(n_env, seed=seed)

    g_std = np.asarray(core.INHOM_COUPLINGS[:n_env], dtype=np.float64)
    regimes: Tuple[Tuple[str, np.ndarray, float, str], ...] = (
        ("std_locked", g_std, 0.80, "Reference IRK (g_bar=1.01, tau=0.80)"),
        ("F1_sign_cancel", np.asarray([1.00, -0.95, 1.15, -1.05, -0.15], dtype=np.float64), 0.80, "F1: sign-cancelling g (g_bar=0.00, tau=0.80)"),
        ("F2_off_resonant", g_std, 0.35, "F2: off-resonant time (g_bar=1.01, tau=0.35)"),
        ("F3_weak_dilute", 0.35 * g_std, 0.80, "F3: weak scale (g_bar=0.35, tau=0.80)"),
    )

    out: Dict[str, Any] = {"lambdas": lambdas, "regime_names": [r[0] for r in regimes]}
    for key, couplings, tau_val, desc in regimes:
        h_broad = build_h_broadcasting_couplings(couplings)
        w_arr = np.zeros(lambdas.size, dtype=np.float64)
        r_arr = np.zeros(lambdas.size, dtype=np.float64)
        j_arr = np.zeros(lambdas.size, dtype=np.float64)
        xi_arr = np.zeros(lambdas.size, dtype=np.float64)
        ss_arr = np.zeros(lambdas.size, dtype=np.float64)
        a_arr = np.zeros(lambdas.size, dtype=np.float64)

        for il, lam in enumerate(lambdas):
            pw = core.PageWoottersUniverse(h_broad + float(lam) * h_ee, psi0)
            psi = pw.conditioned_state(float(tau_val))
            m = core.analyze_slice_metrics(psi, n_env, h_ptr=1.0, delta=delta, compute_opt=False)
            w_arr[il] = dicke_subspace_weight(psi, dicke)
            r_arr[il] = float(m["r_pack"])
            j_arr[il] = float(m["j_arrow_m1"])
            xi_arr[il] = float(m["xi_buf"])
            ss_arr[il] = float(m["S_S"])
            a_arr[il] = float(m["a_rec_ptr_avg"][1])

        out[key] = {
            "desc": desc,
            "g_bar": float(np.mean(couplings)),
            "tau_val": float(tau_val),
            "w_sym": w_arr,
            "r_pack": r_arr,
            "j_arrow": j_arr,
            "xi_buf": xi_arr,
            "S_S": ss_arr,
            "a_rec_ptr_m1": a_arr,
        }
    return out


# =============================================================================
# 6. Publication figure (Fig 5)
# =============================================================================


def make_figure_5(
    path: Path,
    dyson_exp: Dict[str, Any],
    cross_exp: Dict[str, Any],
    fals_exp: Dict[str, Any],
) -> None:
    r"""Plot 6-panel synthesis of Dyson theory, per-seed slopes, N=5..8 binomial crossover, and falsification."""
    fig, axes = plt.subplots(3, 2, figsize=(16.5, 14.2), constrained_layout=True)

    # (0,0): Task 1 — Exact leakage vs 1st-order Dyson prediction at lam=6.0
    ax = axes[0, 0]
    ld = dyson_exp["leak6_dyson"]
    le = dyson_exp["leak6_exact"]
    r_d, _ = dyson_exp["corr_log_dyson_exact"]
    rho_d, _ = dyson_exp["spearman_dyson_exact"]
    nonres = (6.0 * dyson_exp["delta_acc"]) >= 2.0
    ax.scatter(ld[nonres], le[nonres], s=36, alpha=0.85, label=r"Non-resonant ($6\Delta_{{\rm acc}}\geq 2$): $n={}$".format(int(np.count_nonzero(nonres))))
    ax.scatter(ld[~nonres], le[~nonres], s=38, marker="^", alpha=0.85, label=r"Near-resonant ($6\Delta_{{\rm acc}}< 2$): $n={}$".format(int(np.count_nonzero(~nonres))))
    lo_d = min(float(np.min(ld)), float(np.min(le))) * 0.7
    hi_d = max(float(np.max(ld)), float(np.max(le))) * 1.4
    ax.plot([lo_d, hi_d], [lo_d, hi_d], "k--", linewidth=1.2, label=r"Exact 1:1 ($r_{{\log}}={:.2f},\; \rho={:.2f}$)".format(r_d, rho_d))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(r"1. 1st-order Dyson theory vs exact leakage ($\lambda_{EE}=6$, $N=5$)")
    ax.set_xlabel(r"1st-order Dyson prediction $L_{\rm Dyson}^{(1)}(\lambda=6, \tau_c=0.8)$")
    ax.set_ylabel(r"Exact leakage $1 - w_{\rm sym}$")
    ax.set_xlim(lo_d, hi_d)
    ax.set_ylim(lo_d * 0.8, 0.4)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7.6, loc="upper left")

    # (0,1): Task 2 — Per-seed [5,32] slope vs accessible gap Delta_acc
    ax = axes[0, 1]
    slopes_532 = dyson_exp["seed_slopes"]["5_32"]
    r2_532 = dyson_exp["seed_r2"]["5_32"]
    high_r2 = r2_532 >= 0.90
    ax.scatter(dyson_exp["delta_acc"][high_r2], slopes_532[high_r2], s=36, alpha=0.85, label=r"Single seed ($R^2 \geq 0.90$, $n={}$)".format(int(np.count_nonzero(high_r2))))
    if np.any(~high_r2):
        ax.scatter(dyson_exp["delta_acc"][~high_r2], slopes_532[~high_r2], s=36, marker="x", alpha=0.85, label=r"Single seed ($R^2 < 0.90$, $n={}$)".format(int(np.count_nonzero(~high_r2))))
    ens_m_sl = dyson_exp["ens_mean_fits"]["5_32"]["slope"]
    ens_med_sl = dyson_exp["ens_med_fits"]["5_32"]["slope"]
    ax.axhline(-2.0, color="0.3", linestyle=":", linewidth=1.4, label=r"Perturbative $-2$ target")
    ax.axhline(ens_m_sl, color="crimson", linestyle="--", linewidth=1.4, label=r"Ensemble mean slope (${:.2f}$)".format(ens_m_sl))
    ax.axhline(ens_med_sl, color="darkgreen", linestyle="-.", linewidth=1.4, label=r"Ensemble median slope (${:.2f}$)".format(ens_med_sl))
    ax.set_xscale("log")
    ax.set_title(r"2. Per-seed vs ensemble-mean exponent on $\lambda \in [5, 32]$")
    ax.set_xlabel(r"Accessible spectral gap $\Delta_{\rm sym}^{\rm acc}$ (log scale)")
    ax.set_ylabel(r"Local log-log slope ($\tau$-avg leakage)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7.3, loc="lower right")

    # (1,0): Task 4 — N=5,6,7,8 crossover curves with exact Clopper-Pearson 95% CIs
    ax = axes[1, 0]
    lx = cross_exp["lambdas"]
    n_seeds = int(cross_exp["n_seeds"])
    for n_env in cross_exp["sizes"]:
        d = cross_exp["n{}".format(n_env)]
        line, = ax.plot(lx, d["p_hat"], "o-", markersize=4, linewidth=1.7, label=r"$N={}$ ($\lambda_{{50}}={:.2f}$, Hill $R^2_{{\rm dev}}={:.3f}$)".format(n_env, d["q50"], d["mle_fits"]["hill_2p"]["r2_dev"]))
        ax.fill_between(lx, d["cp_lo"], d["cp_hi"], color=line.get_color(), alpha=0.13)
    ax.axhline(0.5, color="0.45", linestyle=":", linewidth=1.1)
    ax.set_title(r"3 & 4. Size-extended crossover $P(R_\delta^{{\rm pack}}=N)$ ($M={}$, Clopper-Pearson 95% CI)".format(n_seeds))
    ax.set_xlabel(r"Bath coupling $\lambda_{EE}$")
    ax.set_ylabel(r"Full-packing probability $P(R_\delta^{\rm pack}=N)$")
    ax.set_ylim(-0.04, 1.06)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.4, loc="lower right")

    # (1,1): Task 3 — Binomial CI (Wilson vs Clopper-Pearson) and MLE model comparison (N=5)
    ax = axes[1, 1]
    d5 = cross_exp["n5"]
    ax.errorbar(
        lx,
        d5["p_hat"],
        yerr=[d5["p_hat"] - d5["cp_lo"], d5["cp_hi"] - d5["p_hat"]],
        fmt="o",
        markersize=4.5,
        capsize=3,
        color="black",
        label="Clopper-Pearson 95% CI",
    )
    ax.fill_between(lx, d5["wil_lo"], d5["wil_hi"], color="steelblue", alpha=0.22, label="Wilson 95% CI band")
    xfine = np.linspace(0.0, 7.0, 200)
    f_l2 = d5["mle_fits"]["logistic_2p"]
    f_l3 = d5["mle_fits"]["logistic_3p"]
    f_h2 = d5["mle_fits"]["hill_2p"]
    ax.plot(xfine, 1.0 / (1.0 + np.exp(-(xfine - f_l2["p0"]) / f_l2["p1"])), "--", linewidth=1.5, label="MLE 2p logistic (AIC={:.1f})".format(f_l2["aic"]))
    ax.plot(xfine, f_l3["p2"] / (1.0 + np.exp(-(xfine - f_l3["p0"]) / f_l3["p1"])), ":", linewidth=1.7, label="MLE 3p logistic (AIC={:.1f})".format(f_l3["aic"]))
    ax.plot(xfine, np.where(xfine <= 0.0, 0.0, 1.0 / (1.0 + (f_h2["p0"] / np.maximum(xfine, 1.0e-12)) ** f_h2["p1"])), "-", linewidth=1.8, label="MLE 2p Hill/log-logis (AIC={:.1f})".format(f_h2["aic"]))
    ax.set_title(r"3. Binomial CI & MLE crossover models ($N=5$, $M={}$)".format(n_seeds))
    ax.set_xlabel(r"Bath coupling $\lambda_{EE}$")
    ax.set_ylabel(r"$P(R_\delta^{\rm pack}=5)$")
    ax.set_ylim(-0.04, 1.06)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.3, loc="lower right")

    # (2,0): Task 5 — Falsification: w_sym vs R_pack/N
    ax = axes[2, 0]
    lf = fals_exp["lambdas"]
    for key, marker, style in (
        ("std_locked", "o", "-"),
        ("F1_sign_cancel", "s", "--"),
        ("F2_off_resonant", "^", "-."),
        ("F3_weak_dilute", "d", ":"),
    ):
        reg = fals_exp[key]
        line, = ax.plot(lf, reg["w_sym"], marker + style, markersize=4, linewidth=1.6, label=reg["desc"] + r" ($w_{\rm sym}$)")
        ax.plot(lf, reg["r_pack"] / 5.0, marker + ":", markersize=3.5, linewidth=1.2, color=line.get_color(), alpha=0.75)
    ax.set_title(r"5. Falsification: $w_{\rm sym}\to 1$ (solid/dashed) vs $R_\delta^{\rm pack}/N=0$ (dotted)")
    ax.set_xlabel(r"Bath coupling $\lambda_{EE}$ ($SU(2)$-invariant $H_{EE}$)")
    ax.set_ylabel(r"Dicke weight $w_{\rm sym}$ & normalized $R_\delta^{\rm pack}/N$")
    ax.set_ylim(-0.04, 1.08)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=6.8, loc="center right")

    # (2,1): Task 5 — Falsification in (S_S, J_arrow) plane showing decoherence without redundancy
    ax = axes[2, 1]
    for key, marker in (
        ("std_locked", "o"),
        ("F1_sign_cancel", "s"),
        ("F2_off_resonant", "^"),
        ("F3_weak_dilute", "d"),
    ):
        reg = fals_exp[key]
        ax.plot(reg["S_S"], reg["j_arrow"], marker + "-", markersize=5, linewidth=1.4, label=reg["desc"])
        # Highlight lam=8 endpoint with larger marker.
        ax.scatter([reg["S_S"][-1]], [reg["j_arrow"][-1]], s=95, marker=marker, edgecolor="black", zorder=5)
    ax.set_title(r"5. Falsification in $(S(\rho_S),\; \mathcal{J}_{arrow})$ plane (large marker: $\lambda_{EE}=8$)")
    ax.set_xlabel(r"System entropy $S(\rho_S)$ [bits]")
    ax.set_ylabel(r"Local informational arrow $\mathcal{J}_{arrow}$")
    ax.set_xlim(-0.04, 1.08)
    ax.set_ylim(-0.05, 1.08)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.2, loc="upper left")

    fig.suptitle("UITF v0.6 — Perturbative Dyson theory, N=5..8 binomial crossover & SU(2) falsification", fontsize=15)
    fig.savefig(str(path), dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 7. CLI, reporting, export
# =============================================================================


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    r"""Parse command-line options."""
    parser = argparse.ArgumentParser(description="UITF v0.6 rigorous 5-part verification suite")
    parser.add_argument("--outdir", default=".", help="Output directory")
    parser.add_argument("--seed", type=int, default=20261130, help="Base deterministic seed")
    parser.add_argument("--ensemble-seeds", type=int, default=40, help="Independent seeds per size")
    parser.add_argument("--quick", action="store_true", help="Reduced smoke test")
    args = parser.parse_args(argv)
    if args.quick:
        args.ensemble_seeds = min(args.ensemble_seeds, 6)
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    r"""Execute unit tests and Tasks 1-5; export NPZ and Figure 5."""
    args = parse_args(argv)
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    seed = int(args.seed)

    print("UITF v0.6 / Phase 2d — Rigorous 5-Part Verification")
    print("Python: {} | NumPy: {} | SciPy: {} | Matplotlib: {}".format(
        sys.version.split()[0], np.__version__, scipy.__version__, matplotlib.__version__
    ))
    print("ensemble_seeds={} | base_seed={}".format(args.ensemble_seeds, seed))

    t_start = time.perf_counter()
    timings: Dict[str, float] = {}

    t0 = time.perf_counter()
    tests = run_unit_tests(seed=seed)
    timings["unit_tests"] = time.perf_counter() - t0
    print("\n" + "=" * 92)
    print("UNIT TESTS (DYSON BASIS, ASYMPTOTIC CHECK, BINOMIAL CI)")
    print("=" * 92)
    for k, (ok, msg) in tests.items():
        print("[{}] {:30s} | {}".format("PASS" if ok else "FAIL", k, msg))
    tests_ok = all(ok for ok, _ in tests.values())

    t0 = time.perf_counter()
    dyson_exp = run_dyson_and_per_seed_exponents(n_seeds=int(args.ensemble_seeds), base_seed=seed, tau_eval=0.8)
    timings["tasks_1_2_dyson_exponents"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    cross_exp = run_size_crossover_n5_to_n8(n_seeds=int(args.ensemble_seeds), base_seed=seed, delta=0.1, tau_eval=0.8)
    timings["tasks_3_4_crossover_N5_to_8"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    fals_exp = run_falsification_suite(n_env=5, seed=seed, delta=0.1)
    timings["task_5_falsification"] = time.perf_counter() - t0

    fig5_path = outdir / "uitf_v06_fig5_rigorous_verification.png"
    npz_path = outdir / "uitf_v06_rigorous_results.npz"

    t0 = time.perf_counter()
    make_figure_5(fig5_path, dyson_exp, cross_exp, fals_exp)
    timings["figure_5_300dpi"] = time.perf_counter() - t0

    payload: Dict[str, Any] = {
        "schema_version": np.asarray("UITF-v0.6-rigorous-1.0"),
        "config_json": np.asarray(json.dumps({
            "base_seed": seed,
            "ensemble_seeds": int(args.ensemble_seeds),
            "inhom_couplings_ext": list(INHOM_COUPLINGS_EXT),
            "ens_mean_fits": dyson_exp["ens_mean_fits"],
            "ens_med_fits": dyson_exp["ens_med_fits"],
        }, sort_keys=True)),
        "dyson_seeds": dyson_exp["seeds"],
        "dyson_delta_acc": dyson_exp["delta_acc"],
        "dyson_gamma_pert": dyson_exp["gamma_pert"],
        "dyson_leak6_exact": dyson_exp["leak6_exact"],
        "dyson_leak6_pred": dyson_exp["leak6_dyson"],
        "exp_lambdas_b": dyson_exp["lambdas_b"],
        "exp_leak_tavg": dyson_exp["leak_tavg"],
        "exp_dyson_tavg": dyson_exp["dyson_tavg"],
        "exp_seed_slopes_5_32": dyson_exp["seed_slopes"]["5_32"],
        "exp_seed_r2_5_32": dyson_exp["seed_r2"]["5_32"],
        "cross_lambdas": cross_exp["lambdas"],
    }
    for n_env in cross_exp["sizes"]:
        d = cross_exp["n{}".format(n_env)]
        for k in ("k_hits", "p_hat", "cp_lo", "cp_hi", "wil_lo", "wil_hi", "sustained_cross", "r_pack", "j_arrow", "xi_buf"):
            payload["cross_n{}_{}".format(n_env, k)] = np.asarray(d[k])
        payload["cross_n{}_mle_json".format(n_env)] = np.asarray(json.dumps(d["mle_fits"], sort_keys=True))
    payload["fals_lambdas"] = fals_exp["lambdas"]
    for name in fals_exp["regime_names"]:
        reg = fals_exp[name]
        for k in ("w_sym", "r_pack", "j_arrow", "xi_buf", "S_S", "a_rec_ptr_m1"):
            payload["fals_{}_{}".format(name, k)] = np.asarray(reg[k])
    np.savez_compressed(str(npz_path), **payload)

    print("\n" + "=" * 92)
    print("TASK 1: 1ST-ORDER DYSON THEORY VS EXACT LEAKAGE (N=5, lam=6, tau=0.8)")
    print("=" * 92)
    print("log10(L_Dyson) vs log10(L_exact): Pearson r={:.4f} (p={:.2e}), Spearman rho={:.4f} (p={:.2e})".format(
        dyson_exp["corr_log_dyson_exact"][0], dyson_exp["corr_log_dyson_exact"][1],
        dyson_exp["spearman_dyson_exact"][0], dyson_exp["spearman_dyson_exact"][1],
    ))
    print("Non-resonant regime (6*Delta_acc >= 2, {}/{} seeds): L_exact / L_Dyson median={:.4f} IQR=[{:.4f}, {:.4f}]".format(
        dyson_exp["nonres_count"], int(args.ensemble_seeds),
        dyson_exp["nonres_ratio_median"], dyson_exp["nonres_ratio_iqr"][0], dyson_exp["nonres_ratio_iqr"][1],
    ))

    print("\n" + "=" * 92)
    print("TASK 2: PER-SEED VS ENSEMBLE EXPONENTS (N=5, lambda in [5, 32], tau-avg)")
    print("=" * 92)
    for lo, hi in dyson_exp["windows"]:
        wkey = "{:.0f}_{:.0f}".format(lo, hi)
        sl = dyson_exp["seed_slopes"][wkey]
        r2 = dyson_exp["seed_r2"][wkey]
        em = dyson_exp["ens_mean_fits"][wkey]
        emd = dyson_exp["ens_med_fits"][wkey]
        print("  [{:2.0f},{:2.0f}] | per-seed med={:.3f} IQR=[{:.3f},{:.3f}] (med R^2={:.3f}) | ens_mean={:.3f} (R^2={:.3f}) | ens_med={:.3f} (R^2={:.3f})".format(
            lo, hi,
            float(np.nanmedian(sl)), float(np.nanquantile(sl, 0.25)), float(np.nanquantile(sl, 0.75)), float(np.nanmedian(r2)),
            em["slope"], em["r2"], emd["slope"], emd["r2"],
        ))
    print("  Spearman(Delta_acc, slope_[5,32]) = {:.4f} (p={:.2e})".format(
        dyson_exp["spearman_delta_slope532"][0], dyson_exp["spearman_delta_slope532"][1]
    ))

    print("\n" + "=" * 92)
    print("TASKS 3 & 4: BINOMIAL CROSSOVER N=5,6,7,8 (M={} SEEDS, tau=0.8)".format(int(args.ensemble_seeds)))
    print("=" * 92)
    for n_env in cross_exp["sizes"]:
        d = cross_exp["n{}".format(n_env)]
        mf = d["mle_fits"]
        print("N={} (locked {}/{}): empirical q25={:.2f}, q50={:.2f}, q75={:.2f}, IQR={:.2f}".format(
            n_env, d["locked_count"], int(args.ensemble_seeds), d["q25"], d["q50"], d["q75"], d["q75"] - d["q25"]
        ))
        print("  MLE AIC: log2p={:.2f} (lam50={:.2f}, R2d={:.3f}) | log3p={:.2f} (Pmax={:.3f}, R2d={:.3f}) | hill2p={:.2f} (lam50={:.2f}, beta={:.2f}, R2d={:.3f})".format(
            mf["logistic_2p"]["aic"], mf["logistic_2p"]["lam50"], mf["logistic_2p"]["r2_dev"],
            mf["logistic_3p"]["aic"], mf["logistic_3p"]["p2"], mf["logistic_3p"]["r2_dev"],
            mf["hill_2p"]["aic"], mf["hill_2p"]["lam50"], mf["hill_2p"]["p1"], mf["hill_2p"]["r2_dev"],
        ))
        print("  Selected binomial points (P [Clopper-Pearson 95%]):")
        for lv in (0.0, 1.0, 1.5, 2.0, 3.5, 5.0, 7.0):
            idx = int(np.argmin(np.abs(cross_exp["lambdas"] - lv)))
            print("    lam={:4.2f}: {}/{} ({:.3f}) CP=[{:.3f}, {:.3f}] Wil=[{:.3f}, {:.3f}]".format(
                float(cross_exp["lambdas"][idx]), int(d["k_hits"][idx]), int(args.ensemble_seeds),
                float(d["p_hat"][idx]), float(d["cp_lo"][idx]), float(d["cp_hi"][idx]),
                float(d["wil_lo"][idx]), float(d["wil_hi"][idx]),
            ))

    print("\n" + "=" * 92)
    print("TASK 5: FALSIFICATION UNDER SU(2) SPIN-LOCKING (N=5, lam=0 vs lam=8)")
    print("=" * 92)
    for name in fals_exp["regime_names"]:
        reg = fals_exp[name]
        print("  {}:".format(reg["desc"]))
        print("    lam=0.0: w_sym={:.4f}, S_S={:.4f}, R_pack={}, J={:.4f}, Xi={:.4f}".format(
            reg["w_sym"][0], reg["S_S"][0], int(reg["r_pack"][0]), reg["j_arrow"][0], reg["xi_buf"][0]
        ))
        print("    lam=8.0: w_sym={:.4f}, S_S={:.4f}, R_pack={}, J={:.4f}, Xi={:.4f}".format(
            reg["w_sym"][-1], reg["S_S"][-1], int(reg["r_pack"][-1]), reg["j_arrow"][-1], reg["xi_buf"][-1]
        ))

    print("\nTimings: total={:.2f}s ({})".format(
        time.perf_counter() - t_start,
        ", ".join("{}: {:.2f}s".format(k, v) for k, v in timings.items()),
    ))
    print("Outputs:\n  {}\n  {}".format(npz_path, fig5_path))
    return 0 if tests_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
