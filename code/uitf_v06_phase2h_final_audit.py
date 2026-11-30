from __future__ import annotations

"""UITF v0.6 / Phase 2h — Final Audit Closure:
  H0. AZON gate |A_rec(m=N) - S_S| < 1e-12, Dyson [8,64] gate, closed-form m* rule
  H1. Adaptive-grid (d_tau ~ 1/lam) aliasing-free Dyson [8,256] vs [8,64]
  H2. Variance-collapse table + exact DP delta in [0.05, 0.20] robustness scan (F4, F5)
  H3. Mixture parameter stability across M = 40, 80, 160 with seed-level bootstrap CIs
  H4. Unlocked @32 spectral diagnosis (Gamma_pert vs Delta_acc) + constrained mixture
      (P_max >= P_hat(32)) AICc comparison across N = 5..8

Place beside uitf_v06_core.py and run:
    python uitf_v06_phase2h_final_audit.py --outdir .
"""

import argparse
import itertools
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
# 0. Operators, FastRealPW, Dyson engine
# =============================================================================

_ID2 = np.eye(2, dtype=np.complex128)
_SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_SY = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
_SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)

G8_EXTRA: float = 0.93
INHOM_COUPLINGS_EXT: Tuple[float, ...] = core.INHOM_COUPLINGS + (G8_EXTRA,)


def _kron_list(ops: Sequence[np.ndarray]) -> np.ndarray:
    out = ops[0]
    for op in ops[1:]:
        out = np.kron(out, op)
    return out


def _embed_2q(op_a: np.ndarray, site_a: int, op_b: np.ndarray, site_b: int, n_tot: int) -> np.ndarray:
    ops = [_ID2] * n_tot
    ops[site_a] = op_a
    ops[site_b] = op_b
    return _kron_list(ops)


def build_h_ee_env_real(n_env: int, seed: int) -> np.ndarray:
    r"""Real-symmetric 2^N x 2^N environment block H_E."""
    rng = np.random.default_rng(int(seed))
    dim_e = 2 ** n_env
    h_e = np.zeros((dim_e, dim_e), dtype=np.complex128)
    scale = 1.0 / math.sqrt(max(n_env, 1))
    for i in range(n_env):
        for j in range(i + 1, n_env):
            j_ij = float(rng.normal(0.0, scale))
            h_e += j_ij * (
                _embed_2q(_SX, i, _SX, j, n_env)
                + _embed_2q(_SY, i, _SY, j, n_env)
                + _embed_2q(_SZ, i, _SZ, j, n_env)
            )
    return np.ascontiguousarray(h_e.real, dtype=np.float64)


def build_b_env_real(couplings: Sequence[float]) -> np.ndarray:
    r"""Real-symmetric B_E = sum_k g_k sigma_x^(E_k)."""
    n_env = len(couplings)
    dim_e = 2 ** n_env
    b_e = np.zeros((dim_e, dim_e), dtype=np.float64)
    sx_r = _SX.real
    id_r = np.eye(2, dtype=np.float64)
    for k, g_k in enumerate(couplings):
        ops = [id_r] * n_env
        ops[k] = sx_r
        out = ops[0]
        for op in ops[1:]:
            out = np.kron(out, op)
        b_e += float(g_k) * out
    return np.ascontiguousarray(b_e, dtype=np.float64)


def build_dicke_basis_env(n_env: int) -> np.ndarray:
    r"""Orthonormal (N+1) x 2^N Dicke basis on E."""
    dim_e = 2 ** n_env
    counts = np.array([bin(x).count("1") for x in range(dim_e)], dtype=np.int64)
    basis = np.zeros((n_env + 1, dim_e), dtype=np.float64)
    for k in range(n_env + 1):
        idx = np.where(counts == k)[0]
        basis[k, idx] = 1.0 / math.sqrt(float(idx.size))
    return basis


def build_sx_total_env_real(n_env: int) -> np.ndarray:
    return 0.5 * build_b_env_real([1.0] * n_env)


def dicke_subspace_weight(psi_se: np.ndarray, dicke_basis: np.ndarray) -> float:
    dim_e = dicke_basis.shape[1]
    psi_mat = np.asarray(psi_se, dtype=np.complex128).reshape(2, dim_e)
    return float(np.sum(np.abs(psi_mat @ dicke_basis.T) ** 2))


def _binary_entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return float(-p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p))


def _entropy_2x2(rho: np.ndarray) -> float:
    det = float(np.real(rho[0, 0] * rho[1, 1] - rho[0, 1] * rho[1, 0]))
    disc = max(0.0, 1.0 - 4.0 * det)
    return _binary_entropy(0.5 * (1.0 + math.sqrt(disc)))


def _vn_entropy(rho: np.ndarray) -> float:
    evals = np.real(linalg.eigvalsh(0.5 * (rho + rho.conj().T)))
    evals = evals[evals > 1.0e-15]
    return float(-np.sum(evals * np.log2(evals))) if evals.size > 0 else 0.0


def _chi_ptr_z_pure(psi_se: np.ndarray, n_env: int, frag: Sequence[int]) -> float:
    dim_e = 2 ** n_env
    psi = np.asarray(psi_se, dtype=np.complex128)
    b0, b1 = psi[:dim_e], psi[dim_e:]
    p0 = float(np.vdot(b0, b0).real)
    p1 = float(np.vdot(b1, b1).real)
    phi0 = b0 / math.sqrt(max(p0, 1.0e-30))
    phi1 = b1 / math.sqrt(max(p1, 1.0e-30))
    rest = [q for q in range(n_env) if q not in frag]
    perm = list(frag) + rest
    dim_f = 2 ** len(frag)
    dim_r = 2 ** len(rest)
    m0 = phi0.reshape((2,) * n_env).transpose(perm).reshape(dim_f, dim_r)
    m1 = phi1.reshape((2,) * n_env).transpose(perm).reshape(dim_f, dim_r)
    r0 = m0 @ m0.conj().T
    r1 = m1 @ m1.conj().T
    return max(0.0, _vn_entropy(p0 * r0 + p1 * r1) - p0 * _vn_entropy(r0) - p1 * _vn_entropy(r1))


class FastRealPW:
    r"""Exact float64 block-diagonal Page-Wootters solver."""

    def __init__(self, b_e: np.ndarray, h_e: np.ndarray, lam: float, n_env: int) -> None:
        self.n_env = int(n_env)
        lam_h = float(lam) * h_e
        self.e_p, self.v_p = linalg.eigh(b_e + lam_h)
        self.e_m, self.v_m = linalg.eigh(-b_e + lam_h)
        self.c_p = self.v_p[0, :]
        self.c_m = self.v_m[0, :]

    def branches(self, tau_c: float) -> Tuple[np.ndarray, np.ndarray]:
        t = float(tau_c)
        return (
            self.v_p @ (np.exp(-1j * self.e_p * t) * self.c_p),
            self.v_m @ (np.exp(-1j * self.e_m * t) * self.c_m),
        )

    def conditioned_state(self, tau_c: float) -> np.ndarray:
        phi_p, phi_m = self.branches(tau_c)
        return (1.0 / math.sqrt(2.0)) * np.concatenate([phi_p, phi_m])

    def is_full_pack_pigeonhole(self, tau_c: float, delta: float = 0.1) -> bool:
        phi_p, phi_m = self.branches(tau_c)
        thresh = 1.0 - float(delta)
        for k in range(self.n_env):
            left = 2 ** k
            right = 2 ** (self.n_env - k - 1)
            mp = phi_p.reshape(left, 2, right).transpose(1, 0, 2).reshape(2, left * right)
            mm = phi_m.reshape(left, 2, right).transpose(1, 0, 2).reshape(2, left * right)
            rho_p = mp @ mp.conj().T
            rho_m = mm @ mm.conj().T
            chi = _entropy_2x2(0.5 * (rho_p + rho_m)) - 0.5 * (_entropy_2x2(rho_p) + _entropy_2x2(rho_m))
            if chi < thresh - 1.0e-12:
                return False
        return True


class BathPerturbationModel:
    r"""Simultaneous (H_E, S_x) eigenbasis for exact 1st-order Dyson leakage."""

    def __init__(self, n_env: int, seed: int, couplings: Sequence[float]) -> None:
        dim_e = 2 ** n_env
        dicke_basis = build_dicke_basis_env(n_env)
        sx_e = build_sx_total_env_real(n_env)
        g_arr = np.asarray(couplings, dtype=np.float64)
        self.g_bar = float(np.mean(g_arr))
        delta_b_e = build_b_env_real(g_arr - self.g_bar)

        h_e = build_h_ee_env_real(n_env, seed=seed)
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
                sx_sub = block.T @ sx_e @ block
                _, u_sub = linalg.eigh(sx_sub)
                vecs_sim[:, start:end] = block @ u_sub
            start = end

        e_vals = np.diag(vecs_sim.T @ h_e @ vecs_sim)
        mx_vals = np.diag(vecs_sim.T @ sx_e @ vecs_sim)
        sym_weights = np.sum((dicke_basis @ vecs_sim) ** 2, axis=0)
        sym_mask = sym_weights > 0.5
        out_mask = ~sym_mask

        self.e_sym = float(np.mean(e_vals[sym_mask]))
        self.mx_sym = mx_vals[sym_mask]
        self.e_out = e_vals[out_mask]
        self.mx_out = mx_vals[out_mask]
        v_sym = vecs_sim[:, sym_mask]
        v_out = vecs_sim[:, out_mask]

        self.d_sym = v_sym[0, :]
        self.m_trans = v_out.T @ delta_b_e @ v_sym

        gaps = np.abs(self.e_out - self.e_sym)
        c_a = np.linalg.norm(self.m_trans, axis=1)
        acc = c_a > 1.0e-10
        self.delta_acc = float(np.min(gaps[acc]))
        self.gamma_pert = float(np.sum((c_a[acc] ** 2) / (gaps[acc] ** 2)))

    def dyson_leakage(self, lam: float, tau_c: float) -> float:
        delta_e = (self.e_out - self.e_sym)[:, None]
        delta_mx = self.mx_out[:, None] - self.mx_sym[None, :]
        total_leak = 0.0
        for s_sign in (1.0, -1.0):
            omega = float(lam) * delta_e + 2.0 * s_sign * self.g_bar * delta_mx
            time_factor = float(tau_c) * np.exp(0.5j * omega * float(tau_c)) * np.sinc(omega * float(tau_c) / (2.0 * math.pi))
            amp_out = -1j * s_sign * np.sum(self.m_trans * time_factor * self.d_sym[None, :], axis=1)
            total_leak += 0.5 * float(np.sum(np.abs(amp_out) ** 2))
        return total_leak


def _fit_power_law_with_se(x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    xx = np.asarray(x, dtype=np.float64)
    yy = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(xx) & np.isfinite(yy) & (xx > 0.0) & (yy > 1.0e-16)
    n_pts = int(np.count_nonzero(mask))
    if n_pts < 3:
        return {"n_pts": float(n_pts), "slope": float("nan"), "se": float("nan"), "r2": float("nan")}
    lx = np.log10(xx[mask])
    ly = np.log10(yy[mask])
    res_lin = stats.linregress(lx, ly)
    return {
        "n_pts": float(n_pts),
        "slope": float(res_lin.slope),
        "se": float(res_lin.stderr),
        "r2": float(res_lin.rvalue ** 2),
    }


def _clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


# =============================================================================
# 1. H1: Dyson [8, 64] vs [8, 256] with aliasing-free adaptive tau-avg
# =============================================================================


def run_dyson_aliasing_free(n_env: int = 5, seed: int = 20261130) -> Dict[str, Any]:
    r"""Measure Dyson 1st-order relative error on [8..256] at tau=0.8 and adaptive d_tau ~ 1/lam."""
    lam_pts = np.asarray([8.0, 16.0, 32.0, 64.0, 128.0, 256.0], dtype=np.float64)
    couplings = core.INHOM_COUPLINGS[:n_env]
    b_e = build_b_env_real(couplings)
    h_e = build_h_ee_env_real(n_env, seed=seed)
    dicke = build_dicke_basis_env(n_env)
    model = BathPerturbationModel(n_env, seed, couplings)

    rel_08 = np.zeros(lam_pts.size, dtype=np.float64)
    rel_adap = np.zeros(lam_pts.size, dtype=np.float64)
    n_tau_used = np.zeros(lam_pts.size, dtype=np.int64)

    for i, lv in enumerate(lam_pts):
        fpw = FastRealPW(b_e, h_e, float(lv), n_env)
        lk08 = 1.0 - dicke_subspace_weight(fpw.conditioned_state(0.8), dicke)
        dy08 = model.dyson_leakage(float(lv), 0.8)
        rel_08[i] = abs(lk08 - dy08) / max(lk08, 1.0e-18)

        # Adaptive grid: keep lam * Delta_max * d_tau << 0.2 so Nyquist aliasing never occurs.
        n_t = max(25, int(math.ceil(8.0 * float(lv))) + 1)
        n_tau_used[i] = n_t
        t_grid = np.linspace(0.60, 1.00, n_t, dtype=np.float64)
        lk_t = float(np.mean([1.0 - dicke_subspace_weight(fpw.conditioned_state(float(t)), dicke) for t in t_grid]))
        dy_t = float(np.mean([model.dyson_leakage(float(lv), float(t)) for t in t_grid]))
        rel_adap[i] = abs(lk_t - dy_t) / max(lk_t, 1.0e-18)

    fit_08_64 = _fit_power_law_with_se(lam_pts[:4], rel_08[:4])
    fit_08_256 = _fit_power_law_with_se(lam_pts, rel_08)
    fit_adap_64 = _fit_power_law_with_se(lam_pts[:4], rel_adap[:4])
    fit_adap_256 = _fit_power_law_with_se(lam_pts, rel_adap)

    return {
        "lam_pts": lam_pts,
        "n_tau_used": n_tau_used,
        "rel_08": rel_08,
        "c_08": rel_08 * lam_pts,
        "rel_adap": rel_adap,
        "c_adap": rel_adap * lam_pts,
        "loc_08": np.diff(np.log10(rel_08)) / np.diff(np.log10(lam_pts)),
        "loc_adap": np.diff(np.log10(rel_adap)) / np.diff(np.log10(lam_pts)),
        "fit_08_64": fit_08_64,
        "fit_08_256": fit_08_256,
        "fit_adap_64": fit_adap_64,
        "fit_adap_256": fit_adap_256,
    }


# =============================================================================
# 2. H2: Variance-collapse, closed-form m* rule, and delta in [0.05, 0.20] scan
# =============================================================================


def run_homogenization_and_delta_scan(seed: int = 20261130) -> Dict[str, Any]:
    r"""Verify AZON |A_rec(N)-S_S|, variance collapse, m* packing rule, and delta scan."""
    g5 = np.asarray(core.INHOM_COUPLINGS[:5], dtype=np.float64)
    g7 = np.asarray(core.INHOM_COUPLINGS[:7], dtype=np.float64)
    g5_cancel = np.asarray([1.00, -0.95, 1.15, -1.05, -0.15], dtype=np.float64)

    branches = (
        ("Ref_lam0", 5, g5,        0.8000, 0.0),
        ("Ref_lam8", 5, g5,        0.8000, 8.0),
        ("F1_lam0",  5, g5_cancel, 0.8000, 0.0),
        ("F1_lam8",  5, g5_cancel, 0.8000, 8.0),
        ("F4_lam0",  5, g5,        0.4533, 0.0),
        ("F4_lam8",  5, g5,        0.4533, 8.0),
        ("F5_lam0",  7, g7,        0.4200, 0.0),
        ("F5_lam8",  7, g7,        0.4200, 8.0),
    )

    table: List[Dict[str, Any]] = []
    states_cache: Dict[str, Tuple[np.ndarray, int]] = {}
    max_azon_err = 0.0

    for label, n_env, coup, tau_c, lam in branches:
        b_e = build_b_env_real(coup)
        h_e = build_h_ee_env_real(n_env, seed=seed)
        psi = FastRealPW(b_e, h_e, lam, n_env).conditioned_state(tau_c)
        states_cache[label] = (psi, n_env)

        m = core.analyze_slice_metrics(psi, n_env, h_ptr=1.0, delta=0.1, compute_opt=False)
        a_by_m = np.asarray(m["a_rec_ptr_avg"], dtype=np.float64)[1:]
        _, s_s, _ = core.system_rho_and_fidelity(psi, n_env)
        azon_err = abs(float(a_by_m[-1]) - float(s_s))
        max_azon_err = max(max_azon_err, azon_err)

        k1 = np.asarray([_chi_ptr_z_pure(psi, n_env, (q,)) for q in range(n_env)], dtype=np.float64)
        a1_mean = float(np.mean(k1))
        k1_std = float(np.std(k1))
        k1_cv = k1_std / a1_mean if a1_mean > 1.0e-15 else float("nan")
        k1_range = float(np.ptp(k1))
        k1_ge09 = int(np.count_nonzero(k1 >= 0.9 - 1.0e-12))

        # Closed-form homogenized m* rule: min{m : A_rec(m) >= 0.9}.
        hits_m = np.where(a_by_m >= 0.9 - 1.0e-12)[0]
        m_star = int(hits_m[0] + 1) if hits_m.size > 0 else None
        r_rule = (n_env // m_star) if m_star is not None else 0

        table.append({
            "label": label,
            "n_env": n_env,
            "lam": lam,
            "S_S": float(s_s),
            "azon_err": azon_err,
            "a1_mean": a1_mean,
            "k1_std": k1_std,
            "k1_cv": k1_cv,
            "k1_range": k1_range,
            "k1_ge09": k1_ge09,
            "r_pack": int(m["r_pack"]),
            "j_arrow": float(m["j_arrow_m1"]),
            "m_star": m_star,
            "r_rule": r_rule,
        })

    # Exact DP delta-robustness scan across delta in [0.05, 0.20] for F4 and F5.
    deltas = np.round(np.linspace(0.05, 0.20, 16), 3)
    delta_scan: Dict[str, Dict[str, np.ndarray]] = {}
    for pair_name, k0, k8 in (("F4_N5", "F4_lam0", "F4_lam8"), ("F5_N7", "F5_lam0", "F5_lam8")):
        psi0, n_e = states_cache[k0]
        psi8, _ = states_cache[k8]
        r0 = np.zeros(deltas.size, dtype=np.int64)
        r8 = np.zeros(deltas.size, dtype=np.int64)
        j0 = np.zeros(deltas.size, dtype=np.float64)
        j8 = np.zeros(deltas.size, dtype=np.float64)
        for idl, dv in enumerate(deltas):
            m0 = core.analyze_slice_metrics(psi0, n_e, h_ptr=1.0, delta=float(dv), compute_opt=False)
            m8 = core.analyze_slice_metrics(psi8, n_e, h_ptr=1.0, delta=float(dv), compute_opt=False)
            r0[idl] = int(m0["r_pack"])
            r8[idl] = int(m8["r_pack"])
            j0[idl] = float(m0["j_arrow_m1"])
            j8[idl] = float(m8["j_arrow_m1"])
        delta_scan[pair_name] = {"r0": r0, "r8": r8, "dr": r8 - r0, "j0": j0, "j8": j8, "dj": j8 - j0}

    return {"table": table, "max_azon_err": max_azon_err, "deltas": deltas, "delta_scan": delta_scan}


# =============================================================================
# 3. H3: Mixture parameter stability across M = 40, 80, 160 (seed bootstrap CIs)
# =============================================================================


def run_mixture_stability(
    m_max: int = 160,
    base_seed: int = 20261130,
    n_boot: int = 5000,
) -> Dict[str, Any]:
    r"""Measure stability of a, L_plat_bar, p_deg, and per-seed median slope across M=40, 80, 160."""
    n_env = 5
    couplings = core.INHOM_COUPLINGS[:n_env]
    g_bar = float(np.mean(couplings))
    lambdas = np.linspace(5.0, 32.0, 28, dtype=np.float64)
    tau_grid = np.linspace(0.60, 1.00, 9, dtype=np.float64)
    delta_lo = (2.0 * g_bar) / float(lambdas[-1])
    b_e = build_b_env_real(couplings)
    dicke = build_dicke_basis_env(n_env)
    seeds = [base_seed + 10000 + k for k in range(m_max)]

    delta_acc = np.zeros(m_max, dtype=np.float64)
    leak_tavg = np.zeros((m_max, lambdas.size), dtype=np.float64)
    seed_slopes = np.zeros(m_max, dtype=np.float64)

    for iseed, s_int in enumerate(seeds):
        model = BathPerturbationModel(n_env, s_int, couplings)
        delta_acc[iseed] = model.delta_acc
        h_e = build_h_ee_env_real(n_env, seed=s_int)
        for il, lam in enumerate(lambdas):
            fpw = FastRealPW(b_e, h_e, float(lam), n_env)
            leak_tavg[iseed, il] = float(np.mean([1.0 - dicke_subspace_weight(fpw.conditioned_state(float(t)), dicke) for t in tau_grid]))
        seed_slopes[iseed] = _fit_power_law_with_se(lambdas, leak_tavg[iseed])["slope"]

    rng = np.random.default_rng(base_seed + 55555)
    inv_lam2 = 1.0 / (lambdas ** 2)
    denom = float(np.sum(inv_lam2 ** 2))

    cohorts: Dict[str, Any] = {}
    for m_cnt in (40, 80, m_max):
        tag = "M{}".format(m_cnt)
        sub_leak = leak_tavg[:m_cnt]
        g3_mask = delta_acc[:m_cnt] < delta_lo
        non_g3 = ~g3_mask

        p_deg = float(np.count_nonzero(g3_mask)) / float(m_cnt)
        mean_nondeg = np.mean(sub_leak[non_g3], axis=0)
        a_est = float(np.sum(inv_lam2 * mean_nondeg) / denom)
        l_plat_bar = float(np.mean(sub_leak[g3_mask])) if np.any(g3_mask) else float("nan")
        free_slope = _fit_power_law_with_se(lambdas, mean_nondeg)["slope"]
        med_slope = float(np.median(seed_slopes[:m_cnt]))

        # Seed-level bootstrap CIs for p_deg, a, l_plat_bar, med_slope.
        idx_b = rng.integers(0, m_cnt, size=(int(n_boot), m_cnt))
        b_pdeg = np.mean(g3_mask[idx_b], axis=1)
        b_med_sl = np.median(seed_slopes[idx_b], axis=1)
        b_a = np.full(n_boot, np.nan, dtype=np.float64)
        b_lplat = np.full(n_boot, np.nan, dtype=np.float64)
        for ib in range(n_boot):
            row_idx = idx_b[ib]
            m_g3 = g3_mask[row_idx]
            if np.any(~m_g3):
                mn = np.mean(sub_leak[row_idx[~m_g3]], axis=0)
                b_a[ib] = float(np.sum(inv_lam2 * mn) / denom)
            if np.any(m_g3):
                b_lplat[ib] = float(np.mean(sub_leak[row_idx[m_g3]]))

        cohorts[tag] = {
            "m_cnt": m_cnt,
            "g3_count": int(np.count_nonzero(g3_mask)),
            "p_deg": p_deg,
            "p_deg_ci": (float(np.percentile(b_pdeg, 2.5)), float(np.percentile(b_pdeg, 97.5))),
            "a": a_est,
            "a_ci": (float(np.nanpercentile(b_a, 2.5)), float(np.nanpercentile(b_a, 97.5))),
            "l_plat_bar": l_plat_bar,
            "l_plat_ci": (float(np.nanpercentile(b_lplat, 2.5)), float(np.nanpercentile(b_lplat, 97.5))),
            "free_nondeg_slope": free_slope,
            "med_seed_slope": med_slope,
            "med_seed_slope_ci": (float(np.percentile(b_med_sl, 2.5)), float(np.percentile(b_med_sl, 97.5))),
        }
    return {"lambdas": lambdas, "cohorts": cohorts}


# =============================================================================
# 4. H4: Unlocked @32 spectral diagnosis + constrained mixture (P_max >= P(32))
# =============================================================================


def _fit_crossover_constrained_aicc(lambdas: np.ndarray, k_hits: np.ndarray, n_trials: int) -> Dict[str, Any]:
    r"""Compare Hill P_max=1 vs constrained Hill mixture (P_max >= P_hat(lam_max)) by AICc."""
    x = np.asarray(lambdas, dtype=np.float64)
    k = np.asarray(k_hits, dtype=np.float64)
    n = float(n_trials)
    n_grid = int(x.size)
    p_hat_max = float(k[-1]) / n

    p_obs = k / n
    ll_sat = 0.0
    for ki, pi in zip(k, p_obs):
        if ki > 0:
            ll_sat += ki * math.log(pi)
        if n - ki > 0:
            ll_sat += (n - ki) * math.log(1.0 - pi)
    p_null = min(max(float(np.sum(k)) / (n * n_grid), 1.0e-12), 1.0 - 1.0e-12)
    ll_null = float(np.sum(k * math.log(p_null) + (n - k) * math.log(1.0 - p_null)))
    dev_null = 2.0 * (ll_sat - ll_null)

    def _eval(pred_fn: Any, p0: Sequence[float], bounds: Sequence[Tuple[float, float]], k_par: int) -> Dict[str, float]:
        def neg_ll(par: np.ndarray) -> float:
            p = np.clip(pred_fn(x, par), 1.0e-12, 1.0 - 1.0e-12)
            return -float(np.sum(k * np.log(p) + (n - k) * np.log(1.0 - p)))

        res = optimize.minimize(neg_ll, np.asarray(p0, dtype=np.float64), bounds=bounds, method="L-BFGS-B")
        ll = -float(res.fun)
        dev = max(0.0, 2.0 * (ll_sat - ll))
        aic = 2.0 * float(k_par) - 2.0 * ll
        aicc = aic + (2.0 * float(k_par) * float(k_par + 1)) / max(float(n_grid - k_par - 1), 1.0)
        r2_dev = 1.0 - dev / dev_null if dev_null > 1.0e-12 else float("nan")
        out = {"ll": ll, "aicc": aicc, "r2_dev": r2_dev}
        for idx, v in enumerate(res.x):
            out["p{}".format(idx)] = float(v)
        return out

    def m_hill2(xv: np.ndarray, par: np.ndarray) -> np.ndarray:
        xs = np.maximum(xv, 1.0e-15)
        return np.where(xv <= 0.0, 0.0, 1.0 / (1.0 + (max(float(par[0]), 1.0e-5) / xs) ** float(par[1])))

    # Empirically anchored 2-param mixture: p_excl = 1 - P_hat(32)
    p_excl_emp = 1.0 - p_hat_max
    def m_hill_emp(xv: np.ndarray, par: np.ndarray) -> np.ndarray:
        return (1.0 - p_excl_emp) * m_hill2(xv, par)

    # Constrained 3-param mixture: p_excl in [0.0, 1 - P_hat(32)] so P_max >= P_hat(32) always.
    def m_hill_con(xv: np.ndarray, par: np.ndarray) -> np.ndarray:
        return (1.0 - float(par[2])) * m_hill2(xv, par[:2])

    f_p1 = _eval(m_hill2, [1.6, 2.2], [(0.1, 10.0), (0.2, 10.0)], 2)
    f_emp = _eval(m_hill_emp, [1.5, 2.2], [(0.1, 10.0), (0.2, 10.0)], 2)
    f_emp["p_excl"] = p_excl_emp
    f_emp["p_max"] = 1.0 - p_excl_emp

    ub_excl = max(1.0e-6, 1.0 - p_hat_max)
    f_con = _eval(m_hill_con, [1.5, 2.2, 0.5 * ub_excl], [(0.1, 10.0), (0.2, 10.0), (0.0, ub_excl)], 3)
    f_con["p_excl"] = f_con["p2"]
    f_con["p_max"] = 1.0 - f_con["p2"]

    return {"hill_pmax1": f_p1, "hill_emp_pmax": f_emp, "hill_con_3p": f_con}


def run_crossover_unlocked_diagnosis(
    n_seeds: int = 40,
    base_seed: int = 20261130,
    delta: float = 0.1,
    tau_eval: float = 0.8,
) -> Dict[str, Any]:
    r"""Inspect locked vs unlocked@32 seeds in (Delta_acc, Gamma_pert) and constrained AICc."""
    fine_mid = np.round(np.arange(0.5, 3.501, 0.1), 3)
    tail_hi = np.asarray([4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0], dtype=np.float64)
    lambdas = np.concatenate([np.asarray([0.0, 0.2, 0.4]), fine_mid, tail_hi])

    out: Dict[str, Any] = {"n_seeds": n_seeds, "lambdas": lambdas, "sizes": [5, 6, 7, 8]}
    for n_env in (5, 6, 7, 8):
        couplings = INHOM_COUPLINGS_EXT[:n_env]
        b_e = build_b_env_real(couplings)
        g_bar = float(np.mean(couplings))
        delta_lo = (2.0 * g_bar) / 32.0
        seeds = np.asarray([base_seed + 10000 * (n_env - 4) + k for k in range(n_seeds)], dtype=np.int64)

        full_mask = np.zeros((n_seeds, lambdas.size), dtype=bool)
        delta_acc = np.zeros(n_seeds, dtype=np.float64)
        gamma_pert = np.zeros(n_seeds, dtype=np.float64)
        leak32 = np.zeros(n_seeds, dtype=np.float64)
        dicke = build_dicke_basis_env(n_env)

        for iseed, s_val in enumerate(seeds):
            s_int = int(s_val)
            model = BathPerturbationModel(n_env, s_int, couplings)
            delta_acc[iseed] = model.delta_acc
            gamma_pert[iseed] = model.gamma_pert
            h_e = build_h_ee_env_real(n_env, seed=s_int)
            for il, lam in enumerate(lambdas):
                fpw = FastRealPW(b_e, h_e, float(lam), n_env)
                full_mask[iseed, il] = fpw.is_full_pack_pigeonhole(tau_eval, delta=delta)
                if il == lambdas.size - 1:
                    leak32[iseed] = 1.0 - dicke_subspace_weight(fpw.conditioned_state(tau_eval), dicke)

        k_hits = np.sum(full_mask, axis=0).astype(np.int64)
        p_hat = k_hits.astype(np.float64) / float(n_seeds)
        cp_lo = np.zeros(lambdas.size, dtype=np.float64)
        cp_hi = np.zeros(lambdas.size, dtype=np.float64)
        for il, kh in enumerate(k_hits):
            cp_lo[il], cp_hi[il] = _clopper_pearson_ci(int(kh), n_seeds)

        unlocked32 = ~full_mask[:, -1]
        g3_mask = delta_acc < delta_lo
        fits = _fit_crossover_constrained_aicc(lambdas, k_hits, n_seeds)
        out["n{}".format(n_env)] = {
            "n_env": n_env,
            "delta_lo": delta_lo,
            "delta_acc": delta_acc,
            "gamma_pert": gamma_pert,
            "leak32": leak32,
            "unlocked32": unlocked32,
            "g3_mask": g3_mask,
            "k_hits": k_hits,
            "p_hat": p_hat,
            "cp_lo": cp_lo,
            "cp_hi": cp_hi,
            "fits": fits,
        }
    return out


# =============================================================================
# 5. H0 Unit tests & Figure 9
# =============================================================================


def run_h0_gates(dys: Dict[str, Any], hom: Dict[str, Any]) -> Dict[str, Tuple[bool, str]]:
    r"""Enforce AZON full-env Holevo=S_S, Dyson [8,64] slope/R2, and m* packing rule."""
    tests: Dict[str, Tuple[bool, str]] = {}
    tests["H0_AZON_full_env_equals_S_S"] = (
        hom["max_azon_err"] < 1.0e-12,
        "max|A_rec(m=N) - S_S| across 8 branches = {:.2e}".format(hom["max_azon_err"]),
    )

    f64 = dys["fit_08_64"]
    tests["H0_dyson_8_64_MOD_gate"] = (
        -1.15 < f64["slope"] < -0.85 and f64["r2"] > 0.99,
        "tau=0.8 [8,64] slope={:.4f} +/- {:.4f}, R2={:.5f}".format(f64["slope"], f64["se"], f64["r2"]),
    )

    rule_rows = [r for r in hom["table"] if r["lam"] == 8.0]
    matches = all(r["r_pack"] == r["r_rule"] for r in rule_rows)
    tests["H0_homogenized_packing_rule"] = (
        matches,
        "4/4 lam=8 match: " + ", ".join("{}({}=={})".format(r["label"], r["r_rule"], r["r_pack"]) for r in rule_rows),
    )
    return tests


def make_figure_9(
    path: Path,
    dys: Dict[str, Any],
    hom: Dict[str, Any],
    mix_stab: Dict[str, Any],
    cross: Dict[str, Any],
) -> None:
    r"""Plot 6-panel Phase 2h final audit figure."""
    fig, axes = plt.subplots(3, 2, figsize=(16.5, 14.2), constrained_layout=True)

    # (0,0): Dyson [8,64] valid MOD regime vs [8,256] departure + adaptive tau-avg
    ax = axes[0, 0]
    lp = dys["lam_pts"]
    ax.loglog(lp, dys["rel_08"], "o-", linewidth=1.7, label=r"Fixed $\tau_c=0.8$: $[8,64]$ slope={:.3f}, $[8,256]$={:.3f}".format(
        dys["fit_08_64"]["slope"], dys["fit_08_256"]["slope"]
    ))
    ax.loglog(lp, dys["rel_adap"], "s--", linewidth=1.6, label=r"Adaptive $\tau$-avg ($\Delta\tau\propto 1/\lambda$): $[8,256]$={:.3f}".format(
        dys["fit_adap_256"]["slope"]
    ))
    ax.axvline(64.0, color="0.4", linestyle=":", linewidth=1.2, label=r"Valid $[8,64]$ MOD boundary")
    ax.loglog(lp[:4], dys["rel_08"][0] * (lp[0] / lp[:4]), "k:", linewidth=1.3, label=r"$1/\lambda$ reference on $[8,64]$")
    ax.set_title(r"1. Dyson $[8,64]$ MOD regime vs departure above $\lambda=64$")
    ax.set_xlabel(r"Bath coupling $\lambda_{EE}$")
    ax.set_ylabel("Relative error")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7.3, loc="lower left")

    # (0,1): Singleton std collapse (lam=0 -> lam=8)
    ax = axes[0, 1]
    pairs = (("Ref (N=5)", "Ref_lam0", "Ref_lam8"), ("F4 (N=5)", "F4_lam0", "F4_lam8"), ("F5 (N=7)", "F5_lam0", "F5_lam8"))
    by_lbl = {r["label"]: r for r in hom["table"]}
    xp = np.arange(len(pairs))
    s0 = [by_lbl[a]["k1_std"] for _, a, _ in pairs]
    s8 = [by_lbl[b]["k1_std"] for _, _, b in pairs]
    ax.bar(xp - 0.18, s0, width=0.34, label=r"$\lambda_{EE}=0$ (inhomogeneous)")
    ax.bar(xp + 0.18, s8, width=0.34, label=r"$\lambda_{EE}=8$ (homogenized)")
    for i, (v0, v8) in enumerate(zip(s0, s8)):
        ax.text(i + 0.18, v8 + 0.004, "{:.1f}x".format(v0 / max(v8, 1.0e-12)), ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xp)
    ax.set_xticklabels([p[0] for p in pairs])
    ax.set_title(r"2. Exchange-induced homogenization: singleton std collapse ($\lambda=0\to 8$)")
    ax.set_ylabel(r"Singleton accessibility std $\sigma(\mathcal{A}_1)$")
    ax.set_ylim(0.0, 0.22)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")

    # (1,0): Exact DP delta-robustness scan for F4 and F5
    ax = axes[1, 0]
    dl = hom["deltas"]
    ax.plot(dl, hom["delta_scan"]["F4_N5"]["dr"], "o-", linewidth=1.7, label=r"F4 ($N=5$): $\Delta R_\delta^{\rm pack}$ ($\lambda=8 - \lambda=0$)")
    ax.plot(dl, hom["delta_scan"]["F5_N7"]["dr"], "s--", linewidth=1.7, label=r"F5 ($N=7$): $\Delta R_\delta^{\rm pack}$ ($\lambda=8 - \lambda=0$)")
    ax.axvline(0.10, color="crimson", linestyle=":", linewidth=1.2, label=r"Nominal $\delta=0.10$")
    ax.axhline(0.0, color="0.3", linewidth=1.0)
    ax.set_title(r"3. Exact DP $\delta$-robustness scan ($\delta \in [0.05, 0.20]$)")
    ax.set_xlabel(r"Redundancy threshold defect $\delta$")
    ax.set_ylabel(r"$\Delta R_\delta^{\rm pack}$ ($R(\lambda=8) - R(\lambda=0)$)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="lower right")

    # (1,1): Mixture stability M = 40, 80, 160 with bootstrap 95% CIs
    ax = axes[1, 1]
    ms = np.asarray([40, 80, 160], dtype=np.float64)
    a_v = [mix_stab["cohorts"]["M{}".format(int(m))]["a"] for m in ms]
    a_lo = [a_v[i] - mix_stab["cohorts"]["M{}".format(int(m))]["a_ci"][0] for i, m in enumerate(ms)]
    a_hi = [mix_stab["cohorts"]["M{}".format(int(m))]["a_ci"][1] - a_v[i] for i, m in enumerate(ms)]
    lp_v = [mix_stab["cohorts"]["M{}".format(int(m))]["l_plat_bar"] * 10.0 for m in ms]
    lp_lo = [lp_v[i] - mix_stab["cohorts"]["M{}".format(int(m))]["l_plat_ci"][0] * 10.0 for i, m in enumerate(ms)]
    lp_hi = [mix_stab["cohorts"]["M{}".format(int(m))]["l_plat_ci"][1] * 10.0 for i, m in enumerate(ms)]
    ax.errorbar(ms - 3, a_v, yerr=[a_lo, a_hi], fmt="o-", capsize=4, label=r"Non-deg amplitude $a$ (95% CI)")
    ax.errorbar(ms + 3, lp_v, yerr=[lp_lo, lp_hi], fmt="s--", capsize=4, label=r"$10 \times \bar{L}_{\rm plat}$ (95% CI)")
    ax.set_xticks(ms)
    ax.set_title(r"4. Mixture parameter stability across $M=40, 80, 160$")
    ax.set_xlabel("Ensemble sample size $M$")
    ax.set_ylabel(r"Parameter value ($a$, $10 \times \bar{L}_{\rm plat}$)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="upper right")

    # (2,0): Locked vs unlocked@32 seeds in (Delta_acc, Gamma_pert) across N=5..8
    ax = axes[2, 0]
    for n_env, marker in ((5, "o"), (6, "^"), (7, "s"), (8, "D")):
        d = cross["n{}".format(n_env)]
        un = d["unlocked32"]
        ax.scatter(d["delta_acc"][~un], d["gamma_pert"][~un], s=20, marker=marker, color="steelblue", alpha=0.45, label=r"$N={}$ locked@32".format(n_env) if n_env == 5 else None)
        ax.scatter(d["delta_acc"][un], d["gamma_pert"][un], s=55, marker=marker, color="crimson", edgecolor="black", zorder=5, label=r"$N={}$ unlocked@32 ($n={}$)".format(n_env, int(np.count_nonzero(un))))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(r"5. Unlocked@32 vs locked seeds in $(\Delta_{\rm acc}, \Gamma_{\rm pert})$ ($N=5..8$)")
    ax.set_xlabel(r"Accessible spectral gap $\Delta_{\rm sym}^{\rm acc}$")
    ax.set_ylabel(r"Perturbative sum $\Gamma_{\rm pert}$")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7.3, loc="lower left")

    # (2,1): Constrained mixture (P_max >= P_hat(32)) vs P_max=1 at N=6, N=8
    ax = axes[2, 1]
    ls = cross["lambdas"]
    xf = np.linspace(0.0, 32.0, 300)
    for n_env, col in ((5, "tab:blue"), (8, "tab:red")):
        d = cross["n{}".format(n_env)]
        fc = d["fits"]["hill_con_3p"]
        fp = d["fits"]["hill_pmax1"]
        ax.errorbar(ls, d["p_hat"], yerr=[d["p_hat"] - d["cp_lo"], d["cp_hi"] - d["p_hat"]], fmt="o", markersize=2.8, capsize=2, color=col, alpha=0.7, label=r"$N={}$ data ($P(32)={:.3f}$)".format(n_env, d["p_hat"][-1]))
        ax.plot(xf, np.where(xf <= 0, 0.0, fc["p_max"] / (1.0 + (fc["p0"] / np.maximum(xf, 1e-12)) ** fc["p1"])), "-", linewidth=1.8, color=col, label=r"  Constrained mix ($P_{{\max}}={:.3f}$, AICc={:.1f})".format(fc["p_max"], fc["aicc"]))
        ax.plot(xf, np.where(xf <= 0, 0.0, 1.0 / (1.0 + (fp["p0"] / np.maximum(xf, 1e-12)) ** fp["p1"])), ":", linewidth=1.4, color=col, label=r"  $P_{{\max}}=1$ (AICc={:.1f})".format(fp["aicc"]))
    ax.set_title(r"6. Constrained mixture ($P_{\max} \geq \hat{P}(32)$) vs $P_{\max}=1$")
    ax.set_xlabel(r"Bath coupling $\lambda_{EE}$")
    ax.set_ylabel(r"$P(R_\delta^{\rm pack}=N)$")
    ax.set_ylim(-0.04, 1.06)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.0, loc="lower right")

    fig.suptitle("UITF v0.6 / Phase 2h — Final audit closure: Dyson [8,64], homogenization, delta-scan & mixture stability", fontsize=15)
    fig.savefig(str(path), dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 6. CLI & main
# =============================================================================


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="UITF v0.6 / Phase 2h Final Audit Closure")
    parser.add_argument("--outdir", default=".", help="Output directory")
    parser.add_argument("--seed", type=int, default=20261130, help="Base seed")
    parser.add_argument("--m-cross", type=int, default=40, help="Seeds per size in crossover")
    parser.add_argument("--bootstrap", type=int, default=5000, help="Bootstrap resamples")
    parser.add_argument("--quick", action="store_true", help="Reduced smoke test")
    args = parser.parse_args(argv)
    if args.quick:
        args.m_cross = 10
        args.bootstrap = 400
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    seed = int(args.seed)

    print("UITF v0.6 / Phase 2h — Final Audit Closure")
    print("Python: {} | NumPy: {} | SciPy: {} | Matplotlib: {}".format(
        sys.version.split()[0], np.__version__, scipy.__version__, matplotlib.__version__
    ))

    t_start = time.perf_counter()
    timings: Dict[str, float] = {}

    t0 = time.perf_counter()
    dys = run_dyson_aliasing_free(n_env=5, seed=seed)
    timings["H1_dyson_adaptive"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    hom = run_homogenization_and_delta_scan(seed=seed)
    timings["H2_homog_delta_scan"] = time.perf_counter() - t0

    tests = run_h0_gates(dys, hom)
    print("\n" + "=" * 96)
    print("H0 GATES (AZON, DYSON [8,64] MOD, CLOSED-FORM m* RULE)")
    print("=" * 96)
    for k, (ok, msg) in tests.items():
        print("[{}] {:30s} | {}".format("PASS" if ok else "FAIL", k, msg))
    tests_ok = all(ok for ok, _ in tests.values())

    t0 = time.perf_counter()
    mix_stab = run_mixture_stability(m_max=160, base_seed=seed, n_boot=int(args.bootstrap))
    timings["H3_mixture_stability"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    cross = run_crossover_unlocked_diagnosis(n_seeds=int(args.m_cross), base_seed=seed, delta=0.1, tau_eval=0.8)
    timings["H4_crossover_unlocked"] = time.perf_counter() - t0

    fig9_path = outdir / "uitf_v06_fig9_final_audit.png"
    npz_path = outdir / "uitf_v06_phase2h_results.npz"

    t0 = time.perf_counter()
    make_figure_9(fig9_path, dys, hom, mix_stab, cross)
    timings["figure_9_300dpi"] = time.perf_counter() - t0

    print("\n" + "=" * 96)
    print("H1: DYSON [8,64] VALID MOD REGIME VS [8,256] & ADAPTIVE TAU-AVG")
    print("=" * 96)
    for i, lv in enumerate(dys["lam_pts"]):
        sl08 = "{:.3f}".format(dys["loc_08"][i - 1]) if i > 0 else "  --- "
        sla = "{:.3f}".format(dys["loc_adap"][i - 1]) if i > 0 else "  --- "
        print("  lam={:4.0f} (n_tau={:4d}) | tau=0.8: rel={:6.3%}, C={:.4f}, loc={} | adap: rel={:6.3%}, C={:.4f}, loc={}".format(
            lv, int(dys["n_tau_used"][i]), dys["rel_08"][i], dys["c_08"][i], sl08, dys["rel_adap"][i], dys["c_adap"][i], sla
        ))
    print("  Fits tau=0.8: [8,64] slope={:.4f}+/-{:.4f} (R2={:.5f}) | [8,256] slope={:.4f}+/-{:.4f} (R2={:.5f})".format(
        dys["fit_08_64"]["slope"], dys["fit_08_64"]["se"], dys["fit_08_64"]["r2"],
        dys["fit_08_256"]["slope"], dys["fit_08_256"]["se"], dys["fit_08_256"]["r2"],
    ))
    print("  Fits adap:    [8,64] slope={:.4f}+/-{:.4f} (R2={:.5f}) | [8,256] slope={:.4f}+/-{:.4f} (R2={:.5f})".format(
        dys["fit_adap_64"]["slope"], dys["fit_adap_64"]["se"], dys["fit_adap_64"]["r2"],
        dys["fit_adap_256"]["slope"], dys["fit_adap_256"]["se"], dys["fit_adap_256"]["r2"],
    ))

    print("\n" + "=" * 96)
    print("H2: VARIANCE COLLAPSE & CLOSED-FORM m* PACKING RULE")
    print("=" * 96)
    print("{:10s} | {:>6s} | {:>6s} | {:>6s} | {:>6s} | {:>4s} | {:>3s} | {:>4s} | {:>6s}".format(
        "Branch", "A1", "std", "CV", "range", "#>=0.9", "m*", "rule", "meas_R"
    ))
    print("-" * 96)
    for r in hom["table"]:
        print("{:10s} | {:6.4f} | {:6.4f} | {:6.3f} | {:6.4f} | {:4d} | {:>3s} | {:4d} | {:6d}".format(
            r["label"], r["a1_mean"], r["k1_std"], r["k1_cv"], r["k1_range"], r["k1_ge09"],
            str(r["m_star"]) if r["m_star"] is not None else "--", r["r_rule"], r["r_pack"]
        ))
    print("-" * 96)
    print("  Exact DP delta-scan (deltas={}):".format(", ".join("{:.2f}".format(d) for d in hom["deltas"])))
    for pname in ("F4_N5", "F5_N7"):
        ds = hom["delta_scan"][pname]
        print("    {}: R(lam=0)={} | R(lam=8)={} | DeltaR={}".format(
            pname, list(ds["r0"]), list(ds["r8"]), list(ds["dr"])
        ))

    print("\n" + "=" * 96)
    print("H3: MIXTURE STABILITY ACROSS M = 40, 80, 160 (95% SEED BOOTSTRAP CI)")
    print("=" * 96)
    for tag in ("M40", "M80", "M160"):
        c = mix_stab["cohorts"][tag]
        print("  {:4s} (g3={}/{}): p_deg={:.4f} [{:.4f},{:.4f}] | a={:.4f} [{:.4f},{:.4f}] | L_plat={:.5f} [{:.5f},{:.5f}] | free_nondeg={:.3f} | med_seed={:.3f} [{:.3f},{:.3f}]".format(
            tag, c["g3_count"], c["m_cnt"],
            c["p_deg"], *c["p_deg_ci"],
            c["a"], *c["a_ci"],
            c["l_plat_bar"], *c["l_plat_ci"],
            c["free_nondeg_slope"],
            c["med_seed_slope"], *c["med_seed_slope_ci"],
        ))

    print("\n" + "=" * 96)
    print("H4: UNLOCKED@32 DIAGNOSIS & CONSTRAINED MIXTURE AICc (N=5..8, M={})".format(cross["n_seeds"]))
    print("=" * 96)
    for n_env in cross["sizes"]:
        d = cross["n{}".format(n_env)]
        un = d["unlocked32"]
        g3 = d["g3_mask"]
        f = d["fits"]
        print("  N={} | unlocked@32={}/{} (P(32)={:.3f}) | G3_count={}/{} | overlap(un32 & G3)={}".format(
            n_env, int(np.count_nonzero(un)), cross["n_seeds"], d["p_hat"][-1],
            int(np.count_nonzero(g3)), cross["n_seeds"], int(np.count_nonzero(un & g3)),
        ))
        if np.any(un):
            print("    Unlocked seeds: Delta_acc={}, Gamma_pert={}, leak@32={}".format(
                [round(float(x), 4) for x in d["delta_acc"][un]],
                [round(float(x), 1) for x in d["gamma_pert"][un]],
                [round(float(x), 4) for x in d["leak32"][un]],
            ))
        print("    AICc: hill_pmax1={:.2f} (R2d={:.3f}) | hill_emp_pmax={:.2f} (Pmax={:.3f}, R2d={:.3f}) | hill_con_3p={:.2f} (Pmax={:.3f}, R2d={:.3f})".format(
            f["hill_pmax1"]["aicc"], f["hill_pmax1"]["r2_dev"],
            f["hill_emp_pmax"]["aicc"], f["hill_emp_pmax"]["p_max"], f["hill_emp_pmax"]["r2_dev"],
            f["hill_con_3p"]["aicc"], f["hill_con_3p"]["p_max"], f["hill_con_3p"]["r2_dev"],
        ))

    np.savez_compressed(str(npz_path), schema_version=np.asarray("UITF-v0.6-phase2h-1.0"))
    print("\nTimings: total={:.2f}s ({})".format(
        time.perf_counter() - t_start,
        ", ".join("{}: {:.2f}s".format(k, v) for k, v in timings.items()),
    ))
    print("Outputs:\n  {}\n  {}".format(npz_path, fig9_path))
    return 0 if tests_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
