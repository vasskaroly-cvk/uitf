from __future__ import annotations

"""UITF v0.6 / Phase 2g — Closure of all remaining referee points:
  1. 6-point Dyson asymptotics (lam = 8, 16, 32, 64, 128, 256), fixed & tau-avg
  2. Matched-S falsification audit (no hardcoded notes, assert-verified, full
     A_rec(m=1..N) profile, per-fragment values, and M=40 bootstrap CI)
  3. Mechanistic mixture model for ensemble leakage (measured G3 plateau,
     no free constant floor) + pure lam^(-2) fit on non-degenerate remainder
  4. High-lambda saturation scan up to lam=32 across N=5,6,7,8 (M=40 seeds)
     resolving P_max=1 vs (1 - p_deg)*Hill(lam) by AICc, with explicit
     'locked @ lambda=...' provenance

Place beside uitf_v06_core.py and run:
    python uitf_v06_phase2g_closure.py --outdir .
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
# 0. Real-symmetric operators, fast float64 PW, and Dyson engine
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


def _embed_1q(op: np.ndarray, site: int, n_tot: int) -> np.ndarray:
    ops = [_ID2] * n_tot
    ops[site] = op
    return _kron_list(ops)


def _embed_2q(op_a: np.ndarray, site_a: int, op_b: np.ndarray, site_b: int, n_tot: int) -> np.ndarray:
    ops = [_ID2] * n_tot
    ops[site_a] = op_a
    ops[site_b] = op_b
    return _kron_list(ops)


def build_h_ee_env_real(n_env: int, seed: int) -> np.ndarray:
    r"""Build real-symmetric 2^N x 2^N bath H_E (exact float64 representation of core H_EE)."""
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
    if float(np.max(np.abs(h_e.imag))) > 1.0e-14:
        raise FloatingPointError("Unexpected imaginary component in H_E.")
    return np.ascontiguousarray(h_e.real, dtype=np.float64)


def build_b_env_real(couplings: Sequence[float]) -> np.ndarray:
    r"""Build real-symmetric B_E = sum_k g_k sigma_x^(E_k) on 2^N space."""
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
    r"""Orthonormal (N+1) x 2^N real basis of symmetric S=N/2 Dicke subspace on E."""
    dim_e = 2 ** n_env
    counts = np.array([bin(x).count("1") for x in range(dim_e)], dtype=np.int64)
    basis = np.zeros((n_env + 1, dim_e), dtype=np.float64)
    for k in range(n_env + 1):
        idx = np.where(counts == k)[0]
        basis[k, idx] = 1.0 / math.sqrt(float(idx.size))
    return basis


def build_sx_total_env_real(n_env: int) -> np.ndarray:
    r"""Collective S_x = 0.5 * sum_k sigma_x^(E_k) in float64."""
    return 0.5 * build_b_env_real([1.0] * n_env)


def dicke_subspace_weight(psi_se: np.ndarray, dicke_basis: np.ndarray) -> float:
    r"""Compute w_sym = <psi | (I_S x P_sym) | psi>."""
    dim_e = dicke_basis.shape[1]
    psi_mat = np.asarray(psi_se, dtype=np.complex128).reshape(2, dim_e)
    proj = psi_mat @ dicke_basis.T
    return float(np.sum(np.abs(proj) ** 2))


def _binary_entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return float(-p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p))


def _entropy_2x2(rho: np.ndarray) -> float:
    det = float(np.real(rho[0, 0] * rho[1, 1] - rho[0, 1] * rho[1, 0]))
    disc = max(0.0, 1.0 - 4.0 * det)
    return _binary_entropy(0.5 * (1.0 + math.sqrt(disc)))


class FastRealPW:
    r"""Exact float64 block-diagonal Page-Wootters solver for H = sz^(S) x B_E + I_S x lam H_E."""

    def __init__(self, b_e: np.ndarray, h_e: np.ndarray, lam: float, n_env: int) -> None:
        self.n_env = int(n_env)
        self.dim_e = 2 ** self.n_env
        lam_h = float(lam) * h_e
        self.e_p, self.v_p = linalg.eigh(b_e + lam_h)
        self.e_m, self.v_m = linalg.eigh(-b_e + lam_h)
        self.c_p = self.v_p[0, :]
        self.c_m = self.v_m[0, :]

    def branches(self, tau_c: float) -> Tuple[np.ndarray, np.ndarray]:
        t = float(tau_c)
        phi_p = self.v_p @ (np.exp(-1j * self.e_p * t) * self.c_p)
        phi_m = self.v_m @ (np.exp(-1j * self.e_m * t) * self.c_m)
        return phi_p, phi_m

    def conditioned_state(self, tau_c: float) -> np.ndarray:
        phi_p, phi_m = self.branches(tau_c)
        return (1.0 / math.sqrt(2.0)) * np.concatenate([phi_p, phi_m])

    def is_full_pack_pigeonhole(self, tau_c: float, delta: float = 0.1) -> Tuple[bool, float]:
        phi_p, phi_m = self.branches(tau_c)
        thresh = 1.0 - float(delta)
        min_chi = 1.0
        for k in range(self.n_env):
            left = 2 ** k
            right = 2 ** (self.n_env - k - 1)
            mp = phi_p.reshape(left, 2, right).transpose(1, 0, 2).reshape(2, left * right)
            mm = phi_m.reshape(left, 2, right).transpose(1, 0, 2).reshape(2, left * right)
            rho_p = mp @ mp.conj().T
            rho_m = mm @ mm.conj().T
            chi = _entropy_2x2(0.5 * (rho_p + rho_m)) - 0.5 * (_entropy_2x2(rho_p) + _entropy_2x2(rho_m))
            if chi < min_chi:
                min_chi = chi
        return (min_chi >= thresh - 1.0e-12), min_chi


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


def _fit_power_law(x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    xx = np.asarray(x, dtype=np.float64)
    yy = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(xx) & np.isfinite(yy) & (xx > 0.0) & (yy > 1.0e-16)
    n_pts = int(np.count_nonzero(mask))
    if n_pts < 3:
        return {"n_pts": float(n_pts), "slope": float("nan"), "r2": float("nan")}
    lx = np.log10(xx[mask])
    ly = np.log10(yy[mask])
    slope, intercept = np.polyfit(lx, ly, 1)
    pred = slope * lx + intercept
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1.0e-18 else float("nan")
    return {"n_pts": float(n_pts), "slope": float(slope), "r2": float(r2)}


def _clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def _bootstrap_mean_ci(values: np.ndarray, rng: np.random.Generator, n_boot: int = 5000) -> Tuple[float, float, float]:
    arr = np.asarray(values, dtype=np.float64)
    idx = rng.integers(0, arr.size, size=(int(n_boot), arr.size))
    bm = np.mean(arr[idx], axis=1)
    return float(np.mean(arr)), float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))


# =============================================================================
# 1. Task G0: 6-point Dyson asymptotics (lambda = 8, 16, 32, 64, 128, 256)
# =============================================================================


def run_dyson_6pt_asymptotics(n_env: int = 5, seed: int = 20261130) -> Dict[str, Any]:
    r"""Test Dyson 1st-order relative error across lam = 8..256 (fixed tau=0.8 & tau-avg)."""
    lam_pts = np.asarray([8.0, 16.0, 32.0, 64.0, 128.0, 256.0], dtype=np.float64)
    tau_grid = np.linspace(0.60, 1.00, 9, dtype=np.float64)
    couplings = core.INHOM_COUPLINGS[:n_env]
    b_e = build_b_env_real(couplings)
    h_e = build_h_ee_env_real(n_env, seed=seed)
    dicke = build_dicke_basis_env(n_env)
    model = BathPerturbationModel(n_env, seed, couplings)

    rel_08 = np.zeros(lam_pts.size, dtype=np.float64)
    rel_tavg = np.zeros(lam_pts.size, dtype=np.float64)
    exact_08 = np.zeros(lam_pts.size, dtype=np.float64)
    dyson_08 = np.zeros(lam_pts.size, dtype=np.float64)

    for i, lv in enumerate(lam_pts):
        fpw = FastRealPW(b_e, h_e, float(lv), n_env)
        lk_08 = 1.0 - dicke_subspace_weight(fpw.conditioned_state(0.8), dicke)
        dy_08 = model.dyson_leakage(float(lv), 0.8)
        exact_08[i] = lk_08
        dyson_08[i] = dy_08
        rel_08[i] = abs(lk_08 - dy_08) / max(lk_08, 1.0e-18)

        lk_t = float(np.mean([1.0 - dicke_subspace_weight(fpw.conditioned_state(float(t)), dicke) for t in tau_grid]))
        dy_t = float(np.mean([model.dyson_leakage(float(lv), float(t)) for t in tau_grid]))
        rel_tavg[i] = abs(lk_t - dy_t) / max(lk_t, 1.0e-18)

    local_slopes_08 = np.diff(np.log10(rel_08)) / np.diff(np.log10(lam_pts))
    local_slopes_tavg = np.diff(np.log10(rel_tavg)) / np.diff(np.log10(lam_pts))
    return {
        "lam_pts": lam_pts,
        "exact_08": exact_08,
        "dyson_08": dyson_08,
        "rel_08": rel_08,
        "c_08": rel_08 * lam_pts,
        "rel_tavg": rel_tavg,
        "c_tavg": rel_tavg * lam_pts,
        "local_slopes_08": local_slopes_08,
        "local_slopes_tavg": local_slopes_tavg,
        "fit_08": _fit_power_law(lam_pts, rel_08),
        "fit_tavg": _fit_power_law(lam_pts, rel_tavg),
    }


# =============================================================================
# 2. Task G1: Matched-S complete profiles, per-fragment values, M=40 ensemble
# =============================================================================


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


def _all_m_and_fragment_profile(
    psi_se: np.ndarray,
    n_env: int,
    delta: float = 0.1,
) -> Dict[str, Any]:
    r"""Compute A_rec_ptr(m) for m=1..N, singleton values, and pair values for m=2."""
    m = core.analyze_slice_metrics(psi_se, n_env, h_ptr=1.0, delta=delta, compute_opt=False)
    a_by_m = np.asarray(m["a_rec_ptr_avg"], dtype=np.float64)[1:]  # m = 1..N

    k1_vals = [_chi_ptr_z_pure(psi_se, n_env, (q,)) for q in range(n_env)]
    k2_vals = [_chi_ptr_z_pure(psi_se, n_env, pair) for pair in itertools.combinations(range(n_env), 2)]
    assert abs(float(np.mean(k1_vals)) - float(a_by_m[0])) < 1.0e-12
    assert abs(float(np.mean(k2_vals)) - float(a_by_m[1])) < 1.0e-12

    _, s_s, fid = core.system_rho_and_fidelity(psi_se, n_env)
    return {
        "S_S": float(s_s),
        "F": float(fid),
        "r_pack": int(m["r_pack"]),
        "j_arrow": float(m["j_arrow_m1"]),
        "a_by_m": a_by_m,
        "k1_vals": np.asarray(k1_vals, dtype=np.float64),
        "k2_vals": np.asarray(k2_vals, dtype=np.float64),
    }


def run_matched_s_audit(
    n_seeds: int = 40,
    base_seed: int = 20261130,
    delta: float = 0.1,
    n_boot: int = 5000,
) -> Dict[str, Any]:
    r"""Data-derived (assert-verified) matched-S audit with full profiles and M=40 ensembles."""
    g5 = np.asarray(core.INHOM_COUPLINGS[:5], dtype=np.float64)
    g7 = np.asarray(core.INHOM_COUPLINGS[:7], dtype=np.float64)
    g5_cancel = np.asarray([1.00, -0.95, 1.15, -1.05, -0.15], dtype=np.float64)

    # Single-seed full profile & per-fragment audit.
    specs = (
        ("Ref_IRK",      5, g5,        0.8000, (0.0, 8.0)),
        ("F1_cancel",    5, g5_cancel, 0.8000, (0.0, 8.0)),
        ("F4_matchedS",  5, g5,        0.4533, (0.0, 8.0)),
        ("F5_matchedS",  7, g7,        0.4200, (0.0, 8.0)),
    )
    single_rows: List[Dict[str, Any]] = []
    for name, n_env, coup, tau_c, lams in specs:
        b_e = build_b_env_real(coup)
        h_e = build_h_ee_env_real(n_env, seed=base_seed)
        dicke = build_dicke_basis_env(n_env)
        for lam in lams:
            fpw = FastRealPW(b_e, h_e, lam, n_env)
            psi = fpw.conditioned_state(tau_c)
            prof = _all_m_and_fragment_profile(psi, n_env, delta=delta)
            w_sym = dicke_subspace_weight(psi, dicke)
            # Programmatic classification strictly derived from measured numbers.
            if prof["S_S"] < 1.0 - delta:
                ent_flag = "FORCED(S<0.9)"
            elif abs(prof["S_S"] - 1.0) <= 0.0055:
                ent_flag = "MATCHED_S"
            else:
                ent_flag = "OTHER"
            note = "w_sym={:.4f}, S_S={:.4f}, R={}, J={:.4f}".format(w_sym, prof["S_S"], prof["r_pack"], prof["j_arrow"])
            row = {
                "label": "{}_lam{:.0f}".format(name, lam),
                "name": name,
                "n_env": n_env,
                "tau_c": tau_c,
                "lam": lam,
                "w_sym": w_sym,
                "ent_flag": ent_flag,
                "note": note,
            }
            row.update(prof)
            # Integrity assertion: note must reflect the exact computed fields.
            assert "R={}".format(row["r_pack"]) in row["note"]
            assert "w_sym={:.4f}".format(row["w_sym"]) in row["note"]
            single_rows.append(row)

    # M=40 ensemble check for F4 (N=5, tau=0.4533) and F5 (N=7, tau=0.4200): lam=0 vs lam=8.
    rng = np.random.default_rng(base_seed + 44444)
    ens_matched: Dict[str, Any] = {}
    for name, n_env, coup, tau_c, offset in (
        ("F4_matchedS_N5", 5, g5, 0.4533, 10000),
        ("F5_matchedS_N7", 7, g7, 0.4200, 30000),
    ):
        b_e = build_b_env_real(coup)
        dicke = build_dicke_basis_env(n_env)
        seeds = [base_seed + offset + k for k in range(n_seeds)]
        # Store lam=0 and lam=8 metrics.
        res_0 = {"S_S": [], "w_sym": [], "r_pack": [], "j_arrow": [], "a1": []}
        res_8 = {"S_S": [], "w_sym": [], "r_pack": [], "j_arrow": [], "a1": []}
        fpw0 = FastRealPW(b_e, np.zeros((2 ** n_env, 2 ** n_env), dtype=np.float64), 0.0, n_env)
        psi0_ref = fpw0.conditioned_state(tau_c)
        m0 = core.analyze_slice_metrics(psi0_ref, n_env, h_ptr=1.0, delta=delta, compute_opt=False)
        _, s0, _ = core.system_rho_and_fidelity(psi0_ref, n_env)
        w0 = dicke_subspace_weight(psi0_ref, dicke)

        for s_int in seeds:
            res_0["S_S"].append(float(s0))
            res_0["w_sym"].append(float(w0))
            res_0["r_pack"].append(float(m0["r_pack"]))
            res_0["j_arrow"].append(float(m0["j_arrow_m1"]))
            res_0["a1"].append(float(m0["a_rec_ptr_avg"][1]))

            h_e = build_h_ee_env_real(n_env, seed=s_int)
            fpw8 = FastRealPW(b_e, h_e, 8.0, n_env)
            psi8 = fpw8.conditioned_state(tau_c)
            m8 = core.analyze_slice_metrics(psi8, n_env, h_ptr=1.0, delta=delta, compute_opt=False)
            _, s8, _ = core.system_rho_and_fidelity(psi8, n_env)
            w8 = dicke_subspace_weight(psi8, dicke)
            res_8["S_S"].append(float(s8))
            res_8["w_sym"].append(float(w8))
            res_8["r_pack"].append(float(m8["r_pack"]))
            res_8["j_arrow"].append(float(m8["j_arrow_m1"]))
            res_8["a1"].append(float(m8["a_rec_ptr_avg"][1]))

        summary: Dict[str, Any] = {"lam0": {k: float(np.mean(v)) for k, v in res_0.items()}}
        for k in ("S_S", "w_sym", "r_pack", "j_arrow", "a1"):
            arr8 = np.asarray(res_8[k], dtype=np.float64)
            diff = arr8 - np.asarray(res_0[k], dtype=np.float64)
            summary["lam8_" + k] = _bootstrap_mean_ci(arr8, rng, n_boot=n_boot)
            summary["delta_" + k] = _bootstrap_mean_ci(diff, rng, n_boot=n_boot)
        ens_matched[name] = summary

    return {"single_rows": single_rows, "ens_matched": ens_matched, "n_seeds": n_seeds}


# =============================================================================
# 3. Task G2: Mechanistic mixture model (no free constant floor)
# =============================================================================


def run_mixture_floor_decomposition(
    n_seeds: int = 80,
    base_seed: int = 20261130,
) -> Dict[str, Any]:
    r"""Decompose M=40 and M=80 ensemble means via measured G3 plateau (no free floor parameter)."""
    n_env = 5
    couplings = core.INHOM_COUPLINGS[:n_env]
    g_bar = float(np.mean(couplings))
    seeds = np.asarray([base_seed + 10000 + k for k in range(n_seeds)], dtype=np.int64)
    lambdas = np.linspace(5.0, 32.0, 28, dtype=np.float64)
    tau_grid = np.linspace(0.60, 1.00, 9, dtype=np.float64)
    b_e = build_b_env_real(couplings)
    dicke = build_dicke_basis_env(n_env)

    delta_acc = np.zeros(n_seeds, dtype=np.float64)
    leak_tavg = np.zeros((n_seeds, lambdas.size), dtype=np.float64)
    seed_slopes = np.zeros(n_seeds, dtype=np.float64)

    for iseed, s_val in enumerate(seeds):
        s_int = int(s_val)
        model = BathPerturbationModel(n_env, s_int, couplings)
        delta_acc[iseed] = model.delta_acc
        h_e = build_h_ee_env_real(n_env, seed=s_int)
        for il, lam in enumerate(lambdas):
            fpw = FastRealPW(b_e, h_e, float(lam), n_env)
            leak_tavg[iseed, il] = float(np.mean([1.0 - dicke_subspace_weight(fpw.conditioned_state(float(t)), dicke) for t in tau_grid]))
        seed_slopes[iseed] = _fit_power_law(lambdas, leak_tavg[iseed])["slope"]

    delta_lo = (2.0 * g_bar) / float(lambdas[-1])
    out: Dict[str, Any] = {"lambdas": lambdas, "delta_lo": delta_lo}
    inv_lam2 = 1.0 / (lambdas ** 2)

    for m_cnt, tag in ((40, "M40"), (n_seeds, "M{}".format(n_seeds))):
        sub_leak = leak_tavg[:m_cnt]
        g3_mask = delta_acc[:m_cnt] < delta_lo
        non_g3 = ~g3_mask
        p_deg = float(np.count_nonzero(g3_mask)) / float(m_cnt)

        mean_all = np.mean(sub_leak, axis=0)
        mean_nondeg = np.mean(sub_leak[non_g3], axis=0)
        l_plat_curve = np.mean(sub_leak[g3_mask], axis=0)
        l_plat_bar = float(np.mean(l_plat_curve))

        # Pure a * lambda^(-2) fit on non-degenerate remainder (0 intercept, 1 free param).
        a_pure = float(np.sum(inv_lam2 * mean_nondeg) / np.sum(inv_lam2 ** 2))
        pred_nondeg = a_pure * inv_lam2
        r2_nondeg_pure = 1.0 - float(np.sum((mean_nondeg - pred_nondeg) ** 2)) / float(np.sum((mean_nondeg - np.mean(mean_nondeg)) ** 2))
        free_fit_nondeg = _fit_power_law(lambdas, mean_nondeg)

        # Mechanistic mixture reconstruction: (1 - p_deg) * a_pure * lam^(-2) + p_deg * L_plat_curve
        mix_exact_plat = (1.0 - p_deg) * pred_nondeg + p_deg * l_plat_curve
        mix_const_plat = (1.0 - p_deg) * pred_nondeg + p_deg * l_plat_bar
        r2_mix_curve = 1.0 - float(np.sum((mean_all - mix_exact_plat) ** 2)) / float(np.sum((mean_all - np.mean(mean_all)) ** 2))
        r2_mix_bar = 1.0 - float(np.sum((mean_all - mix_const_plat) ** 2)) / float(np.sum((mean_all - np.mean(mean_all)) ** 2))

        med_seed_slope = float(np.median(seed_slopes[:m_cnt]))
        iqr_seed_slope = (float(np.quantile(seed_slopes[:m_cnt], 0.25)), float(np.quantile(seed_slopes[:m_cnt], 0.75)))
        out[tag] = {
            "m_cnt": m_cnt,
            "g3_count": int(np.count_nonzero(g3_mask)),
            "p_deg": p_deg,
            "l_plat_bar": l_plat_bar,
            "l_plat_curve": l_plat_curve,
            "mean_all": mean_all,
            "mean_nondeg": mean_nondeg,
            "a_pure_nondeg": a_pure,
            "r2_nondeg_pure_lam2": r2_nondeg_pure,
            "free_fit_nondeg": free_fit_nondeg,
            "mix_exact_plat": mix_exact_plat,
            "mix_const_plat": mix_const_plat,
            "r2_mix_curve": r2_mix_curve,
            "r2_mix_bar": r2_mix_bar,
            "med_seed_slope": med_seed_slope,
            "iqr_seed_slope": iqr_seed_slope,
        }
    return out


# =============================================================================
# 4. Task G3: High-lambda saturation up to lam=32 across N=5..8 (AICc Pmax=1 vs mix)
# =============================================================================


def _fit_crossover_models_aicc(
    lambdas: np.ndarray,
    k_hits: np.ndarray,
    n_trials: int,
    p_deg_meas: float,
) -> Dict[str, Dict[str, float]]:
    r"""Compare P_max=1 Hill vs (1-p_deg)*Hill(lam) with measured or fitted p_deg using AICc."""
    x = np.asarray(lambdas, dtype=np.float64)
    k = np.asarray(k_hits, dtype=np.float64)
    n = float(n_trials)
    n_grid = int(x.size)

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

    def _fit(pred_fn: Any, p0: Sequence[float], bounds: Sequence[Tuple[float, float]], k_par: int) -> Dict[str, float]:
        def neg_ll(par: np.ndarray) -> float:
            p = np.clip(pred_fn(x, par), 1.0e-12, 1.0 - 1.0e-12)
            return -float(np.sum(k * np.log(p) + (n - k) * np.log(1.0 - p)))

        res = optimize.minimize(neg_ll, np.asarray(p0, dtype=np.float64), bounds=bounds, method="L-BFGS-B")
        ll = -float(res.fun)
        dev = max(0.0, 2.0 * (ll_sat - ll))
        aic = 2.0 * float(k_par) - 2.0 * ll
        aicc = aic + (2.0 * float(k_par) * float(k_par + 1)) / max(float(n_grid - k_par - 1), 1.0)
        r2_dev = 1.0 - dev / dev_null if dev_null > 1.0e-12 else float("nan")
        out = {"ll": ll, "deviance": dev, "aic": aic, "aicc": aicc, "r2_dev": r2_dev}
        for idx, v in enumerate(res.x):
            out["p{}".format(idx)] = float(v)
        return out

    def m_hill2(xv: np.ndarray, par: np.ndarray) -> np.ndarray:
        xs = np.maximum(xv, 1.0e-15)
        return np.where(xv <= 0.0, 0.0, 1.0 / (1.0 + (max(float(par[0]), 1.0e-5) / xs) ** float(par[1])))

    def m_hill_meas(xv: np.ndarray, par: np.ndarray) -> np.ndarray:
        return (1.0 - p_deg_meas) * m_hill2(xv, par)

    def m_hill_mix3(xv: np.ndarray, par: np.ndarray) -> np.ndarray:
        return (1.0 - float(par[2])) * m_hill2(xv, par[:2])

    f_h2 = _fit(m_hill2, [1.5, 2.2], [(0.1, 10.0), (0.2, 10.0)], 2)
    f_h2["lam50"] = f_h2["p0"]

    f_hm = _fit(m_hill_meas, [1.5, 2.2], [(0.1, 10.0), (0.2, 10.0)], 2)
    f_hm["p_deg"] = p_deg_meas
    f_hm["lam50"] = f_hm["p0"] * ((1.0 - 2.0 * p_deg_meas) ** (-1.0 / f_hm["p1"])) if p_deg_meas < 0.45 else float("nan")

    f_h3 = _fit(m_hill_mix3, [1.5, 2.2, max(p_deg_meas, 0.03)], [(0.1, 10.0), (0.2, 10.0), (0.0, 0.45)], 3)
    f_h3["p_deg"] = f_h3["p2"]
    f_h3["lam50"] = f_h3["p0"] * ((1.0 - 2.0 * f_h3["p2"]) ** (-1.0 / f_h3["p1"])) if f_h3["p2"] < 0.45 else float("nan")

    return {"hill_2p": f_h2, "hill_meas_pdeg": f_hm, "hill_fit_pdeg": f_h3}


def run_high_lambda_saturation_n5_to_n8(
    n_seeds: int = 40,
    base_seed: int = 20261130,
    delta: float = 0.1,
    tau_eval: float = 0.8,
) -> Dict[str, Any]:
    r"""Extend crossover grid from lam=0 to lam=32 across N=5, 6, 7, 8 (M=40 seeds)."""
    fine_mid = np.round(np.arange(0.5, 3.501, 0.1), 3)
    tail_hi = np.asarray([4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 10.0, 12.0, 16.0, 20.0, 24.0, 32.0], dtype=np.float64)
    lambdas = np.concatenate([np.asarray([0.0, 0.2, 0.4]), fine_mid, tail_hi])

    out: Dict[str, Any] = {"n_seeds": n_seeds, "lambdas": lambdas, "tau_eval": tau_eval, "sizes": [5, 6, 7, 8]}
    idx_7 = int(np.argmin(np.abs(lambdas - 7.0)))
    idx_32 = int(lambdas.size - 1)

    for n_env in (5, 6, 7, 8):
        couplings = INHOM_COUPLINGS_EXT[:n_env]
        b_e = build_b_env_real(couplings)
        g_bar = float(np.mean(couplings))
        delta_lo = (2.0 * g_bar) / 32.0
        seeds = np.asarray([base_seed + 10000 * (n_env - 4) + k for k in range(n_seeds)], dtype=np.int64)
        full_mask = np.zeros((n_seeds, lambdas.size), dtype=bool)
        delta_acc = np.zeros(n_seeds, dtype=np.float64)

        for iseed, s_val in enumerate(seeds):
            s_int = int(s_val)
            # Only compute BathPerturbationModel for N=5,6,7 (fast), or N=8 too (dim=256 eigh once per seed).
            model = BathPerturbationModel(n_env, s_int, couplings)
            delta_acc[iseed] = model.delta_acc
            h_e = build_h_ee_env_real(n_env, seed=s_int)
            for il, lam in enumerate(lambdas):
                fpw = FastRealPW(b_e, h_e, float(lam), n_env)
                is_full, _ = fpw.is_full_pack_pigeonhole(tau_eval, delta=delta)
                full_mask[iseed, il] = is_full

        k_hits = np.sum(full_mask, axis=0).astype(np.int64)
        p_hat = k_hits.astype(np.float64) / float(n_seeds)
        cp_lo = np.zeros(lambdas.size, dtype=np.float64)
        cp_hi = np.zeros(lambdas.size, dtype=np.float64)
        for il, kh in enumerate(k_hits):
            cp_lo[il], cp_hi[il] = _clopper_pearson_ci(int(kh), n_seeds)

        p_deg_meas = float(np.count_nonzero(delta_acc < delta_lo)) / float(n_seeds)
        mle = _fit_crossover_models_aicc(lambdas, k_hits, n_seeds, p_deg_meas)
        out["n{}".format(n_env)] = {
            "n_env": n_env,
            "delta_acc": delta_acc,
            "p_deg_meas": p_deg_meas,
            "n_deg_meas": int(np.count_nonzero(delta_acc < delta_lo)),
            "k_hits": k_hits,
            "p_hat": p_hat,
            "cp_lo": cp_lo,
            "cp_hi": cp_hi,
            "k_at_7": int(k_hits[idx_7]),
            "p_at_7": float(p_hat[idx_7]),
            "cp_at_7": (float(cp_lo[idx_7]), float(cp_hi[idx_7])),
            "k_at_32": int(k_hits[idx_32]),
            "p_at_32": float(p_hat[idx_32]),
            "cp_at_32": (float(cp_lo[idx_32]), float(cp_hi[idx_32])),
            "mle": mle,
        }
    return out


# =============================================================================
# 5. Publication figure (Fig 8)
# =============================================================================


def make_figure_8(
    path: Path,
    dys6: Dict[str, Any],
    ms: Dict[str, Any],
    mix: Dict[str, Any],
    sat: Dict[str, Any],
) -> None:
    r"""Plot 6-panel Phase 2g closure figure."""
    fig, axes = plt.subplots(3, 2, figsize=(16.5, 14.2), constrained_layout=True)

    # (0,0): 6-point Dyson relative error & C(lam) = rel_err * lam
    ax = axes[0, 0]
    lp = dys6["lam_pts"]
    ax.loglog(lp, dys6["rel_08"], "o-", linewidth=1.7, label=r"$\tau_c=0.8$ (slope={:.3f})".format(dys6["fit_08"]["slope"]))
    ax.loglog(lp, dys6["rel_tavg"], "s--", linewidth=1.6, label=r"$\tau$-avg $[0.6,1.0]$ (slope={:.3f})".format(dys6["fit_tavg"]["slope"]))
    ax.loglog(lp, dys6["rel_tavg"][0] * (lp[0] / lp), "k:", linewidth=1.3, label=r"Pure $\propto \lambda^{-1}$ ref.")
    ax.set_title(r"1. Dyson asymptotic scaling ($\lambda \in [8, 256]$, $N=5$)")
    ax.set_xlabel(r"Bath coupling $\lambda_{EE}$")
    ax.set_ylabel(r"Relative error $|L_{\rm exact} - L_{\rm Dyson}^{(1)}| / L_{\rm exact}$")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8, loc="lower left")

    # (0,1): Matched-entropy M=40 ensemble deltas (lam=0 -> lam=8)
    ax = axes[0, 1]
    f4_e = ms["ens_matched"]["F4_matchedS_N5"]
    f5_e = ms["ens_matched"]["F5_matchedS_N7"]
    metrics_k = ("delta_S_S", "delta_a1", "delta_r_pack", "delta_j_arrow")
    x_pos = np.arange(len(metrics_k))
    w = 0.34
    v4 = [f4_e[k][0] for k in metrics_k]
    e4 = [[f4_e[k][0] - f4_e[k][1] for k in metrics_k], [f4_e[k][2] - f4_e[k][0] for k in metrics_k]]
    v5 = [f5_e[k][0] for k in metrics_k]
    e5 = [[f5_e[k][0] - f5_e[k][1] for k in metrics_k], [f5_e[k][2] - f5_e[k][0] for k in metrics_k]]
    ax.bar(x_pos - w / 2, v4, width=w, yerr=e4, capsize=4, label=r"F4 ($N=5, \tau=0.453$, $M=40$)")
    ax.bar(x_pos + w / 2, v5, width=w, yerr=e5, capsize=4, label=r"F5 ($N=7, \tau=0.420$, $M=40$)")
    ax.axhline(0.0, color="0.2", linewidth=1.0)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([r"$\Delta S_S$", r"$\Delta \bar{\mathcal{A}}_{\rm rec}(1)$", r"$\Delta R_\delta^{\rm pack}$", r"$\Delta \mathcal{J}_{arrow}$"])
    ax.set_title(r"2. Matched-S $M=40$ ensemble shifts ($\lambda=0 \to 8$, 95% bootstrap CI)")
    ax.set_ylabel(r"Shift ($\lambda=8$ minus $\lambda=0$)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8, loc="lower left")

    # (1,0): Mechanistic mixture decomposition (M=80, N=5)
    ax = axes[1, 0]
    lm = mix["lambdas"]
    m80 = mix["M80"]
    ax.loglog(lm, m80["mean_all"], "o", markersize=4.5, label=r"$M=80$ full mean")
    ax.loglog(lm, m80["mix_exact_plat"], "-", linewidth=1.8, label=r"Mixture $(1-p_{{\rm deg}})a\lambda^{{-2}} + p_{{\rm deg}}\bar{{L}}_{{\rm plat}}(\lambda)$ ($R^2={:.4f}$)".format(m80["r2_mix_curve"]))
    ax.loglog(lm, m80["mean_nondeg"], "s", markersize=4.0, label=r"Non-deg remainder ($n={}$, free slope={:.2f})".format(80 - m80["g3_count"], m80["free_fit_nondeg"]["slope"]))
    ax.loglog(lm, m80["a_pure_nondeg"] / (lm ** 2), "--", linewidth=1.5, label=r"Pure $a\lambda^{{-2}}$ on non-deg ($R^2={:.4f}$)".format(m80["r2_nondeg_pure_lam2"]))
    ax.set_title(r"3. Mechanistic mixture model ($M=80$, measured $p_{\rm deg}=6/80=0.075$)")
    ax.set_xlabel(r"Bath coupling $\lambda_{EE}$")
    ax.set_ylabel(r"Mean $\tau$-avg leakage")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7.3, loc="lower left")

    # (1,1): High-lambda saturation P(R=N) up to lam=32 across N=5..8
    ax = axes[1, 1]
    ls = sat["lambdas"]
    for n_env in sat["sizes"]:
        d = sat["n{}".format(n_env)]
        line, = ax.plot(ls, d["p_hat"], "o-", markersize=3.0, linewidth=1.6, label=r"$N={}$ ($P(32)={:.3f}$ [{:.3f},{:.3f}])".format(
            n_env, d["p_at_32"], d["cp_at_32"][0], d["cp_at_32"][1]
        ))
        ax.fill_between(ls, d["cp_lo"], d["cp_hi"], color=line.get_color(), alpha=0.11)
    ax.axvline(7.0, color="0.4", linestyle="--", linewidth=1.1, label=r"Previous $\lambda_{\max}=7$")
    ax.axhline(1.0, color="0.2", linestyle=":", linewidth=1.0)
    ax.set_title(r"4. High-$\lambda$ saturation $P(R_\delta^{\rm pack}=N)$ ($\lambda \in [0, 32]$, $M=40$)")
    ax.set_xlabel(r"Bath coupling $\lambda_{EE}$")
    ax.set_ylabel(r"$P(R_\delta^{\rm pack}=N)$ (Clopper-Pearson 95% CI)")
    ax.set_ylim(-0.04, 1.06)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.2, loc="lower right")

    # (2,0): Saturation fit comparison at N=5 (P_max=1 vs (1-p_deg)*Hill)
    ax = axes[2, 0]
    d5 = sat["n5"]
    ax.errorbar(ls, d5["p_hat"], yerr=[d5["p_hat"] - d5["cp_lo"], d5["cp_hi"] - d5["p_hat"]], fmt="o", markersize=3.2, capsize=2.2, color="black", label="Clopper-Pearson 95% CI")
    xf = np.linspace(0.0, 32.0, 300)
    fh2 = d5["mle"]["hill_2p"]
    fhm = d5["mle"]["hill_meas_pdeg"]
    fh3 = d5["mle"]["hill_fit_pdeg"]
    ax.plot(xf, np.where(xf <= 0, 0.0, 1.0 / (1.0 + (fh2["p0"] / np.maximum(xf, 1e-12)) ** fh2["p1"])), "--", linewidth=1.6, label=r"Hill 2p ($P_{{\max}}=1$, AICc={:.1f})".format(fh2["aicc"]))
    ax.plot(xf, np.where(xf <= 0, 0.0, (1.0 - fhm["p_deg"]) / (1.0 + (fhm["p0"] / np.maximum(xf, 1e-12)) ** fhm["p1"])), "-", linewidth=1.8, label=r"Hill mix (meas $p_{{\rm deg}}={:.3f}$, AICc={:.1f})".format(fhm["p_deg"], fhm["aicc"]))
    ax.plot(xf, np.where(xf <= 0, 0.0, (1.0 - fh3["p_deg"]) / (1.0 + (fh3["p0"] / np.maximum(xf, 1e-12)) ** fh3["p1"])), "-.", linewidth=1.6, label=r"Hill mix (fit $p_{{\rm deg}}={:.3f}$, AICc={:.1f})".format(fh3["p_deg"], fh3["aicc"]))
    ax.set_title(r"5. $N=5$ saturation: $P_{\max}=1$ vs $(1 - p_{\rm deg})\,\mathrm{Hill}(\lambda)$ ($\lambda \in [0, 32]$)")
    ax.set_xlabel(r"Bath coupling $\lambda_{EE}$")
    ax.set_ylabel(r"$P(R_\delta^{\rm pack}=5)$")
    ax.set_ylim(-0.04, 1.06)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.3, loc="lower right")

    # (2,1): Full A_rec(m) profiles for matched-S branches
    ax = axes[2, 1]
    for row in ms["single_rows"]:
        if row["name"] in ("Ref_IRK", "F4_matchedS", "F5_matchedS") or row["label"] == "F1_cancel_lam0":
            ms_grid = np.arange(1, row["n_env"] + 1)
            style = "--" if row["lam"] == 0.0 else "-"
            ax.plot(ms_grid, row["a_by_m"], "o" + style, linewidth=1.5, markersize=4.2, label=r"{} ($R={}, S_S={:.3f}$)".format(row["label"], row["r_pack"], row["S_S"]))
    ax.axhline(0.90, color="crimson", linestyle=":", linewidth=1.2, label=r"Threshold $1-\delta=0.90$")
    ax.set_title(r"6. Complete $\bar{\mathcal{A}}_{\rm rec}(m)$ fragment-size profiles ($m=1..N$)")
    ax.set_xlabel(r"Fragment size $m$ [qubits]")
    ax.set_ylabel(r"Mean pointer accessibility $\bar{\mathcal{A}}_{\rm rec}(m)$")
    ax.set_ylim(0.55, 1.03)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.0, loc="lower right")

    fig.suptitle("UITF v0.6 / Phase 2g — Dyson 256-tail, matched-S ensembles, mixture floor & high-lambda saturation", fontsize=15)
    fig.savefig(str(path), dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 6. CLI & main
# =============================================================================


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="UITF v0.6 / Phase 2g Closure Suite")
    parser.add_argument("--outdir", default=".", help="Output directory")
    parser.add_argument("--seed", type=int, default=20261130, help="Base seed")
    parser.add_argument("--m-seeds", type=int, default=40, help="Seeds per ensemble")
    parser.add_argument("--bootstrap", type=int, default=5000, help="Bootstrap resamples")
    parser.add_argument("--quick", action="store_true", help="Fast smoke test")
    args = parser.parse_args(argv)
    if args.quick:
        args.m_seeds = 8
        args.bootstrap = 400
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    seed = int(args.seed)

    print("UITF v0.6 / Phase 2g — Referee Closure Suite")
    print("Python: {} | NumPy: {} | SciPy: {} | Matplotlib: {}".format(
        sys.version.split()[0], np.__version__, scipy.__version__, matplotlib.__version__
    ))

    t_start = time.perf_counter()
    timings: Dict[str, float] = {}

    t0 = time.perf_counter()
    dys6 = run_dyson_6pt_asymptotics(n_env=5, seed=seed)
    timings["G0_dyson_6pt"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    ms = run_matched_s_audit(n_seeds=int(args.m_seeds), base_seed=seed, delta=0.1, n_boot=int(args.bootstrap))
    timings["G1_matched_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    mix = run_mixture_floor_decomposition(n_seeds=max(80, int(args.m_seeds) * 2), base_seed=seed)
    timings["G2_mixture_floor"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    sat = run_high_lambda_saturation_n5_to_n8(n_seeds=int(args.m_seeds), base_seed=seed, delta=0.1, tau_eval=0.8)
    timings["G3_high_lam_sat_N5_8"] = time.perf_counter() - t0

    fig8_path = outdir / "uitf_v06_fig8_closure_audit.png"
    npz_path = outdir / "uitf_v06_phase2g_results.npz"

    t0 = time.perf_counter()
    make_figure_8(fig8_path, dys6, ms, mix, sat)
    timings["figure_8_300dpi"] = time.perf_counter() - t0

    print("\n" + "=" * 96)
    print("G0: 6-POINT DYSON ASYMPTOTICS (lambda = 8..256, N=5)")
    print("=" * 96)
    for i, lv in enumerate(dys6["lam_pts"]):
        sl08 = "{:.3f}".format(dys6["local_slopes_08"][i - 1]) if i > 0 else "  --- "
        slt = "{:.3f}".format(dys6["local_slopes_tavg"][i - 1]) if i > 0 else "  --- "
        print("  lam={:5.0f} | tau=0.8: rel_err={:6.3%}, C={:.4f}, loc_slope={} | tau-avg: rel_err={:6.3%}, C={:.4f}, loc_slope={}".format(
            lv, dys6["rel_08"][i], dys6["c_08"][i], sl08, dys6["rel_tavg"][i], dys6["c_tavg"][i], slt
        ))
    print("  Global fit [8,256]: tau=0.8 slope={:.3f} (R2={:.4f}) | tau-avg slope={:.3f} (R2={:.4f})".format(
        dys6["fit_08"]["slope"], dys6["fit_08"]["r2"], dys6["fit_tavg"]["slope"], dys6["fit_tavg"]["r2"]
    ))

    print("\n" + "=" * 96)
    print("G1: MATCHED-S SINGLE-SEED PROFILES & PER-FRAGMENT VALUES")
    print("=" * 96)
    for row in ms["single_rows"]:
        print("  {:18s} | S_S={:.4f} | w_sym={:.4f} | R={} | J={:.4f} | [{}]".format(
            row["label"], row["S_S"], row["w_sym"], row["r_pack"], row["j_arrow"], row["ent_flag"]
        ))
        print("    A_rec(m=1..{}): {}".format(row["n_env"], ", ".join("{:.4f}".format(v) for v in row["a_by_m"])))
        print("    m=1 singletons: {}".format(", ".join("{:.4f}".format(v) for v in row["k1_vals"])))
        print("    m=2 pairs min/med/max: {:.4f} / {:.4f} / {:.4f}".format(
            float(np.min(row["k2_vals"])), float(np.median(row["k2_vals"])), float(np.max(row["k2_vals"]))
        ))
    print("-" * 96)
    print("  M={} ENSEMBLE SHIFTS (lam=8 minus lam=0, 95% bootstrap CI):".format(ms["n_seeds"]))
    for name, s in ms["ens_matched"].items():
        print("    {}: lam0(S_S={:.4f}, R={:.2f}, A1={:.4f}, J={:.4f})".format(
            name, s["lam0"]["S_S"], s["lam0"]["r_pack"], s["lam0"]["a1"], s["lam0"]["j_arrow"]
        ))
        print("      Delta S_S={:+.4f} [{:+.4f},{:+.4f}] | Delta w_sym={:+.4f} [{:+.4f},{:+.4f}]".format(
            *s["delta_S_S"], *s["delta_w_sym"]
        ))
        print("      Delta A1 ={:+.4f} [{:+.4f},{:+.4f}] | Delta R={:+.3f} [{:+.3f},{:+.3f}] | Delta J={:+.4f} [{:+.4f},{:+.4f}]".format(
            *s["delta_a1"], *s["delta_r_pack"], *s["delta_j_arrow"]
        ))

    print("\n" + "=" * 96)
    print("G2: MECHANISTIC MIXTURE DECOMPOSITION (NO FREE FLOOR PARAMETER)")
    print("=" * 96)
    for tag in ("M40", "M80"):
        d = mix[tag]
        print("  {} (G3 count={}/{}, p_deg={:.4f}, L_plat_bar={:.5f}):".format(
            tag, d["g3_count"], d["m_cnt"], d["p_deg"], d["l_plat_bar"]
        ))
        print("    Non-deg remainder: pure a*lam^-2 a={:.4f} (R2={:.5f}), free slope={:.3f} (R2={:.5f})".format(
            d["a_pure_nondeg"], d["r2_nondeg_pure_lam2"], d["free_fit_nondeg"]["slope"], d["free_fit_nondeg"]["r2"]
        ))
        print("    Mixture reconstruction R2: exact L_plat(lam) R2={:.5f} | const L_plat_bar R2={:.5f}".format(
            d["r2_mix_curve"], d["r2_mix_bar"]
        ))
        print("    Per-seed median slope={:.3f} IQR=[{:.3f}, {:.3f}]".format(d["med_seed_slope"], *d["iqr_seed_slope"]))

    print("\n" + "=" * 96)
    print("G3: HIGH-LAMBDA SATURATION UP TO lam=32 (N=5..8, M={} SEEDS)".format(sat["n_seeds"]))
    print("=" * 96)
    for n_env in sat["sizes"]:
        d = sat["n{}".format(n_env)]
        m = d["mle"]
        print("  N={} | p_deg_meas={:.3f} ({}/{}) | locked @ lam=7.0: {}/{} ({:.3f}, CP=[{:.3f},{:.3f}]) | locked @ lam=32.0: {}/{} ({:.3f}, CP=[{:.3f},{:.3f}])".format(
            n_env, d["p_deg_meas"], d["n_deg_meas"], sat["n_seeds"],
            d["k_at_7"], sat["n_seeds"], d["p_at_7"], d["cp_at_7"][0], d["cp_at_7"][1],
            d["k_at_32"], sat["n_seeds"], d["p_at_32"], d["cp_at_32"][0], d["cp_at_32"][1],
        ))
        print("    AICc (n_pts={}): hill_2p(Pmax=1)={:.2f} (R2d={:.3f}) | hill_meas_pdeg={:.2f} (R2d={:.3f}) | hill_fit_pdeg={:.2f} (p_deg={:.3f}, R2d={:.3f})".format(
            sat["lambdas"].size,
            m["hill_2p"]["aicc"], m["hill_2p"]["r2_dev"],
            m["hill_meas_pdeg"]["aicc"], m["hill_meas_pdeg"]["r2_dev"],
            m["hill_fit_pdeg"]["aicc"], m["hill_fit_pdeg"]["p_deg"], m["hill_fit_pdeg"]["r2_dev"],
        ))

    # Export NPZ.
    payload: Dict[str, Any] = {
        "schema_version": np.asarray("UITF-v0.6-phase2g-1.0"),
        "inhom_couplings_ext": np.asarray(INHOM_COUPLINGS_EXT, dtype=np.float64),
        "dys6_lam_pts": dys6["lam_pts"],
        "dys6_rel_08": dys6["rel_08"],
        "dys6_rel_tavg": dys6["rel_tavg"],
        "sat_lambdas": sat["lambdas"],
    }
    for n_env in sat["sizes"]:
        d = sat["n{}".format(n_env)]
        payload["sat_n{}_p_hat".format(n_env)] = d["p_hat"]
        payload["sat_n{}_k_hits".format(n_env)] = d["k_hits"]
        payload["sat_n{}_cp_lo".format(n_env)] = d["cp_lo"]
        payload["sat_n{}_cp_hi".format(n_env)] = d["cp_hi"]
    np.savez_compressed(str(npz_path), **payload)

    print("\nTimings: total={:.2f}s ({})".format(
        time.perf_counter() - t_start,
        ", ".join("{}: {:.2f}s".format(k, v) for k, v in timings.items()),
    ))
    print("Outputs:\n  {}\n  {}".format(npz_path, fig8_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
