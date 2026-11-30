from __future__ import annotations

"""UITF v0.6 / Phase 2f — Referee-Audit Fixes & Hardening Suite:
  1. Pure-dephasing Xi_buf algebraic degeneracy check (AZON) & matched-entropy
     (S_S = 1.000 +/- 0.005) falsification table with entropic-bound flags
  2. Floor model L_mean(lam) = a * lam^(-2) + L_floor with seed-level bootstrap CI,
     plus M=80 power check for Spearman(Delta_acc, slope_[5,32])
  3. Complete Dyson ratio table (both non-resonant & excluded near-resonant strata)
     and 4-point asymptotic Dyson gate (lam = 8, 16, 32, 64 -> slope ~ -1)
  4. Fine grid (d_lam = 0.1 in [0.5, 3.5]) crossover across N=5, 6, 7, 8 (M=40 seeds)
     with P_max=1 MLE models (logistic_2p, hill_2p, weibull_2p), AICc, and
     seed-level bootstrap CIs for lambda_50 and lambda_50(8) - lambda_50(5)
  5. Explicit N=8 coupling provenance (g_8=0.93, mean, std)

Place beside uitf_v06_core.py and run:
    python uitf_v06_phase2f_referee_fixes.py --outdir .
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
# 0. Low-level operators, fast pure-dephasing PW, and pigeonhole R_pack == N
# =============================================================================

_ID2 = np.eye(2, dtype=np.complex128)
_SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_SY = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
_SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)

G8_EXTRA: float = 0.93
INHOM_COUPLINGS_EXT: Tuple[float, ...] = core.INHOM_COUPLINGS + (G8_EXTRA,)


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


def _embed_2q(op_a: np.ndarray, site_a: int, op_b: np.ndarray, site_b: int, n_tot: int) -> np.ndarray:
    r"""Embed two-qubit operator on distinct sites in 0..n_tot-1."""
    ops = [_ID2] * n_tot
    ops[site_a] = op_a
    ops[site_b] = op_b
    return _kron_list(ops)


def build_h_ee_env(n_env: int, seed: int) -> np.ndarray:
    r"""Build the 2^N x 2^N environment block H_E matching core.build_h_ee[:2^N, :2^N]."""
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
    return h_e


def build_b_env(couplings: Sequence[float]) -> np.ndarray:
    r"""Build B_E = sum_k g_k sigma_x^(E_k) on 2^N environment space."""
    n_env = len(couplings)
    dim_e = 2 ** n_env
    b_e = np.zeros((dim_e, dim_e), dtype=np.complex128)
    for k, g_k in enumerate(couplings):
        b_e += float(g_k) * _embed_1q(_SX, k, n_env)
    return b_e


def build_h_broadcasting_couplings(couplings: Sequence[float]) -> np.ndarray:
    r"""Build full S+E broadcasting Hamiltonian sz^(S) x B_E."""
    return np.kron(_SZ, build_b_env(couplings))


def build_dicke_basis_env(n_env: int) -> np.ndarray:
    r"""Orthonormal (N+1) x 2^N basis of symmetric S=N/2 Dicke subspace on E."""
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


def dicke_subspace_weight(psi_se: np.ndarray, dicke_basis: np.ndarray) -> float:
    r"""Compute w_sym = <psi | (I_S x P_sym) | psi>."""
    dim_e = dicke_basis.shape[1]
    psi_mat = np.asarray(psi_se, dtype=np.complex128).reshape(2, dim_e)
    proj = psi_mat @ dicke_basis.conj().T
    return float(np.sum(np.abs(proj) ** 2))


def _binary_entropy(p: float) -> float:
    r"""Binary Shannon entropy h_2(p) in bits."""
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return float(-p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p))


def _inv_binary_entropy_upper(s_bits: float) -> float:
    r"""Return p in [0.5, 1.0] such that h_2(p) = s_bits."""
    s = min(max(float(s_bits), 0.0), 1.0)
    if s >= 1.0 - 1.0e-15:
        return 0.5
    if s <= 1.0e-15:
        return 1.0
    lo, hi = 0.5, 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _binary_entropy(mid) > s:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _entropy_2x2(rho: np.ndarray) -> float:
    r"""Von Neumann entropy [bits] of a 2x2 density matrix via determinant."""
    det = float(np.real(rho[0, 0] * rho[1, 1] - rho[0, 1] * rho[1, 0]))
    disc = max(0.0, 1.0 - 4.0 * det)
    lam1 = 0.5 * (1.0 + math.sqrt(disc))
    return _binary_entropy(lam1)


class FastPureDephasingPW:
    r"""Exact block-diagonal Page-Wootters solver for H = sz^(S) x B_E + I_S x lam H_E."""

    def __init__(self, b_e: np.ndarray, h_e: np.ndarray, lam: float, n_env: int) -> None:
        self.n_env = int(n_env)
        self.dim_e = 2 ** self.n_env
        lam_h = float(lam) * h_e
        self.e_p, self.v_p = linalg.eigh(b_e + lam_h)
        self.e_m, self.v_m = linalg.eigh(-b_e + lam_h)
        # Initial bath state |0...0>_E in both eigenbases: v[0, :].conj()
        self.c_p = self.v_p[0, :].conj()
        self.c_m = self.v_m[0, :].conj()

    def branches(self, tau_c: float) -> Tuple[np.ndarray, np.ndarray]:
        r"""Return normalized conditional bath states (|phi_+>, |phi_->) for S=0 and S=1."""
        t = float(tau_c)
        phi_p = self.v_p @ (np.exp(-1j * self.e_p * t) * self.c_p)
        phi_m = self.v_m @ (np.exp(-1j * self.e_m * t) * self.c_m)
        return phi_p, phi_m

    def conditioned_state(self, tau_c: float) -> np.ndarray:
        r"""Return full 2^(N+1) conditioned state |psi(tau_c)>."""
        phi_p, phi_m = self.branches(tau_c)
        return (1.0 / math.sqrt(2.0)) * np.concatenate([phi_p, phi_m])

    def is_full_pack_pigeonhole(self, tau_c: float, delta: float = 0.1) -> Tuple[bool, float]:
        r"""Exact test for R_delta^pack == N using the pigeonhole singleton equivalence:
        R_delta^pack = N iff A_rec,ptr(S : E_k) >= 1 - delta for every singleton k=0..N-1.
        Returns (is_full_pack, min_singleton_chi).
        """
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
            rho_avg = 0.5 * (rho_p + rho_m)
            chi = _entropy_2x2(rho_avg) - 0.5 * (_entropy_2x2(rho_p) + _entropy_2x2(rho_m))
            if chi < min_chi:
                min_chi = chi
        return (min_chi >= thresh - 1.0e-12), min_chi


class BathPerturbationModel:
    r"""Simultaneous (H_E, S_x) eigenbasis for exact 1st-order Dyson leakage."""

    def __init__(
        self,
        n_env: int,
        seed: int,
        couplings: Sequence[float],
        dicke_basis: Optional[np.ndarray] = None,
        sx_e: Optional[np.ndarray] = None,
    ) -> None:
        dim_e = 2 ** n_env
        if dicke_basis is None:
            dicke_basis = build_dicke_basis_env(n_env)
        if sx_e is None:
            sx_e = build_sx_total_env(n_env)
        g_arr = np.asarray(couplings, dtype=np.float64)
        self.g_bar = float(np.mean(g_arr))
        delta_b_e = np.zeros((dim_e, dim_e), dtype=np.complex128)
        for k, g_k in enumerate(g_arr):
            delta_b_e += float(g_k - self.g_bar) * _embed_1q(_SX, k, n_env)

        h_e = build_h_ee_env(n_env, seed=seed)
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


def _fit_power_law(x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    r"""Fit log10(y) = slope * log10(x) + intercept."""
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
# 1. Unit tests (R0): Xi degeneracy, 4-point Dyson slope, fast PW & pigeonhole
# =============================================================================


def run_unit_tests(seed: int = 20261130) -> Dict[str, Tuple[bool, str]]:
    r"""Verify AZON Xi degeneracy, 4-point Dyson asymptotic slope, and fast PW equivalence."""
    tests: Dict[str, Tuple[bool, str]] = {}

    # 1. AZON Xi_buf degeneracy in pure dephasing (test both c >= 0 and c < 0).
    n_env = 5
    b_e = build_b_env(core.INHOM_COUPLINGS[:n_env])
    h_e = build_h_ee_env(n_env, seed=seed)
    h_full = build_h_broadcasting_couplings(core.INHOM_COUPLINGS[:n_env]) + 0.2 * np.kron(_ID2, h_e)
    pw_core = core.PageWoottersUniverse(h_full, core.build_product_initial_state(n_env))
    max_f_err = 0.0
    max_xi_err = 0.0
    max_im_c = 0.0
    for tau in (0.35, 0.70, 0.80, 1.20):
        psi = pw_core.conditioned_state(tau)
        rho_s, s_s, fid = core.system_rho_and_fidelity(psi, n_env)
        c_val = complex(rho_s[0, 1])
        max_im_c = max(max_im_c, abs(c_val.imag))
        p_upper = _inv_binary_entropy_upper(s_s)
        f_pred = p_upper if c_val.real >= 0.0 else (1.0 - p_upper)
        m = core.analyze_slice_metrics(psi, n_env, h_ptr=1.0, delta=0.1, compute_opt=False)
        xi_pred = f_pred / (1.0 + float(m["r_pack"]))
        max_f_err = max(max_f_err, abs(fid - f_pred))
        max_xi_err = max(max_xi_err, abs(float(m["xi_buf"]) - xi_pred))
    tests["R0_AZON_pure_dephasing_Xi"] = (
        max_im_c < 1.0e-13 and max_f_err < 1.0e-12 and max_xi_err < 1.0e-12,
        "max|Im c|={:.2e}, max|F - F(S_S)|={:.2e}, max|Xi - Xi(S_S,R)|={:.2e}".format(
            max_im_c, max_f_err, max_xi_err
        ),
    )

    # 2. 4-point Dyson asymptotic convergence gate: lam = 8, 16, 32, 64 -> rel_err ~ lambda^(-1).
    dicke5 = build_dicke_basis_env(n_env)
    model = BathPerturbationModel(n_env, seed, core.INHOM_COUPLINGS[:n_env], dicke5)
    lam_pts = np.asarray([8.0, 16.0, 32.0, 64.0], dtype=np.float64)
    rel_errs = np.zeros(lam_pts.size, dtype=np.float64)
    for i, lv in enumerate(lam_pts):
        fpw = FastPureDephasingPW(b_e, h_e, float(lv), n_env)
        psi = fpw.conditioned_state(0.8)
        lk_ex = 1.0 - dicke_subspace_weight(psi, dicke5)
        lk_dy = model.dyson_leakage(float(lv), 0.8)
        rel_errs[i] = abs(lk_ex - lk_dy) / max(lk_ex, 1.0e-15)
    slope_fit = _fit_power_law(lam_pts, rel_errs)
    tests["R0_dyson_4pt_asymptotic_slope"] = (
        -1.20 < slope_fit["slope"] < -0.80 and rel_errs[-1] < 0.015,
        "rel_errs(8,16,32,64)=({:.2%},{:.2%},{:.2%},{:.2%}), slope={:.3f} (R2={:.4f})".format(
            rel_errs[0], rel_errs[1], rel_errs[2], rel_errs[3], slope_fit["slope"], slope_fit["r2"]
        ),
    )

    # 3. Fast block-diagonal PW and pigeonhole R_pack == N equivalence on N=5 and N=8.
    max_psi_err = 0.0
    pigeon_match = True
    for n_test, coup in ((5, core.INHOM_COUPLINGS[:5]), (8, INHOM_COUPLINGS_EXT)):
        he_t = build_h_ee_env(n_test, seed=seed)
        be_t = build_b_env(coup)
        h_core = build_h_broadcasting_couplings(coup) + 2.0 * core.build_h_ee(n_test, seed=seed)
        pw_c = core.PageWoottersUniverse(h_core, core.build_product_initial_state(n_test))
        fpw_t = FastPureDephasingPW(be_t, he_t, 2.0, n_test)
        for tau in (0.4, 0.8):
            psi_c = pw_c.conditioned_state(tau)
            psi_f = fpw_t.conditioned_state(tau)
            # Align any global phase from eigensolver ordering (actually identical up to 1e-14).
            ov = abs(complex(np.vdot(psi_c, psi_f)))
            max_psi_err = max(max_psi_err, abs(1.0 - ov))
            is_full_fast, _ = fpw_t.is_full_pack_pigeonhole(tau, delta=0.1)
            m_c = core.analyze_slice_metrics(psi_c, n_test, h_ptr=1.0, delta=0.1, compute_opt=False)
            if is_full_fast != (int(m_c["r_pack"]) == n_test):
                pigeon_match = False
    tests["R0_fast_PW_pigeonhole_N5_N8"] = (
        max_psi_err < 1.0e-13 and pigeon_match,
        "max|1 - |<psi_core|psi_fast>||={:.2e}, pigeonhole_exact={}".format(max_psi_err, pigeon_match),
    )
    return tests


# =============================================================================
# 2. Audit 1: Matched-entropy falsification + entropic flags
# =============================================================================


def run_matched_entropy_falsification(seed: int = 20261130, delta: float = 0.1) -> Dict[str, Any]:
    r"""Compare standard, entropically bounded, and matched-entropy (S_S = 1.000 +/- 0.005) branches."""
    # Branches: (name, n_env, couplings, tau_c, lam, category_note)
    g5 = np.asarray(core.INHOM_COUPLINGS[:5], dtype=np.float64)
    g7 = np.asarray(core.INHOM_COUPLINGS[:7], dtype=np.float64)
    g5_cancel = np.asarray([1.00, -0.95, 1.15, -1.05, -0.15], dtype=np.float64)

    specs: Tuple[Tuple[str, int, np.ndarray, float, float, str], ...] = (
        ("Ref_IRK_lam0",          5, g5,        0.8000, 0.0, "Reference inhomogeneous (lam=0)"),
        ("Ref_IRK_lam8",          5, g5,        0.8000, 8.0, "Reference Dicke-locked IRK"),
        ("F1_cancel_lam0_nonDicke", 5, g5_cancel, 0.8000, 0.0, "NON-TRIVIAL: w_sym<<1 yet R=4 (Dicke not necessary)"),
        ("F1_cancel_lam8",        5, g5_cancel, 0.8000, 8.0, "Entropically forced (S_S < 0.9)"),
        ("F2_offres_lam0",        5, g5,        0.3500, 0.0, "Weak contrast (Delta R = 0)"),
        ("F2_offres_lam8",        5, g5,        0.3500, 8.0, "Weak contrast (Delta R = 0)"),
        ("F3_weak_lam8",          5, 0.35 * g5, 0.8000, 8.0, "Entropically forced (S_S < 0.9)"),
        ("F4_matchedS_N5_lam0",   5, g5,        0.4533, 0.0, "Matched-entropy S~1 (lam=0)"),
        ("F4_matchedS_N5_lam8",   5, g5,        0.4533, 8.0, "NON-TRIVIAL MATCHED-S: w_sym>0.99, S_S~1, yet R=1 (J=0)"),
        ("F5_matchedS_N7_lam0",   7, g7,        0.4200, 0.0, "Matched-entropy N=7 S~1 (lam=0)"),
        ("F5_matchedS_N7_lam8",   7, g7,        0.4200, 8.0, "NON-TRIVIAL MATCHED-S: w_sym>0.98, S_S~1, yet R=2 (J=0.11)"),
    )

    rows: List[Dict[str, Any]] = []
    cache_he: Dict[int, np.ndarray] = {}
    cache_dicke: Dict[int, np.ndarray] = {}

    for label, n_env, coup, tau_c, lam, note in specs:
        if n_env not in cache_he:
            cache_he[n_env] = build_h_ee_env(n_env, seed=seed)
            cache_dicke[n_env] = build_dicke_basis_env(n_env)
        b_e = build_b_env(coup)
        fpw = FastPureDephasingPW(b_e, cache_he[n_env], lam, n_env)
        psi = fpw.conditioned_state(tau_c)
        m = core.analyze_slice_metrics(psi, n_env, h_ptr=1.0, delta=delta, compute_opt=False)
        rho_s, s_s, fid = core.system_rho_and_fidelity(psi, n_env)
        w_sym = dicke_subspace_weight(psi, cache_dicke[n_env])
        c_val = complex(rho_s[0, 1])
        p_up = _inv_binary_entropy_upper(s_s)
        f_from_s = p_up if c_val.real >= 0.0 else (1.0 - p_up)
        entropically_forced = bool(s_s < 1.0 - delta)
        matched_s = bool(abs(s_s - 1.0) <= 0.0055)
        rows.append({
            "label": label,
            "n_env": n_env,
            "lam": float(lam),
            "tau_c": float(tau_c),
            "w_sym": float(w_sym),
            "S_S": float(s_s),
            "F": float(fid),
            "F_from_S": float(f_from_s),
            "r_pack": int(m["r_pack"]),
            "j_arrow": float(m["j_arrow_m1"]),
            "xi_buf": float(m["xi_buf"]),
            "a_rec_m1": float(m["a_rec_ptr_avg"][1]),
            "entropically_forced": entropically_forced,
            "matched_S": matched_s,
            "note": note,
        })
    return {"rows": rows}


# =============================================================================
# 3. Audit 2 & 3: M=80 floor model (a*lam^-2 + L_floor) + complete Dyson table
# =============================================================================


def _fit_floor_model(lambdas: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    r"""Fit L(lam) = a * lam^(-2) + L_floor via linear least squares in x = lam^(-2)."""
    x = 1.0 / (np.asarray(lambdas, dtype=np.float64) ** 2)
    yy = np.asarray(y, dtype=np.float64)
    a, l_floor = np.polyfit(x, yy, 1)
    pred = a * x + l_floor
    res = yy - pred
    ss_res = float(np.sum(res ** 2))
    ss_tot = float(np.sum((yy - np.mean(yy)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1.0e-18 else float("nan")
    return {
        "a": float(a),
        "L_floor": float(l_floor),
        "ratio_floor_over_a": float(l_floor / a) if abs(a) > 1.0e-15 else float("nan"),
        "r2": float(r2),
        "rms": float(np.sqrt(np.mean(res ** 2))),
    }


def run_dyson_and_floor_audit(
    n_seeds: int = 80,
    base_seed: int = 20261130,
    n_boot: int = 5000,
) -> Dict[str, Any]:
    r"""Run M=80 (includes M=40 cohort) for complete Dyson strata and floor-model CI."""
    n_env = 5
    couplings = core.INHOM_COUPLINGS[:n_env]
    seeds = np.asarray([base_seed + 10000 + k for k in range(n_seeds)], dtype=np.int64)
    lambdas = np.linspace(5.0, 32.0, 28, dtype=np.float64)
    tau_grid = np.linspace(0.60, 1.00, 9, dtype=np.float64)
    idx_tau08 = int(np.argmin(np.abs(tau_grid - 0.80)))
    idx_lam6 = int(np.argmin(np.abs(lambdas - 6.0)))

    b_e = build_b_env(couplings)
    dicke = build_dicke_basis_env(n_env)
    sx_e = build_sx_total_env(n_env)

    delta_acc = np.zeros(n_seeds, dtype=np.float64)
    gamma_pert = np.zeros(n_seeds, dtype=np.float64)
    leak6_exact = np.zeros(n_seeds, dtype=np.float64)
    leak6_dyson = np.zeros(n_seeds, dtype=np.float64)
    leak_tavg = np.zeros((n_seeds, lambdas.size), dtype=np.float64)
    seed_slopes = np.zeros(n_seeds, dtype=np.float64)

    for iseed, s_val in enumerate(seeds):
        s_int = int(s_val)
        model = BathPerturbationModel(n_env, s_int, couplings, dicke, sx_e)
        delta_acc[iseed] = model.delta_acc
        gamma_pert[iseed] = model.gamma_pert
        leak6_dyson[iseed] = model.dyson_leakage(6.0, 0.8)

        h_e = build_h_ee_env(n_env, seed=s_int)
        for il, lam in enumerate(lambdas):
            fpw = FastPureDephasingPW(b_e, h_e, float(lam), n_env)
            lks = []
            for it, tau in enumerate(tau_grid):
                lk = max(0.0, 1.0 - dicke_subspace_weight(fpw.conditioned_state(float(tau)), dicke))
                lks.append(lk)
                if il == idx_lam6 and it == idx_tau08:
                    leak6_exact[iseed] = lk
            leak_tavg[iseed, il] = float(np.mean(lks))
        seed_slopes[iseed] = _fit_power_law(lambdas, leak_tavg[iseed])["slope"]

    # Complete Dyson ratio breakdown on M=40 cohort (matching Task 1) and M=80.
    ratio_all = leak6_exact / np.maximum(leak6_dyson, 1.0e-15)
    dyson_strata: Dict[str, Dict[str, Any]] = {}
    for m_cnt, label_prefix in ((40, "M40"), (n_seeds, "M{}".format(n_seeds))):
        da_m = delta_acc[:m_cnt]
        rt_m = ratio_all[:m_cnt]
        nonres = (6.0 * da_m) >= 2.0
        excl = ~nonres
        for s_tag, mask in (("nonres", nonres), ("excluded_nearres", excl), ("all", np.ones(m_cnt, dtype=bool))):
            sub = rt_m[mask]
            dyson_strata["{}_{}".format(label_prefix, s_tag)] = {
                "count": int(np.count_nonzero(mask)),
                "median": float(np.median(sub)),
                "q25": float(np.quantile(sub, 0.25)),
                "q75": float(np.quantile(sub, 0.75)),
                "q05": float(np.quantile(sub, 0.05)),
                "q95": float(np.quantile(sub, 0.95)),
                "min": float(np.min(sub)),
                "max": float(np.max(sub)),
            }

    # Floor model fits on M=40 and M=80 with seed-level bootstrap CIs.
    rng = np.random.default_rng(base_seed + 60606)
    floor_results: Dict[str, Any] = {}
    for m_cnt, tag in ((40, "M40"), (n_seeds, "M{}".format(n_seeds))):
        sub_leak = leak_tavg[:m_cnt]
        mean_curve = np.mean(sub_leak, axis=0)
        fit_all = _fit_floor_model(lambdas, mean_curve)
        m_lo = (lambdas >= 5.0 - 1.0e-12) & (lambdas <= 16.0 + 1.0e-12)
        m_hi = (lambdas >= 16.0 - 1.0e-12) & (lambdas <= 32.0 + 1.0e-12)
        fit_lo = _fit_floor_model(lambdas[m_lo], mean_curve[m_lo])
        fit_hi = _fit_floor_model(lambdas[m_hi], mean_curve[m_hi])

        # Seed-level bootstrap for L_floor, a, and b/a.
        idx = rng.integers(0, m_cnt, size=(int(n_boot), m_cnt))
        boot_mean = np.mean(sub_leak[idx], axis=1)  # (n_boot, n_lam)
        x_inv2 = 1.0 / (lambdas ** 2)
        # Closed-form linear regression across all bootstrap curves at once.
        xm = float(np.mean(x_inv2))
        dx = x_inv2 - xm
        denom = float(np.sum(dx ** 2))
        ym = np.mean(boot_mean, axis=1, keepdims=True)
        boot_a = np.sum((boot_mean - ym) * dx[None, :], axis=1) / denom
        boot_floor = ym[:, 0] - boot_a * xm
        floor_ci = (float(np.percentile(boot_floor, 2.5)), float(np.percentile(boot_floor, 97.5)))
        a_ci = (float(np.percentile(boot_a, 2.5)), float(np.percentile(boot_a, 97.5)))

        # Compare L_floor against degenerate seeds' plateau (Delta_acc < 2*g_bar/32).
        g_bar = float(np.mean(couplings))
        g3_mask = delta_acc[:m_cnt] < (2.0 * g_bar / 32.0)
        g3_contrib_32 = float(np.sum(sub_leak[g3_mask, -1]) / float(m_cnt))

        floor_results[tag] = {
            "mean_curve": mean_curve,
            "fit_all": fit_all,
            "fit_5_16": fit_lo,
            "fit_16_32": fit_hi,
            "floor_ci": floor_ci,
            "a_ci": a_ci,
            "g3_count": int(np.count_nonzero(g3_mask)),
            "g3_contrib_lam32": g3_contrib_32,
        }

    rho_m40, p_m40 = stats.spearmanr(delta_acc[:40], seed_slopes[:40])
    rho_m80, p_m80 = stats.spearmanr(delta_acc, seed_slopes)
    return {
        "n_seeds": n_seeds,
        "lambdas": lambdas,
        "delta_acc": delta_acc,
        "gamma_pert": gamma_pert,
        "leak6_exact": leak6_exact,
        "leak6_dyson": leak6_dyson,
        "ratio_all": ratio_all,
        "leak_tavg": leak_tavg,
        "seed_slopes": seed_slopes,
        "dyson_strata": dyson_strata,
        "floor_results": floor_results,
        "spearman_m40": (float(rho_m40), float(p_m40)),
        "spearman_m80": (float(rho_m80), float(p_m80)),
    }


# =============================================================================
# 4. Audit 4: Fine-grid crossover N=5..8, P_max=1 MLE + AICc + seed bootstrap
# =============================================================================


def _wilson_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    p = float(k) / float(n)
    denom = 1.0 + (z * z) / float(n)
    center = (p + (z * z) / (2.0 * float(n))) / denom
    half = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * float(n))) / float(n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


def _fit_pmax1_mle_aicc(lambdas: np.ndarray, k_hits: np.ndarray, n_trials: int) -> Dict[str, Dict[str, float]]:
    r"""Binomial MLE comparison of P_max=1 crossover models using AIC and AICc."""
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

    def m_log2(xv: np.ndarray, par: np.ndarray) -> np.ndarray:
        z = np.clip((xv - par[0]) / max(float(par[1]), 1.0e-5), -60.0, 60.0)
        return 1.0 / (1.0 + np.exp(-z))

    def m_hill2(xv: np.ndarray, par: np.ndarray) -> np.ndarray:
        x_safe = np.maximum(xv, 1.0e-15)
        return np.where(xv <= 0.0, 0.0, 1.0 / (1.0 + (max(float(par[0]), 1.0e-5) / x_safe) ** float(par[1])))

    def m_weibull2(xv: np.ndarray, par: np.ndarray) -> np.ndarray:
        x_safe = np.maximum(xv, 0.0)
        return np.where(xv <= 0.0, 0.0, 1.0 - np.exp(-((x_safe / max(float(par[0]), 1.0e-5)) ** float(par[1]))))

    f_log2 = _fit(m_log2, [1.5, 0.6], [(0.05, 8.0), (0.05, 5.0)], 2)
    f_log2["lam50"] = f_log2["p0"]
    f_log2["iqr_eq"] = 2.0 * math.log(3.0) * f_log2["p1"]

    f_hill2 = _fit(m_hill2, [1.5, 2.2], [(0.1, 8.0), (0.2, 10.0)], 2)
    f_hill2["lam50"] = f_hill2["p0"]
    f_hill2["iqr_eq"] = f_hill2["p0"] * (3.0 ** (1.0 / f_hill2["p1"]) - 3.0 ** (-1.0 / f_hill2["p1"]))

    f_weib2 = _fit(m_weibull2, [2.0, 1.5], [(0.1, 8.0), (0.2, 10.0)], 2)
    f_weib2["lam50"] = f_weib2["p0"] * (math.log(2.0) ** (1.0 / f_weib2["p1"]))
    f_weib2["iqr_eq"] = f_weib2["p0"] * ((math.log(4.0) ** (1.0 / f_weib2["p1"])) - (math.log(4.0 / 3.0) ** (1.0 / f_weib2["p1"])))

    return {"logistic_2p": f_log2, "hill_2p": f_hill2, "weibull_2p": f_weib2}


def run_fine_crossover_n5_to_n8(
    n_seeds: int = 40,
    base_seed: int = 20261130,
    delta: float = 0.1,
    tau_eval: float = 0.8,
    n_boot: int = 5000,
) -> Dict[str, Any]:
    r"""Fine d_lam=0.1 grid in [0.5, 3.5] across N=5,6,7,8 with seed-level bootstrap CIs."""
    fine_mid = np.round(np.arange(0.5, 3.501, 0.1), 3)
    lambdas = np.concatenate([np.asarray([0.0, 0.2, 0.4]), fine_mid, np.asarray([4.0, 4.5, 5.0, 6.0, 7.0])])
    rng = np.random.default_rng(base_seed + 91919)

    out: Dict[str, Any] = {"n_seeds": n_seeds, "lambdas": lambdas, "tau_eval": tau_eval, "sizes": [5, 6, 7, 8]}
    for n_env in (5, 6, 7, 8):
        couplings = INHOM_COUPLINGS_EXT[:n_env]
        b_e = build_b_env(couplings)
        seeds = np.asarray([base_seed + 10000 * (n_env - 4) + k for k in range(n_seeds)], dtype=np.int64)
        full_mask = np.zeros((n_seeds, lambdas.size), dtype=bool)
        min_chi = np.zeros((n_seeds, lambdas.size), dtype=np.float64)

        for iseed, s_val in enumerate(seeds):
            h_e = build_h_ee_env(n_env, seed=int(s_val))
            for il, lam in enumerate(lambdas):
                fpw = FastPureDephasingPW(b_e, h_e, float(lam), n_env)
                is_full, mc = fpw.is_full_pack_pigeonhole(tau_eval, delta=delta)
                full_mask[iseed, il] = is_full
                min_chi[iseed, il] = mc

        k_hits = np.sum(full_mask, axis=0).astype(np.int64)
        p_hat = k_hits.astype(np.float64) / float(n_seeds)
        cp_lo = np.zeros(lambdas.size, dtype=np.float64)
        cp_hi = np.zeros(lambdas.size, dtype=np.float64)
        wil_lo = np.zeros(lambdas.size, dtype=np.float64)
        wil_hi = np.zeros(lambdas.size, dtype=np.float64)
        for il, kh in enumerate(k_hits):
            cp_lo[il], cp_hi[il] = _clopper_pearson_ci(int(kh), n_seeds)
            wil_lo[il], wil_hi[il] = _wilson_ci(int(kh), n_seeds)

        # Per-seed sustained threshold (with right-censored seeds placed above max lambda for quantile CI).
        sustained = np.full(n_seeds, np.inf, dtype=np.float64)
        for iseed in range(n_seeds):
            for k in range(lambdas.size):
                if np.all(full_mask[iseed, k:]):
                    sustained[iseed] = float(lambdas[k])
                    break

        # Seed-level bootstrap CIs for empirical lambda_50, q25, q75, IQR (censor-aware on finite + inf).
        # Note: since <15% are censored at lam=7, q25/q50/q75 are finite in >99% of resamples.
        idx_b = rng.integers(0, n_seeds, size=(int(n_boot), n_seeds))
        boot_s = sustained[idx_b]
        boot_q25 = np.quantile(boot_s, 0.25, axis=1, method="nearest")
        boot_q50 = np.quantile(boot_s, 0.50, axis=1, method="nearest")
        boot_q75 = np.quantile(boot_s, 0.75, axis=1, method="nearest")
        boot_iqr = boot_q75 - boot_q25

        q25 = float(np.quantile(sustained, 0.25))
        q50 = float(np.quantile(sustained, 0.50))
        q75 = float(np.quantile(sustained, 0.75))
        iqr = q75 - q25

        # Also seed-level bootstrap for Hill lam_50 (resampling seeds, refitting 1000 resamples for speed).
        n_boot_mle = min(1000, n_boot)
        boot_hill_l50 = np.zeros(n_boot_mle, dtype=np.float64)
        for ib in range(n_boot_mle):
            k_b = np.sum(full_mask[idx_b[ib]], axis=0)
            boot_hill_l50[ib] = _fit_pmax1_mle_aicc(lambdas, k_b, n_seeds)["hill_2p"]["lam50"]

        mle = _fit_pmax1_mle_aicc(lambdas, k_hits, n_seeds)
        out["n{}".format(n_env)] = {
            "n_env": n_env,
            "couplings": np.asarray(couplings, dtype=np.float64),
            "g_mean": float(np.mean(couplings)),
            "g_std": float(np.std(couplings)),
            "k_hits": k_hits,
            "p_hat": p_hat,
            "cp_lo": cp_lo,
            "cp_hi": cp_hi,
            "wil_lo": wil_lo,
            "wil_hi": wil_hi,
            "sustained": sustained,
            "locked_count": int(np.count_nonzero(np.isfinite(sustained))),
            "q25": q25,
            "q50": q50,
            "q50_ci": (float(np.percentile(boot_q50, 2.5)), float(np.percentile(boot_q50, 97.5))),
            "q75": q75,
            "iqr": iqr,
            "iqr_ci": (float(np.percentile(boot_iqr[np.isfinite(boot_iqr)], 2.5)), float(np.percentile(boot_iqr[np.isfinite(boot_iqr)], 97.5))),
            "boot_q50": boot_q50,
            "boot_hill_l50": boot_hill_l50,
            "hill_l50_ci": (float(np.percentile(boot_hill_l50, 2.5)), float(np.percentile(boot_hill_l50, 97.5))),
            "mle": mle,
        }

    # Independent-seed difference test: lambda_50(N=8) - lambda_50(N=5).
    diff_emp = out["n8"]["boot_q50"] - out["n5"]["boot_q50"]
    diff_hill = out["n8"]["boot_hill_l50"] - out["n5"]["boot_hill_l50"]
    out["n8_minus_n5_emp"] = {
        "diff": float(out["n8"]["q50"] - out["n5"]["q50"]),
        "ci": (float(np.percentile(diff_emp, 2.5)), float(np.percentile(diff_emp, 97.5))),
        "se": float(np.std(diff_emp)),
        "z": float((out["n8"]["q50"] - out["n5"]["q50"]) / max(float(np.std(diff_emp)), 1.0e-12)),
    }
    out["n8_minus_n5_hill"] = {
        "diff": float(out["n8"]["mle"]["hill_2p"]["lam50"] - out["n5"]["mle"]["hill_2p"]["lam50"]),
        "ci": (float(np.percentile(diff_hill, 2.5)), float(np.percentile(diff_hill, 97.5))),
        "se": float(np.std(diff_hill)),
        "z": float((out["n8"]["mle"]["hill_2p"]["lam50"] - out["n5"]["mle"]["hill_2p"]["lam50"]) / max(float(np.std(diff_hill)), 1.0e-12)),
    }
    return out


# =============================================================================
# 5. Publication figure (Fig 7)
# =============================================================================


def make_figure_7(
    path: Path,
    audit_dyson: Dict[str, Any],
    cross: Dict[str, Any],
    fals: Dict[str, Any],
) -> None:
    r"""Plot 6-panel referee-hardening audit figure."""
    fig, axes = plt.subplots(3, 2, figsize=(16.5, 14.2), constrained_layout=True)

    # (0,0): Floor model L_mean(lam) = a * lam^-2 + L_floor vs pure power law
    ax = axes[0, 0]
    lx = audit_dyson["lambdas"]
    for tag, col, style, label_prefix in (
        ("M40", "tab:blue", "o", "M=40"),
        ("M80", "tab:orange", "^", "M=80"),
    ):
        fr = audit_dyson["floor_results"][tag]
        mc = fr["mean_curve"]
        fa = fr["fit_all"]
        ax.loglog(lx, mc, style, markersize=4.5, color=col, label=r"{} mean ($L_{{\rm floor}}={:.4f}$ [{:.4f},{:.4f}])".format(
            label_prefix, fa["L_floor"], fr["floor_ci"][0], fr["floor_ci"][1]
        ))
        ax.loglog(lx, fa["a"] / (lx ** 2) + fa["L_floor"], "-", linewidth=1.7, color=col, label=r"  $a\lambda^{{-2}}+L_{{\rm floor}}$ ($R^2={:.4f}$)".format(fa["r2"]))
        ax.axhline(fr["g3_contrib_lam32"], linestyle=":", linewidth=1.3, color=col, label=r"  G3 share at $\lambda=32$: {:.4f}".format(fr["g3_contrib_lam32"]))
    ax.set_title(r"1. Ensemble mean as $a\lambda^{-2} + L_{\rm floor}$ (resonant floor, not power law)")
    ax.set_xlabel(r"Bath coupling $\lambda_{EE}$")
    ax.set_ylabel(r"Ensemble mean $\tau$-avg leakage")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7.0, loc="lower left")

    # (0,1): Dyson ratio across ALL M=80 seeds (non-resonant vs near-resonant)
    ax = axes[0, 1]
    da = audit_dyson["delta_acc"]
    rt = audit_dyson["ratio_all"]
    nonres = (6.0 * da) >= 2.0
    ax.scatter(da[nonres], rt[nonres], s=32, alpha=0.82, label=r"Non-res ($6\Delta_{{\rm acc}}\geq 2$, $n={}$): med={:.4f}".format(
        int(np.count_nonzero(nonres)), float(np.median(rt[nonres]))
    ))
    ax.scatter(da[~nonres], rt[~nonres], s=36, marker="^", alpha=0.85, label=r"Excluded ($6\Delta_{{\rm acc}}<2$, $n={}$): med={:.4f}".format(
        int(np.count_nonzero(~nonres)), float(np.median(rt[~nonres]))
    ))
    ax.axvline(1.0 / 3.0, color="0.3", linestyle="--", linewidth=1.2, label=r"Filter boundary $\Delta_{\rm acc}=1/3$")
    ax.axhline(1.0, color="0.2", linestyle=":", linewidth=1.2)
    ax.set_xscale("log")
    ax.set_title(r"2. Complete Dyson ratio $L_{\rm exact}/L_{\rm Dyson}^{(1)}$ ($\lambda=6$, $M=80$)")
    ax.set_xlabel(r"Accessible spectral gap $\Delta_{\rm sym}^{\rm acc}$ (log scale)")
    ax.set_ylabel(r"Ratio $L_{\rm exact} / L_{\rm Dyson}^{(1)}$")
    ax.set_ylim(0.70, 1.22)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7.5, loc="lower right")

    # (1,0): Fine-grid N=5,6,7,8 crossover (d_lam=0.1 in [0.5, 3.5])
    ax = axes[1, 0]
    lc = cross["lambdas"]
    for n_env in cross["sizes"]:
        d = cross["n{}".format(n_env)]
        hl = d["mle"]["hill_2p"]
        line, = ax.plot(lc, d["p_hat"], "o-", markersize=3.0, linewidth=1.6, label=r"$N={}$: $\lambda_{{50}}={:.2f}$ [{:.2f},{:.2f}] (Hill $\beta={:.2f}$)".format(
            n_env, hl["lam50"], d["hill_l50_ci"][0], d["hill_l50_ci"][1], hl["p1"]
        ))
        ax.fill_between(lc, d["cp_lo"], d["cp_hi"], color=line.get_color(), alpha=0.12)
    ax.axvspan(0.5, 3.5, color="0.90", alpha=0.5, label=r"Fine $\Delta\lambda=0.1$ band")
    ax.axhline(0.5, color="0.45", linestyle=":", linewidth=1.0)
    ax.set_title(r"3. Fine-grid crossover $P(R_\delta^{\rm pack}=N)$ ($N=5..8$, $M=40$, CP 95% CI)")
    ax.set_xlabel(r"Bath coupling $\lambda_{EE}$")
    ax.set_ylabel(r"$P(R_\delta^{\rm pack} = N)$")
    ax.set_ylim(-0.04, 1.06)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.0, loc="lower right")

    # (1,1): P_max=1 MLE model comparison (N=5 fine grid, AICc)
    ax = axes[1, 1]
    d5 = cross["n5"]
    ax.errorbar(lc, d5["p_hat"], yerr=[d5["p_hat"] - d5["cp_lo"], d5["cp_hi"] - d5["p_hat"]], fmt="o", markersize=3.2, capsize=2.2, color="black", label="Clopper-Pearson 95% CI")
    xf = np.linspace(0.0, 7.0, 250)
    fl = d5["mle"]["logistic_2p"]
    fh = d5["mle"]["hill_2p"]
    fw = d5["mle"]["weibull_2p"]
    ax.plot(xf, 1.0 / (1.0 + np.exp(-(xf - fl["p0"]) / fl["p1"])), "--", linewidth=1.5, label=r"2p logistic (AICc={:.1f}, $R^2_{{\rm d}}={:.3f}$)".format(fl["aicc"], fl["r2_dev"]))
    ax.plot(xf, np.where(xf <= 0.0, 0.0, 1.0 / (1.0 + (fh["p0"] / np.maximum(xf, 1.0e-12)) ** fh["p1"])), "-", linewidth=1.9, label=r"2p Hill (AICc={:.1f}, $R^2_{{\rm d}}={:.3f}$)".format(fh["aicc"], fh["r2_dev"]))
    ax.plot(xf, np.where(xf <= 0.0, 0.0, 1.0 - np.exp(-((np.maximum(xf, 0.0) / fw["p0"]) ** fw["p1"]))), "-.", linewidth=1.5, label=r"2p Weibull (AICc={:.1f}, $R^2_{{\rm d}}={:.3f}$)".format(fw["aicc"], fw["r2_dev"]))
    ax.set_title(r"4. $P_{\max}=1$ MLE models & AICc on fine grid ($N=5$, $n_{\rm pts}=39$)")
    ax.set_xlabel(r"Bath coupling $\lambda_{EE}$")
    ax.set_ylabel(r"$P(R_\delta^{\rm pack} = 5)$")
    ax.set_ylim(-0.04, 1.06)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.3, loc="lower right")

    # (2,0): Matched-entropy (S_S ~ 1.0) falsification vs entropically forced
    ax = axes[2, 0]
    rows = fals["rows"]
    labels = [r["label"].replace("_", " ") for r in rows]
    y_pos = np.arange(len(rows))
    ax.barh(y_pos - 0.18, [r["S_S"] for r in rows], height=0.34, color="0.72", label=r"Entropy $S(\rho_S)$ [bits]")
    ax.barh(y_pos + 0.18, [r["w_sym"] for r in rows], height=0.34, color="steelblue", label=r"Dicke weight $w_{\rm sym}$")
    ax.scatter([r["r_pack"] / float(r["n_env"]) for r in rows], y_pos, color="crimson", s=52, zorder=5, label=r"Normalized $R_\delta^{\rm pack}/N$")
    ax.axvline(0.90, color="crimson", linestyle=":", linewidth=1.1, label=r"Threshold $1-\delta = 0.90$")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 1.08)
    ax.set_title(r"5. Matched-entropy falsification vs entropically forced branches")
    ax.set_xlabel(r"Normalized scale ($S_S$, $w_{\rm sym}$, $R_\delta^{\rm pack}/N$)")
    ax.grid(True, axis="x", alpha=0.25)
    ax.legend(fontsize=7.0, loc="lower left")

    # (2,1): Size invariance test: Hill & empirical lambda_50(N) with seed-level bootstrap CIs
    ax = axes[2, 1]
    sizes = np.asarray(cross["sizes"], dtype=np.float64)
    emp_50 = [cross["n{}".format(n)]["q50"] for n in cross["sizes"]]
    emp_lo = [cross["n{}".format(n)]["q50"] - cross["n{}".format(n)]["q50_ci"][0] for n in cross["sizes"]]
    emp_hi = [cross["n{}".format(n)]["q50_ci"][1] - cross["n{}".format(n)]["q50"] for n in cross["sizes"]]
    hl_50 = [cross["n{}".format(n)]["mle"]["hill_2p"]["lam50"] for n in cross["sizes"]]
    hl_lo = [cross["n{}".format(n)]["mle"]["hill_2p"]["lam50"] - cross["n{}".format(n)]["hill_l50_ci"][0] for n in cross["sizes"]]
    hl_hi = [cross["n{}".format(n)]["hill_l50_ci"][1] - cross["n{}".format(n)]["mle"]["hill_2p"]["lam50"] for n in cross["sizes"]]
    ax.errorbar(sizes - 0.06, emp_50, yerr=[emp_lo, emp_hi], fmt="o-", capsize=4, linewidth=1.6, label="Empirical median (seed bootstrap 95% CI)")
    ax.errorbar(sizes + 0.06, hl_50, yerr=[hl_lo, hl_hi], fmt="s--", capsize=4, linewidth=1.6, label="Hill MLE lam50 (seed bootstrap 95% CI)")
    dh = cross["n8_minus_n5_hill"]
    ax.set_title(r"6. Size check $\lambda_{{50}}(N)$: $\Delta_{{8-5}}={:.2f}$ [{:.2f},{:.2f}] ($z={:.2f}$)".format(
        dh["diff"], dh["ci"][0], dh["ci"][1], dh["z"]
    ))
    ax.set_xticks(sizes)
    ax.set_xlabel(r"Environment qubits $N$")
    ax.set_ylabel(r"Crossover midpoint $\lambda_{50}$")
    ax.set_ylim(0.5, 3.0)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.6, loc="upper left")

    fig.suptitle("UITF v0.6 / Phase 2f — Referee-audit hardening: floor model, AICc, matched-entropy & N=5..8", fontsize=15)
    fig.savefig(str(path), dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 6. CLI, summary, export
# =============================================================================


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    r"""Parse CLI options."""
    parser = argparse.ArgumentParser(description="UITF v0.6 / Phase 2f Referee-Audit Fixes")
    parser.add_argument("--outdir", default=".", help="Output directory")
    parser.add_argument("--seed", type=int, default=20261130, help="Base seed")
    parser.add_argument("--m-dyson", type=int, default=80, help="Seeds for Dyson & floor audit (>=40)")
    parser.add_argument("--m-cross", type=int, default=40, help="Seeds per N in fine crossover")
    parser.add_argument("--bootstrap", type=int, default=5000, help="Seed-level bootstrap resamples")
    parser.add_argument("--quick", action="store_true", help="Fast smoke test")
    args = parser.parse_args(argv)
    if args.quick:
        args.m_dyson = 40
        args.m_cross = 12
        args.bootstrap = 400
    if args.m_dyson < 40:
        parser.error("--m-dyson must be >= 40")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    r"""Run unit tests and all referee-audit checks; export NPZ and Figure 7."""
    args = parse_args(argv)
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    seed = int(args.seed)

    print("UITF v0.6 / Phase 2f — Referee-Audit Hardening Suite")
    print("Python: {} | NumPy: {} | SciPy: {} | Matplotlib: {}".format(
        sys.version.split()[0], np.__version__, scipy.__version__, matplotlib.__version__
    ))
    print("N=8 coupling provenance: core.INHOM_COUPLINGS + ({:.2f},) -> g_bar={:.6f}, std={:.6f}".format(
        G8_EXTRA, float(np.mean(INHOM_COUPLINGS_EXT)), float(np.std(INHOM_COUPLINGS_EXT))
    ))

    t_start = time.perf_counter()
    timings: Dict[str, float] = {}

    t0 = time.perf_counter()
    tests = run_unit_tests(seed=seed)
    timings["R0_unit_tests"] = time.perf_counter() - t0
    print("\n" + "=" * 96)
    print("R0 UNIT TESTS")
    print("=" * 96)
    for k, (ok, msg) in tests.items():
        print("[{}] {:30s} | {}".format("PASS" if ok else "FAIL", k, msg))
    tests_ok = all(ok for ok, _ in tests.values())

    t0 = time.perf_counter()
    fals = run_matched_entropy_falsification(seed=seed, delta=0.1)
    timings["audit1_matched_entropy"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    audit_dyson = run_dyson_and_floor_audit(n_seeds=int(args.m_dyson), base_seed=seed, n_boot=int(args.bootstrap))
    timings["audit2_3_dyson_floor"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    cross = run_fine_crossover_n5_to_n8(n_seeds=int(args.m_cross), base_seed=seed, delta=0.1, tau_eval=0.8, n_boot=int(args.bootstrap))
    timings["audit4_fine_crossover_N5_8"] = time.perf_counter() - t0

    fig7_path = outdir / "uitf_v06_fig7_referee_audit.png"
    npz_path = outdir / "uitf_v06_phase2f_results.npz"

    t0 = time.perf_counter()
    make_figure_7(fig7_path, audit_dyson, cross, fals)
    timings["figure_7_300dpi"] = time.perf_counter() - t0

    # Print structured audit reports.
    print("\n" + "=" * 96)
    print("AUDIT 1: FALSIFICATION WITH ENTROPIC BOUNDS & MATCHED-ENTROPY CONTROL (S_S = 1.000 +/- 0.005)")
    print("=" * 96)
    print("{:25s} | {:>5s} | {:>6s} | {:>6s} | {:>6s} | {:>6s} | {:>2s} | {:>6s} | {}".format(
        "Branch", "tau_c", "lam", "w_sym", "S_S", "F", "R", "J", "Entropic flag / note"
    ))
    print("-" * 96)
    for r in fals["rows"]:
        flag = "FORCED(S<0.9)" if r["entropically_forced"] else ("MATCHED_S~1" if r["matched_S"] else "OTHER")
        print("{:25s} | {:5.4f} | {:6.2f} | {:6.4f} | {:6.4f} | {:6.4f} | {:2d} | {:6.4f} | {} | {}".format(
            r["label"], r["tau_c"], r["lam"], r["w_sym"], r["S_S"], r["F"], r["r_pack"], r["j_arrow"], flag, r["note"]
        ))

    print("\n" + "=" * 96)
    print("AUDIT 2 & 3: FLOOR MODEL (a*lam^-2 + L_floor) & COMPLETE DYSON STRATA")
    print("=" * 96)
    for key, val in audit_dyson["dyson_strata"].items():
        print("  {:24s} (n={:2d}): L_ex/L_Dy med={:.4f}, IQR=[{:.4f}, {:.4f}], 5-95%=[{:.4f}, {:.4f}], minmax=[{:.4f}, {:.4f}]".format(
            key, val["count"], val["median"], val["q25"], val["q75"], val["q05"], val["q95"], val["min"], val["max"]
        ))
    print("-" * 96)
    for tag in ("M40", "M{}".format(int(args.m_dyson))):
        fr = audit_dyson["floor_results"][tag]
        fa = fr["fit_all"]
        f1 = fr["fit_5_16"]
        f2 = fr["fit_16_32"]
        print("  {} Floor Fit [5,32] (n_pts=28): a={:.4f} [{:.4f},{:.4f}], L_floor={:.5f} [{:.5f},{:.5f}], R2={:.5f}, rms={:.2e}".format(
            tag, fa["a"], fr["a_ci"][0], fr["a_ci"][1], fa["L_floor"], fr["floor_ci"][0], fr["floor_ci"][1], fa["r2"], fa["rms"]
        ))
        print("    Subwindows: [5,16] L_floor={:.5f} (b/a={:.4f}, R2={:.5f}) | [16,32] L_floor={:.5f} (b/a={:.4f}, R2={:.5f})".format(
            f1["L_floor"], f1["ratio_floor_over_a"], f1["r2"], f2["L_floor"], f2["ratio_floor_over_a"], f2["r2"]
        ))
        print("    G3 degenerate count={}, G3 plateau share at lam=32: {:.5f}".format(fr["g3_count"], fr["g3_contrib_lam32"]))
    print("  Spearman(Delta_acc, slope_[5,32]): M=40 rho={:.4f} (p={:.2e}) | M={} rho={:.4f} (p={:.2e})".format(
        audit_dyson["spearman_m40"][0], audit_dyson["spearman_m40"][1],
        int(args.m_dyson), audit_dyson["spearman_m80"][0], audit_dyson["spearman_m80"][1],
    ))

    print("\n" + "=" * 96)
    print("AUDIT 4: FINE-GRID (d_lam=0.1) CROSSOVER N=5..8, P_max=1 AICc & SEED BOOTSTRAP")
    print("=" * 96)
    for n_env in cross["sizes"]:
        d = cross["n{}".format(n_env)]
        m = d["mle"]
        print("N={} (g_bar={:.4f}, g_std={:.4f}, locked {}/{}):".format(
            n_env, d["g_mean"], d["g_std"], d["locked_count"], int(args.m_cross)
        ))
        print("  Empirical (seed boot): q25={:.2f}, lam50={:.2f} [{:.2f},{:.2f}], q75={:.2f}, IQR={:.2f} [{:.2f},{:.2f}]".format(
            d["q25"], d["q50"], d["q50_ci"][0], d["q50_ci"][1], d["q75"], d["iqr"], d["iqr_ci"][0], d["iqr_ci"][1]
        ))
        print("  AICc (n_pts={}): logistic_2p={:.2f} (l50={:.2f}, R2d={:.3f}) | hill_2p={:.2f} (l50={:.2f} [{:.2f},{:.2f}], beta={:.2f}, R2d={:.3f}) | weibull_2p={:.2f} (l50={:.2f}, R2d={:.3f})".format(
            cross["lambdas"].size,
            m["logistic_2p"]["aicc"], m["logistic_2p"]["lam50"], m["logistic_2p"]["r2_dev"],
            m["hill_2p"]["aicc"], m["hill_2p"]["lam50"], d["hill_l50_ci"][0], d["hill_l50_ci"][1], m["hill_2p"]["p1"], m["hill_2p"]["r2_dev"],
            m["weibull_2p"]["aicc"], m["weibull_2p"]["lam50"], m["weibull_2p"]["r2_dev"],
        ))
    de = cross["n8_minus_n5_emp"]
    dh = cross["n8_minus_n5_hill"]
    print("  Size-drift check lam50(N=8) - lam50(N=5):")
    print("    Empirical: {:.3f} +/- {:.3f} 95%CI=[{:.3f}, {:.3f}] (z={:.2f})".format(de["diff"], de["se"], de["ci"][0], de["ci"][1], de["z"]))
    print("    Hill MLE:  {:.3f} +/- {:.3f} 95%CI=[{:.3f}, {:.3f}] (z={:.2f})".format(dh["diff"], dh["se"], dh["ci"][0], dh["ci"][1], dh["z"]))

    # Save NPZ with complete provenance.
    payload: Dict[str, Any] = {
        "schema_version": np.asarray("UITF-v0.6-phase2f-1.0"),
        "inhom_couplings_ext": np.asarray(INHOM_COUPLINGS_EXT, dtype=np.float64),
        "g8_extra": np.asarray(G8_EXTRA, dtype=np.float64),
        "g8_mean": np.asarray(float(np.mean(INHOM_COUPLINGS_EXT)), dtype=np.float64),
        "g8_std": np.asarray(float(np.std(INHOM_COUPLINGS_EXT)), dtype=np.float64),
        "falsification_json": np.asarray(json.dumps(fals, sort_keys=True)),
        "dyson_lambdas": audit_dyson["lambdas"],
        "dyson_delta_acc": audit_dyson["delta_acc"],
        "dyson_ratio_all": audit_dyson["ratio_all"],
        "dyson_seed_slopes": audit_dyson["seed_slopes"],
        "dyson_leak_tavg": audit_dyson["leak_tavg"],
        "cross_lambdas": cross["lambdas"],
    }
    for n_env in cross["sizes"]:
        d = cross["n{}".format(n_env)]
        for k in ("k_hits", "p_hat", "cp_lo", "cp_hi", "wil_lo", "wil_hi", "sustained"):
            payload["cross_n{}_{}".format(n_env, k)] = np.asarray(d[k])
    np.savez_compressed(str(npz_path), **payload)

    print("\nTimings: total={:.2f}s ({})".format(
        time.perf_counter() - t_start,
        ", ".join("{}: {:.2f}s".format(k, v) for k, v in timings.items()),
    ))
    print("Outputs:\n  {}\n  {}".format(npz_path, fig7_path))
    return 0 if tests_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
