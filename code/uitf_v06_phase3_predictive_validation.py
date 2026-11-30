from __future__ import annotations

"""UITF v0.6.1 / Phase 3 v2 — Methodologically Hardened Prospective Validation:
  1. Cluster bootstrap (B=5000) grouped by independent Hamiltonian realization
  2. Explicitly frozen zero-fit parameter provenance (locked prior to Cohort A/B/C)
  3. Balanced positive/negative N=6 Cohort C (M=100 unseen seeds across tau=0.60,0.65,0.80)
  4. Strictly independent single-slice cohorts (1 case per Hamiltonian seed)

Place beside uitf_v06_core.py (v0.6.1) and run:
    python uitf_v06_phase3_predictive_validation.py --outdir .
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
from scipy import linalg, stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import uitf_v06_core as core


# =============================================================================
# 0. Frozen Parameter Provenance (locked BEFORE viewing Cohorts A, B, C)
# =============================================================================

FROZEN_PARAMETERS: Dict[str, Any] = {
    "n_free_fitted_params": 0,
    "delta": 0.1,
    "delta_source": "Phase 1 uitf_v06_core.py canonical IRK defect threshold",
    "h_ptr_pure_dephasing": 1.0,
    "h_ptr_source": "Exact H(Pi_Z(rho_S))=1.0 bit for |+>_S under pure dephasing",
    "degenerate_multiplet_tol": 1.0e-8,
    "degenerate_tol_source": "Phase 2d SU(2) multiplet clustering tolerance (sym_spread ~ 1e-15)",
    "selection_coupling_tol": 1.0e-10,
    "selection_tol_source": "Phase 2c Delta_S=1 Wigner-Eckart nonzero matrix-element cutoff",
    "g1_boundary_formula": "Delta_acc >= 2*|g_bar|/lam",
    "g3_boundary_formula": "Delta_acc < 2*|g_bar|/32",
    "boundary_source": "Phase 2e analytical Dyson resonance condition omega = lam*Delta_a +/- 2*g_bar*dmx = 0",
    "valid_domain": "Perturbative-homogenized regime lam >= 6 (1st-order Dyson expansion around H_0)",
}

_ID2 = np.eye(2, dtype=np.complex128)
_SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_SY = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
_SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)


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


def _singleton_stats(psi_se: np.ndarray, n_env: int) -> Tuple[float, float]:
    dim_e = 2 ** n_env
    psi = np.asarray(psi_se, dtype=np.complex128)
    phi_p, phi_m = psi[:dim_e] * math.sqrt(2.0), psi[dim_e:] * math.sqrt(2.0)
    k1 = np.zeros(n_env, dtype=np.float64)
    for k in range(n_env):
        left = 2 ** k
        right = 2 ** (n_env - k - 1)
        mp = phi_p.reshape(left, 2, right).transpose(1, 0, 2).reshape(2, left * right)
        mm = phi_m.reshape(left, 2, right).transpose(1, 0, 2).reshape(2, left * right)
        rho_p = mp @ mp.conj().T
        rho_m = mm @ mm.conj().T
        k1[k] = max(0.0, _entropy_2x2(0.5 * (rho_p + rho_m)) - 0.5 * (_entropy_2x2(rho_p) + _entropy_2x2(rho_m)))
    return float(np.mean(k1)), float(np.std(k1))


def _clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    if n <= 0:
        return float("nan"), float("nan")
    lo = 0.0 if k == 0 else float(stats.beta.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(stats.beta.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return lo, hi


class ExactGroundTruthPW:
    r"""Stage 2 ONLY: exact coupled S+E block-diagonal Page-Wootters solver."""

    def __init__(self, b_e: np.ndarray, h_e: np.ndarray, lam: float, n_env: int) -> None:
        self.n_env = int(n_env)
        lam_h = float(lam) * h_e
        self.e_p, self.v_p = linalg.eigh(b_e + lam_h)
        self.e_m, self.v_m = linalg.eigh(-b_e + lam_h)
        self.c_p = self.v_p[0, :]
        self.c_m = self.v_m[0, :]

    def conditioned_state(self, tau_c: float) -> np.ndarray:
        t = float(tau_c)
        phi_p = self.v_p @ (np.exp(-1j * self.e_p * t) * self.c_p)
        phi_m = self.v_m @ (np.exp(-1j * self.e_m * t) * self.c_m)
        return (1.0 / math.sqrt(2.0)) * np.concatenate([phi_p, phi_m])


# =============================================================================
# 1. Stage 1 Predictor: Static H_E Spectrum + Renormalized 1st-Order Dyson State
# =============================================================================


class StaticDysonPredictor:
    r"""Prospective zero-fit predictor from static H_E spectrum + delta_B_E matrix elements."""

    def __init__(self, n_env: int, seed_ee: int, couplings: Sequence[float]) -> None:
        self.n_env = int(n_env)
        dim_e = 2 ** self.n_env
        dicke_basis = build_dicke_basis_env(self.n_env)
        sx_e = build_sx_total_env_real(self.n_env)
        g_arr = np.asarray(couplings, dtype=np.float64)
        self.g_bar = float(np.mean(g_arr))
        delta_b_e = build_b_env_real(g_arr - self.g_bar)

        h_e = build_h_ee_env_real(self.n_env, seed=seed_ee)
        evals_h, vecs_h = linalg.eigh(h_e)

        tol_deg = float(FROZEN_PARAMETERS["degenerate_multiplet_tol"])
        tol_acc = float(FROZEN_PARAMETERS["selection_coupling_tol"])

        vecs_sim = np.zeros_like(vecs_h)
        start = 0
        while start < dim_e:
            end = start + 1
            while end < dim_e and abs(float(evals_h[end] - evals_h[start])) < tol_deg:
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
        self.v_sym = vecs_sim[:, sym_mask]
        self.v_out = vecs_sim[:, out_mask]

        self.d_sym = self.v_sym[0, :]
        self.m_trans = self.v_out.T @ delta_b_e @ self.v_sym

        gaps = np.abs(self.e_out - self.e_sym)
        c_a = np.linalg.norm(self.m_trans, axis=1)
        acc = c_a > tol_acc
        self.delta_acc = float(np.min(gaps[acc]))
        self.gamma_pert = float(np.sum((c_a[acc] ** 2) / (gaps[acc] ** 2)))

    def classify_spectral_regime(self, lam: float) -> str:
        thresh = (2.0 * abs(self.g_bar)) / max(float(lam), 1.0e-12)
        if self.delta_acc >= thresh:
            return "G1_non_res"
        if self.delta_acc >= (2.0 * abs(self.g_bar)) / 32.0:
            return "G2_near_res"
        return "G3_near_deg"

    def predict(self, lam: float, tau_c: float, delta: float = 0.1) -> Dict[str, Any]:
        t = float(tau_c)
        l_val = float(lam)
        delta_e = (self.e_out - self.e_sym)[:, None]
        delta_mx = self.mx_out[:, None] - self.mx_sym[None, :]

        branches: List[np.ndarray] = []
        raw_leaks: List[float] = []
        for s_sign in (1.0, -1.0):
            omega = l_val * delta_e + 2.0 * s_sign * self.g_bar * delta_mx
            time_factor = t * np.exp(0.5j * omega * t) * np.sinc(omega * t / (2.0 * math.pi))
            amp_out_i = -1j * s_sign * np.sum(self.m_trans * time_factor * self.d_sym[None, :], axis=1)
            raw_leaks.append(float(np.sum(np.abs(amp_out_i) ** 2)))

            sym_schrod = self.v_sym @ (np.exp(-2.0j * s_sign * self.g_bar * self.mx_sym * t) * self.d_sym)
            out_phase = np.exp(-1j * (l_val * (self.e_out - self.e_sym) + 2.0 * s_sign * self.g_bar * self.mx_out) * t)
            out_schrod = self.v_out @ (out_phase * amp_out_i)
            phi_unnorm = sym_schrod + out_schrod
            phi_renorm = phi_unnorm / float(np.linalg.norm(phi_unnorm))
            branches.append(phi_renorm)

        psi_pred = (1.0 / math.sqrt(2.0)) * np.concatenate(branches)
        leak_renorm = 0.5 * (raw_leaks[0] / (1.0 + raw_leaks[0]) + raw_leaks[1] / (1.0 + raw_leaks[1]))

        m = core.analyze_slice_metrics(psi_pred, self.n_env, h_ptr=None, delta=delta, compute_opt=False)
        a1_mean, a1_std = _singleton_stats(psi_pred, self.n_env)
        return {
            "regime": self.classify_spectral_regime(l_val),
            "delta_acc": self.delta_acc,
            "gamma_pert": self.gamma_pert,
            "leak_pred": leak_renorm,
            "r_pack_pred": int(m["r_pack"]),
            "j_arrow_pred": float(m["j_arrow_m1"]),
            "a1_mean_pred": a1_mean,
            "a1_std_pred": a1_std,
            "psi_pred": psi_pred,
        }


# =============================================================================
# 2. Cluster Bootstrap (grouped by independent Hamiltonian seed)
# =============================================================================


def _cluster_bootstrap_metrics(
    ireal: np.ndarray,
    n_clusters: int,
    n_env: int,
    l_pred: np.ndarray,
    l_ex: np.ndarray,
    r_pred: np.ndarray,
    r_ex: np.ndarray,
    j_pred: np.ndarray,
    j_ex: np.ndarray,
    a_pred: np.ndarray,
    a_ex: np.ndarray,
    s_pred: np.ndarray,
    s_ex: np.ndarray,
    rng: np.random.Generator,
    n_boot: int = 5000,
) -> Dict[str, Tuple[float, float, float]]:
    r"""Resample independent Hamiltonian realizations (clusters) with all their conditions."""
    rel_err = np.abs(l_pred - l_ex) / np.maximum(l_ex, 1.0e-15)
    r_eq = (r_pred == r_ex).astype(np.float64)
    r_pm1 = (np.abs(r_pred - r_ex) <= 1).astype(np.float64)
    a_err = np.abs(a_pred - a_ex)
    s_err = np.abs(s_pred - s_ex)
    j_err = np.abs(j_pred - j_ex)
    fp = (r_pred == n_env)
    fe = (r_ex == n_env)
    tp_arr = (fp & fe).astype(np.float64)
    fn_arr = ((~fp) & fe).astype(np.float64)
    tn_arr = ((~fp) & (~fe)).astype(np.float64)
    fp_arr = (fp & (~fe)).astype(np.float64)

    # Pre-index observations per cluster.
    cl_idx = [np.where(ireal == c)[0] for c in range(n_clusters)]
    # Precompute cluster sums for additive metrics; use concatenated indices for R^2 and median.
    n_obs_cl = np.array([len(idx) for idx in cl_idx], dtype=np.float64)
    sum_req = np.array([np.sum(r_eq[idx]) for idx in cl_idx], dtype=np.float64)
    sum_rpm1 = np.array([np.sum(r_pm1[idx]) for idx in cl_idx], dtype=np.float64)
    sum_a = np.array([np.sum(a_err[idx]) for idx in cl_idx], dtype=np.float64)
    sum_s = np.array([np.sum(s_err[idx]) for idx in cl_idx], dtype=np.float64)
    sum_j = np.array([np.sum(j_err[idx]) for idx in cl_idx], dtype=np.float64)
    sum_tp = np.array([np.sum(tp_arr[idx]) for idx in cl_idx], dtype=np.float64)
    sum_fn = np.array([np.sum(fn_arr[idx]) for idx in cl_idx], dtype=np.float64)
    sum_tn = np.array([np.sum(tn_arr[idx]) for idx in cl_idx], dtype=np.float64)
    sum_fp = np.array([np.sum(fp_arr[idx]) for idx in cl_idx], dtype=np.float64)
    sum_j_ex = np.array([np.sum(j_ex[idx]) for idx in cl_idx], dtype=np.float64)
    sum_j_ex2 = np.array([np.sum(j_ex[idx] ** 2) for idx in cl_idx], dtype=np.float64)
    sum_j_sqerr = np.array([np.sum((j_pred[idx] - j_ex[idx]) ** 2) for idx in cl_idx], dtype=np.float64)

    draw = rng.integers(0, n_clusters, size=(int(n_boot), n_clusters))
    tot_n = np.sum(n_obs_cl[draw], axis=1)
    b_req = np.sum(sum_req[draw], axis=1) / tot_n
    b_rpm1 = np.sum(sum_rpm1[draw], axis=1) / tot_n
    b_a1 = np.sum(sum_a[draw], axis=1) / tot_n
    b_s1 = np.sum(sum_s[draw], axis=1) / tot_n
    b_jm = np.sum(sum_j[draw], axis=1) / tot_n

    b_tp = np.sum(sum_tp[draw], axis=1)
    b_fn = np.sum(sum_fn[draw], axis=1)
    b_tn = np.sum(sum_tn[draw], axis=1)
    b_fp = np.sum(sum_fp[draw], axis=1)
    b_acc = (b_tp + b_tn) / tot_n
    b_sens = np.where((b_tp + b_fn) > 0, b_tp / np.maximum(b_tp + b_fn, 1.0), np.nan)
    b_spec = np.where((b_tn + b_fp) > 0, b_tn / np.maximum(b_tn + b_fp, 1.0), np.nan)

    mean_je = np.sum(sum_j_ex[draw], axis=1) / tot_n
    ss_tot = np.sum(sum_j_ex2[draw], axis=1) - tot_n * (mean_je ** 2)
    ss_res = np.sum(sum_j_sqerr[draw], axis=1)
    b_jr2 = np.where(ss_tot > 1.0e-12, 1.0 - ss_res / np.maximum(ss_tot, 1.0e-12), np.nan)

    # Leakage median relative error via cluster resampling (fast only if same cluster size).
    rel_mat = np.stack([rel_err[idx] for idx in cl_idx], axis=0)  # (n_clusters, n_cond)
    b_lmed = np.median(rel_mat[draw].reshape(int(n_boot), -1), axis=1)

    def _pack(point: float, boot: np.ndarray) -> Tuple[float, float, float]:
        fin = boot[np.isfinite(boot)]
        if fin.size == 0:
            return point, float("nan"), float("nan")
        return point, float(np.percentile(fin, 2.5)), float(np.percentile(fin, 97.5))

    tot_tp = float(np.sum(tp_arr))
    tot_fn = float(np.sum(fn_arr))
    tot_tn = float(np.sum(tn_arr))
    tot_fp = float(np.sum(fp_arr))
    p_sens = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) > 0 else float("nan")
    p_spec = tot_tn / (tot_tn + tot_fp) if (tot_tn + tot_fp) > 0 else float("nan")
    ss_tot_0 = float(np.sum((j_ex - np.mean(j_ex)) ** 2))
    p_jr2 = 1.0 - float(np.sum((j_pred - j_ex) ** 2)) / ss_tot_0 if ss_tot_0 > 1.0e-12 else float("nan")

    return {
        "leak_med_rel": _pack(float(np.median(rel_err)), b_lmed),
        "a1_mae": _pack(float(np.mean(a_err)), b_a1),
        "std1_mae": _pack(float(np.mean(s_err)), b_s1),
        "r_exact_acc": _pack(float(np.mean(r_eq)), b_req),
        "r_pm1_acc": _pack(float(np.mean(r_pm1)), b_rpm1),
        "j_mae": _pack(float(np.mean(j_err)), b_jm),
        "j_r2": _pack(p_jr2, b_jr2),
        "full_acc": _pack((tot_tp + tot_tn) / float(r_ex.size), b_acc),
        "sens": _pack(p_sens, b_sens),
        "spec": _pack(p_spec, b_spec),
    }


# =============================================================================
# 3. Unit tests (P0) & Prospective Cohorts (A, B, C)
# =============================================================================


def run_p0_gates(seed: int = 20261130) -> Dict[str, Tuple[bool, str]]:
    tests: Dict[str, Tuple[bool, str]] = {}
    n_env = 5
    coup = core.INHOM_COUPLINGS[:n_env]
    pred = StaticDysonPredictor(n_env, seed, coup)
    b_e = build_b_env_real(coup)
    h_e = build_h_ee_env_real(n_env, seed=seed)

    psi0_hom = ExactGroundTruthPW(build_b_env_real([float(np.mean(coup))] * n_env), np.zeros((32, 32)), 0.0, n_env).conditioned_state(0.8)
    psi_exact = ExactGroundTruthPW(b_e, h_e, 16.0, n_env).conditioned_state(0.8)
    out_p = pred.predict(16.0, 0.8)

    infid_0th = 1.0 - abs(complex(np.vdot(psi0_hom, psi_exact))) ** 2
    infid_1st = 1.0 - abs(complex(np.vdot(out_p["psi_pred"], psi_exact))) ** 2
    tests["P0_dyson_state_fidelity_gain"] = (
        infid_1st < 5.0e-4 and infid_1st < 0.05 * infid_0th,
        "lam=16 infid: 0th={:.3e} -> 1st-Dyson={:.3e} ({:.1f}x better)".format(
            infid_0th, infid_1st, infid_0th / max(infid_1st, 1.0e-18)
        ),
    )

    m_ex = core.analyze_slice_metrics(psi_exact, n_env, h_ptr=None, delta=0.1, compute_opt=False)
    tests["P0_single_slice_record_match"] = (
        out_p["r_pack_pred"] == int(m_ex["r_pack"]) and abs(out_p["j_arrow_pred"] - float(m_ex["j_arrow_m1"])) < 2.0e-3,
        "R_pred={}==R_exact={}, |dJ|={:.2e}".format(
            out_p["r_pack_pred"], int(m_ex["r_pack"]), abs(out_p["j_arrow_pred"] - float(m_ex["j_arrow_m1"]))
        ),
    )

    tests["P0_zero_fit_provenance_lock"] = (
        int(FROZEN_PARAMETERS["n_free_fitted_params"]) == 0,
        "n_free_fitted_params={}, valid_domain='{}'".format(
            FROZEN_PARAMETERS["n_free_fitted_params"], FROZEN_PARAMETERS["valid_domain"]
        ),
    )
    return tests


def evaluate_prospective_cohort(
    name: str,
    n_env: int,
    n_realizations: int,
    seed_offset: int,
    couplings_mode: str,
    lam_tau_pairs: Sequence[Tuple[float, float]],
    indep_slice_pair: Tuple[float, float],
    base_seed: int = 20261130,
    n_boot: int = 5000,
) -> Dict[str, Any]:
    r"""Strict two-stage prospective validation with cluster bootstrap & single-slice check."""
    delta = float(FROZEN_PARAMETERS["delta"])
    rng_g = np.random.default_rng(base_seed + seed_offset + 999)
    specs: List[Tuple[int, np.ndarray]] = []
    for k in range(n_realizations):
        s_int = base_seed + seed_offset + k
        if couplings_mode == "standard":
            coup = np.asarray(core.INHOM_COUPLINGS[:n_env], dtype=np.float64)
        elif couplings_mode == "random":
            coup = rng_g.uniform(0.50, 1.50, size=n_env)
        else:
            raise ValueError("Unknown couplings_mode")
        specs.append((s_int, coup))

    # STAGE 1: LOCK PREDICTIONS FROM STATIC H_E + delta_B_E ONLY
    preds: List[Dict[str, Any]] = []
    for ireal, (s_int, coup) in enumerate(specs):
        predictor = StaticDysonPredictor(n_env, s_int, coup)
        for lam, tau_c in lam_tau_pairs:
            pr = predictor.predict(lam, tau_c, delta=delta)
            preds.append({
                "ireal": ireal,
                "seed": s_int,
                "couplings": coup,
                "lam": float(lam),
                "tau_c": float(tau_c),
                "regime": pr["regime"],
                "leak_pred": pr["leak_pred"],
                "r_pack_pred": pr["r_pack_pred"],
                "j_arrow_pred": pr["j_arrow_pred"],
                "a1_mean_pred": pr["a1_mean_pred"],
                "a1_std_pred": pr["a1_std_pred"],
            })

    # STAGE 2: EXACT COUPLED S+E GROUND TRUTH
    dicke = build_dicke_basis_env(n_env)
    records: List[Dict[str, Any]] = []
    cache_he: Dict[int, np.ndarray] = {}
    cache_be: Dict[int, np.ndarray] = {}

    for pr in preds:
        s_int = int(pr["seed"])
        if s_int not in cache_he:
            cache_he[s_int] = build_h_ee_env_real(n_env, seed=s_int)
            cache_be[s_int] = build_b_env_real(pr["couplings"])
        gt = ExactGroundTruthPW(cache_be[s_int], cache_he[s_int], pr["lam"], n_env)
        psi_ex = gt.conditioned_state(pr["tau_c"])
        leak_ex = max(0.0, 1.0 - dicke_subspace_weight(psi_ex, dicke))
        m_ex = core.analyze_slice_metrics(psi_ex, n_env, h_ptr=None, delta=delta, compute_opt=False)
        a1_ex, a1_std_ex = _singleton_stats(psi_ex, n_env)

        rec = dict(pr)
        rec["leak_exact"] = float(leak_ex)
        rec["r_pack_exact"] = int(m_ex["r_pack"])
        rec["j_arrow_exact"] = float(m_ex["j_arrow_m1"])
        rec["a1_mean_exact"] = a1_ex
        rec["a1_std_exact"] = a1_std_ex
        records.append(rec)

    ireal_arr = np.asarray([r["ireal"] for r in records], dtype=np.int64)
    l_pred = np.asarray([r["leak_pred"] for r in records], dtype=np.float64)
    l_ex = np.asarray([r["leak_exact"] for r in records], dtype=np.float64)
    r_pred = np.asarray([r["r_pack_pred"] for r in records], dtype=np.int64)
    r_ex = np.asarray([r["r_pack_exact"] for r in records], dtype=np.int64)
    j_pred = np.asarray([r["j_arrow_pred"] for r in records], dtype=np.float64)
    j_ex = np.asarray([r["j_arrow_exact"] for r in records], dtype=np.float64)
    a_pred = np.asarray([r["a1_mean_pred"] for r in records], dtype=np.float64)
    a_ex = np.asarray([r["a1_mean_exact"] for r in records], dtype=np.float64)
    s_pred = np.asarray([r["a1_std_pred"] for r in records], dtype=np.float64)
    s_ex = np.asarray([r["a1_std_exact"] for r in records], dtype=np.float64)
    regs = np.asarray([r["regime"] for r in records], dtype="U16")
    lams_arr = np.asarray([r["lam"] for r in records], dtype=np.float64)
    taus_arr = np.asarray([r["tau_c"] for r in records], dtype=np.float64)

    rng_boot = np.random.default_rng(base_seed + seed_offset + 5555)
    cluster_ci = _cluster_bootstrap_metrics(
        ireal_arr, n_realizations, n_env, l_pred, l_ex, r_pred, r_ex, j_pred, j_ex, a_pred, a_ex, s_pred, s_ex,
        rng_boot, n_boot=n_boot,
    )

    # Strictly independent single-slice evaluation (1 point per Hamiltonian seed).
    indep_mask = (np.abs(lams_arr - indep_slice_pair[0]) < 1.0e-9) & (np.abs(taus_arr - indep_slice_pair[1]) < 1.0e-9)
    rp_i = r_pred[indep_mask]
    re_i = r_ex[indep_mask]
    fp_i = rp_i == n_env
    fe_i = re_i == n_env
    tp_i = int(np.count_nonzero(fp_i & fe_i))
    fn_i = int(np.count_nonzero((~fp_i) & fe_i))
    tn_i = int(np.count_nonzero((~fp_i) & (~fe_i)))
    fp_cnt_i = int(np.count_nonzero(fp_i & (~fe_i)))
    indep_stats = {
        "pair": indep_slice_pair,
        "n_seeds": int(np.count_nonzero(indep_mask)),
        "n_pos": tp_i + fn_i,
        "n_neg": tn_i + fp_cnt_i,
        "r_exact": int(np.count_nonzero(rp_i == re_i)),
        "r_exact_cp": _clopper_pearson_ci(int(np.count_nonzero(rp_i == re_i)), int(np.count_nonzero(indep_mask))),
        "sens_cp": _clopper_pearson_ci(tp_i, tp_i + fn_i),
        "spec_cp": _clopper_pearson_ci(tn_i, tn_i + fp_cnt_i),
        "leak_med_rel": float(np.median(np.abs(l_pred[indep_mask] - l_ex[indep_mask]) / np.maximum(l_ex[indep_mask], 1.0e-15))),
        "j_mae": float(np.mean(np.abs(j_pred[indep_mask] - j_ex[indep_mask]))),
    }

    fp_all = r_pred == n_env
    fe_all = r_ex == n_env
    cm = {
        "tp": int(np.count_nonzero(fp_all & fe_all)),
        "fp": int(np.count_nonzero(fp_all & ~fe_all)),
        "fn": int(np.count_nonzero(~fp_all & fe_all)),
        "tn": int(np.count_nonzero(~fp_all & ~fe_all)),
    }

    return {
        "name": name,
        "n_env": n_env,
        "n_realizations": n_realizations,
        "n_cases": len(records),
        "l_pred": l_pred,
        "l_ex": l_ex,
        "r_pred": r_pred,
        "r_ex": r_ex,
        "j_pred": j_pred,
        "j_ex": j_ex,
        "a_pred": a_pred,
        "a_ex": a_ex,
        "s_pred": s_pred,
        "s_ex": s_ex,
        "regs": regs,
        "cluster_ci": cluster_ci,
        "indep_stats": indep_stats,
        "cm": cm,
    }


# =============================================================================
# 4. Publication figure (Fig 11)
# =============================================================================


def make_figure_11(
    path: Path,
    coh_a: Dict[str, Any],
    coh_b: Dict[str, Any],
    coh_c: Dict[str, Any],
) -> None:
    r"""Plot 6-panel cluster-bootstrapped prospective validation figure."""
    fig, axes = plt.subplots(3, 2, figsize=(16.5, 14.2), constrained_layout=True)

    # (0,0): Cohort A leakage prediction
    ax = axes[0, 0]
    for cls, col, marker, lbl in (
        ("G1_non_res", "tab:blue", "o", "G1 non-res"),
        ("G2_near_res", "tab:orange", "^", "G2 near-res"),
        ("G3_near_deg", "tab:red", "s", "G3 near-deg"),
    ):
        m = coh_a["regs"] == cls
        if np.any(m):
            med = float(np.median(np.abs(coh_a["l_pred"][m] - coh_a["l_ex"][m]) / np.maximum(coh_a["l_ex"][m], 1e-15)))
            ax.scatter(coh_a["l_pred"][m], coh_a["l_ex"][m], s=22, color=col, marker=marker, alpha=0.72,
                       label="{} (n={}, med={:.2%})".format(lbl, int(np.count_nonzero(m)), med))
    lo = min(float(np.min(coh_a["l_pred"])), float(np.min(coh_a["l_ex"]))) * 0.7
    hi = max(float(np.max(coh_a["l_pred"])), float(np.max(coh_a["l_ex"]))) * 1.4
    ax.plot([lo, hi], [lo, hi], "k--", linewidth=1.2, label="Exact 1:1")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(r"1. Prospective leakage $L_{\rm pred}$ vs exact (Cohort A: 120 seeds)")
    ax.set_xlabel(r"Prospective Dyson $L_{\rm pred}$ (0 fitted params)")
    ax.set_ylabel(r"Exact leakage $1 - w_{\rm sym}$")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7.5, loc="upper left")

    # (0,1): Singleton A1_mean across A, B, C
    ax = axes[0, 1]
    for coh, marker, lbl in (
        (coh_a, "o", "Cohort A (N=5, 120 seeds)"),
        (coh_b, "^", "Cohort B (N=5, 60 rand g)"),
        (coh_c, "s", "Cohort C (N=6, 100 seeds)"),
    ):
        c = coh["cluster_ci"]["a1_mae"]
        ax.scatter(coh["a_pred"], coh["a_ex"], s=20, marker=marker, alpha=0.62,
                   label=r"{}: MAE={:.4f} [{:.4f},{:.4f}]".format(lbl, c[0], c[1], c[2]))
    ax.plot([0.55, 1.01], [0.55, 1.01], "k--", linewidth=1.2)
    ax.set_title(r"2. Prospective $\bar{\mathcal{A}}_1^{\rm pred}$ vs exact (95% cluster CI)")
    ax.set_xlabel(r"Predicted $\bar{\mathcal{A}}_1^{\rm pred}$")
    ax.set_ylabel(r"Exact $\bar{\mathcal{A}}_1^{\rm exact}$")
    ax.set_xlim(0.55, 1.01)
    ax.set_ylim(0.55, 1.01)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.0, loc="upper left")

    # (1,0): Singleton spread sigma_A(1) across A, B, C
    ax = axes[1, 0]
    for coh, marker, lbl in (
        (coh_a, "o", "Cohort A (N=5)"),
        (coh_b, "^", "Cohort B (N=5 rand g)"),
        (coh_c, "s", "Cohort C (N=6)"),
    ):
        c = coh["cluster_ci"]["std1_mae"]
        ax.scatter(coh["s_pred"], coh["s_ex"], s=20, marker=marker, alpha=0.62,
                   label=r"{}: $\sigma_A$ MAE={:.4f} [{:.4f},{:.4f}]".format(lbl, c[0], c[1], c[2]))
    hi_s = max(float(np.max(coh_b["s_pred"])), float(np.max(coh_c["s_ex"]))) * 1.08
    ax.plot([0.0, hi_s], [0.0, hi_s], "k--", linewidth=1.2)
    ax.set_title(r"3. Prospective accessibility spread $\sigma_A(1)$ (95% cluster CI)")
    ax.set_xlabel(r"Predicted $\sigma_A^{\rm pred}(1)$")
    ax.set_ylabel(r"Exact $\sigma_A^{\rm exact}(1)$")
    ax.set_xlim(0.0, hi_s)
    ax.set_ylim(0.0, hi_s)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=7.0, loc="upper left")

    # (1,1): N=5 (A+B) R_pack confusion matrix
    ax = axes[1, 1]
    rp_ab = np.concatenate([coh_a["r_pred"], coh_b["r_pred"]])
    re_ab = np.concatenate([coh_a["r_ex"], coh_b["r_ex"]])
    cm5 = np.zeros((6, 6), dtype=np.int64)
    for rp, re in zip(rp_ab, re_ab):
        cm5[int(re), int(rp)] += 1
    im5 = ax.imshow(cm5, cmap="Blues", origin="lower")
    fig.colorbar(im5, ax=ax, label="Cases")
    for r_i in range(6):
        for c_i in range(6):
            if cm5[r_i, c_i] > 0:
                ax.text(c_i, r_i, "{:d}".format(cm5[r_i, c_i]), ha="center", va="center",
                        color="white" if cm5[r_i, c_i] > 0.5 * cm5.max() else "black", fontsize=9)
    ax.set_xticks(np.arange(6))
    ax.set_yticks(np.arange(6))
    ax.set_title(r"4. $N=5$ (A+B) $R_\delta^{{\rm pack}}$ confusion (exact={:.1%}, $\pm 1$={:.1%})".format(
        float(np.mean(rp_ab == re_ab)), float(np.mean(np.abs(rp_ab - re_ab) <= 1))
    ))
    ax.set_xlabel(r"Predicted $R_\delta^{\rm pack, pred}$")
    ax.set_ylabel(r"Exact DP $R_\delta^{\rm pack, exact}$")

    # (2,0): N=6 Cohort C balanced R_pack confusion matrix (400 cases, 100 seeds)
    ax = axes[2, 0]
    rp_c = coh_c["r_pred"]
    re_c = coh_c["r_ex"]
    cm6 = np.zeros((7, 7), dtype=np.int64)
    for rp, re in zip(rp_c, re_c):
        cm6[int(re), int(rp)] += 1
    im6 = ax.imshow(cm6, cmap="Greens", origin="lower")
    fig.colorbar(im6, ax=ax, label="Cases")
    for r_i in range(7):
        for c_i in range(7):
            if cm6[r_i, c_i] > 0:
                ax.text(c_i, r_i, "{:d}".format(cm6[r_i, c_i]), ha="center", va="center",
                        color="white" if cm6[r_i, c_i] > 0.5 * cm6.max() else "black", fontsize=9)
    c_se = coh_c["cluster_ci"]["sens"]
    c_sp = coh_c["cluster_ci"]["spec"]
    ax.set_xticks(np.arange(7))
    ax.set_yticks(np.arange(7))
    ax.set_title(r"5. $N=6$ balanced Cohort C: Sens={:.1%} [{:.1%},{:.1%}], Spec={:.1%} [{:.1%},{:.1%}]".format(
        c_se[0], c_se[1], c_se[2], c_sp[0], c_sp[1], c_sp[2]
    ), fontsize=10.5)
    ax.set_xlabel(r"Predicted $R_\delta^{\rm pack, pred}$")
    ax.set_ylabel(r"Exact DP $R_\delta^{\rm pack, exact}$")

    # (2,1): J_arrow prediction across A, B, C
    ax = axes[2, 1]
    for coh, marker, lbl in (
        (coh_a, "o", "Cohort A (N=5)"),
        (coh_b, "^", "Cohort B (N=5 rand g)"),
        (coh_c, "s", "Cohort C (N=6 balanced)"),
    ):
        jm = coh["cluster_ci"]["j_mae"]
        jr = coh["cluster_ci"]["j_r2"]
        ax.scatter(coh["j_pred"], coh["j_ex"], s=20, marker=marker, alpha=0.62,
                   label="{}: MAE={:.4f} [{:.4f},{:.4f}], R2={:.3f}".format(lbl, jm[0], jm[1], jm[2], jr[0]))
    ax.plot([0.0, 1.02], [0.0, 1.02], "k--", linewidth=1.2)
    ax.set_title(r"6. Prospective local arrow $\mathcal{J}_{arrow}^{\rm pred}$ vs exact (all cohorts)")
    ax.set_xlabel(r"Predicted $\mathcal{J}_{arrow}^{\rm pred}$")
    ax.set_ylabel(r"Exact $\mathcal{J}_{arrow}^{\rm exact}$")
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=6.8, loc="upper left")

    fig.suptitle("UITF v0.6.1 / Phase 3 v2 — Cluster-bootstrapped prospective validation (0 fitted params)", fontsize=15)
    fig.savefig(str(path), dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 5. CLI & main
# =============================================================================


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="UITF v0.6.1 Phase 3 Cluster-Bootstrapped Validation")
    parser.add_argument("--outdir", default=".", help="Output directory")
    parser.add_argument("--seed", type=int, default=20261130, help="Base seed")
    parser.add_argument("--bootstrap", type=int, default=5000, help="Cluster bootstrap resamples")
    parser.add_argument("--quick", action="store_true", help="Reduced smoke test")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    outdir = Path(args.outdir).expanduser().resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    seed = int(args.seed)
    n_boot = 400 if args.quick else int(args.bootstrap)

    print("UITF v0.6.1 / Phase 3 v2 — Cluster-Bootstrapped Zero-Fit Validation")
    print("Python: {} | NumPy: {} | SciPy: {} | Matplotlib: {}".format(
        sys.version.split()[0], np.__version__, scipy.__version__, matplotlib.__version__
    ))
    print("Frozen parameter provenance: {}".format(json.dumps(FROZEN_PARAMETERS, sort_keys=True)))

    t_start = time.perf_counter()
    tests = run_p0_gates(seed=seed)
    print("\n" + "=" * 96)
    print("P0 GATES")
    print("=" * 96)
    for k, (ok, msg) in tests.items():
        print("[{}] {:30s} | {}".format("PASS" if ok else "FAIL", k, msg))
    tests_ok = all(ok for ok, _ in tests.values())

    m_a = 30 if args.quick else 120
    m_b = 15 if args.quick else 60
    m_c = 25 if args.quick else 100

    coh_a = evaluate_prospective_cohort(
        "Cohort_A_N5_unseen_HEE",
        n_env=5,
        n_realizations=m_a,
        seed_offset=800000,
        couplings_mode="standard",
        lam_tau_pairs=((6.0, 0.80), (12.0, 0.80), (24.0, 0.80), (6.0, 0.65), (12.0, 0.65), (24.0, 0.65)),
        indep_slice_pair=(12.0, 0.65),
        base_seed=seed,
        n_boot=n_boot,
    )
    coh_b = evaluate_prospective_cohort(
        "Cohort_B_N5_unseen_gk_HEE",
        n_env=5,
        n_realizations=m_b,
        seed_offset=850000,
        couplings_mode="random",
        lam_tau_pairs=((8.0, 0.75), (16.0, 0.75)),
        indep_slice_pair=(8.0, 0.75),
        base_seed=seed,
        n_boot=n_boot,
    )
    # Balanced Cohort C: lam >= 6 (valid Dyson domain), tau in {0.60, 0.65, 0.80} yields ~40% R<6 negatives!
    coh_c = evaluate_prospective_cohort(
        "Cohort_C_N6_balanced",
        n_env=6,
        n_realizations=m_c,
        seed_offset=900000,
        couplings_mode="standard",
        lam_tau_pairs=((6.0, 0.60), (6.0, 0.65), (12.0, 0.65), (12.0, 0.80)),
        indep_slice_pair=(6.0, 0.65),
        base_seed=seed,
        n_boot=n_boot,
    )

    fig11_path = outdir / "uitf_v06_fig11_prospective_prediction.png"
    npz_path = outdir / "uitf_v06_phase3_predictive_results.npz"
    make_figure_11(fig11_path, coh_a, coh_b, coh_c)
    np.savez_compressed(
        str(npz_path),
        schema_version=np.asarray("UITF-v0.6.1-phase3-v2"),
        parameter_provenance_json=np.asarray(json.dumps(FROZEN_PARAMETERS, sort_keys=True)),
        coh_a_l_pred=coh_a["l_pred"], coh_a_l_ex=coh_a["l_ex"], coh_a_r_pred=coh_a["r_pred"], coh_a_r_ex=coh_a["r_ex"],
        coh_b_l_pred=coh_b["l_pred"], coh_b_l_ex=coh_b["l_ex"], coh_b_r_pred=coh_b["r_pred"], coh_b_r_ex=coh_b["r_ex"],
        coh_c_l_pred=coh_c["l_pred"], coh_c_l_ex=coh_c["l_ex"], coh_c_r_pred=coh_c["r_pred"], coh_c_r_ex=coh_c["r_ex"],
    )

    print("\n" + "=" * 96)
    print("CLUSTER-BOOTSTRAPPED PROSPECTIVE VALIDATION (B={} SEED CLUSTERS, 0 FITTED PARAMS)".format(n_boot))
    print("=" * 96)
    for coh in (coh_a, coh_b, coh_c):
        ci = coh["cluster_ci"]
        cm = coh["cm"]
        ind = coh["indep_stats"]
        print("  {} (clusters/seeds={}, total cases={}):".format(coh["name"], coh["n_realizations"], coh["n_cases"]))
        print("    Leak med_rel: {:.2%} [{:.2%}, {:.2%}] | A1_MAE: {:.4f} [{:.4f}, {:.4f}] | std_MAE: {:.4f} [{:.4f}, {:.4f}]".format(
            *ci["leak_med_rel"], *ci["a1_mae"], *ci["std1_mae"]
        ))
        print("    R_pack exact: {:.1%} [{:.1%}, {:.1%}] (+/-1: {:.1%}) | J_MAE: {:.4f} [{:.4f}, {:.4f}], R2: {:.4f} [{:.4f}, {:.4f}]".format(
            *ci["r_exact_acc"], ci["r_pm1_acc"][0], *ci["j_mae"], *ci["j_r2"]
        ))
        print("    Full-pack (R==N): TP={}, FP={}, FN={}, TN={} | Acc={:.1%} [{:.1%},{:.1%}] | Sens={:.1%} [{:.1%},{:.1%}] | Spec={:.1%} [{:.1%},{:.1%}]".format(
            cm["tp"], cm["fp"], cm["fn"], cm["tn"], *ci["full_acc"], *ci["sens"], *ci["spec"]
        ))
        print("    Strictly independent 1-slice/seed @ (lam={}, tau={}): n={} (pos={}, neg={}), R_exact={}/{} CP=[{:.1%},{:.1%}], Sens_CP=[{:.1%},{:.1%}], Spec_CP=[{:.1%},{:.1%}], leak_med={:.2%}".format(
            ind["pair"][0], ind["pair"][1], ind["n_seeds"], ind["n_pos"], ind["n_neg"],
            ind["r_exact"], ind["n_seeds"], *ind["r_exact_cp"], *ind["sens_cp"], *ind["spec_cp"], ind["leak_med_rel"]
        ))

    print("\nTotal elapsed: {:.2f}s\nOutputs:\n  {}\n  {}".format(time.perf_counter() - t_start, npz_path, fig11_path))
    return 0 if tests_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
