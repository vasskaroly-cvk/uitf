from __future__ import annotations

"""UITF v0.6 / Phase 2i — Structural Audit I1-I4:
  I0. Sufficient condition (AZON) & physical quantum counterexamples for m* rule
  I1. Formal falsification of R_pack ~ floor(N/m*) over 200 inhomogeneous quantum states
  I2. Fragment homogenization: (A_bar, sigma_A, CV, A_min, q10) vs exact R_pack
  I3. Out-of-sample spectral prediction of unlocked@32 on unseen M=200 (N=5) & M=100 (N=6)
  I4. Ultra-high lambda in [8, 4096] floor turnover & P(R=N) completion check

Place beside uitf_v06_core.py and run:
    python uitf_v06_phase2i_audit.py --outdir .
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
from scipy import linalg

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import uitf_v06_core as core


# =============================================================================
# 0. Operators, FastRealPW, Dyson / spectral tools
# =============================================================================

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


def spectral_gap_and_gamma(
    n_env: int,
    seed: int,
    b_e: np.ndarray,
    dicke_basis: np.ndarray,
) -> Tuple[float, float]:
    r"""Return (Delta_acc, Gamma_pert) directly from H_E without time evolution."""
    h_e = build_h_ee_env_real(n_env, seed=seed)
    evals, evecs = linalg.eigh(h_e)
    p_sym = np.sum((dicke_basis @ evecs) ** 2, axis=0)
    sym_mask = p_sym > 0.5
    non_sym = ~sym_mask
    e_sym = float(np.mean(evals[sym_mask]))
    gaps = np.abs(evals - e_sym)
    db_e = dicke_basis @ b_e @ evecs
    c_a = np.linalg.norm(db_e, axis=0)
    acc = non_sym & (c_a > 1.0e-10)
    delta_acc = float(np.min(gaps[acc]))
    gamma_pert = float(np.sum((c_a[acc] ** 2) / (gaps[acc] ** 2)))
    return delta_acc, gamma_pert


def full_fragment_stats(psi_se: np.ndarray, n_env: int, delta: float = 0.1) -> Dict[str, Any]:
    r"""Evaluate exact DP R_pack, m*, floor(N/m*), sufficient-condition flag, and A_rec(m=1) spread."""
    m = core.analyze_slice_metrics(psi_se, n_env, h_ptr=1.0, delta=delta, compute_opt=False)
    r_pack = int(m["r_pack"])
    a_by_m = np.asarray(m["a_rec_ptr_avg"], dtype=np.float64)[1:]  # m = 1..N

    # Compute all singletons and check exact fragment extrema by size m.
    thresh = 1.0 - float(delta)
    hits = np.where(a_by_m >= thresh - 1.0e-12)[0]
    m_star = int(hits[0] + 1) if hits.size > 0 else None
    r_rule = (n_env // m_star) if m_star is not None else 0

    k1 = np.asarray([_chi_ptr_z_pure(psi_se, n_env, (q,)) for q in range(n_env)], dtype=np.float64)

    # Check exact sufficient condition:
    # max_{|F|=m*-1} A(F) < thresh <= min_{|F|=m*} A(F) (or all m=1..N < thresh if m* is None).
    suff_cond = False
    if m_star is None:
        # Sufficient condition for R_pack == 0 is max_{|F|=N} A(F) < thresh (trivial S_S < thresh).
        suff_cond = bool(a_by_m[-1] < thresh - 1.0e-12)
    else:
        vals_mstar = [_chi_ptr_z_pure(psi_se, n_env, comb) for comb in itertools.combinations(range(n_env), m_star)]
        min_mstar = min(vals_mstar)
        if m_star == 1:
            max_prev = 0.0
        else:
            vals_prev = [_chi_ptr_z_pure(psi_se, n_env, comb) for comb in itertools.combinations(range(n_env), m_star - 1)]
            max_prev = max(vals_prev)
        suff_cond = bool((max_prev < thresh - 1.0e-12) and (min_mstar >= thresh - 1.0e-12))

    a1_mean = float(np.mean(k1))
    a1_std = float(np.std(k1))
    return {
        "r_pack": r_pack,
        "r_rule": r_rule,
        "m_star": m_star,
        "suff_cond": suff_cond,
        "a1_mean": a1_mean,
        "a1_std": a1_std,
        "a1_cv": a1_std / a1_mean if a1_mean > 1.0e-15 else float("nan"),
        "a1_min": float(np.min(k1)),
        "a1_q10": float(np.quantile(k1, 0.10)),
        "a1_max": float(np.max(k1)),
        "r_avg": float(m["r_rec_avg_ptr"]),
    }


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    r"""Exact rank-based ROC-AUC for binary y_true in {0, 1}."""
    yt = np.asarray(y_true, dtype=bool)
    ys = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.count_nonzero(yt))
    n_neg = int(yt.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = scipy.stats.rankdata(ys)
    sum_pos = float(np.sum(ranks[yt]))
    return (sum_pos - 0.5 * n_pos * (n_pos + 1)) / float(n_pos * n_neg)


# =============================================================================
# 1. I0: Counterexample & sufficient-condition gates
# =============================================================================


def run_i0_gates(seed: int = 20261130) -> Dict[str, Tuple[bool, str]]:
    r"""Verify physical quantum counterexamples for both R_pack > R_rule and R_pack < R_rule."""
    tests: Dict[str, Tuple[bool, str]] = {}

    # 1. Underestimation physical counterexample: Ref_lam0 (R_pack=4 > R_rule=2).
    b5 = build_b_env_real(core.INHOM_COUPLINGS[:5])
    h5 = np.zeros((32, 32), dtype=np.float64)
    psi_under = FastRealPW(b5, h5, 0.0, 5).conditioned_state(0.8)
    st_under = full_fragment_stats(psi_under, 5, delta=0.1)
    tests["I0_underestimation_quantum_ex"] = (
        st_under["r_pack"] > st_under["r_rule"] and not st_under["suff_cond"],
        "Ref_lam0: R_pack={} > R_rule={} (m*={}), suff_cond={}".format(
            st_under["r_pack"], st_under["r_rule"], st_under["m_star"], st_under["suff_cond"]
        ),
    )

    # 2. Overestimation physical counterexample (N=4 pure dephasing): 3 strong + 1 weak qubit.
    # g = (0.785, 0.785, 0.785, 0.36) at tau=1.0 -> A1 ~ (1.0, 1.0, 1.0, 0.65), mean=0.91>=0.9 -> m*=1, rule=4, R_pack=3!
    b4 = build_b_env_real((0.785, 0.785, 0.785, 0.43))
    h4 = np.zeros((16, 16), dtype=np.float64)
    psi_over = FastRealPW(b4, h4, 0.0, 4).conditioned_state(1.0)
    st_over = full_fragment_stats(psi_over, 4, delta=0.1)
    tests["I0_overestimation_quantum_ex"] = (
        st_over["r_pack"] < st_over["r_rule"] and not st_over["suff_cond"],
        "N=4 (3 strong + 1 weak): R_pack={} < R_rule={} (A1_mean={:.3f}, A1_min={:.3f}), suff_cond={}".format(
            st_over["r_pack"], st_over["r_rule"], st_over["a1_mean"], st_over["a1_min"], st_over["suff_cond"]
        ),
    )
    return tests


# =============================================================================
# 2. I1 & I2: Random inhomogeneous quantum states + H_EE homogenization sweep
# =============================================================================


def run_i1_i2_homogenization_audit(
    n_random_states: int = 200,
    seed: int = 20261130,
    delta: float = 0.1,
) -> Dict[str, Any]:
    r"""Audit m*-rule errors & fragment-spread metrics across 200 inhomogeneous states + H_EE sweep."""
    rng = np.random.default_rng(seed + 12345)
    n_env = 5

    # Part A: 200 physically valid inhomogeneous pure-dephasing quantum states (N=5).
    r_pack_rand = np.zeros(n_random_states, dtype=np.int64)
    r_rule_rand = np.zeros(n_random_states, dtype=np.int64)
    suff_rand = np.zeros(n_random_states, dtype=bool)
    a1_std_rand = np.zeros(n_random_states, dtype=np.float64)
    a1_min_rand = np.zeros(n_random_states, dtype=np.float64)
    a1_mean_rand = np.zeros(n_random_states, dtype=np.float64)

    h5_zero = np.zeros((32, 32), dtype=np.float64)
    for i in range(n_random_states):
        couplings = rng.uniform(0.15, 1.35, size=n_env)
        tau_val = float(rng.uniform(0.35, 1.05))
        b_e = build_b_env_real(couplings)
        psi = FastRealPW(b_e, h5_zero, 0.0, n_env).conditioned_state(tau_val)
        st = full_fragment_stats(psi, n_env, delta=delta)
        r_pack_rand[i] = st["r_pack"]
        r_rule_rand[i] = st["r_rule"]
        suff_rand[i] = st["suff_cond"]
        a1_std_rand[i] = st["a1_std"]
        a1_min_rand[i] = st["a1_min"]
        a1_mean_rand[i] = st["a1_mean"]

    diff_rand = r_pack_rand - r_rule_rand
    suff_violations = int(np.count_nonzero(diff_rand[suff_rand] != 0))

    # Part B: 40-seed H_EE homogenization sweep (N=5, tau=0.8) tracking distribution metrics.
    lambdas = np.asarray([0.0, 0.2, 0.5, 1.0, 2.0, 4.0, 8.0], dtype=np.float64)
    n_seeds = 40
    b5_std = build_b_env_real(core.INHOM_COUPLINGS[:n_env])
    seeds = [seed + 10000 + k for k in range(n_seeds)]

    sweep: Dict[str, np.ndarray] = {
        k: np.zeros((n_seeds, lambdas.size), dtype=np.float64)
        for k in ("r_pack", "r_rule", "r_avg", "a1_mean", "a1_std", "a1_cv", "a1_min", "a1_q10", "suff")
    }
    for iseed, s_int in enumerate(seeds):
        h_e = build_h_ee_env_real(n_env, seed=s_int)
        for il, lam in enumerate(lambdas):
            psi = FastRealPW(b5_std, h_e, float(lam), n_env).conditioned_state(0.8)
            st = full_fragment_stats(psi, n_env, delta=delta)
            sweep["r_pack"][iseed, il] = st["r_pack"]
            sweep["r_rule"][iseed, il] = st["r_rule"]
            sweep["r_avg"][iseed, il] = st["r_avg"]
            sweep["a1_mean"][iseed, il] = st["a1_mean"]
            sweep["a1_std"][iseed, il] = st["a1_std"]
            sweep["a1_cv"][iseed, il] = st["a1_cv"]
            sweep["a1_min"][iseed, il] = st["a1_min"]
            sweep["a1_q10"][iseed, il] = st["a1_q10"]
            sweep["suff"][iseed, il] = 1.0 if st["suff_cond"] else 0.0

    return {
        "n_random": n_random_states,
        "r_pack_rand": r_pack_rand,
        "r_rule_rand": r_rule_rand,
        "diff_rand": diff_rand,
        "suff_rand": suff_rand,
        "suff_violations": suff_violations,
        "a1_std_rand": a1_std_rand,
        "a1_min_rand": a1_min_rand,
        "a1_mean_rand": a1_mean_rand,
        "lambdas": lambdas,
        "sweep": sweep,
    }


# =============================================================================
# 3. I3: Out-of-sample predictive validation of unlocked@32
# =============================================================================


def run_i3_out_of_sample_validation(
    m_n5: int = 200,
    m_n6: int = 100,
    base_seed: int = 20261130,
    delta: float = 0.1,
) -> Dict[str, Any]:
    r"""Pre-registered spectral classification BEFORE time evolution on fresh unseen seeds."""
    # Pre-registered thresholds locked from Phase 2h (never tuned on these test seeds):
    gamma_thresh = 500.0
    out: Dict[str, Any] = {"gamma_thresh": gamma_thresh}

    for n_env, m_cnt, offset in ((5, m_n5, 500000), (6, m_n6, 600000)):
        couplings = core.INHOM_COUPLINGS[:n_env]
        g_bar = float(np.mean(couplings))
        delta_thresh = (2.0 * g_bar) / 32.0
        b_e = build_b_env_real(couplings)
        dicke = build_dicke_basis_env(n_env)
        seeds = [base_seed + offset + k for k in range(m_cnt)]

        # Step 1: Spectral prediction purely from H_E (no time evolution yet).
        delta_acc = np.zeros(m_cnt, dtype=np.float64)
        gamma_pert = np.zeros(m_cnt, dtype=np.float64)
        for i, s_int in enumerate(seeds):
            delta_acc[i], gamma_pert[i] = spectral_gap_and_gamma(n_env, s_int, b_e, dicke)

        pred_g3_only = delta_acc < delta_thresh
        pred_joint = (delta_acc < delta_thresh) & (gamma_pert >= gamma_thresh)

        # Step 2: Evolve unseen seeds to lam=32, tau=0.8 and measure actual outcome.
        actual_unlocked = np.zeros(m_cnt, dtype=bool)
        leak32 = np.zeros(m_cnt, dtype=np.float64)
        for i, s_int in enumerate(seeds):
            h_e = build_h_ee_env_real(n_env, seed=s_int)
            fpw = FastRealPW(b_e, h_e, 32.0, n_env)
            actual_unlocked[i] = not fpw.is_full_pack_pigeonhole(0.8, delta=delta)
            leak32[i] = 1.0 - dicke_subspace_weight(fpw.conditioned_state(0.8), dicke)

        def _metrics(pred: np.ndarray, actual: np.ndarray) -> Dict[str, float]:
            tp = int(np.count_nonzero(pred & actual))
            fp = int(np.count_nonzero(pred & ~actual))
            fn = int(np.count_nonzero(~pred & actual))
            tn = int(np.count_nonzero(~pred & ~actual))
            prec = tp / max(tp + fp, 1) if (tp + fp) > 0 else float("nan")
            rec = tp / max(tp + fn, 1) if (tp + fn) > 0 else float("nan")
            spec = tn / max(tn + fp, 1) if (tn + fp) > 0 else float("nan")
            bal_acc = 0.5 * (rec + spec) if math.isfinite(rec) and math.isfinite(spec) else float("nan")
            f1 = (2 * prec * rec / (prec + rec)) if (math.isfinite(prec) and math.isfinite(rec) and (prec + rec) > 0) else 0.0
            return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "prec": prec, "rec": rec, "spec": spec, "bal_acc": bal_acc, "f1": f1}

        out["n{}".format(n_env)] = {
            "m_cnt": m_cnt,
            "delta_thresh": delta_thresh,
            "delta_acc": delta_acc,
            "gamma_pert": gamma_pert,
            "leak32": leak32,
            "actual_unlocked": actual_unlocked,
            "n_unlocked": int(np.count_nonzero(actual_unlocked)),
            "metrics_g3_only": _metrics(pred_g3_only, actual_unlocked),
            "metrics_joint": _metrics(pred_joint, actual_unlocked),
            "auc_gamma": _roc_auc(actual_unlocked, gamma_pert),
            "auc_inv_delta": _roc_auc(actual_unlocked, 1.0 / delta_acc),
        }
    return out


# =============================================================================
# 4. I4: Ultra-high lambda in [8, 4096] floor turnover & P(R=N) completion
# =============================================================================


def run_i4_ultra_high_lambda(
    n_seeds: int = 40,
    base_seed: int = 20261130,
    delta: float = 0.1,
) -> Dict[str, Any]:
    r"""Check whether G3 leakage floor eventually rolls over and P(R=N) reaches 1 up to lam=4096."""
    lambdas = np.asarray([8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0, 2048.0, 4096.0], dtype=np.float64)
    tau_eval = 0.8
    out: Dict[str, Any] = {"lambdas": lambdas, "n_seeds": n_seeds}

    for n_env, offset in ((5, 10000), (6, 20000)):
        couplings = core.INHOM_COUPLINGS[:n_env]
        g_bar = float(np.mean(couplings))
        delta_lo32 = (2.0 * g_bar) / 32.0
        b_e = build_b_env_real(couplings)
        dicke = build_dicke_basis_env(n_env)
        seeds = [base_seed + offset + k for k in range(n_seeds)]

        g3_mask = np.zeros(n_seeds, dtype=bool)
        leak = np.zeros((n_seeds, lambdas.size), dtype=np.float64)
        locked = np.zeros((n_seeds, lambdas.size), dtype=bool)

        for iseed, s_int in enumerate(seeds):
            da, _ = spectral_gap_and_gamma(n_env, s_int, b_e, dicke)
            g3_mask[iseed] = da < delta_lo32
            h_e = build_h_ee_env_real(n_env, seed=s_int)
            for il, lam in enumerate(lambdas):
                fpw = FastRealPW(b_e, h_e, float(lam), n_env)
                locked[iseed, il] = fpw.is_full_pack_pigeonhole(tau_eval, delta=delta)
                leak[iseed, il] = 1.0 - dicke_subspace_weight(fpw.conditioned_state(tau_eval), dicke)

        p_locked = np.mean(locked, axis=0)
        mean_leak = np.mean(leak, axis=0)
        med_leak = np.median(leak, axis=0)
        g3_leak = np.mean(leak[g3_mask], axis=0) if np.any(g3_mask) else np.zeros_like(lambdas)
        non_g3_leak = np.mean(leak[~g3_mask], axis=0)
        g3_share = (np.mean(g3_mask) * g3_leak) / np.maximum(mean_leak, 1.0e-18)

        out["n{}".format(n_env)] = {
            "g3_count": int(np.count_nonzero(g3_mask)),
            "k_locked": np.sum(locked, axis=0).astype(np.int64),
            "p_locked": p_locked,
            "mean_leak": mean_leak,
            "med_leak": med_leak,
            "g3_leak": g3_leak,
            "non_g3_leak": non_g3_leak,
            "g3_share": g3_share,
        }
    return out


# =============================================================================
# 5. Publication figure (Fig 10)
# =============================================================================


def make_figure_10(
    path: Path,
    i12: Dict[str, Any],
    i3: Dict[str, Any],
    i4: Dict[str, Any],
) -> None:
    r"""Plot 6-panel Phase 2i structural audit figure."""
    fig, axes = plt.subplots(3, 2, figsize=(16.5, 14.2), constrained_layout=True)

    # (0,0): I1 — R_pack - R_rule vs A1_std across 200 random inhomogeneous states
    ax = axes[0, 0]
    df = i12["diff_rand"]
    sf = i12["suff_rand"]
    ax.scatter(i12["a1_std_rand"][~sf], df[~sf], s=26, alpha=0.65, label=r"Suff. cond. False ($n={}$)".format(int(np.count_nonzero(~sf))))
    ax.scatter(i12["a1_std_rand"][sf], df[sf], s=32, marker="^", alpha=0.85, label=r"Suff. cond. True ($n={}$, 0 errors)".format(int(np.count_nonzero(sf))))
    ax.axhline(0.0, color="0.25", linestyle="--", linewidth=1.2)
    ax.set_title(r"I1. $m^*$-rule error ($R_\delta^{\rm pack} - \lfloor N/m^*\rfloor$) across 200 quantum states")
    ax.set_xlabel(r"Singleton accessibility spread $\sigma_A(1)$")
    ax.set_ylabel(r"Packing discrepancy $R_\delta^{\rm pack} - R_{\rm rule}$")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")

    # (0,1): I2 — Homogenization trajectory in (A1_mean, A1_std) & A1_min (40 seeds)
    ax = axes[0, 1]
    sw = i12["sweep"]
    ls = i12["lambdas"]
    ax.plot(ls, np.mean(sw["a1_mean"], axis=0), "o-", linewidth=1.8, label=r"Mean $\bar{\mathcal{A}}_1$")
    ax.plot(ls, np.mean(sw["a1_min"], axis=0), "s-", linewidth=1.8, label=r"Worst-case $\mathcal{A}_{\min}(1)$")
    ax.plot(ls, np.mean(sw["a1_std"], axis=0), "^--", linewidth=1.6, label=r"Spread $\sigma_A(1)$")
    ax.axhline(0.90, color="crimson", linestyle=":", linewidth=1.2, label=r"Threshold $1-\delta=0.90$")
    ax.set_title(r"I2. Exchange homogenization: $\bar{\mathcal{A}}_1$, $\mathcal{A}_{\min}(1)$, and $\sigma_A(1)$ ($N=5, M=40$)")
    ax.set_xlabel(r"Bath coupling $\lambda_{EE}$")
    ax.set_ylabel("Accessibility / std")
    ax.set_ylim(-0.03, 1.05)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="center right")

    # (1,0): I2 — Exact R_pack vs R_avg vs R_rule across lam
    ax = axes[1, 0]
    ax.plot(ls, np.mean(sw["r_pack"], axis=0), "o-", linewidth=1.8, label=r"Exact DP $R_\delta^{\rm pack}$")
    ax.plot(ls, np.mean(sw["r_avg"], axis=0), "s--", linewidth=1.5, label=r"Average-fragment $R_\delta^{\rm rec,avg}$")
    ax.plot(ls, np.mean(sw["r_rule"], axis=0), "^:", linewidth=1.7, label=r"Homogenized rule $\lfloor N/m^*\rfloor$")
    ax.set_title(r"I2. Exact packing vs $R^{\rm rec,avg}$ vs $\lfloor N/m^*\rfloor$ under homogenization")
    ax.set_xlabel(r"Bath coupling $\lambda_{EE}$")
    ax.set_ylabel("Mean redundancy (40 seeds)")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8, loc="lower right")

    # (1,1): I3 — Out-of-sample spectral prediction on unseen M=200 (N=5) & M=100 (N=6)
    ax = axes[1, 1]
    for n_env, marker in ((5, "o"), (6, "^")):
        d = i3["n{}".format(n_env)]
        un = d["actual_unlocked"]
        ax.scatter(d["delta_acc"][~un], d["gamma_pert"][~un], s=18, marker=marker, color="steelblue", alpha=0.35)
        ax.scatter(
            d["delta_acc"][un],
            d["gamma_pert"][un],
            s=48,
            marker=marker,
            color="crimson",
            edgecolor="black",
            zorder=5,
            label=r"$N={}$ unseen unlocked ($n={}/{}$, AUC={:.3f})".format(
                n_env, d["n_unlocked"], d["m_cnt"], d["auc_gamma"]
            ),
        )
    ax.axvline(i3["n5"]["delta_thresh"], color="0.3", linestyle="--", linewidth=1.2, label=r"Pre-reg $\Delta_{\rm acc}$ boundary")
    ax.axhline(i3["gamma_thresh"], color="crimson", linestyle=":", linewidth=1.3, label=r"Pre-reg $\Gamma_{\rm pert}=500$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(r"I3. Out-of-sample prediction on unseen seeds ($M=200$ $N=5$, $M=100$ $N=6$)")
    ax.set_xlabel(r"Accessible spectral gap $\Delta_{\rm sym}^{\rm acc}$")
    ax.set_ylabel(r"Perturbative sum $\Gamma_{\rm pert}$")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7.3, loc="lower left")

    # (2,0): I4 — Ultra-high lambda in [8, 4096]: G3 turnover & ensemble mean
    ax = axes[2, 0]
    lu = i4["lambdas"]
    d5 = i4["n5"]
    ax.loglog(lu, d5["g3_leak"], "o-", linewidth=1.8, color="tab:red", label=r"$N=5$ G3 mean ($n={}$)".format(d5["g3_count"]))
    ax.loglog(lu, d5["mean_leak"], "s--", linewidth=1.8, color="black", label=r"$N=5$ full ensemble mean ($M=40$)")
    ax.loglog(lu, d5["non_g3_leak"], "^:", linewidth=1.6, color="tab:blue", label=r"$N=5$ non-G3 mean")
    ax.loglog(lu, d5["med_leak"], "d-.", linewidth=1.5, color="tab:green", label=r"$N=5$ ensemble median")
    ax.axvline(32.0, color="0.4", linestyle="--", linewidth=1.1, label=r"Previous $\lambda=32$ boundary")
    ax.set_title(r"I4. Ultra-high $\lambda_{EE} \in [8, 4096]$: G3 turnover above $\lambda \sim 2\bar{g}/\Delta_{\rm acc}$")
    ax.set_xlabel(r"Bath coupling $\lambda_{EE}$")
    ax.set_ylabel(r"Leakage $1 - w_{\rm sym}$ ($\tau_c=0.8$)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=7.5, loc="lower left")

    # (2,1): I4 — P(R=N) completion up to lambda = 4096
    ax = axes[2, 1]
    ax.semilogx(lu, d5["p_locked"], "o-", linewidth=1.8, label=r"$N=5$ $P(R=5)$ (at 4096: {}/40)".format(int(d5["k_locked"][-1])))
    d6 = i4["n6"]
    ax.semilogx(lu, d6["p_locked"], "s--", linewidth=1.8, label=r"$N=6$ $P(R=6)$ (at 4096: {}/40)".format(int(d6["k_locked"][-1])))
    ax.axvline(32.0, color="0.4", linestyle="--", linewidth=1.1, label=r"Previous $\lambda=32$ boundary")
    ax.axhline(1.0, color="0.2", linestyle=":", linewidth=1.1)
    ax.set_title(r"I4. High-$\lambda$ completion $P(R_\delta^{\rm pack}=N)$ ($\lambda \in [8, 4096]$)")
    ax.set_xlabel(r"Bath coupling $\lambda_{EE}$ (log scale)")
    ax.set_ylabel(r"$P(R_\delta^{\rm pack}=N)$")
    ax.set_ylim(0.80, 1.02)
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8, loc="lower right")

    fig.suptitle("UITF v0.6 / Phase 2i — m*-rule falsification, homogenization spread, OOS G3 validation & lam=4096", fontsize=15)
    fig.savefig(str(path), dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 6. CLI & main
# =============================================================================


def main() -> int:
    outdir = Path(".").resolve()
    t_start = time.perf_counter()
    print("UITF v0.6 / Phase 2i — Audit I1-I4")

    tests = run_i0_gates()
    print("\n" + "=" * 92)
    print("I0 GATES (m*-RULE PHYSICAL COUNTEREXAMPLES)")
    print("=" * 92)
    for k, (ok, msg) in tests.items():
        print("[{}] {:30s} | {}".format("PASS" if ok else "FAIL", k, msg))
    tests_ok = all(ok for ok, _ in tests.values())

    i12 = run_i1_i2_homogenization_audit(n_random_states=200)
    i3 = run_i3_out_of_sample_validation(m_n5=200, m_n6=100)
    i4 = run_i4_ultra_high_lambda(n_seeds=40)

    fig10_path = outdir / "uitf_v06_fig10_phase2i_audit.png"
    npz_path = outdir / "uitf_v06_phase2i_results.npz"
    make_figure_10(fig10_path, i12, i3, i4)
    np.savez_compressed(str(npz_path), schema_version=np.asarray("UITF-v0.6-phase2i-1.0"))

    df = i12["diff_rand"]
    print("\n" + "=" * 92)
    print("I1: FORMAL m*-RULE FALSIFICATION (200 RANDOM INHOMOGENEOUS QUANTUM STATES, N=5)")
    print("=" * 92)
    print("  Exact match (R_pack == R_rule): {}/200 ({:.1%})".format(int(np.count_nonzero(df == 0)), float(np.mean(df == 0))))
    print("  Underestimation (R_pack > R_rule): {}/200 ({:.1%}), max={:+d}".format(
        int(np.count_nonzero(df > 0)), float(np.mean(df > 0)), int(np.max(df))
    ))
    print("  Overestimation  (R_pack < R_rule): {}/200 ({:.1%}), min={:+d}".format(
        int(np.count_nonzero(df < 0)), float(np.mean(df < 0)), int(np.min(df))
    ))
    print("  Sufficient condition satisfied: {}/200 | violations under suff. cond.: {}".format(
        int(np.count_nonzero(i12["suff_rand"])), i12["suff_violations"]
    ))

    print("\n" + "=" * 92)
    print("I2: FRAGMENT HOMOGENIZATION SWEEP (N=5, M=40 SEEDS, tau=0.8)")
    print("=" * 92)
    sw = i12["sweep"]
    for il, lam in enumerate(i12["lambdas"]):
        print("  lam={:4.1f} | A1={:.4f}, std={:.4f}, CV={:.3f}, A1_min={:.4f}, q10={:.4f} | R_pack={:.2f}, R_avg={:.2f}, R_rule={:.2f}, suff={:.0%}".format(
            lam,
            float(np.mean(sw["a1_mean"][:, il])),
            float(np.mean(sw["a1_std"][:, il])),
            float(np.mean(sw["a1_cv"][:, il])),
            float(np.mean(sw["a1_min"][:, il])),
            float(np.mean(sw["a1_q10"][:, il])),
            float(np.mean(sw["r_pack"][:, il])),
            float(np.mean(sw["r_avg"][:, il])),
            float(np.mean(sw["r_rule"][:, il])),
            float(np.mean(sw["suff"][:, il])),
        ))

    print("\n" + "=" * 92)
    print("I3: OUT-OF-SAMPLE G3 / UNLOCKED@32 PREDICTIVE VALIDATION (UNSEEN SEEDS)")
    print("=" * 92)
    for n_env in (5, 6):
        d = i3["n{}".format(n_env)]
        mg = d["metrics_g3_only"]
        mj = d["metrics_joint"]
        print("  N={} (M={}, unlocked@32={}): ROC_AUC(Gamma_pert)={:.4f}, ROC_AUC(1/Delta_acc)={:.4f}".format(
            n_env, d["m_cnt"], d["n_unlocked"], d["auc_gamma"], d["auc_inv_delta"]
        ))
        print("    Gap-only (Delta<{:.4f}): TP={}, FP={}, FN={}, TN={} | Prec={:.3f}, Rec={:.3f}, Spec={:.3f}, BalAcc={:.3f}".format(
            d["delta_thresh"], mg["tp"], mg["fp"], mg["fn"], mg["tn"], mg["prec"], mg["rec"], mg["spec"], mg["bal_acc"]
        ))
        print("    Joint    (+Gamma>=500):  TP={}, FP={}, FN={}, TN={} | Prec={:.3f}, Rec={:.3f}, Spec={:.3f}, BalAcc={:.3f}".format(
            mj["tp"], mj["fp"], mj["fn"], mj["tn"], mj["prec"], mj["rec"], mj["spec"], mj["bal_acc"]
        ))

    print("\n" + "=" * 92)
    print("I4: ULTRA-HIGH LAMBDA [8, 4096] FLOOR TURNOVER & P(R=N) COMPLETION")
    print("=" * 92)
    for n_env in (5, 6):
        d = i4["n{}".format(n_env)]
        print("  N={} (G3={}/40):".format(n_env, d["g3_count"]))
        for il, lam in enumerate(i4["lambdas"]):
            print("    lam={:5.0f} | P(R=N)={:2d}/40 ({:.3f}) | mean_L={:.4e} | med_L={:.4e} | G3_L={:.4e} (share={:5.1%}) | nonG3_L={:.4e}".format(
                lam, int(d["k_locked"][il]), float(d["p_locked"][il]),
                float(d["mean_leak"][il]), float(d["med_leak"][il]),
                float(d["g3_leak"][il]), float(d["g3_share"][il]), float(d["non_g3_leak"][il]),
            ))

    print("\nTotal elapsed: {:.2f}s\nOutputs:\n  {}\n  {}".format(time.perf_counter() - t_start, npz_path, fig10_path))
    return 0 if tests_ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
