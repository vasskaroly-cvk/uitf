from __future__ import annotations

import itertools
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import linalg, optimize


# =============================================================================
# 1. Exact Multi-Qubit Operators & Hamiltonians (Pure NumPy/SciPy, fast & exact)
# =============================================================================

_I2 = np.eye(2, dtype=np.complex128)
_SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
_SY = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
_SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)

# v0.6.1: 8th inhomogeneous coupling (0.93) added explicitly so N=8 matches Phase 2f-2h;
# build_h_broadcasting raises ValueError for n_env > len(INHOM_COUPLINGS) (no silent truncation).
INHOM_COUPLINGS: Tuple[float, ...] = (1.00, 0.83, 1.19, 0.67, 1.37, 0.74, 1.28, 0.93)


def _embed_1q(op: np.ndarray, target: int, n_total: int) -> np.ndarray:
    r"""Embed single-qubit operator `op` on qubit `target` in an `n_total`-qubit space."""
    mats = [_I2] * n_total
    mats[target] = op
    out = mats[0]
    for m in mats[1:]:
        out = np.kron(out, m)
    return out


def _embed_2q(op1: np.ndarray, q1: int, op2: np.ndarray, q2: int, n_total: int) -> np.ndarray:
    r"""Embed two-qubit tensor product op1(q1) x op2(q2) in an `n_total`-qubit space."""
    mats = [_I2] * n_total
    mats[q1] = op1
    mats[q2] = op2
    out = mats[0]
    for m in mats[1:]:
        out = np.kron(out, m)
    return out


def build_product_initial_state(
    n_env: int,
    psi_s: Optional[np.ndarray] = None,
) -> np.ndarray:
    r"""Build pure product state |psi_S> x |0>^{x n_env}. Default |psi_S> = |+>."""
    if n_env < 1:
        raise ValueError("n_env must be >= 1.")
    if psi_s is None:
        s_vec = np.array([1.0, 1.0], dtype=np.complex128) / math.sqrt(2.0)
    else:
        s_vec = np.asarray(psi_s, dtype=np.complex128)
        s_vec = s_vec / np.linalg.norm(s_vec)
    e0 = np.zeros(2 ** n_env, dtype=np.complex128)
    e0[0] = 1.0
    return np.kron(s_vec, e0)


def build_h_broadcasting(n_env: int, inhomogeneous: bool = True) -> np.ndarray:
    r"""Build pure dephasing spin-star Hamiltonian H_broad = sz^(S) x sum_k g_k sx^(E_k)."""
    if n_env < 1:
        raise ValueError("n_env must be >= 1.")
    if inhomogeneous and n_env > len(INHOM_COUPLINGS):
        raise ValueError(
            "inhomogeneous=True supports n_env <= {}; got {} (no silent truncation allowed).".format(
                len(INHOM_COUPLINGS), n_env
            )
        )
    n_tot = n_env + 1
    dim = 2 ** n_tot
    H = np.zeros((dim, dim), dtype=np.complex128)
    couplings = INHOM_COUPLINGS[:n_env] if inhomogeneous else (1.0,) * n_env
    for k, g_k in enumerate(couplings):
        H += g_k * _embed_2q(_SZ, 0, _SX, k + 1, n_tot)
    return H


def build_h_ee(n_env: int, seed: int = 101) -> np.ndarray:
    r"""Build random real-symmetric Heisenberg bath self-interaction H_EE on E_1..E_N only.
    Strictly commutes with all operators on S ([H_EE, O_S] = 0) and is time-reversal invariant.
    """
    if n_env < 1:
        raise ValueError("n_env must be >= 1.")
    rng = np.random.default_rng(seed)
    n_tot = n_env + 1
    dim = 2 ** n_tot
    H = np.zeros((dim, dim), dtype=np.complex128)
    scale = 1.0 / math.sqrt(max(n_env, 1))
    for i in range(1, n_tot):
        for j in range(i + 1, n_tot):
            J_ij = float(rng.normal(0.0, scale))
            H += J_ij * (
                _embed_2q(_SX, i, _SX, j, n_tot)
                + _embed_2q(_SY, i, _SY, j, n_tot)
                + _embed_2q(_SZ, i, _SZ, j, n_tot)
            )
    return H


def build_h_scrambling(n_env: int, seed: int = 42) -> np.ndarray:
    r"""Build chaotic real-symmetric all-to-all spin scrambling Hamiltonian on S + E."""
    if n_env < 1:
        raise ValueError("n_env must be >= 1.")
    rng = np.random.default_rng(seed)
    n_tot = n_env + 1
    dim = 2 ** n_tot
    H = np.zeros((dim, dim), dtype=np.complex128)
    scale = 1.0 / math.sqrt(n_tot)
    for i in range(n_tot):
        for j in range(i + 1, n_tot):
            J_ij = float(rng.normal(0.0, scale))
            H += J_ij * (
                _embed_2q(_SX, i, _SX, j, n_tot)
                + _embed_2q(_SY, i, _SY, j, n_tot)
                + _embed_2q(_SZ, i, _SZ, j, n_tot)
            )
    for i in range(n_tot):
        hx = float(rng.normal(0.0, 1.0))
        hz = float(rng.normal(0.0, 1.0))
        H += hx * _embed_1q(_SX, i, n_tot) + hz * _embed_1q(_SZ, i, n_tot)
    return H


# =============================================================================
# 2. Exact Entropies, Pointer-Basis chi_ptr, Projective chi_opt & Exact R_pack
# =============================================================================

def _entropy_from_probs(probs: np.ndarray) -> float:
    r"""Shannon/von Neumann entropy in bits from non-negative eigenvalues/probabilities."""
    p = probs[probs > 1.0e-15]
    if p.size == 0:
        return 0.0
    return float(-np.sum(p * np.log2(p)))


def pure_subsystem_entropy(psi_tensor: np.ndarray, keep_axes: Sequence[int]) -> float:
    r"""Exact von Neumann entropy S(rho_keep) [bits] of a pure multi-qubit state via SVD.
    Avoids forming dense rho = M M^dagger (faster, strictly positive, zero matmul warnings).
    """
    n_axes = psi_tensor.ndim
    keep = list(keep_axes)
    if len(keep) == 0 or len(keep) == n_axes:
        return 0.0
    keep_set = set(keep)
    rest = [a for a in range(n_axes) if a not in keep_set]
    perm = keep + rest
    mat = np.transpose(psi_tensor, perm).reshape(2 ** len(keep), 2 ** len(rest))
    s_vals = np.linalg.svd(mat, compute_uv=False)
    return _entropy_from_probs(s_vals * s_vals)


def system_rho_and_fidelity(
    psi_se: np.ndarray,
    n_env: int,
    psi_s_ref: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float, float]:
    r"""Return reduced density matrix rho_S (2x2), entropy S(rho_S) [bits], and fidelity F."""
    mat = psi_se.reshape(2, 2 ** n_env)
    r00 = float(np.vdot(mat[0], mat[0]).real)
    r11 = float(np.vdot(mat[1], mat[1]).real)
    r01 = complex(np.vdot(mat[1], mat[0]))
    rho_s = np.array([[r00, r01], [np.conj(r01), r11]], dtype=np.complex128)
    evals = np.linalg.eigvalsh(rho_s)
    s_s = _entropy_from_probs(evals)
    if psi_s_ref is None:
        ref = np.array([1.0, 1.0], dtype=np.complex128) / math.sqrt(2.0)
    else:
        ref = np.asarray(psi_s_ref, dtype=np.complex128)
        ref = ref / np.linalg.norm(ref)
    fid = float(np.real(np.vdot(ref, rho_s @ ref)))
    return rho_s, s_s, fid


def pointer_entropy_bits(
    psi_se: np.ndarray,
    n_env: int,
    theta: float = 0.0,
    phi: float = 0.0,
) -> float:
    r"""Shannon entropy H(Pi_S(theta, phi)(rho_S)) [bits] of the pointer-basis outcome distribution."""
    rho_s, _, _ = system_rho_and_fidelity(psi_se, n_env)
    if theta == 0.0 and phi == 0.0:
        probs = np.array([float(np.real(rho_s[0, 0])), float(np.real(rho_s[1, 1]))], dtype=np.float64)
    else:
        c = math.cos(0.5 * theta)
        s = math.sin(0.5 * theta)
        ep = complex(math.cos(phi), math.sin(phi))
        u0 = np.array([c, s * ep], dtype=np.complex128)
        u1 = np.array([-s, c * ep], dtype=np.complex128)
        probs = np.array(
            [float(np.real(np.vdot(u0, rho_s @ u0))), float(np.real(np.vdot(u1, rho_s @ u1)))],
            dtype=np.float64,
        )
    return _entropy_from_probs(probs)


def holevo_fixed_basis_pure(
    psi_tensor: np.ndarray,
    frag_env_indices: Sequence[int],
    theta: float = 0.0,
    phi: float = 0.0,
) -> float:
    r"""Exact Holevo information chi_{Pi_S(theta, phi)}(S : F_O) [bits] for a pure global state.
    theta=0, phi=0 corresponds to the canonical Z pointer basis Pi_S^ptr = {|0><0|, |1><1|}.
    frag_env_indices are 0-based environment indices in {0, ..., N-1}.
    """
    if len(frag_env_indices) == 0:
        return 0.0
    keep_full = [idx + 1 for idx in frag_env_indices]
    s_f = pure_subsystem_entropy(psi_tensor, keep_full)

    c = math.cos(0.5 * theta)
    s = math.sin(0.5 * theta)
    ep = complex(math.cos(phi), math.sin(phi))
    psi0 = psi_tensor[0]
    psi1 = psi_tensor[1]
    if theta == 0.0 and phi == 0.0:
        proj0 = psi0
        proj1 = psi1
    else:
        em = np.conj(ep)
        proj0 = c * psi0 + (s * em) * psi1
        proj1 = -s * psi0 + (c * em) * psi1

    p0 = float(np.vdot(proj0, proj0).real)
    p1 = float(np.vdot(proj1, proj1).real)
    s_cond = 0.0
    if p0 > 1.0e-15:
        s_cond += p0 * pure_subsystem_entropy(proj0 / math.sqrt(p0), frag_env_indices)
    if p1 > 1.0e-15:
        s_cond += p1 * pure_subsystem_entropy(proj1 / math.sqrt(p1), frag_env_indices)
    return max(0.0, s_f - s_cond)


def holevo_projective_opt_pure(
    psi_tensor: np.ndarray,
    frag_env_indices: Sequence[int],
    n_theta: int = 7,
    n_phi: int = 12,
) -> Tuple[float, Tuple[float, float]]:
    r"""Maximize chi_{Pi_S}(S : F_O) over rank-1 projective measurements Pi_S on S.
    Returns (chi_opt, (theta_star, phi_star)).
    """
    if len(frag_env_indices) == 0:
        return 0.0, (0.0, 0.0)

    best_chi = holevo_fixed_basis_pure(psi_tensor, frag_env_indices, 0.0, 0.0)
    best_ang = (0.0, 0.0)
    for th0, ph0 in ((0.5 * math.pi, 0.0), (0.5 * math.pi, 0.5 * math.pi)):
        val = holevo_fixed_basis_pure(psi_tensor, frag_env_indices, th0, ph0)
        if val > best_chi:
            best_chi = val
            best_ang = (th0, ph0)

    thetas = np.linspace(0.0, 0.5 * math.pi, n_theta)[1:]
    phis = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False)
    for th in thetas:
        for ph in phis:
            val = holevo_fixed_basis_pure(psi_tensor, frag_env_indices, float(th), float(ph))
            if val > best_chi:
                best_chi = val
                best_ang = (float(th), float(ph))

    def neg_chi(ang: np.ndarray) -> float:
        return -holevo_fixed_basis_pure(psi_tensor, frag_env_indices, float(ang[0]), float(ang[1]))

    res = optimize.minimize(
        neg_chi,
        x0=np.array(best_ang, dtype=np.float64),
        method="Nelder-Mead",
        options={"xatol": 1.0e-7, "fatol": 1.0e-11, "maxiter": 200},
    )
    chi_pol = float(-res.fun)
    if chi_pol > best_chi:
        best_chi = chi_pol
        best_ang = (float(res.x[0]), float(res.x[1]))
    return best_chi, best_ang


def exact_disjoint_packing_redundancy(
    n_env: int,
    a_rec_ptr_by_mask: Dict[int, float],
    delta: float = 0.1,
) -> int:
    r"""Exact combinatorial disjoint packing redundancy R_delta^pack via bitmask DP.

    Returns the maximum integer K in {0, ..., n_env} such that there exist K pairwise
    disjoint non-empty environment fragments F_1, ..., F_K satisfying
        A_{rec,ptr}(S | F_a) >= 1 - delta   for every a = 1, ..., K.
    """
    threshold = 1.0 - float(delta) - 1.0e-12
    valid_masks = [
        mask for mask in range(1, 1 << n_env)
        if a_rec_ptr_by_mask.get(mask, 0.0) >= threshold
    ]
    if not valid_masks:
        return 0

    valid_masks.sort(key=lambda m: bin(m).count("1"))
    minimal_valid: List[int] = []
    for m in valid_masks:
        if not any((prev & m) == prev for prev in minimal_valid):
            minimal_valid.append(m)

    n_states = 1 << n_env
    dp = np.zeros(n_states, dtype=np.int32)
    for full in range(1, n_states):
        best = 0
        for m in minimal_valid:
            if (m & full) == m:
                cand = 1 + int(dp[full ^ m])
                if cand > best:
                    best = cand
        dp[full] = best
    return int(dp[n_states - 1])


def analyze_slice_metrics(
    psi_se: np.ndarray,
    n_env: int,
    h_ptr: Optional[float] = None,
    delta: float = 0.1,
    psi_s_ref: Optional[np.ndarray] = None,
    compute_opt: bool = False,
) -> Dict[str, Any]:
    r"""Compute full v0.6 informational-arrow metrics on a single pure (S + E) slice:
        - S_S, F (fidelity), h_ptr (slice pointer entropy H(Pi_Z(rho_S)) when h_ptr is None)
        - A_ptr = chi_ptr / S_S, A_opt = chi_opt / S_S
        - A_rec_ptr = chi_ptr / h_ptr, A_rec_opt = chi_opt / h_ptr
        - Exact disjoint packing redundancy R_delta^pack (bitmask DP, using A_rec_ptr)
        - Average fragment redundancy R_delta^{rec,avg}
        - Coherence-record parameter Xi_buf = F / (1 + R_pack)
          (Note: in pure dephasing with Im(c)=0, F and Xi_buf are deterministic functions of S_S and R_pack.)
        - Local informational arrow potential J_arrow(m_O) = A_rec_ptr_avg(m_O) * max(0, R_pack - 1)/(N - 1)
    """
    psi_t = psi_se.reshape((2,) * (n_env + 1))
    _, s_s, fid = system_rho_and_fidelity(psi_se, n_env, psi_s_ref=psi_s_ref)
    h_ptr_val = pointer_entropy_bits(psi_se, n_env) if h_ptr is None else float(h_ptr)

    chi_ptr_mask: Dict[int, float] = {}
    a_rec_ptr_mask: Dict[int, float] = {}
    chi_ptr_by_m: List[List[float]] = [[] for _ in range(n_env + 1)]
    chi_opt_by_m: List[List[float]] = [[] for _ in range(n_env + 1)]

    for mask in range(1, 1 << n_env):
        frag = [k for k in range(n_env) if (mask >> k) & 1]
        m_size = len(frag)
        c_ptr = holevo_fixed_basis_pure(psi_t, frag, 0.0, 0.0)
        chi_ptr_mask[mask] = c_ptr
        a_rec_ptr_mask[mask] = c_ptr / h_ptr_val if h_ptr_val > 1.0e-12 else 0.0
        chi_ptr_by_m[m_size].append(c_ptr)
        if compute_opt:
            c_opt, _ = holevo_projective_opt_pure(psi_t, frag)
            chi_opt_by_m[m_size].append(c_opt)

    a_rec_ptr_avg = np.zeros(n_env + 1, dtype=np.float64)
    a_ptr_avg = np.zeros(n_env + 1, dtype=np.float64)
    a_rec_opt_avg = np.zeros(n_env + 1, dtype=np.float64)
    a_opt_avg = np.zeros(n_env + 1, dtype=np.float64)
    for m in range(1, n_env + 1):
        mean_ptr = float(np.mean(chi_ptr_by_m[m]))
        a_rec_ptr_avg[m] = mean_ptr / h_ptr_val if h_ptr_val > 1.0e-12 else 0.0
        a_ptr_avg[m] = mean_ptr / s_s if s_s > 1.0e-12 else 0.0
        if compute_opt:
            mean_opt = float(np.mean(chi_opt_by_m[m]))
            a_rec_opt_avg[m] = mean_opt / h_ptr_val if h_ptr_val > 1.0e-12 else 0.0
            a_opt_avg[m] = mean_opt / s_s if s_s > 1.0e-12 else 0.0

    r_pack = exact_disjoint_packing_redundancy(n_env, a_rec_ptr_mask, delta=delta)

    valid_m_ptr = [m for m in range(1, n_env + 1) if a_rec_ptr_avg[m] >= 1.0 - delta - 1.0e-12]
    r_rec_avg_ptr = float(n_env / min(valid_m_ptr)) if valid_m_ptr else 0.0

    valid_m_opt = [m for m in range(1, n_env + 1) if a_rec_opt_avg[m] >= 1.0 - delta - 1.0e-12] if compute_opt else []
    r_rec_avg_opt = float(n_env / min(valid_m_opt)) if valid_m_opt else 0.0

    xi_buf = float(fid / (1.0 + float(r_pack)))
    obj_factor = float(max(0, r_pack - 1)) / float(max(1, n_env - 1))
    j_arrow_by_m = a_rec_ptr_avg * obj_factor

    return {
        "S_S": s_s,
        "F": fid,
        "h_ptr": h_ptr_val,
        "a_ptr_avg": a_ptr_avg,
        "a_opt_avg": a_opt_avg,
        "a_rec_ptr_avg": a_rec_ptr_avg,
        "a_rec_opt_avg": a_rec_opt_avg,
        "r_pack": r_pack,
        "r_rec_avg_ptr": r_rec_avg_ptr,
        "r_rec_avg_opt": r_rec_avg_opt,
        "xi_buf": xi_buf,
        "obj_factor": obj_factor,
        "j_arrow_by_m": j_arrow_by_m,
        "j_arrow_m1": float(j_arrow_by_m[1]),
    }


# =============================================================================
# 3. Timeless Page-Wootters Clock Engine (Exact WDW + Finite Peres Clock)
# =============================================================================

class PageWoottersUniverse:
    r"""Timeless Page-Wootters quantum universe on H_C x H_S x H_E.

    Constructs a static global history state |Psi>> satisfying the Wheeler-DeWitt
    constraint (H_C x I_SE + I_C x H_SE) |Psi>> = 0 with zero external time parameter
    (d|Psi>>/dt_ext = 0) and zero global entropy (S_tot = 0). Relational dynamics
    emerges strictly by conditioning on internal clock POVM states |tau_c>_C.
    """

    def __init__(self, H_se: np.ndarray, psi_janus: np.ndarray) -> None:
        self.H_se = np.asarray(H_se, dtype=np.complex128)
        self.dim_se = self.H_se.shape[0]
        self.psi_janus = np.asarray(psi_janus, dtype=np.complex128)
        self.psi_janus = self.psi_janus / np.linalg.norm(self.psi_janus)

        evals, evecs = linalg.eigh(self.H_se)
        self.evals = evals.astype(np.float64)
        self.evecs = evecs.astype(np.complex128)
        self.c_alpha = self.evecs.conj().T @ self.psi_janus
        self.H_clock_diag = -self.evals
        self.last_peres_diagnostics: Dict[str, Any] = {}

    def wdw_constraint_residual(self) -> float:
        r"""Evaluate ||(H_C x I_SE + I_C x H_SE) |Psi>>||_2 in the tensor space."""
        res_sq = 0.0
        for a in range(self.dim_se):
            if abs(self.c_alpha[a]) < 1.0e-16:
                continue
            v_a = self.evecs[:, a]
            action = self.c_alpha[a] * (self.H_clock_diag[a] * v_a + self.H_se @ v_a)
            res_sq += float(np.vdot(action, action).real)
        return math.sqrt(res_sq)

    def conditioned_state(self, tau_c: float) -> np.ndarray:
        r"""Relational state |psi(tau_c)>_SE = <tau_c|_C |Psi>> / sqrt(p(tau_c))."""
        phases = np.exp(-1j * self.evals * float(tau_c))
        psi_out = self.evecs @ (self.c_alpha * phases)
        return psi_out / np.linalg.norm(psi_out)

    def finite_peres_clock_state(
        self,
        tau_c: float,
        d_clock: int,
        dt_clock: float,
        allow_clipping: bool = False,
        return_diagnostics: bool = False,
    ) -> Union[Tuple[np.ndarray, float], Tuple[np.ndarray, float, Dict[str, Any]]]:
        r"""Conditioned state from a finite-dimensional Salecker-Wigner-Peres discrete clock.

        Guards against silent spectral clipping (|E_alpha| > E_clock_max = pi*(d_C-1)/(d_C*dt_clock))
        and records occupied effective clock levels d_eff <= d_clock.
        """
        if d_clock < 3 or d_clock % 2 == 0:
            raise ValueError("Peres clock dimension d_clock must be an odd integer >= 3.")
        if dt_clock <= 0.0:
            raise ValueError("dt_clock must be > 0.")

        t_per = float(d_clock) * float(dt_clock)
        dE_clock = 2.0 * math.pi / t_per
        k_max = (d_clock - 1) // 2
        e_clock_max = float(k_max) * dE_clock

        occupied = np.abs(self.c_alpha) > 1.0e-12
        raw_idx = np.rint(-self.evals / dE_clock)
        max_abs_e = float(np.max(np.abs(self.evals[occupied]))) if np.any(occupied) else 0.0
        clipped = bool(np.any(np.abs(raw_idx[occupied]) > k_max))
        if clipped and not allow_clipping:
            raise ValueError(
                "Peres clock spectral clipping detected: max|E_alpha|={:.4f} > E_clock_max={:.4f} (d_C={}, dt={}).".format(
                    max_abs_e, e_clock_max, d_clock, dt_clock
                )
            )

        k_idx = np.clip(raw_idx, -k_max, k_max)
        e_clock_matched = k_idx * dE_clock
        d_eff = int(np.unique(k_idx[occupied]).size) if np.any(occupied) else 0
        wdw_res = math.sqrt(float(np.sum((np.abs(self.c_alpha) ** 2) * ((e_clock_matched + self.evals) ** 2))))
        phases = np.exp(1j * e_clock_matched * float(tau_c))
        psi_p = self.evecs @ (self.c_alpha * phases)
        psi_p = psi_p / np.linalg.norm(psi_p)

        diag: Dict[str, Any] = {
            "d_clock": int(d_clock),
            "d_eff": d_eff,
            "d_eff_ratio": float(d_eff) / float(d_clock),
            "clipped": clipped,
            "max_abs_E": max_abs_e,
            "E_clock_max": e_clock_max,
        }
        self.last_peres_diagnostics = diag
        if return_diagnostics:
            return psi_p, wdw_res, diag
        return psi_p, wdw_res


# =============================================================================
# 4. Full-Precision CPMG Magnus Residual Analyzer (P0 Reviewer Requirement)
# =============================================================================

def cpmg_magnus_residuals(
    n_env: int,
    lam: float,
    t_buf: float,
    n_pulses: int,
    seed_ee: int = 101,
) -> Dict[str, float]:
    r"""Compute unrounded 16-digit Magnus residuals for symmetric CPMG (even n_pulses)
    in an interacting bath H_0(lam) = H_broad^{inhom} + lam * H_EE:
        - eps_F:  fidelity error 1 - F(T_buf)
        - S_S:    reduced system entropy residual [bits]
        - eps_op: spectral operator-norm propagator error ||U_CPMG - I_S x exp(-i lam H_EE T_buf)||_2
    """
    if n_pulses % 2 != 0 or n_pulses < 2:
        raise ValueError("Symmetric CPMG requires even n_pulses >= 2.")
    H_broad = build_h_broadcasting(n_env, inhomogeneous=True)
    H_ee = build_h_ee(n_env, seed=seed_ee)
    H_0 = H_broad + float(lam) * H_ee
    P_x = _embed_1q(_SX, 0, n_env + 1)

    tau = float(t_buf) / float(n_pulses)
    U_half = linalg.expm(-1j * H_0 * (0.5 * tau))
    U_full = linalg.expm(-1j * H_0 * tau)
    U_2tau = U_half @ P_x @ U_full @ P_x @ U_half
    U_cpmg = np.linalg.matrix_power(U_2tau, n_pulses // 2)

    U_ideal = linalg.expm(-1j * (float(lam) * H_ee) * float(t_buf))
    eps_op = float(linalg.svdvals(U_cpmg - U_ideal)[0])

    psi0 = build_product_initial_state(n_env)
    psi_t = U_cpmg @ psi0
    _, s_s, fid = system_rho_and_fidelity(psi_t, n_env)
    return {
        "n_pulses": float(n_pulses),
        "tau": tau,
        "eps_F": max(0.0, 1.0 - fid),
        "S_S": s_s,
        "eps_op": eps_op,
    }


# =============================================================================
# 5. Built-In 6-Gate Verification Suite (4-Level Taxonomy: AZON / VERIF / MOD)
# =============================================================================

def run_verification_suite(verbose: bool = True) -> bool:
    r"""Execute all 6 mandatory v0.6.1 verification gates."""
    t0 = time.perf_counter()
    results: Dict[str, Tuple[bool, str, str]] = {}

    n_env = 5
    H_broad_inhom = build_h_broadcasting(n_env, inhomogeneous=True)
    H_ee = build_h_ee(n_env, seed=101)
    H_hyb = H_broad_inhom + 0.2 * H_ee
    psi0 = build_product_initial_state(n_env)

    # -------------------------------------------------------------------------
    # T1 [VERIF]: Eigensolver WDW Identity & Exact PW Time Evolution
    # -------------------------------------------------------------------------
    pw = PageWoottersUniverse(H_hyb, psi0)
    wdw_res = pw.wdw_constraint_residual()
    tau_chk = 1.35
    psi_pw = pw.conditioned_state(tau_chk)
    psi_expm = linalg.expm(-1j * H_hyb * tau_chk) @ psi0
    state_err = float(np.linalg.norm(psi_pw - psi_expm))
    pass_t1 = (wdw_res < 1.0e-13) and (state_err < 1.0e-13)
    results["T1_WDW_and_PW_evolution"] = (
        pass_t1,
        "VERIF",
        f"||C_WDW|Psi>>|| = {wdw_res:.2e}, ||psi_PW - psi_expm|| = {state_err:.2e}",
    )

    # -------------------------------------------------------------------------
    # T2 [AZON]: Janus Conjugation Symmetry for Real-Symmetric H
    # -------------------------------------------------------------------------
    m_pos = analyze_slice_metrics(pw.conditioned_state(+0.65), n_env)
    m_neg = analyze_slice_metrics(pw.conditioned_state(-0.65), n_env)
    d_S = abs(m_pos["S_S"] - m_neg["S_S"])
    d_F = abs(m_pos["F"] - m_neg["F"])
    d_J = abs(m_pos["j_arrow_m1"] - m_neg["j_arrow_m1"])
    d_Xi = abs(m_pos["xi_buf"] - m_neg["xi_buf"])
    d_R = abs(m_pos["r_pack"] - m_neg["r_pack"])
    janus_err = max(d_S, d_F, d_J, d_Xi)
    pass_t2 = (janus_err < 1.0e-13) and (d_R == 0) and (m_pos["r_pack"] >= 2)
    results["T2_Janus_arrow_symmetry"] = (
        pass_t2,
        "AZON",
        f"max|Delta(+-0.65)| = {janus_err:.2e}, R_pack = ({m_neg['r_pack']}, {m_pos['r_pack']}), J = {m_pos['j_arrow_m1']:.3f} (real-H psi(-t)=psi(t)*)",
    )

    # -------------------------------------------------------------------------
    # T3 [AZON/VERIF]: P0 Pointer chi_ptr <= chi_opt, Slice h_ptr & Exact R_pack
    # -------------------------------------------------------------------------
    H_hom = build_h_broadcasting(n_env, inhomogeneous=False)
    psi_ghz = linalg.expm(-1j * H_hom * (0.25 * math.pi)) @ psi0
    m_ghz = analyze_slice_metrics(psi_ghz, n_env, compute_opt=True)
    H_scr = build_h_scrambling(n_env, seed=42)
    psi_scr = linalg.expm(-1j * H_scr * 1.0) @ psi0
    m_scr = analyze_slice_metrics(psi_scr, n_env, compute_opt=True)
    synth_masks: Dict[int, float] = {}
    for mask in range(1, 1 << 5):
        pc = bin(mask).count("1")
        synth_masks[mask] = 0.95 if ((mask & 1) or pc >= 2) else 0.2
    r_pack_synth = exact_disjoint_packing_redundancy(5, synth_masks, delta=0.1)

    ptr_le_opt = bool(np.all(m_scr["a_rec_ptr_avg"] <= m_scr["a_rec_opt_avg"] + 1.0e-12))
    a_ptr_le_1 = bool(np.all(m_scr["a_ptr_avg"] <= 1.0 + 1.0e-12) and np.all(m_scr["a_rec_ptr_avg"] <= 1.0 + 1.0e-12))
    gap_scr = float(np.max(m_scr["a_rec_opt_avg"] - m_scr["a_rec_ptr_avg"]))
    pass_t3 = (
        (m_ghz["r_pack"] == 5)
        and (abs(m_ghz["j_arrow_m1"] - 1.0) < 1.0e-12)
        and (m_scr["h_ptr"] < 0.99)
        and (m_scr["r_pack"] <= 1)
        and (m_scr["j_arrow_m1"] == 0.0)
        and ptr_le_opt
        and a_ptr_le_1
        and (gap_scr > 0.01)
        and (r_pack_synth == 3)
    )
    results["T3_P0_chi_ptr_and_R_pack"] = (
        pass_t3,
        "AZON/VERIF",
        f"GHZ R={m_ghz['r_pack']}, Scr(t=1) h_ptr={m_scr['h_ptr']:.4f}, R={m_scr['r_pack']} (max(opt-ptr)={gap_scr:.3f}), synth={r_pack_synth}",
    )

    # -------------------------------------------------------------------------
    # T4 [AZON]: Sharpness of LIIH Horizon Bound (m_O = K-1 vs m_O = K)
    # -------------------------------------------------------------------------
    psi_plus_0 = build_product_initial_state(n_env, np.array([1.0, 1.0]) / math.sqrt(2.0))
    psi_minus_0 = build_product_initial_state(n_env, np.array([1.0, -1.0]) / math.sqrt(2.0))
    U_rec = linalg.expm(-1j * H_hom * (0.25 * math.pi))
    psi_p_rec = U_rec @ psi_plus_0
    psi_m_rec = U_rec @ psi_minus_0

    # Horizon m_O = 4 = K - 1 leaving E_5 outside: S + E_{1..4}
    mat_p_a = psi_p_rec.reshape(32, 2)
    mat_m_a = psi_m_rec.reshape(32, 2)
    td_m4_a = 0.5 * float(np.sum(linalg.svdvals(mat_p_a @ mat_p_a.conj().T - mat_m_a @ mat_m_a.conj().T)))

    # Horizon m_O = 4 = K - 1 leaving E_1 outside: S + E_{2..5}
    psi_p_t = psi_p_rec.reshape((2,) * 6).transpose(0, 2, 3, 4, 5, 1).reshape(32, 2)
    psi_m_t = psi_m_rec.reshape((2,) * 6).transpose(0, 2, 3, 4, 5, 1).reshape(32, 2)
    td_m4_b = 0.5 * float(np.sum(linalg.svdvals(psi_p_t @ psi_p_t.conj().T - psi_m_t @ psi_m_t.conj().T)))

    # Horizon m_O = 5 = K (all copies accessed): S + E_{1..5} pure states
    ov_full = abs(complex(np.vdot(psi_p_rec, psi_m_rec)))
    td_m5_full = math.sqrt(max(0.0, 1.0 - ov_full * ov_full))

    pass_t4 = (td_m4_a < 1.0e-14) and (td_m4_b < 1.0e-14) and (td_m5_full > 0.999999)
    results["T4_LIIH_horizon_sharpness"] = (
        pass_t4,
        "AZON",
        f"m_O=K-1 TD=({td_m4_a:.2e}, {td_m4_b:.2e}) vs m_O=K TD={td_m5_full:.6f}",
    )

    # -------------------------------------------------------------------------
    # T5 [VERIF]: Finite Peres Clock Convergence + Effective Level Count d_eff
    # -------------------------------------------------------------------------
    peres_errs = []
    peres_wdw = []
    peres_deff = []
    peres_clipped = False
    for d_c in (41, 161, 641):
        psi_p, w_res, diag = pw.finite_peres_clock_state(
            tau_c=1.0, d_clock=d_c, dt_clock=0.25, return_diagnostics=True
        )
        psi_ex = pw.conditioned_state(1.0)
        infid = max(0.0, 1.0 - abs(complex(np.vdot(psi_ex, psi_p))) ** 2)
        peres_errs.append(infid)
        peres_wdw.append(w_res)
        peres_deff.append(int(diag["d_eff"]))
        peres_clipped = peres_clipped or bool(diag["clipped"])
    pass_t5 = (not peres_clipped) and (peres_errs[0] > peres_errs[1] > peres_errs[2]) and (peres_errs[2] < 1.0e-3)
    results["T5_finite_Peres_clock_conv"] = (
        pass_t5,
        "VERIF",
        f"infid(d_C=41,161,641)=({peres_errs[0]:.2e},{peres_errs[1]:.2e},{peres_errs[2]:.2e}), d_eff={tuple(peres_deff)}, wdw(641)={peres_wdw[2]:.2e}",
    )

    # -------------------------------------------------------------------------
    # T6 [VERIF/MOD]: 16-Digit Unrounded CPMG Magnus Residuals & tau^2 / tau^4 Scaling
    # -------------------------------------------------------------------------
    m16 = cpmg_magnus_residuals(n_env, lam=0.2, t_buf=2.0, n_pulses=16)
    m32 = cpmg_magnus_residuals(n_env, lam=0.2, t_buf=2.0, n_pulses=32)
    ratio_op = m16["eps_op"] / max(m32["eps_op"], 1.0e-30)
    ratio_F = m16["eps_F"] / max(m32["eps_F"], 1.0e-30)
    pass_t6 = (
        (0.0 < m16["eps_F"] < 5.0e-5)
        and (3.5 < ratio_op < 4.5)
        and (13.0 < ratio_F < 19.0)
    )
    results["T6_CPMG_16digit_Magnus"] = (
        pass_t6,
        "VERIF/MOD",
        f"Np=16: eps_F={m16['eps_F']:.2e}, S_S={m16['S_S']:.2e}, eps_op={m16['eps_op']:.2e} | Np16->32: op={ratio_op:.4f}x, F={ratio_F:.4f}x",
    )

    elapsed = time.perf_counter() - t0
    n_pass = sum(1 for ok, _, _ in results.values() if ok)
    n_tot = len(results)
    if verbose:
        print("=" * 96)
        print("UITF v0.6.1 CORE VERIFICATION SUITE (Timeless PW, P0 chi_ptr/R_pack, LIIH Sharpness, Magnus)")
        print("=" * 96)
        for name, (ok, cat, msg) in results.items():
            tag = "PASS" if ok else "FAIL"
            print(f"[{tag} | {cat:10s}] {name:27s} | {msg}")
        print("-" * 96)
        print(f"SUMMARY: {n_pass}/{n_tot} PASSED  (runtime: {elapsed:.2f} s)")
        print("=" * 96)

    return n_pass == n_tot


if __name__ == "__main__":
    ok = run_verification_suite(verbose=True)
    raise SystemExit(0 if ok else 1)
