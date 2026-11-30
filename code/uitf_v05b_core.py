from __future__ import annotations

import math
from typing import Dict, Optional, Tuple, Union

import numpy as np
from scipy import linalg, optimize, special

# Optional QuTiP 5.x cross-verification (available on local UITF workstations)
try:
    import qutip as qt
    HAS_QUTIP: bool = True
except ImportError:
    qt = None
    HAS_QUTIP = False

# =============================================================================
# Physical Constants (SI 2019 Exact Definitions)
# =============================================================================
H_PLANCK: float = 6.626_070_15e-34       # Planck constant [J s]
HBAR: float = H_PLANCK / (2.0 * math.pi) # Reduced Planck constant [J s]
K_BOLTZ: float = 1.380_649e-23           # Boltzmann constant [J / K]
C_LIGHT: float = 2.997_924_58e8          # Speed of light [m / s]
LN2: float = math.log(2.0)

# Precomputed Quadrature Nodes for Exact Phase-Invariant Direct Detection
_GL_NODES, _GL_WEIGHTS = np.polynomial.laguerre.laggauss(48)
_LEG_NODES, _LEG_WEIGHTS = np.polynomial.legendre.leggauss(160)


# =============================================================================
# 1. Bosonic Thermal Entropy & Quantum/Classical Channel Capacities (Level 1)
# =============================================================================

def planck_nb(freq_hz: Union[np.ndarray, float], temp_k: float) -> Union[np.ndarray, float]:
    r"""Exact Bose-Einstein thermal photon occupation N_B(f, T) = 1 / (exp(h f / k_B T) - 1)."""
    if temp_k <= 0.0:
        arr = np.asarray(freq_hz, dtype=np.float64)
        return 0.0 if arr.ndim == 0 else np.zeros_like(arr)
    arr = np.asarray(freq_hz, dtype=np.float64)
    scalar = arr.ndim == 0
    arr = np.atleast_1d(arr)
    x = (H_PLANCK * arr) / (K_BOLTZ * float(temp_k))
    out = np.zeros_like(arr, dtype=np.float64)
    m_mid = (x > 0.0) & (x < 700.0)
    out[m_mid] = 1.0 / np.expm1(x[m_mid])
    return float(out[0]) if scalar else out


def bosonic_entropy_bits(x: Union[np.ndarray, float]) -> Union[np.ndarray, float]:
    r"""Numerically stable bosonic von Neumann entropy g(x) = (x+1)log2(x+1) - x log2(x) [bits]."""
    arr = np.asarray(x, dtype=np.float64)
    scalar = arr.ndim == 0
    arr = np.atleast_1d(arr)
    out = np.zeros_like(arr, dtype=np.float64)
    m_small = (arr > 0.0) & (arr < 1.0)
    if np.any(m_small):
        xs = arr[m_small]
        out[m_small] = (xs + 1.0) * np.log1p(xs) / LN2 - xs * np.log2(xs)
    m_big = arr >= 1.0
    if np.any(m_big):
        xb = arr[m_big]
        out[m_big] = np.log2(xb + 1.0) + xb * np.log1p(1.0 / xb) / LN2
    return float(out[0]) if scalar else out


def capacity_holevo(
    n_bar: Union[np.ndarray, float],
    eta: Union[np.ndarray, float],
    n_b: Union[np.ndarray, float],
) -> Union[np.ndarray, float]:
    r"""Exact classical capacity C_Holevo [bits/mode] of the phase-insensitive thermal bosonic
    channel E_{eta, N_B} (Giovannetti, Garcia-Patron, Cerf & Holevo 2014, Nat. Photonics 8, 796):
        C_Holevo = g(eta * n_bar + (1 - eta) * N_B) - g((1 - eta) * N_B).
    """
    n_e = (1.0 - np.asarray(eta, dtype=np.float64)) * np.asarray(n_b, dtype=np.float64)
    n_out = np.asarray(eta, dtype=np.float64) * np.asarray(n_bar, dtype=np.float64) + n_e
    res = bosonic_entropy_bits(n_out) - bosonic_entropy_bits(n_e)
    return float(res) if np.ndim(res) == 0 else np.maximum(0.0, res)


def capacity_homodyne(
    n_bar: Union[np.ndarray, float],
    eta: Union[np.ndarray, float],
    n_b: Union[np.ndarray, float],
    sigma_phi: float = 0.0,
) -> Union[np.ndarray, float]:
    r"""Coherent homodyne (single-quadrature) GMI achievable rate [bits/mode] under phase diffusion.
    For real 1-quadrature modulation with phi ~ N(0, sigma_phi^2), E[cos(phi)] = exp(-sigma_phi^2/2)
    and 2*Var(cos(phi)) = 1 + exp(-2*sigma_phi^2) - 2*exp(-sigma_phi^2) = (1 - exp(-sigma_phi^2))^2.
    """
    eta_a = np.asarray(eta, dtype=np.float64)
    nb_a = np.asarray(n_b, dtype=np.float64)
    n_a = np.asarray(n_bar, dtype=np.float64)
    n_e = (1.0 - eta_a) * nb_a
    c_phi = math.exp(-(float(sigma_phi) ** 2))
    sig = c_phi * 2.0 * eta_a * n_a
    noise = ((1.0 - c_phi) ** 2) * eta_a * n_a + 0.5 + n_e
    res = 0.5 * np.log2(1.0 + np.maximum(0.0, sig) / np.maximum(noise, 1.0e-30))
    return float(res) if np.ndim(res) == 0 else res


def capacity_heterodyne(
    n_bar: Union[np.ndarray, float],
    eta: Union[np.ndarray, float],
    n_b: Union[np.ndarray, float],
    sigma_phi: float = 0.0,
) -> Union[np.ndarray, float]:
    r"""Coherent heterodyne (dual-quadrature I/Q) LMMSE achievable rate [bits/mode] under phase
    diffusion phi ~ N(0, sigma_phi^2):
        R_het = log2(1 + exp(-sigma_phi^2) * eta * n_bar / ((1 - exp(-sigma_phi^2))*eta*n_bar + 1 + (1-eta)*N_B)).
    Reduces to exact C_het = log2(1 + eta*n_bar / (1 + (1-eta)*N_B)) at sigma_phi = 0.
    """
    eta_a = np.asarray(eta, dtype=np.float64)
    nb_a = np.asarray(n_b, dtype=np.float64)
    n_a = np.asarray(n_bar, dtype=np.float64)
    n_e = (1.0 - eta_a) * nb_a
    c_phi = math.exp(-(float(sigma_phi) ** 2))
    sig = c_phi * eta_a * n_a
    noise = (1.0 - c_phi) * eta_a * n_a + 1.0 + n_e
    res = np.log2(1.0 + np.maximum(0.0, sig) / np.maximum(noise, 1.0e-30))
    return float(res) if np.ndim(res) == 0 else res


# =============================================================================
# 2. Phase-Invariant Direct Detection (Exact Glauber-Lachs Laguerre Channel)
# =============================================================================

def displaced_thermal_pmf(x: float, n_e: float, k_max: int) -> np.ndarray:
    r"""Exact Glauber-Lachs photon-number PMF P(k | x, n_e) for a displaced thermal state
    (coherent intensity x = eta*|alpha|^2 + output thermal background n_e = (1-eta)*N_B),
    evaluated via overflow-free log-ratio Laguerre recurrence.
    """
    if n_e <= 1.0e-15:
        ks = np.arange(k_max + 1, dtype=np.float64)
        if x <= 0.0:
            p = np.zeros(k_max + 1, dtype=np.float64)
            p[0] = 1.0
            return p
        return np.exp(-x + ks * math.log(x) - special.gammaln(ks + 1.0))

    p_ratio = n_e / (1.0 + n_e)
    inv_1pne = 1.0 / (1.0 + n_e)
    lam = x / (n_e * (1.0 + n_e))

    log_p = np.empty(k_max + 1, dtype=np.float64)
    log_p[0] = -x * inv_1pne - math.log(1.0 + n_e)
    if k_max == 0:
        return np.exp(log_p)

    r_prev = p_ratio * (1.0 + lam)
    log_p[1] = log_p[0] + math.log(r_prev)
    for k in range(2, k_max + 1):
        r_curr = (p_ratio * (2 * k - 1 + lam) - (p_ratio ** 2) * (k - 1) / r_prev) / k
        r_curr = max(r_curr, 1.0e-300)
        log_p[k] = log_p[k - 1] + math.log(r_curr)
        r_prev = r_curr
    return np.exp(log_p)


def conditional_entropy_dd_rice(x: float, n_e: float) -> float:
    r"""High-count continuous entropy H(K | x, n_e) [bits] via quantum-corrected
    noncentral chi-square (2 dof) density with n_eff = n_e + 0.5 and scaled Bessel i0e.
    Matches exact discrete Glauber-Lachs entropy to < 1e-7 bits for k_max > 2500.
    """
    n_eff = n_e + 0.5
    mean_y = x + n_eff
    std_y = math.sqrt(x * (1.0 + 2.0 * n_e) + n_e * (1.0 + n_e))
    r_sig = math.sqrt(x)
    r_lo = max(0.0, r_sig - 9.0 * math.sqrt(n_eff))
    r_hi = math.sqrt(mean_y + 11.0 * std_y)

    r = 0.5 * (r_hi - r_lo) * _LEG_NODES + 0.5 * (r_hi + r_lo)
    w = 0.5 * (r_hi - r_lo) * _LEG_WEIGHTS
    arg = (2.0 * r_sig * r) / n_eff
    log_p = -math.log(n_eff) - ((r - r_sig) ** 2) / n_eff + np.log(np.maximum(special.i0e(arg), 1.0e-300))
    p = np.exp(log_p)
    return float(-np.sum(w * (2.0 * r) * p * (log_p / LN2)))


def conditional_entropy_dd(x: float, n_e: float) -> float:
    r"""Exact photon-counting conditional entropy H(K | X=x, n_e) [bits], completely invariant
    under arbitrary phase diffusion sigma_phi because [n_hat, exp(i phi n_hat)] = 0.
    """
    if x <= 0.0 and n_e <= 0.0:
        return 0.0
    if x <= 0.0:
        return float(bosonic_entropy_bits(n_e))
    mean_k = x + n_e
    var_k = x * (1.0 + 2.0 * n_e) + n_e * (1.0 + n_e)
    k_max = int(mean_k + 14.0 * math.sqrt(var_k + 1.0) + 35.0 * n_e + 60)
    if k_max > 2500:
        return conditional_entropy_dd_rice(x, n_e)
    pmf = displaced_thermal_pmf(x, n_e, k_max)
    pmf_nz = pmf[pmf > 1.0e-300]
    return float(-np.sum(pmf_nz * np.log2(pmf_nz)))


def mutual_info_direct_detection(n_bar: float, eta: float, n_b: float) -> float:
    r"""Exact phase-invariant mutual information I_DD(X; K) [bits/mode] for classical exponential
    coherent-intensity modulation X ~ Exp(mean = eta*n_bar) with photon counting:
        I_DD = g(eta*n_bar + n_e) - E_X[H(K | X, n_e)].
    Strictly invariant to sigma_phi and strictly bounded by C_Holevo.
    """
    sig = float(eta * n_bar)
    n_e = float((1.0 - eta) * n_b)
    if sig <= 0.0:
        return 0.0
    h_out = float(bosonic_entropy_bits(sig + n_e))
    h_cond = 0.0
    for u, w in zip(_GL_NODES, _GL_WEIGHTS):
        h_cond += float(w) * conditional_entropy_dd(sig * float(u), n_e)
    return max(0.0, h_out - h_cond)


# =============================================================================
# 3. Polychromatic KKT Energy Allocation (Exact Effective Planck Envelope)
# =============================================================================

def optimize_polychromatic_holevo(
    freqs_hz: np.ndarray,
    etas: np.ndarray,
    temp_k: float,
    total_energy_j: float,
) -> Dict[str, np.ndarray]:
    r"""Solve exact KKT energy allocation across M polychromatic optical modes maximizing
    sum_m C_Holevo(n_m; eta_m, N_B(f_m, T)) subject to sum_m (h * f_m * n_m) = E_tot.

    For uniform eta_m = eta, the exact solution is a shifted effective Planck thermal envelope:
        n_m* = (1 / eta) * max(0, N_B(f_m, T_eff) - (1 - eta) * N_B(f_m, T_env)).
    """
    f = np.asarray(freqs_hz, dtype=np.float64)
    eta = np.asarray(etas, dtype=np.float64)
    n_b = np.asarray(planck_nb(f, temp_k), dtype=np.float64)
    n_e = (1.0 - eta) * n_b
    hf = H_PLANCK * f

    if total_energy_j <= 0.0:
        z = np.zeros_like(f)
        return {
            "n_bar_opt": z,
            "energy_opt_j": z,
            "cap_modes_bits": z,
            "total_cap_bits": np.array(0.0),
            "mu_kkt": np.array(np.inf),
            "t_eff_k": np.array(temp_k),
        }

    def alloc_from_log_mu(log_mu: float) -> np.ndarray:
        mu = math.exp(log_mu)
        arg = (mu * hf * LN2) / eta
        n_out = np.zeros_like(f)
        m_valid = (arg > 0.0) & (arg < 700.0)
        n_out[m_valid] = 1.0 / np.expm1(arg[m_valid])
        return np.maximum(0.0, (n_out - n_e) / eta)

    def energy_residual(log_mu: float) -> float:
        return float(np.sum(hf * alloc_from_log_mu(log_mu))) - float(total_energy_j)

    slopes_0 = np.where(
        n_e > 1.0e-300,
        (eta / (hf * LN2)) * np.log1p(1.0 / np.maximum(n_e, 1.0e-300)),
        1.0e30,
    )
    log_mu_hi = math.log(float(np.max(slopes_0)) * 1.01 + 1.0)
    while energy_residual(log_mu_hi) > 0.0:
        log_mu_hi += 2.0

    log_mu_lo = log_mu_hi - 5.0
    while energy_residual(log_mu_lo) < 0.0:
        log_mu_lo -= 5.0

    log_mu_star = float(optimize.brentq(energy_residual, log_mu_lo, log_mu_hi, xtol=1.0e-14, rtol=1.0e-14))
    mu_star = math.exp(log_mu_star)
    n_opt = alloc_from_log_mu(log_mu_star)
    c_modes = np.asarray(capacity_holevo(n_opt, eta, n_b), dtype=np.float64)
    eta_mean = float(np.mean(eta))
    t_eff = eta_mean / (mu_star * K_BOLTZ * LN2)

    return {
        "n_bar_opt": n_opt,
        "energy_opt_j": hf * n_opt,
        "cap_modes_bits": c_modes,
        "total_cap_bits": np.array(float(np.sum(c_modes))),
        "mu_kkt": np.array(mu_star),
        "t_eff_k": np.array(t_eff),
    }


def optimize_polychromatic_heterodyne(
    freqs_hz: np.ndarray,
    etas: np.ndarray,
    temp_k: float,
    total_energy_j: float,
) -> Dict[str, np.ndarray]:
    r"""Exact classical water-filling energy allocation maximizing sum_m C_het(n_m; sigma_phi=0)
    subject to sum_m (h * f_m * n_m) = E_tot.
    """
    f = np.asarray(freqs_hz, dtype=np.float64)
    eta = np.asarray(etas, dtype=np.float64)
    n_b = np.asarray(planck_nb(f, temp_k), dtype=np.float64)
    noise_floor = (1.0 + (1.0 - eta) * n_b) / eta
    hf = H_PLANCK * f

    if total_energy_j <= 0.0:
        z = np.zeros_like(f)
        return {"n_bar_opt": z, "energy_opt_j": z, "cap_modes_bits": z, "total_cap_bits": np.array(0.0)}

    def alloc_from_log_mu(log_mu: float) -> np.ndarray:
        mu = math.exp(log_mu)
        return np.maximum(0.0, 1.0 / (mu * hf * LN2) - noise_floor)

    def energy_residual(log_mu: float) -> float:
        return float(np.sum(hf * alloc_from_log_mu(log_mu))) - float(total_energy_j)

    max_mu = float(np.max(1.0 / (hf * LN2 * noise_floor)))
    log_mu_hi = math.log(max_mu * 1.01)
    log_mu_lo = log_mu_hi - 5.0
    while energy_residual(log_mu_lo) < 0.0:
        log_mu_lo -= 5.0

    log_mu_star = float(optimize.brentq(energy_residual, log_mu_lo, log_mu_hi, xtol=1.0e-14, rtol=1.0e-14))
    n_opt = alloc_from_log_mu(log_mu_star)
    c_modes = np.asarray(capacity_heterodyne(n_opt, eta, n_b, 0.0), dtype=np.float64)
    return {
        "n_bar_opt": n_opt,
        "energy_opt_j": hf * n_opt,
        "cap_modes_bits": c_modes,
        "total_cap_bits": np.array(float(np.sum(c_modes))),
    }


# =============================================================================
# 4. Exact Gaussian Semantic Rate-Distortion Wall (Level 1 Bound for Level 3)
# =============================================================================

def gaussian_rd_bound(cap_bits: float, eigvals: np.ndarray) -> Dict[str, float]:
    r"""Exact active-set inverse water-filling for a d-dimensional Gaussian semantic source
    z ~ N(0, Sigma_z) with eigenvalues `eigvals` over a channel of capacity `cap_bits` [bits].

    Returns minimum achievable MSE D_min, maximum semantic fidelity F_max = 1 - D_min/Tr(Sigma_z),
    water-level theta, and number of active semantic dimensions k_active.
    """
    lam = np.asarray(eigvals, dtype=np.float64)
    lam = np.sort(lam[lam > 0.0])[::-1]
    total_var = float(np.sum(lam))
    C = float(cap_bits)
    if C <= 0.0:
        return {"d_min": total_var, "f_max": 0.0, "theta": float(lam[0]), "k_active": 0}

    log2_lam = np.log2(lam)
    d = len(lam)
    theta = 0.0
    k_active = d
    for k in range(1, d + 1):
        log2_th = (float(np.sum(log2_lam[:k])) - 2.0 * C) / k
        th_k = 2.0 ** log2_th
        upper_ok = th_k <= lam[k - 1] * (1.0 + 1.0e-12)
        lower_ok = (k == d) or (th_k >= lam[k] * (1.0 - 1.0e-12))
        if upper_ok and lower_ok:
            theta = th_k
            k_active = k
            break

    d_min = float(np.sum(np.minimum(lam, theta)))
    f_max = 1.0 - d_min / total_var
    return {"d_min": d_min, "f_max": f_max, "theta": theta, "k_active": k_active}


def block_rotation_matrix(dim: int, angle_rad: float) -> np.ndarray:
    r"""Orthogonal block-diagonal SO(dim) rotation matrix rotating each adjacent pair by `angle_rad`.
    Models uncalibrated semantic ontology / codebook misalignment between observer O_A and O_B.
    """
    R = np.eye(dim, dtype=np.float64)
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    for j in range(0, dim - 1, 2):
        R[j, j] = c
        R[j, j + 1] = -s
        R[j + 1, j] = s
        R[j + 1, j + 1] = c
    return R


# =============================================================================
# 5. Quantum No-Communication Guard (Exact Fock TMSV + Optional QuTiP 5.x Check)
# =============================================================================

def _bosonic_annihilation(dim: int) -> np.ndarray:
    a = np.zeros((dim, dim), dtype=np.complex128)
    for n in range(1, dim):
        a[n - 1, n] = math.sqrt(n)
    return a


def _vn_entropy_bits_dense(rho: np.ndarray) -> float:
    evals = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
    evals = evals[evals > 1.0e-15]
    return float(-np.sum(evals * np.log2(evals)))


def verify_no_communication_guard(r_squeeze: float = 0.8, n_cut: int = 16) -> Dict[str, float]:
    r"""Prove numerically to machine precision that encoding semantic vectors z in R^3 via local
    unitaries U_A(z) or local measurements on half of an entangled TMSV state |psi_r>_{AB}
    transmits strictly ZERO information to O_B without a physical photonic/classical carrier.
    """
    t = math.tanh(r_squeeze)
    coeffs = np.array([t ** n for n in range(n_cut)], dtype=np.complex128)
    coeffs /= np.linalg.norm(coeffs)

    M0 = np.diag(coeffs)
    rho_B_0 = M0.T @ M0.conj()
    S_ent = _vn_entropy_bits_dense(rho_B_0)

    a = _bosonic_annihilation(n_cut)
    n_op = a.conj().T @ a
    q_op = (a + a.conj().T) / math.sqrt(2.0)
    p_op = (a - a.conj().T) / (1j * math.sqrt(2.0))

    rng = np.random.default_rng(2026)
    z_list = rng.normal(0.0, 1.2, size=(6, 3))
    rho_B_list = []
    max_td_unitary = 0.0
    max_qutip_diff = 0.0

    # Independent QuTiP 5.3.1 verification when installed
    if HAS_QUTIP:
        psi_qt = coeffs[0] * qt.tensor(qt.basis(n_cut, 0), qt.basis(n_cut, 0))
        for n in range(1, n_cut):
            psi_qt = psi_qt + coeffs[n] * qt.tensor(qt.basis(n_cut, n), qt.basis(n_cut, n))
        a_qt = qt.destroy(n_cut)
        n_qt = a_qt.dag() * a_qt
        q_qt = (a_qt + a_qt.dag()) / math.sqrt(2.0)
        p_qt = (a_qt - a_qt.dag()) / (1j * math.sqrt(2.0))
        I_qt = qt.qeye(n_cut)

    for idx, z in enumerate(z_list):
        H_A = z[0] * n_op + z[1] * q_op + z[2] * p_op
        U_A = linalg.expm(-1j * H_A)
        M_z = U_A @ M0
        rho_B_z = M_z.T @ M_z.conj()
        rho_B_list.append(rho_B_z)
        td = 0.5 * float(np.sum(linalg.svdvals(rho_B_z - rho_B_0)))
        max_td_unitary = max(max_td_unitary, td)

        if HAS_QUTIP and idx < 2:
            H_qt = z[0] * n_qt + z[1] * q_qt + z[2] * p_qt
            U_qt = (-1j * H_qt).expm()
            psi_z_qt = qt.tensor(U_qt, I_qt) * psi_qt
            rho_B_qt = psi_z_qt.ptrace(1).full()
            max_qutip_diff = max(max_qutip_diff, 0.5 * float(np.sum(linalg.svdvals(rho_B_qt - rho_B_z))))

    rho_B_avg = sum(rho_B_list) / len(rho_B_list)
    chi_no_comm = max(
        0.0,
        _vn_entropy_bits_dense(rho_B_avg) - float(np.mean([_vn_entropy_bits_dense(r) for r in rho_B_list])),
    )

    # Uncommunicated local projective measurement on A in rotated basis
    V_A = linalg.expm(-1j * (0.7 * q_op - 0.5 * p_op))
    M_rot = V_A @ M0
    rho_B_meas = np.zeros((n_cut, n_cut), dtype=np.complex128)
    for k in range(n_cut):
        ket_b = M_rot[k, :]
        rho_B_meas += np.outer(ket_b, ket_b.conj())
    td_meas = 0.5 * float(np.sum(linalg.svdvals(rho_B_meas - rho_B_0)))

    return {
        "S_ent_bits": S_ent,
        "max_td_unitary": max_td_unitary,
        "chi_no_comm_bits": chi_no_comm,
        "td_measurement": td_meas,
        "qutip_verified": float(HAS_QUTIP),
        "max_qutip_diff": max_qutip_diff,
    }


# =============================================================================
# 6. Built-In 6-Gate Verification Suite
# =============================================================================

def run_verification_suite() -> None:
    print("=" * 84)
    print("UITF v0.5b OSI PHOTONIC & QUANTUM-INFORMATION CORE — 6-GATE VERIFICATION SUITE")
    print("=" * 84)

    # --- TEST 1: Quantum No-Communication Guard ---
    nc = verify_no_communication_guard(r_squeeze=0.8, n_cut=16)
    assert nc["S_ent_bits"] > 1.75
    assert nc["max_td_unitary"] < 1.0e-13
    assert nc["chi_no_comm_bits"] < 1.0e-13
    assert nc["td_measurement"] < 1.0e-13
    if HAS_QUTIP:
        assert nc["max_qutip_diff"] < 1.0e-13
    qt_tag = f"QuTiP 5.x diff={nc['max_qutip_diff']:.2e}" if HAS_QUTIP else "NumPy exact (QuTiP N/A)"
    print(
        f"[TEST 1] PASS | No-Communication TMSV (S_ent={nc['S_ent_bits']:.3f} b): "
        f"TD_U={nc['max_td_unitary']:.2e}, chi={nc['chi_no_comm_bits']:.2e}, "
        f"TD_meas={nc['td_measurement']:.2e} | {qt_tag}"
    )

    # --- TEST 2: Capacity Ordering & Phase-Diffusion Crossover ---
    max_viol = 0.0
    for n_b in [0.0, 0.1, 1.0, 10.0]:
        for n_bar in [0.05, 0.5, 2.0, 10.0, 100.0]:
            c_hol = float(capacity_holevo(n_bar, 0.5, n_b))
            c_hom = float(capacity_homodyne(n_bar, 0.5, n_b, 0.0))
            c_het = float(capacity_heterodyne(n_bar, 0.5, n_b, 0.0))
            c_dd = mutual_info_direct_detection(n_bar, 0.5, n_b)
            max_viol = max(max_viol, c_hom - c_hol, c_het - c_hol, c_dd - c_hol)
    c_dd_hi = mutual_info_direct_detection(100.0, 0.5, 0.1)
    c_het_phi = float(capacity_heterodyne(100.0, 0.5, 0.1, sigma_phi=1.5))
    dd_gain_phi = c_dd_hi / c_het_phi
    assert max_viol <= 1.0e-12
    assert dd_gain_phi > 15.0
    print(
        f"[TEST 2] PASS | Hierarchy C_DD,C_het,C_hom <= C_Holevo (max_viol={max_viol:.2e}) | "
        f"Phase-jitter crossover (sigma_phi=1.5 rad): I_DD/R_het = {dd_gain_phi:.2f}x"
    )

    # --- TEST 3: Glauber-Lachs PMF Moments & Bessel-I0 Crossover Continuity ---
    x_t, ne_t = 1000.0, 50.0
    mean_th = x_t + ne_t
    var_th = x_t * (1.0 + 2.0 * ne_t) + ne_t * (1.0 + ne_t)
    k_max = int(mean_th + 12.0 * math.sqrt(var_th + 1.0) + 50)
    pmf = displaced_thermal_pmf(x_t, ne_t, k_max)
    ks = np.arange(k_max + 1, dtype=np.float64)
    pmf_norm_err = abs(float(np.sum(pmf)) - 1.0)
    pmf_var_err = abs(float(np.sum(((ks - mean_th) ** 2) * pmf)) - var_th) / var_th
    pmf_nz = pmf[pmf > 1.0e-300]
    h_disc = float(-np.sum(pmf_nz * np.log2(pmf_nz)))
    h_rice = conditional_entropy_dd_rice(x_t, ne_t)
    crossover_err = abs(h_disc - h_rice)
    assert pmf_norm_err < 1.0e-11
    assert pmf_var_err < 1.0e-10
    assert crossover_err < 1.0e-6
    print(
        f"[TEST 3] PASS | Glauber-Lachs PMF (x=1000, n_e=50): norm_err={pmf_norm_err:.2e}, "
        f"var_err={pmf_var_err:.2e}, Rice-Bessel crossover_err={crossover_err:.2e} bits"
    )

    # --- TEST 4: Polychromatic Holevo KKT = Exact Effective Planck Envelope ---
    T_env = 300.0
    freqs = np.geomspace(1.0e12, 1.5e14, 24)  # 1 THz to 150 THz (300 um to 2 um)
    etas = np.full_like(freqs, 0.5)
    e_tot = 24.0 * 2.0 * K_BOLTZ * T_env      # Avg 2 k_B T per mode
    opt = optimize_polychromatic_holevo(freqs, etas, T_env, e_tot)
    e_err = abs(float(np.sum(opt["energy_opt_j"])) - e_tot) / e_tot
    t_eff = float(opt["t_eff_k"])
    n_planck_analytic = np.maximum(
        0.0,
        (np.asarray(planck_nb(freqs, t_eff)) - 0.5 * np.asarray(planck_nb(freqs, T_env))) / 0.5,
    )
    planck_rel_err = float(np.max(np.abs(opt["n_bar_opt"] - n_planck_analytic)) / np.max(n_planck_analytic))
    n_unif = (e_tot / len(freqs)) / (H_PLANCK * freqs)
    c_unif = float(np.sum(capacity_holevo(n_unif, etas, planck_nb(freqs, T_env))))
    c_opt = float(opt["total_cap_bits"])
    assert e_err < 1.0e-12
    assert planck_rel_err < 1.0e-12
    assert c_opt > c_unif
    print(
        f"[TEST 4] PASS | Polychromatic KKT = Planck(T_eff={t_eff:.1f} K): "
        f"E_err={e_err:.2e}, Planck_err={planck_rel_err:.2e}, C_KKT={c_opt:.2f} > C_unif={c_unif:.2f} b"
    )

    # --- TEST 5: Phase-Invariant DD Thermal-Quantum Spectral Window ---
    u_scan = np.geomspace(0.15, 50.0, 80)
    eps_low = 1.0e-3  # E_mode = 1e-3 k_B T (photon-starved regime)
    dd_eff = np.array([
        mutual_info_direct_detection(eps_low / float(u), 0.5, 1.0 / math.expm1(float(u))) / eps_low
        for u in u_scan
    ])
    idx_pk = int(np.argmax(dd_eff))
    u_star = float(u_scan[idx_pk])
    gain_vs_low = float(dd_eff[idx_pk] / dd_eff[0])
    gain_vs_high = float(dd_eff[idx_pk] / dd_eff[-1])
    assert 8.0 <= u_star <= 16.0
    assert gain_vs_low > 20.0
    assert gain_vs_high > 2.5
    print(
        f"[TEST 5] PASS | DD Thermal-Quantum Window (eps=1e-3 kT): "
        f"u*=hf/kT={u_star:.2f}, peak={dd_eff[idx_pk]:.4f} b/kT "
        f"({gain_vs_low:.1f}x vs thermal u=0.15, {gain_vs_high:.1f}x vs UV u=50)"
    )

    # --- TEST 6: Exact Gaussian RD Wall & Semantic Misalignment Identity ---
    lam_iso = np.ones(16) * 0.5
    rd_iso = gaussian_rd_bound(12.0, lam_iso)
    f_iso_exact = 1.0 - 2.0 ** (-2.0 * 12.0 / 16.0)
    iso_err = abs(rd_iso["f_max"] - f_iso_exact)

    lam_pow = np.array([(j + 1) ** (-1.5) for j in range(16)], dtype=np.float64)
    lam_pow /= float(np.sum(lam_pow))
    rd_pow = gaussian_rd_bound(10.0, lam_pow)
    r_check = 0.5 * float(np.sum(np.maximum(0.0, np.log2(lam_pow / rd_pow["theta"]))))
    pow_err = abs(r_check - 10.0)

    theta_mis = math.pi / 3.0  # 60 deg -> cos = 0.5, F_sem = 2*0.5 - 1 = 0.0
    R_mis = block_rotation_matrix(16, theta_mis)
    err_op = np.eye(16) - R_mis
    rel_mse_mis = float(np.trace(err_op.T @ err_op)) / 16.0
    f_mis_err = abs((1.0 - rel_mse_mis) - (2.0 * math.cos(theta_mis) - 1.0))
    assert iso_err < 1.0e-14
    assert pow_err < 1.0e-13
    assert f_mis_err < 1.0e-14
    print(
        f"[TEST 6] PASS | Gaussian RD Wall (iso_err={iso_err:.2e}, pow_R_err={pow_err:.2e}) | "
        f"Ontology rotation @ 60 deg: F_sem={1.0 - rel_mse_mis:.4f} (err={f_mis_err:.2e})"
    )

    print("=" * 84)
    print("ALL 6/6 UITF v0.5b CORE VERIFICATION GATES PASSED!")
    print("=" * 84)


if __name__ == "__main__":
    run_verification_suite()
