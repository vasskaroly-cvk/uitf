from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
from scipy.special import roots_legendre, sici

# =============================================================================
# Physical constants (CODATA 2018 / exact SI definitions)
# =============================================================================
C_SI: float = 299_792_458.0                  # Speed of light [m / s]
H_PLANCK_SI: float = 6.626_070_15e-34        # Planck constant [J * s]
E_CHARGE_SI: float = 1.602_176_634e-19       # Elementary charge [J / eV]
EV_TO_HZ: float = E_CHARGE_SI / H_PLANCK_SI  # m*c^2 / h [Hz / eV] ~ 2.417989242e14
PC_TO_M: float = 3.085_677_581_491_3673e16   # 1 parsec [m]
KPC_TO_M: float = 1.0e3 * PC_TO_M            # 1 kpc [m]
YR_TO_S: float = 365.25 * 86_400.0           # Julian year [s]
F_REF_YR: float = 1.0 / YR_TO_S              # 1 yr^-1 ~ 31.688 nHz


@dataclass(frozen=True)
class PhiTEFTParams:
    r"""Covariant effective field theory parameters for the Layer-II time-wave field Phi_T.

    Action (Einstein frame, signature (-,+,+,+)):
        S = int d^4x sqrt(-g) [ (M_Pl^2 / 2) R
            - (kinetic_sign / 2) g^{mu nu} d_mu Phi_T d_nu Phi_T
            - (1 / 2) m_Phi^2 Phi_T^2 ] + S_matter[psi, g^{eff}_{mu nu}]
    Effective Jordan-frame metric:
        g^{eff}_{mu nu} = (1 + 2 * alpha * Phi_T) g_{mu nu}
                          + B_disf * d_mu Phi_T d_nu Phi_T
    """
    mass_ev: float = 0.0           # Scalar mass m_Phi [eV] (>= 0, no tachyon)
    alpha_conf: float = 1.0e-3     # Dimensionless conformal coupling alpha
    epsilon_sl: float = 0.0        # Non-conformal / disformal excess SL/ST amplitude ratio
    kinetic_sign: float = 1.0      # +1 canonical, <= 0 ghost (forbidden)

    def __post_init__(self) -> None:
        if not np.isfinite(self.mass_ev) or self.mass_ev < 0.0:
            raise ValueError(
                f"Tachyon/invalid mass detected: mass_ev={self.mass_ev} < 0."
            )
        if not np.isfinite(self.kinetic_sign) or self.kinetic_sign <= 0.0:
            raise ValueError(
                f"Ghost instability detected: kinetic_sign={self.kinetic_sign} <= 0."
            )
        if not np.isfinite(self.alpha_conf) or not np.isfinite(self.epsilon_sl):
            raise ValueError("Coupling parameters must be finite.")


def mass_ev_to_cutoff_hz(mass_ev: float) -> float:
    r"""Convert scalar field mass m_Phi [eV] to Compton cutoff frequency f_m = m_Phi c^2 / h [Hz]."""
    if mass_ev < 0.0 or not np.isfinite(mass_ev):
        raise ValueError(f"Invalid/tachyonic mass forbidden: mass_ev={mass_ev}")
    return float(mass_ev * EV_TO_HZ)


def cutoff_hz_to_mass_ev(f_m_hz: float) -> float:
    r"""Convert cutoff frequency f_m [Hz] to scalar mass m_Phi [eV]."""
    if f_m_hz < 0.0 or not np.isfinite(f_m_hz):
        raise ValueError(f"Invalid cutoff frequency forbidden: f_m_hz={f_m_hz}")
    return float(f_m_hz / EV_TO_HZ)


def dispersion_kinematics(f_hz: float, mass_ev: float) -> Dict[str, Any]:
    r"""Compute Klein-Gordon dispersion quantities for frequency f_hz and mass m_Phi [eV].

    Dispersion relation: omega^2 = c^2 k^2 + omega_m^2, omega_m = 2*pi*f_m.
    Returns dict with f_m_hz, propagating (bool), beta_g = v_g/c, v_g_si, v_p_si,
    k_si, and conformal_sl_over_st = (1 - beta_g^2)/sqrt(2) (in norm-2 polarization basis).
    """
    if f_hz <= 0.0 or not np.isfinite(f_hz):
        raise ValueError(f"Frequency must be positive and finite, got f_hz={f_hz}")
    f_m = mass_ev_to_cutoff_hz(mass_ev)
    if f_hz <= f_m:
        return {
            "f_hz": float(f_hz),
            "f_m_hz": f_m,
            "propagating": False,
            "beta_g": 0.0,
            "v_g_si": 0.0,
            "v_p_si": math.inf,
            "k_si": 0.0,
            "conformal_sl_over_st": 1.0 / math.sqrt(2.0),
        }
    ratio = f_m / f_hz
    beta_g = math.sqrt(max(0.0, 1.0 - ratio * ratio))
    v_g = C_SI * beta_g
    v_p = C_SI / beta_g if beta_g > 0.0 else math.inf
    omega = 2.0 * math.pi * f_hz
    k_si = omega * beta_g / C_SI
    sl_over_st = (ratio * ratio) / math.sqrt(2.0)
    return {
        "f_hz": float(f_hz),
        "f_m_hz": f_m,
        "propagating": True,
        "beta_g": beta_g,
        "v_g_si": v_g,
        "v_p_si": v_p,
        "k_si": k_si,
        "conformal_sl_over_st": sl_over_st,
    }


def dimensionless_pulsar_distance(f_hz: float, distance_kpc: float) -> float:
    r"""Dimensionless pulsar distance x_L = 2 * pi * f * L / c."""
    if f_hz <= 0.0 or distance_kpc <= 0.0:
        raise ValueError("f_hz and distance_kpc must be strictly positive.")
    return float(2.0 * math.pi * f_hz * (distance_kpc * KPC_TO_M) / C_SI)


# =============================================================================
# Analytic Overlap Reduction Functions (standard PTA normalization: HD(0+) = 1/2)
# =============================================================================

def gamma_hd_analytic(zeta: Union[np.ndarray, float]) -> np.ndarray:
    r"""Exact Hellings-Downs ORF for GR tensor transverse (TT) modes, HD(0+) = 1/2."""
    z = np.asarray(zeta, dtype=np.float64)
    x = 0.5 * (1.0 - np.cos(z))
    out = np.empty_like(x, dtype=np.float64)
    zero_mask = x <= 1.0e-15
    out[zero_mask] = 0.5
    nz = ~zero_mask
    xn = x[nz]
    out[nz] = 0.5 - 0.25 * xn + 1.5 * xn * np.log(xn)
    return out


def gamma_st_analytic(zeta: Union[np.ndarray, float]) -> np.ndarray:
    r"""Exact massless Scalar Transverse (ST / breathing) ORF, ST(0+) = 1/2."""
    z = np.asarray(zeta, dtype=np.float64)
    return (3.0 + np.cos(z)) / 8.0


def gamma_conformal_analytic(
    zeta: Union[np.ndarray, float],
    beta_g: float,
    renormalize_to_half: bool = False,
) -> np.ndarray:
    r"""Exact Earth-term ORF for a covariant conformal massive scalar field Phi_T.

    Because h'_ij = 2*alpha*Phi_T * [e^ST + (1 - beta_g^2)*Omega_i*Omega_j],
    the coherent ST + SL superposition cancels the (1 + beta_g * p.Omega) pole:
        F_conf(p, Omega; beta_g) = (1 / 2) * (1 - beta_g * p.Omega)
        Gamma_conf(zeta; beta_g) = (3 + beta_g^2 * cos(zeta)) / 8
    Limits:
        beta_g = 1 -> (3 + cos(zeta)) / 8 = Gamma_ST(zeta) (massless breathing)
        beta_g = 0 -> 3 / 8 = const (pure monopole / ULDM clock shift)
    """
    if not (0.0 <= beta_g <= 1.0):
        raise ValueError(f"beta_g must lie in [0, 1], got {beta_g}")
    z = np.asarray(zeta, dtype=np.float64)
    raw = (3.0 + (beta_g * beta_g) * np.cos(z)) / 8.0
    if renormalize_to_half:
        return 0.5 * raw / ((3.0 + beta_g * beta_g) / 8.0)
    return raw


def gamma_sl_autocorr_exact(xL: float) -> float:
    r"""Exact closed-form finite-distance autocorrelation Gamma_SL_aa(xL) at beta_g = 1.

    Uses norm-2 SL tensor e^SL_ij = sqrt(2) Omega_i Omega_j and standard N = 3/2:
        Gamma_SL_aa(xL) = (3/4) * int_0^2 ((v - 1)^4 / v^2) * (1 - cos(xL * v)) dv
    Asymptotic scaling for xL >> 1: Gamma_SL_aa(xL) ~ (3 * pi / 8) * xL.
    """
    if xL <= 0.0 or not np.isfinite(xL):
        raise ValueError(f"xL must be positive and finite, got {xL}")
    a = float(xL)
    two_a = 2.0 * a
    s2a = math.sin(two_a)
    c2a = math.cos(two_a)
    si2a, ci2a = sici(two_a)
    gamma_euler = 0.5772156649015328606

    i2 = (8.0 / 3.0) - ((4.0 / a - 2.0 / (a ** 3)) * s2a + (4.0 / (a ** 2)) * c2a)
    i1 = 2.0 - ((2.0 / a) * s2a + (1.0 / (a ** 2)) * (c2a - 1.0))
    i0 = 2.0 - s2a / a
    i_m1 = gamma_euler + math.log(two_a) - float(ci2a)
    i_m2 = -0.5 * (1.0 - c2a) + a * float(si2a)
    return 0.75 * (i2 - 4.0 * i1 + 6.0 * i0 - 4.0 * i_m1 + i_m2)


# =============================================================================
# 2D Spherical Quadrature ORF Engine (basis-free TT, ST, SL, CONFORMAL, MIXED)
# =============================================================================

def _kappa_over_den(den: np.ndarray, xL: Optional[float]) -> np.ndarray:
    r"""Evaluate (1 - exp(i * xL * den)) / den stably without 0/0 cancellation."""
    if xL is None:
        return 1.0 / den
    y = xL * den
    small = np.abs(y) < 1.0e-7
    out = np.empty_like(y, dtype=np.complex128)
    if np.any(small):
        ys = y[small]
        out[small] = -1j * xL * (
            1.0 + 0.5j * ys - (ys ** 2) / 6.0 - 1j * (ys ** 3) / 24.0
        )
    if np.any(~small):
        yn = y[~small]
        out[~small] = -np.expm1(1j * yn) / den[~small]
    return out


def _build_theta_phi_quadrature(
    zeta: float,
    n_theta: int,
    n_phi: int,
    xL_max: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Build split Gauss-Legendre nodes on theta in [0, pi], phi in [0, pi].

    Keeps per-panel Gauss-Legendre order <= 96 (SciPy Golub-Welsch regime),
    adds symmetric zeta-scale splits around theta_sing = pi - zeta for
    machine-precision small-angle HD/SL resolution, and subdivides into
    additional panels when finite pulsar distances xL_max introduce oscillations.
    """
    n_th_panel = min(n_theta, 96)
    u_th, w_th = roots_legendre(n_th_panel)

    theta_sing = math.pi - zeta
    breaks = [0.0, math.pi]
    if 1.0e-12 < theta_sing < math.pi - 1.0e-12:
        breaks.append(theta_sing)
        if theta_sing - zeta > 1.0e-12:
            breaks.append(theta_sing - zeta)
        if theta_sing - 4.0 * zeta > 1.0e-12:
            breaks.append(theta_sing - 4.0 * zeta)
    breaks = sorted(breaks)

    if xL_max is not None and xL_max > 0.0:
        n_panels_min = max(1, int(math.ceil(xL_max / max(1.0, n_th_panel / 6.0))))
        refined_breaks = [breaks[0]]
        for a, b in zip(breaks[:-1], breaks[1:]):
            n_sub = max(1, int(math.ceil(n_panels_min * (b - a) / math.pi)))
            sub_pts = np.linspace(a, b, n_sub + 1)
            refined_breaks.extend(sub_pts[1:].tolist())
        breaks = refined_breaks

    th_list = []
    w_th_list = []
    for a, b in zip(breaks[:-1], breaks[1:]):
        mid = 0.5 * (a + b)
        half = 0.5 * (b - a)
        th_list.append(mid + half * u_th)
        w_th_list.append(half * w_th)
    th_nodes = np.concatenate(th_list)
    th_weights = np.concatenate(w_th_list)

    if n_phi <= 4:
        u_ph, w_ph = roots_legendre(n_phi)
        phi_nodes = 0.5 * math.pi * (u_ph + 1.0)
        phi_weights = 0.5 * math.pi * w_ph
    else:
        n_ph_panel = min(max(n_phi // 2, 32), 64)
        u_ph, w_ph = roots_legendre(n_ph_panel)
        t_list, wt_list = [], []
        for ta, tb in ((0.0, 0.25), (0.25, 1.0)):
            t_list.append(0.5 * (ta + tb) + 0.5 * (tb - ta) * u_ph)
            wt_list.append(0.5 * (tb - ta) * w_ph)
        t = np.concatenate(t_list)
        wt = np.concatenate(wt_list)
        p_pow = 4
        phi_nodes = math.pi * (1.0 - t ** p_pow)
        phi_weights = p_pow * math.pi * (t ** (p_pow - 1)) * wt

    TH = th_nodes[:, None]
    SIN_TH = np.sin(TH)
    W = (SIN_TH * th_weights[:, None] * phi_weights[None, :]) / (2.0 * math.pi)
    return TH, phi_nodes[None, :], W


def orf_numeric(
    zeta: float,
    mode: str,
    beta_g: float = 1.0,
    xL_a: Optional[float] = None,
    xL_b: Optional[float] = None,
    epsilon_sl: float = 0.0,
    n_theta: int = 96,
    n_phi: int = 128,
) -> float:
    r"""Compute PTA Overlap Reduction Function via 2D spherical quadrature.

    Modes:
        - "TT":        GR Tensor Transverse (+, x), basis-free projector.
        - "ST":        Isolated Scalar Transverse (e^ST = delta - Om Om, norm 2).
        - "SL":        Isolated Scalar Longitudinal (e^SL = sqrt(2) Om Om, norm 2).
        - "CONFORMAL": Coherent conformal massive Phi_T (ST + (1 - beta_g^2) Om Om).
        - "MIXED":     Conformal Phi_T + non-conformal excess epsilon_sl * e^SL.
    Normalization: global factor 3/2 so Earth-term TT(0+) = 1/2 and ST(0+) = 1/2.
    """
    if not (0.0 <= zeta <= math.pi + 1.0e-12):
        raise ValueError(f"zeta must be in [0, pi], got {zeta}")
    if not (0.0 <= beta_g <= 1.0):
        raise ValueError(f"beta_g must be in [0, 1], got {beta_g}")

    xL_vals = [v for v in (xL_a, xL_b) if v is not None]
    xL_max = max(xL_vals) if xL_vals else None

    axisymmetric = (zeta <= 1.0e-14) or (abs(zeta - math.pi) <= 1.0e-14)
    n_phi_eff = 4 if axisymmetric else n_phi

    TH, PHI, W = _build_theta_phi_quadrature(
        zeta=min(max(zeta, 0.0), math.pi),
        n_theta=n_theta,
        n_phi=n_phi_eff,
        xL_max=xL_max,
    )

    sin_th = np.sin(TH)
    cos_th = np.cos(TH)
    Ox = sin_th * np.cos(PHI)
    Oz = cos_th

    sin_z = math.sin(zeta)
    cos_z = math.cos(zeta)
    pa_O = Oz
    pb_O = sin_z * Ox + cos_z * Oz

    den_a = 1.0 + beta_g * pa_O
    den_b = 1.0 + beta_g * pb_O

    fa_fac = _kappa_over_den(den_a, xL_a)
    fb_fac = _kappa_over_den(den_b, xL_b)

    mode_u = mode.upper()
    if mode_u == "TT":
        proj = (
            2.0 * (cos_z - pa_O * pb_O) ** 2
            - (1.0 - pa_O ** 2) * (1.0 - pb_O ** 2)
        )
        integrand = 0.25 * proj * fa_fac * np.conj(fb_fac)
    elif mode_u == "ST":
        Fa = 0.5 * (1.0 - pa_O ** 2) * fa_fac
        Fb = 0.5 * (1.0 - pb_O ** 2) * fb_fac
        integrand = Fa * np.conj(Fb)
    elif mode_u == "SL":
        inv_sqrt2 = 1.0 / math.sqrt(2.0)
        Fa = inv_sqrt2 * (pa_O ** 2) * fa_fac
        Fb = inv_sqrt2 * (pb_O ** 2) * fb_fac
        integrand = Fa * np.conj(Fb)
    elif mode_u == "CONFORMAL":
        Fa = 0.5 * (1.0 - (beta_g ** 2) * (pa_O ** 2)) * fa_fac
        Fb = 0.5 * (1.0 - (beta_g ** 2) * (pb_O ** 2)) * fb_fac
        integrand = Fa * np.conj(Fb)
    elif mode_u == "MIXED":
        sqrt2 = math.sqrt(2.0)
        num_a = 0.5 * (1.0 - (beta_g ** 2) * (pa_O ** 2)) + (epsilon_sl / sqrt2) * (pa_O ** 2)
        num_b = 0.5 * (1.0 - (beta_g ** 2) * (pb_O ** 2)) + (epsilon_sl / sqrt2) * (pb_O ** 2)
        Fa = num_a * fa_fac
        Fb = num_b * fb_fac
        integrand = Fa * np.conj(Fb)
    else:
        raise ValueError(f"Unknown polarization mode: {mode}")

    return float(np.real(1.5 * np.sum(W * integrand)))


def pta_correlation_matrix(
    pulsar_unit_vecs: np.ndarray,
    mode: str,
    beta_g: float = 1.0,
    xL_vec: Optional[np.ndarray] = None,
    epsilon_sl: float = 0.0,
    n_theta: int = 64,
    n_phi: int = 96,
) -> np.ndarray:
    r"""Build symmetric N_p x N_p PTA ORF correlation matrix for given pulsar sky directions.

    In Earth-term-only mode (xL_vec is None), diagonal entries include the pulsar-term
    doubling factor Gamma_aa = 2 * Gamma(0+). When xL_vec is provided, finite-distance
    exact diagonal and off-diagonal terms are evaluated via 2D quadrature.
    """
    vecs = np.asarray(pulsar_unit_vecs, dtype=np.float64)
    if vecs.ndim != 2 or vecs.shape[1] != 3:
        raise ValueError(f"pulsar_unit_vecs must have shape (N_p, 3), got {vecs.shape}")
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    p_hat = vecs / norms
    n_p = p_hat.shape[0]
    cos_mat = np.clip(p_hat @ p_hat.T, -1.0, 1.0)
    zeta_mat = np.arccos(cos_mat)

    mode_u = mode.upper()
    C = np.zeros((n_p, n_p), dtype=np.float64)

    if xL_vec is None and mode_u in ("TT", "ST", "CONFORMAL"):
        if mode_u == "TT":
            C = gamma_hd_analytic(zeta_mat)
            np.fill_diagonal(C, 1.0)
        elif mode_u == "ST":
            C = gamma_st_analytic(zeta_mat)
            np.fill_diagonal(C, 1.0)
        else:
            C = gamma_conformal_analytic(zeta_mat, beta_g=beta_g)
            diag_val = 2.0 * float(gamma_conformal_analytic(0.0, beta_g=beta_g))
            np.fill_diagonal(C, diag_val)
        return C

    for i in range(n_p):
        xLa = None if xL_vec is None else float(xL_vec[i])
        for j in range(i, n_p):
            xLb = None if xL_vec is None else float(xL_vec[j])
            if i == j and xL_vec is None:
                val = 2.0 * orf_numeric(
                    0.0, mode_u, beta_g=beta_g, epsilon_sl=epsilon_sl,
                    n_theta=n_theta, n_phi=4,
                )
            else:
                val = orf_numeric(
                    float(zeta_mat[i, j]), mode_u, beta_g=beta_g,
                    xL_a=xLa, xL_b=xLb, epsilon_sl=epsilon_sl,
                    n_theta=n_theta, n_phi=n_phi,
                )
            C[i, j] = val
            C[j, i] = val
    return C


# =============================================================================
# Direct Photon-Path Integrator (Gauge Invariance Verification Kernel)
# =============================================================================

def direct_photon_redshift_comparison(
    t_obs: float,
    L_light_sec: float,
    omega: float,
    beta_g: float,
    alpha_phi0: float,
    mu_p_omega: float,
    n_quad: int = 64,
) -> Dict[str, complex]:
    r"""Directly integrate photon null-geodesic redshift z(t) in conformal vs synchronous gauge.

    Plane wave: Phi_T(t', x) = Phi0 * exp(-i * (omega * t' - k * Omega.x)), k = omega * beta_g / c.
    Works in c = 1 units (L_light_sec = L / c).
    Photon path: x(t') = (t_obs - t') * p_hat for t' in [t_obs - L, t_obs].
    """
    u, w = roots_legendre(min(n_quad, 96))
    t_start = t_obs - L_light_sec
    t_end = t_obs
    tp = 0.5 * (t_end - t_start) * u + 0.5 * (t_end + t_start)
    wt = 0.5 * (t_end - t_start) * w

    def phi_field(t_val: Union[np.ndarray, float]) -> Union[np.ndarray, complex]:
        phase = omega * t_val - omega * beta_g * mu_p_omega * (t_obs - t_val)
        return np.exp(-1j * phase)

    phi_tp = phi_field(tp)
    d0_phi_tp = -1j * omega * phi_tp

    # 1. Conformal gauge: h_00 = -2*alpha*Phi, h_ij = +2*alpha*Phi * delta_ij
    d0_h00 = -2.0 * alpha_phi0 * d0_phi_tp
    p_d0_hij_p = +2.0 * alpha_phi0 * d0_phi_tp
    z_conf_path = complex(0.5 * np.sum(wt * (d0_h00 + p_d0_hij_p)))

    phi_E = complex(phi_field(t_end))
    phi_P = complex(phi_field(t_start))

    z_conf_clock_only = complex(alpha_phi0 * (phi_E - phi_P))
    z_conf_doppler = complex(-alpha_phi0 * beta_g * mu_p_omega * (phi_E - phi_P))
    z_conf_total = z_conf_clock_only + z_conf_doppler + z_conf_path

    # 2. Synchronous gauge: h'_ij = 2*alpha*Phi * [(delta_ij - Om_i Om_j) + (1 - beta_g^2)*Om_i Om_j]
    proj_sync = (1.0 - mu_p_omega ** 2) + (1.0 - beta_g ** 2) * (mu_p_omega ** 2)
    d0_p_hprime_p = 2.0 * alpha_phi0 * proj_sync * d0_phi_tp
    z_sync_path = complex(0.5 * np.sum(wt * d0_p_hprime_p))

    return {
        "z_conformal_path_integral": z_conf_path,
        "z_conformal_clock_only": z_conf_clock_only,
        "z_conformal_freely_falling": z_conf_total,
        "z_synchronous_path_integral": z_sync_path,
    }


# =============================================================================
# 6 Calibration Unit Tests (6/6 PASS Gate)
# =============================================================================

def run_calibration_tests(verbose: bool = True) -> bool:
    r"""Execute all 6 mandatory calibration and physical-guard unit tests."""
    t0 = time.perf_counter()
    results: Dict[str, Tuple[bool, str]] = {}

    # -------------------------------------------------------------------------
    # T1: Analytic Hellings-Downs vs 2D basis-free split Gauss-Legendre
    # -------------------------------------------------------------------------
    zetas_t1 = np.array([0.005, 0.01, 0.05, 0.1, 0.3, 0.6, 1.0, 1.5, 2.0, 2.5, 3.0, math.pi])
    hd_an = gamma_hd_analytic(zetas_t1)
    hd_num = np.array([orf_numeric(float(z), "TT", beta_g=1.0, n_theta=96, n_phi=128) for z in zetas_t1])
    err_t1 = float(np.max(np.abs(hd_an - hd_num)))
    pass_t1 = err_t1 < 1.0e-13
    results["T1_HD_analytic_vs_quad"] = (
        pass_t1,
        f"max|Delta Gamma_HD| = {err_t1:.3e} (threshold < 1.0e-13)",
    )

    # -------------------------------------------------------------------------
    # T2: Analytic ST & Conformal Massive Phi_T vs 2D quadrature
    # -------------------------------------------------------------------------
    zetas_t2 = np.linspace(0.0, math.pi, 13)
    max_err_st = float(np.max(np.abs(
        gamma_st_analytic(zetas_t2)
        - np.array([orf_numeric(float(z), "ST", beta_g=1.0, n_theta=64, n_phi=64) for z in zetas_t2])
    )))
    max_err_conf = 0.0
    for bg in (0.0, 0.3, 0.6, 0.9, 1.0):
        an_c = gamma_conformal_analytic(zetas_t2, beta_g=bg)
        num_c = np.array([orf_numeric(float(z), "CONFORMAL", beta_g=bg, n_theta=64, n_phi=64) for z in zetas_t2])
        max_err_conf = max(max_err_conf, float(np.max(np.abs(an_c - num_c))))
    err_t2 = max(max_err_st, max_err_conf)
    pass_t2 = err_t2 < 1.0e-13
    results["T2_ST_and_conformal_vs_quad"] = (
        pass_t2,
        f"max|Delta ST| = {max_err_st:.3e}, max|Delta Conformal| = {max_err_conf:.3e} (thr < 1.0e-13)",
    )

    # -------------------------------------------------------------------------
    # T3: Conformal Null-Geodesic Invariance & Exact Gauge Equivalence
    # -------------------------------------------------------------------------
    max_path_err = 0.0
    max_gauge_err = 0.0
    min_doppler_effect = math.inf
    test_cases = [
        (0.0, 2.5, 1.7, 1.0, 1.0e-15, 0.6),
        (1.3, 4.1, 2.3, 0.7, 1.0e-15, -0.4),
        (3.7, 1.9, 0.9, 0.3, 1.0e-15, 0.85),
        (5.2, 3.0, 3.1, 0.95, 1.0e-15, -0.9),
    ]
    for t_obs, L_s, om, bg, aphi, mu in test_cases:
        res = direct_photon_redshift_comparison(t_obs, L_s, om, bg, aphi, mu, n_quad=64)
        max_path_err = max(max_path_err, abs(res["z_conformal_path_integral"]) / aphi)
        max_gauge_err = max(
            max_gauge_err,
            abs(res["z_conformal_freely_falling"] - res["z_synchronous_path_integral"]) / aphi,
        )
        doppler_diff = abs(res["z_conformal_clock_only"] - res["z_synchronous_path_integral"]) / aphi
        min_doppler_effect = min(min_doppler_effect, doppler_diff)

    pass_t3 = (max_path_err < 1.0e-14) and (max_gauge_err < 1.0e-13) and (min_doppler_effect > 1.0e-2)
    results["T3_conformal_null_and_gauge"] = (
        pass_t3,
        f"path_int = {max_path_err:.2e}, gauge_diff = {max_gauge_err:.3e}, "
        f"naive_clock_err_min = {min_doppler_effect:.3f}",
    )

    # -------------------------------------------------------------------------
    # T4: Massless Continuity, Extreme Limits & PSD Correlation Matrix Check
    # -------------------------------------------------------------------------
    zetas_t4 = np.linspace(0.05, math.pi, 11)
    st_massless = gamma_st_analytic(zetas_t4)
    st_near_c = np.array([
        orf_numeric(float(z), "ST", beta_g=1.0 - 1.0e-7, n_theta=96, n_phi=128)
        for z in zetas_t4
    ])
    err_st_cont = float(np.max(np.abs(st_massless - st_near_c)))
    err_conf_to_st = float(np.max(np.abs(gamma_conformal_analytic(zetas_t4, 1.0) - st_massless)))
    err_conf_to_mono = float(np.max(np.abs(gamma_conformal_analytic(zetas_t4, 0.0) - 0.375)))
    sl_sublum = orf_numeric(0.5, "SL", beta_g=0.7, xL_a=None, xL_b=None, n_theta=96, n_phi=96)

    rng = np.random.default_rng(42)
    p_vecs = rng.normal(size=(12, 3))
    eig_tt = float(np.min(np.linalg.eigvalsh(pta_correlation_matrix(p_vecs, "TT"))))
    eig_cf = float(np.min(np.linalg.eigvalsh(pta_correlation_matrix(p_vecs, "CONFORMAL", beta_g=0.6))))

    pass_t4 = (
        (err_st_cont < 1.0e-5)
        and (err_conf_to_st < 1.0e-15)
        and (err_conf_to_mono < 1.0e-15)
        and np.isfinite(sl_sublum)
        and (eig_tt > 0.0)
        and (eig_cf > 0.0)
    )
    results["T4_continuity_limits_and_PSD"] = (
        pass_t4,
        f"ST(1-1e-7) = {err_st_cont:.2e}, conf->ST/mono = {max(err_conf_to_st, err_conf_to_mono):.1e}, "
        f"min_eig(TT,Conf) = ({eig_tt:.3f}, {eig_cf:.3f})",
    )

    # -------------------------------------------------------------------------
    # T5: SL Finite-Distance Regularization vs Exact Si/Ci & Conformal Shielding
    # -------------------------------------------------------------------------
    max_sl_rel_err = 0.0
    for xL in (1.0, 10.0, 50.0, 100.0):
        sl_exact = gamma_sl_autocorr_exact(xL)
        sl_num = orf_numeric(0.0, "SL", beta_g=1.0, xL_a=xL, xL_b=xL, n_theta=96, n_phi=4)
        rel_err = abs(sl_num - sl_exact) / sl_exact
        max_sl_rel_err = max(max_sl_rel_err, rel_err)

    asymp_target = 3.0 * math.pi / 8.0
    asymp_ratio = gamma_sl_autocorr_exact(5000.0) / 5000.0
    asymp_rel_err = abs(asymp_ratio - asymp_target) / asymp_target

    conf_auto_100 = orf_numeric(0.0, "CONFORMAL", beta_g=1.0, xL_a=100.0, xL_b=100.0, n_theta=96, n_phi=4)
    sl_auto_100 = gamma_sl_autocorr_exact(100.0)
    shield_ratio = sl_auto_100 / conf_auto_100

    mixed_auto_100 = orf_numeric(
        0.0, "MIXED", beta_g=1.0, xL_a=100.0, xL_b=100.0, epsilon_sl=0.1, n_theta=96, n_phi=4
    )

    pass_t5 = (
        (max_sl_rel_err < 1.0e-12)
        and (asymp_rel_err < 5.0e-3)
        and (0.95 < conf_auto_100 < 1.05)
        and (shield_ratio > 90.0)
        and (mixed_auto_100 > conf_auto_100 + 0.5)
    )
    results["T5_SL_finite_L_and_shielding"] = (
        pass_t5,
        f"SL 2D vs exact = {max_sl_rel_err:.2e}, SL/Conf@xL=100 = {shield_ratio:.1f}x, "
        f"Mixed(eps=0.1)@xL=100 = {mixed_auto_100:.2f} vs Conf = {conf_auto_100:.2f}",
    )

    # -------------------------------------------------------------------------
    # T6: Relativistic Dispersion, Causality & Ghost/Tachyon Guard
    # -------------------------------------------------------------------------
    f_m_check = mass_ev_to_cutoff_hz(1.0e-23)
    kin_prop = dispersion_kinematics(f_hz=10.0e-9, mass_ev=1.0e-23)
    kin_evan = dispersion_kinematics(f_hz=1.0e-9, mass_ev=1.0e-23)

    vg_vp_err = abs((kin_prop["v_g_si"] * kin_prop["v_p_si"]) / (C_SI ** 2) - 1.0)
    causality_ok = (
        kin_prop["propagating"]
        and (0.0 < kin_prop["v_g_si"] <= C_SI)
        and (kin_prop["v_p_si"] >= C_SI)
        and (vg_vp_err < 1.0e-15)
        and (not kin_evan["propagating"])
        and (kin_evan["v_g_si"] == 0.0)
    )

    tachyon_blocked = False
    try:
        PhiTEFTParams(mass_ev=-1.0e-23)
    except ValueError:
        tachyon_blocked = True

    ghost_blocked = False
    try:
        PhiTEFTParams(mass_ev=1.0e-23, kinetic_sign=-1.0)
    except ValueError:
        ghost_blocked = True

    pass_t6 = (
        causality_ok
        and tachyon_blocked
        and ghost_blocked
        and (abs(f_m_check - 2.417989242e-9) < 1.0e-15)
    )
    results["T6_causality_stability_guard"] = (
        pass_t6,
        f"f_m(1e-23 eV) = {f_m_check*1e9:.6f} nHz, |vg*vp/c^2 - 1| = {vg_vp_err:.1e}, "
        f"tachyon_blk={tachyon_blocked}, ghost_blk={ghost_blocked}",
    )

    elapsed = time.perf_counter() - t0
    n_pass = sum(1 for ok, _ in results.values() if ok)
    n_tot = len(results)
    if verbose:
        print("=" * 84)
        print("UITF v0.5a CORE CALIBRATION SUITE (Layer II: Phi_T Covariant EFT & PTA ORF)")
        print("=" * 84)
        for name, (ok, msg) in results.items():
            status = "PASS" if ok else "FAIL"
            print(f"[{status}] {name:30s} | {msg}")
        print("-" * 84)
        print(f"SUMMARY: {n_pass}/{n_tot} PASSED  (runtime: {elapsed:.2f} s)")
        print("=" * 84)

    return n_pass == n_tot


if __name__ == "__main__":
    ok = run_calibration_tests(verbose=True)
    raise SystemExit(0 if ok else 1)
