from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import sici

from uitf_v05a_core import (
    EV_TO_HZ,
    F_REF_YR,
    YR_TO_S,
    cutoff_hz_to_mass_ev,
    dimensionless_pulsar_distance,
    dispersion_kinematics,
    gamma_conformal_analytic,
    gamma_hd_analytic,
    gamma_sl_autocorr_exact,
    gamma_st_analytic,
    orf_numeric,
    pta_correlation_matrix,
)

# =============================================================================
# Published Empirical Benchmark Constants (Explicitly Cited in UITF v0.5a)
# =============================================================================
# 1. NANOGrav 15-yr GWB (Agazie et al. 2023, ApJL 951, L8): Np=67, T=16.03 yr
NG15_A_GWB: float = 2.4e-15
NG15_A_GWB_LO: float = 1.8e-15
NG15_A_GWB_HI: float = 3.1e-15
NG15_F_MIN_HZ: float = 1.98e-9
NG15_F_MAX_HZ: float = 60.0e-9

# 2. NANOGrav 15-yr Alternative Polarizations
#    Chen, Wu, Bi & Huang (2024, PRD 109, 084045):
CHEN24_A_ST_MED: float = 7.8e-15
CHEN24_A_ST_90HI: float = 12.9e-15
CHEN24_A_VL_95: float = 1.7e-15
CHEN24_A_SL_95: float = 7.4e-17
#    Hu et al. (2025, PRD, Optimal Statistic + Bayesian NG15):
HU25_A_TT_MED: float = 10.0 ** (-14.69)
HU25_A_ST_MED: float = 10.0 ** (-15.38)
HU25_A_ST_68HI: float = 10.0 ** (-14.68)
HU25_A_VL_95: float = 10.0 ** (-15.10)
HU25_A_SL_95: float = 10.0 ** (-16.56)

# 3. Coherent Oscillating Scalar / ULDM Metric Potential Benchmark
#    Porayko & Postnov (2014, PRD 90, 062008); Smarra et al. (2023, PRL 131, 171001);
#    Afzal et al. (2023, ApJL 951, L11); Smarra et al. (2024, PRD 110, 043033)
PTA_PSI_COH_BENCH: float = 1.0e-15

# 4. Non-PTA Astrophysical & Multi-Messenger Bounds
#    Cassini PPN (Bertotti, Iess & Tortora 2003, Nature 425, 374): |gamma - 1| <= 2.3e-5
CASSINI_GAMMA_ERR: float = 2.3e-5
CASSINI_ALPHA_MAX: float = math.sqrt(CASSINI_GAMMA_ERR / 2.0)
AU_M: float = 1.495_978_707e11
HBAR_C_EV_M: float = 1.973_269_804e-7
M_AU_EV: float = HBAR_C_EV_M / AU_M

#    Triple Pulsar PSR J0337+1715 (Voisin et al. 2020, A&A 638, A24; Smarra et al. 2024):
TRIPLE_PULSAR_ALPHA_MAX: float = 1.9e-3

#    GW170817 / GRB 170817A (Abbott et al. 2017, ApJL 848, L13):
GW170817_CT_MAX: float = 3.0e-15

# Natural-unit constants for Galactic scalar density benchmark (rho_DM = 0.4 GeV/cm^3)
HBAR_C_EV_CM: float = 1.973_269_804e-5
RHO_DM_EV4: float = 0.4e9 * (HBAR_C_EV_CM ** 3)
M_PL_RED_EV: float = 2.435_36e27


# =============================================================================
# Experiment 1: Synthetic N_p = 67 Pulsar PTA Time-Series & ORF Reconstruction
# =============================================================================

def generate_sky_pulsars(n_pulsars: int = 67, seed: int = 2026) -> Tuple[np.ndarray, np.ndarray]:
    r"""Generate reproducible sky unit vectors and Galactic distances [kpc] for N_p pulsars."""
    rng = np.random.default_rng(seed)
    u = rng.uniform(-1.0, 1.0, size=n_pulsars)
    phi = rng.uniform(0.0, 2.0 * math.pi, size=n_pulsars)
    sin_th = np.sqrt(1.0 - u ** 2)
    vecs = np.column_stack([sin_th * np.cos(phi), sin_th * np.sin(phi), u])
    dists_kpc = rng.lognormal(mean=math.log(1.1), sigma=0.45, size=n_pulsars)
    dists_kpc = np.clip(dists_kpc, 0.35, 4.0)
    return vecs, dists_kpc


def simulate_pta_regime(
    p_vecs: np.ndarray,
    mode: str,
    mass_ev: float = 0.0,
    amp_ref: float = NG15_A_GWB,
    gamma_spec: float = 13.0 / 3.0,
    T_yr: float = 16.0,
    n_times: int = 256,
    n_freqs: int = 14,
    sigma_white_ns: float = 100.0,
    n_realizations: int = 40,
    seed: int = 101,
) -> Dict[str, np.ndarray]:
    r"""Simulate correlated PTA timing residuals Delta t_a(t) and reconstruct binned ORF."""
    rng = np.random.default_rng(seed)
    n_p = p_vecs.shape[0]
    T_sec = T_yr * YR_TO_S
    df = 1.0 / T_sec
    t_sec = np.linspace(0.0, T_sec, n_times, endpoint=False)
    freqs_hz = np.arange(1, n_freqs + 1, dtype=np.float64) * df

    cos_mat = np.clip(p_vecs @ p_vecs.T, -1.0, 1.0)
    zeta_mat = np.arccos(cos_mat)
    iu, ju = np.triu_indices(n_p, k=1)
    pair_zetas = zeta_mat[iu, ju]

    S_r = (amp_ref ** 2) / (12.0 * (math.pi ** 2) * (F_REF_YR ** 3)) * ((freqs_hz / F_REF_YR) ** (-gamma_spec))
    var_f = S_r * df

    L_list: List[Optional[np.ndarray]] = []
    beta_g_f = np.zeros(n_freqs, dtype=np.float64)
    active_f = np.zeros(n_freqs, dtype=bool)
    for k, fk in enumerate(freqs_hz):
        if mode.upper() == "CONFORMAL" and mass_ev > 0.0:
            kin = dispersion_kinematics(float(fk), mass_ev)
            if not kin["propagating"]:
                L_list.append(None)
                beta_g_f[k] = 0.0
                active_f[k] = False
                continue
            bg = kin["beta_g"]
            C_k = pta_correlation_matrix(p_vecs, "CONFORMAL", beta_g=bg)
            beta_g_f[k] = bg
            active_f[k] = True
        elif mode.upper() == "MONOPOLE":
            C_k = pta_correlation_matrix(p_vecs, "CONFORMAL", beta_g=0.0)
            beta_g_f[k] = 0.0
            active_f[k] = True
        else:
            C_k = pta_correlation_matrix(p_vecs, mode, beta_g=1.0)
            beta_g_f[k] = 1.0
            active_f[k] = True
        C_k_reg = C_k + 1.0e-12 * np.eye(n_p)
        L_list.append(np.linalg.cholesky(C_k_reg))

    phases = 2.0 * math.pi * freqs_hz[:, None] * t_sec[None, :]
    cos_basis = np.cos(phases)
    sin_basis = np.sin(phases)

    tau_norm = np.linspace(-1.0, 1.0, n_times)
    X_tm = np.column_stack([np.ones(n_times), tau_norm, tau_norm ** 2])
    Q_tm, _ = np.linalg.qr(X_tm)

    # 10 equal-width angular bins on [0, pi]; use exact pair-mean angle per bin
    n_bins = 10
    bin_edges = np.linspace(0.0, math.pi, n_bins + 1)
    bin_idx = np.clip(np.digitize(pair_zetas, bin_edges) - 1, 0, n_bins - 1)
    bin_mean_rad = np.array([
        float(np.mean(pair_zetas[bin_idx == b])) if np.any(bin_idx == b)
        else 0.5 * (bin_edges[b] + bin_edges[b + 1])
        for b in range(n_bins)
    ])

    sigma_w_s = sigma_white_ns * 1.0e-9
    var_w_f = (2.0 * (sigma_w_s ** 2)) / n_times

    binned_corr_reals = np.zeros((n_realizations, n_bins), dtype=np.float64)
    sample_residuals_ns = np.zeros((n_p, n_times), dtype=np.float64)

    w_freq = np.zeros(n_freqs, dtype=np.float64)
    for k in range(n_freqs):
        if active_f[k]:
            snr_k = var_f[k] / (var_f[k] + var_w_f)
            w_freq[k] = snr_k ** 2
    w_freq_sum = float(np.sum(w_freq))

    for r in range(n_realizations):
        a_coef = np.zeros((n_p, n_freqs), dtype=np.float64)
        b_coef = np.zeros((n_p, n_freqs), dtype=np.float64)
        for k in range(n_freqs):
            Lk = L_list[k]
            if Lk is None:
                continue
            scale_k = math.sqrt(var_f[k])
            a_coef[:, k] = scale_k * (Lk @ rng.standard_normal(n_p))
            b_coef[:, k] = scale_k * (Lk @ rng.standard_normal(n_p))

        resid_s = a_coef @ cos_basis + b_coef @ sin_basis + rng.normal(0.0, sigma_w_s, size=(n_p, n_times))
        resid_s = resid_s - (resid_s @ Q_tm) @ Q_tm.T
        if r == 0:
            sample_residuals_ns = resid_s * 1.0e9

        a_obs = a_coef + rng.normal(0.0, math.sqrt(var_w_f), size=(n_p, n_freqs))
        b_obs = b_coef + rng.normal(0.0, math.sqrt(var_w_f), size=(n_p, n_freqs))

        rho_pairs = np.zeros(len(iu), dtype=np.float64)
        for k in range(n_freqs):
            if w_freq[k] <= 0.0:
                continue
            cross_k = 0.5 * (a_obs[iu, k] * a_obs[ju, k] + b_obs[iu, k] * b_obs[ju, k]) / var_f[k]
            rho_pairs += w_freq[k] * cross_k
        rho_pairs /= w_freq_sum

        for b in range(n_bins):
            mask = bin_idx == b
            if np.any(mask):
                binned_corr_reals[r, b] = float(np.mean(rho_pairs[mask]))

    beta_eff = float(math.sqrt(np.sum(w_freq * (beta_g_f ** 2)) / w_freq_sum))
    if mode.upper() == "TT":
        pair_th = gamma_hd_analytic(pair_zetas)
    elif mode.upper() == "ST":
        pair_th = gamma_st_analytic(pair_zetas)
    elif mode.upper() == "MONOPOLE":
        pair_th = gamma_conformal_analytic(pair_zetas, beta_g=0.0)
    else:
        pair_th = gamma_conformal_analytic(pair_zetas, beta_g=beta_eff)

    gamma_th_bins = np.array([
        float(np.mean(pair_th[bin_idx == b])) if np.any(bin_idx == b) else 0.0
        for b in range(n_bins)
    ])

    mean_bins = np.mean(binned_corr_reals, axis=0)
    std_single_real = np.std(binned_corr_reals, axis=0, ddof=1)
    sem_ensemble = std_single_real / math.sqrt(n_realizations)

    tpl_hd = np.array([float(np.mean(gamma_hd_analytic(pair_zetas)[bin_idx == b])) for b in range(n_bins)])
    tpl_st = np.array([float(np.mean(gamma_st_analytic(pair_zetas)[bin_idx == b])) for b in range(n_bins)])
    tpl_mono = np.array([float(np.mean(gamma_conformal_analytic(pair_zetas, 0.0)[bin_idx == b])) for b in range(n_bins)])
    var_bin = np.maximum(std_single_real ** 2, 1.0e-12)

    chi2_vs_hd = float(np.mean(np.sum(((binned_corr_reals - tpl_hd[None, :]) ** 2) / var_bin[None, :], axis=1)))
    chi2_vs_st = float(np.mean(np.sum(((binned_corr_reals - tpl_st[None, :]) ** 2) / var_bin[None, :], axis=1)))
    chi2_vs_mono = float(np.mean(np.sum(((binned_corr_reals - tpl_mono[None, :]) ** 2) / var_bin[None, :], axis=1)))

    return {
        "t_yr": t_sec / YR_TO_S,
        "freqs_nhz": freqs_hz * 1.0e9,
        "active_f": active_f,
        "beta_g_f": beta_g_f,
        "beta_eff": np.array(beta_eff),
        "bin_centers_rad": bin_mean_rad,
        "bin_centers_deg": np.degrees(bin_mean_rad),
        "binned_mean": mean_bins,
        "binned_std_single": std_single_real,
        "binned_sem": sem_ensemble,
        "gamma_theory_bins": gamma_th_bins,
        "sample_residuals_ns": sample_residuals_ns,
        "pair_zetas_rad": pair_zetas,
        "chi2_single_vs_hd": np.array(chi2_vs_hd),
        "chi2_single_vs_st": np.array(chi2_vs_st),
        "chi2_single_vs_mono": np.array(chi2_vs_mono),
    }


# =============================================================================
# Experiment 2: Conformal Shielding vs. SL Amplification Curve (Exact Analytic)
# =============================================================================

def gamma_mixed_autocorr_exact(xL: float, epsilon_sl: float) -> float:
    r"""Exact closed-form autocorrelation Gamma_mixed_aa(xL; eps_SL) at beta_g = 1.

    Decomposes F_mixed = F_conf + eps_SL * F_SL into:
        Gamma_mixed = Gamma_conf + eps_SL^2 * Gamma_SL + 2 * eps_SL * Gamma_cross
    where:
        Gamma_conf(xL)  = 1 - 3/(2 xL^2) + 3 sin(2 xL)/(4 xL^3)
        Gamma_cross(xL) = (3 / (4 sqrt(2))) * int_0^2 ((2-v)(v-1)^2 / v) (1 - cos(xL v)) dv
    """
    a = float(xL)
    two_a = 2.0 * a
    s2a, c2a = math.sin(two_a), math.cos(two_a)
    _, ci2a = sici(two_a)
    gamma_e = 0.5772156649015328606

    g_conf = 1.0 - 1.5 / (a ** 2) + 0.75 * s2a / (a ** 3)
    if epsilon_sl == 0.0:
        return g_conf

    g_sl = gamma_sl_autocorr_exact(a)
    i2 = (8.0 / 3.0) - ((4.0 / a - 2.0 / (a ** 3)) * s2a + (4.0 / (a ** 2)) * c2a)
    i1 = 2.0 - ((2.0 / a) * s2a + (1.0 / (a ** 2)) * (c2a - 1.0))
    i0 = 2.0 - s2a / a
    im1 = gamma_e + math.log(two_a) - float(ci2a)
    g_cross = (3.0 / (4.0 * math.sqrt(2.0))) * (-i2 + 4.0 * i1 - 5.0 * i0 + 2.0 * im1)
    return g_conf + (epsilon_sl ** 2) * g_sl + 2.0 * epsilon_sl * g_cross


def compute_sl_amplification_curves() -> Dict[str, np.ndarray]:
    r"""Evaluate exact finite-distance autocorrelation Gamma_aa(x_L) and verify against 2D quad."""
    xL_grid = np.geomspace(1.0, 1.0e4, 80)
    gamma_sl_exact = np.array([gamma_sl_autocorr_exact(float(x)) for x in xL_grid])
    gamma_conf = np.array([gamma_mixed_autocorr_exact(float(x), 0.0) for x in xL_grid])
    mixed_003 = np.array([gamma_mixed_autocorr_exact(float(x), 0.03) for x in xL_grid])
    mixed_010 = np.array([gamma_mixed_autocorr_exact(float(x), 0.10) for x in xL_grid])
    mixed_030 = np.array([gamma_mixed_autocorr_exact(float(x), 0.30) for x in xL_grid])

    # Independent cross-check of exact closed-form mixed formula vs 2D numerical quadrature at xL=300
    x_chk = 300.0
    g_mix_an = gamma_mixed_autocorr_exact(x_chk, 0.10)
    g_mix_num = orf_numeric(0.0, "MIXED", beta_g=1.0, xL_a=x_chk, xL_b=x_chk, epsilon_sl=0.10, n_theta=96, n_phi=4)
    mixed_formula_err = abs(g_mix_an - g_mix_num) / g_mix_num

    # Typical PTA working point: L = 1.0 kpc, f = 10 nHz
    xL_pta_typ = dimensionless_pulsar_distance(10.0e-9, 1.0)
    gamma_sl_typ = gamma_sl_autocorr_exact(xL_pta_typ)
    amp_gain_sl_typ = math.sqrt(gamma_sl_typ)

    return {
        "xL_grid": xL_grid,
        "gamma_sl": gamma_sl_exact,
        "gamma_conf": gamma_conf,
        "mixed_eps_003": mixed_003,
        "mixed_eps_010": mixed_010,
        "mixed_eps_030": mixed_030,
        "mixed_formula_rel_err": np.array(mixed_formula_err),
        "xL_pta_typ": np.array(xL_pta_typ),
        "gamma_sl_typ": np.array(gamma_sl_typ),
        "amp_gain_sl_typ": np.array(amp_gain_sl_typ),
    }


# =============================================================================
# Experiment 3: 2D Falsification Exclusion Maps
# =============================================================================

def compute_falsification_maps() -> Dict[str, np.ndarray]:
    r"""Compute 2D falsification exclusion curves for (m_Phi, A_Phi) and (m_Phi, |alpha|)."""
    m_panel_a = np.geomspace(1.0e-25, 1.0e-21, 400)
    f_m_a = m_panel_a * EV_TO_HZ

    m_cut_lo = cutoff_hz_to_mass_ev(NG15_F_MIN_HZ)
    m_cut_hi = cutoff_hz_to_mass_ev(NG15_F_MAX_HZ)

    a_bound_sl_eps1_hu = np.full_like(m_panel_a, HU25_A_SL_95)
    a_bound_sl_eps1_chen = np.full_like(m_panel_a, CHEN24_A_SL_95)
    a_bound_sl_eps01_hu = np.full_like(m_panel_a, HU25_A_SL_95 / 0.10)

    eps_sl_max_hu = HU25_A_SL_95 / NG15_A_GWB
    eps_sl_max_chen = CHEN24_A_SL_95 / NG15_A_GWB

    m_panel_b = np.geomspace(1.0e-25, 1.0e-16, 500)

    x_au = m_panel_b / M_AU_EV
    yukawa_factor = (1.0 + x_au) * np.exp(-x_au)
    alpha_cassini = np.minimum(CASSINI_ALPHA_MAX / np.sqrt(np.maximum(yukawa_factor, 1.0e-30)), 10.0)

    x_triple = m_panel_b / (M_AU_EV / 0.8)
    yukawa_triple = (1.0 + x_triple) * np.exp(-x_triple)
    alpha_triple = np.minimum(TRIPLE_PULSAR_ALPHA_MAX / np.sqrt(np.maximum(yukawa_triple, 1.0e-30)), 10.0)

    f_b_hz = m_panel_b * EV_TO_HZ
    f_opt_hz = 15.0e-9
    psi_env = PTA_PSI_COH_BENCH * np.sqrt((f_opt_hz / f_b_hz) ** 3.0 + (f_b_hz / f_opt_hz) ** 2.0)

    phi0_mpl_dm1 = np.sqrt(2.0 * RHO_DM_EV4) / (m_panel_b * M_PL_RED_EV)
    alpha_pta_fdm1 = psi_env / phi0_mpl_dm1
    alpha_pta_fdm1e4 = psi_env / (phi0_mpl_dm1 * math.sqrt(1.0e-4))

    pta_mask = (f_b_hz >= 0.5e-9) & (f_b_hz <= 300.0e-9)
    alpha_pta_fdm1_masked = np.where(pta_mask, alpha_pta_fdm1, np.nan)
    alpha_pta_fdm1e4_masked = np.where(pta_mask, alpha_pta_fdm1e4, np.nan)

    psi_kr_fdm1 = RHO_DM_EV4 / (8.0 * (M_PL_RED_EV ** 2) * (m_panel_b ** 2))

    return {
        "m_panel_a": m_panel_a,
        "f_m_a_nhz": f_m_a * 1.0e9,
        "m_cut_lo_ev": np.array(m_cut_lo),
        "m_cut_hi_ev": np.array(m_cut_hi),
        "a_bound_sl_eps1_hu": a_bound_sl_eps1_hu,
        "a_bound_sl_eps1_chen": a_bound_sl_eps1_chen,
        "a_bound_sl_eps01_hu": a_bound_sl_eps01_hu,
        "eps_sl_max_hu": np.array(eps_sl_max_hu),
        "eps_sl_max_chen": np.array(eps_sl_max_chen),
        "m_panel_b": m_panel_b,
        "alpha_cassini": alpha_cassini,
        "alpha_triple": alpha_triple,
        "alpha_pta_fdm1": alpha_pta_fdm1_masked,
        "alpha_pta_fdm1e4": alpha_pta_fdm1e4_masked,
        "psi_env": psi_env,
        "psi_kr_fdm1": psi_kr_fdm1,
    }


# =============================================================================
# Plotting Functions (300 DPI Publication Figures)
# =============================================================================

def plot_fig1_orf_pta_sim(
    sim_hd: Dict[str, np.ndarray],
    sim_st: Dict[str, np.ndarray],
    sim_mass: Dict[str, np.ndarray],
    sim_mono: Dict[str, np.ndarray],
    sl_data: Dict[str, np.ndarray],
    p_vecs: np.ndarray,
    out_path: str = "uitf_v05a_fig1_orf_pta_sim.png",
) -> None:
    r"""Generate 2x2 publication figure: theoretical ORFs, 67-pulsar sim, residuals, SL shielding."""
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
    })

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.2), dpi=300)
    ax_a, ax_b, ax_c, ax_d = axes.flat

    # --- Panel (a): Theoretical ORF family ---
    z_deg = np.linspace(0.5, 180.0, 240)
    z_rad = np.radians(z_deg)
    ax_a.plot(z_deg, gamma_hd_analytic(z_rad), color="#1f4e79", lw=2.3, label="GR Tensor (TT / Hellings-Downs)")
    ax_a.plot(z_deg, gamma_st_analytic(z_rad), color="#c0392b", lw=2.2, ls="--",
              label=r"Conformal $\Phi_T$ ($\beta_g=1$, massless ST)")
    ax_a.plot(z_deg, gamma_conformal_analytic(z_rad, beta_g=0.65), color="#d97706", lw=2.0, ls="-.",
              label=r"Conformal $\Phi_T$ (massive, $\beta_g=0.65$)")
    ax_a.plot(z_deg, gamma_conformal_analytic(z_rad, beta_g=0.0), color="#6c3483", lw=2.0, ls=":",
              label=r"Conformal $\Phi_T$ ($\beta_g \to 0$, Monopole)")
    ax_a.axhline(0.0, color="gray", lw=0.8)
    ax_a.axvspan(55, 115, color="#1f4e79", alpha=0.08, label="HD negative-dip discriminator")
    ax_a.set_xlim(0, 180)
    ax_a.set_ylim(-0.22, 0.64)
    ax_a.set_xlabel(r"Pulsar-pair angular separation $\zeta$ [deg]")
    ax_a.set_ylabel(r"Overlap Reduction Function $\Gamma(\zeta)$")
    ax_a.set_title(r"(a) Exact ORF Signatures: GR vs. Covariant $\Phi_T$ Regimes")
    ax_a.grid(True, alpha=0.25)
    ax_a.legend(loc="upper right", framealpha=0.94)

    # --- Panel (b): Synthetic N_p = 67 PTA Binned Cross-Correlation Reconstruction ---
    z_dense = np.linspace(0.5, 180.0, 200)
    ax_b.plot(z_dense, gamma_hd_analytic(np.radians(z_dense)), color="#1f4e79", lw=1.6, alpha=0.85)
    ax_b.plot(z_dense, gamma_st_analytic(np.radians(z_dense)), color="#c0392b", lw=1.6, ls="--", alpha=0.85)
    b_eff_m = float(sim_mass["beta_eff"])
    ax_b.plot(z_dense, gamma_conformal_analytic(np.radians(z_dense), beta_g=b_eff_m),
              color="#d97706", lw=1.6, ls="-.", alpha=0.85)

    ax_b.fill_between(
        sim_hd["bin_centers_deg"],
        sim_hd["binned_mean"] - sim_hd["binned_std_single"],
        sim_hd["binned_mean"] + sim_hd["binned_std_single"],
        color="#1f4e79", alpha=0.14, label=r"HD 1-realization cosmic+noise $1\sigma$"
    )
    ax_b.errorbar(
        sim_hd["bin_centers_deg"] - 1.8, sim_hd["binned_mean"], yerr=sim_hd["binned_sem"],
        fmt="o", ms=4.8, color="#1f4e79", capsize=2.5, lw=1.2,
        label=r"Sim. GR HD (40-real. mean $\pm$ SEM)"
    )
    ax_b.errorbar(
        sim_st["bin_centers_deg"], sim_st["binned_mean"], yerr=sim_st["binned_sem"],
        fmt="s", ms=4.5, color="#c0392b", capsize=2.5, lw=1.2,
        label=r"Sim. $\Phi_T$ ST ($m_\Phi=0$)"
    )
    ax_b.errorbar(
        sim_mass["bin_centers_deg"] + 1.8, sim_mass["binned_mean"], yerr=sim_mass["binned_sem"],
        fmt="^", ms=4.8, color="#d97706", capsize=2.5, lw=1.2,
        label=rf"Sim. $\Phi_T$ massive ($\beta_{{\mathrm{{eff}}}}={b_eff_m:.2f}$)"
    )
    ax_b.axhline(0.0, color="gray", lw=0.8)
    ax_b.set_xlim(0, 180)
    ax_b.set_ylim(-0.30, 0.62)
    ax_b.set_xlabel(r"Pair-averaged bin angle $\bar{\zeta}$ [deg] ($N_p=67$, 2211 pairs)")
    ax_b.set_ylabel(r"Reconstructed cross-correlation $\hat{\Gamma}(\zeta)$")
    ax_b.set_title(r"(b) Synthetic 67-Pulsar PTA Reconstruction ($T=16\,$yr)")
    ax_b.grid(True, alpha=0.25)
    ax_b.legend(loc="lower right", framealpha=0.94, fontsize=7.6)

    # --- Panel (c): Sample Time-Domain Residuals at zeta ~ 82 deg ---
    cos_mat = np.clip(p_vecs @ p_vecs.T, -1.0, 1.0)
    zeta_deg_mat = np.degrees(np.arccos(cos_mat))
    np.fill_diagonal(zeta_deg_mat, -999.0)
    idx_flat = int(np.argmin(np.abs(zeta_deg_mat - 82.0)))
    i82, j82 = divmod(idx_flat, p_vecs.shape[0])
    z_pair_deg = zeta_deg_mat[i82, j82]

    t_yr = sim_hd["t_yr"]
    r_hd_i = sim_hd["sample_residuals_ns"][i82]
    r_hd_j = sim_hd["sample_residuals_ns"][j82]
    r_st_i = sim_st["sample_residuals_ns"][i82]
    r_st_j = sim_st["sample_residuals_ns"][j82]

    offset = 900.0
    ax_c.plot(t_yr, r_hd_i + offset, color="#1f4e79", lw=1.2, label=f"GR HD: PSR {i82} (+{int(offset)} ns)")
    ax_c.plot(t_yr, r_hd_j + offset, color="#5dade2", lw=1.2, ls="--", label=f"GR HD: PSR {j82} (+{int(offset)} ns)")
    ax_c.plot(t_yr, r_st_i - offset, color="#c0392b", lw=1.2, label=rf"$\Phi_T$ ST: PSR {i82} (-{int(offset)} ns)")
    ax_c.plot(t_yr, r_st_j - offset, color="#f1948a", lw=1.2, ls="--", label=rf"$\Phi_T$ ST: PSR {j82} (-{int(offset)} ns)")
    ax_c.axhline(+offset, color="#1f4e79", lw=0.5, alpha=0.4)
    ax_c.axhline(-offset, color="#c0392b", lw=0.5, alpha=0.4)
    ax_c.set_xlim(0.0, 16.0)
    ax_c.set_xlabel(r"Observation epoch $t$ [yr]")
    ax_c.set_ylabel(r"Timing residual $\Delta t_{\mathrm{PTA}}(t)$ [ns] (offset)")
    ax_c.set_title(rf"(c) Time-Domain Residuals at $\zeta = {z_pair_deg:.1f}^\circ$ (HD dip vs. $\Phi_T$ ST)")
    ax_c.grid(True, alpha=0.25)
    ax_c.legend(loc="upper right", ncol=2, fontsize=7.2, framealpha=0.94)

    # --- Panel (d): Conformal Shielding vs SL Finite-Distance Blow-Up ---
    xL = sl_data["xL_grid"]
    ax_d.loglog(xL, sl_data["gamma_sl"], color="#8e44ad", lw=2.3,
                label=r"Isolated SL ($\Gamma_{aa} \to \frac{3\pi}{8} x_L$)")
    ax_d.loglog(xL, sl_data["mixed_eps_030"], color="#e74c3c", lw=1.8, ls="--",
                label=r"Non-conformal $\Phi_T$ ($\epsilon_{\mathrm{SL}}=0.30$)")
    ax_d.loglog(xL, sl_data["mixed_eps_010"], color="#e67e22", lw=1.8, ls="-.",
                label=r"Non-conformal $\Phi_T$ ($\epsilon_{\mathrm{SL}}=0.10$)")
    ax_d.loglog(xL, sl_data["mixed_eps_003"], color="#2e86c1", lw=1.8, ls=":",
                label=r"Non-conformal $\Phi_T$ ($\epsilon_{\mathrm{SL}}=0.03$)")
    ax_d.loglog(xL, sl_data["gamma_conf"], color="#1e8449", lw=2.3,
                label=r"Pure Conformal $\Phi_T$ ($\epsilon_{\mathrm{SL}}=0$, shielded)")

    xL_typ = float(sl_data["xL_pta_typ"])
    g_typ = float(sl_data["gamma_sl_typ"])
    ax_d.axvline(xL_typ, color="black", lw=1.1, ls="--", alpha=0.65)
    ax_d.scatter([xL_typ], [g_typ], color="#8e44ad", s=45, zorder=5)
    ax_d.annotate(
        rf"PTA ($L=1\,$kpc, $10\,$nHz)" + "\n" + rf"$x_L \approx {xL_typ:.0f}$, $\sqrt{{\Gamma_{{aa}}}} \approx {math.sqrt(g_typ):.0f}\times$",
        xy=(xL_typ, g_typ), xytext=(xL_typ * 0.045, g_typ * 0.22),
        arrowprops=dict(arrowstyle="->", color="black", lw=1.0),
        fontsize=7.8, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="gray", alpha=0.94),
    )
    ax_d.set_xlim(1.0, 1.2e4)
    ax_d.set_ylim(0.1, 2.5e4)
    ax_d.set_xlabel(r"Dimensionless pulsar distance $x_L = 2\pi f L / c$")
    ax_d.set_ylabel(r"Autocorrelation response $\Gamma_{aa}(x_L)$")
    ax_d.set_title(r"(d) Conformal Shielding vs. SL Amplification ($\epsilon_{\mathrm{SL}} \neq 0$)")
    ax_d.grid(True, which="both", alpha=0.22)
    ax_d.legend(loc="upper left", framealpha=0.94, fontsize=7.6)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_falsification_map(
    fmap: Dict[str, np.ndarray],
    out_path: str = "uitf_v05a_fig2_falsification_map.png",
) -> None:
    r"""Generate 1x2 publication figure: 2D Falsification Exclusion Maps for Layer-II Phi_T."""
    plt.rcParams.update({
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 7.8,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
    })

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13.2, 5.4), dpi=300)

    # --- Panel (a): Stochastic Wave Amplitude A_Phi vs. Scalar Mass m_Phi ---
    m_a = fmap["m_panel_a"]
    m_cut_lo = float(fmap["m_cut_lo_ev"])
    m_cut_hi = float(fmap["m_cut_hi_ev"])

    ax_a.axvspan(m_cut_hi, 1.0e-21, color="#7f8c8d", alpha=0.28, label=r"Evanescent PTA cutoff ($f_m > 60\,$nHz)")
    ax_a.axvline(m_cut_lo, color="#566573", lw=1.1, ls=":")
    ax_a.axvline(m_cut_hi, color="#2c3e50", lw=1.4, ls="--")

    ax_a.fill_between(m_a, CHEN24_A_ST_90HI, 1.0e-13, where=(m_a <= m_cut_hi),
                      color="#c0392b", alpha=0.22, label="NG15 ST 90% ceiling (Chen+24)")
    ax_a.axhline(CHEN24_A_ST_90HI, color="#c0392b", lw=1.5, ls="--")

    ax_a.axhspan(NG15_A_GWB_LO, NG15_A_GWB_HI, color="#1f4e79", alpha=0.18,
                 label=r"NG15 observed GWB ($2.4^{+0.7}_{-0.6}\times 10^{-15}$)")
    ax_a.axhline(NG15_A_GWB, color="#1f4e79", lw=1.6, ls="-")

    ax_a.fill_between(m_a, HU25_A_SL_95, 1.0e-13, where=(m_a <= m_cut_hi),
                      color="#8e44ad", alpha=0.09)
    ax_a.plot(m_a[m_a <= m_cut_hi], fmap["a_bound_sl_eps01_hu"][m_a <= m_cut_hi],
              color="#d35400", lw=1.8, ls="-.",
              label=r"NG15 SL kill-line if $\epsilon_{\mathrm{SL}}=0.10$ (Hu+25)")
    ax_a.plot(m_a[m_a <= m_cut_hi], fmap["a_bound_sl_eps1_chen"][m_a <= m_cut_hi],
              color="#9b59b6", lw=1.5, ls=":",
              label=r"NG15 SL 95% UL, $\epsilon_{\mathrm{SL}}=1$ (Chen+24)")
    ax_a.plot(m_a[m_a <= m_cut_hi], fmap["a_bound_sl_eps1_hu"][m_a <= m_cut_hi],
              color="#6c3483", lw=2.2, ls="-",
              label=r"NG15 SL 95% UL, $\epsilon_{\mathrm{SL}}=1$ (Hu+25)")

    ax_a.text(
        1.15e-23, 5.0e-16,
        "SURVIVING WINDOW\n(Pure conformal $\\epsilon_{\\mathrm{SL}}=0$:\nsubdominant ST/massive $\\Phi_T$\nbelow NG15 GWB ceiling)",
        fontsize=7.6, color="#145a32", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#eafaf1", ec="#1e8449", alpha=0.95),
        zorder=8,
    )
    ax_a.text(
        1.4e-25, 7.5e-16,
        r"NON-CONFORMAL ($\epsilon_{\mathrm{SL}} \gtrsim 0.01\text{-}0.03$) EXCLUDED",
        fontsize=7.5, color="#6c3483", fontweight="bold",
    )
    ax_a.text(
        m_cut_lo * 1.12, 7.0e-18, r"$f_m = 2\,$nHz", rotation=90,
        fontsize=7.5, color="#566573", va="bottom",
    )
    ax_a.text(
        m_cut_hi * 1.12, 7.0e-18, r"$f_m = 60\,$nHz", rotation=90,
        fontsize=7.5, color="#2c3e50", va="bottom",
    )

    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_xlim(1.0e-25, 1.0e-21)
    ax_a.set_ylim(5.0e-18, 5.0e-14)
    ax_a.set_xlabel(r"Scalar field mass $m_\Phi$ [eV]")
    ax_a.set_ylabel(r"Characteristic strain amplitude $A_\Phi(f_{\mathrm{ref}}=1\,\mathrm{yr}^{-1})$")
    ax_a.set_title(r"(a) Stochastic $\Phi_T$ Background: PTA Polarization Falsification Gate")
    ax_a.grid(True, which="both", alpha=0.22)
    ax_a.legend(loc="lower left", framealpha=0.95, fontsize=7.2)

    # --- Panel (b): Universal Conformal Coupling |alpha| vs. Mass m_Phi ---
    m_b = fmap["m_panel_b"]
    ax_b.fill_between(m_b, fmap["alpha_cassini"], 1.0, color="#c0392b", alpha=0.18,
                      label=r"Cassini PPN ($|\alpha| \leq 3.4\times 10^{-3}$, Bertotti+03)")
    ax_b.loglog(m_b, fmap["alpha_cassini"], color="#c0392b", lw=2.0)

    ax_b.fill_between(m_b, fmap["alpha_triple"], fmap["alpha_cassini"],
                      where=(fmap["alpha_triple"] < fmap["alpha_cassini"]),
                      color="#e67e22", alpha=0.22,
                      label=r"PSR J0337+1715 ($|\alpha| \leq 1.9\times 10^{-3}$, Voisin+20)")
    ax_b.loglog(m_b, fmap["alpha_triple"], color="#d35400", lw=1.7, ls="--")

    valid1 = np.isfinite(fmap["alpha_pta_fdm1"])
    ax_b.fill_between(m_b[valid1], fmap["alpha_pta_fdm1"][valid1], 1.0,
                      color="#1f4e79", alpha=0.22,
                      label=r"PTA coherent ($f_{\mathrm{DM}}=1$, EPTA/NG15 benchmark)")
    ax_b.loglog(m_b[valid1], fmap["alpha_pta_fdm1"][valid1], color="#1f4e79", lw=2.1)

    valid2 = np.isfinite(fmap["alpha_pta_fdm1e4"])
    ax_b.loglog(m_b[valid2], fmap["alpha_pta_fdm1e4"][valid2], color="#2980b9", lw=1.7, ls="-.",
                label=r"PTA coherent ($f_{\mathrm{DM}}=10^{-4}$ subdominant halo)")

    ax_b.axvspan(m_cut_lo, m_cut_hi, color="#27ae60", alpha=0.07)
    ax_b.text(
        4.0e-23, 2.5e-10,
        "PTA band\n(2-60 nHz)", fontsize=7.6, color="#1e8449", ha="center",
    )
    ax_b.text(
        1.8e-21, 5.0e-8,
        "ALLOWED REGION\n(Universal unscreened $\\alpha$:\nbelow Cassini/J0337 wall;\nbelow PTA wedge if $f_{\\mathrm{DM}}>0$)",
        fontsize=7.6, color="#145a32", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="#eafaf1", ec="#1e8449", alpha=0.95),
        zorder=8,
    )
    ax_b.text(
        2.5e-21, 1.8e-2,
        r"GW170817: $|c_T/c - 1| \leq 3\times 10^{-15}$" + "\n" + r"$\Rightarrow$ disformal $|B\,\dot{\Phi}_T^2| \lesssim 10^{-15}$",
        fontsize=7.5, color="#7b241c",
        bbox=dict(boxstyle="round,pad=0.28", fc="#fdedec", ec="#c0392b", alpha=0.96),
        zorder=10,
    )

    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_xlim(1.0e-25, 1.0e-16)
    ax_b.set_ylim(1.0e-10, 2.0e-1)
    ax_b.set_xlabel(r"Scalar field mass $m_\Phi$ [eV]")
    ax_b.set_ylabel(r"Universal conformal coupling $|\alpha|$")
    ax_b.set_title(r"(b) Unscreened Coupling $|\alpha|$: Solar System, Triple Pulsar & PTA Bounds")
    ax_b.grid(True, which="both", alpha=0.22)
    ax_b.legend(loc="lower right", framealpha=0.95, fontsize=7.2)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# Main Execution & Reproducible Export
# =============================================================================

def main() -> None:
    t0 = time.perf_counter()
    print("=" * 84)
    print("UITF v0.5a PTA SIMULATION & FALSIFICATION BOUNDS ENGINE")
    print("=" * 84)

    p_vecs, dists_kpc = generate_sky_pulsars(n_pulsars=67, seed=2026)

    print("[1/4] Running 67-pulsar PTA time-series & ORF reconstruction (4 regimes x 40 reals)...")
    sim_hd = simulate_pta_regime(p_vecs, mode="TT", mass_ev=0.0, n_realizations=40, seed=101)
    sim_st = simulate_pta_regime(p_vecs, mode="ST", mass_ev=0.0, n_realizations=40, seed=202)
    sim_mass = simulate_pta_regime(p_vecs, mode="CONFORMAL", mass_ev=1.6e-23, n_realizations=40, seed=303)
    sim_mono = simulate_pta_regime(p_vecs, mode="MONOPOLE", mass_ev=0.0, n_realizations=40, seed=404)

    print("[2/4] Computing exact finite-distance SL amplification vs. conformal shielding...")
    sl_data = compute_sl_amplification_curves()

    print("[3/4] Computing 2D falsification exclusion maps (NG15 + EPTA + Cassini + GW170817)...")
    fmap = compute_falsification_maps()

    print("[4/4] Saving uitf_v05a_results.npz and 300 DPI publication figures...")
    np.savez(
        "uitf_v05a_results.npz",
        p_vecs=p_vecs,
        dists_kpc=dists_kpc,
        bin_centers_deg=sim_hd["bin_centers_deg"],
        hd_mean=sim_hd["binned_mean"],
        hd_std_single=sim_hd["binned_std_single"],
        hd_sem=sim_hd["binned_sem"],
        hd_theory=sim_hd["gamma_theory_bins"],
        st_mean=sim_st["binned_mean"],
        st_std_single=sim_st["binned_std_single"],
        st_sem=sim_st["binned_sem"],
        st_theory=sim_st["gamma_theory_bins"],
        mass_beta_eff=sim_mass["beta_eff"],
        mass_mean=sim_mass["binned_mean"],
        mass_std_single=sim_mass["binned_std_single"],
        mass_sem=sim_mass["binned_sem"],
        mass_theory=sim_mass["gamma_theory_bins"],
        mono_mean=sim_mono["binned_mean"],
        mono_std_single=sim_mono["binned_std_single"],
        mono_sem=sim_mono["binned_sem"],
        xL_grid=sl_data["xL_grid"],
        gamma_sl=sl_data["gamma_sl"],
        gamma_conf=sl_data["gamma_conf"],
        mixed_eps_003=sl_data["mixed_eps_003"],
        mixed_eps_010=sl_data["mixed_eps_010"],
        mixed_eps_030=sl_data["mixed_eps_030"],
        xL_pta_typ=sl_data["xL_pta_typ"],
        amp_gain_sl_typ=sl_data["amp_gain_sl_typ"],
        m_panel_a=fmap["m_panel_a"],
        m_cut_lo_ev=fmap["m_cut_lo_ev"],
        m_cut_hi_ev=fmap["m_cut_hi_ev"],
        eps_sl_max_hu=fmap["eps_sl_max_hu"],
        eps_sl_max_chen=fmap["eps_sl_max_chen"],
        m_panel_b=fmap["m_panel_b"],
        alpha_cassini=fmap["alpha_cassini"],
        alpha_triple=fmap["alpha_triple"],
        alpha_pta_fdm1=fmap["alpha_pta_fdm1"],
        alpha_pta_fdm1e4=fmap["alpha_pta_fdm1e4"],
    )

    plot_fig1_orf_pta_sim(sim_hd, sim_st, sim_mass, sim_mono, sl_data, p_vecs)
    plot_fig2_falsification_map(fmap)

    hd_rec_err = float(np.max(np.abs(sim_hd["binned_mean"] - sim_hd["gamma_theory_bins"]) / sim_hd["binned_sem"]))
    st_rec_err = float(np.max(np.abs(sim_st["binned_mean"] - sim_st["gamma_theory_bins"]) / sim_st["binned_sem"]))
    ms_rec_err = float(np.max(np.abs(sim_mass["binned_mean"] - sim_mass["gamma_theory_bins"]) / sim_mass["binned_sem"]))
    mix_err = float(sl_data["mixed_formula_rel_err"])

    assert mix_err < 1.0e-12, f"Mixed-mode analytic formula check failed: {mix_err}"

    print("\n" + "=" * 84)
    print("QUANTITATIVE SUMMARY & FALSIFICATION GATE REPORT (UITF v0.5a)")
    print("=" * 84)
    print(f"PTA Array: N_p = 67 pulsars (2211 pairs), T = 16.0 yr, A_ref = {NG15_A_GWB:.1e}, sigma_w = 100 ns")
    print(f"Unbiased ensemble recovery (max |mean - theory| / SEM across 10 bins):")
    print(f"  GR HD              : {hd_rec_err:.2f} sigma   | Single-real <chi2>: HD={float(sim_hd['chi2_single_vs_hd']):.1f}, ST={float(sim_hd['chi2_single_vs_st']):.1f}, Mono={float(sim_hd['chi2_single_vs_mono']):.1f}")
    print(f"  Conformal ST (m=0) : {st_rec_err:.2f} sigma   | Single-real <chi2>: HD={float(sim_st['chi2_single_vs_hd']):.1f}, ST={float(sim_st['chi2_single_vs_st']):.1f}, Mono={float(sim_st['chi2_single_vs_mono']):.1f}")
    print(f"  Massive Conf Phi_T : {ms_rec_err:.2f} sigma   | m_Phi=1.6e-23 eV (f_m=3.87 nHz), beta_eff={float(sim_mass['beta_eff']):.3f}")
    print(f"  Monopole (b_g->0)  : Single-real <chi2>: HD={float(sim_mono['chi2_single_vs_hd']):.1f}, ST={float(sim_mono['chi2_single_vs_st']):.1f}, Mono={float(sim_mono['chi2_single_vs_mono']):.1f}")
    print("-" * 84)
    print("CONFORMAL SHIELDING & SL AMPLIFICATION:")
    print(f"  Mixed-mode closed-form vs 2D quad @ xL=300 : rel_err = {mix_err:.3e}  [VERIFIED]")
    print(f"  Typical PTA (L=1 kpc, f=10 nHz)            : x_L = {float(sl_data['xL_pta_typ']):.1f}, Gamma_SL_aa = {float(sl_data['gamma_sl_typ']):.1f}, sqrt(Gamma_SL) = {float(sl_data['amp_gain_sl_typ']):.1f}x")
    print(f"  Physical explanation of NG15 SL limit      : A_GWB / sqrt(Gamma_SL) = {NG15_A_GWB / float(sl_data['amp_gain_sl_typ']):.2e} vs Hu+25 UL = {HU25_A_SL_95:.2e}")
    print(f"  Max non-conformal leakage at A=2.4e-15     : |eps_SL| <= {float(fmap['eps_sl_max_hu']):.3f} (Hu+25) / <= {float(fmap['eps_sl_max_chen']):.3f} (Chen+24)")
    print("-" * 84)
    print("EMPIRICAL FALSIFICATION WALLS:")
    print(f"  PTA propagating cutoff mass (2-60 nHz)     : partial at {float(fmap['m_cut_lo_ev']):.2e} eV, full evanescent > {float(fmap['m_cut_hi_ev']):.2e} eV")
    print(f"  Cassini PPN (unscreened, m << 1.3e-18 eV)  : |alpha| <= {CASSINI_ALPHA_MAX:.2e}")
    print(f"  PSR J0337+1715 triple pulsar               : |alpha| <= {TRIPLE_PULSAR_ALPHA_MAX:.2e}")
    idx_23 = int(np.argmin(np.abs(fmap["m_panel_b"] - 1.0e-23)))
    print(f"  PTA coherent halo @ m=1e-23 eV (f_DM=1)    : |alpha| <= {fmap['alpha_pta_fdm1'][idx_23]:.2e}")
    print(f"  PTA coherent halo @ m=1e-23 eV (f_DM=1e-4) : |alpha| <= {fmap['alpha_pta_fdm1e4'][idx_23]:.2e}")
    print(f"  GW170817 / GRB 170817A disformal wall      : |c_T/c - 1| <= {GW170817_CT_MAX:.1e}")
    print("-" * 84)
    print(f"DONE in {time.perf_counter() - t0:.2f} s | Saved: uitf_v05a_results.npz, fig1, fig2")
    print("=" * 84)


if __name__ == "__main__":
    main()
