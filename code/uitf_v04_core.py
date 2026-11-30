r"""
UITF v0.4 - Core Engine (1. és 2. lépés): IQDC lokális koherenciakontroll
Kizárólag az S (0. indexű) qubitre ható kontrollmechanizmusok zárt, nem-Markov
H_0(lambda) = H_broad + lambda * H_EE környezetben:
  1. Folytonos spin-locking / Zeno-puffer: H_ctrl = Omega * sigma_x^(S)
  2. Szimmetrikus pulzusos CPMG (Dynamical Decoupling): pi-pulzusok P_x = -i * sigma_x^(S)
Tartalmazza a pointer-kapacitásra normált rekord-redundanciát (R_rec) és 5 unit tesztet.
"""

import numpy as np
import qutip as qt

from uitf_v03_core import (
    op_on_qubit,
    build_initial_state,
    build_broadcasting_hamiltonian,
    vn_entropy_bits,
)
from uitf_v03_stress import (
    build_env_scrambling_hamiltonian,
    analyze_pure_state_fast,
)

# Reprodukálható inhomogén csatolások (egyeznek a v0.3 specifikációval)
INHOM_COUPLINGS_5 = [1.00, 0.83, 1.19, 0.67, 1.37]


# =============================================================================
# 1. ÁLLAPOTOK, POINTER-KAPACITÁS ÉS HŰSÉG (FIDELITY)
# =============================================================================

def pointer_entropy_bits(psi_S: qt.Qobj) -> float:
    """Az S kezdeti állapot Z-pointer-bázisbeli klasszikus kapacitása H_ptr [bit]."""
    vec = psi_S.full().ravel()
    probs = np.abs(vec) ** 2
    probs = probs[probs > 1e-12]
    return float(-np.sum(probs * np.log2(probs)))


def build_arbitrary_initial_state(n_env: int) -> tuple[qt.Qobj, qt.Qobj, float]:
    """
    Általános, nem-sajátállapot tesztvektor S-en (mindhárom Bloch-komponens nem nulla):
    |psi_arb>_S = cos(0.3*pi)|0> + exp(i*pi/3)*sin(0.3*pi)|1>, H_ptr ~ 0.930 bit.
    Visszatérés: (psi0_global, psi_S, H_ptr)
    """
    psi_S = (
        np.cos(0.3 * np.pi) * qt.basis(2, 0)
        + np.exp(1j * np.pi / 3.0) * np.sin(0.3 * np.pi) * qt.basis(2, 1)
    ).unit()
    psi_E = [qt.basis(2, 0) for _ in range(n_env)]
    psi0 = qt.tensor([psi_S] + psi_E)
    return psi0, psi_S, pointer_entropy_bits(psi_S)


def build_plus_initial_state(n_env: int) -> tuple[qt.Qobj, qt.Qobj, float]:
    """Standard v0.3 |+>_S kezdeti állapot egységes interfésszel."""
    psi_S = (qt.basis(2, 0) + qt.basis(2, 1)).unit()
    psi0 = build_initial_state(n_env)
    return psi0, psi_S, pointer_entropy_bits(psi_S)


def state_fidelity_S(state: qt.Qobj, psi_S_target: qt.Qobj) -> float:
    """Lokális állapothűség F(t) = <psi_S_target | rho_S(t) | psi_S_target> in [0, 1]."""
    rho_S = state.ptrace(0)
    proj = psi_S_target * psi_S_target.dag()
    return float(np.clip(np.real(qt.expect(proj, rho_S)), 0.0, 1.0))


def analyze_iqdc_state(
    psi: qt.Qobj,
    psi_S_init: qt.Qobj,
    n_env: int,
    delta: float = 0.1,
    max_subsets: int = 999,
) -> dict:
    """
    Teljes UITF v0.4 metrika-kiértékelés egy tiszta globális állapotra.
    A v0.3 relatív metrikák mellett számolja:
      - F: állapothűség
      - A_rec = chi / H_ptr (hamis kis-szivárgásos riasztások kiszűrésére)
      - R_rec: szigorú rekord-redundancia A_rec >= 1 - delta alapon
    """
    base = analyze_pure_state_fast(psi, n_env=n_env, delta=delta, max_subsets=max_subsets)
    H_ptr = pointer_entropy_bits(psi_S_init)
    F = state_fidelity_S(psi, psi_S_init)

    A_rec = (base["chi"] / H_ptr) if H_ptr > 1e-9 else np.zeros_like(base["chi"])
    R_rec = 0.0
    if H_ptr > 1e-9:
        for m in range(1, n_env + 1):
            if A_rec[m] >= 1.0 - delta:
                R_rec = n_env / m
                break

    base["F"] = F
    base["H_ptr"] = H_ptr
    base["A_rec"] = A_rec
    base["R_rec"] = R_rec
    return base


# =============================================================================
# 2. EGZAKT SZAKASZOS IQDC PROPAGÁTOROK (EXPM, LOKÁLIS KONTROLL S-EN)
# =============================================================================

def _step_expm(H: qt.Qobj, psi: qt.Qobj, dt: float) -> qt.Qobj:
    """Egzakt unitér lépés exp(-i * H * dt) |psi>."""
    if dt <= 1e-15:
        return psi
    return (-1j * H * dt).expm() * psi


def evolve_uncontrolled(H0: qt.Qobj, psi0: qt.Qobj, tlist: np.ndarray) -> list[qt.Qobj]:
    """Kontroll nélküli (szabad) egzakt unitér időfejlődés."""
    states = []
    t_curr = 0.0
    psi_curr = psi0.copy()
    for t_next in tlist:
        psi_curr = _step_expm(H0, psi_curr, float(t_next) - t_curr)
        t_curr = float(t_next)
        states.append(psi_curr)
    return states


def evolve_spin_locking(
    H0: qt.Qobj,
    psi0: qt.Qobj,
    tlist: np.ndarray,
    n_env: int,
    omega: float,
    t_on: float,
    t_off: float,
) -> list[qt.Qobj]:
    """
    IQDC Mód 1 — Folytonos lokális spin-locking / Zeno-puffer:
    H(t) = H0 + Omega * sigma_x^(S) ha t in [t_on, t_off), különben H0.
    Pontos szakaszhatár-vágással (nincs diszkontinuitási ODE hiba).
    """
    H_ctrl = omega * op_on_qubit(qt.sigmax(), 0, 1 + n_env)
    H_active = H0 + H_ctrl

    states = []
    t_curr = 0.0
    psi_curr = psi0.copy()

    for t_target in tlist:
        t_target = float(t_target)
        # Belső szakaszhatárok (t_on, t_off) begyűjtése (t_curr, t_target) között
        splits = [t_curr]
        for b in (t_on, t_off):
            if t_curr + 1e-14 < b < t_target - 1e-14:
                splits.append(b)
        splits.append(t_target)

        for a, b in zip(splits[:-1], splits[1:]):
            mid = 0.5 * (a + b)
            H_seg = H_active if (t_on <= mid < t_off and t_off > t_on) else H0
            psi_curr = _step_expm(H_seg, psi_curr, b - a)

        t_curr = t_target
        states.append(psi_curr)

    return states


def evolve_cpmg(
    H0: qt.Qobj,
    psi0: qt.Qobj,
    tlist: np.ndarray,
    n_env: int,
    n_pulses: int,
    t_on: float,
    t_off: float,
) -> list[qt.Qobj]:
    """
    IQDC Mód 2 — Szimmetrikus pulzusos CPMG (Dynamical Decoupling):
    n_pulses db lokális pi-impulzus P_x = -i * sigma_x^(S) a [t_on, t_off] ablakban,
    t_j = t_on + (j + 0.5) * tau időpontokban (tau = (t_off - t_on) / n_pulses).
    n_pulses = 1 esetén egzakt Hahn-echo-t valósít meg!
    """
    if n_pulses <= 0 or t_off <= t_on:
        return evolve_uncontrolled(H0, psi0, tlist)

    P_x = -1j * op_on_qubit(qt.sigmax(), 0, 1 + n_env)
    tau = (t_off - t_on) / n_pulses
    pulse_times = [t_on + (j + 0.5) * tau for j in range(n_pulses)]

    states = []
    t_curr = 0.0
    psi_curr = psi0.copy()
    p_idx = 0

    for t_target in tlist:
        t_target = float(t_target)
        while p_idx < n_pulses and pulse_times[p_idx] <= t_target + 1e-12:
            tp = pulse_times[p_idx]
            psi_curr = _step_expm(H0, psi_curr, tp - t_curr)
            psi_curr = P_x * psi_curr
            t_curr = tp
            p_idx += 1

        psi_curr = _step_expm(H0, psi_curr, t_target - t_curr)
        t_curr = t_target
        states.append(psi_curr)

    return states


# =============================================================================
# 3. KALIBRÁCIÓS UNIT TESZTEK (5 ELLENŐRZÉS)
# =============================================================================

def run_v04_unit_tests():
    n_env = 5
    n_total = 1 + n_env
    T_buf = 2.0
    print("=" * 72)
    print("UITF v0.4 (IQDC) — KALIBRÁCIÓS UNIT TESZTEK")
    print("=" * 72)

    H_inhom = build_broadcasting_hamiltonian(n_env, couplings=INHOM_COUPLINGS_5)
    H_EE = build_env_scrambling_hamiltonian(n_env, seed=101)
    H_nm = H_inhom + 0.2 * H_EE  # Valós, nem-Markov kölcsönható fürdő

    psi0_plus, psiS_plus, _ = build_plus_initial_state(n_env)
    psi0_arb, psiS_arb, Hptr_arb = build_arbitrary_initial_state(n_env)

    # TESZT 1: Egzakt expm propagátor vs. QuTiP mesolve egyezés
    st_expm = evolve_uncontrolled(H_nm, psi0_plus, np.array([0.0, T_buf]))[-1]
    st_me = qt.mesolve(H_nm, psi0_plus, [0.0, T_buf], options={"atol": 1e-11, "rtol": 1e-9}).states[-1]
    overlap = abs(st_expm.overlap(st_me))
    assert abs(1.0 - overlap) < 1e-8, f"Propagátor eltérés: 1 - overlap = {1.0 - overlap}"
    print(f"[OK] Teszt 1 (expm vs. mesolve):     1 - |<expm|me>| = {abs(1.0 - overlap):.2e}")

    # TESZT 2: Szigorú lokalitási őr — [H_ctrl, O_E] = 0 és [P_x, O_E] = 0 minden E qubiten
    H_ctrl = op_on_qubit(qt.sigmax(), 0, n_total)
    P_x = -1j * H_ctrl
    max_comm = 0.0
    for k in range(1, n_total):
        for pauli in (qt.sigmax(), qt.sigmay(), qt.sigmaz()):
            op_E = op_on_qubit(pauli, k, n_total)
            max_comm = max(max_comm, (H_ctrl * op_E - op_E * H_ctrl).norm())
            max_comm = max(max_comm, (P_x * op_E - op_E * P_x).norm())
    assert max_comm < 1e-12, f"Lokalitás sérült! max_comm={max_comm}"
    print(f"[OK] Teszt 2 (Lokalitási őr S-en):   max ||[C, O_E]|| = {max_comm:.2e}")

    # TESZT 3: Egzakt CPMG lecsatolás lambda=0 inhomogén fürdőben, ÁLTALÁNOS |psi_arb> állapoton
    st_free_arb = evolve_uncontrolled(H_inhom, psi0_arb, np.array([0.0, T_buf]))[-1]
    st_cpmg_arb = evolve_cpmg(H_inhom, psi0_arb, np.array([0.0, T_buf]), n_env, n_pulses=8, t_on=0.0, t_off=T_buf)[-1]
    m_free_arb = analyze_iqdc_state(st_free_arb, psiS_arb, n_env)
    m_cpmg_arb = analyze_iqdc_state(st_cpmg_arb, psiS_arb, n_env)
    assert m_free_arb["S_S"] > 0.85, f"Kontroll nélkül dekoherálódnia kellene: S_S={m_free_arb['S_S']}"
    assert m_cpmg_arb["S_S"] < 1e-10 and m_cpmg_arb["F"] > 1.0 - 1e-10 and m_cpmg_arb["R_rec"] == 0.0
    print(
        f"[OK] Teszt 3 (CPMG @ lam=0, arb):    "
        f"Free(S_S={m_free_arb['S_S']:.3f}, F={m_free_arb['F']:.3f}, R_rec={m_free_arb['R_rec']:.2f}) -> "
        f"CPMG(S_S={m_cpmg_arb['S_S']:.1e}, F={m_cpmg_arb['F']:.6f}, R_rec={m_cpmg_arb['R_rec']:.1f})"
    )

    # TESZT 4: Nem-Markov fürdő (lambda=0.2) füstteszt (t = T_buf = 2.0)
    st_free_nm = evolve_uncontrolled(H_nm, psi0_plus, np.array([0.0, T_buf]))[-1]
    st_sl_nm = evolve_spin_locking(H_nm, psi0_plus, np.array([0.0, T_buf]), n_env, omega=20.0, t_on=0.0, t_off=T_buf)[-1]
    st_cp_nm_p = evolve_cpmg(H_nm, psi0_plus, np.array([0.0, T_buf]), n_env, n_pulses=16, t_on=0.0, t_off=T_buf)[-1]
    st_cp_nm_a = evolve_cpmg(H_nm, psi0_arb, np.array([0.0, T_buf]), n_env, n_pulses=16, t_on=0.0, t_off=T_buf)[-1]

    m_f = analyze_iqdc_state(st_free_nm, psiS_plus, n_env)
    m_sl = analyze_iqdc_state(st_sl_nm, psiS_plus, n_env)
    m_cp_p = analyze_iqdc_state(st_cp_nm_p, psiS_plus, n_env)
    m_cp_a = analyze_iqdc_state(st_cp_nm_a, psiS_arb, n_env)

    assert m_sl["F"] > 0.95 and m_sl["R_rec"] == 0.0
    assert m_cp_p["F"] > 0.98 and m_cp_p["R_rec"] == 0.0
    assert m_cp_a["F"] > 0.98 and m_cp_a["R_rec"] == 0.0
    print(f"[OK] Teszt 4 (Non-Markov lam=0.2, T_buf={T_buf}):")
    print(f"       Kontroll nélkül (|+>):   S_S={m_f['S_S']:.3f}, F={m_f['F']:.3f}, A_rec(0.2)={m_f['A_rec'][1]:.3f}, R_rec={m_f['R_rec']:.2f}")
    print(f"       Spin-Locking Om=20 (|+>):S_S={m_sl['S_S']:.3f}, F={m_sl['F']:.4f}, A_rec(0.2)={m_sl['A_rec'][1]:.4f}, R_rec={m_sl['R_rec']:.1f}")
    print(f"       CPMG Np=16 (|+>):        S_S={m_cp_p['S_S']:.3f}, F={m_cp_p['F']:.4f}, A_rec(0.2)={m_cp_p['A_rec'][1]:.4f}, R_rec={m_cp_p['R_rec']:.1f}")
    print(f"       CPMG Np=16 (|psi_arb>):  S_S={m_cp_a['S_S']:.3f}, F={m_cp_a['F']:.4f}, A_rec(0.2)={m_cp_a['A_rec'][1]:.4f}, R_rec={m_cp_a['R_rec']:.1f}")

    # TESZT 5: Globális unitaritás ellenőrzés kontroll alatt is
    max_SG = max(m_f["S_global"], m_sl["S_global"], m_cp_p["S_global"], m_cp_a["S_global"])
    assert max_SG < 1e-11
    print(f"[OK] Teszt 5 (Globális unitaritás):  max S_G = {max_SG:.2e}")
    print("=" * 72)
    print("Minden v0.4 IQDC kalibrációs teszt zöld. Mehet a 3. lépés!")


if __name__ == "__main__":
    run_v04_unit_tests()
