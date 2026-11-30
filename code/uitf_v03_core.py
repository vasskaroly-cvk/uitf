"""
UITF v0.3 - Core Engine (1. és 2. lépés)
6 qubites (1 rendszer + 5 környezet) zárt kvantumrendszer:
- Broadcasting (spin-star) vs. Scrambling (kaotikus spin-üveg) Hamilton-operátorok
- Bázisfüggetlen Holevo-információ (chi), diszkord (D), hozzáférhetőség (A) és redundancia (R_delta)
- Kalibrációs unit tesztek (unitaritás, Bell, GHZ, analitikus t=pi/4 pont)
"""

import itertools
import numpy as np
import scipy.optimize as opt
import qutip as qt


# =============================================================================
# 1. ALAP OPERÁTOROK ÉS HAMILTON-MODELLEK
# =============================================================================

def op_on_qubit(op: qt.Qobj, idx: int, n_total: int) -> qt.Qobj:
    """Egyetlen qubitre ható operátor beágyazása az n_total qubites Hilbert-térbe."""
    ops = [qt.qeye(2)] * n_total
    ops[idx] = op
    return qt.tensor(ops)


def build_initial_state(n_env: int) -> qt.Qobj:
    r"""
    Alacsony entrópiájú kezdeti szorzatállapot (4. alapelv):
    |Psi(0)> = |+>_S \otimes |0>^{\otimes n_env}
    """
    psi_S = (qt.basis(2, 0) + qt.basis(2, 1)).unit()
    psi_E = [qt.basis(2, 0) for _ in range(n_env)]
    return qt.tensor([psi_S] + psi_E)


def build_broadcasting_hamiltonian(n_env: int, couplings=None) -> qt.Qobj:
    r"""
    Modell A (Broadcasting / IRK): Tiszta defázisoló spin-csillag modell.
    H = sigma_z^(S) \otimes sum_k g_k sigma_x^(E_k)
    """
    n_total = 1 + n_env
    if couplings is None:
        couplings = [1.0] * n_env
    assert len(couplings) == n_env, "A csatolások száma egyezzen meg n_env értékével!"

    sz_S = op_on_qubit(qt.sigmaz(), 0, n_total)
    H = 0 * qt.tensor([qt.qeye(2)] * n_total)
    for k, g_k in enumerate(couplings, start=1):
        sx_Ek = op_on_qubit(qt.sigmax(), k, n_total)
        H += g_k * (sz_S * sx_Ek)
    return H


def build_scrambling_hamiltonian(n_env: int, seed: int = 42) -> qt.Qobj:
    """
    Modell B (Scrambling / tiszta LIH): Teljesen csatolt random Heisenberg + lokális mezők.
    Minden triviális szimmetriát (Z2, teljes S_z) megtör -> gyors nem-lokális keveredés.
    """
    rng = np.random.default_rng(seed)
    n_total = 1 + n_env
    H = 0 * qt.tensor([qt.qeye(2)] * n_total)

    sx = [op_on_qubit(qt.sigmax(), i, n_total) for i in range(n_total)]
    sy = [op_on_qubit(qt.sigmay(), i, n_total) for i in range(n_total)]
    sz = [op_on_qubit(qt.sigmaz(), i, n_total) for i in range(n_total)]

    for i in range(n_total):
        hx, hz = rng.normal(0.0, 1.0, size=2)
        H += hx * sx[i] + hz * sz[i]
        for j in range(i + 1, n_total):
            J = rng.normal(0.0, 1.0 / np.sqrt(n_total))
            H += J * (sx[i] * sx[j] + sy[i] * sy[j] + sz[i] * sz[j])
    return H


# =============================================================================
# 2. METRIKA-MOTOR (I, chi, D, A, R_delta)
# =============================================================================

def vn_entropy_bits(rho, tol: float = 1e-12) -> float:
    """Von Neumann-entrópia 2-es alapú logaritmussal (bitben), kerekítési zaj ellen védve."""
    if isinstance(rho, qt.Qobj):
        if rho.isket:
            return 0.0
        mat = rho.full()
    else:
        mat = np.asarray(rho)

    # Kényszerített hermiticitás numerikus zaj ellen
    mat = 0.5 * (mat + mat.conj().T)
    evals = np.linalg.eigvalsh(mat)
    evals = evals[evals > tol]
    if evals.size == 0:
        return 0.0
    return float(-np.sum(evals * np.log2(evals)))


def holevo_info_qubit_S(rho_SF: qt.Qobj) -> tuple[float, float]:
    """
    Bázisfüggetlen klasszikus (Holevo) információ chi(S:F_O) = max_{Pi_S} [S(rho_F) - sum_i p_i S(rho_{F|i})].
    Feltételezi, hogy az S rendszer a 0-s indexű 2-dimenziós qubit.
    Visszatérés: (chi, S_F)
    """
    mat = rho_SF.full()
    d_tot = mat.shape[0]
    assert d_tot % 2 == 0, "S rendszer dimenziója 2 kell legyen."
    d_F = d_tot // 2

    # Blokk-felbontás S (dim 2) és F_O (dim d_F) mentén
    M = mat.reshape(2, d_F, 2, d_F)
    rho00, rho01 = M[0, :, 0, :], M[0, :, 1, :]
    rho10, rho11 = M[1, :, 0, :], M[1, :, 1, :]

    rho_F = rho00 + rho11
    S_F = vn_entropy_bits(rho_F)

    def cond_entropy(params) -> float:
        theta, phi = params
        ct = np.cos(theta / 2.0)
        st = np.sin(theta / 2.0)
        eip = np.exp(1j * phi)

        # Ortogonális rank-1 projektor bázis S Bloch-gömbjén
        basis = [(ct, eip * st), (st, -eip * ct)]
        H_cond = 0.0
        for u0, u1 in basis:
            tilde = (
                (np.conj(u0) * u0) * rho00
                + (np.conj(u0) * u1) * rho01
                + (np.conj(u1) * u0) * rho10
                + (np.conj(u1) * u1) * rho11
            )
            p = float(np.real(np.trace(tilde)))
            if p > 1e-12:
                H_cond += p * vn_entropy_bits(tilde / p)
        return H_cond

    # Durva rács-keresés a félgömbön (lokális minimumok elkerülésére), Z-bázist (theta=0) beleértve
    best_params = (0.0, 0.0)
    best_val = cond_entropy(best_params)

    thetas = np.linspace(0.15, np.pi / 2.0, 6)
    phis = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    for th in thetas:
        for ph in phis:
            val = cond_entropy((th, ph))
            if val < best_val:
                best_val = val
                best_params = (th, ph)

    # Finomítás Nelder-Mead módszerrel
    res = opt.minimize(
        cond_entropy,
        x0=np.array(best_params),
        method="Nelder-Mead",
        options={"xatol": 1e-4, "fatol": 1e-6, "maxiter": 200},
    )
    min_H_cond = min(best_val, float(res.fun))
    chi = max(0.0, S_F - min_H_cond)
    return chi, S_F


def analyze_state(state: qt.Qobj, n_env: int, delta: float = 0.1) -> dict:
    """
    Egy teljes globális állapot (ket vagy sűrűségmátrix) kiértékelése az UITF v0.2 metrikáival.
    Minden m_O = 0..n_env horizontméretre átlagolja az összes (n_env alatt m_O) fragmenst.
    """
    S_global = vn_entropy_bits(state)
    rho_S = state.ptrace(0)
    S_S = vn_entropy_bits(rho_S)

    f_vals = [m / n_env for m in range(n_env + 1)]
    I_mean = np.zeros(n_env + 1)
    chi_mean = np.zeros(n_env + 1)
    D_mean = np.zeros(n_env + 1)
    A_mean = np.zeros(n_env + 1)

    env_indices = list(range(1, n_env + 1))

    for m in range(1, n_env + 1):
        subsets = list(itertools.combinations(env_indices, m))
        I_list, chi_list, D_list, A_list = [], [], [], []

        for sub in subsets:
            rho_SF = state.ptrace([0] + list(sub))
            S_SF = vn_entropy_bits(rho_SF)
            chi, S_F = holevo_info_qubit_S(rho_SF)

            I_val = max(0.0, S_S + S_F - S_SF)
            D_val = max(0.0, I_val - chi)
            A_val = (chi / S_S) if S_S > 1e-9 else 0.0

            # Biztonsági őr: diszkord nem lehet negatív numerikus hibán túl
            assert I_val - chi >= -1e-5, f"Fizikailag lehetetlen: chi ({chi}) > I ({I_val})"

            I_list.append(I_val)
            chi_list.append(chi)
            D_list.append(D_val)
            A_list.append(A_val)

        I_mean[m] = np.mean(I_list)
        chi_mean[m] = np.mean(chi_list)
        D_mean[m] = np.mean(D_list)
        A_mean[m] = np.mean(A_list)

    # Szigorú diszkrét redundancia (Eq. 8-9): R_delta = N / m_delta <= N
    R_delta = 0.0
    m_delta = None
    if S_S > 1e-9:
        for m in range(1, n_env + 1):
            if A_mean[m] >= 1.0 - delta:
                m_delta = m
                R_delta = n_env / m_delta
                break

    return {
        "S_global": S_global,
        "S_S": S_S,
        "f": np.array(f_vals),
        "I": I_mean,
        "chi": chi_mean,
        "D": D_mean,
        "A": A_mean,
        "m_delta": m_delta,
        "R_delta": R_delta,
    }


# =============================================================================
# 3. KALIBRÁCIÓS UNIT TESZTEK (MŰSZERELLENŐRZÉS)
# =============================================================================

def run_sanity_checks():
    print(f"QuTiP verzió: {qt.__version__}")
    print("-" * 60)

    # TESZT 1: Tiszta szorzatállapot (0/0 védelem és 0 entrópia)
    n_env = 5
    psi0 = build_initial_state(n_env)
    res0 = analyze_state(psi0, n_env)
    assert res0["S_global"] < 1e-10 and res0["S_S"] < 1e-10
    assert np.allclose(res0["A"], 0.0) and res0["R_delta"] == 0.0
    print("[OK] Teszt 1 (Szorzatállapot): S_G=0, S_S=0, A=0, R_delta=0")

    # TESZT 2: Bell-állapot (n_env=1) -> I=2, chi=1, D=1, A=1
    bell = (qt.tensor(qt.basis(2, 0), qt.basis(2, 0)) +
            qt.tensor(qt.basis(2, 1), qt.basis(2, 1))).unit()
    res_bell = analyze_state(bell, n_env=1)
    assert np.isclose(res_bell["I"][1], 2.0, atol=1e-4)
    assert np.isclose(res_bell["chi"][1], 1.0, atol=1e-4)
    assert np.isclose(res_bell["D"][1], 1.0, atol=1e-4)
    assert np.isclose(res_bell["A"][1], 1.0, atol=1e-4)
    print("[OK] Teszt 2 (Bell-pár): I=2.0, chi=1.0, D=1.0, A=1.0")

    # TESZT 3: 6-qubites GHZ állapot (ideális klasszikus rekord-plató)
    zero_all = qt.tensor([qt.basis(2, 0)] * 6)
    one_all = qt.tensor([qt.basis(2, 1)] * 6)
    ghz = (zero_all + one_all).unit()
    res_ghz = analyze_state(ghz, n_env=5)
    assert np.allclose(res_ghz["A"][1:], 1.0, atol=1e-4)
    assert np.allclose(res_ghz["D"][1:5], 0.0, atol=1e-4)
    assert np.isclose(res_ghz["D"][5], 1.0, atol=1e-4)  # Globális koherencia megmarad!
    assert res_ghz["R_delta"] == 5.0
    print("[OK] Teszt 3 (6-qubit GHZ): A(m>=1)=1.0, D(m<5)=0.0, D(m=5)=1.0, R_delta=5.0")

    # TESZT 4: Broadcasting Hamilton-evolúció az analitikus t = pi/4 pontban
    H_broad = build_broadcasting_hamiltonian(n_env=5, couplings=[1.0] * 5)
    evo_b = qt.mesolve(H_broad, psi0, [0.0, np.pi / 4.0])
    res_b = analyze_state(evo_b.states[-1], n_env=5)
    assert res_b["S_global"] < 1e-10
    assert np.allclose(res_b["A"][1:], 1.0, atol=1e-3)
    assert res_b["R_delta"] == 5.0
    print(f"[OK] Teszt 4 (Broadcasting @ t=pi/4): S_G={res_b['S_global']:.1e}, "
          f"A={np.round(res_b['A'], 3)}, R_delta={res_b['R_delta']}")

    # TESZT 5: Gyors Scrambling füstteszt (t = 5.0)
    H_scr = build_scrambling_hamiltonian(n_env=5, seed=42)
    evo_s = qt.mesolve(H_scr, psi0, [0.0, 5.0])
    res_s = analyze_state(evo_s.states[-1], n_env=5)
    assert res_s["S_global"] < 1e-10
    print(f"[OK] Teszt 5 (Scrambling @ t=5.0):   S_G={res_s['S_global']:.1e}, "
          f"S_S={res_s['S_S']:.3f}, A={np.round(res_s['A'], 3)}, R_delta={res_s['R_delta']}")
    print("-" * 60)
    print("Minden kalibrációs teszt zöld. A mérőműszer megbízható.")


if __name__ == "__main__":
    run_sanity_checks()
