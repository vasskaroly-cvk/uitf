r"""
UITF v0.3 - 4. lépés: Falszifikációs stressztesztek
  A) Rekord-erózió: H(lambda) = H_broad + lambda * H_EE (N=5, t in [0, 2*pi])
  B) Skálázási törvény: N = 3..7 környezeti qubit (4..8 qubit összesen)
Használja a Zwolak-Zurek komplementaritási tételt tiszta állapotokra (unit-teszttel igazolva).
"""

import itertools
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import qutip as qt

from uitf_v03_core import (
    op_on_qubit,
    build_initial_state,
    build_broadcasting_hamiltonian,
    build_scrambling_hamiltonian,
    vn_entropy_bits,
    holevo_info_qubit_S,
    analyze_state,
)


def build_env_scrambling_hamiltonian(n_env: int, seed: int = 101) -> qt.Qobj:
    """
    Kizárólag a környezeten (E_1..E_N) belül ható kaotikus Hamilton-operátor.
    S rendszerrel (0. qubit) szigorúan kommutál: [H_EE, O_S] = 0.
    """
    rng = np.random.default_rng(seed)
    n_total = 1 + n_env
    H_EE = 0 * qt.tensor([qt.qeye(2)] * n_total)

    sx = [op_on_qubit(qt.sigmax(), i, n_total) for i in range(n_total)]
    sy = [op_on_qubit(qt.sigmay(), i, n_total) for i in range(n_total)]
    sz = [op_on_qubit(qt.sigmaz(), i, n_total) for i in range(n_total)]

    for i in range(1, n_total):
        hx, hz = rng.normal(0.0, 1.0, size=2)
        H_EE += hx * sx[i] + hz * sz[i]
        for j in range(i + 1, n_total):
            J = rng.normal(0.0, 1.0 / np.sqrt(n_env))
            H_EE += J * (sx[i] * sx[j] + sy[i] * sy[j] + sz[i] * sz[j])
    return H_EE


def analyze_pure_state_fast(
    psi: qt.Qobj,
    n_env: int,
    delta: float = 0.1,
    max_subsets: int = 12,
    seed: int = 0,
) -> dict:
    """
    Gyors, egzakt elemző tiszta globális állapotokra (S_global = 0).
    A chi(S:F_bar) = S(rho_S) - D(S:F) komplementaritási tétel miatt csak m <= N//2
    mátrixokat kell optimalizálni (8 qubitnél is max 8x8-as mátrix!).
    """
    S_global = vn_entropy_bits(psi)
    assert S_global < 1e-8, f"Nem tiszta globális állapot: S_global={S_global}"

    rho_S = psi.ptrace(0)
    S_S = vn_entropy_bits(rho_S)

    I_mean = np.zeros(n_env + 1)
    chi_mean = np.zeros(n_env + 1)
    D_mean = np.zeros(n_env + 1)
    A_mean = np.zeros(n_env + 1)

    if S_S > 1e-9:
        I_mean[n_env] = 2.0 * S_S
        chi_mean[n_env] = S_S
        D_mean[n_env] = S_S
        A_mean[n_env] = 1.0

    env_indices = list(range(1, n_env + 1))

    for m in range(1, n_env // 2 + 1):
        all_subs = list(itertools.combinations(env_indices, m))
        if len(all_subs) > max_subsets:
            rng = np.random.default_rng(seed + m)
            chosen = rng.choice(len(all_subs), size=max_subsets, replace=False)
            subsets = [all_subs[i] for i in chosen]
        else:
            subsets = all_subs

        I_l, chi_l, D_l, A_l = [], [], [], []
        Ic_l, chic_l, Dc_l, Ac_l = [], [], [], []

        for sub in subsets:
            rho_SF = psi.ptrace([0] + list(sub))
            S_SF = vn_entropy_bits(rho_SF)
            chi, S_F = holevo_info_qubit_S(rho_SF)

            I_val = max(0.0, S_S + S_F - S_SF)
            D_val = max(0.0, I_val - chi)
            A_val = (chi / S_S) if S_S > 1e-9 else 0.0

            I_l.append(I_val)
            chi_l.append(chi)
            D_l.append(D_val)
            A_l.append(A_val)

            # Komplementer fragmens F_bar = E \ F (méret: n_env - m)
            I_c = max(0.0, 2.0 * S_S - I_val)
            chi_c = max(0.0, S_S - D_val)
            D_c = max(0.0, S_S - chi)
            A_c = (chi_c / S_S) if S_S > 1e-9 else 0.0

            Ic_l.append(I_c)
            chic_l.append(chi_c)
            Dc_l.append(D_c)
            Ac_l.append(A_c)

        I_mean[m] = np.mean(I_l)
        chi_mean[m] = np.mean(chi_l)
        D_mean[m] = np.mean(D_l)
        A_mean[m] = np.mean(A_l)

        m_c = n_env - m
        if m_c != m:
            I_mean[m_c] = np.mean(Ic_l)
            chi_mean[m_c] = np.mean(chic_l)
            D_mean[m_c] = np.mean(Dc_l)
            A_mean[m_c] = np.mean(Ac_l)

    R_delta = 0.0
    if S_S > 1e-9:
        for m in range(1, n_env + 1):
            if A_mean[m] >= 1.0 - delta:
                R_delta = n_env / m
                break

    return {
        "S_global": S_global,
        "S_S": S_S,
        "I": I_mean,
        "chi": chi_mean,
        "D": D_mean,
        "A": A_mean,
        "R_delta": R_delta,
    }


def verify_fast_engine():
    """Unit teszt: a komplementaritási gyorsítás egzaktul egyezik-e a brute-force motorral?"""
    n_env = 5
    psi0 = build_initial_state(n_env)
    H_scr = build_scrambling_hamiltonian(n_env, seed=42)
    psi_t = qt.mesolve(H_scr, psi0, [0.0, 5.0]).states[-1]

    ref = analyze_state(psi_t, n_env=n_env)
    fast = analyze_pure_state_fast(psi_t, n_env=n_env, max_subsets=999)

    max_err_A = float(np.max(np.abs(ref["A"] - fast["A"])))
    max_err_D = float(np.max(np.abs(ref["D"] - fast["D"])))
    assert max_err_A < 1e-3 and max_err_D < 1e-3, f"Eltérés! err_A={max_err_A}, err_D={max_err_D}"
    print(f"[OK] Komplementaritási motor ellenőrizve: max |dA|={max_err_A:.2e}, max |dD|={max_err_D:.2e}\n")


def run_stress_A_record_erosion(delta: float = 0.1) -> dict:
    """Stresszteszt A: Rekord-erózió H(lambda) = H_broad + lambda * H_EE alatt (N=5)."""
    print("--- STRESSZTESZT A: Rekord-erózió (H_broad + lambda * H_EE, N=5) ---")
    t0 = time.perf_counter()
    n_env = 5
    tlist = np.linspace(0.0, 2.0 * np.pi, 49)
    psi0 = build_initial_state(n_env)

    H_broad = build_broadcasting_hamiltonian(n_env, couplings=[1.0] * n_env)
    H_EE = build_env_scrambling_hamiltonian(n_env, seed=101)
    lambdas = [0.0, 0.2, 0.6, 1.5]

    out = {"t": tlist, "lambdas": lambdas, "curves": {}}
    for lam in lambdas:
        H = H_broad + lam * H_EE
        states = qt.mesolve(H, psi0, tlist, options={"atol": 1e-10, "rtol": 1e-8}).states

        S_S = np.zeros(len(tlist))
        R_d = np.zeros(len(tlist))
        A1 = np.zeros(len(tlist))
        for i, st in enumerate(states):
            m = analyze_pure_state_fast(st, n_env=n_env, delta=delta, max_subsets=999)
            S_S[i] = m["S_S"]
            R_d[i] = m["R_delta"]
            A1[i] = m["A"][1]

        out["curves"][lam] = {"S_S": S_S, "R_delta": R_d, "A1": A1}
        late = tlist >= 3.0
        print(
            f"  lambda={lam:4.1f} | csúcs R_d={np.max(R_d):.2f} (t={tlist[np.argmax(R_d)]:.2f}) | "
            f"késői avg R_d (t>=3)={np.mean(R_d[late]):.2f} | késői avg A(0.2)={np.mean(A1[late]):.3f}"
        )
    print(f"Stresszteszt A kész ({time.perf_counter() - t0:.1f} s).\n")
    return out


def run_stress_B_scaling(delta: float = 0.1) -> dict:
    """Stresszteszt B: R_delta(N) és A(m=1) skálázása N = 3..7 környezeti qubitre."""
    print("--- STRESSZTESZT B: Skálázási törvény (N = 3..7, azaz 4..8 qubit) ---")
    t0 = time.perf_counter()

    N_list = [3, 4, 5, 6, 7]
    base_couplings = [1.00, 0.83, 1.19, 0.67, 1.37, 0.74, 1.28]
    t_eval = [0.0, 2.5, 3.5, 4.5, 5.5, 6.2]

    res = {
        "N": np.array(N_list),
        "hom_R": [],
        "inhom_R_avg": [], "inhom_R_max": [], "inhom_A1": [],
        "scr_R_avg": [], "scr_R_max": [], "scr_A1": [],
    }

    print(f"{'N (tot)':<8} | {'Hom R_d':<7} | {'Inhom avg/max R_d':<17} | {'Inhom A(m=1)':<12} | {'Scr avg/max R_d':<15} | {'Scr A(m=1)':<10}")
    print("-" * 82)

    for N in N_list:
        psi0 = build_initial_state(N)

        # 1) Homogén csúcs (t = pi/4) - elméleti felső korlát R_delta = N
        H_hom = build_broadcasting_hamiltonian(N, couplings=[1.0] * N)
        st_hom = qt.mesolve(H_hom, psi0, [0.0, np.pi / 4.0]).states[-1]
        m_hom = analyze_pure_state_fast(st_hom, n_env=N, delta=delta, max_subsets=12)

        # 2) Inhomogén Broadcasting (késői időátlag)
        H_inhom = build_broadcasting_hamiltonian(N, couplings=base_couplings[:N])
        sts_inhom = qt.mesolve(H_inhom, psi0, t_eval, options={"atol": 1e-9, "rtol": 1e-7}).states[1:]
        in_R, in_A1 = [], []
        for k, st in enumerate(sts_inhom):
            mk = analyze_pure_state_fast(st, n_env=N, delta=delta, max_subsets=12, seed=10 * k)
            in_R.append(mk["R_delta"])
            in_A1.append(mk["A"][1])

        # 3) Globális Scrambling (késői időátlag)
        H_scr = build_scrambling_hamiltonian(N, seed=42)
        sts_scr = qt.mesolve(H_scr, psi0, t_eval, options={"atol": 1e-9, "rtol": 1e-7}).states[1:]
        sc_R, sc_A1 = [], []
        for k, st in enumerate(sts_scr):
            mk = analyze_pure_state_fast(st, n_env=N, delta=delta, max_subsets=12, seed=20 * k)
            sc_R.append(mk["R_delta"])
            sc_A1.append(mk["A"][1])

        res["hom_R"].append(m_hom["R_delta"])
        res["inhom_R_avg"].append(float(np.mean(in_R)))
        res["inhom_R_max"].append(float(np.max(in_R)))
        res["inhom_A1"].append(float(np.mean(in_A1)))
        res["scr_R_avg"].append(float(np.mean(sc_R)))
        res["scr_R_max"].append(float(np.max(sc_R)))
        res["scr_A1"].append(float(np.mean(sc_A1)))

        print(
            f"{N} ({N+1}q)  | {m_hom['R_delta']:<7.2f} | "
            f"{np.mean(in_R):5.2f} / {np.max(in_R):5.2f}     | {np.mean(in_A1):<12.3f} | "
            f"{np.mean(sc_R):5.2f} / {np.max(sc_R):5.2f}   | {np.mean(sc_A1):<10.3f}"
        )

    print(f"\nStresszteszt B kész ({time.perf_counter() - t0:.1f} s).")
    return res


def plot_stress_results(stress_A: dict, stress_B: dict, delta: float):
    """3. ábra: Rekord-erózió (A) és N-skálázási törvény (B)."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6), dpi=300)
    t = stress_A["t"]
    colors = {0.0: "#1f77b4", 0.2: "#ff7f0e", 0.6: "#2ca02c", 1.5: "#d62728"}
    styles = {0.0: "--", 0.2: "-", 0.6: "-", 1.5: "-"}

    # Bal felső: A1(t) rekord-erózió
    ax = axes[0, 0]
    for lam in stress_A["lambdas"]:
        c = stress_A["curves"][lam]
        ax.plot(t, c["A1"], styles[lam], color=colors[lam], lw=2.0, label=rf"$\lambda = {lam}$")
    ax.axhline(1.0 - delta, color="black", ls=":", alpha=0.6, lw=1.1)
    ax.set_title(r"A1) Rekord-erózió $H_{EE}$ hatására: $\mathcal{A}(f_O=0.2;\, t)$", fontsize=10.5)
    ax.set_xlabel(r"Időparaméter $t$")
    ax.set_ylabel(r"$\mathcal{A}(S \mid m_O=1)$")
    ax.set_ylim(-0.05, 1.08)
    ax.set_xlim(0.0, 2.0 * np.pi)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper right")

    # Bal alsó: R_delta(t) rekord-erózió
    ax = axes[1, 0]
    for lam in stress_A["lambdas"]:
        c = stress_A["curves"][lam]
        ax.step(t, c["R_delta"], where="mid", ls=styles[lam], color=colors[lam], lw=1.9, label=rf"$\lambda = {lam}$")
    ax.set_title(r"A2) Redundancia $R_\delta(t)$ elhalása környezeti keveredésnél", fontsize=10.5)
    ax.set_xlabel(r"Időparaméter $t$")
    ax.set_ylabel(rf"$R_\delta$ ($\delta={delta}$)")
    ax.set_ylim(-0.2, 5.4)
    ax.set_yticks([0, 1, 2, 3, 4, 5])
    ax.set_xlim(0.0, 2.0 * np.pi)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper right")

    # Jobb felső: R_delta(N) skálázás
    N = stress_B["N"]
    ax = axes[0, 1]
    ax.plot(N, stress_B["hom_R"], "o--", lw=1.8, color="#1f77b4", label=r"Hom. Broad. csúcs ($R_\delta = N$)")
    ax.plot(N, stress_B["inhom_R_max"], "D:", lw=1.6, color="#ff7f0e", alpha=0.75, label="Inhom. Broad. max (késői)")
    ax.plot(N, stress_B["inhom_R_avg"], "D-", lw=2.2, color="#ff7f0e", label="Inhom. Broad. átlag (késői)")
    ax.plot(N, stress_B["scr_R_avg"], "s-", lw=2.2, color="crimson", label="Globális Scrambling átlag")
    ax.set_title(r"B1) Skálázási törvény: $R_\delta(N)$ növekedése vs. szaturációja", fontsize=10.5)
    ax.set_xlabel(r"Környezeti qubitek száma $N$ ($N+1$ qubit össz.)")
    ax.set_ylabel(rf"Redundancia $R_\delta$ ($\delta={delta}$)")
    ax.set_xticks(N)
    ax.set_ylim(0.5, 7.5)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.2, loc="upper left")

    # Jobb alsó: A(m=1) egyetlen környezeti qubit hozzáférhetősége N függvényében
    ax = axes[1, 1]
    ax.plot(N, stress_B["inhom_A1"], "D-", lw=2.2, color="#ff7f0e", label=r"Inhom. Broad. $\mathcal{A}(m_O=1)$")
    ax.plot(N, stress_B["scr_A1"], "s-", lw=2.2, color="crimson", label=r"Scrambling $\mathcal{A}(m_O=1)$")
    ax.axhline(0.577, color="#ff7f0e", ls=":", alpha=0.6, lw=1.2, label=r"Elméleti aszimptota ($\approx 0.577$)")
    ax.set_title(r"B2) Egyetlen környezeti qubit információtartalma ($f_O = 1/N$)", fontsize=10.5)
    ax.set_xlabel(r"Környezeti qubitek száma $N$")
    ax.set_ylabel(r"Átlagos $\mathcal{A}(S \mid m_O=1)$")
    ax.set_xticks(N)
    ax.set_ylim(-0.04, 0.85)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, loc="center right")

    fig.suptitle("UITF v0.3 — Falszifikációs stressztesztek: Rekord-erózió (A) és N-skálázás (B)", fontsize=12, y=0.995)
    fig.tight_layout()
    fig.savefig("uitf_v03_fig3_stress.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("\nElmentve: uitf_v03_fig3_stress.png")


def main():
    verify_fast_engine()
    stress_A = run_stress_A_record_erosion(delta=0.1)
    stress_B = run_stress_B_scaling(delta=0.1)
    plot_stress_results(stress_A, stress_B, delta=0.1)


if __name__ == "__main__":
    main()
