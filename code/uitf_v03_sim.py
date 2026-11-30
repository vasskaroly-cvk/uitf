"""
UITF v0.3 - 3. lépés: Időfejlődés szimuláció és vizualizáció
Három zárt 6-qubites (1+5) rezsim összehasonlítása t in [0, 2*pi] tartományon:
  1. Homogén Broadcasting (ideális IRK + egzakt Poincaré-rekurrencia)
  2. Inhomogén Broadcasting (realisztikusabb, defázisolt rekurrencia)
  3. Globális Scrambling (tiszta LIH: magas S_S, de alacsony R_delta)
"""

import time
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Headless mentés, nem blokkolja a terminált
import matplotlib.pyplot as plt
import qutip as qt

from uitf_v03_core import (
    build_initial_state,
    build_broadcasting_hamiltonian,
    build_scrambling_hamiltonian,
    analyze_state,
)


def run_time_evolution(
    name: str,
    H: qt.Qobj,
    psi0: qt.Qobj,
    tlist: np.ndarray,
    n_env: int,
    delta: float = 0.1,
) -> dict:
    """Unitér időfejlődés és az UITF metrikák kiszámítása minden időpontban."""
    t0 = time.perf_counter()
    print(f"[{name}] mesolve futtatása ({len(tlist)} időpont)...", flush=True)

    # QuTiP 5 dict options; nagy pontosság a szigorú unitaritás érdekében
    res_evo = qt.mesolve(H, psi0, tlist, options={"atol": 1e-10, "rtol": 1e-8})

    n_t = len(tlist)
    S_global = np.zeros(n_t)
    S_S = np.zeros(n_t)
    I_arr = np.zeros((n_t, n_env + 1))
    chi_arr = np.zeros((n_t, n_env + 1))
    D_arr = np.zeros((n_t, n_env + 1))
    A_arr = np.zeros((n_t, n_env + 1))
    R_delta = np.zeros(n_t)

    for idx, state in enumerate(res_evo.states):
        metrics = analyze_state(state, n_env=n_env, delta=delta)
        S_global[idx] = metrics["S_global"]
        S_S[idx] = metrics["S_S"]
        I_arr[idx] = metrics["I"]
        chi_arr[idx] = metrics["chi"]
        D_arr[idx] = metrics["D"]
        A_arr[idx] = metrics["A"]
        R_delta[idx] = metrics["R_delta"]

        if (idx + 1) % 12 == 0 or idx == n_t - 1:
            print(
                f"  -> {idx + 1:2d}/{n_t} (t={tlist[idx]:.2f}): "
                f"S_S={S_S[idx]:.3f}, A(f=0.2)={A_arr[idx, 1]:.3f}, "
                f"R_delta={R_delta[idx]:.2f}",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    print(f"[{name}] kész ({elapsed:.1f} s). Max |S_global| = {np.max(S_global):.2e}\n")

    return {
        "name": name,
        "t": tlist,
        "f": np.linspace(0.0, 1.0, n_env + 1),
        "S_global": S_global,
        "S_S": S_S,
        "I": I_arr,
        "chi": chi_arr,
        "D": D_arr,
        "A": A_arr,
        "R_delta": R_delta,
    }


def plot_profiles(res_hom: dict, res_inhom: dict, res_scr: dict, delta: float):
    """1. ábra: Horizont-profilok (I, chi, D és A(f_O) összevetés)."""
    t = res_hom["t"]
    f = res_hom["f"]

    # Snapshot indexek kiválasztása
    idx_hom = 6  # Egzakt t = pi/4
    idx_inhom = int(np.argmax(res_inhom["A"][1:, 1])) + 1  # Legjobb 1-qubites hozzáférés
    idx_scr = len(t) - 1  # Késői, jól kevert állapot (t = 2*pi)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=300)

    # Panel A: Homogén Broadcasting @ t = pi/4
    ax = axes[0]
    ax.plot(f, res_hom["I"][idx_hom], "o-", lw=2, label=r"$I(S:F_O)$ (teljes)")
    ax.plot(f, res_hom["chi"][idx_hom], "s--", lw=2, label=r"$\chi(S:F_O)$ (Holevo)")
    ax.plot(f, res_hom["D"][idx_hom], "^:", lw=2, label=r"$\mathcal{D}(S:F_O)$ (diszkord)")
    ax.axhline(1.0, color="gray", ls="-.", alpha=0.5, lw=1)
    ax.set_title(
        rf"A) Homogén Broadcasting ($t=\pi/4$, $R_\delta={res_hom['R_delta'][idx_hom]:.2f}$)",
        fontsize=10.5,
    )
    ax.set_xlabel(r"Horizontméret $f_O = m_O / N$")
    ax.set_ylabel("Információ [bit]")
    ax.set_ylim(-0.08, 2.15)
    ax.set_xticks(f)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper left")

    # Panel B: Globális Scrambling @ t = 2*pi
    ax = axes[1]
    ax.plot(f, res_scr["I"][idx_scr], "o-", lw=2, label=r"$I(S:F_O)$ (teljes)")
    ax.plot(f, res_scr["chi"][idx_scr], "s--", lw=2, label=r"$\chi(S:F_O)$ (Holevo)")
    ax.plot(f, res_scr["D"][idx_scr], "^:", lw=2, label=r"$\mathcal{D}(S:F_O)$ (diszkord)")
    ax.axvline(0.5, color="crimson", ls=":", alpha=0.6, lw=1.2, label=r"$f_O = 0.5$")
    ax.set_title(
        rf"B) Globális Scrambling ($t=2\pi$, $R_\delta={res_scr['R_delta'][idx_scr]:.2f}$)",
        fontsize=10.5,
    )
    ax.set_xlabel(r"Horizontméret $f_O = m_O / N$")
    ax.set_ylim(-0.08, 2.15)
    ax.set_xticks(f)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.5, loc="upper left")

    # Panel C: Normalizált Hozzáférhetőség A(f_O) közvetlen összevetése
    ax = axes[2]
    ax.plot(
        f, res_hom["A"][idx_hom], "o-", lw=2.2,
        label=rf"Hom. Broad. ($t=\pi/4$, $R_\delta={res_hom['R_delta'][idx_hom]:.2f}$)",
    )
    ax.plot(
        f, res_inhom["A"][idx_inhom], "D--", lw=2.0,
        label=rf"Inhom. Broad. ($t={t[idx_inhom]:.2f}$, $R_\delta={res_inhom['R_delta'][idx_inhom]:.2f}$)",
    )
    ax.plot(
        f, res_scr["A"][idx_scr], "s-", lw=2.2, color="crimson",
        label=rf"Scrambling ($t=2\pi$, $R_\delta={res_scr['R_delta'][idx_scr]:.2f}$)",
    )
    ax.axhline(1.0 - delta, color="black", ls="--", alpha=0.6, lw=1.2, label=rf"Küszöb $1-\delta={1-delta:.1f}$")
    ax.axvline(0.5, color="gray", ls=":", alpha=0.6, lw=1.2)
    ax.set_title(r"C) Lokális Hozzáférhetőség $\mathcal{A}(S \mid F_O)$", fontsize=10.5)
    ax.set_xlabel(r"Horizontméret $f_O = m_O / N$")
    ax.set_ylabel(r"$\mathcal{A} = \chi / S(\rho_S)$")
    ax.set_ylim(-0.05, 1.08)
    ax.set_xticks(f)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.0, loc="lower right")

    fig.suptitle("UITF v0.3 — Broadcasting (IRK) vs. Scrambling (tiszta LIH) profilok (N=5)", fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig("uitf_v03_fig1_profiles.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Elmentve: uitf_v03_fig1_profiles.png")


def plot_dynamics(res_hom: dict, res_inhom: dict, res_scr: dict, delta: float):
    """2. ábra: Időfejlődés — S(rho_S), R_delta(t), valamint kis horizontú A és D."""
    t = res_hom["t"]

    fig, axes = plt.subplots(3, 1, figsize=(10.5, 9.2), sharex=True, dpi=300)

    # Panel 1: Rendszer-entrópia S(rho_S)
    ax = axes[0]
    ax.plot(t, res_hom["S_S"], "--", lw=1.8, alpha=0.85, label="Homogén Broadcasting")
    ax.plot(t, res_inhom["S_S"], "-", lw=2.0, label="Inhomogén Broadcasting")
    ax.plot(t, res_scr["S_S"], "-", lw=2.0, color="crimson", label="Globális Scrambling")
    ax.axvline(np.pi / 4, color="gray", ls=":", alpha=0.6)
    ax.axvline(np.pi / 2, color="gray", ls="-.", alpha=0.6)
    ax.text(np.pi / 4 + 0.05, 0.12, r"$t=\pi/4$ (IRK csúcs)", fontsize=8.5, color="dimgray")
    ax.text(np.pi / 2 + 0.05, 0.12, r"$t=\pi/2$ (Poincaré-rekurrencia)", fontsize=8.5, color="dimgray")
    ax.set_ylabel(r"$S(\rho_S)$ [bit]")
    ax.set_ylim(-0.05, 1.08)
    ax.set_title("1) Rendszer von Neumann-entrópia (Dekoherencia ≠ Rekordképződés!)", fontsize=10.5)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.5)

    # Panel 2: Redundancia R_delta(t)
    ax = axes[1]
    ax.step(t, res_hom["R_delta"], where="mid", ls="--", lw=1.8, alpha=0.85, label="Homogén Broadcasting")
    ax.step(t, res_inhom["R_delta"], where="mid", lw=2.0, label="Inhomogén Broadcasting")
    ax.step(t, res_scr["R_delta"], where="mid", lw=2.0, color="crimson", label="Globális Scrambling")
    ax.axhline(1.0, color="black", ls=":", alpha=0.5, lw=1.0)
    ax.set_ylabel(rf"$R_\delta$ ($\delta={delta}$)")
    ax.set_ylim(-0.2, 5.4)
#    ax.set_yticks([0, 1, 1.25, 1.67, 2.5, 5.0])
    ax.set_yticks([0, 1, 2, 3, 4, 5])
    ax.set_title(r"2) Környezeti redundancia $R_\delta(t)$ időfejlődése (diszkrét $N/m_\delta$)", fontsize=10.5)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.5)

    # Panel 3: Kis horizont (f_O = 0.2, egyetlen környezeti qubit) hozzáférhetősége
    ax = axes[2]
    ax.plot(t, res_hom["A"][:, 1], "--", lw=1.8, alpha=0.85, label=r"Hom. Broad. $\mathcal{A}(f_O=0.2)$")
    ax.plot(t, res_inhom["A"][:, 1], "-", lw=2.0, label=r"Inhom. Broad. $\mathcal{A}(f_O=0.2)$")
    ax.plot(t, res_scr["A"][:, 1], "-", lw=2.0, color="crimson", label=r"Scrambling $\mathcal{A}(f_O=0.2)$")
    ax.axhline(1.0 - delta, color="black", ls="--", alpha=0.5, lw=1.0, label=rf"Küszöb $1-\delta={1-delta:.1f}$")
    ax.set_xlabel(r"Időparaméter $t$ (egységnyi csatolás mellett)")
    ax.set_ylabel(r"$\mathcal{A}(S \mid f_O=0.2)$")
    ax.set_ylim(-0.05, 1.08)
    ax.set_xlim(0.0, 2.0 * np.pi)
    ax.set_title(r"3) Lokális hozzáférhetőség minimális horizonton ($m_O=1$, $f_O=0.2$)", fontsize=10.5)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.5)

    fig.suptitle("UITF v0.3 — Dinamika, rekordképződés és véges méretű rekurrencia (6 qubit)", fontsize=12, y=0.995)
    fig.tight_layout()
    fig.savefig("uitf_v03_fig2_dynamics.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Elmentve: uitf_v03_fig2_dynamics.png")


def print_summary_table(results: list[dict]):
    """Számszerű összefoglaló a v0.3 falszifikációs kiértékeléshez."""
    print("\n" + "=" * 88)
    print("UITF v0.3 SZÁMSZERŰ ÖSSZEFOGLALÓ (t >= 0.5 tartomány átlagai + csúcsértékek)")
    print("=" * 88)
    header = (
        f"{'Rezsim':<24} | {'max S_G':<9} | {'avg S_S':<7} | "
        f"{'max R_d':<7} | {'avg R_d':<7} | {'avg A(0.2)':<10} | {'avg D(0.2)':<10}"
    )
    print(header)
    print("-" * 88)

    for r in results:
        mask = r["t"] >= 0.5
        print(
            f"{r['name']:<24} | "
            f"{np.max(r['S_global']):<9.1e} | "
            f"{np.mean(r['S_S'][mask]):<7.3f} | "
            f"{np.max(r['R_delta']):<7.2f} | "
            f"{np.mean(r['R_delta'][mask]):<7.2f} | "
            f"{np.mean(r['A'][mask, 1]):<10.3f} | "
            f"{np.mean(r['D'][mask, 1]):<10.3f}"
        )
    print("=" * 88)


def main():
    n_env = 5
    delta = 0.1
    tlist = np.linspace(0.0, 2.0 * np.pi, 49)  # Lépésköz = pi/24

    psi0 = build_initial_state(n_env)

    # Három Hamilton-modell
    H_hom = build_broadcasting_hamiltonian(n_env, couplings=[1.0] * n_env)
    H_inhom = build_broadcasting_hamiltonian(n_env, couplings=[1.00, 0.83, 1.19, 0.67, 1.37])
    H_scr = build_scrambling_hamiltonian(n_env, seed=42)

    res_hom = run_time_evolution("Homogen Broadcasting", H_hom, psi0, tlist, n_env, delta)
    res_inhom = run_time_evolution("Inhomogen Broadcasting", H_inhom, psi0, tlist, n_env, delta)
    res_scr = run_time_evolution("Globalis Scrambling", H_scr, psi0, tlist, n_env, delta)

    print_summary_table([res_hom, res_inhom, res_scr])

    # Nyers eredmények mentése reprodukálhatósághoz
    np.savez(
        "uitf_v03_results.npz",
        t=tlist,
        f=res_hom["f"],
        hom_S_S=res_hom["S_S"], hom_A=res_hom["A"], hom_R=res_hom["R_delta"],
        inhom_S_S=res_inhom["S_S"], inhom_A=res_inhom["A"], inhom_R=res_inhom["R_delta"],
        scr_S_S=res_scr["S_S"], scr_A=res_scr["A"], scr_R=res_scr["R_delta"],
    )
    print("Nyers adatok elmentve: uitf_v03_results.npz")

    plot_profiles(res_hom, res_inhom, res_scr, delta)
    plot_dynamics(res_hom, res_inhom, res_scr, delta)


if __name__ == "__main__":
    main()

