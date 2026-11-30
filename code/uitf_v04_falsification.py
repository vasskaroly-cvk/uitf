r"""
UITF v0.4 - 4. lépés: Falszifikációs tűzpróba (Fázishatár és LIIH-irreverzibilitás)
  Teszt A: (lambda, N_p) és (lambda, Omega) 2D fázistérkép — hol törik meg az IQDC puffer?
  Teszt B1: Késői IQDC bekapcsolás (t_on = 0.8) már kialakult rekordnál (lam = 0.2).
  Teszt B2: Ellenséges Hahn-echo rekordtörlési kísérlet lambda = 0..1.5 tartományon.
"""

from __future__ import annotations
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from uitf_v03_core import build_broadcasting_hamiltonian, vn_entropy_bits
from uitf_v03_stress import build_env_scrambling_hamiltonian
from uitf_v04_core import (
    INHOM_COUPLINGS_5,
    build_plus_initial_state,
    build_arbitrary_initial_state,
    evolve_uncontrolled,
    evolve_spin_locking,
    evolve_cpmg,
    state_fidelity_S,
    analyze_iqdc_state,
)


def run_test_A_phase_diagram(n_env: int = 5, T_buf: float = 2.0) -> dict:
    """Teszt A: Puffer-hűség F(T_buf) hőtérkép CPMG (N_p) és Spin-Locking (Omega) vs. lambda."""
    t0 = time.perf_counter()
    print("--- TESZT A: IQDC fázishatár (lambda vs. kontroll-erősség, T_buf=2.0) ---", flush=True)

    lambdas = [0.0, 0.2, 0.5, 1.0, 2.0, 4.0, 8.0]
    np_list = [2, 4, 8, 16, 32]
    omega_list = [2.0, 5.0, 10.0, 20.0, 40.0]

    H_inhom = build_broadcasting_hamiltonian(n_env, couplings=INHOM_COUPLINGS_5)
    H_EE = build_env_scrambling_hamiltonian(n_env, seed=101)
    psi0_p, psiS_p, _ = build_plus_initial_state(n_env)
    psi0_a, psiS_a, _ = build_arbitrary_initial_state(n_env)
    t_eval = np.array([0.0, T_buf])

    F_cpmg = np.zeros((len(np_list), len(lambdas)))
    S_cpmg = np.zeros((len(np_list), len(lambdas)))
    F_cpmg_arb = np.zeros((len(np_list), len(lambdas)))

    F_sl = np.zeros((len(omega_list), len(lambdas)))
    S_sl = np.zeros((len(omega_list), len(lambdas)))

    for j, lam in enumerate(lambdas):
        H0 = H_inhom + lam * H_EE

        for i, n_p in enumerate(np_list):
            st_p = evolve_cpmg(H0, psi0_p, t_eval, n_env, n_pulses=n_p, t_on=0.0, t_off=T_buf)[-1]
            F_cpmg[i, j] = state_fidelity_S(st_p, psiS_p)
            S_cpmg[i, j] = vn_entropy_bits(st_p.ptrace(0))

            # Állapotfüggetlenség ellenőrzése |psi_arb>-on is
            st_a = evolve_cpmg(H0, psi0_a, t_eval, n_env, n_pulses=n_p, t_on=0.0, t_off=T_buf)[-1]
            F_cpmg_arb[i, j] = state_fidelity_S(st_a, psiS_a)

        for i, om in enumerate(omega_list):
            st_sl = evolve_spin_locking(H0, psi0_p, t_eval, n_env, omega=om, t_on=0.0, t_off=T_buf)[-1]
            F_sl[i, j] = state_fidelity_S(st_sl, psiS_p)
            S_sl[i, j] = vn_entropy_bits(st_sl.ptrace(0))

    print("\nCPMG F(T_buf) táblázat (sorok: N_p, oszlopok: lambda):")
    hdr = "N_p \\ lam | " + " | ".join(f"{l:5.1f}" for l in lambdas)
    print(hdr)
    print("-" * len(hdr))
    for i, n_p in enumerate(np_list):
        row = " | ".join(f"{F_cpmg[i, j]:5.3f}" for j in range(len(lambdas)))
        print(f"{n_p:9d} | {row}")

    print("\nSpin-Locking F(T_buf) táblázat (sorok: Omega, oszlopok: lambda):")
    hdr2 = "Om  \\ lam | " + " | ".join(f"{l:5.1f}" for l in lambdas)
    print(hdr2)
    print("-" * len(hdr2))
    for i, om in enumerate(omega_list):
        row = " | ".join(f"{F_sl[i, j]:5.3f}" for j in range(len(lambdas)))
        print(f"{om:9.1f} | {row}")

    max_arb_diff = float(np.max(np.abs(F_cpmg - F_cpmg_arb)))
    print(f"\nCPMG |+> vs. |psi_arb> max |dF| a teljes rácson: {max_arb_diff:.3f}")
    print(f"Teszt A kész ({time.perf_counter() - t0:.1f} s).\n")

    return {
        "lambdas": lambdas,
        "np_list": np_list,
        "omega_list": omega_list,
        "F_cpmg": F_cpmg,
        "S_cpmg": S_cpmg,
        "F_sl": F_sl,
        "S_sl": S_sl,
    }


def run_test_B1_late_onset(n_env: int = 5, lam: float = 0.2, delta: float = 0.1) -> dict:
    """Teszt B1: Késői IQDC bekapcsolás (t_on = 0.8) vs. korai bekapcsolás (t_on = 0.0)."""
    t0 = time.perf_counter()
    print(f"--- TESZT B1: Késői IQDC bekapcsolás (t_on=0.8, lam={lam}) ---", flush=True)

    tlist = np.linspace(0.0, 3.8, 39)  # dt = 0.1 -> t=0.8 és t=3.8 egzakt
    t_on = 0.8
    H_inhom = build_broadcasting_hamiltonian(n_env, couplings=INHOM_COUPLINGS_5)
    H_EE = build_env_scrambling_hamiltonian(n_env, seed=101)
    H0 = H_inhom + lam * H_EE
    psi0, psiS, _ = build_plus_initial_state(n_env)

    # N_p = 24 a 3.0 hosszú ablakban -> pontosan ugyanaz a tau = 0.125 lépésköz!
    sts_free = evolve_uncontrolled(H0, psi0, tlist)
    sts_early = evolve_cpmg(H0, psi0, tlist, n_env, n_pulses=24, t_on=0.0, t_off=3.0)
    sts_late_cp = evolve_cpmg(H0, psi0, tlist, n_env, n_pulses=24, t_on=t_on, t_off=3.8)
    sts_late_sl = evolve_spin_locking(H0, psi0, tlist, n_env, omega=20.0, t_on=t_on, t_off=3.8)

    def extract(states):
        S_S = np.array([vn_entropy_bits(s.ptrace(0)) for s in states])
        F = np.array([state_fidelity_S(s, psiS) for s in states])
        return S_S, F

    S_free, F_free = extract(sts_free)
    S_early, F_early = extract(sts_early)
    S_late_cp, F_late_cp = extract(sts_late_cp)
    S_late_sl, F_late_sl = extract(sts_late_sl)

    # Redundancia mérés a kritikus pontokban (t=0.8 bekapcsoláskor és t=2.8 késői kontroll közben)
    m_before = analyze_iqdc_state(sts_free[8], psiS, n_env, delta=delta)
    m_late_cp = analyze_iqdc_state(sts_late_cp[28], psiS, n_env, delta=delta)
    m_late_sl = analyze_iqdc_state(sts_late_sl[28], psiS, n_env, delta=delta)
    m_early = analyze_iqdc_state(sts_early[28], psiS, n_env, delta=delta)

    print(f"  Bekapcsoláskor (t=0.8, szabad):     S_S={m_before['S_S']:.3f}, F={m_before['F']:.3f}, R_rec={m_before['R_rec']:.2f}")
    print(f"  Korai CPMG     (t=2.8, pufferben):  S_S={m_early['S_S']:.4f}, F={m_early['F']:.4f}, R_rec={m_early['R_rec']:.2f}")
    print(f"  Késői CPMG     (t=2.8, t_on=0.8):   S_S={m_late_cp['S_S']:.3f}, F={m_late_cp['F']:.3f}, R_rec={m_late_cp['R_rec']:.2f}")
    print(f"  Késői SpinLock (t=2.8, t_on=0.8):   S_S={m_late_sl['S_S']:.3f}, F={m_late_sl['F']:.3f}, R_rec={m_late_sl['R_rec']:.2f}")
    print(f"Teszt B1 kész ({time.perf_counter() - t0:.1f} s).\n")

    return {
        "t": tlist,
        "t_on": t_on,
        "S_free": S_free, "F_free": F_free,
        "S_early": S_early, "F_early": F_early,
        "S_late_cp": S_late_cp, "F_late_cp": F_late_cp,
        "S_late_sl": S_late_sl, "F_late_sl": F_late_sl,
    }


def run_test_B2_hahn_echo(n_env: int = 5, t_echo: float = 0.8, delta: float = 0.1) -> dict:
    """
    Teszt B2: Ellenséges Hahn-echo rekordtörlési kísérlet (1 db pi-pulzus t_echo=0.8-nál,
    visszanyerés mérése t = 2*t_echo = 1.6-nál) lambda = 0..1.5 tartományon.
    """
    t0 = time.perf_counter()
    print(f"--- TESZT B2: Ellenséges Hahn-echo törlés (t_echo={t_echo} -> t={2*t_echo}) ---", flush=True)

    lambdas = [0.0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.5]
    H_inhom = build_broadcasting_hamiltonian(n_env, couplings=INHOM_COUPLINGS_5)
    H_EE = build_env_scrambling_hamiltonian(n_env, seed=101)
    psi0, psiS, _ = build_plus_initial_state(n_env)

    S_before, R_before = [], []
    S_after, F_after, R_after = [], [], []

    print(f"{'lambda':<7} | {'t=0.8 (pulzus előtt): S_S / R_rec':<34} | {'t=1.6 (echo csúcs): S_S / F / R_rec'}")
    print("-" * 82)

    for lam in lambdas:
        H0 = H_inhom + lam * H_EE
        # n_pulses=1 a [0, 2*t_echo] ablakban -> egzakt pi-pulzus t_echo=0.8-nál!
        sts = evolve_cpmg(H0, psi0, np.array([0.0, t_echo, 2.0 * t_echo]), n_env, n_pulses=1, t_on=0.0, t_off=2.0 * t_echo)
        m_mid = analyze_iqdc_state(sts[1], psiS, n_env, delta=delta)
        m_end = analyze_iqdc_state(sts[2], psiS, n_env, delta=delta)

        S_before.append(m_mid["S_S"])
        R_before.append(m_mid["R_rec"])
        S_after.append(m_end["S_S"])
        F_after.append(m_end["F"])
        R_after.append(m_end["R_rec"])

        print(
            f"{lam:<7.2f} | S_S={m_mid['S_S']:.3f}   R_rec={m_mid['R_rec']:4.2f}               | "
            f"S_S={m_end['S_S']:.3f}   F={m_end['F']:.4f}   R_rec={m_end['R_rec']:4.2f}"
        )

    print(f"\nTeszt B2 kész ({time.perf_counter() - t0:.1f} s).")
    return {
        "lambdas": np.array(lambdas),
        "S_before": np.array(S_before),
        "R_before": np.array(R_before),
        "S_after": np.array(S_after),
        "F_after": np.array(F_after),
        "R_after": np.array(R_after),
    }


def plot_falsification(res_A: dict, res_B1: dict, res_B2: dict):
    """v0.4 2. ábra: 2x2 falszifikációs panel (A1-A2 fázishatár, B1-B2 LIIH-teszt)."""
    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.0), dpi=300)

    def draw_heatmap(ax, mat, xlabels, ylabels, title, ylabel):
        im = ax.imshow(mat, origin="lower", aspect="auto", cmap="RdYlGn", vmin=0.45, vmax=1.0)
        ax.set_xticks(range(len(xlabels)))
        ax.set_xticklabels([f"{x:g}" for x in xlabels])
        ax.set_yticks(range(len(ylabels)))
        ax.set_yticklabels([f"{y:g}" for y in ylabels])
        ax.set_xlabel(r"Környezeti keveredés erőssége $\lambda$ ($H_{EE}$)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10.3)

        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                txt_col = "white" if (val > 0.93 or val < 0.56) else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=txt_col, fontsize=8.5, fontweight="bold")
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cbar.set_label(r"Hűség $F(T_{\mathrm{buf}})$", fontsize=8.5)

    # Panel A1: CPMG fázistérkép
    draw_heatmap(
        axes[0, 0],
        res_A["F_cpmg"],
        res_A["lambdas"],
        res_A["np_list"],
        r"A1) CPMG fázistérkép: $F(T_{\mathrm{buf}}=2.0)$ vs. $(\lambda,\, N_p)$",
        r"$\pi$-pulzusok száma $N_p$",
    )

    # Panel A2: Spin-Locking fázistérkép
    draw_heatmap(
        axes[0, 1],
        res_A["F_sl"],
        res_A["lambdas"],
        res_A["omega_list"],
        r"A2) Spin-Locking fázistérkép: $F(T_{\mathrm{buf}}=2.0)$ vs. $(\lambda,\, \Omega)$",
        r"Hajtás amplitúdója $\Omega$",
    )

    # Panel B1: Késői vs. korai IQDC bekapcsolás
    ax = axes[1, 0]
    t = res_B1["t"]
    ax.axvspan(res_B1["t_on"], 3.8, color="#fdecea", alpha=0.55, zorder=0)
    ax.axvline(res_B1["t_on"], color="crimson", ls=":", lw=1.6)
    ax.plot(t, res_B1["S_free"], "--", color="gray", lw=1.8, label="Kontroll nélkül")
    ax.plot(t, res_B1["S_early"], "-", color="#1f77b4", lw=2.2, label=r"Korai CPMG ($t_{\mathrm{on}}=0.0$, puffer $[0,3]$)")
    ax.plot(t, res_B1["S_late_cp"], "-", color="crimson", lw=2.2, label=r"Késői CPMG ($t_{\mathrm{on}}=0.8$, rekord után!)")
    ax.plot(t, res_B1["S_late_sl"], "-.", color="#ff7f0e", lw=2.0, label=r"Késői Spin-Locking ($t_{\mathrm{on}}=0.8$)")
    ax.text(res_B1["t_on"] + 0.08, 0.25, r"Késői IQDC BE ($t_{\mathrm{on}}=0.8$)", fontsize=8.3, color="crimson", fontweight="bold")
    ax.set_title(r"B1) LIIH-teszt: Késői IQDC nem fordítja vissza $S(\rho_S)$-t ($\lambda=0.2$)", fontsize=10.3)
    ax.set_xlabel(r"Időparaméter $t$")
    ax.set_ylabel(r"Rendszer-entrópia $S(\rho_S)$ [bit]")
    ax.set_ylim(-0.05, 1.08)
    ax.set_xlim(0.0, 3.8)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.0, loc="center right")

    # Panel B2: Ellenséges Hahn-echo rekordtörlés vs. lambda
    ax = axes[1, 1]
    lams = res_B2["lambdas"]
    ax.plot(lams, res_B2["F_after"], "o-", color="#1b7a43", lw=2.2, label=r"Visszanyert hűség $F_{\mathrm{echo}}(t=1.6)$")
    ax.plot(lams, res_B2["S_after"], "s--", color="crimson", lw=2.2, label=r"Maradék entrópia $S_S(t=1.6)$ [bit]")
    ax.axhline(0.5, color="gray", ls=":", lw=1.1, alpha=0.6, label=r"Teljes dekoherencia ($F=0.5$)")
    ax.annotate(
        r"Ideális statikus fürdő ($\lambda=0$):" + "\n" + r"NMR spin-echo még visszatekeri",
        xy=(0.0, 1.0), xytext=(0.42, 0.68),
        arrowprops=dict(arrowstyle="->", color="#1b7a43", lw=1.2),
        fontsize=8.0, color="#1b7a43",
    )
    ax.set_title(r"B2) Ellenséges Hahn-echo törlési kísérlet ($t_{\mathrm{echo}}=0.8 \to 1.6$)", fontsize=10.3)
    ax.set_xlabel(r"Környezeti keveredés erőssége $\lambda$ ($H_{EE}$)")
    ax.set_ylabel("Hűség / Entrópia [bit]")
    ax.set_ylim(-0.05, 1.08)
    ax.set_xlim(-0.04, 1.56)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8.0, loc="center right")

    fig.suptitle(
        r"UITF v0.4 (IQDC) — Falszifikációs tesztek: Működési fázishatár (A) és LIIH-irreverzibilitás (B)",
        fontsize=12.0,
        y=0.995,
    )
    fig.tight_layout()
    fig.savefig("uitf_v04_fig2_falsification.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("\nElmentve: uitf_v04_fig2_falsification.png")


def main():
    res_A = run_test_A_phase_diagram(n_env=5, T_buf=2.0)
    res_B1 = run_test_B1_late_onset(n_env=5, lam=0.2, delta=0.1)
    res_B2 = run_test_B2_hahn_echo(n_env=5, t_echo=0.8, delta=0.1)

    np.savez(
        "uitf_v04_falsification_results.npz",
        A_lambdas=res_A["lambdas"], A_np=res_A["np_list"], A_om=res_A["omega_list"],
        A_F_cpmg=res_A["F_cpmg"], A_F_sl=res_A["F_sl"],
        B1_t=res_B1["t"], B1_S_free=res_B1["S_free"], B1_S_early=res_B1["S_early"],
        B1_S_late_cp=res_B1["S_late_cp"], B1_S_late_sl=res_B1["S_late_sl"],
        B2_lambdas=res_B2["lambdas"], B2_F=res_B2["F_after"], B2_S=res_B2["S_after"],
    )
    print("Nyers adatok elmentve: uitf_v04_falsification_results.npz")

    plot_falsification(res_A, res_B1, res_B2)


if __name__ == "__main__":
    main()
