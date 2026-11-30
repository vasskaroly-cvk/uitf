r"""
UITF v0.4 - 3. lépés: IQDC Puffer-és-elengedés idősoros szimuláció (6 qubit)
Környezet: H_0 = H_broad(inhom) + 0.2 * H_EE (nem-Markov, kölcsönható fürdő)
Puffer-ablak: t in [0, 2.0], szabad elengedés: t in (2.0, 5.0].
Összevetés: Kontroll nélkül vs. Spin-Locking (Om=20) vs. CPMG (Np=16, |+> és |psi_arb>).
"""

from __future__ import annotations
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from uitf_v03_core import build_broadcasting_hamiltonian
from uitf_v03_stress import build_env_scrambling_hamiltonian
from uitf_v04_core import (
    INHOM_COUPLINGS_5,
    build_plus_initial_state,
    build_arbitrary_initial_state,
    evolve_uncontrolled,
    evolve_spin_locking,
    evolve_cpmg,
    analyze_iqdc_state,
    state_fidelity_S,
)
import qutip as qt


def evaluate_trajectory(
    name: str,
    states: list[qt.Qobj],
    tlist: np.ndarray,
    psi_S_init: qt.Qobj,
    n_env: int,
    delta: float = 0.1,
    cpmg_pulse_times: list[float] | None = None,
) -> dict:
    """Teljes idősor kiértékelése az UITF v0.4 metrikáival (opcionális CPMG Pauli-kerettel)."""
    t0 = time.perf_counter()
    n_t = len(tlist)
    S_global = np.zeros(n_t)
    S_S = np.zeros(n_t)
    F = np.zeros(n_t)
    A_rec_1 = np.zeros(n_t)
    D_1 = np.zeros(n_t)
    R_rec = np.zeros(n_t)

    psi_S_flipped = qt.sigmax() * psi_S_init

    for i, (t, st) in enumerate(zip(tlist, states)):
        m = analyze_iqdc_state(st, psi_S_init, n_env=n_env, delta=delta, max_subsets=999)
        S_global[i] = m["S_global"]
        S_S[i] = m["S_S"]
        A_rec_1[i] = m["A_rec"][1]
        D_1[i] = m["D"][1]
        R_rec[i] = m["R_rec"]

        # CPMG toggling-frame (Pauli-keret) követése páratlan pulzusszámnál;
        # páros pulzusszámnál (és t >= T_buf elengedésnél) 100%-ban laboratóriumi keret!
        if cpmg_pulse_times is not None:
            n_fired = sum(1 for tp in cpmg_pulse_times if tp <= float(t) + 1e-12)
            target = psi_S_flipped if (n_fired % 2 == 1) else psi_S_init
            F[i] = state_fidelity_S(st, target)
        else:
            F[i] = m["F"]

    print(
        f"[{name:<28}] kész ({time.perf_counter() - t0:4.1f} s) | "
        f"max S_G = {np.max(S_global):.1e}",
        flush=True,
    )
    return {
        "name": name,
        "t": tlist,
        "S_global": S_global,
        "S_S": S_S,
        "F": F,
        "A_rec_1": A_rec_1,
        "D_1": D_1,
        "R_rec": R_rec,
    }


def print_window_summary(runs: list[dict], T_buf: float):
    """Összehasonlító táblázat: puffer-ablak (0 < t <= T_buf) vs. elengedés után (t > T_buf)."""
    print("\n" + "=" * 98)
    print(f"UITF v0.4 PUFFER-ÉS-ELENGEDÉS ÖSSZEFOGLALÓ (T_buf = {T_buf:.1f}, N=5, delta=0.1)")
    print("=" * 98)
    print(
        f"{'Futtatás':<28} | "
        f"{'PUFFER (0<t<=2): max S_S / min F / max R':<40} | "
        f"{'ELENGEDÉS (t>2): max S_S / min F / max R'}"
    )
    print("-" * 98)

    for r in runs:
        t = r["t"]
        m_buf = (t > 1e-9) & (t <= T_buf + 1e-9)
        m_rel = t > T_buf + 1e-9

        buf_str = (
            f"S={np.max(r['S_S'][m_buf]):5.3f}  "
            f"F={np.min(r['F'][m_buf]):6.4f}  "
            f"A1={np.max(r['A_rec_1'][m_buf]):5.3f}  "
            f"R={np.max(r['R_rec'][m_buf]):4.2f}"
        )
        rel_str = (
            f"S={np.max(r['S_S'][m_rel]):5.3f}  "
            f"F={np.min(r['F'][m_rel]):6.4f}  "
            f"A1={np.max(r['A_rec_1'][m_rel]):5.3f}  "
            f"R={np.max(r['R_rec'][m_rel]):4.2f}"
        )
        print(f"{r['name']:<28} | {buf_str:<40} | {rel_str}")
    print("=" * 98)


def plot_buffer_dynamics(
    r_free: dict,
    r_sl: dict,
    r_cp_plus: dict,
    r_cp_arb: dict,
    T_buf: float,
    delta: float,
):
    """v0.4 1. ábra: 2x2 panel a puffer-ablak és az elengedés utáni rekordképződés bemutatására."""
    t = r_free["t"]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.6), sharex=True, dpi=300)

    curves = [
        (r_free,    "Kontroll nélkül (|+>)",         "#d62728", "--", 2.0),
        (r_sl,      r"IQDC Spin-Locking ($\Omega=20$, |+>)", "#ff7f0e", "-",  2.0),
        (r_cp_plus, r"IQDC CPMG ($N_p=16$, |+>)",    "#1f77b4", "-",  2.2),
        (r_cp_arb,  r"IQDC CPMG ($N_p=16$, $|\psi_{\mathrm{arb}}\rangle$)", "#2ca02c", "-.", 2.0),
    ]

    def decorate_buffer(ax):
        ax.axvspan(0.0, T_buf, color="#e6f4ea", alpha=0.65, zorder=0)
        ax.axvline(T_buf, color="#1b7a43", ls=":", lw=1.6, zorder=1)
        ax.grid(True, alpha=0.3)

    # Panel A: Rendszer-entrópia S(rho_S)
    ax = axes[0, 0]
    decorate_buffer(ax)
    for r, lbl, col, ls, lw in curves:
        ax.plot(t, r["S_S"], ls=ls, color=col, lw=lw, label=lbl)
    ax.text(0.12, 0.88, r"IQDC puffer ($[0,\, T_{\mathrm{buf}}]$)", fontsize=8.5, color="#1b7a43", fontweight="bold")
    ax.text(T_buf + 0.12, 0.08, "Kontroll KI", fontsize=8.5, color="#1b7a43")
    ax.set_title(r"A) Rendszer von Neumann-entrópia $S(\rho_S(t))$", fontsize=10.5)
    ax.set_ylabel(r"$S(\rho_S)$ [bit]")
    ax.set_ylim(-0.05, 1.08)
    ax.legend(fontsize=8.0, loc="center right")

    # Panel B: Állapothűség F(t)
    ax = axes[0, 1]
    decorate_buffer(ax)
    for r, lbl, col, ls, lw in curves:
        ax.plot(t, r["F"], ls=ls, color=col, lw=lw, label=lbl)
    ax.axhline(0.5, color="gray", ls=":", lw=1.0, alpha=0.6)
    ax.set_title(r"B) Lokális állapothűség $F(t) = \langle \psi_S(0) | \rho_S(t) | \psi_S(0) \rangle$", fontsize=10.5)
    ax.set_ylabel(r"Hűség $F(t)$")
    ax.set_ylim(0.32, 1.05)
    ax.legend(fontsize=8.0, loc="lower left")

    # Panel C: Kis horizont (f_O = 0.2) rekord-hozzáférhetőség A_rec
    ax = axes[1, 0]
    decorate_buffer(ax)
    for r, lbl, col, ls, lw in curves:
        ax.plot(t, r["A_rec_1"], ls=ls, color=col, lw=lw, label=lbl)
    ax.axhline(1.0 - delta, color="black", ls="--", lw=1.1, alpha=0.55, label=rf"Küszöb $1-\delta={1-delta:.1f}$")
    ax.set_title(r"C) Rekord-hozzáférhetőség minimális horizonton $\mathcal{A}_{\mathrm{rec}}(f_O=0.2;\, t)$", fontsize=10.5)
    ax.set_xlabel(r"Időparaméter $t$")
    ax.set_ylabel(r"$\mathcal{A}_{\mathrm{rec}} = \chi / H_{\mathrm{ptr}}$")
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(0.0, float(t[-1]))
    ax.legend(fontsize=7.8, loc="upper right")

    # Panel D: Rekord-redundancia R_rec(t)
    ax = axes[1, 1]
    decorate_buffer(ax)
    for r, lbl, col, ls, lw in curves:
        ax.step(t, r["R_rec"], where="mid", ls=ls, color=col, lw=lw, label=lbl)
    ax.set_title(r"D) Rekord-redundancia $R_\delta^{\mathrm{rec}}(t)$ késleltetése", fontsize=10.5)
    ax.set_xlabel(r"Időparaméter $t$")
    ax.set_ylabel(rf"$R_\delta^{{\mathrm{{rec}}}}$ ($\delta={delta}$)")
    ax.set_ylim(-0.2, 5.3)
    ax.set_yticks([0, 1, 2, 3, 4, 5])
    ax.set_xlim(0.0, float(t[-1]))
    ax.legend(fontsize=8.0, loc="upper right")

    fig.suptitle(
        r"UITF v0.4 (IQDC) — Lokális pufferelés és elengedés nem-Markov fürdőben ($N=5$, $\lambda=0.2$, $T_{\mathrm{buf}}=2.0$)",
        fontsize=11.8,
        y=0.995,
    )
    fig.tight_layout()
    fig.savefig("uitf_v04_fig1_buffer.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("\nElmentve: uitf_v04_fig1_buffer.png")


def main():
    n_env = 5
    delta = 0.1
    lam = 0.2
    T_buf = 2.0
    n_pulses = 16
    omega = 20.0

    # 41 pont: dt = 0.125, így t = 2.0 (index 16) egzakt rácspont!
    tlist = np.linspace(0.0, 5.0, 41)
    tau = T_buf / n_pulses
    pulse_times = [(j + 0.5) * tau for j in range(n_pulses)]

    H_inhom = build_broadcasting_hamiltonian(n_env, couplings=INHOM_COUPLINGS_5)
    H_EE = build_env_scrambling_hamiltonian(n_env, seed=101)
    H_nm = H_inhom + lam * H_EE

    psi0_plus, psiS_plus, _ = build_plus_initial_state(n_env)
    psi0_arb, psiS_arb, _ = build_arbitrary_initial_state(n_env)

    # 1-4. fő futtatás (nem-Markov lam = 0.2 fürdő)
    st_free = evolve_uncontrolled(H_nm, psi0_plus, tlist)
    st_sl = evolve_spin_locking(H_nm, psi0_plus, tlist, n_env, omega=omega, t_on=0.0, t_off=T_buf)
    st_cp_plus = evolve_cpmg(H_nm, psi0_plus, tlist, n_env, n_pulses=n_pulses, t_on=0.0, t_off=T_buf)
    st_cp_arb = evolve_cpmg(H_nm, psi0_arb, tlist, n_env, n_pulses=n_pulses, t_on=0.0, t_off=T_buf)

    # 5. referencia futtatás (lam = 0.0 fürdő): "bath aging" hatás méréséhez!
    st_cp_lam0 = evolve_cpmg(H_inhom, psi0_plus, tlist, n_env, n_pulses=n_pulses, t_on=0.0, t_off=T_buf)

    r_free = evaluate_trajectory("Kontroll nelkul (lam=0.2)", st_free, tlist, psiS_plus, n_env, delta)
    r_sl = evaluate_trajectory("Spin-Locking Om=20 (|+>)", st_sl, tlist, psiS_plus, n_env, delta)
    r_cp_plus = evaluate_trajectory("CPMG Np=16 (|+>, lam=0.2)", st_cp_plus, tlist, psiS_plus, n_env, delta, pulse_times)
    r_cp_arb = evaluate_trajectory("CPMG Np=16 (|arb>, lam=0.2)", st_cp_arb, tlist, psiS_arb, n_env, delta, pulse_times)
    r_cp_lam0 = evaluate_trajectory("CPMG Np=16 (|+>, lam=0.0)", st_cp_lam0, tlist, psiS_plus, n_env, delta, pulse_times)

    print_window_summary([r_free, r_sl, r_cp_plus, r_cp_arb, r_cp_lam0], T_buf=T_buf)

    # Nyers eredmények archiválása reprodukálhatósághoz
    np.savez(
        "uitf_v04_buffer_results.npz",
        t=tlist,
        T_buf=T_buf,
        free_S=r_free["S_S"], free_F=r_free["F"], free_A1=r_free["A_rec_1"], free_R=r_free["R_rec"],
        sl_S=r_sl["S_S"], sl_F=r_sl["F"], sl_A1=r_sl["A_rec_1"], sl_R=r_sl["R_rec"],
        cpp_S=r_cp_plus["S_S"], cpp_F=r_cp_plus["F"], cpp_A1=r_cp_plus["A_rec_1"], cpp_R=r_cp_plus["R_rec"],
        cpa_S=r_cp_arb["S_S"], cpa_F=r_cp_arb["F"], cpa_A1=r_cp_arb["A_rec_1"], cpa_R=r_cp_arb["R_rec"],
        cp0_S=r_cp_lam0["S_S"], cp0_F=r_cp_lam0["F"], cp0_A1=r_cp_lam0["A_rec_1"], cp0_R=r_cp_lam0["R_rec"],
    )
    print("Nyers adatok elmentve: uitf_v04_buffer_results.npz")

    plot_buffer_dynamics(r_free, r_sl, r_cp_plus, r_cp_arb, T_buf=T_buf, delta=delta)


if __name__ == "__main__":
    main()
