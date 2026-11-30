# Unified Information–Temporal Framework (UITF v0.6.1)

**Preprint:** [![Preprint DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24698975.svg)](https://doi.org/10.5281/zenodo.24698975) &nbsp; **Code & Data:** [![Code DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24698607.svg)](https://doi.org/10.5281/zenodo.24698607)

**Author:** Károly Vass (Karesz) — [cvk.hu](https://cvk.hu) | ORCID: [0009-0008-8060-6892](https://orcid.org/0009-0008-8060-6892)  
**Release:** `v0.6.1` (2026-11-30) — Complete reproducibility archive (code, numerical archives, 20 figures, and bilingual whitepaper)  
**Whitepaper:** [English primary edition (`paper/UITF_v06.pdf`)](paper/UITF_v06.pdf) | [Hungarian companion edition (`paper/UITF_v06_hu.pdf`)](paper/UITF_v06_hu.pdf)

---

## Overview

This repository contains the frozen, self-contained verification and reproducibility package for **UITF v0.6.1**. The framework investigates how a local, directional arrow of time emerges from redundant classical record formation inside a globally static, timeless quantum universe (Page–Wootters formalism), while strictly separating proven/validated results from speculative hypotheses.

### Core Validated Axis (`v0.6.1` — 11 scripts, 39/39 automated gates PASS)

1. **Timeless Page–Wootters Substrate & Finite Peres Clock:** Static Wheeler–DeWitt constraint (`||C_WDW |Psi>>|| = 9.35e-15`), exact Janus conjugation symmetry for real symmetric Hamiltonians, and finite Peres-clock convergence with occupied energy-level diagnostics (`d_occ = 15, 26, 30` for nominal `d_C = 41, 161, 641`, zero spectral clipping).
2. **Exact Combinatorial Packing Redundancy & Sharp LIIH Horizon:** Slice-computed pointer entropy (`H_ptr = H(Pi_Z(rho_S))`), exact bitmask-DP pairwise-disjoint packing redundancy (`R_delta^pack`, verified against brute force on 300 random mask sets), and sharp Local Information Horizon saturation (`m_O = K - 1`: `TD <= 1.14e-15` vs. `m_O = K`: `TD = 1.000000` on orthogonal GHZ records).
3. **Local Information Arrow & Clock-Synchronized IQDC:** Singularity-free order parameters (`J_arrow`, `Xi_buf`), explicit finite-difference `Arrow_local`, 16-digit CPMG Magnus scaling (`4.0022x / 16.0056x`), finite-pulse-width CPMG, and XY-4 decoupling.
4. **Exchange-Induced Homogenization & Formal Falsification of the `m*`-Rule:** Isolates the commuting pointer-coupling algebra as the actual source of redundancy (`w_sym = 0.0852` still yields `R = 4`), demonstrates that isotropic Heisenberg `H_EE` induces 4.1x–11.9x single-qubit accessibility homogenization (`sigma_A(1)` collapse), and formally falsifies the naive `m*`-rule as a general theorem (61.5% error rate on 200 random inhomogeneous states, with both under- and overestimation counterexamples).
5. **Zero-Fit Prospective Predictive Validation (`Phase 3 v2`):** Using zero free fitted parameters (`FROZEN_PARAMETERS`) and first-order time-dependent Dyson perturbation theory built solely from static bath spectra (`Delta_acc` Wigner–Eckart `Delta S = 1` gap), predicts integer `R_delta^pack` before running coupled Page–Wootters dynamics across **280 unseen Hamiltonian realizations (1,240 cases, `6 <= lambda <= 32`, `B = 5000` seed-cluster bootstrap)**:
   - **Cohort A** (`N=5`, unseen `H_EE`, 120 seeds / 720 cases): **99.6%** exact integer `R_delta^pack`, `1.15%` median leakage error
   - **Cohort B** (`N=5`, unseen `g_k` + `H_EE`, 60 seeds / 120 cases): **99.2%** exact integer `R_delta^pack`, `0.89%` median leakage error
   - **Cohort C** (`N=6`, balanced 194 pos / 206 neg, 100 seeds / 400 cases): **98.5%** exact integer `R_delta^pack`, **99.8%** full-pack binary accuracy (`Sens = 100.0%`, `Spec = 99.5% [98.5%, 100.0%]`)

### Earlier Toy Models & Quarantined Level-3 Extensions (Included for Completeness)

- **`v0.3` (Layer III — LIH/IRK):** 4–8 qubit complementarity (`8.88e-16`), `H_EE` late-time erosion, and `11.6x` broadcasting/scrambling separation.
- **`v0.4` (Layer IV — Local IQDC Buffer):** 6-qubit CPMG/spin-locking, bath aging, 2:1 resonance valley, and protocol-LIIH falsification.
- **`v0.5a` (Layer II — Optional Hypothesis, `Phi_T` EFT):** Conformal self-protection, 67-pulsar synthetic PTA pipeline, and 2D empirical exclusion walls (NANOGrav 15yr, EPTA DR2, Cassini PPN, PSR J0337+1715, GW170817).
- **`v0.5b` (Layers V–VI — Optional Hypothesis, OSI):** Quantum-optical bosonic channel limits, no-communication (`4.78e-16`), Planck KKT envelope, Glauber–Lachs direct detection window, Rate-Distortion wall, and `SO(16)` basis detuning.

### Epistemological & Verification Taxonomy

Every claim and gate in the whitepaper is classified into one of four explicit categories:
- **`IDENT`** (`AZON` in the Hungarian edition) — Exact analytical identity verified to machine precision.
- **`VERIF`** — Numerical implementation cross-check or synthetic pipeline verification.
- **`MOD`** — Toy-model validation and out-of-sample predictive accuracy.
- **`EMP`** — External empirical exclusion bounds (Level-3 extensions).

---

## Repository Structure

```text
.
├── code/                 # 21 frozen Python scripts (10 legacy v0.3-v0.5b + 11 v0.6.1)
├── data/                 # 15 compressed NumPy .npz archives
├── figures/              # 20 publication-ready 300 DPI PNG figures (v0.3-v0.6.1)
├── paper/                # Primary English (UITF_v06.{tex,pdf}) & Hungarian (UITF_v06_hu.{tex,pdf})
├── run_all_v06.py        # One-click reproducibility runner & SHA-256 verifier
├── SHA256SUMS.txt        # Cryptographic manifest of all tracked release artifacts
├── requirements.txt      # Reference environment (Python 3.15.2)
├── requirements-py39.txt # Python 3.9 compatibility profile
├── CITATION.cff          # Citation metadata (GitHub / Zenodo)
├── LICENSE               # MIT License (source code)
└── LICENSE-CC-BY-4.0     # CC BY 4.0 License (whitepapers, data, figures)
```

> **Note on `phase2h` / `phase2i` `.npz` files:** `data/uitf_v06_phase2h_results.npz` and `data/uitf_v06_phase2i_results.npz` (268 bytes each) intentionally store only `schema_version` markers; full audit statistics are emitted to the execution log and plotted in `figures/uitf_v06_fig9_final_audit.png` and `figures/uitf_v06_fig10_phase2i_audit.png`.

---

## Quickstart & Reproducibility

### 1. Environment Setup

Reference environment used to produce all published numbers and figures (`macmini2023`, Python `3.15.2`):

```bash
python3 -m venv uitf_env
source uitf_env/bin/activate
pip install -r requirements.txt
```

For Python `3.9` environments (`macbookneo` compatibility profile; note that `qutip` is only needed if running `--include-legacy` for `v0.4`/`v0.5b`, and macOS Accelerate on Python 3.9 may emit benign FPU `RuntimeWarning` flags during `@` matrix multiplication):

```bash
pip install -r requirements-py39.txt
```

### 2. Verify Artifact Integrity

```bash
python run_all_v06.py --verify-checksums
# or via standard CLI:
shasum -a 256 -c SHA256SUMS.txt
```

### 3. Run Simulations

By default, `run_all_v06.py` writes outputs to `_repro_tmp/` (ignored by Git) so the working tree stays clean:

```bash
# Fast smoke test (~10 s): core 6/6 gates + Phase 3 zero-fit prospective validation
python run_all_v06.py --steps core phase3

# Full v0.6.1 suite (~4.5 min): all 11 scripts, 39/39 automated release gates
python run_all_v06.py

# Full historical + v0.6.1 suite (all 21 scripts, v0.3 through v0.6.1)
python run_all_v06.py --include-legacy
```

Pass `--update-repo` only if you intentionally want to overwrite `data/` and `figures/` with newly generated files.

### 4. Rebuild the Whitepapers (Offline)

Both editions build cleanly offline with Tectonic (`0.17.0`):

```bash
cd paper
tectonic -C UITF_v06.tex      # Primary English edition
tectonic -C UITF_v06_hu.tex   # Hungarian companion edition
```

---

## Licensing & Citation

- **Source code** (`code/*.py`, `run_all_v06.py`): **MIT License** (`LICENSE`).
- **Whitepapers, numerical archives, and figures** (`paper/`, `data/`, `figures/`): **CC BY 4.0** (`LICENSE-CC-BY-4.0`).

Use GitHub's **"Cite this repository"** button or `CITATION.cff` for citation metadata:

- **Preprint / Whitepaper (primary citation, CC BY 4.0):**
  - Version `v0.6.1` DOI: [10.5281/zenodo.24698976](https://doi.org/10.5281/zenodo.24698976)
  - Concept DOI (all versions): [10.5281/zenodo.24698975](https://doi.org/10.5281/zenodo.24698975)
- **Reproducibility Archive — Code, Data & Figures (MIT / CC BY 4.0):**
  - Version `v0.6.1` DOI: [10.5281/zenodo.24698608](https://doi.org/10.5281/zenodo.24698608)
  - Concept DOI (all versions): [10.5281/zenodo.24698607](https://doi.org/10.5281/zenodo.24698607)
