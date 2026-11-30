from __future__ import annotations

r"""One-click reproducibility runner and SHA-256 integrity verifier for UITF v0.6.1.

Examples
--------
Run the full v0.6.1 verification suite (11 scripts, 39 automated gates) into _repro_tmp/:
    python run_all_v06.py

Run a fast smoke test (core + Phase 3 prospective validation):
    python run_all_v06.py --steps core phase3

Run v0.3-v0.5b legacy modules plus v0.6.1:
    python run_all_v06.py --include-legacy

Verify repository artifact checksums:
    python run_all_v06.py --verify-checksums
"""

import argparse
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class StepSpec:
    step_id: str
    script: str
    uses_outdir: bool
    expected_outputs: Tuple[str, ...]
    group: str


V06_STEPS: Tuple[StepSpec, ...] = (
    StepSpec("core", "uitf_v06_core.py", False, (), "v0.6.1"),
    StepSpec(
        "arrow",
        "uitf_v06_arrow_sim.py",
        True,
        (
            "uitf_v06_results.npz",
            "uitf_v06_fig1_janus_arrow.png",
            "uitf_v06_fig2_phase_magnus.png",
        ),
        "v0.6.1",
    ),
    StepSpec(
        "spinlock",
        "uitf_v06_spinlock_study.py",
        True,
        (
            "uitf_v06_spinlock_results.npz",
            "uitf_v06_fig3_spinlock_scaling.png",
        ),
        "v0.6.1",
    ),
    StepSpec(
        "crossover",
        "uitf_v06_spectral_crossover.py",
        True,
        (
            "uitf_v06_spectral_crossover_results.npz",
            "uitf_v06_fig4_spectral_crossover.png",
        ),
        "v0.6.1",
    ),
    StepSpec(
        "rigorous",
        "uitf_v06_rigorous_verification.py",
        True,
        (
            "uitf_v06_rigorous_results.npz",
            "uitf_v06_fig5_rigorous_verification.png",
        ),
        "v0.6.1",
    ),
    StepSpec(
        "phase2e",
        "uitf_v06_phase2e_resonance_decomp.py",
        True,
        (
            "uitf_v06_phase2e_results.npz",
            "uitf_v06_fig6_resonance_decomp.png",
        ),
        "v0.6.1",
    ),
    StepSpec(
        "phase2f",
        "uitf_v06_phase2f_referee_fixes.py",
        True,
        (
            "uitf_v06_phase2f_results.npz",
            "uitf_v06_fig7_referee_audit.png",
        ),
        "v0.6.1",
    ),
    StepSpec(
        "phase2g",
        "uitf_v06_phase2g_closure.py",
        True,
        (
            "uitf_v06_phase2g_results.npz",
            "uitf_v06_fig8_closure_audit.png",
        ),
        "v0.6.1",
    ),
    StepSpec(
        "phase2h",
        "uitf_v06_phase2h_final_audit.py",
        True,
        (
            "uitf_v06_phase2h_results.npz",
            "uitf_v06_fig9_final_audit.png",
        ),
        "v0.6.1",
    ),
    StepSpec(
        "phase2i",
        "uitf_v06_phase2i_audit.py",
        False,
        (
            "uitf_v06_phase2i_results.npz",
            "uitf_v06_fig10_phase2i_audit.png",
        ),
        "v0.6.1",
    ),
    StepSpec(
        "phase3",
        "uitf_v06_phase3_predictive_validation.py",
        True,
        (
            "uitf_v06_phase3_predictive_results.npz",
            "uitf_v06_fig11_prospective_prediction.png",
        ),
        "v0.6.1",
    ),
)

LEGACY_STEPS: Tuple[StepSpec, ...] = (
    StepSpec("v03_core", "uitf_v03_core.py", False, (), "v0.3"),
    StepSpec(
        "v03_sim",
        "uitf_v03_sim.py",
        False,
        (
            "uitf_v03_results.npz",
            "uitf_v03_fig1_profiles.png",
            "uitf_v03_fig2_dynamics.png",
        ),
        "v0.3",
    ),
    StepSpec(
        "v03_stress",
        "uitf_v03_stress.py",
        False,
        ("uitf_v03_fig3_stress.png",),
        "v0.3",
    ),
    StepSpec("v04_core", "uitf_v04_core.py", False, (), "v0.4"),
    StepSpec(
        "v04_sim",
        "uitf_v04_sim.py",
        False,
        (
            "uitf_v04_buffer_results.npz",
            "uitf_v04_fig1_buffer.png",
        ),
        "v0.4",
    ),
    StepSpec(
        "v04_fals",
        "uitf_v04_falsification.py",
        False,
        (
            "uitf_v04_falsification_results.npz",
            "uitf_v04_fig2_falsification.png",
        ),
        "v0.4",
    ),
    StepSpec("v05a_core", "uitf_v05a_core.py", False, (), "v0.5a"),
    StepSpec(
        "v05a_bounds",
        "uitf_v05a_pta_bounds.py",
        False,
        (
            "uitf_v05a_results.npz",
            "uitf_v05a_fig1_orf_pta_sim.png",
            "uitf_v05a_fig2_falsification_map.png",
        ),
        "v0.5a",
    ),
    StepSpec("v05b_core", "uitf_v05b_core.py", False, (), "v0.5b"),
    StepSpec(
        "v05b_sim",
        "uitf_v05b_sim.py",
        False,
        (
            "uitf_v05b_results.npz",
            "uitf_v05b_fig1_channel_physics.png",
            "uitf_v05b_fig2_osi_semantics.png",
        ),
        "v0.5b",
    ),
)

MANIFEST_ROOT_FILES: Tuple[str, ...] = (
    "CITATION.cff",
    "LICENSE",
    "LICENSE-CC-BY-4.0",
    "README.md",
    "requirements.txt",
    "requirements-py39.txt",
    "run_all_v06.py",
)

MANIFEST_DIRS: Tuple[Tuple[str, str], ...] = (
    ("code", "*.py"),
    ("data", "*.npz"),
    ("figures", "*.png"),
    ("paper", "UITF_v06.tex"),
    ("paper", "UITF_v06.pdf"),
    ("paper", "UITF_v06_hu.tex"),
    ("paper", "UITF_v06_hu.pdf"),
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def collect_manifest_paths(repo_root: Path) -> List[Path]:
    paths: List[Path] = []
    for name in MANIFEST_ROOT_FILES:
        p = repo_root / name
        if p.is_file():
            paths.append(p)
    for subdir, pattern in MANIFEST_DIRS:
        d = repo_root / subdir
        if d.is_dir():
            paths.extend(sorted(d.glob(pattern)))
    unique_sorted = sorted(set(paths), key=lambda p: p.relative_to(repo_root).as_posix())
    return unique_sorted


def generate_checksums(repo_root: Path, manifest_path: Path) -> int:
    files = collect_manifest_paths(repo_root)
    lines: List[str] = []
    for fpath in files:
        rel = fpath.relative_to(repo_root).as_posix()
        digest = sha256_file(fpath)
        lines.append("{}  {}\n".format(digest, rel))
    manifest_path.write_text("".join(lines), encoding="utf-8")
    print("Wrote {} entries to {}".format(len(lines), manifest_path))
    return 0


def verify_checksums(repo_root: Path, manifest_path: Path) -> int:
    if not manifest_path.is_file():
        print("ERROR: Manifest not found: {}".format(manifest_path), file=sys.stderr)
        return 1
    checked = 0
    failed = 0
    for lineno, raw in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            print("ERROR: Malformed line {} in {}".format(lineno, manifest_path), file=sys.stderr)
            failed += 1
            continue
        expected, rel_path = parts[0].lower(), parts[1].strip()
        target = repo_root / rel_path
        checked += 1
        if not target.is_file():
            print("MISSING: {}".format(rel_path), file=sys.stderr)
            failed += 1
            continue
        actual = sha256_file(target)
        if actual != expected:
            print("MISMATCH: {} (expected {}, got {})".format(rel_path, expected[:12], actual[:12]), file=sys.stderr)
            failed += 1
    if failed:
        print("SHA-256 verification FAILED: {}/{} files failed.".format(failed, checked), file=sys.stderr)
        return 1
    print("SHA-256 verification PASS: {}/{} files verified.".format(checked, checked))
    return 0


def run_step(
    spec: StepSpec,
    repo_root: Path,
    outdir: Path,
    log_fh,
    update_repo: bool,
) -> Tuple[bool, float, str]:
    code_dir = repo_root / "code"
    script_path = code_dir / spec.script
    if not script_path.is_file():
        return False, 0.0, "missing script {}".format(script_path)

    cmd: List[str] = [sys.executable, str(script_path)]
    if spec.uses_outdir:
        cmd.extend(["--outdir", str(outdir)])

    env: Dict[str, str] = dict(os.environ)
    prev_py = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(code_dir) if not prev_py else "{}{}{}".format(code_dir, os.pathsep, prev_py)
    env["MPLBACKEND"] = "Agg"

    t0 = time.perf_counter()
    proc = subprocess.run(
        cmd,
        cwd=str(outdir),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    elapsed = time.perf_counter() - t0

    log_fh.write("\n" + "=" * 78 + "\n")
    log_fh.write("[{}] {} (rc={}, {:.2f}s)\n".format(spec.step_id, " ".join(cmd), proc.returncode, elapsed))
    log_fh.write("=" * 78 + "\n")
    log_fh.write(proc.stdout)
    log_fh.flush()

    if proc.returncode != 0:
        tail = "\n".join(proc.stdout.splitlines()[-20:])
        return False, elapsed, "rc={}\n{}".format(proc.returncode, tail)

    missing: List[str] = []
    for fname in spec.expected_outputs:
        fpath = outdir / fname
        if not fpath.is_file() or fpath.stat().st_size == 0:
            missing.append(fname)
        elif update_repo:
            if fname.endswith(".npz"):
                shutil.copy2(str(fpath), str(repo_root / "data" / fname))
            elif fname.endswith(".png"):
                shutil.copy2(str(fpath), str(repo_root / "figures" / fname))

    if missing:
        return False, elapsed, "missing outputs: {}".format(", ".join(missing))

    return True, elapsed, "OK ({} outputs)".format(len(spec.expected_outputs))


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="UITF v0.6.1 one-click reproducibility runner and SHA-256 verifier"
    )
    parser.add_argument(
        "--outdir",
        default="_repro_tmp",
        help="Working/output directory for generated NPZ and PNG files (default: _repro_tmp)",
    )
    parser.add_argument(
        "--steps",
        nargs="+",
        default=None,
        help="Optional subset of step IDs to run (e.g., --steps core phase3)",
    )
    parser.add_argument(
        "--include-legacy",
        action="store_true",
        help="Also run v0.3-v0.5b scripts before v0.6.1 (requires qutip for v0.4/v0.5b)",
    )
    parser.add_argument(
        "--update-repo",
        action="store_true",
        help="Copy newly generated NPZ/PNG artifacts into data/ and figures/",
    )
    parser.add_argument(
        "--build-pdf",
        action="store_true",
        help="Rebuild paper/UITF_v06.pdf offline via 'tectonic -C UITF_v06.tex'",
    )
    parser.add_argument(
        "--generate-checksums",
        action="store_true",
        help="Generate SHA256SUMS.txt for tracked repository artifacts and exit",
    )
    parser.add_argument(
        "--verify-checksums",
        action="store_true",
        help="Verify SHA256SUMS.txt and exit",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    repo_root = Path(__file__).resolve().parent
    manifest_path = repo_root / "SHA256SUMS.txt"

    if args.generate_checksums:
        return generate_checksums(repo_root, manifest_path)
    if args.verify_checksums:
        return verify_checksums(repo_root, manifest_path)

    all_steps: List[StepSpec] = list(LEGACY_STEPS) + list(V06_STEPS) if args.include_legacy else list(V06_STEPS)
    if args.steps is not None:
        lookup: Dict[str, StepSpec] = {s.step_id: s for s in (LEGACY_STEPS + V06_STEPS)}
        selected: List[StepSpec] = []
        for sid in args.steps:
            if sid not in lookup:
                print(
                    "ERROR: Unknown step '{}'. Available: {}".format(sid, ", ".join(lookup.keys())),
                    file=sys.stderr,
                )
                return 2
            selected.append(lookup[sid])
        steps_to_run = selected
    else:
        steps_to_run = all_steps

    outdir = Path(args.outdir)
    if not outdir.is_absolute():
        outdir = (repo_root / outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    log_path = outdir / "repro_run.log"

    print("UITF v0.6.1 Reproducibility Runner")
    print("  Repo root : {}".format(repo_root))
    print("  Python    : {}".format(sys.version.split()[0]))
    print("  Outdir    : {}".format(outdir))
    print("  Steps     : {} ({})".format(len(steps_to_run), ", ".join(s.step_id for s in steps_to_run)))

    passed = 0
    total_t0 = time.perf_counter()
    with log_path.open("w", encoding="utf-8") as log_fh:
        for idx, spec in enumerate(steps_to_run, 1):
            ok, dt, msg = run_step(spec, repo_root, outdir, log_fh, args.update_repo)
            status = "PASS" if ok else "FAIL"
            print("[{:02d}/{:02d}] {:<12s} {:<4s} {:7.2f}s  {}".format(idx, len(steps_to_run), spec.step_id, status, dt, msg))
            if ok:
                passed += 1
            else:
                print("Full log: {}".format(log_path), file=sys.stderr)
                return 1

    if args.build_pdf:
        paper_dir = repo_root / "paper"
        for tex_name in ("UITF_v06.tex", "UITF_v06_hu.tex"):
            t_pdf = time.perf_counter()
            proc = subprocess.run(
                ["tectonic", "-C", tex_name],
                cwd=str(paper_dir),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            dt_pdf = time.perf_counter() - t_pdf
            if proc.returncode != 0:
                print("PDF build FAILED for {} ({:.2f}s):\n{}".format(tex_name, dt_pdf, proc.stdout), file=sys.stderr)
                return 1
            print("[PDF]   {:<18s} PASS {:7.2f}s".format(tex_name.replace(".tex", ".pdf"), dt_pdf))

    total_dt = time.perf_counter() - total_t0
    print("Summary: {}/{} steps PASS in {:.2f}s. Log: {}".format(passed, len(steps_to_run), total_dt, log_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
