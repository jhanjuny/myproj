r"""Bulk silicon — the DFT 'hello world' that validates the whole toolchain.

Si is the classic first calculation: a 2-atom diamond-structure semiconductor
with no magnetism and no strong correlation, so every parameter here is the
plain-vanilla version of what we will later complicate for Cr2O3 and the
nickelates. Read report.html afterwards to see every parameter explained.

Run (from Windows PowerShell, repo root):
    .\dft\run.ps1 dft\materials\00_si_bulk\run_si.py

Or directly inside WSL:
    ~/miniforge3/envs/dft/bin/python dft/materials/00_si_bulk/run_si.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ase.build import bulk

# make the qe_lab package importable regardless of where we launch from
DFT_ROOT = Path(__file__).resolve().parents[2]
if str(DFT_ROOT) not in sys.path:
    sys.path.insert(0, str(DFT_ROOT))

from qe_lab import run_scf  # noqa: E402
from qe_lab.publish import print_links, publish_and_get_links  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Bulk Si SCF (toolchain validation).")
    parser.add_argument("--a", type=float, default=5.43,
                        help="cubic lattice constant in Angstrom (experimental Si ~5.43).")
    parser.add_argument("--kpts", type=int, default=8,
                        help="Monkhorst-Pack grid density (kpts x kpts x kpts).")
    parser.add_argument("--ecutwfc", type=float, default=None,
                        help="override plane-wave cutoff [Ry] (default: SSSP recommended).")
    parser.add_argument("--nprocs", type=int, default=4, help="MPI ranks for pw.x.")
    args = parser.parse_args()

    # 2-atom conventional diamond primitive cell of silicon
    atoms = bulk("Si", crystalstructure="diamond", a=args.a)

    out_dir = Path(__file__).resolve().parent / "outputs"
    result = run_scf(
        atoms,
        label="si_bulk",
        out_dir=out_dir,
        kpts=(args.kpts, args.kpts, args.kpts),
        koffset=(1, 1, 1),           # shifted MP grid: fewer, more efficient k-points
        occupations="smearing",       # safe general default (works for metal & insulator)
        smearing="mv",                # Marzari-Vanderbilt cold smearing
        degauss=0.01,                 # Ry
        conv_thr=1e-8,                # Ry
        ecutwfc=args.ecutwfc,         # None -> SSSP recommended (30 Ry for Si)
        nprocs=args.nprocs,
        title="Bulk Si (diamond) — SCF",
        description=("툴체인 검증용 기본 계산. 비자성·비강상관 반도체 Si로 "
                     "plane-wave cutoff, k-point 샘플링, smearing, SCF 수렴 등 "
                     "DFT의 기본 파라미터를 익힌다."),
    )

    print("=" * 60)
    print(f"Si bulk SCF done.  E = {result.energy_ev:.4f} eV  "
          f"({result.energy_ry:.6f} Ry)")
    if result.fermi_ev is not None:
        print(f"Fermi energy: {result.fermi_ev:.4f} eV")
    print(f"Converged: {result.converged} "
          f"({result.n_scf_iterations} SCF iterations)")
    print(f"Reports written to: {out_dir}")
    print("  - report.html      (full, human-readable)")
    print("  - parameters.html  (every parameter explained)")
    print("  - summary.md")
    print("=" * 60)

    links = publish_and_get_links(
        "Si", "01_scf_validation", out_dir,
        f"Bulk Si SCF 검증. E={result.energy_ev:.4f} eV, "
        f"{result.n_scf_iterations} iterations 수렴.",
    )
    print_links(links)


if __name__ == "__main__":
    main()
