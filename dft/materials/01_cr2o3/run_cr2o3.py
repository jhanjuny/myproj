r"""Cr2O3 (corundum) — 자성 + DFT+U 첫 계산.

Si와 달리 여기서 처음 등장하는 것:
  1) nspin=2  — 스핀 분극(up/down 밀도 분리)
  2) 반강자성(AFM) 정렬 — c축을 따라 네 Cr을 +-+- 로 배열
     (ASE가 초기 자기모멘트 부호에 따라 Cr을 Cr/Cr1 두 species로 자동 분리)
  3) DFT+U  — Cr 3d에 Hubbard U (HUBBARD 카드, ASE additional_cards 경로)

PBE만으로는 Cr2O3를 금속으로 오판한다. +U가 국소 3d 반발을 보정해 자성 절연체
바닥상태를 되살린다. (배경은 dft/CONCEPTS.md §6, §9, §10)

Run:
    .\dft\run.ps1 dft\materials\01_cr2o3\run_cr2o3.py
    .\dft\run.ps1 dft\materials\01_cr2o3\run_cr2o3.py --u 4.0 --kpts 6 --nprocs 6
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from ase.spacegroup import crystal

DFT_ROOT = Path(__file__).resolve().parents[2]
if str(DFT_ROOT) not in sys.path:
    sys.path.insert(0, str(DFT_ROOT))

from qe_lab import run_scf  # noqa: E402
from qe_lab.publish import print_links, publish_and_get_links  # noqa: E402


def build_cr2o3(a: float, c: float, z_cr: float, x_o: float):
    """Corundum Cr2O3 primitive rhombohedral cell (4 Cr + 6 O = 10 atoms)."""
    return crystal(
        symbols=["Cr", "O"],
        basis=[(0.0, 0.0, z_cr), (x_o, 0.0, 0.25)],
        spacegroup=167,                       # R-3c
        cellpar=[a, a, c, 90, 90, 120],
        primitive_cell=True,
    )


def set_afm_moments(atoms, moment: float) -> None:
    """Assign +-+- along the c-axis to the four Cr (sorted by cartesian z)."""
    syms = atoms.get_chemical_symbols()
    z = atoms.get_positions()[:, 2]
    cr_by_z = sorted((i for i, s in enumerate(syms) if s == "Cr"), key=lambda i: z[i])
    mag = np.zeros(len(atoms))
    for rank, i in enumerate(cr_by_z):
        mag[i] = moment if rank % 2 == 0 else -moment
    atoms.set_initial_magnetic_moments(mag)


def main() -> None:
    p = argparse.ArgumentParser(description="Cr2O3 corundum AFM + DFT+U SCF.")
    p.add_argument("--a", type=float, default=4.958, help="hexagonal a [A].")
    p.add_argument("--c", type=float, default=13.594, help="hexagonal c [A].")
    p.add_argument("--z-cr", type=float, default=0.34751, help="Cr Wyckoff 12c z.")
    p.add_argument("--x-o", type=float, default=0.30536, help="O Wyckoff 18e x.")
    p.add_argument("--u", type=float, default=3.5, help="Hubbard U on Cr 3d [eV].")
    p.add_argument("--moment", type=float, default=3.0, help="AFM seed |m| per Cr [uB].")
    p.add_argument("--kpts", type=int, default=4, help="MP grid density.")
    p.add_argument("--ecutwfc", type=float, default=None, help="override cutoff [Ry].")
    p.add_argument("--mixing-beta", type=float, default=0.3, help="density mixing.")
    p.add_argument("--degauss", type=float, default=0.01, help="smearing width [Ry].")
    p.add_argument("--nprocs", type=int, default=6, help="MPI ranks.")
    args = p.parse_args()

    atoms = build_cr2o3(args.a, args.c, args.z_cr, args.x_o)
    set_afm_moments(atoms, args.moment)

    # QE 7.x HUBBARD card. ASE splits Cr into 'Cr'/'Cr1' by spin sign, so U is
    # placed on BOTH sublattice labels. ortho-atomic projectors recommended.
    hubbard = (
        "HUBBARD (ortho-atomic)\n"
        f"U Cr-3d {args.u}\n"
        f"U Cr1-3d {args.u}\n"
    )

    is_default_u = abs(args.u - 3.5) < 1e-9
    out_dir = Path(__file__).resolve().parent / ("outputs" if is_default_u else f"outputs_u{args.u:g}")
    label = "cr2o3_afm_u" if is_default_u else f"cr2o3_afm_u{args.u:g}"
    try_name = "01_scf_afm_u" if is_default_u else f"06_scf_afm_u{args.u:g}"
    result = run_scf(
        atoms,
        label=label,
        out_dir=out_dir,
        kpts=(args.kpts, args.kpts, args.kpts),
        koffset=(0, 0, 0),
        nspin=2,                       # spin-polarized
        additional_cards=hubbard,      # DFT+U
        occupations="smearing",        # robust SCF; gap/DOS is a follow-up step
        smearing="mv",
        degauss=args.degauss,
        conv_thr=1e-6,
        mixing_beta=args.mixing_beta,  # lower than Si: TM oxides mix harder
        ecutwfc=args.ecutwfc,
        nprocs=args.nprocs,
        title=f"Cr2O3 corundum — AFM + DFT+U (U={args.u} eV)",
        description=("반강자성 Cr2O3에 Cr 3d Hubbard U를 가한 스핀 분극 SCF. "
                     "nspin=2, AFM +-+- 정렬, DFT+U(HUBBARD 카드)를 처음 도입한다."),
    )

    print("=" * 60)
    print(f"Cr2O3 AFM+U (U={args.u} eV) done.")
    print(f"E = {result.energy_ev:.4f} eV ({result.energy_ry:.6f} Ry)")
    print(f"Converged: {result.converged} ({result.n_scf_iterations} iters)")
    if result.total_mag is not None:
        print(f"Total magnetization:    {result.total_mag:.3f} uB/cell (AFM -> ~0 기대)")
    if result.abs_mag is not None:
        print(f"Absolute magnetization: {result.abs_mag:.3f} uB/cell")
    if result.fermi_ev is not None:
        print(f"Fermi energy: {result.fermi_ev:.4f} eV")
    print(f"Reports: {out_dir}\\report.html")
    print("=" * 60)

    mag_note = f", |m|={result.abs_mag/4:.2f} uB/Cr" if result.abs_mag else ""
    links = publish_and_get_links(
        "Cr2O3", try_name, out_dir,
        f"AFM + DFT+U(U={args.u} eV) SCF. E={result.energy_ev:.2f} eV{mag_note}.",
    )
    print_links(links)


if __name__ == "__main__":
    main()
