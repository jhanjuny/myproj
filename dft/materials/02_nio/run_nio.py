r"""NiO (rocksalt, AFM-II) — 첫 계산: 자성 + DFT+U.

새 물질이지만 이론은 Cr2O3(01_cr2o3)에서 다 배운 것들의 재사용이다: nspin=2,
반강자성, HUBBARD 카드. 유일하게 새로운 부분은 **자기구조**다 — NiO의 반강자성은
Cr2O3처럼 결정 구조 안에 이미 내장된 사이트 구분(Cr vs Cr at다른 site)이 아니라,
"화학적으로는 완전히 동일한 rocksalt 결정을 어떻게 스핀만 다르게 배열하는가"의 문제다.

## 구조 배경 (study_NiO.html 참고)

rocksalt(암염) 구조는 Ni, O가 각각 FCC 부격자를 이루며 서로 겹쳐진 형태다. 화학적으로는
모든 Ni 자리가 동등하지만, **AFM-II**(실제 NiO의 바닥상태)는 (111) 결정면을 따라
Ni 스핀이 위-아래-위-아래로 번갈아 배열된다. 이 교대 배열은 화학적 원시셀(1 Ni + 1 O)
보다 2배 큰 셀에서만 표현 가능하다 — "화학 단위胞"와 "자성 단위胞"가 다르다는 뜻.

이 스크립트는 그 자성 단위胞(2 Ni + 2 O = 4원자, rhombohedral)를 다음 방법으로 만든다:
    1) ASE로 화학적 원시 rocksalt 셀(1 Ni + 1 O)을 만든다.
    2) 변환행렬 P = [[1,-1,0],[0,1,-1],[1,1,0]] (det=2)로 슈퍼셀을 만든다.
       -> 이 P가 왜 맞는지: 원시격자벡터 a1,a2,a3가 [111] 방향으로 전부 동일하게
          투영되므로, 정수배열 (n1,n2,n3)의 [111] 위치는 (n1+n2+n3)에 비례한다.
          같은 스핀을 유지하려면 이동벡터의 (n1+n2+n3)합이 **짝수**여야 한다
          (홀수만큼 이동하면 반대 스핀 평면으로 넘어가버림). P의 처음 두 행(합=0)은
          같은 평면 안의 이동, 마지막 행(합=2)이 "두 칸 건너뛰어 같은 스핀 평면으로"
          가는 벡터다 — 그 결과 Ni 2개가 정확히 서로 다른 두 평면에 하나씩 나뉜다
          (직접 좌표를 찍어 확인한 뒤 채택한 구성, 임의 추측 아님).
    3) 두 Ni을 [111] 투영값으로 정렬해 +moment/-moment를 번갈아 부여한다.

Run:
    .\dft\run.ps1 dft\materials\02_nio\run_nio.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from ase.build import bulk, make_supercell

DFT_ROOT = Path(__file__).resolve().parents[2]
if str(DFT_ROOT) not in sys.path:
    sys.path.insert(0, str(DFT_ROOT))

from qe_lab import run_scf  # noqa: E402
from qe_lab.publish import print_links, publish_and_get_links  # noqa: E402

# AFM-II doubling transform: rows are integer coefficients of the primitive
# rocksalt lattice vectors a1,a2,a3. First two rows sum to 0 (stay within one
# (111) plane's spin), the last row sums to 2 (jump two plane-spacings ->
# same spin two planes over). Verified empirically: gives exactly 2 Ni atoms
# on 2 distinct [111] planes (not e.g. the naive cubic 8-atom cell, which
# splits Ni 1:3 and cannot represent AFM-II at all).
_AFM_II_TRANSFORM = np.array([[1, -1, 0], [0, 1, -1], [1, 1, 0]])


def build_nio(a: float = 4.17):
    """Rocksalt NiO, AFM-II magnetic primitive cell (Ni2O2, 4 atoms)."""
    prim = bulk("NiO", crystalstructure="rocksalt", a=a, cubic=False)
    return make_supercell(prim, _AFM_II_TRANSFORM)


def set_afm2_moments(atoms, moment: float) -> None:
    """+-moment on the two Ni atoms, ordered by their [111] projection so the
    assignment is deterministic and matches the AFM-II alternation."""
    syms = atoms.get_chemical_symbols()
    pos = atoms.get_positions()
    n111 = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
    ni_idx = sorted((i for i, s in enumerate(syms) if s == "Ni"),
                    key=lambda i: pos[i] @ n111)
    mag = np.zeros(len(atoms))
    for rank, i in enumerate(ni_idx):
        mag[i] = moment if rank % 2 == 0 else -moment
    atoms.set_initial_magnetic_moments(mag)


def main() -> None:
    p = argparse.ArgumentParser(description="NiO rocksalt AFM-II + DFT+U SCF.")
    p.add_argument("--a", type=float, default=4.17, help="rocksalt cubic lattice constant [A].")
    p.add_argument("--u", type=float, default=5.3,
                   help="Hubbard U on Ni 3d [eV] (literature Dudarev U_eff, e.g. Dudarev 1998).")
    p.add_argument("--moment", type=float, default=2.0, help="AFM seed |m| per Ni [uB] (Ni2+ d8, S=1).")
    p.add_argument("--kpts", type=int, default=4, help="MP grid density.")
    p.add_argument("--ecutwfc", type=float, default=None, help="override cutoff [Ry].")
    p.add_argument("--mixing-beta", type=float, default=0.3, help="density mixing.")
    p.add_argument("--degauss", type=float, default=0.01, help="smearing width [Ry].")
    p.add_argument("--nprocs", type=int, default=3, help="MPI ranks (sharing CPU with Cr2O3 relax).")
    args = p.parse_args()

    atoms = build_nio(args.a)
    set_afm2_moments(atoms, args.moment)

    # BUG FIX: ASE splits same-element atoms with opposite starting_magnetization
    # into separate species (Ni, Ni1) for the ATOMIC_SPECIES card -- exactly like
    # Cr/Cr1 in Cr2O3. The HUBBARD card must list U for BOTH labels, or the second
    # sublattice silently gets U=0 (plain PBE) while the other gets U=args.u,
    # breaking the AFM symmetry. (Caught by inspecting the generated espresso.pwi.)
    hubbard = f"HUBBARD (ortho-atomic)\nU Ni-3d {args.u}\nU Ni1-3d {args.u}\n"

    out_dir = Path(__file__).resolve().parent / "outputs"
    result = run_scf(
        atoms,
        label="nio_afm2_u",
        out_dir=out_dir,
        kpts=(args.kpts, args.kpts, args.kpts),
        koffset=(0, 0, 0),
        nspin=2,
        additional_cards=hubbard,
        occupations="smearing",
        smearing="mv",
        degauss=args.degauss,
        conv_thr=1e-6,
        mixing_beta=args.mixing_beta,
        ecutwfc=args.ecutwfc,
        nprocs=args.nprocs,
        title=f"NiO rocksalt — AFM-II + DFT+U (U={args.u} eV)",
        description=("반강자성(AFM-II) NiO에 Ni 3d Hubbard U를 가한 스핀 분극 SCF. "
                     "Cr2O3와 달리 자기 단위胞 자체를 화학 원시셀의 2배로 직접 구성한다 "
                     "([111] 방향 doubling transform, 좌표로 직접 검증)."),
    )

    print("=" * 60)
    print(f"NiO AFM-II+U (U={args.u} eV) done.")
    print(f"E = {result.energy_ev:.4f} eV ({result.energy_ry:.6f} Ry)")
    print(f"Converged: {result.converged} ({result.n_scf_iterations} iters)")
    if result.total_mag is not None:
        print(f"Total magnetization:    {result.total_mag:.3f} uB/cell (AFM -> ~0 기대)")
    if result.abs_mag is not None:
        print(f"Absolute magnetization: {result.abs_mag:.3f} uB/cell (2 Ni -> ~{2*args.moment:.1f} 근처 기대)")
    if result.fermi_ev is not None:
        print(f"Fermi energy: {result.fermi_ev:.4f} eV")
    if result.gap_ev is not None:
        print(f"Band gap: {result.gap_ev:.4f} eV")
    print(f"Reports: {out_dir}\\report.html")
    print("=" * 60)

    mag_note = f", |m|={result.abs_mag/2:.2f} uB/Ni" if result.abs_mag else ""
    gap_note = f", 갭={result.gap_ev:.2f}eV" if result.gap_ev else ""
    links = publish_and_get_links(
        "NiO", "01_scf_afm2_u", out_dir,
        f"AFM-II + DFT+U(U={args.u} eV) SCF (첫 계산). E={result.energy_ev:.2f} eV{mag_note}{gap_note}.",
    )
    print_links(links)


if __name__ == "__main__":
    main()
