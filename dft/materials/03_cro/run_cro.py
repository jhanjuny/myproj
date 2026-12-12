r"""CrO (altermagnetic AFM3* phase) — 첫 계산: 자성 + DFT+U.

## 배경 (교수님 PPT `CrO-material-design-results.pptx` 분석 결과)

CrO는 단순 반강자성 산화물이 아니라 **알터마그네틱(altermagnetic, AM)** 후보 물질로
연구되었다. 알터마그네트는 강자성(FM)·반강자성(AFM)에 이은 "제3의 자기 질서"로,
순 자화는 0이지만(AFM처럼) 스핀-업/스핀-다운 부격자가 (반전이나 평행이동이 아니라)
**회전**으로 연결되어 있어 밴드 구조에서 자화 없이도 스핀 분리가 나타난다.

PPT는 2x2x2 슈퍼셀에서 4가지 반강자성 배열(AFM1~AFM4)을 비교했고, `*` 표시(AFM3*,
AFM4*)가 알터마그네틱 위상이다:

| 위상    | 상대 에너지 (eV/atom) | |m|/Cr (uB) | 비고                     |
|--------|----------------------|-------------|--------------------------|
| AFM1   | 0 (바닥상태)          | 3.197       | 단순 AFM, 알터마그네틱 아님 |
| AFM2   | +0.0045              | 2.949       | 알터마그네틱 아님          |
| AFM3*  | +0.0964              | 2.899       | **알터마그네틱, AM 중 최안정** |
| AFM4*  | +0.1025              | 2.939       | 알터마그네틱 (uudd 주기)   |

(GGA+U, U=3.5 eV 기준. 이 스크립트는 AFM3*만 다룬다.)

## 구조: 왜 기존 CrO_source.cif가 정답인가

PPT는 고대칭 모상(P4_2/mmc, #131)에서 AFM3* 배열을 걸면 Z점(0,0,1/2)에서 허수 포논이
나타나고, 이 불안정성이 원자를 c축 방향으로 변위시켜 **P4_3 2 2 (#95)** 구조로
완화(mechanically stable)된다고 설명한다. 이 완화된 구조의 격자상수·공간군 번호·
Wyckoff 위치가 `tight binding/cro_minimal/CrO_source.cif` (FINDSYM 출력, P 43 2 2,
#95, a=b=3.068 A, c=10.379 A)와 정확히 일치 — 즉 그 CIF는 이미 AFM3*의 (완화된)
원자 배치 그 자체다. 스핀만 결정하면 된다.

## 스핀 배열: 좌표로 직접 검증 (NiO/Cr2O3에서 배운 원칙 재적용)

CIF에는 Cr 원자가 Wyckoff 4b 하나(대칭 전개 전 1개)만 명시되어 있어, ASE로 공간군
대칭 연산을 전개해 실제 4개 Cr 좌표를 확인했다:

    idx 0: (0.500, 0.102, z=0.00)
    idx 3: (0.102, 0.500, z=0.25)
    idx 1: (0.500, 0.898, z=0.50)
    idx 2: (0.898, 0.500, z=0.75)

PPT 슬라이드 3의 구조 그림(Cr1-Cr4-Cr2-Cr3 순서로 스핀이 위-아래-위-아래로 정확히
번갈아 나타남)과 대조한 결과, **z좌표 오름차순으로 스핀을 단순 교대(+,-,+,-)** 시키면
AFM3*가 정확히 재현된다 — Cr2O3의 "z로 정렬 후 +-+- 교대"와 동일한 패턴이라 별도의
슈퍼셀 구성(NiO처럼)이 필요 없다.

Run:
    .\dft\run.ps1 dft\materials\03_cro\run_cro.py
    .\dft\run.ps1 dft\materials\03_cro\run_cro.py --u 3.5 --kpts 6 --nprocs 6
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from ase.io import read as ase_read

DFT_ROOT = Path(__file__).resolve().parents[2]
if str(DFT_ROOT) not in sys.path:
    sys.path.insert(0, str(DFT_ROOT))

from qe_lab import run_scf  # noqa: E402
from qe_lab.publish import print_links, publish_and_get_links  # noqa: E402

CIF_PATH = DFT_ROOT.parent / "tight binding" / "cro_minimal" / "CrO_source.cif"


def build_cro():
    """AFM3* 위상의 (포논 완화된) 원자 구조. P4_3 2 2 (#95), Cr4O4 = 8원자.

    교수님이 FINDSYM으로 만든 CIF를 그대로 읽는다 (재구성이 아니라 원본 재사용
    -- 좌표를 임의로 다시 유도하면 실수 소지가 생긴다).
    """
    return ase_read(CIF_PATH)


def set_afm3_moments(atoms, moment: float) -> None:
    """AFM3*: 4개 Cr을 cartesian z로 정렬 후 +-+- 교대.

    PPT 슬라이드 3 그림(Cr1-Cr4-Cr2-Cr3 순서로 위-아래-위-아래)과 대조 검증한 배열.
    """
    syms = atoms.get_chemical_symbols()
    z = atoms.get_positions()[:, 2]
    cr_by_z = sorted((i for i, s in enumerate(syms) if s == "Cr"), key=lambda i: z[i])
    if len(cr_by_z) != 4:
        raise ValueError(f"expected 4 Cr atoms (Wyckoff 4b), got {len(cr_by_z)}")
    mag = np.zeros(len(atoms))
    for rank, i in enumerate(cr_by_z):
        mag[i] = moment if rank % 2 == 0 else -moment
    atoms.set_initial_magnetic_moments(mag)


def main() -> None:
    p = argparse.ArgumentParser(description="CrO AFM3* (altermagnetic) + DFT+U SCF.")
    p.add_argument("--u", type=float, default=3.5, help="Hubbard U on Cr 3d [eV] (PPT 기준값).")
    p.add_argument("--moment", type=float, default=3.0, help="AFM 초기 seed |m| per Cr [uB].")
    p.add_argument("--kpts-ab", type=int, default=6, help="MP grid (a,b 방향).")
    p.add_argument("--kpts-c", type=int, default=2, help="MP grid (c 방향, a,b보다 셀이 길어 더 성기게).")
    p.add_argument("--ecutwfc", type=float, default=None, help="override cutoff [Ry].")
    p.add_argument("--mixing-beta", type=float, default=0.3, help="density mixing.")
    p.add_argument("--degauss", type=float, default=0.01, help="smearing width [Ry].")
    p.add_argument("--nprocs", type=int, default=6, help="MPI ranks.")
    args = p.parse_args()

    atoms = build_cro()
    set_afm3_moments(atoms, args.moment)

    # BUG 재발 방지 (NiO에서 배운 교훈): ASE가 반대 스핀의 Cr을 Cr/Cr1 두 species로
    # 자동 분리한다. HUBBARD 카드는 반드시 둘 다 지정해야 한다.
    hubbard = (
        "HUBBARD (ortho-atomic)\n"
        f"U Cr-3d {args.u}\n"
        f"U Cr1-3d {args.u}\n"
    )

    is_default_u = abs(args.u - 3.5) < 1e-9
    out_dir = Path(__file__).resolve().parent / ("outputs" if is_default_u else f"outputs_u{args.u:g}")
    label = "cro_afm3_u" if is_default_u else f"cro_afm3_u{args.u:g}"
    result = run_scf(
        atoms,
        label=label,
        out_dir=out_dir,
        kpts=(args.kpts_ab, args.kpts_ab, args.kpts_c),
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
        title=f"CrO AFM3* (altermagnetic) — DFT+U (U={args.u} eV)",
        description=("교수님 PPT에서 가장 안정적인 알터마그네틱(AM) 후보로 지목된 "
                     "AFM3* 위상의 첫 SCF. P4_3 2 2 (#95), c축 방향 +-+- 층상 스핀 배열."),
    )

    print("=" * 60)
    print(f"CrO AFM3*+U (U={args.u} eV) done.")
    print(f"E = {result.energy_ev:.4f} eV ({result.energy_ry:.6f} Ry)")
    print(f"Converged: {result.converged} ({result.n_scf_iterations} iters)")
    if result.total_mag is not None:
        print(f"Total magnetization:    {result.total_mag:.3f} uB/cell (AFM -> ~0 기대)")
    if result.abs_mag is not None:
        m_per_cr = result.abs_mag / 4
        print(f"Absolute magnetization: {result.abs_mag:.3f} uB/cell -> |m|={m_per_cr:.3f} uB/Cr "
              f"(PPT 보고값 2.899 uB/Cr과 비교)")
    if result.fermi_ev is not None:
        print(f"Fermi energy: {result.fermi_ev:.4f} eV")
    if result.gap_ev is not None:
        print(f"Band gap: {result.gap_ev:.4f} eV")
    print(f"Reports: {out_dir}\\report.html")
    print("=" * 60)

    mag_note = f", |m|={result.abs_mag/4:.3f} uB/Cr" if result.abs_mag else ""
    gap_note = f", 갭={result.gap_ev:.2f}eV" if result.gap_ev else ""
    try_name = "01_scf_afm3_u" if is_default_u else f"04_scf_afm3_u{args.u:g}"
    desc = (
        f"AFM3*(altermagnetic) + DFT+U(U={args.u} eV) SCF (첫 계산). "
        f"E={result.energy_ev:.2f} eV{mag_note}{gap_note}. PPT 보고값: |m|=2.899 uB/Cr."
        if is_default_u else
        f"AFM3*(altermagnetic) + DFT+U(U={args.u} eV, hp.x nq=2,2,2 자체 산출값) SCF. "
        f"E={result.energy_ev:.2f} eV{mag_note}{gap_note}. U=3.5(PPT) 결과와 비교."
    )
    links = publish_and_get_links("CrO", try_name, out_dir, desc)
    print_links(links)


if __name__ == "__main__":
    main()
