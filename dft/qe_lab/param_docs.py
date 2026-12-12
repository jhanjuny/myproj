"""Educational glossary of Quantum ESPRESSO input parameters (Korean).

This is the heart of the "understand every parameter" goal: every knob that a
run script sets is documented here with (1) which namelist it belongs to,
(2) what it physically means, (3) its unit, and (4) how a sensible value is
chosen. The report generator renders this next to the actual values used, so
each calculation is self-explaining.

Grow this dict as new parameters are introduced (magnetism, DFT+U, phonons...).
"""

from __future__ import annotations

# section: which QE namelist / card the key lives in
# ko:      plain-language meaning in Korean
# unit:    physical unit (or "-" if dimensionless / an enum)
# note:    how the value is typically chosen / what to watch out for
PARAM_DOCS: dict[str, dict[str, str]] = {
    # ---------------- &control ----------------
    "calculation": {
        "section": "&control",
        "ko": "계산 종류. 'scf'=단일 구조의 전자밀도 자기일관 계산, 'relax'=원자 위치 최적화, 'vc-relax'=셀+원자 최적화, 'nscf'/'bands'=고정 밀도에서 고정밀 k-점/밴드.",
        "unit": "-",
        "note": "가장 기본은 'scf'. 밴드구조는 scf(밀도 확정) → bands(경로 위 에너지) 2단계로 진행.",
    },
    "prefix": {
        "section": "&control",
        "ko": "출력 파일 이름의 접두어. outdir 안에 <prefix>.save/ 등이 생성됨.",
        "unit": "-",
        "note": "물질/계산마다 고유하게 두면 scratch가 섞이지 않음.",
    },
    "outdir": {
        "section": "&control",
        "ko": "파동함수·전자밀도 등 대용량 임시 파일이 저장되는 디렉토리.",
        "unit": "path",
        "note": "repo가 아닌 WSL 로컬(~/dft_scratch)에 두어 속도↑, git 오염 방지.",
    },
    "pseudo_dir": {
        "section": "&control",
        "ko": "UPF pseudopotential 파일들이 있는 폴더. (ASE에서는 EspressoProfile이 설정)",
        "unit": "path",
        "note": "SSSP efficiency 세트를 가리킴.",
    },
    "verbosity": {
        "section": "&control",
        "ko": "출력 상세도. 'high'로 두면 Fermi 에너지·밴드별 점유수 등 진단 정보가 더 나옴.",
        "unit": "-",
        "note": "학습 단계에서는 'high' 권장.",
    },
    "tprnfor": {
        "section": "&control",
        "ko": "각 원자에 걸리는 힘(force)을 계산·출력할지 여부.",
        "unit": "bool",
        "note": "구조가 평형인지(힘≈0) 확인할 때 유용. relax에는 필수.",
    },
    "tstress": {
        "section": "&control",
        "ko": "셀에 걸리는 stress tensor(→ 압력)를 계산할지 여부.",
        "unit": "bool",
        "note": "격자상수가 적절한지(압력≈0) 진단. vc-relax에 필수.",
    },
    "disk_io": {
        "section": "&control",
        "ko": "디스크 입출력 정도. 'low'/'nowf'는 파동함수 저장을 줄여 /mnt 경계에서 속도↑.",
        "unit": "-",
        "note": "이후 nscf/bands가 밀도를 필요로 하면 'medium' 이상 필요.",
    },

    # ---------------- &system ----------------
    "ibrav": {
        "section": "&system",
        "ko": "Bravais 격자 종류 코드. 0이면 CELL_PARAMETERS로 셀 벡터를 직접 지정.",
        "unit": "-",
        "note": "ASE는 보통 ibrav=0 + 명시적 셀 벡터를 사용(임의 구조에 안전).",
    },
    "ecutwfc": {
        "section": "&system",
        "ko": "파동함수(Kohn-Sham orbital) 전개에 쓰는 plane-wave 운동에너지 cutoff. 클수록 basis가 커져 정확↑·비용↑.",
        "unit": "Ry",
        "note": "SSSP 권장값에서 시작하고, 총에너지가 수렴할 때까지 올려보며 검증(convergence test).",
    },
    "ecutrho": {
        "section": "&system",
        "ko": "전자밀도/포텐셜을 표현하는 FFT 격자의 cutoff. norm-conserving은 4×ecutwfc, ultrasoft/PAW는 8~12×가 필요.",
        "unit": "Ry",
        "note": "SSSP JSON이 pseudo별로 검증된 값을 제공. 부족하면 밀도에 aliasing 오차 발생.",
    },
    "occupations": {
        "section": "&system",
        "ko": "에너지 준위의 점유(occupation) 방식. 'fixed'=절연체(정수 점유), 'smearing'=금속(부드러운 점유), 'tetrahedra'=정밀 DOS.",
        "unit": "-",
        "note": "금속에 'fixed'를 쓰면 SCF가 발산·진동. 처음엔 'smearing'이 안전한 범용 기본값.",
    },
    "smearing": {
        "section": "&system",
        "ko": "smearing 함수 종류. 'gaussian', 'mp'(Methfessel-Paxton), 'mv'(Marzari-Vanderbilt cold), 'fd'(Fermi-Dirac).",
        "unit": "-",
        "note": "금속 총에너지에는 'mv'/'mp'가 degauss 의존성이 작아 선호됨.",
    },
    "degauss": {
        "section": "&system",
        "ko": "smearing 폭. Fermi 준위 근처를 얼마나 부드럽게 뭉갤지. 클수록 k-점 수렴 쉬움·물리적 온도 오차↑.",
        "unit": "Ry",
        "note": "전형적으로 0.005~0.02 Ry. 값과 k-점을 함께 수렴시켜야 함.",
    },
    "nat": {
        "section": "&system",
        "ko": "단위셀 안의 원자 총 개수. (ASE가 구조에서 자동 설정)",
        "unit": "-",
        "note": "ATOMIC_POSITIONS 줄 수와 일치해야 함.",
    },
    "ntyp": {
        "section": "&system",
        "ko": "원소 '종류'의 수. 같은 원소라도 자기모멘트/U를 다르게 주려면 별도 종류로 나눔.",
        "unit": "-",
        "note": "반강자성처럼 up/down Cr을 구분할 때 Cr1, Cr2로 ntyp를 늘림.",
    },
    "nspin": {
        "section": "&system",
        "ko": "스핀 자유도. 1=비자성(spin-unpolarized), 2=collinear 자성(up/down 분리), 4=noncollinear.",
        "unit": "-",
        "note": "자성 산화물(Cr, Ni)에는 nspin=2가 필수.",
    },
    "starting_magnetization": {
        "section": "&system",
        "ko": "각 원소 종류의 초기 스핀 편극(−1~+1). SCF의 자성 바닥상태 탐색 출발점.",
        "unit": "-",
        "note": "반강자성은 같은 원소를 +/−로 나눠 지정. 초기값이 나쁘면 엉뚱한 자성해로 수렴할 수 있음.",
    },
    "nbnd": {
        "section": "&system",
        "ko": "계산할 밴드(에너지 준위) 개수. 기본은 전자수/2 + 약간의 여유.",
        "unit": "-",
        "note": "smearing/빈 상태 DOS를 보려면 여유 밴드를 더 둠.",
    },
    "input_dft": {
        "section": "&system",
        "ko": "교환-상관(XC) 범함수를 강제 지정. 보통 UPF에 내장된 PBE를 그대로 사용.",
        "unit": "-",
        "note": "pseudo와 XC가 일치해야 함(PBE pseudo엔 PBE).",
    },

    # ---------------- &electrons ----------------
    "conv_thr": {
        "section": "&electrons",
        "ko": "SCF 수렴 판정 임계값. 연속 반복 간 추정 에너지 차이(총에너지)가 이 값보다 작으면 수렴 종료.",
        "unit": "Ry",
        "note": "1e-6 정도가 표준. 힘/포논은 더 빡빡하게(1e-8~1e-10).",
    },
    "mixing_beta": {
        "section": "&electrons",
        "ko": "전자밀도 mixing 비율. 새 밀도를 얼마나 섞을지. 작을수록 안정(느림), 클수록 빠름(발산 위험).",
        "unit": "-",
        "note": "0.7 기본. 자성/전이금속 산화물에서 진동하면 0.2~0.3으로 낮춤.",
    },
    "mixing_mode": {
        "section": "&electrons",
        "ko": "밀도 mixing 방식. 'plain', 'local-TF'(금속/큰 셀), 'TF'.",
        "unit": "-",
        "note": "수렴이 어려운 계에서 'local-TF'가 도움이 되기도 함.",
    },
    "electron_maxstep": {
        "section": "&electrons",
        "ko": "SCF 최대 반복 횟수. 이 안에 conv_thr를 못 맞추면 미수렴으로 종료.",
        "unit": "-",
        "note": "기본 100. 어려운 계는 늘리되, 대개는 mixing/초기값을 손보는 게 정답.",
    },
    "diagonalization": {
        "section": "&electrons",
        "ko": "각 SCF 스텝의 Hamiltonian 대각화 알고리즘. 'david'(기본, 빠름), 'cg'(느리지만 견고), 'ppcg'/'paro'.",
        "unit": "-",
        "note": "david가 메모리 부족/불안정하면 'cg'로 전환.",
    },

    # ---------------- K_POINTS card ----------------
    "kpts": {
        "section": "K_POINTS",
        "ko": "Brillouin zone를 이산 샘플링하는 Monkhorst-Pack 격자 (n1×n2×n3). 클수록 정확·비용↑.",
        "unit": "-",
        "note": "금속일수록 조밀해야 함. 격자상수에 반비례로 잡음(작은 셀=촘촘). 반드시 수렴 테스트.",
    },
    "koffset": {
        "section": "K_POINTS",
        "ko": "MP 격자를 반칸 이동(shift)할지. (1,1,1)이면 Γ을 피해 대칭점 중복을 줄임.",
        "unit": "-",
        "note": "고정 점유(절연체)·nscf에서는 Γ 포함이 필요할 때가 있어 (0,0,0)을 쓰기도 함.",
    },

    # ---------------- HUBBARD card (DFT+U, QE >= 7.1) ----------------
    "hubbard_u": {
        "section": "HUBBARD",
        "ko": "특정 원자의 국소 궤도(예: Cr 3d)에 가하는 on-site 반발 보정 U. 강상관 3d/4f 전자의 자기상호작용 오차를 줄여 밴드갭·자성을 교정.",
        "unit": "eV",
        "note": "값은 문헌/실험 맞춤 또는 hp.x의 linear-response로 스스로 계산. 임의로 크게 주면 결과가 U에 끌려감.",
    },
    "hubbard_manifold": {
        "section": "HUBBARD",
        "ko": "U를 가할 궤도 manifold 지정(예: '3d'). QE 7.x HUBBARD 카드 문법: `U <atom>-<manifold> <value>`.",
        "unit": "-",
        "note": "ortho-atomic/atomic projector 선택도 이 카드 상단에서 지정.",
    },
}


def describe(key: str) -> dict[str, str]:
    """Return the doc entry for a parameter key (case-insensitive)."""
    k = key.lower()
    if k in PARAM_DOCS:
        return PARAM_DOCS[k]
    return {"section": "?", "ko": "(설명 미등록 — param_docs.py에 추가 필요)", "unit": "-", "note": ""}
