"""2D 알터마그넷 Cr2O 단층과 Cr2O/SrTiO3(001) 계면 — DFT+U 구조 이완.

## 무엇을 묻는 계산인가
Zhang et al., Nano Lett. 25, 16547 (2025)는 자유롭게 떠 있는(free-standing) Cr2O 단층
(a = 3.91 A, Cr1 위/Cr2 아래로 h = 0.56 A 버클링)이 Neel형 알터마그넷이라고 예측했다.
실제로 MBE로 키우려면 기판 위에 올라가야 하고, STO(001)(a = 3.905 A)가 격자상
-0.13 %로 거의 완벽하게 맞는다. 여기서 확인할 것:

1. 자유 단층 재현 — 우리 설정(QE, SSSP, U = 3.5 eV)이 논문의 a, h, 모멘트를 재현하는가
2. STO 위 적층 위치(registry) — Cr2O의 O가 Ti 위(T1), 빈자리(Sr 기둥) 위(T2),
   기판 O 위(T3) 중 어디가 안정한가, 흡착 에너지는 얼마인가
3. 기판이 알터자성을 깨는가 — 자유 단층에서 Cr1(위)와 Cr2(아래)를 잇는 대칭(S4)은
   z를 뒤집는다. 기판은 z 대칭을 깨므로 Cr1/Cr2가 비등가가 될 수 있다. 반대로 기판이
   버클링을 없애 두 Cr을 같은 높이로 만들면 C4 회전(z 반전 없음)이 두 부격자를 다시
   잇는다. 이완된 높이, Cr 모멘트, X/Y 점의 스핀별 고유값으로 판정한다.

## 실행 (WSL dft env)
    python run_cr2o.py --job free_vc       # 자유 단층, 2D 격자 이완 (AFM)
    python run_cr2o.py --job free_fm       # 같은 a에서 FM (자기 바닥상태 확인)
    python run_cr2o.py --job free_sto      # a = 3.905 (STO에 맞춘) 자유 단층 (흡착에너지 기준)
    python run_cr2o.py --job bare          # STO(001) TiO2 종단 맨 슬랩
    python run_cr2o.py --job slab --reg T1 --mag afm
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.calculators.espresso import Espresso, EspressoProfile
from ase.constraints import FixAtoms
from ase.io import read as ase_read

DFT_ROOT = Path(__file__).resolve().parents[2]
if str(DFT_ROOT) not in sys.path:
    sys.path.insert(0, str(DFT_ROOT))

from qe_lab import report  # noqa: E402
from qe_lab.paths import PSEUDO_DIR, pw_command, scratch_dir  # noqa: E402
from qe_lab.pseudos import pseudopotentials, recommended_cutoffs  # noqa: E402
from qe_lab.publish import print_links, publish_and_get_links  # noqa: E402
from qe_lab.runner import RY_TO_EV, ScfResult, _parse_pwo  # noqa: E402

HERE = Path(__file__).resolve().parent
A_STO = 3.905          # 실험 STO 격자상수 (A). 슬랩 면내 격자로 고정.
A_PAPER = 3.91         # 논문 Cr2O 최적 격자 (A)
H_PAPER = 0.56         # 논문 Cr1-Cr2 수직 거리 (A)
U_CR = 3.5             # Cr 3d Hubbard U (eV) — CrO(03_cro) 계산과 같은 값으로 통일
MOM = 3.5              # 초기 Cr 모멘트 seed (uB)

TRY_NAMES = {
    "free_vc": "01_free_afm_vcrelax",
    "free_fm": "02_free_fm_relax",
    "free_sto": "03_free_afm_a3905",
    "bare": "04_sto_bare_slab",
    ("slab", "T1", "afm"): "05_sto_T1_afm",
    ("slab", "T2", "afm"): "06_sto_T2_afm",
    ("slab", "T3", "afm"): "07_sto_T3_afm",
    ("slab", "T1", "fm"): "08_sto_T1_fm",
    ("slab", "T2", "fm"): "08_sto_T2_fm",
    ("slab", "T3", "fm"): "08_sto_T3_fm",
}
N_SUB = 10             # sto_slab 원자 수 (SrO 2 + TiO2 3 + SrO 2 + TiO2 3). 그 뒤 3개가 Cr2O(O, Cr1, Cr2)
FIXED_IDX = list(range(5))  # 아래 SrO + TiO2 (sto_slab 순서상 처음 5개) — slab_with_cr2o의 z 규칙과 같은 원자


# ---------------------------------------------------------------------------
# 구조 만들기
# ---------------------------------------------------------------------------

def cr2o_layer(a: float, h: float, z0: float, shift=(0.0, 0.0)) -> Atoms:
    """Cr2O 단층: O (0,0), Cr1 (1/2,0) 위로 +h/2, Cr2 (0,1/2) 아래로 -h/2.

    논문 그림 1(a,b): O가 정사각 격자의 꼭짓점, Cr이 변의 중점, Cr1/Cr2가 서로 반대
    방향으로 버클링. shift는 기판에 대한 면내 이동 (분율 좌표).
    """
    sx, sy = shift
    frac = [(0.0 + sx, 0.0 + sy), (0.5 + sx, 0.0 + sy), (0.0 + sx, 0.5 + sy)]
    zs = [z0, z0 + h / 2, z0 - h / 2]
    pos = [((fx % 1.0) * a, (fy % 1.0) * a, z) for (fx, fy), z in zip(frac, zs)]
    return Atoms("OCrCr", positions=pos)


def free_layer(a: float, vacuum: float = 15.0) -> Atoms:
    at = cr2o_layer(a, H_PAPER, z0=vacuum / 2)
    at.set_cell([a, a, vacuum])
    at.pbc = True
    return at


def sto_slab(a: float, z_bottom: float = 3.0) -> Atoms:
    """SrO / TiO2 / SrO / TiO2(top) — 2 단위포, TiO2 종단 (BHF 처리 표면)."""
    d = a / 2
    layers = []
    for k in range(4):
        z = z_bottom + k * d
        if k % 2 == 0:  # SrO
            layers += [("Sr", 0.5, 0.5, z), ("O", 0.0, 0.0, z)]
        else:           # TiO2
            layers += [("Ti", 0.0, 0.0, z), ("O", 0.5, 0.0, z), ("O", 0.0, 0.5, z)]
    syms = [s for s, *_ in layers]
    pos = [(fx * a, fy * a, z) for _, fx, fy, z in layers]
    return Atoms(syms, positions=pos)


REGISTRIES = {
    # 이름: (Cr2O 면내 이동, 설명)
    "T1": ((0.0, 0.0), "Cr2O의 O가 표면 Ti 바로 위, 두 Cr은 표면 O 위 (페로브스카이트 다음 층의 O 자리)"),
    "T2": ((0.5, 0.5), "Cr2O의 O가 빈자리(아래 Sr 기둥) 위, 두 Cr은 표면 O 위"),
    "T3": ((0.5, 0.0), "Cr2O의 O가 표면 O 위, Cr1은 Ti 위, Cr2는 빈자리 위 (C4 대칭이 처음부터 깨진 배치)"),
}


def slab_with_cr2o(reg: str, c: float = 26.0) -> tuple[Atoms, list[int]]:
    sub = sto_slab(A_STO)
    z_top = max(sub.positions[:, 2])
    shift, _ = REGISTRIES[reg]
    lay = cr2o_layer(A_STO, H_PAPER, z0=z_top + 2.3, shift=shift)
    at = sub + lay
    at.set_cell([A_STO, A_STO, c])
    at.pbc = True
    fixed = [i for i, p in enumerate(at.positions) if p[2] < z_top - A_STO + 0.1]  # 아래 SrO+TiO2 고정
    return at, fixed


def bare_slab(c: float = 26.0) -> tuple[Atoms, list[int]]:
    at = sto_slab(A_STO)
    z_top = max(at.positions[:, 2])
    at.set_cell([A_STO, A_STO, c])
    at.pbc = True
    fixed = [i for i, p in enumerate(at.positions) if p[2] < z_top - A_STO + 0.1]
    return at, fixed


def set_moments(at: Atoms, mag: str) -> None:
    """AFM: Cr1(+), Cr2(-) Neel. FM: 둘 다 +. ASE가 반대 스핀 Cr을 Cr/Cr1로 자동 분리."""
    cr = [i for i, s in enumerate(at.get_chemical_symbols()) if s == "Cr"]
    m = np.zeros(len(at))
    for k, i in enumerate(cr):
        m[i] = MOM if (mag == "fm" or k == 0) else -MOM
    at.set_initial_magnetic_moments(m)


# ---------------------------------------------------------------------------
# 실행
# ---------------------------------------------------------------------------

def run_pw(at: Atoms, *, label: str, out_dir: Path, kpts, calculation: str, nprocs: int,
           magnetic: bool, mag: str = "afm", dipole: bool = False, cell_dofree: str | None = None,
           title: str, description: str, electrons_extra: dict | None = None) -> tuple[ScfResult, Atoms]:
    out_dir.mkdir(parents=True, exist_ok=True)
    syms = at.get_chemical_symbols()
    ecutwfc, ecutrho, infos = recommended_cutoffs(syms)

    control = {"calculation": calculation, "prefix": label, "outdir": str(scratch_dir(label)),
               "verbosity": "high", "tprnfor": True, "tstress": True,
               "forc_conv_thr": 1.0e-3, "etot_conv_thr": 1.0e-4, "nstep": 80}
    system = {"ecutwfc": ecutwfc, "ecutrho": ecutrho, "occupations": "smearing",
              "smearing": "mv", "degauss": 0.01}
    electrons = {"conv_thr": 1.0e-7, "mixing_beta": 0.3, "electron_maxstep": 200}
    if dipole:
        control.update({"tefield": True, "dipfield": True})
        system.update({"edir": 3, "emaxpos": 0.88, "eopreg": 0.08, "eamp": 0.0})
        electrons["mixing_mode"] = "local-TF"
    electrons.update(electrons_extra or {})  # 2026-12-09: 두꺼운 슬랩용 섞기 조정 (cr2o_substrates.py)
    if magnetic:
        system["nspin"] = 2
    input_data = {"control": control, "system": system, "electrons": electrons,
                  "ions": {"ion_dynamics": "bfgs"}}
    if cell_dofree:
        input_data["cell"] = {"cell_dynamics": "bfgs", "cell_dofree": cell_dofree, "press_conv_thr": 0.5}

    cards = None
    if "Cr" in syms:
        # NiO 교훈: AFM이면 ASE가 Cr/Cr1로 나눈다 → HUBBARD 카드에 두 species 모두 넣는다.
        cards = "HUBBARD (ortho-atomic)\n" + f"U Cr-3d {U_CR}\n"
        if magnetic and mag == "afm":
            cards += f"U Cr1-3d {U_CR}\n"

    import os
    os.environ["OMP_NUM_THREADS"] = "1"
    # k-point 풀 병렬(-nk): 작은 셀 + 많은 k점에서는 G-공간 분할보다 훨씬 효율적이다.
    npool = nprocs if nprocs > 1 else 1
    profile = EspressoProfile(command=f"{pw_command(nprocs)} -nk {npool}", pseudo_dir=str(PSEUDO_DIR))
    kw = dict(profile=profile, directory=str(out_dir), pseudopotentials=pseudopotentials(syms),
              input_data=input_data, kpts=tuple(kpts), koffset=(0, 0, 0))
    if cards:
        kw["additional_cards"] = cards
    calc_atoms = at.copy()
    calc_atoms.calc = Espresso(**kw)

    result = ScfResult(label=label, out_dir=out_dir, input_data=input_data, kpts=tuple(kpts),
                       koffset=(0, 0, 0), pseudos=pseudopotentials(syms),
                       cutoff_sources=[{"symbol": i.symbol, "filename": i.filename,
                                        "cutoff_wfc": i.cutoff_wfc, "cutoff_rho": i.cutoff_rho}
                                       for i in infos])
    # pwi 검증: HUBBARD가 모든 Cr species를 덮는지 (NiO 버그 재발 방지)
    t0 = time.time()
    try:
        calc_atoms.get_potential_energy()
    except Exception as exc:  # 이완 중 수렴 문제 등 — 출력은 남기고 기록
        result.notes.append(f"ASE 예외: {type(exc).__name__}: {exc}")
    result.wall_seconds = time.time() - t0

    pwi = (out_dir / "espresso.pwi").read_text(encoding="utf-8", errors="replace")
    species = re.findall(r"^\s*(Cr\d*)\s+\d", pwi.split("ATOMIC_SPECIES")[1].split("ATOMIC_POSITIONS")[0], re.M)
    for sp in species:
        if f"U {sp}-3d" not in pwi:
            result.notes.append(f"경고: HUBBARD 카드에 {sp}-3d 누락")

    pwo_text = (out_dir / "espresso.pwo").read_text(encoding="utf-8", errors="replace")
    _parse_pwo(pwo_text, result)
    final = ase_read(str(out_dir / "espresso.pwo"), index=-1)
    report.write_reports(result, atoms=final, title=title, description=description)
    return result, final


# ---------------------------------------------------------------------------
# 결과 분석
# ---------------------------------------------------------------------------

def site_moments(pwo_text: str) -> list[float]:
    """verbosity=high의 마지막 'Magnetic moment per site' 블록 (원자 순서)."""
    blocks = re.split(r"Magnetic moment per site", pwo_text)
    if len(blocks) < 2:
        return []
    last = blocks[-1].split("\n\n")[0]
    return [float(x) for x in re.findall(r"magn=\s*(-?\d+\.\d+)", last)]


def _kblocks(pwo_text: str) -> dict:
    """마지막 SCF의 스핀별 [(kx, ky), 고유값 목록] (k는 2pi/alat 단위)."""
    tail = pwo_text.split("End of self-consistent calculation")[-1]
    out = {}
    for spin, tag in (("up", "SPIN UP"), ("down", "SPIN DOWN")):
        if tag not in tail:
            continue
        seg = tail.split(tag)[1]
        if spin == "up" and "SPIN DOWN" in seg:
            seg = seg.split("SPIN DOWN")[0]
        ks = []
        for m in re.finditer(r"k =\s*(-?\d+\.\d+)\s*(-?\d+\.\d+)\s*(-?\d+\.\d+)\s*\([^)]*\)\s*bands \(ev\):\s*\n(.*?)"
                             r"(?=\n\s*\n\s*occupation|\n\s*\n\s*k =|\n\s*\n\s*the Fermi|\Z)", seg, re.S):
            ks.append(((float(m.group(1)), float(m.group(2))),
                       [float(v) for v in re.findall(r"-?\d+\.\d+", m.group(4))]))
        out[spin] = ks
    return out


def zone_edge_eigs(pwo_text: str) -> dict | None:
    """X(kx 축 영역 끝), Y(ky 축 영역 끝)의 스핀별 고유값.

    2026-12 버그 수정: QE는 X를 (-0.5, 0)으로 찍고, vc-relax 뒤에는 alat이 처음 격자로 남아
    영역 끝이 0.5가 아니다(예: 0.4938). 그래서 '좌표 = (0.5, 0)' 비교 대신, 한 축이 0인
    k점 중 다른 축 절댓값이 가장 큰 점을 영역 끝으로 고른다(12x12, 8x8 격자는 영역 끝을 포함).
    """
    kb = _kblocks(pwo_text)
    if not kb.get("up") or not kb.get("down"):
        return None

    def pick(ks, axis):
        cand = [(abs(k[axis]), i) for i, (k, _) in enumerate(ks)
                if abs(k[1 - axis]) < 1e-4 and abs(k[axis]) > 0.3]
        return max(cand)[1] if cand else None

    res = {}
    for name, axis in (("X", 0), ("Y", 1)):
        iu, idn = pick(kb["up"], axis), pick(kb["down"], axis)
        if iu is None or idn is None:
            return None
        res[name] = {"k": kb["up"][iu][0], "up": kb["up"][iu][1], "down": kb["down"][idn][1]}
    return res


def altermagnet_check(pwo_text: str, ef: float | None) -> dict:
    """X=(1/2,0), Y=(0,1/2)에서 스핀 분열과 '보상'(eps_up(X) = eps_dn(Y)) 확인.

    알터마그넷: X에서 up/down이 갈라지고(Delta_X != 0), Y에서는 반대(Delta_Y = -Delta_X),
    즉 eps_up(X) = eps_dn(Y). 기판이 C4 관계를 깨면 이 등식이 어긋난다.
    """
    if ef is None:
        return {}
    ze = zone_edge_eigs(pwo_text)
    if ze is None:
        return {"note": "X/Y 고유값을 찾지 못함"}
    X, Y = ze["X"], ze["Y"]
    win = (ef - 3.0, ef + 1.5)
    n = min(len(X["up"]), len(X["down"]), len(Y["up"]), len(Y["down"]))
    idx = [i for i in range(n) if win[0] <= X["up"][i] <= win[1] or win[0] <= X["down"][i] <= win[1]]
    if not idx:
        return {"note": "창 안에 밴드 없음"}
    split_x = [X["up"][i] - X["down"][i] for i in idx]
    split_y = [Y["up"][i] - Y["down"][i] for i in idx]
    comp = [X["up"][i] - Y["down"][i] for i in idx]
    comp2 = [Y["up"][i] - X["down"][i] for i in idx]
    # E_F에 가장 가까운 밴드 2개(각 스핀)의 X점 값 — 문서 표용
    near = sorted(idx, key=lambda i: min(abs(X["up"][i] - ef), abs(X["down"][i] - ef)))[:2]
    return {
        "X_k_2pi_alat": [round(v, 4) for v in X["k"]],
        "Y_k_2pi_alat": [round(v, 4) for v in Y["k"]],
        "window_eV": [round(win[0] - ef, 2), round(win[1] - ef, 2)],
        "n_bands": len(idx),
        "max_abs_split_X_eV": round(max(abs(v) for v in split_x), 3),
        "max_abs_split_Y_eV": round(max(abs(v) for v in split_y), 3),
        "max_abs_(up(X)-dn(Y))_eV": round(max(abs(v) for v in comp), 3),
        "max_abs_(up(Y)-dn(X))_eV": round(max(abs(v) for v in comp2), 3),
        "near_EF_bands_at_X_minus_EF_eV": [
            {"band": i + 1, "up": round(X["up"][i] - ef, 3), "down": round(X["down"][i] - ef, 3)}
            for i in sorted(near)],
    }


def geometry_report(final: Atoms) -> dict:
    syms = final.get_chemical_symbols()
    pos = final.positions
    cr = [i for i, s in enumerate(syms) if s == "Cr"]
    out = {}
    if len(cr) == 2:
        z1, z2 = pos[cr[0], 2], pos[cr[1], 2]
        o_layer = [i for i in range(len(syms)) if syms[i] == "O" and i > max(cr) - 3]
        out["z_Cr1"] = round(float(z1), 3)
        out["z_Cr2"] = round(float(z2), 3)
        out["buckling_h_A"] = round(float(z1 - z2), 3)
        if o_layer:
            out["z_O_film"] = round(float(pos[o_layer[-1], 2]), 3)
        ti = [i for i, s in enumerate(syms) if s == "Ti"]
        if ti:
            z_top = max(pos[ti, 2])
            out["Cr1_height_above_TiO2_A"] = round(float(z1 - z_top), 3)
            out["Cr2_height_above_TiO2_A"] = round(float(z2 - z_top), 3)
        # 최근접 Cr-O 거리
        from ase.neighborlist import neighbor_list
        i, j, d = neighbor_list("ijd", final, 2.6)
        for lab, c in (("Cr1", cr[0]), ("Cr2", cr[1])):
            m = (i == c) & (np.array([syms[x] for x in j]) == "O")
            out[f"{lab}_O_bonds_A"] = sorted(round(float(x), 3) for x in d[m])
    out["cell_a_A"] = round(float(final.cell.lengths()[0]), 4)
    return out


def write_summary(out_dir: Path, title: str, desc: str, result: ScfResult, info: dict) -> None:
    lines = [f"# {title}", "", desc, "", "## 핵심 결과", ""]
    lines.append(f"- 총에너지: {result.energy_ev:.4f} eV" if result.energy_ev else "- 총에너지: (없음)")
    lines.append(f"- SCF 수렴: {result.converged}")
    if result.total_mag is not None:
        lines.append(f"- 순자화(total magnetization): {result.total_mag:.3f} uB/cell")
    if result.abs_mag is not None:
        lines.append(f"- 절대자화(absolute magnetization): {result.abs_mag:.3f} uB/cell")
    for k, v in info.items():
        lines.append(f"- {k}: {v}")
    if result.notes:
        lines += ["", "## 메모", ""] + [f"- {n}" for n in result.notes]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "results.json").write_text(json.dumps(
        {"energy_ev": result.energy_ev, "total_mag": result.total_mag, "abs_mag": result.abs_mag,
         "fermi_ev": result.fermi_ev, "converged": result.converged, **info},
        ensure_ascii=False, indent=2), encoding="utf-8")


def prev_steps(pwo: Path) -> int:
    return pwo.read_text(encoding="utf-8", errors="replace").count("!    total energy")


def recheck(try_name: str, publish: bool = True) -> None:
    """계산을 다시 돌리지 않고 기존 espresso.pwo에서 알터자성 판정만 다시 해 results.json/summary.md 갱신."""
    out_dir = HERE / "outputs" / try_name
    res = json.loads((out_dir / "results.json").read_text(encoding="utf-8"))
    pwo_text = (out_dir / "espresso.pwo").read_text(encoding="utf-8", errors="replace")
    res["altermagnet_check"] = altermagnet_check(pwo_text, res.get("fermi_ev"))
    (out_dir / "results.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    sm = out_dir / "summary.md"
    if sm.exists():
        txt = re.sub(r"^- altermagnet_check: .*$", lambda _: f"- altermagnet_check: {res['altermagnet_check']}",
                     sm.read_text(encoding="utf-8"), flags=re.M)
        sm.write_text(txt, encoding="utf-8")
    print(json.dumps({"try": try_name, "altermagnet_check": res["altermagnet_check"]}, ensure_ascii=False, indent=1))
    if publish:
        print_links(publish_and_get_links("Cr2O", try_name, out_dir, "알터자성 판정 재계산(X/Y 점 찾기 버그 수정)"))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--job", required=True, choices=["free_vc", "free_fm", "free_sto", "bare", "slab", "recheck"])
    p.add_argument("--reg", default="T1", choices=list(REGISTRIES))
    p.add_argument("--mag", default="afm", choices=["afm", "fm"])
    p.add_argument("--nprocs", type=int, default=6)
    p.add_argument("--no-publish", action="store_true")
    p.add_argument("--init-from", choices=list(REGISTRIES), default=None,
                   help="slab AFM: 다른 적층의 이완 구조에서 Cr2O만 옮겨 시작")
    p.add_argument("--try", dest="try_name", default=None, help="recheck: 다시 판정할 try 폴더 이름")
    a = p.parse_args()

    if a.job == "recheck":
        recheck(a.try_name, publish=not a.no_publish)
        return

    key = a.job if a.job != "slab" else ("slab", a.reg, a.mag)
    try_name = TRY_NAMES[key]
    out_dir = HERE / "outputs" / try_name
    label = f"cr2o_{try_name}"

    if a.job == "free_vc":
        at = free_layer(A_PAPER); set_moments(at, "afm")
        title = "Cr2O 자유 단층 — AFM(Neel) 2D 격자 이완"
        desc = ("논문(Zhang 2025) 재현 검증. 면내 격자(a=b)와 원자 위치를 함께 이완(cell_dofree=2Dxy), "
                f"진공 15 A, U(Cr 3d)={U_CR} eV, k 12x12x1. 논문값: a=3.91 A, h=0.56 A, |m|~3.75 uB.")
        res, fin = run_pw(at, label=label, out_dir=out_dir, kpts=(12, 12, 1), calculation="vc-relax",
                          nprocs=a.nprocs, magnetic=True, mag="afm", cell_dofree="2Dxy",
                          title=title, description=desc)
    elif a.job in ("free_fm", "free_sto"):
        if a.job == "free_fm":
            prev = HERE / "outputs" / TRY_NAMES["free_vc"] / "results.json"
            a_use = json.loads(prev.read_text(encoding="utf-8"))["cell_a_A"]
            mag, title = "fm", f"Cr2O 자유 단층 — FM, a={a_use} A (AFM 이완 격자)"
            desc = "AFM(Neel)과 같은 격자에서 강자성 배열 에너지를 비교해 자기 바닥상태를 확인."
        else:
            a_use, mag = A_STO, "afm"
            title = "Cr2O 자유 단층 — AFM, a=3.905 A (STO에 맞춘 격자)"
            desc = "슬랩과 같은 면내 격자에서의 자유 단층 에너지. 흡착에너지 기준값."
        at = free_layer(a_use); set_moments(at, mag)
        res, fin = run_pw(at, label=label, out_dir=out_dir, kpts=(12, 12, 1), calculation="relax",
                          nprocs=a.nprocs, magnetic=True, mag=mag, title=title, description=desc)
    elif a.job == "bare":
        at, fixed = bare_slab(); at.set_constraint(FixAtoms(indices=fixed))
        title = "SrTiO3(001) TiO2 종단 맨 슬랩 (2 단위포)"
        desc = ("SrO/TiO2/SrO/TiO2, 면내 a=3.905 A(실험값), 아래 SrO+TiO2 고정, 위 두 층 이완, "
                "쌍극자 보정(dipfield), k 8x8x1, 비자성. 흡착에너지 기준값.")
        res, fin = run_pw(at, label=label, out_dir=out_dir, kpts=(8, 8, 1), calculation="relax",
                          nprocs=a.nprocs, magnetic=False, dipole=True, title=title, description=desc)
    elif a.mag == "fm":
        # FM은 처음부터 이완하지 않고, 이완된 AFM 구조에서 단일점(scf)으로 비교한다 (계산량 절약).
        afm_try = TRY_NAMES[("slab", a.reg, "afm")]
        at = ase_read(str(HERE / "outputs" / afm_try / "espresso.pwo"), index=-1)
        at.set_constraint()
        set_moments(at, "fm")
        title = f"Cr2O / SrTiO3(001) — 적층 {a.reg}, FM 단일점 (AFM 이완 구조)"
        desc = (f"{afm_try}에서 이완된 구조를 그대로 두고 두 Cr을 같은 방향 스핀으로 놓은 단일점 SCF. "
                "E(FM) - E(AFM)으로 기판 위에서도 Neel AFM이 바닥상태인지 확인.")
        res, fin = run_pw(at, label=label, out_dir=out_dir, kpts=(8, 8, 1), calculation="scf",
                          nprocs=a.nprocs, magnetic=True, mag="fm", dipole=True, title=title, description=desc)
    else:
        title = f"Cr2O / SrTiO3(001) — 적층 {a.reg}, {a.mag.upper()}"
        start_note = "초기 구조는 논문 버클링(h=0.56 A)을 그대로 올림(Cr2가 기판 쪽)."
        prev = out_dir / "espresso.pwo"
        if prev.exists() and not (out_dir / "results.json").exists() and "!    total energy" in prev.read_text(
                encoding="utf-8", errors="replace"):
            # 중단된 이완 이어서 하기: 마지막 이온 구조에서 다시 시작 (이전 출력은 espresso_partN.pwo로 보존)
            n = len(list(out_dir.glob("espresso_part*.pwo"))) + 1
            backup = out_dir / f"espresso_part{n}.pwo"
            prev.rename(backup)
            at = ase_read(str(backup), index=-1)
            at.set_constraint()
            start_note = (f"이전 실행이 중단돼 {backup.name}의 마지막 구조에서 이어서 이완함"
                          f"(이온 단계 {prev_steps(backup)}회 뒤). " + start_note)
        elif a.init_from:
            # 다른 적층의 이완 구조를 출발점으로 Cr2O만 면내 이동 (기판 이완을 재사용해 단계 수 절약)
            src_dir = HERE / "outputs" / TRY_NAMES[("slab", a.init_from, "afm")]
            parts = sorted(src_dir.glob("espresso_part*.pwo"))
            src = parts[0] if parts else src_dir / "espresso.pwo"
            at = ase_read(str(src), index=-1)
            at.set_constraint()
            ds = np.subtract(REGISTRIES[a.reg][0], REGISTRIES[a.init_from][0])
            film = list(range(N_SUB, len(at)))
            at.positions[film, 0] += ds[0] * A_STO
            at.positions[film, 1] += ds[1] * A_STO
            at.wrap()
            start_note = (f"초기 구조: {a.init_from}의 이완 구조({src.name} 마지막 단계)에서 Cr2O만 "
                          f"면내 ({ds[0]:.1f}, {ds[1]:.1f})a 이동. 기판 이완·Cr2O 높이를 재사용해 단계 수 절약.")
        else:
            at, _ = slab_with_cr2o(a.reg)
        at.set_constraint(FixAtoms(indices=FIXED_IDX)); set_moments(at, a.mag)
        desc = (f"{REGISTRIES[a.reg][1]}. {start_note} "
                f"아래 SrO+TiO2 고정, 위 STO 두 층과 Cr2O 이완, 쌍극자 보정, U(Cr 3d)={U_CR} eV(Ti에는 U 없음), k 8x8x1.")
        res, fin = run_pw(at, label=label, out_dir=out_dir, kpts=(8, 8, 1), calculation="relax",
                          nprocs=a.nprocs, magnetic=True, mag=a.mag, dipole=True, title=title, description=desc)

    pwo_text = (out_dir / "espresso.pwo").read_text(encoding="utf-8", errors="replace")
    info = geometry_report(fin)
    mom = site_moments(pwo_text)
    syms = fin.get_chemical_symbols()
    if mom:
        info["site_moments_uB"] = {f"{s}{i}": round(m, 3) for i, (s, m) in enumerate(zip(syms, mom))
                                   if s in ("Cr", "Ti") and abs(m) > 0.005}
    if res.fermi_ev is not None and a.job != "bare":
        info["altermagnet_check"] = altermagnet_check(pwo_text, res.fermi_ev)
    info["bfgs_converged"] = "bfgs converged" in pwo_text or "End final coordinates" in pwo_text
    write_summary(out_dir, title, desc, res, info)
    try:
        from ase.io import write as ase_write
        ase_write(str(out_dir / "structure_side.png"), fin, rotation="-90x", scale=40)
    except Exception as exc:
        print("structure png skipped:", exc)

    print(json.dumps({"try": try_name, "E_eV": res.energy_ev, **info}, ensure_ascii=False, indent=1))
    if not a.no_publish:
        links = publish_and_get_links("Cr2O", try_name, out_dir, f"{title}. {desc}")
        print_links(links)


if __name__ == "__main__":
    main()
