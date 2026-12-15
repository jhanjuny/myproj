r"""CrO2 프로젝트 4단계(첫 판) — 성장 창: 어느 온도·산소(오존) 압력에서 CrO2가 Cr2O3보다 안정한가.

## 무엇을 계산하나 (2026-12-15)

반응  2 CrO2(s) -> Cr2O3(s) + 1/2 O2(g)  의 경계를 온도 T, 산소 분압 p로 그린다.

  CrO2가 안정  <=>  mu_O(T, p) > mu*  ,  mu* = 2 E(CrO2) - E(Cr2O3)   (고체 엔트로피 무시, 첫 판)

- 고체 에너지: 0·1단계와 같은 조건(PBE, U = 0, SSSP, ecut 60/480 Ry, MV 0.01 Ry).
  CrO2 벌크·변형 에너지는 0·1단계 결과(phase01/*/summary.json)를 그대로 쓴다.
  새로 계산: Cr 금속(bcc, 반강자성), Cr2O3(커런덤, +-+- 반강자성).
- 기체: O2(삼중항), O3(단일항)를 상자 안에서 이완하고 진동수를 유한 변위로 구한 뒤
  ASE IdealGasThermo로 G(T, p)를 만든다(병진·회전·진동·스핀). 실험 표를 내려받지 않는다.
- 보정: PBE는 O2 결합을 과대평가한다. 세 가지를 나란히 보인다.
    (a) DFT 그대로
    (b) O2 보정: Cr2O3 생성 엔탈피를 실험값에 맞추도록 O 하나당 delta를 정함 -> CrO2 생성 엔탈피로 검증
    (c) 실험 고정: 반응 엔탈피를 실험값(생성 엔탈피 차)으로 두고, 기판 변형 에너지만 DFT로 더함
- 기판 변형: 1단계 완전 정합(f = 1)·반 정합(f = 0.5) CrO2 에너지 증가분을 mu*에 더한다
  (Cr2O3는 풀린 상태로 가정).
- 오존: O3를 산소 저장고로 본 화학 퍼텐셜 mu_O = G(O3; T, p)/3 (O3가 O2로 분해되지 않고 막과만 평형인 한계).

## 아직 안 넣은 것 (첫 판의 한계)

고체 포논 엔트로피, 더 높은 산화물(Cr6+ 쪽 상한 경계), 막 두께·계면 에너지(2단계 슬랩).

Run (WSL dft env):
    python cro2_phase4_refs.py            # 남은 작업 전부 + 분석·발행
    python cro2_phase4_refs.py --dry-run  # 입력만 만들고 구조 점검
    python cro2_phase4_refs.py --only o2  # 하나만
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import os
import re
import shlex
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ase import Atoms
from ase.io import read
from ase.io.espresso import write_espresso_in
from ase.spacegroup import crystal
from ase.thermochemistry import IdealGasThermo
from ase.units import kB

HERE = Path(__file__).resolve().parent
DFT_ROOT = HERE.parents[1]
for p in (str(DFT_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from qe_lab.paths import PSEUDO_DIR, pw_command, scratch_dir  # noqa: E402
from qe_lab.pseudos import pseudopotentials  # noqa: E402
from qe_lab.publish import print_links, publish_and_get_links  # noqa: E402
from cro2_phase01 import nprocs_now, run  # noqa: E402  (OMP_NUM_THREADS=1도 여기서 설정)

RY = 13.605693122994            # eV
KJMOL = 96.48533212             # kJ/mol per eV
ECUTWFC, ECUTRHO = 60.0, 480.0  # 0·1단계 CrO2 벌크와 같게
OUT_ROOT = HERE / "phase4"
BOX = (12.0, 12.5, 13.0)        # 분자 상자 (A), 일부러 비대칭
DISP = 0.01                     # 유한 변위 (A)

# 실험 표준 생성 엔탈피 (298 K, kJ/mol). 문헌 값 — 보고서에 출처 확인 필요로 표시한다.
DHF_EXP = {"Cr2O3": -1139.7, "CrO2": -598.0}


# ---------------------------------------------------------------------------
# pw.x 입력·실행
# ---------------------------------------------------------------------------

def write_pw(at: Atoms, d: Path, calc: str, prefix: str, kpts, *, spin: bool = True,
             tot_mag: float | None = None, molecule: bool = False) -> None:
    d.mkdir(parents=True, exist_ok=True)
    system = {"ecutwfc": ECUTWFC, "ecutrho": ECUTRHO, "occupations": "smearing",
              "smearing": "gaussian" if molecule else "mv", "degauss": 0.005 if molecule else 0.01}
    if spin:
        system["nspin"] = 2
    if tot_mag is not None:
        system["tot_magnetization"] = tot_mag
    control = {"calculation": calc, "prefix": prefix, "outdir": str(scratch_dir(prefix)),
               "pseudo_dir": str(PSEUDO_DIR), "verbosity": "high", "tprnfor": True,
               "tstress": not molecule, "disk_io": "low"}
    data = {"control": control, "system": system,
            "electrons": {"conv_thr": 1e-10 if molecule else 1e-9, "mixing_beta": 0.3 if molecule else 0.4,
                          "electron_maxstep": 300}}
    if calc in ("relax", "vc-relax"):
        control.update({"etot_conv_thr": 1e-6 if molecule else 1e-5, "forc_conv_thr": 1e-4, "nstep": 100})
        data["ions"] = {"ion_dynamics": "bfgs"}
    if calc == "vc-relax":
        data["cell"] = {"cell_dynamics": "bfgs", "press_conv_thr": 0.2}
    with (d / "espresso.pwi").open("w", encoding="utf-8") as fh:
        write_espresso_in(fh, at, input_data=data,
                          pseudopotentials=pseudopotentials(at.get_chemical_symbols()),
                          kpts=kpts, koffset=(0, 0, 0))


def pw(d: Path, nk: bool = True) -> str:
    n = nprocs_now()
    cmd = shlex.split(pw_command(n)) + (["-nk", str(n)] if (n > 1 and nk) else []) + ["-in", "espresso.pwi"]
    run(cmd, d, d / "espresso.pwo")
    txt = (d / "espresso.pwo").read_text(encoding="utf-8", errors="replace")
    if "convergence NOT achieved" in txt:
        raise RuntimeError(f"{d}: SCF 수렴 실패")
    return txt


def energy(txt: str) -> float:
    m = re.findall(r"^!\s+total energy\s*=\s*(-?\d+\.\d+)", txt, re.M)
    return float(m[-1]) * RY


def total_mag(txt: str) -> float | None:
    m = re.findall(r"total magnetization\s*=\s*(-?\d+\.\d+)", txt)
    return float(m[-1]) if m else None


def site_mags(txt: str, nat: int) -> list[float]:
    blk = txt.split("Magnetic moment per site")
    if len(blk) < 2:
        return []
    return [float(x) for x in re.findall(r"magn=\s*(-?\d+\.\d+)", blk[-1])[:nat]]


def forces(txt: str, nat: int) -> np.ndarray:
    blk = txt.split("Forces acting on atoms")[-1]
    f = re.findall(r"atom\s+\d+\s+type\s+\d+\s+force\s+=\s+(\S+)\s+(\S+)\s+(\S+)", blk)[:nat]
    return np.array(f, dtype=float) * RY / 0.529177210903     # Ry/bohr -> eV/A


# ---------------------------------------------------------------------------
# 구조
# ---------------------------------------------------------------------------

def cr_bcc() -> Atoms:
    a = 2.88
    at = Atoms("Cr2", scaled_positions=[(0, 0, 0), (0.5, 0.5, 0.5)], cell=[a, a, a], pbc=True)
    at.set_initial_magnetic_moments([1.0, -1.0])     # 공통 반강자성(CsCl형) — PBE에서 비자성보다 낮다
    return at


def cr2o3() -> Atoms:
    at = crystal(["Cr", "O"], basis=[(0, 0, 0.3475), (0.3058, 0, 0.25)], spacegroup=167,
                 cellpar=[4.959, 4.959, 13.594, 90, 90, 120], primitive_cell=True)
    # +-+- (c축 기둥 순서) 반강자성 = 바닥 상태. 육방 z를 1/3로 접으면 네 Cr 자리가 0.153(+) 0.014(-) 0.319(+) 0.181(-)
    zc = 13.594
    mags = []
    for s, pos in zip(at.get_chemical_symbols(), at.positions):
        if s != "Cr":
            mags.append(0.0)
            continue
        z = (pos[2] / zc) % (1 / 3)
        ref = {0.1525: 3.0, 0.0142: -3.0, 0.3192: 3.0, 0.1808: -3.0}
        key = min(ref, key=lambda r: min(abs(z - r), 1 / 3 - abs(z - r)))
        mags.append(ref[key])
    at.set_initial_magnetic_moments(mags)
    return at


def check_cr2o3(at: Atoms) -> str:
    cr = [i for i, s in enumerate(at.get_chemical_symbols()) if s == "Cr"]
    m = at.get_initial_magnetic_moments()
    d = at.get_all_distances(mic=True)
    pairs = sorted((d[i, j], i, j) for k, i in enumerate(cr) for j in cr[k + 1:])
    short = pairs[0]
    return (f"Cr {len(cr)}개, 모멘트 합 {sum(m[i] for i in cr):g}, 가장 가까운 Cr-Cr {short[0]:.3f} A "
            f"({'반평행' if m[short[1]] * m[short[2]] < 0 else '평행'})")


def molecule(name: str) -> Atoms:
    c = np.array(BOX) / 2
    if name == "o2":
        at = Atoms("O2", positions=[c - [0.61, 0, 0], c + [0.61, 0, 0]], cell=BOX, pbc=True)
    else:
        th = np.radians(117.0) / 2
        r = 1.27
        at = Atoms("O3", positions=[c, c + [r * np.sin(th), r * np.cos(th), 0],
                                    c + [-r * np.sin(th), r * np.cos(th), 0]], cell=BOX, pbc=True)
    return at


# ---------------------------------------------------------------------------
# 작업
# ---------------------------------------------------------------------------

def task_solid(name: str, at: Atoms, kpts, dry: bool) -> dict:
    out = OUT_ROOT / name
    write_pw(at, out / "vc_relax", "vc-relax", f"p4_{name}", kpts)
    if dry:
        return {}
    txt = pw(out / "vc_relax")
    fin = read(str(out / "vc_relax" / "espresso.pwo"), format="espresso-out", index=-1)
    fin.write(str(out / "relaxed.cif"))
    nf = {"cr_bcc": 2, "cr2o3": 2}[name]          # 셀 안 화학식 단위 수 (Cr 원자 2개 / Cr2O3 2개)
    return {"task": name, "E_cell_eV": energy(txt), "n_fu": nf, "E_fu_eV": energy(txt) / nf,
            "cellpar": [round(float(x), 4) for x in fin.cell.cellpar()], "volume": float(fin.get_volume()),
            "total_mag": total_mag(txt), "site_mags": site_mags(txt, len(fin)), "kpts": list(kpts)}


def task_molecule(name: str, dry: bool) -> dict:
    out = OUT_ROOT / name
    at = molecule(name)
    kw = dict(spin=True, tot_mag=2.0, molecule=True) if name == "o2" else dict(spin=False, molecule=True)
    write_pw(at, out / "relax", "relax", f"p4_{name}", (1, 1, 1), **kw)
    if dry:
        return {}
    rp = out / "relax" / "espresso.pwo"
    old = rp.read_text(encoding="utf-8", errors="replace") if rp.exists() else ""
    if "End of BFGS Geometry Optimization" in old and "JOB DONE" in old:
        txt = old                         # 이완은 끝났고 진동 계산 중 끊겼던 경우
    else:
        write_pw(at, out / "relax", "relax", f"p4_{name}", (1, 1, 1), **kw)
        txt = pw(out / "relax", nk=False)
    fin = read(str(out / "relax" / "espresso.pwo"), format="espresso-out", index=-1)
    e0 = energy(txt)
    # 유한 변위 진동수 (중심 차분). 각 변위 scf는 따로 폴더에 남겨 끊기면 이어 간다.
    nat = len(fin)
    H = np.zeros((3 * nat, 3 * nat))
    for a in range(nat):
        for x in range(3):
            fs = []
            for sgn in (+1, -1):
                d = out / "vib" / f"a{a}{'xyz'[x]}{'p' if sgn > 0 else 'm'}"
                po = d / "espresso.pwo"
                if not (po.exists() and "JOB DONE" in po.read_text(encoding="utf-8", errors="replace")):
                    b = fin.copy()
                    b.positions[a, x] += sgn * DISP
                    write_pw(b, d, "scf", f"p4_{name}_vib", (1, 1, 1), **kw)
                    pw(d, nk=False)
                fs.append(forces(po.read_text(encoding="utf-8", errors="replace"), nat))
            H[3 * a + x] = -(fs[0] - fs[1]).ravel() / (2 * DISP)
    H = 0.5 * (H + H.T)
    m = np.repeat(fin.get_masses(), 3)
    w2 = np.linalg.eigvalsh(H / np.sqrt(np.outer(m, m)))           # eV/(A^2 amu)
    # hbar*omega (eV) = hbar * sqrt(w2 * eV/(A^2 amu))
    conv = 6.582119569e-16 * np.sqrt(1.602176634e-19 / (1e-20 * 1.66053906660e-27))
    hw = np.sign(w2) * np.sqrt(np.abs(w2)) * conv
    nzero = 5 if name == "o2" else 6
    vib = sorted(np.abs(hw))[nzero:]
    pos = fin.positions
    geo = {"d_OO": float(np.linalg.norm(pos[1] - pos[0]))}
    if name == "o3":
        v1, v2 = pos[1] - pos[0], pos[2] - pos[0]
        geo = {"d_OO": float(np.linalg.norm(v1)),
               "angle": float(np.degrees(np.arccos(v1 @ v2 / np.linalg.norm(v1) / np.linalg.norm(v2))))}
    return {"task": name, "E_eV": e0, "total_mag": total_mag(txt), "geometry": geo,
            "vib_meV": [round(float(v) * 1000, 2) for v in vib],
            "vib_cm1": [round(float(v) * 8065.54, 1) for v in vib],
            "all_modes_meV": [round(float(v) * 1000, 2) for v in sorted(np.abs(hw))],
            "positions": fin.positions.tolist(), "symbols": fin.get_chemical_symbols()}


# ---------------------------------------------------------------------------
# 열역학
# ---------------------------------------------------------------------------

def gas(r: dict, name: str) -> IdealGasThermo:
    at = Atoms(r["symbols"], positions=r["positions"])
    return IdealGasThermo(vib_energies=np.array(r["vib_meV"]) / 1000, geometry="linear" if name == "o2" else "nonlinear",
                          potentialenergy=r["E_eV"], atoms=at, symmetrynumber=2, spin=1 if name == "o2" else 0)


def p01(name: str) -> dict:
    return json.loads((HERE / "phase01" / name / "summary.json").read_text(encoding="utf-8"))


def analysis(R: dict) -> dict:
    o2, o3 = gas(R["o2"], "o2"), gas(R["o3"], "o3")
    E_O2 = R["o2"]["E_eV"]
    e_cro2 = p01("relax_u0")["fm"]["energy_ry"] * RY / 2          # 루틸 셀 = CrO2 2개
    strain = {"풀린 벌크": 0.0}
    for nm, lab in (("strain_001_f100", "TiO2(001) 완전 정합"), ("strain_001_f50", "TiO2(001) 반 정합"),
                    ("strain_100_f100", "TiO2(100) 완전 정합"), ("strain_100_f50", "TiO2(100) 반 정합")):
        strain[lab] = p01(nm)["fm"]["energy_ry"] * RY / 2 - e_cro2
    e_cr = R["cr_bcc"]["E_fu_eV"]
    e_c3 = R["cr2o3"]["E_fu_eV"]
    # 생성 엔탈피 (0 K, DFT)
    dhf_c3 = e_c3 - 2 * e_cr - 1.5 * E_O2
    dhf_c2 = e_cro2 - e_cr - E_O2
    delta = (DHF_EXP["Cr2O3"] / KJMOL - dhf_c3) / 3                 # O 하나당 보정 (eV)
    dhf_c2_corr = dhf_c2 + 2 * delta
    # 반응 2 CrO2 -> Cr2O3 + 1/2 O2 의 경계: Delta mu_O* = mu* - E_O2/2
    dmu = {"(a) DFT 그대로": 2 * e_cro2 - e_c3 - 0.5 * E_O2}
    dmu["(b) O2 보정"] = dmu["(a) DFT 그대로"] + delta
    dmu["(c) 실험 엔탈피 고정"] = (2 * DHF_EXP["CrO2"] - DHF_EXP["Cr2O3"]) / KJMOL
    # 기체: Delta mu_O(T,p) = [G_O2(T,p) - E_O2]/2 ;  오존: mu_O = G_O3 - G_O2 (같은 압력)
    def dmu_o2(T, p):
        return 0.5 * (o2.get_gibbs_energy(T, p, verbose=False) - E_O2)

    def dmu_o3(T, p):
        return o3.get_gibbs_energy(T, p, verbose=False) / 3 - 0.5 * E_O2

    Ts = np.arange(300.0, 1301.0, 10.0)
    lines = {}
    for src, f in (("O2", dmu_o2), ("O3", dmu_o3)):
        for lab, d0 in dmu.items():
            for slab, es in strain.items():
                thr = d0 + 2 * es
                pcrit = []
                for T in Ts:
                    # Delta mu(T,p) = Delta mu(T,1 bar) + (kT/2 or kT) ln(p/1bar) -> 경계 압력을 바로 푼다
                    g1 = f(T, 1e5)
                    pref = 0.5 if src == "O2" else 1 / 3
                    pcrit.append(1e5 * np.exp((thr - g1) / (pref * kB * T)))
                lines[f"{src}|{lab}|{slab}"] = pcrit
    # 검증용: O2 표준 엔트로피 (298 K, 1 bar)
    s_o2 = o2.get_entropy(298.15, 1e5, verbose=False) * KJMOL * 1000
    s_o3 = o3.get_entropy(298.15, 1e5, verbose=False) * KJMOL * 1000
    return {"E_CrO2_fu_eV": e_cro2, "strain_eV_per_fu": strain,
            "dHf_DFT_kJmol": {"Cr2O3": dhf_c3 * KJMOL, "CrO2": dhf_c2 * KJMOL},
            "dHf_corr_kJmol": {"CrO2": dhf_c2_corr * KJMOL}, "dHf_exp_kJmol": DHF_EXP,
            "O_correction_eV": delta, "dmu_star_eV": dmu,
            "S298_J_molK": {"O2": s_o2, "O3": s_o3},
            "T_K": Ts.tolist(), "p_crit_Pa": lines}


def plot(A: dict, path: Path) -> None:
    Ts = np.array(A["T_K"])
    fig, axs = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    styles = {"풀린 벌크": "-", "TiO2(001) 완전 정합": "--", "TiO2(100) 완전 정합": ":"}
    colors = {"(a) DFT 그대로": "#999999", "(b) O2 보정": "#1f77b4", "(c) 실험 엔탈피 고정": "#d62728"}
    en = {"풀린 벌크": "relaxed bulk", "TiO2(001) 완전 정합": "on TiO2(001) coherent", "TiO2(100) 완전 정합": "on TiO2(100) coherent",
          "(a) DFT 그대로": "(a) raw DFT", "(b) O2 보정": "(b) O2-corrected", "(c) 실험 엔탈피 고정": "(c) exp. enthalpy"}
    for ax, src in zip(axs, ("O2", "O3")):
        for lab, c in colors.items():
            for slab, ls in styles.items():
                y = np.array(A["p_crit_Pa"][f"{src}|{lab}|{slab}"]) / 133.322
                ax.semilogy(Ts - 273.15, y, ls=ls, color=c, lw=1.6,
                            label=f"{en[lab]} / {en[slab]}" if src == "O2" else None)
        ax.axhspan(1e-9, 1e-5, color="#f3e9c8", alpha=0.6, zorder=0)
        ax.text(60, 2e-9, "MBE range 1e-9 to 1e-5 Torr", fontsize=8)
        ax.set_ylim(1e-14, 1e6)
        ax.set_xlim(Ts[0] - 273.15, Ts[-1] - 273.15)
        ax.set_xlabel("substrate temperature (C)")
        ax.set_title(f"{src} source: CrO2 stable above the line, Cr2O3 below")
        ax.grid(alpha=0.3, which="both")
    axs[0].set_ylabel("boundary pressure (Torr)")
    axs[0].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def window_table(A: dict) -> str:
    Ts = np.array(A["T_K"])
    rows = []
    for src in ("O2", "O3"):
        for lab in A["dmu_star_eV"]:
            for slab in ("풀린 벌크", "TiO2(001) 완전 정합", "TiO2(100) 완전 정합"):
                y = np.array(A["p_crit_Pa"][f"{src}|{lab}|{slab}"]) / 133.322
                cells = "".join(f"<td>{y[np.argmin(abs(Ts - (t + 273.15)))]:.1e}</td>" for t in (200, 300, 400, 500))
                rows.append(f"<tr><td>{src}</td><td>{html.escape(lab)}</td><td>{html.escape(slab)}</td>{cells}</tr>")
    return ("<table><tr><th>산소원</th><th>에너지 기준</th><th>막 상태</th><th>200 °C</th><th>300 °C</th>"
            "<th>400 °C</th><th>500 °C</th></tr>" + "".join(rows) + "</table>")


def write_report(out: Path, R: dict, A: dict) -> None:
    def f(v, nd=3):
        return "—" if v is None else f"{v:.{nd}f}"
    s = A["strain_eV_per_fu"]
    doc = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><title>CrO2 성장 창 (첫 판, U = 0)</title>
<style>body{{font-family:'Malgun Gothic',sans-serif;max-width:1000px;margin:2em auto;line-height:1.6;color:#222}}
th,td{{padding:3px 9px;text-align:right}}th{{background:#f3f1ec}}table{{border-collapse:collapse;margin:0.6em 0}}tr{{border-bottom:1px solid #ddd}}
.note{{background:#fff7e0;padding:0.6em 1em;border-left:4px solid #e0b000}}</style></head><body>
<h1>CrO2 성장 창 — 첫 판 (PBE, U = 0)</h1>
<p>반응 <b>2 CrO2(s) → Cr2O3(s) + ½ O2(g)</b>의 경계를 온도와 산소(오존) 압력으로 그렸다. 경계선보다 압력이 높으면 CrO2가 Cr2O3보다
안정하다(열역학만, 성장 속도·운동학 제외).</p>
<p><img src="growth_window.png" style="width:100%"></p>
<h2>경계 압력 (Torr) — 이 압력보다 높아야 CrO2가 안정</h2>
{window_table(A)}
<h2>계산 값</h2>
<table><tr><th>항목</th><th>DFT</th><th>보정 후</th><th>실험(문헌)</th></tr>
<tr><td>Cr2O3 생성 엔탈피 (kJ/mol)</td><td>{f(A['dHf_DFT_kJmol']['Cr2O3'],1)}</td><td>{f(DHF_EXP['Cr2O3'],1)} (맞춤)</td><td>{DHF_EXP['Cr2O3']}</td></tr>
<tr><td>CrO2 생성 엔탈피 (kJ/mol)</td><td>{f(A['dHf_DFT_kJmol']['CrO2'],1)}</td><td>{f(A['dHf_corr_kJmol']['CrO2'],1)} (검증)</td><td>{DHF_EXP['CrO2']}</td></tr>
<tr><td>O 하나당 보정 δ (eV)</td><td colspan=3>{f(A['O_correction_eV'])}</td></tr>
<tr><td>경계 Δμ_O* (eV), (a) / (b) / (c)</td><td colspan=3>{' / '.join(f(v) for v in A['dmu_star_eV'].values())}</td></tr>
<tr><td>O2 S°(298 K) (J/mol·K)</td><td>{f(A['S298_J_molK']['O2'],1)}</td><td></td><td>205.15</td></tr>
<tr><td>O3 S°(298 K) (J/mol·K)</td><td>{f(A['S298_J_molK']['O3'],1)}</td><td></td><td>238.9</td></tr>
</table>
<table><tr><th>CrO2 변형 에너지 (meV/CrO2)</th>{''.join(f'<th>{html.escape(k)}</th>' for k in s)}</tr>
<tr><td></td>{''.join(f'<td>{v*1000:.1f}</td>' for v in s.values())}</tr></table>
<table><tr><th>기준 계산</th><th>값</th></tr>
<tr><td>Cr bcc (반강자성)</td><td>a = {R['cr_bcc']['cellpar'][0]:.3f} Å (실험 2.884), 모멘트 {R['cr_bcc']['site_mags'][:2]} μB</td></tr>
<tr><td>Cr2O3 (+-+- 반강자성)</td><td>능면체 a = {R['cr2o3']['cellpar'][0]:.3f} Å, α = {R['cr2o3']['cellpar'][3]:.2f}° (실험 5.36 Å, 55.1°), 부피 {R['cr2o3']['volume']:.2f} Å³ (실험 96.5),
Cr 모멘트 {[round(x,2) for x in R['cr2o3']['site_mags'] if abs(x) > 0.5]} μB, 총 자화 {R['cr2o3']['total_mag']}</td></tr>
<tr><td>O2 (삼중항)</td><td>d = {R['o2']['geometry']['d_OO']:.3f} Å (실험 1.208), 진동 {R['o2']['vib_cm1']} cm⁻¹ (실험 1580)</td></tr>
<tr><td>O3 (단일항)</td><td>d = {R['o3']['geometry']['d_OO']:.3f} Å, 각 {R['o3']['geometry']['angle']:.1f}° (실험 1.272, 116.8°), 진동 {R['o3']['vib_cm1']} cm⁻¹ (실험 1103, 701, 1042)</td></tr>
</table>
<div class="note"><b>읽는 법·한계</b><br>
· 세 기준 중 (c)가 실험 엔탈피를 그대로 쓰므로 가장 믿을 만하다. (a)·(b)와의 차이는 U = 0 PBE가 Cr 산화수 변화를 얼마나 틀리는지 보여 준다.<br>
· 고체의 진동 엔트로피를 넣지 않았다(첫 판). 보통 경계 온도를 수십 °C 움직이는 크기다.<br>
· 오존 선은 O3를 산소 저장고로 본 한계(μ_O = G(O3)/3, O3가 O2로 분해되지 않음)다. 실제 산화력은 이 선과 O2 선 사이이며, 어디쯤인지는 운동학 문제다.<br>
· Cr2O3는 기판 위에서도 풀린 상태로 가정했다. 더 높은 산화물 쪽(위쪽) 경계는 아직 없다.<br>
· 실험 생성 엔탈피 값(Cr2O3 −1139.7, CrO2 −598.0 kJ/mol)은 표준 표 값을 옮긴 것으로 출처 재확인이 필요하다.</div>
<h2>계산 조건</h2><p>QE PBE, U = 0, SSSP 1.3 efficiency, ecutwfc {ECUTWFC:g} / ecutrho {ECUTRHO:g} Ry (0·1단계 CrO2와 같음).
Cr k {R['cr_bcc']['kpts']}, Cr2O3 k {R['cr2o3']['kpts']}, 분자 Γ점·상자 {BOX} Å, 진동은 ±{DISP} Å 중심 차분.
기체 G(T, p)는 ASE IdealGasThermo(병진·회전·진동·스핀). 생성 {dt.datetime.now():%Y-%m-%d %H:%M}.</p>
</body></html>"""
    (out / "report.html").write_text(doc, encoding="utf-8")


# ---------------------------------------------------------------------------

JOBS = ["o2", "o3", "cr_bcc", "cr2o3"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-publish", action="store_true")
    args = ap.parse_args()
    OUT_ROOT.mkdir(exist_ok=True)
    R = {}
    for name in JOBS:
        if args.only and name not in args.only.split(","):
            continue
        sp = OUT_ROOT / name / "summary.json"
        if sp.exists() and not args.dry_run:
            R[name] = json.loads(sp.read_text(encoding="utf-8"))
            print(f"[skip] {name}", flush=True)
            continue
        print(f"[start] {name} {dt.datetime.now():%F %T} nprocs={nprocs_now()}", flush=True)
        if name == "cr_bcc":
            r = task_solid(name, cr_bcc(), (14, 14, 14), args.dry_run)
        elif name == "cr2o3":
            at = cr2o3()
            print("  " + check_cr2o3(at), flush=True)
            r = task_solid(name, at, (6, 6, 6), args.dry_run)
        else:
            r = task_molecule(name, args.dry_run)
        if args.dry_run:
            continue
        sp.write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
        R[name] = r
        print(f"[done] {name} {dt.datetime.now():%F %T}", flush=True)
    if args.dry_run or not all(n in R for n in JOBS):
        return
    A = analysis(R)
    (OUT_ROOT / "analysis.json").write_text(json.dumps(A, ensure_ascii=False, indent=2), encoding="utf-8")
    plot(A, OUT_ROOT / "growth_window.png")
    write_report(OUT_ROOT, R, A)
    print(f"[analysis] dHf_DFT {A['dHf_DFT_kJmol']} delta {A['O_correction_eV']:.3f} dmu* {A['dmu_star_eV']}", flush=True)
    if not args.no_publish:
        print_links(publish_and_get_links("CrO2", "07_growth_window_u0", OUT_ROOT, "CrO2 성장 창 (첫 판, U = 0)"))


if __name__ == "__main__":
    main()
