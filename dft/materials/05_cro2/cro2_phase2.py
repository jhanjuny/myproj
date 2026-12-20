r"""CrO2 프로젝트 2단계 — TiO2(001)·(100) 기판 위 두께별 CrO2 슬랩.

## 무엇을 보나

기판 TiO2 몇 층 + CrO2 n층 + 진공. 두께 n을 바꿔 가며
- 층별 Cr 자기 모멘트 (계면·표면에서 2 uB/Cr가 유지되나)
- 층별 E_F 스핀 분극 (얇은 막·계면에서도 반금속이 유지되나)
- 층별 Cr d 전자 수(Lowdin) -> 계면/표면 Cr 원자가가 4+에서 벗어나나
- 계면 Ti 모멘트 (Ti3+ 생김 = 전하 이동)

## 구조 만드는 법

TiO2(DFT 이완 격자, 1단계 tio2_relax) 슬랩을 ase.build.surface로 (n_sub + n) 단위 셀 두께로
만든 뒤, 위쪽 n 셀의 Ti를 Cr로 바꾸고 그 부분의 법선 방향 간격만 1단계 '완전 정합 변형 CrO2'
(strain_<면>_f100)의 법선 격자 비율로 줄인다. 그래서 루틸 격자가 계면에서 끊김 없이 이어진다
(cation 자리 정렬 = 정합 에피). 면내 격자는 TiO2 그대로(완전 정합).
- (001): 법선 = c. 셀 하나 = 2.96 A, 원자 6개 (Cr 층 2개).
- (100): 법선 = a. 셀 하나 = 4.64 A, 원자 6개 (Cr 층 2개).
아래쪽 기판 2셀은 고정(벌크 역할), 나머지 원자는 이완. 진공 16 A + 쌍극자 보정(비대칭 슬랩).

## 끊김 복구

relax가 중간에 끊기면 다시 실행할 때 마지막 이온 단계 구조에서 이어서 이완한다.
작업 폴더에 summary.json이 있으면 끝난 것.

Run (WSL dft env):
    python cro2_phase2.py              # 남은 작업 전부
    python cro2_phase2.py --dry-run    # 구조·입력만 만들고 원자 수·층 정보 출력
    python cro2_phase2.py --only s001_n2
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from ase import Atoms
from ase.build import surface
from ase.constraints import FixAtoms
from ase.io import read
from ase.io.espresso import write_espresso_in

HERE = Path(__file__).resolve().parent
DFT_ROOT = HERE.parents[1]
for p in (str(DFT_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from qe_lab.paths import PSEUDO_DIR, pw_command, scratch_dir  # noqa: E402
from qe_lab.pseudos import pseudopotentials  # noqa: E402
from qe_lab.publish import print_links, publish_and_get_links  # noqa: E402
from cro2_electronic import parse_scf  # noqa: E402
from cro2_phase01 import fermi, nprocs_now, run, rutile  # noqa: E402  (OMP_NUM_THREADS=1도 여기서 설정)
from cro2_bands import add_to_report, bands_stage, stage_done  # noqa: E402

ECUTWFC, ECUTRHO = 50.0, 400.0      # 슬랩은 응력 계산이 없어 01단계(50/400)로 충분
VACUUM = 16.0
N_SUB = {"001": 4, "100": 3}        # 기판 셀 수 (001: 11.8 A, 100: 13.9 A)
N_FIX = 2                           # 아래쪽 고정 셀 수
KPTS = {"001": (6, 6, 1), "100": (6, 8, 1)}       # 면내 (a,a) / (b,c) = (4.64, 2.96)
KPTS_DOS = {"001": (10, 10, 1), "100": (10, 14, 1)}
# 12/12: s001_n1 이완이 18시간 넘게 걸림(SCF 1회 60초 x 약 1100회) -> 이완만 성긴 k, 느슨한 conv_thr. 최종 scf·DOS는 그대로.
KPTS_RELAX = {"001": (4, 4, 1), "100": (4, 6, 1)}
JOBS = [("001", 1), ("100", 1), ("001", 2), ("100", 2), ("001", 3), ("100", 3),
        ("001", 4), ("100", 4), ("001", 6)]
P01 = HERE / "phase01"
OUT_ROOT = HERE / "phase2"
DRY = False


def load_p01(name: str) -> dict:
    p = P01 / name / "summary.json"
    if not p.exists():
        raise FileNotFoundError(f"1단계 결과 없음: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# 구조
# ---------------------------------------------------------------------------

def build_slab(face: str, n_film: int) -> tuple[Atoms, dict]:
    t = load_p01("tio2_relax")["lattice"]
    try:
        s = load_p01(f"strain_{face}_f100")["lattice"]
    except FileNotFoundError:
        if not DRY:
            raise
        # dry-run 전용 임시값 (12/11 성긴 시험: (100) 법선 −3.7%, (001)은 비슷하게 가정)
        s = {"c": t["c"] * 0.965, "a": t["a"] * 0.922}
    bulk = rutile("Ti", t["a"], t["a"], t["c"], t["u"], 0.0)
    idx = (0, 0, 1) if face == "001" else (1, 0, 0)
    n_tot = N_SUB[face] + n_film
    slab = surface(bulk, idx, n_tot, vacuum=None, periodic=True)
    period = t["c"] if face == "001" else t["a"]       # TiO2 법선 주기 (격자 상수 그대로)
    if face == "100":
        # 12/13: (100)은 법선으로 Ti / O / O 순서라 그대로 자르면 아래는 맨 Ti, 위는 O 두 층인 극성 면이 된다
        # (쌍극자 28~53 D, 첫 SCF 발산). 맨 위 O 한 층을 아래로 내려 양쪽 모두 다리 산소로 끝나는 O-M-O 단위로 만든다.
        zz = slab.positions[:, 2]
        top_o = np.where(zz > zz.max() - 0.1)[0]
        assert all(slab[i].symbol == "O" for i in top_o), "(100) 맨 위 층이 O가 아님"
        slab.positions[top_o, 2] -= n_tot * period
    film_period = s["c"] if face == "001" else s["a"]
    ratio = film_period / period
    z = slab.positions[:, 2].copy()
    # 단위 셀 번호 (경계 원자가 반올림으로 흔들리지 않게 작은 여유)
    cell_id = np.floor((z + 1e-3) / period + 1e-6).astype(int)
    cell_id = np.clip(cell_id, 0, n_tot - 1)
    z_cut = N_SUB[face] * period
    syms = slab.get_chemical_symbols()
    newz = z.copy()
    for i in range(len(slab)):
        if cell_id[i] >= N_SUB[face]:
            if syms[i] == "Ti":
                syms[i] = "Cr"
            newz[i] = z_cut + (z[i] - z_cut) * ratio
    slab.set_chemical_symbols(syms)
    slab.positions[:, 2] = newz
    slab.positions[:, 2] -= newz.min() - 1.0
    top = slab.positions[:, 2].max()
    cell = slab.cell.array.copy()
    cell[2] = [0, 0, top + VACUUM]
    slab.set_cell(cell, scale_atoms=False)
    slab.set_constraint(FixAtoms(indices=[i for i in range(len(slab)) if cell_id[i] < N_FIX]))
    slab.set_initial_magnetic_moments([2.0 if s_ == "Cr" else 0.0 for s_ in syms])
    info = {"face": face, "n_film": n_film, "n_sub": N_SUB[face], "n_atoms": len(slab),
            "tio2_period": float(period), "film_period": float(film_period),
            "inplane": [float(np.linalg.norm(cell[0])), float(np.linalg.norm(cell[1]))],
            "cell_ids": cell_id.tolist(), "top_z": float(top), "Lz": float(cell[2, 2])}
    return slab, info


def cation_layers(at: Atoms, tol: float = 0.5) -> list[list[int]]:
    """금속(Ti/Cr) 원자를 z로 묶어 층 목록(아래→위)."""
    idx = [i for i, s in enumerate(at.get_chemical_symbols()) if s in ("Ti", "Cr")]
    idx.sort(key=lambda i: at.positions[i, 2])
    layers: list[list[int]] = []
    for i in idx:
        if layers and abs(at.positions[i, 2] - at.positions[layers[-1][-1], 2]) < tol:
            layers[-1].append(i)
        else:
            layers.append([i])
    return layers


# ---------------------------------------------------------------------------
# QE
# ---------------------------------------------------------------------------

def write_pw(at: Atoms, d: Path, calc: str, prefix: str, outdir: Path, kpts, info: dict,
             from_file: bool = False, tot_mag: float | None = None, restart: bool = False,
             beta: float = 0.15) -> None:
    d.mkdir(parents=True, exist_ok=True)
    emaxpos = min(0.98, (info["top_z"] + 0.5 * VACUUM) / info["Lz"])
    system = {"ecutwfc": ECUTWFC, "ecutrho": ECUTRHO, "nspin": 2, "occupations": "smearing",
              "smearing": "mv", "degauss": 0.01, "edir": 3, "emaxpos": emaxpos,
              "eopreg": 0.05, "eamp": 0.0}
    control = {"calculation": calc, "prefix": prefix, "outdir": str(outdir),
               "pseudo_dir": str(PSEUDO_DIR), "verbosity": "high", "tprnfor": True,
               "tefield": True, "dipfield": True,
               "disk_io": "low" if calc == "relax" else "medium"}
    data = {"control": control, "system": system,
            "electrons": {"conv_thr": (2e-6 if calc == "relax" else 1e-7) * max(1, len(at) / 6), "mixing_beta": beta,
                          "mixing_mode": "local-TF", "electron_maxstep": 300, "mixing_ndim": 12}}
    if from_file:       # 앞 계산의 전하·자화 밀도에서 출발 -> 같은 자기 상태를 이어 간다
        data["electrons"]["startingpot"] = "file"
    if restart:         # 저장하고 멈춘 계산을 그 지점(구조·BFGS 이력·밀도·파동함수)에서 잇는다. 프로세서 수가 같아야 한다
        control["restart_mode"] = "restart"
    if tot_mag is not None:
        system["tot_magnetization"] = tot_mag
    if calc == "relax":
        control.update({"etot_conv_thr": 1e-4, "forc_conv_thr": 1e-3, "nstep": 200})
        data["ions"] = {"ion_dynamics": "bfgs", "upscale": 10.0}  # 12/12: QE가 conv_thr를 100배 조이며 SCF가 기어감 -> 10배로 제한
    with (d / "espresso.pwi").open("w", encoding="utf-8") as fh:
        write_espresso_in(fh, at, input_data=data,
                          pseudopotentials=pseudopotentials(at.get_chemical_symbols()),
                          kpts=kpts, koffset=(0, 0, 0))


def last_mag(txt: str) -> float | None:
    m = re.findall(r"total magnetization\s*=\s*(-?\d+\.\d+)", txt)
    return float(m[-1]) if m else None


def last_energy(txt: str) -> float | None:
    m = re.findall(r"^!\s+total energy\s*=\s*(-?\d+\.\d+)", txt, re.M)
    return float(m[-1]) if m else None


def has_rho(sc: Path, prefix: str) -> bool:
    return any((sc / f"{prefix}.save").glob("charge-density.*"))


def archive(pwo: Path) -> None:
    if pwo.exists():
        pwo.rename(pwo.parent / f"{pwo.name}.{dt.datetime.now():%m%d%H%M%S}")


STOP_MARK = "Program stopped by user request"   # outdir에 <prefix>.EXIT 파일을 만들면 pw.x가 저장하고 이 줄을 남긴 뒤 끝난다


def pw(directory: Path) -> str:
    n = nprocs_now()
    cmd = shlex.split(pw_command(n)) + (["-nk", str(n)] if n > 1 else []) + ["-in", "espresso.pwi"]
    run(cmd, directory, directory / "espresso.pwo")
    txt = (directory / "espresso.pwo").read_text(encoding="utf-8", errors="replace")
    if STOP_MARK in txt:
        # 12/14: 집컴은 창 끝(22시)에 EXIT 파일로 멈춘다. 다음 단계로 넘어가지 않고 여기서 끝내야 다음 실행이 이어 간다.
        print(f"  정지 요청으로 저장하고 멈춤 ({directory.name}) — 다음 실행에서 이어 감", flush=True)
        raise SystemExit(75)
    return txt


NOCONV_MARK = "convergence NOT achieved"


def read_last(pwo: Path) -> Atoms:
    """relax 출력의 마지막 '완료된' 이온 단계 구조.

    12/14: s001_n3에서 3번째 이온 단계의 SCF가 300회 안에 수렴하지 못하고 멈췄고, 그 덜 끝난 블록 때문에
    ASE가 AssertionError로 읽기를 실패해 대기열 전체가 33시간 멈췄다. 그런 경우 마지막 ATOMIC_POSITIONS
    (수렴 못 한 단계의 새 구조) 앞에서 잘라, 에너지·힘이 나온 마지막 단계의 구조를 읽는다.
    """
    txt = pwo.read_text(encoding="utf-8", errors="replace")
    if NOCONV_MARK in txt:
        cut = txt.rfind("ATOMIC_POSITIONS")
        if cut > 0 and txt.count("ATOMIC_POSITIONS") > 1:
            txt = txt[:cut]
        tmp = pwo.parent / (pwo.name + ".trunc")
        tmp.write_text(txt, encoding="utf-8")
        try:
            return read(str(tmp), format="espresso-out", index=-1)
        finally:
            tmp.unlink(missing_ok=True)
    return read(str(pwo), format="espresso-out", index=-1)


def resume_geometry(pwo: Path, start: Atoms) -> Atoms:
    """끊긴 relax의 마지막 완료 이온 단계 구조. 읽을 수 없으면 시작 구조.

    최신 espresso.pwo에 끝난 이온 단계가 없으면(예: 집컴의 6시간 창에서 한 단계도 못 끝냄)
    보관된 옛 출력(espresso.pwo.<날짜>)을 최신순으로 거슬러 올라가 찾는다.
    """
    old = sorted(pwo.parent.glob(pwo.name + ".*"), key=lambda q: q.stat().st_mtime, reverse=True)
    for cand in [pwo, *old]:
        if not cand.exists():
            continue
        try:
            txt = cand.read_text(encoding="utf-8", errors="replace")
            if txt.count("ATOMIC_POSITIONS") == 0:
                continue
            at = read_last(cand)
            at.set_constraint(start.constraints)
            at.set_initial_magnetic_moments(start.get_initial_magnetic_moments())
            print(f"  이어서 이완: {cand} 마지막 구조", flush=True)
            return at
        except Exception as e:  # noqa: BLE001
            print(f"  이전 구조 못 읽음({cand.name}: {e})", flush=True)
    return start


# ---------------------------------------------------------------------------
# 분석
# ---------------------------------------------------------------------------

def parse_lowdin(projout: str, nat: int) -> dict[int, dict]:
    """projwfc 'Lowdin Charges' (스핀 편극): 원자별 total, d, polarization."""
    res: dict[int, dict] = {}
    blk = projout.split("Lowdin Charges:")
    if len(blk) < 2:
        return res
    for m in re.finditer(r"Atom #\s*(\d+): total charge =\s*([\d.]+),.*?d =\s*([\d.]+)", blk[-1]):
        res[int(m.group(1)) - 1] = {"q_total": float(m.group(2)), "q_d": float(m.group(3))}
    return res


def atom_dos_at_ef(dd: Path, prefix: str, ef: float, nat: int) -> dict[int, tuple[float, float]]:
    """원자별 (up, dn) PDOS(모든 궤도 합)의 E_F 값 (±0.05 eV 평균)."""
    out: dict[int, tuple[float, float]] = {}
    for f in dd.glob(f"{prefix}.pdos_atm#*"):
        m = re.search(r"atm#(\d+)\(", f.name)
        if not m:
            continue
        i = int(m.group(1)) - 1
        d = np.loadtxt(f)
        w = np.abs(d[:, 0] - ef) < 0.05
        up = float(d[w, 1].mean()) if w.any() else 0.0
        dn = float(d[w, 2].mean()) if w.any() else 0.0
        u0, d0 = out.get(i, (0.0, 0.0))
        out[i] = (u0 + up, d0 + dn)
    return out


FILM_DOS_MIN = 0.05   # states/eV, 막 전체 E_F DOS가 이보다 작으면 E_F에 상태 없음(갭)으로 본다


def analyze(at: Atoms, scf: dict, dd: Path, prefix: str, ef: float, lowdin: dict) -> dict:
    syms = at.get_chemical_symbols()
    mags = scf.get("site_mags") or [0.0] * len(at)
    dos = atom_dos_at_ef(dd, prefix, ef, len(at))
    layers = cation_layers(at)
    rows = []
    for li, L in enumerate(layers):
        el = syms[L[0]]
        zc = float(np.mean(at.positions[L, 2]))
        # 같은 층 근처 O(±1 A)도 그 층 DOS에 더한다
        oz = [i for i, s in enumerate(syms) if s == "O" and abs(at.positions[i, 2] - zc) < 1.0]
        up = sum(dos.get(i, (0, 0))[0] for i in L + oz)
        dn = sum(dos.get(i, (0, 0))[1] for i in L + oz)
        rows.append({"layer": li, "element": el, "z": zc, "atoms": L,
                     "mag_per_cation": float(np.mean([mags[i] for i in L])) if mags else None,
                     "q_d_per_cation": float(np.mean([lowdin[i]["q_d"] for i in L])) if all(i in lowdin for i in L) else None,
                     "dos_up_ef": up, "dos_dn_ef": dn,
                     "P_layer": (up - dn) / (up + dn) if up + dn > 1e-6 else None})
    cr = [r for r in rows if r["element"] == "Cr"]
    fu = sum(r["dos_up_ef"] for r in cr)
    fd = sum(r["dos_dn_ef"] for r in cr)
    return {"layers": rows,
            # 12/15: s001_n1은 막 DOS(E_F)가 7e-4 states/eV뿐인데 P = −0.70으로 찍혀 '반금속 깨짐'처럼 읽혔다.
            # E_F에 상태가 사실상 없으면 P는 정의되지 않는다 -> None, film_gapped 로 따로 표시
            "film_P": (fu - fd) / (fu + fd) if fu + fd > FILM_DOS_MIN else None,
            "film_gapped": fu + fd <= FILM_DOS_MIN,
            "film_dos_up_ef": fu, "film_dos_dn_ef": fd,
            "total_mag": scf.get("total_mag"), "abs_mag": scf.get("abs_mag")}


def plot_layers(res: dict, path: Path, title: str) -> None:
    L = res["layers"]
    x = [r["layer"] for r in L]
    col = ["#b8332a" if r["element"] == "Cr" else "#888" for r in L]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    a1.bar(x, [r["mag_per_cation"] or 0 for r in L], color=col)
    a1.axhline(2.0, color="k", ls="--", lw=0.8)
    a1.set_xlabel("cation layer (bottom = substrate)")
    a1.set_ylabel("moment per cation (uB)")
    a1.set_title("layer moments (red = Cr, grey = Ti)")
    a2.bar(x, [r["P_layer"] if r["P_layer"] is not None else 0 for r in L], color=col)
    a2.axhline(1.0, color="k", ls="--", lw=0.8)
    a2.set_ylim(-1.05, 1.05)
    a2.set_xlabel("cation layer")
    a2.set_ylabel("spin polarization at E_F")
    a2.set_title("layer-resolved P(E_F)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write_report(out: Path, r: dict, title: str) -> None:
    res = r["result"]
    def f(v, nd):
        return "—" if v is None else f"{v:.{nd}f}"

    rows = "".join(
        f"<tr><td>{x['layer']}</td><td>{x['element']}</td><td>{x['z']:.2f}</td>"
        f"<td>{f(x['mag_per_cation'], 2)}</td><td>{f(x['q_d_per_cation'], 2)}</td>"
        f"<td>{x['dos_up_ef']:.3f}</td><td>{x['dos_dn_ef']:.3f}</td><td>{f(x['P_layer'], 3)}</td></tr>"
        for x in res["layers"])
    fp = res.get("film_P")
    hm = fp is not None and fp > 0.95
    s = r["structure"]
    doc = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>body{{font-family:'Malgun Gothic',sans-serif;max-width:960px;margin:2em auto;line-height:1.6;color:#222}}
th,td{{padding:3px 9px;text-align:right}}th{{background:#f3f1ec}}table{{border-collapse:collapse}}tr{{border-bottom:1px solid #ddd}}
.v{{font-weight:bold;font-size:1.1em}}</style></head><body>
<h1>{html.escape(title)}</h1>
<p>TiO2({s['face']}) 기판 {s['n_sub']}셀(아래 {N_FIX}셀 고정) 위에 CrO2 {s['n_film']}셀(Cr 층 {2*s['n_film']}개, 법선 두께 약
{s['n_film']*s['film_period']:.1f} Å)을 완전 정합으로 올리고 원자 위치를 이완했다. 면내 격자 {s['inplane'][0]:.3f} × {s['inplane'][1]:.3f} Å,
원자 {s['n_atoms']}개, 진공 {VACUUM:g} Å, 쌍극자 보정.</p>
<p class="v">막(Cr 층 전체) E_F 스핀 분극 P = {'—' if fp is None else f'{fp:.3f}'} → {('E_F에 상태가 거의 없음(막 DOS ↑' + f"{res.get('film_dos_up_ef', 0):.4f}" + ' / ↓' + f"{res.get('film_dos_dn_ef', 0):.4f}" + ' states/eV) — 금속이 아니라 P를 정의할 수 없다') if res.get('film_gapped') else ('반금속 ' + ('유지' if hm else '약화/깨짐'))} (기준 P &gt; 0.95, 원자 투영 DOS라 벌크 1.000보다 조금 낮게 나올 수 있음).
총 자화 {r['scf'].get('total_mag')} μB/셀 (강자성 Cr⁴⁺ 기대값 ±{r.get('mag_check', {}).get('target', 0):g}).
{('<b>주의: ' + html.escape(r['mag_check']['warning']) + '</b>') if r.get('mag_check', {}).get('warning') else ''}</p>
<p><img src="layers.png" style="max-width:900px;width:100%"></p>
<table><tr><th>층</th><th>원소</th><th>z (Å)</th><th>모멘트/양이온 (μB)</th><th>d 전자 수 (Löwdin)</th>
<th>DOS↑(E_F)</th><th>DOS↓(E_F)</th><th>층 P</th></tr>{rows}</table>
<p>읽는 법: Cr⁴⁺(d²)면 모멘트 약 2 μB(PBE 원자 구 안 값은 1.7~1.8 정도), 계면 Ti 모멘트가 0에서 벗어나면 Ti³⁺ 쪽 전하 이동.
d 전자 수는 절대값보다 층 사이 차이(원자가 변화)를 본다. 층 DOS에는 같은 높이(±1 Å)의 O도 합쳤다.</p>
<h2>계산 조건</h2><p>QE 7.5 PBE, U = 0, SSSP 1.3 efficiency, ecutwfc {ECUTWFC:g} / ecutrho {ECUTRHO:g} Ry,
k {KPTS[s['face']]} (이완·scf) / {KPTS_DOS[s['face']]} (DOS), MV smearing 0.01 Ry, relax 힘 기준 1e-3 Ry/bohr.
기판 격자 = TiO2 PBE 이완값(1단계 03), 막의 법선 간격 출발값 = 1단계 완전 정합 변형 CrO2. 생성 {dt.datetime.now():%Y-%m-%d %H:%M}.</p>
</body></html>"""
    (out / "report.html").write_text(doc, encoding="utf-8")


# ---------------------------------------------------------------------------
# 작업
# ---------------------------------------------------------------------------

def job(face: str, n: int, publish: bool) -> dict:
    name = f"s{face}_n{n}"
    out = OUT_ROOT / name
    out.mkdir(parents=True, exist_ok=True)
    prefix = f"p2_{name}"
    sc = scratch_dir(prefix)
    slab0, info = build_slab(face, n)
    slab0.write(str(out / "initial.cif"))
    rp = out / "relax" / "espresso.pwo"
    rpwo = rp.read_text(encoding="utf-8", errors="replace") if rp.exists() else ""
    mcp = out / "mag_check.json"     # 자기 상태 점검 진행 기록 (12/20: 8시간 창에서 scf·nscf·밴드 중간에 멈춰도 이어 가게)
    mag = json.loads(mcp.read_text(encoding="utf-8")) if mcp.exists() else None
    relax_ran = False
    if "bfgs converged" in rpwo and has_rho(sc, prefix):
        # 이완이 이미 끝났고 그 밀도가 스크래치에 그대로 있다 -> 다시 돌리지 않는다(원자 출발 SCF는 다른 자기 상태로 갈 수 있음)
        print("  이완 이미 수렴 — 건너뜀", flush=True)
    else:
        relax_ran = True
        if mag is not None and (mag.get("done") or not mag.get("kicked")):
            mag = None                # 이완을 다시 하면 예전 점검은 무효 (묶었다 푼 이완을 잇는 중이면 유지)
            mcp.unlink(missing_ok=True)
        at = resume_geometry(rp, slab0)
        archive(rp)
        done = False
        if STOP_MARK in rpwo and has_rho(sc, prefix) and os.environ.get("CRO2_NO_RESTART") != "1":
            # 지난번에 저장하고 멈췄다 -> 멈춘 지점에서 그대로 잇는다(12/14 집컴 시험: 다시 시작하면 첫 이온 단계에만 88분).
            print("  저장하고 멈춘 계산 — restart로 이어 감", flush=True)
            write_pw(at, out / "relax", "relax", prefix, sc, KPTS_RELAX[face], info, restart=True)
            try:
                rpwo = pw(out / "relax")
                done = True
            except subprocess.CalledProcessError as e:
                print(f"  restart 실패(rc={e.returncode}) -> 마지막 구조에서 새로 시작", flush=True)
                archive(rp)
        if not done:
            write_pw(at, out / "relax", "relax", prefix, sc, KPTS_RELAX[face], info)
            rpwo = pw(out / "relax")
        # 12/14: 이온 단계 SCF가 수렴 못 하면 QE가 멈춘다 -> 마지막 완료 구조에서 혼합을 낮춰 두 번까지 다시
        for beta in (0.08, 0.05):
            if NOCONV_MARK not in rpwo:
                break
            print(f"  이온 단계 SCF 수렴 실패 -> 마지막 완료 구조에서 mixing_beta {beta}로 다시", flush=True)
            at = resume_geometry(rp, slab0)
            archive(rp)
            write_pw(at, out / "relax", "relax", prefix, sc, KPTS_RELAX[face], info, beta=beta)
            rpwo = pw(out / "relax")
        if NOCONV_MARK in rpwo:
            raise RuntimeError(f"{name}: 이온 단계 SCF가 혼합을 낮춰도 수렴하지 않음 — 직접 확인 필요")
    if "End of BFGS Geometry Optimization" not in rpwo and "bfgs converged" not in rpwo:
        print("  경고: BFGS 수렴 표시 없음 — 마지막 구조로 계속", flush=True)

    def final_atoms() -> Atoms:
        a = read_last(rp)
        a.set_initial_magnetic_moments(slab0.get_initial_magnetic_moments())
        a.set_constraint(slab0.constraints)
        return a

    fin = final_atoms()
    # 12/13 자기 다중해 점검: s001_n1에서 같은 구조가 2.9 uB 상태와 4.00 uB 상태(셀당 약 210 meV 낮음)로 모두 수렴했고,
    # 원자 밀도에서 새로 출발한 최종 scf는 −0.35 uB 상태(약 1 eV 높음)로 떨어졌다.
    target = 2.0 * slab0.get_chemical_symbols().count("Cr")     # Cr4+ d2 강자성이면 2 uB/Cr

    def save_mag() -> None:
        mcp.write_text(json.dumps(mag, ensure_ascii=False, indent=2), encoding="utf-8")

    if mag is None:
        mag = {"target": target, "relax_mag": last_mag(rpwo), "relax_E_ry": last_energy(rpwo), "kicked": False}
        mag["done"] = not (mag["relax_mag"] is None or abs(abs(mag["relax_mag"]) - target) > 0.3)
        save_mag()
    if not mag["done"]:
        if not mag["kicked"]:
            print(f"  총 자화 {mag['relax_mag']} (기대 ±{target:g}) -> 총 자화를 묶은 scf로 밀도를 만든 뒤 풀고 다시 이완", flush=True)
            archive(out / "fsm" / "espresso.pwo")
            write_pw(fin, out / "fsm", "scf", prefix, sc, KPTS_RELAX[face], info, tot_mag=target)
            pw(out / "fsm")
            mag["kicked"] = True
            save_mag()                # 여기서부터 멈추면 다음 실행은 이 이완을 restart로 잇는다
            archive(rp)
            relax_ran = True
            write_pw(fin, out / "relax", "relax", prefix, sc, KPTS_RELAX[face], info, from_file=True)
            rpwo = pw(out / "relax")
            fin = final_atoms()
        mag.update({"kick_mag": last_mag(rpwo), "kick_E_ry": last_energy(rpwo)})
        if mag["kick_E_ry"] is not None and mag["relax_E_ry"] is not None and mag["kick_E_ry"] > mag["relax_E_ry"] + 2e-4:
            mag["warning"] = "묶었다 푼 상태가 처음 상태보다 에너지가 높다 — 직접 확인 필요"
            print("  경고: " + mag["warning"], flush=True)
        mag["done"] = True
        save_mag()
    fin.write(str(out / "relaxed.cif"))
    if relax_ran:                     # 이완을 이번 실행에서 돌렸으면 뒤 단계의 옛 출력은 못 쓴다
        for sub_ in ("scf", "nscf"):
            archive(out / sub_ / "espresso.pwo")
        (out / "dos" / "projwfc.out").unlink(missing_ok=True)
        shutil.rmtree(out / "bands", ignore_errors=True)
    sp = out / "scf" / "espresso.pwo"
    if stage_done(sp):
        print("  scf 이미 끝남 — 건너뜀", flush=True)
        scf_txt = sp.read_text(encoding="utf-8", errors="replace")
    else:
        write_pw(fin, out / "scf", "scf", prefix, sc, KPTS[face], info, from_file=has_rho(sc, prefix))
        scf_txt = pw(out / "scf")
    scf = parse_scf(scf_txt)
    mref = mag.get("kick_mag", mag["relax_mag"])
    mag["scf_mag"] = scf.get("total_mag")
    if mref is not None and scf.get("total_mag") is not None and abs(abs(scf["total_mag"]) - abs(mref)) > 0.3:
        mag["warning"] = f"최종 scf 총 자화 {scf['total_mag']} 가 이완 때 {mref} 와 다르다 — 다른 자기 상태"
        print("  경고: " + mag["warning"], flush=True)
    npo = out / "nscf" / "espresso.pwo"
    if stage_done(npo):
        nscf_txt = npo.read_text(encoding="utf-8", errors="replace")
    else:
        write_pw(fin, out / "nscf", "nscf", prefix, sc, KPTS_DOS[face], info)
        nscf_txt = pw(out / "nscf")
    ef = fermi(nscf_txt) or scf["efermi"]
    dd = out / "dos"
    dd.mkdir(parents=True, exist_ok=True)
    (dd / "projwfc.in").write_text(
        f"&PROJWFC\n  prefix='{prefix}'\n  outdir='{sc}'\n  filpdos='{dd / prefix}'\n"
        f"  Emin=-10.0, Emax=8.0, DeltaE=0.02\n  degauss=0.01, ngauss=0\n/\n", encoding="utf-8")
    nn = nprocs_now()
    pj = dd / "projwfc.out"
    if not (pj.exists() and "JOB DONE" in pj.read_text(encoding="utf-8", errors="replace")):
        # 밴드 단계가 nscf 파동함수를 덮어쓰므로 projwfc는 반드시 밴드보다 먼저 끝나야 한다
        run(shlex.split(pw_command(nn, binary="projwfc.x")) + ["-in", "projwfc.in"], dd, pj)
    lowdin = parse_lowdin((dd / "projwfc.out").read_text(encoding="utf-8", errors="replace"), len(fin))
    res = analyze(fin, scf, dd, prefix, ef, lowdin)
    title = f"TiO2({face}) 위 CrO2 {n}셀 슬랩 (U = 0)"
    plot_layers(res, out / "layers.png", title)
    # 12/20 사용자 지시: 슬랩도 기본으로 밴드까지. 면내 경로 (001) 정사각 Γ–X–M–Γ, (100) 직사각 Γ–X–S–Y–Γ
    bands = bands_stage(out / "scf" / "espresso.pwi", out, "slab_sq" if face == "001" else "slab_rect",
                        ef, title + " — bands")
    r = {"job": name, "structure": {k: v for k, v in info.items() if k != "cell_ids"},
         "scf": scf, "efermi_nscf": ef, "mag_check": mag, "result": res, "bands": bands}
    (out / "summary.json").write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(out, r, title)
    add_to_report(out / "report.html", bands)
    # 큰 PDOS 원자별 파일은 발행·저장소에 다 둘 필요 없음 -> 남겨 두되 발행 폴더 크기는 작음(수 MB)
    if publish:
        links = publish_and_get_links("CrO2", f"06_slab_TiO2-{face}_n{n}_u0", out, title)
        print_links(links)
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    global DRY
    DRY = args.dry_run
    for face, n in JOBS:
        name = f"s{face}_n{n}"
        if args.only and name not in args.only.split(","):
            continue
        if args.dry_run:
            slab, info = build_slab(face, n)
            layers = cation_layers(slab)
            seq = "".join("C" if slab[L[0]].symbol == "Cr" else "T" for L in layers)
            fixed = len(slab.constraints[0].index)
            print(f"{name}: atoms={info['n_atoms']} fixed={fixed} layers={len(layers)} {seq} "
                  f"inplane={info['inplane'][0]:.3f}x{info['inplane'][1]:.3f} Lz={info['Lz']:.1f} "
                  f"ratio={info['film_period']/info['tio2_period']:.4f} "
                  f"formula={slab.get_chemical_formula()}", flush=True)
            d = OUT_ROOT / "_dryrun" / name
            d.mkdir(parents=True, exist_ok=True)
            slab.write(str(d / "initial.cif"))
            write_pw(slab, d, "relax", "dry", Path("/tmp"), KPTS[face], info)
            continue
        if name in os.environ.get("CRO2_SKIP", "").split(","):   # 다른 머신(집컴)에 넘긴 작업
            print(f"[skip-other] {name}", flush=True)
            continue
        if (OUT_ROOT / name / "summary.json").exists():
            print(f"[skip] {name}", flush=True)
            continue
        print(f"[start] {name} {dt.datetime.now():%F %T} nprocs={nprocs_now()}", flush=True)
        r = job(face, n, publish=os.environ.get("CRO2_NO_PUBLISH") != "1")
        print(f"[done] {name} {dt.datetime.now():%F %T} film_P={r['result']['film_P']}", flush=True)


if __name__ == "__main__":
    main()
