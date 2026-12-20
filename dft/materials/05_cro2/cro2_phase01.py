r"""CrO2 프로젝트 0·1단계 — 벌크 기준 잡기 + TiO2(001)/(100) 기판 정합 변형.

## 목적 (2026-12-11 사용자 프로젝트)

TiO2(001)·(100) 위 CrO2 박막에서 "강자성 + 반금속이 유지되는 범위"를 찾고, 그 후보의
열역학으로 MBE 성장 조건을 만드는 프로젝트의 첫 단계다.

- 0단계: TiO2·CrO2 벌크를 같은 계산 조건으로 이완(vc-relax)해 기준 격자를 잡는다.
  CrO2는 U = 0, 0.5, 1.0 eV 세 가지로 이완해서 실험값(a=4.421, c=2.916 A, 2 uB/Cr,
  분극 98.4%)과 비교한다. 지금까지 값(01_electronic)은 실험 격자 고정이라 26 kbar가 남아 있었다.
- 1단계: 기판에 맞춰 면내 격자를 고정하고 수직축만 이완한다.
    * TiO2(001): 막의 c축이 법선. 면내 a = b = a(TiO2), c는 자유 (cell_dofree='z').
    * TiO2(100): 막의 a축이 법선. 면내 b = a(TiO2), c = c(TiO2), a는 자유 (cell_dofree='x').
  변형 비율 f = 0.5, 1.0 (f = 1이 완전 정합, f = 0.5는 반쯤 풀린 두꺼운 막의 대리).
  면내 격자 = CrO2(DFT) + f * (TiO2(DFT) - CrO2(DFT)) — 두 물질을 같은 PBE로 계산해
  PBE의 격자 과대평가가 서로 상쇄되게 한다.
  각 점에서 FM DOS(분극·소수 스핀 갭·모멘트)와 RuO2형 AFM 에너지(FM 유지 여부)를 본다.

## 부하 규칙 (사용자 12/11)

pw.x를 띄울 때마다 시각을 본다: 09~23시는 MPI 4개, 그 밖은 6개(물리 코어 6개 —
하이퍼스레드 12개로 늘려도 QE는 거의 안 빨라짐). 모두 nice 19. 환경변수
CRO2_NPROCS로 덮어쓸 수 있다.

## 끊김 복구

작업마다 phase01/<작업>/summary.json이 생기면 끝난 것. 다시 실행하면 끝난 작업은
건너뛴다. 끊긴 작업은 처음부터 다시 돈다(6원자 셀이라 수십 분 이내).

Run (WSL dft env):
    python cro2_phase01.py                 # 남은 작업 전부
    python cro2_phase01.py --only relax_u0 # 하나만
    python cro2_phase01.py --quick         # 성긴 설정 파이프라인 시험(발행 없음)
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import os
import re
import shlex
import subprocess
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

HERE = Path(__file__).resolve().parent
DFT_ROOT = HERE.parents[1]
for p in (str(DFT_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from qe_lab.paths import PSEUDO_DIR, pw_command, scratch_dir  # noqa: E402
from qe_lab.pseudos import pseudopotentials  # noqa: E402
from qe_lab.publish import print_links, publish_and_get_links  # noqa: E402
from cro2_electronic import analyze, load_dos, parse_scf  # noqa: E402

RY = 13.605693122994
CRO2_EXP = dict(a=4.421, c=2.916, u=0.3024)
TIO2_EXP = dict(a=4.594, c=2.959, u=0.3048)
ECUTWFC, ECUTRHO = 60.0, 480.0     # vc-relax 응력(Pulay) 때문에 01 단계(50/400)보다 올림
KPTS_SCF = (8, 8, 12)
KPTS_NSCF = (14, 14, 20)
NBND = 40
OUT_ROOT = HERE / "phase01"
QUICK = False


# ---------------------------------------------------------------------------
# 부하 규칙
# ---------------------------------------------------------------------------

def nprocs_now() -> int:
    env = os.environ.get("CRO2_NPROCS")
    if env:
        return int(env)
    h = dt.datetime.now().hour
    return 4 if 9 <= h < 23 else 6


os.environ["OMP_NUM_THREADS"] = "1"   # 안 넣으면 MPI 랭크마다 스레드 12개 -> 48개로 과부하(12/11 시험에서 확인)


def run(cmd: list[str], cwd: Path, out: Path) -> None:
    cwd.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        subprocess.run(["nice", "-n", "19"] + cmd, cwd=str(cwd), stdout=fh,
                       stderr=subprocess.STDOUT, check=True)


def pw(directory: Path) -> str:
    n = nprocs_now()
    cmd = shlex.split(pw_command(n)) + (["-nk", str(n)] if n > 1 else []) + ["-in", "espresso.pwi"]
    run(cmd, directory, directory / "espresso.pwo")
    return (directory / "espresso.pwo").read_text(encoding="utf-8", errors="replace")


# ---------------------------------------------------------------------------
# 구조
# ---------------------------------------------------------------------------

def rutile(sym: str, a: float, b: float, c: float, u: float, mag: float) -> Atoms:
    at = crystal([sym, "O"], basis=[(0, 0, 0), (u, u, 0)], spacegroup=136,
                 cellpar=[a, a, c, 90, 90, 90])
    if abs(b - a) > 1e-9:  # 직교 변형: 분수 좌표 그대로 b만 늘림
        at.set_cell([a, b, c], scale_atoms=True)
    at.set_initial_magnetic_moments([mag if s == sym else 0.0 for s in at.get_chemical_symbols()])
    return at


def afm_copy(at: Atoms) -> Atoms:
    a2 = at.copy()
    m = [0.0] * len(a2)
    sgn = 1.0
    for i, s in enumerate(a2.get_chemical_symbols()):
        if s == "Cr":
            m[i] = 2.0 * sgn
            sgn = -sgn
    a2.set_initial_magnetic_moments(m)
    return a2


def lattice(at: Atoms) -> dict:
    cl = at.cell.cellpar()
    syms = at.get_chemical_symbols()
    m = [i for i, s in enumerate(syms) if s != "O"][0]
    o = [i for i, s in enumerate(syms) if s == "O"]
    # 루틸 u: (0,0,0) 금속 옆 O (u,u,0)의 분수 좌표 x. 거리 두 종류(꼭짓점·적도)도 같이 남긴다.
    sp = at.get_scaled_positions() % 1.0
    xs = [sp[j][0] for j in o if abs(sp[j][2]) < 1e-3 or abs(sp[j][2] - 1) < 1e-3]
    u_frac = min((x if x < 0.5 else 1 - x) for x in xs) if xs else None
    dists = sorted(at.get_distance(m, j, mic=True) for j in o)
    return {"a": float(cl[0]), "b": float(cl[1]), "c": float(cl[2]),
            "volume": float(at.get_volume()), "u": None if u_frac is None else float(u_frac),
            "d_MO_min": float(dists[0]), "d_MO_max": float(dists[-1])}


# ---------------------------------------------------------------------------
# QE 입력
# ---------------------------------------------------------------------------

def hubbard_card(at: Atoms, u: float) -> str:
    if u <= 0:
        return ""
    # ASE는 초기 모멘트가 다른 Cr을 Cr, Cr1 ... species로 나눈다 -> 전부에 U
    mags = at.get_initial_magnetic_moments()
    species = []
    seen = {}
    for s, m in zip(at.get_chemical_symbols(), mags):
        if s != "Cr":
            continue
        key = round(float(m), 6)
        if key not in seen:
            seen[key] = "Cr" if not seen else f"Cr{len(seen)}"
            species.append(seen[key])
    return "HUBBARD (ortho-atomic)\n" + "".join(f"U {sp}-3d {u}\n" for sp in species)


def write_pw(at: Atoms, d: Path, calc: str, prefix: str, outdir: Path, u: float, kpts,
             spin: bool = True, cell_dofree: str | None = None) -> None:
    d.mkdir(parents=True, exist_ok=True)
    system = {"ecutwfc": ECUTWFC, "ecutrho": ECUTRHO, "occupations": "smearing",
              "smearing": "mv", "degauss": 0.01}
    if spin:
        system["nspin"] = 2
    if calc == "nscf":
        system["nbnd"] = NBND
    control = {"calculation": calc, "prefix": prefix, "outdir": str(outdir),
               "pseudo_dir": str(PSEUDO_DIR), "verbosity": "high",
               "tprnfor": True, "tstress": True,
               "disk_io": "low" if calc != "nscf" else "medium"}
    data = {"control": control, "system": system,
            "electrons": {"conv_thr": 1e-9, "mixing_beta": 0.4}}
    if calc == "vc-relax":
        control.update({"etot_conv_thr": 1e-5, "forc_conv_thr": 1e-4, "nstep": 80})
        data["ions"] = {"ion_dynamics": "bfgs"}
        data["cell"] = {"cell_dynamics": "bfgs", "press_conv_thr": 0.2}
        if cell_dofree:
            data["cell"]["cell_dofree"] = cell_dofree
    with (d / "espresso.pwi").open("w", encoding="utf-8") as fh:
        write_espresso_in(fh, at, input_data=data,
                          pseudopotentials=pseudopotentials(at.get_chemical_symbols()),
                          additional_cards=hubbard_card(at, u) or None,
                          kpts=kpts, koffset=(0, 0, 0))


def relaxed(pwo_path: Path, ref: Atoms) -> Atoms:
    at = read(str(pwo_path), format="espresso-out", index=-1)
    at.set_initial_magnetic_moments(ref.get_initial_magnetic_moments())
    return at


def fermi(pwo: str) -> float | None:
    m = re.findall(r"the Fermi energy is\s+(-?\d+\.\d+)\s+ev", pwo)
    return float(m[-1]) if m else None


# ---------------------------------------------------------------------------
# 작업 단위
# ---------------------------------------------------------------------------

def k(scf=True):
    if QUICK:
        return (4, 4, 6) if scf else (6, 6, 8)
    return KPTS_SCF if scf else KPTS_NSCF


def task_tio2(out: Path) -> dict:
    prefix = "p01_tio2"
    sc = scratch_dir(prefix)
    at = rutile("Ti", TIO2_EXP["a"], TIO2_EXP["a"], TIO2_EXP["c"], TIO2_EXP["u"], 0.0)
    write_pw(at, out / "vc_relax", "vc-relax", prefix, sc, 0.0, k(), spin=False)
    pwo = pw(out / "vc_relax")
    fin = relaxed(out / "vc_relax" / "espresso.pwo", at)
    r = {"task": "tio2_relax", "lattice": lattice(fin), "exp": TIO2_EXP,
         "scf": parse_scf(pwo)}
    fin.write(str(out / "relaxed.cif"))
    return r


def electronic(at: Atoms, out: Path, prefix: str, u: float, with_afm: bool = True) -> dict:
    """FM scf -> nscf -> projwfc (+ AFM scf)."""
    sc = scratch_dir(prefix)
    write_pw(at, out / "scf", "scf", prefix, sc, u, k())
    scf = parse_scf(pw(out / "scf"))
    write_pw(at, out / "nscf", "nscf", prefix, sc, u, k(False))
    ef = fermi(pw(out / "nscf")) or scf["efermi"]
    dd = out / "dos"
    dd.mkdir(parents=True, exist_ok=True)
    (dd / "projwfc.in").write_text(
        f"&PROJWFC\n  prefix='{prefix}'\n  outdir='{sc}'\n  filpdos='{dd / prefix}'\n"
        f"  Emin=-25.0, Emax=15.0, DeltaE=0.02\n  degauss=0.01, ngauss=0\n/\n", encoding="utf-8")
    n = nprocs_now()
    run(shlex.split(pw_command(n, binary="projwfc.x")) + ["-in", "projwfc.in"], dd, dd / "projwfc.out")
    E, up, dw, pd = load_dos(dd, prefix)
    info = analyze(E, up, dw, ef)
    info["efermi_nscf"] = ef
    res = {"fm": scf, "dos": info}
    plot_dos(E, up, dw, pd, ef, out / "dos.png", out.name)
    # 12/20 사용자 지시: 기본으로 밴드까지. a = b면 정방 경로, 아니면 사방 경로
    from cro2_bands import bands_stage   # 여기서 불러야 순환 import가 안 생긴다
    la = at.cell.lengths()
    res["bands"] = bands_stage(out / "scf" / "espresso.pwi", out, "bulk_tet" if abs(la[0] - la[1]) < 1e-3 else "bulk_orc",
                               ef, out.name + " — bands", nbnd=NBND)
    if with_afm:
        afm = afm_copy(at)
        write_pw(afm, out / "afm_scf", "scf", prefix + "_afm", scratch_dir(prefix + "_afm"), u, k())
        a = parse_scf(pw(out / "afm_scf"))
        res["afm"] = a
        if a.get("energy_ry") and scf.get("energy_ry"):
            res["dE_afm_minus_fm_meV_per_Cr"] = (a["energy_ry"] - scf["energy_ry"]) * RY * 1000 / 2
    return res


def task_relax(out: Path, u: float) -> dict:
    prefix = f"p01_cro2_u{u:g}"
    sc = scratch_dir(prefix)
    at = rutile("Cr", CRO2_EXP["a"], CRO2_EXP["a"], CRO2_EXP["c"], CRO2_EXP["u"], 2.0)
    write_pw(at, out / "vc_relax", "vc-relax", prefix, sc, u, k())
    pwo = pw(out / "vc_relax")
    fin = relaxed(out / "vc_relax" / "espresso.pwo", at)
    fin.write(str(out / "relaxed.cif"))
    r = {"task": f"relax_u{u:g}", "u": u, "lattice": lattice(fin), "exp": CRO2_EXP,
         "relax_scf": parse_scf(pwo)}
    r.update(electronic(fin, out, prefix + "_e", u))
    return r


def task_strain(out: Path, sub: str, f: float, u: float, ref_cro2: dict, ref_tio2: dict) -> dict:
    prefix = f"p01_s{sub}_f{int(f*100)}_u{u:g}"
    sc = scratch_dir(prefix)
    a0, c0 = ref_cro2["a"], ref_cro2["c"]
    aT, cT = ref_tio2["a"], ref_tio2["c"]
    ain = a0 + f * (aT - a0)
    cin = c0 + f * (cT - c0)
    if sub == "001":   # 면내 a=b 고정, c 자유
        at = rutile("Cr", ain, ain, c0, CRO2_EXP["u"], 2.0)
        dof = "z"
        strain = {"a": ain / a0 - 1, "b": ain / a0 - 1}
    else:              # (100): 법선 = a(x). 면내 b, c 고정, a 자유
        at = rutile("Cr", a0, ain, cin, CRO2_EXP["u"], 2.0)
        dof = "x"
        strain = {"b": ain / a0 - 1, "c": cin / c0 - 1}
    write_pw(at, out / "vc_relax", "vc-relax", prefix, sc, u, k(), cell_dofree=dof)
    pwo = pw(out / "vc_relax")
    fin = relaxed(out / "vc_relax" / "espresso.pwo", at)
    fin.write(str(out / "relaxed.cif"))
    lat = lattice(fin)
    strain["normal"] = (lat["c"] / c0 - 1) if sub == "001" else (lat["a"] / a0 - 1)
    r = {"task": out.name, "substrate": f"TiO2({sub})", "f": f, "u": u, "lattice": lat,
         "strain_vs_relaxed_bulk": strain, "relax_scf": parse_scf(pwo)}
    r.update(electronic(fin, out, prefix + "_e", u))
    return r


# ---------------------------------------------------------------------------
# 그림·리포트
# ---------------------------------------------------------------------------

def plot_dos(E, up, dw, pd, ef, path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = E - ef
    ax.fill_between(x, up, color="#b8332a", alpha=0.25, lw=0)
    ax.fill_between(x, -dw, color="#3a6ea5", alpha=0.25, lw=0)
    ax.plot(x, up, color="#b8332a", lw=1, label="majority (total)")
    ax.plot(x, -dw, color="#3a6ea5", lw=1, label="minority (total)")
    for key, col in (("Cr d", "#7a1f1a"), ("O p", "#2c7a3a")):
        if key in pd:
            u_, d_ = pd[key]
            ax.plot(x, u_, color=col, lw=0.8, ls="--", label=f"{key} PDOS")
            ax.plot(x, -d_, color=col, lw=0.8, ls="--")
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlim(-8, 5)
    lim = max(float(np.max(up[(x > -8) & (x < 5)])), float(np.max(dw[(x > -8) & (x < 5)])))
    ax.set_ylim(-lim * 1.05, lim * 1.05)
    ax.set_xlabel("E − E_F (eV)")
    ax.set_ylabel("DOS (states/eV/cell), minority < 0")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def verdict(r: dict) -> tuple[str, str]:
    dos = r.get("dos", {})
    pol = dos.get("polarization")
    gap = dos.get("minority_gap_dos")
    dE = r.get("dE_afm_minus_fm_meV_per_Cr")
    hm = pol is not None and pol > 0.99 and gap is not None
    fm = dE is not None and dE > 0
    txt = f"반금속 {'유지' if hm else '깨짐'} · 강자성 {'유지' if fm else '깨짐/미확인'}"
    return txt, ("ok" if hm and fm else "bad")


def fmt(v, nd=3):
    if v is None:
        return "—"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(fmt(x, nd) for x in v) + "]"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return html.escape(str(v))


def write_report(out: Path, r: dict, title: str, explain: str) -> None:
    rows = []
    lat = r.get("lattice", {})
    for kk in ("a", "b", "c", "volume", "u", "d_MO_min", "d_MO_max"):
        if kk in lat:
            rows.append((f"격자 {kk}", fmt(lat[kk], 4)))
    if "strain_vs_relaxed_bulk" in r:
        for kk, v in r["strain_vs_relaxed_bulk"].items():
            rows.append((f"변형 {kk} (이완 벌크 대비)", f"{v*100:+.2f} %"))
    fm = r.get("fm") or r.get("scf") or {}
    rows += [("총 자화 (μB/셀)", fmt(fm.get("total_mag"))),
             ("Cr 자리 모멘트 (μB)", fmt((fm.get("site_mags") or [None])[:2])),
             ("압력 (kbar, 이완 후 scf)", fmt(fm.get("pressure_kbar"), 2))]
    dos = r.get("dos")
    if dos:
        rows += [("E_F 스핀 분극 P", fmt(dos.get("polarization"), 4)),
                 ("소수 스핀 갭 (E−E_F, eV)", fmt(dos.get("minority_gap_dos"), 2))]
    if "dE_afm_minus_fm_meV_per_Cr" in r:
        rows.append(("E(AFM) − E(FM) (meV/Cr, +면 FM 안정)", fmt(r["dE_afm_minus_fm_meV_per_Cr"], 1)))
    v = verdict(r)[0] if dos else ""
    img = '<p><img src="dos.png" style="max-width:720px;width:100%"></p>' if (out / "dos.png").exists() else ""
    table = "".join(f"<tr><th>{html.escape(a)}</th><td>{b}</td></tr>" for a, b in rows)
    doc = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>body{{font-family:'Malgun Gothic',sans-serif;max-width:900px;margin:2em auto;line-height:1.6;color:#222}}
th{{text-align:left;background:#f3f1ec;padding:4px 10px}}td{{padding:4px 10px}}table{{border-collapse:collapse}}
tr{{border-bottom:1px solid #ddd}}.v{{font-weight:bold;font-size:1.1em}}</style></head><body>
<h1>{html.escape(title)}</h1><p>{explain}</p>
{f'<p class="v">판정: {html.escape(v)}</p>' if v else ''}
<table>{table}</table>{img}
<h2>계산 조건</h2><p>QE 7.5 PBE, SSSP 1.3 efficiency, ecutwfc {ECUTWFC:g} / ecutrho {ECUTRHO:g} Ry,
k {k()} (scf) / {k(False)} (DOS), Marzari-Vanderbilt smearing 0.01 Ry, U = {r.get('u', 0):g} eV (ortho-atomic).
판정 기준: 반금속 = E_F 분극 &gt; 0.99이고 소수 스핀 DOS에 E_F를 덮는 갭이 있음, 강자성 = RuO2형 AFM보다 에너지가 낮음.</p>
<p>원자료: summary.json, 각 하위 폴더의 espresso.pwi/pwo. 생성 {dt.datetime.now():%Y-%m-%d %H:%M}.</p>
</body></html>"""
    (out / "report.html").write_text(doc, encoding="utf-8")


# ---------------------------------------------------------------------------
# 대기열
# ---------------------------------------------------------------------------

U_LIST = (0.0, 0.5, 1.0)
STRAINS = [("001", 1.0), ("001", 0.5), ("100", 1.0), ("100", 0.5)]
PUB = {"tio2_relax": "03_TiO2_reference_relax"}
for _u in U_LIST:
    PUB[f"relax_u{_u:g}"] = f"04_bulk_relax_u{_u:g}"
for _s, _f in STRAINS:
    PUB[f"strain_{_s}_f{int(_f*100)}"] = f"05_strain_TiO2-{_s}_f{int(_f*100)}_u0"


def load(name: str) -> dict | None:
    p = OUT_ROOT / name / "summary.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def finish(name: str, r: dict, title: str, explain: str, publish: bool) -> None:
    out = OUT_ROOT / name
    (out / "summary.json").write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(out, r, title, explain)
    if r.get("bands"):
        from cro2_bands import add_to_report
        add_to_report(out / "report.html", r["bands"])
    if publish:
        links = publish_and_get_links("CrO2", PUB[name], out, title)
        print_links(links)


def main() -> None:
    global QUICK, OUT_ROOT
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        QUICK = True
        OUT_ROOT = HERE / "phase01_quick"
    publish = not QUICK
    names = ["tio2_relax"] + [f"relax_u{u:g}" for u in U_LIST] + [f"strain_{s}_f{int(f*100)}" for s, f in STRAINS]
    if QUICK:
        names = ["tio2_relax", "relax_u0", "strain_100_f100"]
    for name in names:
        if args.only and name != args.only:
            continue
        if load(name):
            print(f"[skip] {name} (summary.json 있음)", flush=True)
            continue
        print(f"[start] {name} {dt.datetime.now():%F %T} nprocs={nprocs_now()}", flush=True)
        out = OUT_ROOT / name
        out.mkdir(parents=True, exist_ok=True)
        if name == "tio2_relax":
            r = task_tio2(out)
            finish(name, r, "TiO2 루틸 기준 격자 (PBE vc-relax)",
                   "기판 TiO2를 CrO2와 같은 조건으로 이완했다. 변형 계산의 면내 격자는 이 값을 쓴다 "
                   f"(실험 a={TIO2_EXP['a']}, c={TIO2_EXP['c']} Å).", publish)
        elif name.startswith("relax_u"):
            u = float(name[len("relax_u"):])
            r = task_relax(out, u)
            finish(name, r, f"CrO2 벌크 이완 + 전자구조 (U = {u:g} eV)",
                   "실험 격자에서 출발해 격자·원자 위치를 모두 이완(vc-relax)한 뒤 FM DOS와 RuO2형 AFM "
                   f"에너지를 계산했다. 실험 a={CRO2_EXP['a']}, c={CRO2_EXP['c']} Å, 2 μB/Cr, 분극 98.4%.",
                   publish)
        else:
            _, sub, ftag = name.split("_")
            f = int(ftag[1:]) / 100
            rc = load("relax_u0")
            rt = load("tio2_relax")
            if not (rc and rt):
                print(f"[wait] {name}: relax_u0 / tio2_relax 먼저 필요", flush=True)
                continue
            r = task_strain(out, sub, f, 0.0, rc["lattice"], rt["lattice"])
            desc = ("면내 a=b를 기판에 맞추고 c축(법선)만 이완" if sub == "001"
                    else "면내 b·c를 기판에 맞추고 a축(법선)만 이완")
            finish(name, r, f"TiO2({sub}) 정합 변형 CrO2 — 변형 비율 {int(f*100)}% (U = 0)",
                   f"{desc}했다. 변형 비율 100% = 완전 정합(얇은 막), 50% = 반쯤 풀린 막의 대리. "
                   "면내 격자 = CrO2(DFT) + f·(TiO2(DFT) − CrO2(DFT)).", publish)
        print(f"[done] {name} {dt.datetime.now():%F %T} 판정: {verdict(r)[0] if 'dos' in r else '-'}", flush=True)


if __name__ == "__main__":
    main()
