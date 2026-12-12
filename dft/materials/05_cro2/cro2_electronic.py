r"""CrO2 (루틸, 강자성 반금속) — 벌크 전자구조: SCF -> 밴드 -> 스핀별 DOS/PDOS.

## 왜 이 계산인가

CrO2는 TiO2 기판 위 성장 목표 상(Cr4+, d2)이다. 알려진 성질:
- 루틸 구조 P4_2/mnm (#136), a = 4.421 A, c = 2.916 A (벌크 실험값, CrO2 9편 종합 보고서 6.5절).
- 강자성, Cr당 2 uB (d2 -> 정수 모멘트는 반금속의 표시).
- **반금속(half-metal)**: 다수 스핀은 금속, 소수 스핀은 E_F에 갭 -> 스핀 분극 ~100%
  (Anguelouch 2001 점접촉 안드레예프 반사 98.4%).

이 스크립트로 확인할 것:
1. Cr당 자기 모멘트가 2 uB인가 (셀 총합 4 uB, Cr 2개).
2. 소수 스핀 채널에 E_F를 가로지르는 갭이 있는가 (반금속인가).
3. E_F에서의 스핀 분극 P = (N_up - N_dn) / (N_up + N_dn).
4. U에 따른 변화: 문헌(ARPES, 종합 보고서 6.6절)은 GGA에서 U_eff ~ 0.4 eV가 가장 잘 맞고
   U 없는 GGA로도 충분하다고 했다 -> 기본은 U = 0, 비교로 U = 3 (LSDA+U 문헌값).

## 구조

루틸: Cr (2a) (0,0,0), (1/2,1/2,1/2); O (4f) (u,u,0) 등, u = 0.3024 (Porta 1972 실험값).
이번에는 실험 격자에 고정한다 (구조 이완은 다음 단계).

## 워크플로우 (Cr2O3/CrO bands.py와 같은 뼈대 + DOS)

scf (smearing) -> nscf (조밀 k, DOS용) -> projwfc.x (총 DOS + Cr d / O p PDOS, 스핀별)
-> bands (고대칭 경로) -> bands.x (spin_component 1, 2 둘 다).

Run (WSL dft env):
    python cro2_electronic.py --u 0
    python cro2_electronic.py --u 3
    python cro2_electronic.py --u 0 --dry-run      # 입력 파일만 만들고 QE는 안 돌림
    python cro2_electronic.py --u 0 --plot-only    # 기존 출력으로 그림/리포트만 다시
"""

from __future__ import annotations

import argparse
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
from ase.io.espresso import write_espresso_in
from ase.spacegroup import crystal

HERE = Path(__file__).resolve().parent
DFT_ROOT = HERE.parents[1]
if str(DFT_ROOT) not in sys.path:
    sys.path.insert(0, str(DFT_ROOT))

from qe_lab.paths import PSEUDO_DIR, _bin, pw_command, scratch_dir  # noqa: E402
from qe_lab.pseudos import pseudopotentials  # noqa: E402
from qe_lab.publish import print_links, publish_and_get_links  # noqa: E402

A_EXP, C_EXP, U_OX = 4.421, 2.916, 0.3024
ECUTWFC, ECUTRHO = 50.0, 400.0          # SSSP efficiency (Cr uspp, O PAW) - CrO/Cr2O3와 동일
KPTS_SCF = (8, 8, 12)                   # a=4.42, c=2.92 A -> k 간격 ~0.028 1/A로 비슷하게
KPTS_NSCF = (14, 14, 20)                # DOS용 조밀 격자
NBND = 40                               # 점유 ~ (Cr 2x14 + O 4x6)/2 = 26 -> 빈 띠 여유
PATH_STRING = "GXMGZRAZ,XR,MA"          # simple tetragonal (ASE TET)
NPOINTS_PER_SEG = 30
MOMENT0 = 2.0                           # d2 -> 2 uB/Cr 초기값 (강자성: 모두 같은 부호)


def build_cro2():
    atoms = crystal(
        ["Cr", "O"],
        basis=[(0.0, 0.0, 0.0), (U_OX, U_OX, 0.0)],
        spacegroup=136,
        cellpar=[A_EXP, A_EXP, C_EXP, 90, 90, 90],
    )
    syms = atoms.get_chemical_symbols()
    if syms.count("Cr") != 2 or syms.count("O") != 4:
        raise ValueError(f"unexpected rutile cell: {syms}")
    atoms.set_initial_magnetic_moments([MOMENT0 if s == "Cr" else 0.0 for s in syms])
    return atoms


def run_cmd(cmd: list[str], cwd: Path, stdout_path: Path) -> None:
    with stdout_path.open("w", encoding="utf-8") as fh:
        subprocess.run(cmd, cwd=str(cwd), stdout=fh, stderr=subprocess.STDOUT, check=True)


class Calc:
    def __init__(self, u: float, nprocs: int):
        self.u = u
        self.nprocs = nprocs
        tag = f"u{u:g}"
        self.prefix = f"cro2_{tag}"
        self.out = HERE / f"outputs_{tag}"
        self.scratch = scratch_dir(self.prefix)
        # FM이라 Cr species가 하나뿐 -> Cr1 분리 없음. U=0이면 HUBBARD 카드 자체를 안 쓴다.
        self.hubbard = f"HUBBARD (ortho-atomic)\nU Cr-3d {u}\n" if u > 0 else ""

    def write_pw(self, atoms, directory: Path, calculation: str, kpts) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        system = {"ecutwfc": ECUTWFC, "ecutrho": ECUTRHO, "nspin": 2,
                  "occupations": "smearing", "smearing": "mv", "degauss": 0.01}
        if calculation in ("nscf", "bands"):
            system["nbnd"] = NBND
        input_data = {
            "control": {"calculation": calculation, "prefix": self.prefix,
                        "outdir": str(self.scratch), "pseudo_dir": str(PSEUDO_DIR),
                        "verbosity": "high", "disk_io": "low" if calculation == "scf" else "medium",
                        "tprnfor": calculation == "scf", "tstress": calculation == "scf"},
            "system": system,
            "electrons": {"conv_thr": 1e-8 if calculation == "scf" else 1e-8, "mixing_beta": 0.4},
        }
        kw = {"kpts": kpts}
        if not isinstance(kpts, np.ndarray):
            kw["koffset"] = (0, 0, 0)
        with (directory / "espresso.pwi").open("w", encoding="utf-8") as fh:
            write_espresso_in(fh, atoms, input_data=input_data,
                              pseudopotentials=pseudopotentials(atoms.get_chemical_symbols()),
                              additional_cards=self.hubbard or None, **kw)

    def run_pw(self, directory: Path) -> None:
        cmd = shlex.split(pw_command(self.nprocs)) + ["-in", "espresso.pwi"]
        run_cmd(cmd, directory, directory / "espresso.pwo")

    def write_projwfc(self) -> Path:
        d = self.out / "dos"
        d.mkdir(parents=True, exist_ok=True)
        (d / "projwfc.in").write_text(
            f"&PROJWFC\n  prefix='{self.prefix}'\n  outdir='{self.scratch}'\n"
            f"  filpdos='{d / self.prefix}'\n  Emin=-25.0, Emax=15.0, DeltaE=0.02\n"
            f"  degauss=0.01, ngauss=0\n/\n", encoding="utf-8")
        return d

    def run_projwfc(self, d: Path) -> None:
        cmd = shlex.split(pw_command(self.nprocs, binary="projwfc.x")) + ["-in", "projwfc.in"]
        run_cmd(cmd, d, d / "projwfc.out")

    def run_bandsx(self) -> None:
        for ispin, tag in [(1, "up"), (2, "dw")]:
            f = self.out / f"bandsx_{tag}.in"
            f.write_text(
                f"&BANDS\n  prefix='{self.prefix}'\n  outdir='{self.scratch}'\n"
                f"  filband='{self.out / f'bands_{tag}.dat'}'\n"
                f"  spin_component={ispin}\n  lsym=.false.\n/\n", encoding="utf-8")
            run_cmd([str(_bin("bands.x")), "-in", str(f)], self.out, self.out / f"bandsx_{tag}.out")


# ---------------------------------------------------------------------------
# 결과 읽기
# ---------------------------------------------------------------------------

def parse_scf(pwo: str) -> dict:
    r = {}
    m = re.findall(r"!\s+total energy\s+=\s+(-?\d+\.\d+)\s+Ry", pwo)
    r["energy_ry"] = float(m[-1]) if m else None
    m = re.findall(r"the Fermi energy is\s+(-?\d+\.\d+)\s+ev", pwo)
    r["efermi"] = float(m[-1]) if m else None
    m = re.findall(r"total magnetization\s+=\s+(-?\d+\.\d+)", pwo)
    r["total_mag"] = float(m[-1]) if m else None
    m = re.findall(r"absolute magnetization\s+=\s+(-?\d+\.\d+)", pwo)
    r["abs_mag"] = float(m[-1]) if m else None
    m = re.findall(r"convergence has been achieved in\s+(\d+)\s+iterations", pwo)
    r["scf_iters"] = int(m[-1]) if m else None
    m = re.findall(r"total\s+stress.*?P=\s*(-?\d+\.\d+)", pwo)
    r["pressure_kbar"] = float(m[-1]) if m else None
    # 원자별 모멘트 (Cr만): 마지막 'Magnetic moment per site' 블록
    blocks = pwo.split("Magnetic moment per site")
    if len(blocks) > 1:
        last = blocks[-1].split("\n\n")[0]
        mags = [float(x) for x in re.findall(r"magn=\s*(-?\d+\.\d+)", last)]
        r["site_mags"] = mags
    return r


def load_dos(d: Path, prefix: str):
    tot = np.loadtxt(d / f"{prefix}.pdos_tot")   # E, dosup, dosdw, pdosup, pdosdw
    E, up, dw = tot[:, 0], tot[:, 1], tot[:, 2]

    pd = {}
    for f in sorted(d.glob(f"{prefix}.pdos_atm#*")):
        m = re.search(r"\((\w+)\)_wfc#\d+\((\w)\)", f.name)
        if not m:
            continue
        key = f"{m.group(1)} {m.group(2)}"
        data = np.loadtxt(f)
        u0, d0 = pd.get(key, (np.zeros_like(E), np.zeros_like(E)))
        pd[key] = (u0 + data[:, 1], d0 + data[:, 2])
    return E, up, dw, pd


def analyze(E, up, dw, ef, bands_dw=None) -> dict:
    i0 = int(np.argmin(np.abs(E - ef)))
    nu, nd = float(up[i0]), float(dw[i0])
    pol = (nu - nd) / (nu + nd) if (nu + nd) > 0 else None
    res = {"dos_up_ef": nu, "dos_dw_ef": nd, "polarization": pol}
    # 소수 스핀 갭 (DOS 기준): E_F 주변에서 dw DOS가 임계값 아래인 연속 구간
    thr = 0.02 * float(dw.max())
    if dw[i0] < thr:
        lo = i0
        while lo > 0 and dw[lo] < thr:
            lo -= 1
        hi = i0
        while hi < len(E) - 1 and dw[hi] < thr:
            hi += 1
        res["minority_gap_dos"] = (float(E[lo] - ef), float(E[hi] - ef))
    else:
        res["minority_gap_dos"] = None
    if bands_dw is not None:
        rel = bands_dw - ef
        below = rel[rel < 0]
        above = rel[rel > 0]
        if below.size and above.size:
            res["minority_vbm_path"] = float(below.max())
            res["minority_cbm_path"] = float(above.min())
    return res


# ---------------------------------------------------------------------------
# 그림 + 리포트
# ---------------------------------------------------------------------------

def plot_all(c: Calc, bp, scf: dict) -> dict:
    out = c.out
    xcoords, special_x, labels = bp.get_linear_kpoint_axis()
    nks = len(xcoords)
    raw_up = np.loadtxt(out / "bands_up.dat.gnu")
    raw_dw = np.loadtxt(out / "bands_dw.dat.gnu")
    nbnd = len(raw_up) // nks
    bu = raw_up[:, 1].reshape(nbnd, nks)
    bd = raw_dw[:, 1].reshape(nbnd, nks)
    ef = scf["efermi"]

    E, up, dw, pd = load_dos(out / "dos", c.prefix)
    # nscf의 E_F가 더 정확 (조밀 k) -> 있으면 그걸 DOS 기준으로
    nscf_pwo = (out / "nscf" / "espresso.pwo").read_text(encoding="utf-8", errors="replace")
    m = re.findall(r"the Fermi energy is\s+(-?\d+\.\d+)\s+ev", nscf_pwo)
    ef_dos = float(m[-1]) if m else ef
    info = analyze(E, up, dw, ef_dos, bd)
    info["efermi_scf"] = ef
    info["efermi_nscf"] = ef_dos

    fig, (ax, axd) = plt.subplots(1, 2, figsize=(12, 6), sharey=True,
                                  gridspec_kw={"width_ratios": [3, 1.3]})
    for b in range(nbnd):
        ax.plot(xcoords, bu[b] - ef, color="#b8332a", lw=0.9)
        ax.plot(xcoords, bd[b] - ef, color="#3a6ea5", lw=0.9, ls="--")
    for x in special_x:
        ax.axvline(x, color="#ccc", lw=0.7)
    ax.axhline(0, color="green", ls="--", lw=0.8)
    # 경로 끊김(쉼표) 지점은 ASE가 같은 x에 눈금 두 개(Z, X)를 겹쳐 준다 -> 'Z|X'로 합친다
    tx: list[float] = []
    tl: list[str] = []
    for x, s in zip(special_x, labels):
        if tx and abs(x - tx[-1]) < 1e-9:
            tl[-1] = f"{tl[-1]}|{s}"
        else:
            tx.append(x)
            tl.append(s)
    special_x, labels = tx, tl
    ax.set_xticks(special_x)
    ax.set_xticklabels([s.replace("G", "Γ") for s in labels])
    ax.set_xlim(xcoords[0], xcoords[-1])
    ax.set_ylim(-8, 5)
    ax.set_ylabel("E − E$_F$ (eV)")
    ax.set_title(f"CrO$_2$ rutile FM, U = {c.u:g} eV — bands")
    ax.legend(handles=[plt.Line2D([0], [0], color="#b8332a", label="spin up (majority)"),
                       plt.Line2D([0], [0], color="#3a6ea5", ls="--", label="spin down (minority)")],
              fontsize=9, loc="lower right")

    Er = E - ef_dos
    axd.plot(up, Er, color="#b8332a", lw=1.0, label="total up")
    axd.plot(-dw, Er, color="#3a6ea5", lw=1.0, label="total down")
    colors = {"Cr d": "#7a3e9d", "O p": "#d98c1a"}
    for key, col in colors.items():
        if key in pd:
            pu, pdn = pd[key]
            axd.fill_betweenx(Er, 0, pu, color=col, alpha=0.35, lw=0, label=f"{key}")
            axd.fill_betweenx(Er, 0, -pdn, color=col, alpha=0.35, lw=0)
    axd.axhline(0, color="green", ls="--", lw=0.8)
    axd.axvline(0, color="#999", lw=0.6)
    lim = 1.1 * max(up[(Er > -8) & (Er < 5)].max(), dw[(Er > -8) & (Er < 5)].max())
    axd.set_xlim(-lim, lim)
    axd.set_xlabel("DOS (states/eV/cell)\n← down | up →")
    axd.set_title("spin-resolved DOS")
    axd.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "bands_dos.png", dpi=140)
    plt.close(fig)

    # 리포트
    mags = scf.get("site_mags") or []
    cr_m = mags[:2] if mags else []
    gap = info.get("minority_gap_dos")
    pol = info.get("polarization")
    half = gap is not None
    gap_txt = (f"소수 스핀 DOS가 E−E<sub>F</sub> = {gap[0]:+.2f} ~ {gap[1]:+.2f} eV 구간에서 사실상 0 "
               f"→ <b>반금속</b>" if half else "소수 스핀 DOS가 E<sub>F</sub>에서 0이 아님 → 반금속 아님")
    path_txt = ""
    if "minority_vbm_path" in info:
        path_txt = (f"고대칭 경로 위 소수 스핀: 가전자대 꼭대기 {info['minority_vbm_path']:+.3f} eV, "
                    f"전도대 바닥 {info['minority_cbm_path']:+.3f} eV (E<sub>F</sub> 기준).")
    html = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"/>
<title>CrO2 U={c.u:g} 전자구조</title><style>body{{font-family:'Malgun Gothic',sans-serif;margin:28px;
color:#111;line-height:1.6;max-width:1100px}}img{{max-width:100%;border:1px solid #ddd;border-radius:8px}}
table{{border-collapse:collapse}}td,th{{border:1px solid #ccc;padding:4px 10px}}
.box{{border-left:4px solid #4c78a8;background:#f6f8fb;padding:12px 16px;margin:12px 0}}</style></head><body>
<h1>CrO<sub>2</sub> (루틸, 강자성) 벌크 전자구조 — U = {c.u:g} eV</h1>
<div class="box">실험 격자 a = {A_EXP} Å, c = {C_EXP} Å, u = {U_OX} 고정 (이완 안 함). PBE{'' if c.u == 0 else f'+U (ortho-atomic, U = {c.u:g} eV)'},
SSSP efficiency, ecut {ECUTWFC:g}/{ECUTRHO:g} Ry, scf k {KPTS_SCF}, DOS용 nscf k {KPTS_NSCF}.</div>
<table>
<tr><th>항목</th><th>계산값</th><th>실험/문헌</th></tr>
<tr><td>셀 총 자화 (Cr 2개)</td><td>{scf.get('total_mag')} μB</td><td>4 μB (2 μB/Cr)</td></tr>
<tr><td>Cr 자리 모멘트 (구 적분)</td><td>{', '.join(f'{x:.3f}' for x in cr_m)} μB</td><td>~2 μB (구 반지름 밖 성분 제외라 조금 작게 나옴)</td></tr>
<tr><td>E<sub>F</sub>에서 DOS up / down</td><td>{info['dos_up_ef']:.3f} / {info['dos_dw_ef']:.4f} states/eV</td><td></td></tr>
<tr><td>스핀 분극 P(E<sub>F</sub>)</td><td>{'' if pol is None else f'{100*pol:.1f} %'}</td><td>98.4 % (Anguelouch 2001, 점접촉 안드레예프)</td></tr>
<tr><td>소수 스핀 갭</td><td>{'' if not half else f'{gap[0]:+.2f} ~ {gap[1]:+.2f} eV'}</td><td>반금속</td></tr>
<tr><td>잔류 압력 (실험 격자에서)</td><td>{scf.get('pressure_kbar')} kbar</td><td>0에 가까울수록 이 범함수의 평형 격자가 실험과 비슷</td></tr>
<tr><td>총 에너지</td><td>{scf.get('energy_ry')} Ry</td><td></td></tr>
</table>
<div class="box">{gap_txt}. {path_txt}</div>
<img src="bands_dos.png" alt="bands + DOS"/>
<p>빨간 실선 = 다수 스핀(up), 파란 점선 = 소수 스핀(down). DOS 패널은 오른쪽이 up, 왼쪽이 down,
색칠은 Cr d(보라)·O p(주황) 투영.</p>
<p>워크플로우: scf → nscf(조밀 k) → projwfc.x(총 DOS·PDOS) → bands(경로 {PATH_STRING}) → bands.x(up, down).
원본: scf/, nscf/, dos/, bands/ 폴더의 espresso.pwo, *.pdos_*, bands_*.dat.gnu.</p>
</body></html>"""
    (out / "report.html").write_text(html, encoding="utf-8")
    summary = {"u": c.u, **{k: v for k, v in scf.items()}, **info}
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="CrO2 rutile FM bulk electronic structure.")
    ap.add_argument("--u", type=float, default=0.0, help="Hubbard U on Cr 3d [eV] (0 = plain PBE).")
    ap.add_argument("--nprocs", type=int, default=6)
    ap.add_argument("--dry-run", action="store_true", help="write inputs only.")
    ap.add_argument("--plot-only", action="store_true", help="replot from existing outputs.")
    ap.add_argument("--no-publish", action="store_true")
    ap.add_argument("--quick", action="store_true",
                    help="pipeline smoke test: coarse k, 1 rank, outputs_quick_*, no publish.")
    args = ap.parse_args()

    os.environ["OMP_NUM_THREADS"] = "1"
    global KPTS_SCF, KPTS_NSCF, NPOINTS_PER_SEG
    if args.quick:
        KPTS_SCF, KPTS_NSCF, NPOINTS_PER_SEG = (4, 4, 6), (6, 6, 8), 8
        args.nprocs, args.no_publish = 1, True
    c = Calc(args.u, args.nprocs)
    if args.quick:
        c.out = HERE / f"outputs_quick_u{args.u:g}"
        c.prefix = f"cro2_quick_u{args.u:g}"
        c.scratch = scratch_dir(c.prefix)
    c.out.mkdir(parents=True, exist_ok=True)
    atoms = build_cro2()
    bp = atoms.cell.bandpath(PATH_STRING, npoints=NPOINTS_PER_SEG * (len(PATH_STRING.replace(",", "")) - 1))
    kpath = np.hstack([bp.kpts, np.ones((len(bp.kpts), 1))])

    if not args.plot_only:
        c.write_pw(atoms, c.out / "scf", "scf", KPTS_SCF)
        if args.dry_run:
            c.write_pw(atoms, c.out / "nscf", "nscf", KPTS_NSCF)
            c.write_pw(atoms, c.out / "bands", "bands", kpath)
            c.write_projwfc()
            print(f"[dry-run] inputs written under {c.out}")
            return
        print("[1/5] scf ...", flush=True)
        c.run_pw(c.out / "scf")
        print("[2/5] nscf (dense k for DOS) ...", flush=True)
        c.write_pw(atoms, c.out / "nscf", "nscf", KPTS_NSCF)
        c.run_pw(c.out / "nscf")
        print("[3/5] projwfc.x (DOS + PDOS) ...", flush=True)
        d = c.write_projwfc()
        c.run_projwfc(d)
        print("[4/5] bands (path) ...", flush=True)
        c.write_pw(atoms, c.out / "bands", "bands", kpath)
        c.run_pw(c.out / "bands")
        print("[5/5] bands.x (up, down) ...", flush=True)
        c.run_bandsx()

    scf = parse_scf((c.out / "scf" / "espresso.pwo").read_text(encoding="utf-8", errors="replace"))
    s = plot_all(c, bp, scf)
    print("=" * 60)
    print(json.dumps(s, ensure_ascii=False, indent=2))
    print("=" * 60)
    if args.no_publish:
        return
    pol = s.get("polarization")
    gap = s.get("minority_gap_dos")
    desc = (f"루틸 CrO2 강자성 벌크(실험 격자), U={c.u:g} eV: scf→nscf→PDOS→bands. "
            f"총 자화 {s.get('total_mag')} uB/셀(기대 4)"
            + (f", P(E_F)={100*pol:.1f}%" if pol is not None else "")
            + (f", 소수 스핀 갭 {gap[0]:+.2f}~{gap[1]:+.2f} eV(반금속)" if gap else ", 소수 스핀 갭 없음"))
    try_name = f"01_electronic_u{c.u:g}"
    links = publish_and_get_links("CrO2", try_name, c.out, desc)
    print_links(links)


if __name__ == "__main__":
    main()
