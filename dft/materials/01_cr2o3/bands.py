r"""Cr2O3 (AFM + DFT+U) 밴드구조 — E(k) along the RHL1 high-symmetry path.

DOS는 모든 k를 뭉개 "에너지별 상태 개수"만 보여준다. **밴드구조**는 그 반대로,
k(파수)를 고대칭 경로를 따라 이동시키며 각 k에서의 에너지 준위 E_n(k)를 그대로
보여준다 — DFT 계산의 가장 표준적인 결과물이자 DOS의 갭이 "어디서" 열리는지
(직접 vs 간접 갭), 밴드가 얼마나 분산(dispersive)되는지를 알려준다.

워크플로우:
    scf    (전자밀도 확정, calculation='bands'가 재사용)
    bands  (고대칭 경로 위에서 고유값 계산, K_POINTS crystal 명시적 리스트)
    bands.x (QE 후처리: 지그재그 고유값을 연속된 밴드로 재정렬 + 대칭 라벨)

k-경로는 ASE가 spglib으로 격자를 인식해 자동 결정한다(Cr2O3 primitive cell은
rhombohedral RHL1, alpha<90 → Setyawan-Curtarolo 경로 G-L-B1|B-Z-G-X|Q-F-P1-Z|L-P).

Run:
    .\dft\run.ps1 dft\materials\01_cr2o3\bands.py
    .\dft\run.ps1 dft\materials\01_cr2o3\bands.py --plot-only
"""

from __future__ import annotations

import argparse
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

HERE = Path(__file__).resolve().parent
DFT_ROOT = HERE.parents[1]
if str(DFT_ROOT) not in sys.path:
    sys.path.insert(0, str(DFT_ROOT))

from qe_lab.paths import PSEUDO_DIR, _bin, pw_command, scratch_dir  # noqa: E402
from qe_lab.pseudos import pseudopotentials  # noqa: E402
from qe_lab.publish import print_links, publish_and_get_links  # noqa: E402
from run_cr2o3 import build_cr2o3, set_afm_moments  # noqa: E402

NPROCS = 6
ECUTWFC, ECUTRHO = 50.0, 400.0
NBND = 60
PATH_STRING = "GLB1,BZGX,QFP1Z,LP"
NPOINTS_PER_SEG = 30  # -> ~60-300 total k-points depending on segment count

# Mutated in main() once --u is parsed (see dos.py for the same pattern).
U = 3.5
PREFIX = "cr2o3_bands"
HUBBARD = f"HUBBARD (ortho-atomic)\nU Cr-3d {U}\nU Cr1-3d {U}\n"


def run_cmd(cmd: list[str], cwd: Path, stdout_path: Path) -> None:
    with stdout_path.open("w", encoding="utf-8") as fh:
        subprocess.run(cmd, cwd=str(cwd), stdout=fh, stderr=subprocess.STDOUT, check=True)


def run_pw(directory: Path) -> str:
    cmd = shlex.split(pw_command(NPROCS)) + ["-in", "espresso.pwi"]
    run_cmd(cmd, directory, directory / "espresso.pwo")
    return (directory / "espresso.pwo").read_text(encoding="utf-8", errors="replace")


def write_scf_or_bands(atoms, directory: Path, calculation: str, kpts_arg, scratch: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    system = {"ecutwfc": ECUTWFC, "ecutrho": ECUTRHO, "nspin": 2,
              "occupations": "smearing", "smearing": "mv", "degauss": 0.01}
    if calculation == "bands":
        system["nbnd"] = NBND
    input_data = {
        "control": {"calculation": calculation, "prefix": PREFIX,
                    "outdir": str(scratch), "pseudo_dir": str(PSEUDO_DIR),
                    "verbosity": "high", "disk_io": "medium"},
        "system": system,
        "electrons": {"conv_thr": 1e-6, "mixing_beta": 0.3},
    }
    pwi = directory / "espresso.pwi"
    kw = {}
    if isinstance(kpts_arg, np.ndarray):
        kw["kpts"] = kpts_arg
    else:
        kw["kpts"] = kpts_arg
        kw["koffset"] = (0, 0, 0)
    with pwi.open("w", encoding="utf-8") as fh:
        write_espresso_in(fh, atoms, input_data=input_data,
                          pseudopotentials=pseudopotentials(atoms.get_chemical_symbols()),
                          additional_cards=HUBBARD, **kw)
    return pwi


def run_bandsx(out: Path, scratch: Path) -> None:
    """Run QE's bands.x once per spin channel (nspin=2 -> spin_component 1 and 2).

    bands.x defaults to spin_component=1 (spin up) and silently ignores spin
    down unless asked explicitly -- easy to miss for an AFM/spin-polarized run.
    """
    for ispin, tag in [(1, "up"), (2, "dw")]:
        (out / f"bandsx_{tag}.in").write_text(
            f"&BANDS\n  prefix='{PREFIX}'\n  outdir='{scratch}'\n"
            f"  filband='{out / f'bands_{tag}.dat'}'\n"
            f"  spin_component={ispin}\n  lsym=.true.\n/\n", encoding="utf-8")
        run_cmd([str(_bin("bands.x")), "-in", str(out / f"bandsx_{tag}.in")],
                out, out / f"bandsx_{tag}.out")


def main() -> None:
    ap = argparse.ArgumentParser(description="Cr2O3 band structure via bands.x.")
    ap.add_argument("--plot-only", action="store_true",
                   help="skip QE and bands.x; replot from existing bandsx output.")
    ap.add_argument("--bandsx-only", action="store_true",
                   help="skip scf/bands pw.x (reuse cached scratch); rerun bands.x for both spins.")
    ap.add_argument("--u", type=float, default=3.5,
                    help="Hubbard U on Cr 3d [eV] (default: 3.5, the literature value).")
    args = ap.parse_args()
    global U, PREFIX, HUBBARD
    U = args.u
    is_default_u = abs(U - 3.5) < 1e-9
    PREFIX = "cr2o3_bands" if is_default_u else f"cr2o3_bands_u{U:g}"
    HUBBARD = f"HUBBARD (ortho-atomic)\nU Cr-3d {U}\nU Cr1-3d {U}\n"
    try_name = "04_bands" if is_default_u else f"08_bands_u{U:g}"

    os.environ["OMP_NUM_THREADS"] = "1"
    out = HERE / ("outputs_bands" if is_default_u else f"outputs_bands_u{U:g}")
    out.mkdir(parents=True, exist_ok=True)

    atoms = build_cr2o3(4.958, 13.594, 0.34751, 0.30536)
    set_afm_moments(atoms, 3.0)
    bp = atoms.cell.bandpath(PATH_STRING, npoints=NPOINTS_PER_SEG * (len(PATH_STRING.replace(",", "")) - 1))

    scratch = scratch_dir(PREFIX)
    if args.bandsx_only:
        print("[bandsx-only] reusing cached scf/bands scratch, rerunning bands.x for both spins ...")
        run_bandsx(out, scratch)
    elif not args.plot_only:
        print("[1/3] scf ...")
        write_scf_or_bands(atoms, out / "scf", "scf", (4, 4, 4), scratch)
        run_pw(out / "scf")

        print("[2/3] bands (along high-symmetry path) ...")
        kpts_arr = np.hstack([bp.kpts, np.ones((len(bp.kpts), 1))])
        write_scf_or_bands(atoms, out / "bands", "bands", kpts_arr, scratch)
        run_pw(out / "bands")

        print("[3/3] bands.x (reorder into continuous bands, both spins) ...")
        run_bandsx(out, scratch)

    info = make_plot(out, bp)
    print("=" * 60)
    print(f"Bands done. Report: {out}\\bands_report.html")
    print("=" * 60)

    gap_kind = "간접갭" if info and not info["same_k"] else "직접갭"
    links = publish_and_get_links(
        "Cr2O3", try_name, out,
        f"scf->bands->bands.x(up+down) (U={U:g} eV). {gap_kind}"
        + (f" ≈{info['coarse_gap']:.2f} eV" if info else "") + ". up/down 겹침=AFM 정상.",
    )
    print_links(links)


def _read_bandsx_gnu(path: Path, nbnd: int, nks: int) -> np.ndarray:
    """bands.x's filband '.gnu' file: blocks of (x, E) pairs, one band per block,
    blocks separated by a blank line, in order band-1..band-nbnd."""
    raw = np.loadtxt(path)
    # raw has nbnd*nks rows of (x, E); reshape per QE's fixed layout
    return raw[:, 1].reshape(nbnd, nks)


def make_plot(out: Path, bp) -> None:
    xcoords, special_x, labels = bp.get_linear_kpoint_axis()
    nks = len(xcoords)

    up_file = out / "bands_up.dat.gnu"
    dw_file = out / "bands_dw.dat.gnu"
    if not up_file.exists():
        # fall back to legacy single-file run (spin up only, from before the fix)
        legacy = out / "bands.dat.gnu"
        if legacy.exists():
            up_file = legacy
            dw_file = None
        else:
            raise FileNotFoundError(f"No bands .gnu output found in {out}: {list(out.glob('*.gnu'))}")
    if dw_file is not None and not dw_file.exists():
        dw_file = None

    raw_up = np.loadtxt(up_file)
    nbnd = int(len(raw_up) / nks)
    bands_up = raw_up[:, 1].reshape(nbnd, nks)

    bands_dw = None
    if dw_file is not None:
        raw_dw = np.loadtxt(dw_file)
        bands_dw = raw_dw[:, 1].reshape(nbnd, nks)

    # Fermi energy: reuse from the scf run of this same directory
    scf_pwo = (out / "scf" / "espresso.pwo").read_text(encoding="utf-8", errors="replace")
    m = re.findall(r"the Fermi energy is\s+(-?\d+\.\d+)\s+ev", scf_pwo)
    efermi = float(m[-1]) if m else 0.0

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for b in range(nbnd):
        ax.plot(xcoords, bands_up[b] - efermi, color="#b8332a", lw=0.9)
        if bands_dw is not None:
            ax.plot(xcoords, bands_dw[b] - efermi, color="#3a6ea5", lw=0.9, ls="--")
    for x in special_x:
        ax.axvline(x, color="#ccc", lw=0.7)
    ax.axhline(0.0, color="green", ls="--", lw=0.8, label="E$_F$")
    ax.set_xticks(special_x)
    ax.set_xticklabels([lbl if lbl != "G" else "Γ" for lbl in labels])
    ax.set_xlim(xcoords[0], xcoords[-1])
    ax.set_ylim(-9, 9)
    ax.set_ylabel("E - E$_F$ (eV)")
    ax.set_title(f"Cr₂O₃ (AFM, U={U} eV) — band structure")
    handles = [plt.Line2D([0], [0], color="#b8332a", label="spin up")]
    if bands_dw is not None:
        handles.append(plt.Line2D([0], [0], color="#3a6ea5", ls="--", label="spin down"))
    handles.append(plt.Line2D([0], [0], color="green", ls="--", label="E$_F$"))
    ax.legend(handles=handles, fontsize=9, loc="upper right")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / "bands.png", dpi=140)
    fig.savefig(out / "bands.svg")
    plt.close(fig)

    # direct/indirect gap check from discretized bands (coarse; DOS gap is more reliable)
    occ_max = bands_up[bands_up < efermi].max() if bands_dw is None else max(
        bands_up[bands_up < efermi].max(), bands_dw[bands_dw < efermi].max())
    unocc_min = bands_up[bands_up > efermi].min() if bands_dw is None else min(
        bands_up[bands_up > efermi].min(), bands_dw[bands_dw > efermi].min())
    coarse_gap = unocc_min - occ_max

    vbm_b, vbm_k = np.unravel_index(
        np.argmax(np.where(bands_up < efermi, bands_up, -1e9)), bands_up.shape)
    cbm_b, cbm_k = np.unravel_index(
        np.argmin(np.where(bands_up > efermi, bands_up, 1e9)), bands_up.shape)
    same_k = bool(vbm_k == cbm_k)
    vbm_x, cbm_x = float(xcoords[vbm_k]), float(xcoords[cbm_k])

    def nearest_label(x: float) -> str:
        i = int(np.argmin(np.abs(np.asarray(special_x) - x)))
        gr = "Γ" if labels[i] == "G" else labels[i]
        return gr if abs(special_x[i] - x) < 0.05 else f"~{gr}"

    vbm_lbl, cbm_lbl = nearest_label(vbm_x), nearest_label(cbm_x)

    html = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"/>
<title>Cr2O3 bands</title><style>body{{font-family:Consolas,monospace;margin:28px;
color:#111;background:#fff;line-height:1.55}}img{{max-width:100%;border:1px solid #ddd;
border-radius:8px}}.box{{border-left:4px solid #4c78a8;background:#f6f8fb;padding:12px 16px;
margin:12px 0}}</style></head><body>
<h1>Cr₂O₃ (AFM + DFT+U, U={U} eV) — 밴드구조</h1>
<div class="box">고대칭 경로 <code>{PATH_STRING}</code> (rhombohedral RHL1, ASE/spglib 자동 결정)
위에서 각 k의 에너지 준위 E<sub>n</sub>(k)를 그렸다. 실선=스핀 up, 점선=스핀 down —
<b>두 곡선이 완전히 겹치는 것은 정상</b>이다. 반강자성은 두 Cr 부격자를 맞바꾸는
대칭이 있어서, 셀 전체의 spin-up/down 밴드가 강자성처럼 갈라지지 않고 서로 겹친다
(자성 효과는 스핀 분리가 아니라 국소 모멘트·U에 따른 갭 열림으로 나타난다 — U 스캔·
DOS 참고). 이 계산에서는 VBM이 <b>{vbm_lbl}</b> 부근, CBM이 <b>{cbm_lbl}</b> 부근으로
<b>{'같은 k(직접갭)' if same_k else '서로 다른 k(간접갭)'}</b>로 나온다 (경로 위 이산
표본 기준 대략적 갭 ≈ {coarse_gap:.2f} eV — 촘촘한 8×8×8 nscf 기반 DOS 계산(같은 U의
dos.py 결과)이 더 정확하니 그쪽 갭 값을 신뢰할 것).</div>
<img src="bands.png" alt="band structure"/>
<p>워크플로우: scf → bands(K_POINTS crystal, 명시적 경로) → bands.x(재정렬, lsym=.true.).
원본: scf/espresso.pwo, bands/espresso.pwo, bands.dat*.gnu.</p>
</body></html>"""
    (out / "bands_report.html").write_text(html, encoding="utf-8")
    return {"same_k": same_k, "coarse_gap": coarse_gap}


if __name__ == "__main__":
    main()
