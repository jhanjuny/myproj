r"""CrO AFM3* (altermagnetic) — 밴드구조. 알터마그네티즘의 결정적 증거: 자화 없는 스핀 분리.

Cr2O3(진짜 반강자성)에서는 spin-up/down 밴드가 **완전히 겹치는 것이 정상**이었다 —
두 Cr 부격자를 맞바꾸는 대칭(반전 또는 평행이동 + 시간역전)이 있어서다. **CrO AFM3*는
다르다**: 스핀 부격자가 반전이 아니라 회전으로 연결된 알터마그네틱 위상이라, 이
대칭이 성립하지 않는다 — 그래서 밴드구조에서 spin-up/down 곡선이 (강자성처럼)
갈라져 보여야 한다. 이게 바로 PPT가 보고한 "~1.5 eV 스핀 분리"의 정체이며, 알터마그네틱
여부를 실제로 확인하는 방법이다.

워크플로우는 Cr2O3의 bands.py와 동일 (scf -> bands -> bands.x, spin_component 1/2
둘 다 실행 -- nspin=2에서 bands.x 기본값이 spin_component=1(up)만 처리하는 QE의
함정을 Cr2O3에서 이미 겪었다).

Run:
    .\dft\run.ps1 dft\materials\03_cro\bands.py
    .\dft\run.ps1 dft\materials\03_cro\bands.py --plot-only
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
from run_cro import build_cro, set_afm3_moments  # noqa: E402

NPROCS = 6
ECUTWFC, ECUTRHO = 50.0, 400.0
NBND = 70  # natural SCF default was 48 -> headroom for empty conduction bands
PATH_STRING = "GXMGZRAZ,XR,MA"  # simple tetragonal (TET), ASE/spglib 자동 결정
NPOINTS_PER_SEG = 30

U = 3.5
PREFIX = "cro_bands"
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
    """bands.x once per spin channel -- QE defaults to spin_component=1 (up) only."""
    for ispin, tag in [(1, "up"), (2, "dw")]:
        (out / f"bandsx_{tag}.in").write_text(
            f"&BANDS\n  prefix='{PREFIX}'\n  outdir='{scratch}'\n"
            f"  filband='{out / f'bands_{tag}.dat'}'\n"
            f"  spin_component={ispin}\n  lsym=.true.\n/\n", encoding="utf-8")
        run_cmd([str(_bin("bands.x")), "-in", str(out / f"bandsx_{tag}.in")],
                out, out / f"bandsx_{tag}.out")


def main() -> None:
    ap = argparse.ArgumentParser(description="CrO AFM3* band structure via bands.x.")
    ap.add_argument("--plot-only", action="store_true",
                   help="skip QE and bands.x; replot from existing bandsx output.")
    ap.add_argument("--bandsx-only", action="store_true",
                   help="skip scf/bands pw.x (reuse cached scratch); rerun bands.x for both spins.")
    ap.add_argument("--u", type=float, default=3.5, help="Hubbard U on Cr 3d [eV].")
    args = ap.parse_args()
    global U, PREFIX, HUBBARD
    U = args.u
    is_default_u = abs(U - 3.5) < 1e-9
    PREFIX = "cro_bands" if is_default_u else f"cro_bands_u{U:g}"
    HUBBARD = f"HUBBARD (ortho-atomic)\nU Cr-3d {U}\nU Cr1-3d {U}\n"
    try_name = "02_bands" if is_default_u else f"02_bands_u{U:g}"

    os.environ["OMP_NUM_THREADS"] = "1"
    out = HERE / ("outputs_bands" if is_default_u else f"outputs_bands_u{U:g}")
    out.mkdir(parents=True, exist_ok=True)

    atoms = build_cro()
    set_afm3_moments(atoms, 3.0)
    bp = atoms.cell.bandpath(PATH_STRING, npoints=NPOINTS_PER_SEG * (len(PATH_STRING.replace(",", "")) - 1))

    scratch = scratch_dir(PREFIX)
    if args.bandsx_only:
        print("[bandsx-only] reusing cached scf/bands scratch, rerunning bands.x for both spins ...")
        run_bandsx(out, scratch)
    elif not args.plot_only:
        print("[1/3] scf ...")
        write_scf_or_bands(atoms, out / "scf", "scf", (6, 6, 2), scratch)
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
    if info:
        print(f"Max |E_up - E_dn| at same k (near E_F window): {info['max_split']:.3f} eV")
    print("=" * 60)

    split_note = f", 최대 스핀분리(±3eV 창)≈{info['max_split']:.2f} eV" if info else ""
    links = publish_and_get_links(
        "CrO", try_name, out,
        f"scf->bands->bands.x(up+down) (U={U:g} eV, AFM3*){split_note}. "
        f"up/down 밴드가 갈라지면 알터마그네틱 증거.",
    )
    print_links(links)


def make_plot(out: Path, bp):
    xcoords, special_x, labels = bp.get_linear_kpoint_axis()
    nks = len(xcoords)

    up_file = out / "bands_up.dat.gnu"
    dw_file = out / "bands_dw.dat.gnu"
    if not up_file.exists():
        raise FileNotFoundError(f"No bands .gnu output found in {out}: {list(out.glob('*.gnu'))}")

    raw_up = np.loadtxt(up_file)
    nbnd = int(len(raw_up) / nks)
    bands_up = raw_up[:, 1].reshape(nbnd, nks)

    bands_dw = None
    if dw_file.exists():
        raw_dw = np.loadtxt(dw_file)
        bands_dw = raw_dw[:, 1].reshape(nbnd, nks)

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
    ax.set_ylim(-6, 6)
    ax.set_ylabel("E - E$_F$ (eV)")
    ax.set_title(f"CrO AFM3* (altermagnetic, U={U} eV) — band structure")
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

    max_split = None
    if bands_dw is not None:
        window = (bands_up - efermi > -3) & (bands_up - efermi < 3)
        diff = np.abs(bands_up - bands_dw)
        max_split = float(diff[window].max()) if window.any() else float(diff.max())

    html = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"/>
<title>CrO AFM3* bands</title><style>body{{font-family:Consolas,monospace;margin:28px;
color:#111;background:#fff;line-height:1.55}}img{{max-width:100%;border:1px solid #ddd;
border-radius:8px}}.box{{border-left:4px solid #4c78a8;background:#f6f8fb;padding:12px 16px;
margin:12px 0}}.good{{border-left-color:#1f7a4d;background:#edf9f2}}</style></head><body>
<h1>CrO AFM3* (altermagnetic, U={U} eV) — 밴드구조</h1>
<div class="box good">고대칭 경로 <code>{PATH_STRING}</code> (simple tetragonal, ASE/spglib
자동 결정) 위에서 각 k의 에너지 준위 E<sub>n</sub>(k)를 그렸다. 실선=스핀 up, 점선=스핀 down.
<b>Cr₂O₃(진짜 반강자성)에서는 이 두 곡선이 완전히 겹치는 게 정상이었다</b> — 두 Cr
부격자를 맞바꾸는 대칭(반전+시간역전) 때문. <b>CrO AFM3*는 알터마그네틱이라 그 대칭이
없다</b> — 그래서 up/down 곡선이 갈라져 보이면(자화는 0인 채로) 그게 바로 알터마그네티즘의
실제 증거다. 이 계산에서 ±3 eV 창 안 최대 스핀 분리
≈ <b>{max_split:.3f} eV</b> (PPT 보고값 ~1.5 eV와 비교).</div>
<img src="bands.png" alt="band structure"/>
<p>워크플로우: scf → bands(K_POINTS crystal, 명시적 경로) → bands.x(재정렬, lsym=.true.,
spin_component 1/2 둘 다). 원본: scf/espresso.pwo, bands/espresso.pwo, bands_*.dat.gnu.</p>
</body></html>"""
    (out / "bands_report.html").write_text(html, encoding="utf-8")
    return {"max_split": max_split} if max_split is not None else None


if __name__ == "__main__":
    main()
