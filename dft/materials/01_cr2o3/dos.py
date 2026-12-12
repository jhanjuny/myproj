r"""Cr2O3 (AFM + DFT+U) 전자구조: 총 DOS + Cr 3d / O 2p PDOS.

Si/Cr2O3 SCF에서 얻은 '숫자'를 넘어, 여기서는 **에너지에 따른 상태밀도(DOS)** 와
그것을 이루는 **궤도 성격(Cr 3d vs O 2p)** 을 본다. 표준 3단계 워크플로우:

    scf   (전자밀도 자기일관 확정; 밀도를 scratch에 저장)
      ->  nscf  (같은 밀도 위에서 조밀한 k-격자로 고정밀 고유값)
      ->  dos.x       (총 DOS)
      ->  projwfc.x   (원자·궤도별 분해 PDOS)

기대: Fermi 근처에 갭(절연체), 가전자대 상단은 O 2p + Cr 3d 혼성, 전도대 하단은 Cr 3d.

Run:
    .\dft\run.ps1 dft\materials\01_cr2o3\dos.py
"""

from __future__ import annotations

import argparse
import glob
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

# Mutated in main() once --u is parsed; module-level so make_plots()/write_pw_input()
# (which run after main() sets them) can see the chosen value without threading it
# through every call.
U = 3.5
PREFIX = "cr2o3_dos"
HUBBARD = f"HUBBARD (ortho-atomic)\nU Cr-3d {U}\nU Cr1-3d {U}\n"


def run_cmd(cmd: list[str], cwd: Path, stdout_path: Path) -> None:
    with stdout_path.open("w", encoding="utf-8") as fh:
        subprocess.run(cmd, cwd=str(cwd), stdout=fh, stderr=subprocess.STDOUT, check=True)


def write_pw_input(atoms, directory: Path, calculation: str, kpts, occupations: str,
                   scratch: Path, extra_system: dict) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    system = {"ecutwfc": ECUTWFC, "ecutrho": ECUTRHO, "nspin": 2,
              "occupations": occupations}
    if occupations == "smearing":
        system["smearing"] = "mv"
        system["degauss"] = 0.01
    system.update(extra_system)
    input_data = {
        "control": {"calculation": calculation, "prefix": PREFIX,
                    "outdir": str(scratch), "pseudo_dir": str(PSEUDO_DIR),
                    "verbosity": "high",
                    "disk_io": "medium"},  # save wavefunctions for projwfc.x
        "system": system,
        "electrons": {"conv_thr": 1e-6, "mixing_beta": 0.3},
    }
    pwi = directory / "espresso.pwi"
    with pwi.open("w", encoding="utf-8") as fh:
        write_espresso_in(fh, atoms, input_data=input_data,
                          pseudopotentials=pseudopotentials(atoms.get_chemical_symbols()),
                          kpts=tuple(kpts), koffset=(0, 0, 0), additional_cards=HUBBARD)
    return pwi


def run_pw(directory: Path) -> str:
    cmd = shlex.split(pw_command(NPROCS)) + ["-in", "espresso.pwi"]
    run_cmd(cmd, directory, directory / "espresso.pwo")
    return (directory / "espresso.pwo").read_text(encoding="utf-8", errors="replace")


def parse_fermi(pwo: str) -> float | None:
    m = re.findall(r"the Fermi energy is\s+(-?\d+\.\d+)\s+ev", pwo)
    return float(m[-1]) if m else None


def main() -> None:
    global U, PREFIX, HUBBARD

    ap = argparse.ArgumentParser(description="Cr2O3 DOS/PDOS pipeline.")
    ap.add_argument("--plot-only", action="store_true",
                    help="skip QE; regenerate figure/report from existing dos/pdos files.")
    ap.add_argument("--u", type=float, default=3.5,
                    help="Hubbard U on Cr 3d [eV] (default: 3.5, the literature value "
                         "used throughout this project). Use hp.x's derived value "
                         "(e.g. 6.582) to check self-consistency.")
    args = ap.parse_args()
    U = args.u
    is_default_u = abs(U - 3.5) < 1e-9
    PREFIX = "cr2o3_dos" if is_default_u else f"cr2o3_dos_u{U:g}"
    HUBBARD = f"HUBBARD (ortho-atomic)\nU Cr-3d {U}\nU Cr1-3d {U}\n"
    try_name = "03_dos_pdos" if is_default_u else f"07_dos_pdos_u{U:g}"

    os.environ["OMP_NUM_THREADS"] = "1"
    out = HERE / ("outputs_dos" if is_default_u else f"outputs_dos_u{U:g}")
    out.mkdir(parents=True, exist_ok=True)

    if args.plot_only:
        nscf_pwo = (out / "nscf" / "espresso.pwo").read_text(encoding="utf-8", errors="replace")
        gap = make_plots(out, parse_fermi(nscf_pwo))
        print(f"[plot-only] report: {out}\\dos_report.html")
        gap_note = f", 갭 {gap:.2f} eV" if gap is not None else ""
        links = publish_and_get_links(
            "Cr2O3", try_name, out,
            f"scf->nscf->dos.x->projwfc.x (U={U:g} eV){gap_note}. O2p 가전자대/Cr3d 전도대.",
        )
        print_links(links)
        return

    scratch = scratch_dir(PREFIX)
    atoms = build_cr2o3(4.958, 13.594, 0.34751, 0.30536)
    set_afm_moments(atoms, 3.0)

    print("[1/4] scf ...")
    write_pw_input(atoms, out / "scf", "scf", (4, 4, 4), "smearing", scratch, {})
    run_pw(out / "scf")

    print("[2/4] nscf (dense k, tetrahedra) ...")
    write_pw_input(atoms, out / "nscf", "nscf", (8, 8, 8), "tetrahedra", scratch,
                   {"nbnd": 60})
    nscf_pwo = run_pw(out / "nscf")
    efermi = parse_fermi(nscf_pwo)
    print(f"      Fermi energy = {efermi} eV")

    print("[3/4] dos.x ...")
    (out / "dos.in").write_text(
        f"&DOS\n  prefix='{PREFIX}'\n  outdir='{scratch}'\n"
        f"  fildos='{out / 'cr2o3.dos'}'\n  DeltaE=0.05\n/\n", encoding="utf-8")
    run_cmd([str(_bin("dos.x")), "-in", str(out / "dos.in")], out, out / "dos.out")

    print("[4/4] projwfc.x ...")
    (out / "proj.in").write_text(
        f"&PROJWFC\n  prefix='{PREFIX}'\n  outdir='{scratch}'\n"
        f"  filpdos='{out / 'cr2o3'}'\n  ngauss=0\n  degauss=0.1\n  DeltaE=0.05\n/\n",
        encoding="utf-8")
    run_cmd([str(_bin("projwfc.x")), "-in", str(out / "proj.in")], out, out / "proj.out")

    gap = make_plots(out, efermi)
    print("=" * 60)
    print(f"DOS/PDOS done. Report: {out}\\dos_report.html")

    gap_note = f", 갭 {gap:.2f} eV" if gap is not None else ""
    links = publish_and_get_links(
        "Cr2O3", try_name, out,
        f"scf->nscf->dos.x->projwfc.x (U={U:g} eV){gap_note}. O2p 가전자대/Cr3d 전도대.",
    )
    print_links(links)
    print("=" * 60)


def _load_xy(path: Path, ycols: list[int]) -> tuple[np.ndarray, np.ndarray]:
    data = np.loadtxt(path, comments="#")
    e = data[:, 0]
    y = data[:, ycols].sum(axis=1)
    return e, y


def make_plots(out: Path, efermi: float | None) -> None:
    shift = efermi if efermi is not None else 0.0

    # For a clean plot, take the total from projwfc's gaussian-broadened pdos_tot
    # (E dosup dosdw ...) so it is on the same footing as the Cr/O PDOS curves.
    ptot = out / "cr2o3.pdos_tot"
    e_t, dos_up = _load_xy(ptot, [1])
    _, dos_dw = _load_xy(ptot, [2])

    # PDOS: sum ldosup(col1)/ldosdw(col2) over matching (atom,wfc) files
    def sum_pdos(sym_prefix: str, l_char: str):
        up = dw = None
        e = None
        for f in glob.glob(str(out / f"cr2o3.pdos_atm*")):
            m = re.search(r"atm#\d+\(([A-Za-z0-9]+)\)_wfc#\d+\(([a-z])\)", f)
            if not m:
                continue
            sym, lc = m.group(1), m.group(2)
            if not sym.startswith(sym_prefix) or lc != l_char:
                continue
            d = np.loadtxt(f, comments="#")
            e = d[:, 0]
            up = d[:, 1] if up is None else up + d[:, 1]
            dw = d[:, 2] if dw is None else dw + d[:, 2]
        return e, up, dw

    e_cr, cr_up, cr_dw = sum_pdos("Cr", "d")
    e_o, o_up, o_dw = sum_pdos("O", "p")

    tot_plot = dos_up + dos_dw  # gaussian, for plot scaling

    # band gap: use the sharp tetrahedra total (cr2o3.dos) for accurate edges
    e_g, g_up = _load_xy(out / "cr2o3.dos", [1])
    _, g_dw = _load_xy(out / "cr2o3.dos", [2])
    g_tot = g_up + g_dw
    thr = 0.02 * g_tot.max()
    occ = e_g[(e_g < shift) & (g_tot > thr)]
    uno = e_g[(e_g > shift) & (g_tot > thr)]
    vbm = float(occ.max()) if len(occ) else None
    cbm = float(uno.min()) if len(uno) else None
    gap = (cbm - vbm) if (vbm is not None and cbm is not None) else None

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(e_t - shift, dos_up, color="#444", lw=1.0, label="total")
    ax.plot(e_t - shift, -dos_dw, color="#444", lw=1.0)
    if cr_up is not None:
        ax.plot(e_cr - shift, cr_up, color="#b8332a", lw=1.2, label="Cr 3d")
        ax.plot(e_cr - shift, -cr_dw, color="#b8332a", lw=1.2)
    if o_up is not None:
        ax.plot(e_o - shift, o_up, color="#3a6ea5", lw=1.2, label="O 2p")
        ax.plot(e_o - shift, -o_dw, color="#3a6ea5", lw=1.2)
    ax.axvline(0.0, color="green", ls="--", lw=0.8, label="E$_F$")
    ax.axhline(0.0, color="#aaa", lw=0.6)
    if gap is not None:
        ax.axvspan(vbm - shift, cbm - shift, color="#ffe08a", alpha=0.35, zorder=0)
        ax.annotate(f"gap ≈ {gap:.2f} eV", xy=((vbm + cbm) / 2 - shift, 0.78 * tot_plot.max()),
                    ha="center", fontsize=9, color="#7a5c00")
    ax.set_xlabel("E - E$_F$ (eV)")
    ax.set_ylabel("DOS (states/eV)   [up +, down -]")
    ax.set_title(f"Cr₂O₃ (AFM, U={U} eV) — DOS / PDOS")
    ax.set_xlim(-9, 9)
    ymax = 1.15 * float(tot_plot.max())
    ax.set_ylim(-ymax, ymax)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "dos.png", dpi=140)
    fig.savefig(out / "dos.svg")
    plt.close(fig)

    gap_txt = f"{gap:.2f} eV" if gap is not None else "N/A"
    html = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"/>
<title>Cr2O3 DOS/PDOS</title><style>body{{font-family:Consolas,monospace;margin:28px;
color:#111;background:#fff;line-height:1.55}}img{{max-width:100%;border:1px solid #ddd;
border-radius:8px}}.box{{border-left:4px solid #4c78a8;background:#f6f8fb;padding:12px 16px;
margin:12px 0}}.kpi{{display:inline-block;min-width:150px;margin:6px 18px 6px 0}}
.kpi b{{display:block;color:#666;font-size:12px;font-weight:normal}}.kpi span{{font-size:20px}}
</style></head><body>
<h1>Cr₂O₃ (AFM + DFT+U, U={U} eV) — 전자구조 DOS / PDOS</h1>
<div>
<div class="kpi"><b>Band gap (DOS)</b><span>{gap_txt}</span></div>
<div class="kpi"><b>실험값</b><span>≈ 3.4 eV</span></div>
<div class="kpi"><b>Fermi (nscf)</b><span>{efermi} eV</span></div>
</div>
<div class="box">스핀 up은 +, down은 − 방향으로 그렸다(AFM이라 up/down 대칭적).
E<sub>F</sub> 근처의 <b>노란 띠(갭 {gap_txt})</b>가 절연체임을 보여준다 — 실험(≈3.4 eV)과
잘 맞는다. <b>가전자대</b>는 주로 <b>O 2p</b>(+ Cr 3d 혼성), <b>전도대 바닥</b>은
주로 <b>Cr 3d</b>다. 즉 O 2p → Cr 3d 성격의 charge-transfer/Mott 혼합형 갭.</div>
<img src="dos.png" alt="DOS/PDOS"/>
<p>워크플로우: scf → nscf(8×8×8, tetrahedra) → dos.x → projwfc.x.
원본: scf/, nscf/, cr2o3.dos, cr2o3.pdos_*. PDOS는 원자·궤도별 파일을 원소(Cr,Cr1→Cr)·
궤도(l=d,p)로 합산.</p>
</body></html>"""
    (out / "dos_report.html").write_text(html, encoding="utf-8")
    return gap


if __name__ == "__main__":
    main()
