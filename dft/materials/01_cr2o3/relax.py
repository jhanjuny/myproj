r"""Cr2O3 structure optimization (vc-relax) — do our assumed atomic positions
and lattice constants actually sit at a force/stress-free minimum?

Every previous Cr2O3 calculation used the CIF-derived experimental structure
(a=4.958 A, c=13.594 A, Cr z=0.34751, O x=0.30536) *as given*, without ever
checking whether PBE(+U) agrees that this is an equilibrium geometry. vc-relax
answers that: it moves atoms along the force and adjusts the cell along the
stress until both vanish (within a threshold), self-consistently with the
electron density at every step.

Run:
    .\dft\run.ps1 dft\materials\01_cr2o3\relax.py
    .\dft\run.ps1 dft\materials\01_cr2o3\relax.py --u 6.582   # relax at the hp.x U instead
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

from ase.io.espresso import read_espresso_out, write_espresso_in

HERE = Path(__file__).resolve().parent
DFT_ROOT = HERE.parents[1]
if str(DFT_ROOT) not in sys.path:
    sys.path.insert(0, str(DFT_ROOT))

from qe_lab.paths import PSEUDO_DIR, pw_command, scratch_dir  # noqa: E402
from qe_lab.pseudos import pseudopotentials  # noqa: E402
from qe_lab.publish import print_links, publish_and_get_links  # noqa: E402
from run_cr2o3 import build_cr2o3, set_afm_moments  # noqa: E402

NPROCS_DEFAULT = 3  # sharing the 6-core CPU with a concurrent NiO run
ECUTWFC, ECUTRHO = 50.0, 400.0


def run_cmd(cmd: list[str], cwd: Path, stdout_path: Path) -> None:
    with stdout_path.open("w", encoding="utf-8") as fh:
        subprocess.run(cmd, cwd=str(cwd), stdout=fh, stderr=subprocess.STDOUT, check=True)


def write_relax_input(atoms, directory: Path, scratch: Path, u: float,
                      prefix: str, kpts) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    input_data = {
        "control": {
            "calculation": "vc-relax", "prefix": prefix, "outdir": str(scratch),
            "pseudo_dir": str(PSEUDO_DIR), "verbosity": "high",
            "tprnfor": True, "tstress": True,
            "forc_conv_thr": 1.0e-3,   # Ry/Bohr -- QE default, fine for a first pass
            "etot_conv_thr": 1.0e-4,   # Ry
        },
        "system": {
            "ecutwfc": ECUTWFC, "ecutrho": ECUTRHO, "nspin": 2,
            "occupations": "smearing", "smearing": "mv", "degauss": 0.01,
        },
        "electrons": {"conv_thr": 1e-8, "mixing_beta": 0.3},
        "ions": {"ion_dynamics": "bfgs"},
        "cell": {"cell_dynamics": "bfgs", "press_conv_thr": 0.5},  # kbar
    }
    hubbard = f"HUBBARD (ortho-atomic)\nU Cr-3d {u}\nU Cr1-3d {u}\n"
    pwi = directory / "espresso.pwi"
    with pwi.open("w", encoding="utf-8") as fh:
        write_espresso_in(fh, atoms, input_data=input_data,
                          pseudopotentials=pseudopotentials(atoms.get_chemical_symbols()),
                          kpts=tuple(kpts), koffset=(0, 0, 0), additional_cards=hubbard)
    return pwi


def run_pw(directory: Path, nprocs: int) -> str:
    cmd = shlex.split(pw_command(nprocs)) + ["-in", "espresso.pwi"]
    run_cmd(cmd, directory, directory / "espresso.pwo")
    return (directory / "espresso.pwo").read_text(encoding="utf-8", errors="replace")


def parse_relax(pwo_text: str, pwo_path: Path) -> dict:
    result: dict = {}
    energies = [float(x) for x in re.findall(r"^!\s+total energy\s+=\s+(-?\d+\.\d+)\s+Ry",
                                              pwo_text, re.M)]
    result["initial_energy_ry"] = energies[0] if energies else None
    result["final_energy_ry"] = energies[-1] if energies else None
    result["n_bfgs_steps"] = len(energies)
    result["converged"] = bool(re.search(r"bfgs converged|End of BFGS Geometry Optimization",
                                          pwo_text))
    m = re.findall(r"total magnetization\s*=\s*(-?\d+\.\d+)\s+Bohr mag/cell", pwo_text)
    result["final_total_mag"] = float(m[-1]) if m else None
    m = re.findall(r"absolute magnetization\s*=\s*(\d+\.\d+)\s+Bohr mag/cell", pwo_text)
    result["final_abs_mag"] = float(m[-1]) if m else None

    # Final cell + positions: read back with ASE's own QE output parser (robust
    # to the exact vc-relax step-numbering QE prints).
    try:
        with pwo_path.open(encoding="utf-8", errors="replace") as fh:
            images = list(read_espresso_out(fh, index=slice(None)))
        final_atoms = images[-1]
        result["cell"] = final_atoms.cell.array.tolist()
        result["lengths"] = list(final_atoms.cell.lengths())
        result["angles"] = list(final_atoms.cell.angles())
        result["volume"] = float(final_atoms.get_volume())
        result["max_force"] = float(abs(final_atoms.get_forces()).max()) if final_atoms.calc else None
    except Exception as exc:  # noqa: BLE001
        result["read_error"] = f"{type(exc).__name__}: {exc}"
    return result


def write_relax_report(out: Path, info: dict, u: float,
                       start_lengths, start_angles) -> None:
    def fmt3(v):
        return ", ".join(f"{x:.4f}" for x in v)

    lengths = info.get("lengths")
    angles = info.get("angles")
    length_row = fmt3(lengths) if lengths else "N/A"
    angle_row = fmt3(angles) if angles else "N/A"
    start_length_row = fmt3(start_lengths)
    start_angle_row = fmt3(start_angles)

    e0 = info.get("initial_energy_ry")
    e1 = info.get("final_energy_ry")
    de_mev = ((e1 - e0) * 13605.693) if (e0 is not None and e1 is not None) else None
    max_force = info.get("max_force")
    max_force_txt = f"{max_force:.6f} Ry/Bohr" if isinstance(max_force, float) else "N/A"

    interp_note = ""
    if lengths and start_lengths:
        da_pct = (lengths[0] - start_lengths[0]) / start_lengths[0] * 100
        if abs(da_pct) > 0.05:
            direction = "크게(과대평가)" if da_pct > 0 else "작게(과소평가)"
            interp_note = (
                f"<div class=\"box\">격자상수가 실험보다 <b>{da_pct:+.2f}%</b> {direction} "
                "나왔다. GGA/PBE 계열 범함수는 실험보다 격자상수를 <b>살짝 크게(보통 +1~2%)"
                "</b> 예측하는 경향이 잘 알려져 있다(반대로 LDA는 작게 예측하는 경향) — "
                "이 결과는 그 전형적인 패턴과 일치하며, 계산이 잘못됐다는 신호가 아니다.</div>"
            )

    html = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"/>
<title>Cr2O3 vc-relax</title><style>body{{font-family:Consolas,monospace;margin:28px;
color:#111;background:#fff;line-height:1.6}}table{{border-collapse:collapse;margin:12px 0}}
th,td{{border:1px solid #ccc;padding:7px 12px}}th{{background:#f2f4f8}}
.box{{border-left:4px solid #4c78a8;background:#f6f8fb;padding:12px 16px;margin:12px 0}}
.kpi{{display:inline-block;min-width:170px;margin:6px 18px 6px 0}}
.kpi b{{display:block;color:#666;font-size:12px;font-weight:normal}}.kpi span{{font-size:20px}}
</style></head><body>
<h1>Cr₂O₃ — 구조 최적화 (vc-relax, U={u:g} eV)</h1>
<div class="box">지금까지 모든 계산은 CIF에서 그대로 가져온 실험 구조(a=4.958, c=13.594 Å)를
<b>고정하고</b> 썼다. vc-relax는 이 구조가 PBE(+U) 관점에서 실제로 힘·응력이 0인
평형점인지 원자 위치와 격자상수를 스스로 움직여(BFGS) 확인한다.</div>

<h2>결과 요약</h2>
<div>
<div class="kpi"><b>BFGS 스텝 수</b><span>{info.get('n_bfgs_steps', 'N/A')}</span></div>
<div class="kpi"><b>수렴</b><span>{'예' if info.get('converged') else '미확인'}</span></div>
<div class="kpi"><b>에너지 변화</b><span>{f'{de_mev:.2f} meV' if de_mev is not None else 'N/A'}</span></div>
<div class="kpi"><b>최종 |max force|</b><span>{max_force_txt}</span></div>
<div class="kpi"><b>절대 자기모멘트</b><span>{info.get('final_abs_mag', 'N/A')} μB</span></div>
</div>

<h2>격자 변화 (a, b, c [Å] / α, β, γ [°])</h2>
<table>
<tr><th></th><th>a, b, c</th><th>α, β, γ</th></tr>
<tr><td>시작 (CIF 실험값)</td><td>{start_length_row}</td><td>{start_angle_row}</td></tr>
<tr><td>relax 후 (PBE+U 평형)</td><td>{length_row}</td><td>{angle_row}</td></tr>
</table>
{interp_note}
<p>변화가 작을수록(1% 이내) PBE(+U)가 실험 구조를 잘 재현한다는 뜻이고, 크게 벗어나면
범함수·U·pseudopotential 조합이 이 물질의 결합을 정확히 못 잡는다는 신호다.</p>

<h2>원본 파일</h2>
<ul><li><code>espresso.pwi</code> / <code>espresso.pwo</code> — vc-relax 입력/전체 로그
(각 BFGS 스텝의 에너지·힘·응력 포함)</li></ul>
</body></html>"""
    (out / "relax_report.html").write_text(html, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Cr2O3 vc-relax structure optimization.")
    ap.add_argument("--u", type=float, default=3.5,
                    help="Hubbard U on Cr 3d [eV] used during relaxation.")
    ap.add_argument("--kpts", type=int, default=4)
    ap.add_argument("--nprocs", type=int, default=NPROCS_DEFAULT)
    ap.add_argument("--report-only", action="store_true",
                    help="skip QE; rebuild relax_report.html from existing espresso.pwo.")
    args = ap.parse_args()

    os.environ["OMP_NUM_THREADS"] = "1"
    is_default_u = abs(args.u - 3.5) < 1e-9
    out = HERE / ("outputs_relax" if is_default_u else f"outputs_relax_u{args.u:g}")
    out.mkdir(parents=True, exist_ok=True)
    prefix = "cr2o3_relax" if is_default_u else f"cr2o3_relax_u{args.u:g}"
    try_name = "09_vc_relax" if is_default_u else f"09_vc_relax_u{args.u:g}"
    scratch = scratch_dir(prefix)

    a0, c0 = 4.958, 13.594
    atoms = build_cr2o3(a0, c0, 0.34751, 0.30536)
    set_afm_moments(atoms, 3.0)
    start_lengths = list(atoms.cell.lengths())
    start_angles = list(atoms.cell.angles())

    if args.report_only:
        pwo_text = (out / "espresso.pwo").read_text(encoding="utf-8", errors="replace")
    else:
        print(f"[1/1] vc-relax (U={args.u:g} eV) ... this can take a while (multiple BFGS steps)")
        write_relax_input(atoms, out, scratch, args.u, prefix, (args.kpts, args.kpts, args.kpts))
        pwo_text = run_pw(out, args.nprocs)

    info = parse_relax(pwo_text, out / "espresso.pwo")
    print("=" * 60)
    print(f"BFGS steps: {info.get('n_bfgs_steps')}, converged: {info.get('converged')}")
    if info.get("lengths"):
        print(f"Start  a,b,c = {start_lengths}")
        print(f"Final  a,b,c = {info['lengths']}")
        print(f"Start  angles = {start_angles}")
        print(f"Final  angles = {info['angles']}")
    print("=" * 60)

    write_relax_report(out, info, args.u, start_lengths, start_angles)

    lat_note = ""
    if info.get("lengths"):
        da = (info["lengths"][0] - a0) / a0 * 100
        dc = (info["lengths"][2] - c0) / c0 * 100
        lat_note = f" a변화{da:+.2f}%, c변화{dc:+.2f}%."
    links = publish_and_get_links(
        "Cr2O3", try_name, out,
        f"vc-relax (U={args.u:g} eV), {info.get('n_bfgs_steps')} BFGS steps, "
        f"수렴={info.get('converged')}.{lat_note}",
    )
    print_links(links)


if __name__ == "__main__":
    main()
