r"""Cr2O3 -- compute the Hubbard U on Cr 3d via linear-response (hp.x),
instead of borrowing a literature value.

Up to now every DFT+U run used U=3.5 eV taken from the literature. hp.x
computes U *from the calculation itself*: it perturbs the occupation of the
Hubbard-active orbital (Cr 3d) very slightly and measures how the system's
own self-consistent response (chi) differs from the "bare" non-interacting
response (chi0). U is essentially chi0^-1 - chi^-1 -- see study.html chapter
13 and CONCEPTS.md SS10 for the physical picture.

Workflow:
    scf (U~0, i.e. plain PBE, but with the HUBBARD card present so
         lda_plus_u stays active -- hp.x requires this)
    -> hp.x (linear-response over a q-point mesh)

Run:
    .\dft\run.ps1 dft\materials\01_cr2o3\hp_u.py --dry-run   # just count perturbations
    .\dft\run.ps1 dft\materials\01_cr2o3\hp_u.py             # full calculation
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

from ase.io.espresso import write_espresso_in

HERE = Path(__file__).resolve().parent
DFT_ROOT = HERE.parents[1]
if str(DFT_ROOT) not in sys.path:
    sys.path.insert(0, str(DFT_ROOT))

from qe_lab.paths import PSEUDO_DIR, _bin, pw_command, scratch_dir  # noqa: E402
from qe_lab.pseudos import pseudopotentials  # noqa: E402
from qe_lab.publish import print_links, publish_and_get_links  # noqa: E402
from run_cr2o3 import build_cr2o3, set_afm_moments  # noqa: E402


def hubbard_first(atoms):
    """hp.x requires all Hubbard-active atoms to come first in ATOMIC_POSITIONS.
    Reorder (stable) so Cr/Cr1 precede O; ASE's fancy indexing carries magmoms
    and every other per-atom array along with it."""
    order = sorted(range(len(atoms)), key=lambda i: 0 if atoms[i].symbol.startswith("Cr") else 1)
    return atoms[order]

PREFIX = "cr2o3_hp"
NPROCS = 6
ECUTWFC, ECUTRHO = 50.0, 400.0
U_SEED = 1.0e-8  # ~0 but nonzero: keeps lda_plus_u active (hp.x requires it) while
                 # remaining numerically indistinguishable from plain PBE.


def run_cmd(cmd: list[str], cwd: Path, stdout_path: Path) -> None:
    with stdout_path.open("w", encoding="utf-8") as fh:
        subprocess.run(cmd, cwd=str(cwd), stdout=fh, stderr=subprocess.STDOUT, check=True)


def write_scf_u0(atoms, directory: Path, scratch: Path, kpts) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    input_data = {
        "control": {"calculation": "scf", "prefix": PREFIX, "outdir": str(scratch),
                    "pseudo_dir": str(PSEUDO_DIR), "verbosity": "high", "disk_io": "medium"},
        "system": {"ecutwfc": ECUTWFC, "ecutrho": ECUTRHO, "nspin": 2,
                   "occupations": "smearing", "smearing": "mv", "degauss": 0.01},
        # hp.x's linear response is sensitive to the reference density -> tighter than usual
        "electrons": {"conv_thr": 1e-10, "mixing_beta": 0.3},
    }
    hubbard = f"HUBBARD (ortho-atomic)\nU Cr-3d {U_SEED}\nU Cr1-3d {U_SEED}\n"
    pwi = directory / "espresso.pwi"
    with pwi.open("w", encoding="utf-8") as fh:
        write_espresso_in(fh, atoms, input_data=input_data,
                          pseudopotentials=pseudopotentials(atoms.get_chemical_symbols()),
                          kpts=tuple(kpts), koffset=(0, 0, 0), additional_cards=hubbard)
    return pwi


def run_pw(directory: Path) -> None:
    cmd = shlex.split(pw_command(NPROCS)) + ["-in", "espresso.pwi"]
    run_cmd(cmd, directory, directory / "espresso.pwo")


def write_hp_input(directory: Path, scratch: Path, nq, dry_run: bool) -> Path:
    hp_in = directory / "hp.in"
    hp_in.write_text(
        "&INPUTHP\n"
        f"  prefix = '{PREFIX}'\n"
        f"  outdir = '{scratch}'\n"
        "  iverbosity = 2\n"
        f"  nq1 = {nq[0]}\n"
        f"  nq2 = {nq[1]}\n"
        f"  nq3 = {nq[2]}\n"
        "  conv_thr_chi = 1.0d-5\n"
        # Cr2O3 is a magnetic INSULATOR (even at U~0 the Fermi-level DOS is ~0),
        # so the default metallic q=0 Fermi-shift correction diverges. hp.x's own
        # error message names this exact fix.
        "  no_metq0 = .true.\n"
        f"  determine_num_pert_only = {'.true.' if dry_run else '.false.'}\n"
        "/\n",
        encoding="utf-8",
    )
    return hp_in


def run_hp(directory: Path, nprocs: int = NPROCS) -> str:
    cmd = shlex.split(pw_command(nprocs, binary="hp.x")) + ["-in", "hp.in"]
    run_cmd(cmd, directory, directory / "hp.out")
    return (directory / "hp.out").read_text(encoding="utf-8", errors="replace")


def parse_hubbard_parameters_dat(directory: Path) -> dict[str, float]:
    """Read <prefix>.Hubbard_parameters.dat -- the actual final result, NOT hp.out
    (hp.out only echoes the *input* U used for the reference calculation).
    Table columns: site  type  label  spin  new_type  new_label  manifold  U(eV).
    Averages by new_label (symmetry-equivalent atoms should already agree)."""
    dat = directory / f"{PREFIX}.Hubbard_parameters.dat"
    if not dat.exists():
        return {}
    text = dat.read_text(encoding="utf-8", errors="replace")
    values: dict[str, list[float]] = {}
    for m in re.finditer(
        r"^\s*\d+\s+\d+\s+(\S+)\s+-?\d+\s+\d+\s+(\S+)\s+\S+\s+(-?\d+\.\d+)\s*$",
        text, re.M,
    ):
        _label, new_label, u_val = m.groups()
        values.setdefault(new_label, []).append(float(u_val))
    return {label: sum(vs) / len(vs) for label, vs in values.items()}


def update_convergence_log(out: Path, nq: tuple[int, int, int], u_values: dict[str, float]) -> dict:
    """Append this run's result to a persistent q-mesh convergence log, keyed by
    'NxNxN', so the report always shows every q-mesh tried so far -- not just
    the most recent one -- regardless of the order runs happen in."""
    log_path = out / "u_convergence.json"
    log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else {}
    key = f"{nq[0]}x{nq[1]}x{nq[2]}"
    log[key] = u_values
    log_path.write_text(json.dumps(log, indent=2, sort_keys=True), encoding="utf-8")
    return log


def _nq_sort_key(key: str) -> int:
    a, b, c = (int(x) for x in key.split("x"))
    return a * b * c


def write_hp_report(out: Path, u_values: dict[str, float], q_note: str,
                    convergence_log: dict | None = None) -> None:
    rows = "".join(
        f"<tr><td>{label} 3d</td><td>{val:.4f} eV</td></tr>" for label, val in u_values.items()
    )

    conv_rows = ""
    conv_section = ""
    if convergence_log:
        ordered_keys = sorted(convergence_log.keys(), key=_nq_sort_key)
        for key in ordered_keys:
            vals = convergence_log[key]
            val_str = ", ".join(f"{label}={v:.4f} eV" for label, v in vals.items())
            conv_rows += f"<tr><td>{key}</td><td>{val_str}</td></tr>"
        n_meshes = len(ordered_keys)
        trend_note = (
            "<p>q-mesh가 하나뿐이라 아직 수렴 추세를 판단할 수 없다. 최소 2개 이상의 "
            "q-mesh(예: 1×1×1과 2×2×2)를 비교해야 U가 수렴하는 방향을 알 수 있다.</p>"
            if n_meshes < 2 else
            "<p>q-mesh가 조밀해질수록 장거리 screening이 더 잘 반영되어 U가 "
            "수렴 방향으로 움직인다 — 아래 표에서 그 추세를 확인.</p>"
        )
        conv_section = f"""<h2>q-mesh 수렴 비교 (신뢰도 확인)</h2>
{trend_note}
<table><tr><th>q-mesh</th><th>U</th></tr>{conv_rows}</table>"""

    overestimate_note = (
        "<div class=\"box warn\">경로 위 단일 q(Γ)만 썼기 때문에 <b>장거리 screening을 놓쳐 "
        "U를 과대평가하는 경향</b>이 있다 — 이 값은 정밀 최종값이 아니라 "
        "\"찍은 값이 아닌 첫 이론적 추정치\"로 봐야 한다. 더 정확히 하려면 nq=2,2,2 이상의 "
        "조밀한 q-mesh가 필요하다(계산 비용이 커짐).</div>"
        if q_note.startswith("Gamma") else
        "<div class=\"box good\">Γ-only보다 조밀한 q-mesh라 장거리 screening을 더 잘 반영한다 — "
        "아래 수렴 비교표에서 Γ-only 대비 얼마나 달라졌는지 확인할 수 있다.</div>"
    )

    html_doc = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"/>
<title>Cr2O3 hp.x Hubbard U</title>
<style>body{{font-family:Consolas,monospace;margin:28px;color:#111;background:#fff;line-height:1.6}}
table{{border-collapse:collapse;margin:12px 0}}th,td{{border:1px solid #ccc;padding:7px 12px}}
th{{background:#f2f4f8}}.box{{border-left:4px solid #4c78a8;background:#f6f8fb;padding:12px 16px;
margin:12px 0}}.box.warn{{border-left-color:#b5651d;background:#fdf3e9}}
.box.good{{border-left-color:#1f7a4d;background:#edf9f2}}
.kpi{{display:inline-block;min-width:160px;margin:6px 18px 6px 0}}
.kpi b{{display:block;color:#666;font-size:12px;font-weight:normal}}.kpi span{{font-size:22px}}
</style></head><body>
<h1>Cr₂O₃ — Hubbard U via linear-response (hp.x)</h1>
<div class="box">지금까지 모든 계산에 쓴 <code>U=3.5 eV</code>는 문헌값을 <b>가져온 것</b>이었다.
hp.x는 U=0(순수 PBE) 기준 상태에서 Cr 3d 궤도의 점유수를 살짝 흔들어(perturbation),
전자들이 서로 가리며 반응하는 정도(χ, self-consistent)와 안 가리는 맨눈 반응(χ0, bare)의
차이로 U = χ0⁻¹ − χ⁻¹ 를 <b>이론적으로 역산</b>한다. (배경: study_Cr2O3.html 13장)</div>

<h2>가장 최근 결과 ({q_note})</h2>
<div>
{''.join(f'<div class="kpi"><b>{label} 3d</b><span>{val:.3f} eV</span></div>' for label, val in u_values.items())}
<div class="kpi"><b>문헌값(지금까지 사용)</b><span>3.5 eV</span></div>
</div>
{overestimate_note}

{conv_section}

<h2>Hubbard U 요약표 (최신)</h2>
<table><tr><th>Manifold</th><th>U (linear-response)</th></tr>{rows}</table>

<h2>참고: U 스캔과의 비교</h2>
<p>U-scan(문헌값 격자탐색)에서는 U=0→3.59eV까지 갭이 1.61→3.59 eV로 커졌다(<code>02_u_scan</code>).
hp.x가 도출한 U를 그 스캔의 x축에 대입해보면, 실험 밴드갭(≈3.4 eV)과 이 이론적 U가
얼마나 가까운 조합을 주는지 가늠할 수 있다.</p>

<h2>원본 파일</h2>
<ul>
<li><code>scf/</code> — U~0 참조 SCF (lda_plus_u는 켜져 있으나 U≈0)</li>
<li><code>hp.in</code> / <code>hp.out</code> — hp.x 입력/전체 로그 (가장 최근 q-mesh)</li>
<li><code>cr2o3_hp.Hubbard_parameters.dat</code> — χ0/χ 행렬과 최종 U (가장 최근 q-mesh, 원본 수치)</li>
<li><code>u_convergence.json</code> — 지금까지 시도한 모든 q-mesh의 U 값 누적 기록</li>
</ul>
</body></html>"""
    (out / "hp_report.html").write_text(html_doc, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Cr2O3 Hubbard U via hp.x linear-response.")
    ap.add_argument("--dry-run", action="store_true",
                    help="only count required perturbations/q-points, no real calculation.")
    ap.add_argument("--nq", type=int, nargs=3, default=[1, 1, 1],
                    help="q-point mesh for the linear response (default: Gamma only).")
    ap.add_argument("--skip-scf", action="store_true",
                    help="reuse an already-converged U~0 scf in scratch.")
    ap.add_argument("--report-only", action="store_true",
                    help="skip QE entirely; rebuild hp_report.html from existing "
                         "Hubbard_parameters.dat and republish.")
    ap.add_argument("--nprocs", type=int, default=NPROCS)
    args = ap.parse_args()

    os.environ["OMP_NUM_THREADS"] = "1"
    out = HERE / "outputs_hp"
    out.mkdir(parents=True, exist_ok=True)
    scratch = scratch_dir(PREFIX)

    if args.report_only:
        u_values = parse_hubbard_parameters_dat(out)
        q_note = "Gamma-only (nq=1,1,1)" if tuple(args.nq) == (1, 1, 1) else f"nq={tuple(args.nq)}"
        conv_log = update_convergence_log(out, tuple(args.nq), u_values)
        write_hp_report(out, u_values, q_note, conv_log)
        links = publish_and_get_links(
            "Cr2O3", "05_hp_u", out,
            f"hp.x linear-response U ({q_note}). 결과: "
            + ", ".join(f"U({k} 3d)={v:.3f}eV" for k, v in u_values.items())
            + " (문헌값 3.5eV 대비 비교; Gamma-only는 과대평가 경향).",
        )
        print_links(links)
        return

    atoms = build_cr2o3(4.958, 13.594, 0.34751, 0.30536)
    set_afm_moments(atoms, 3.0)
    atoms = hubbard_first(atoms)  # hp.x requires Hubbard atoms listed first

    if not args.skip_scf and not args.dry_run:
        print("[1/2] scf (U~0, plain PBE reference) ...")
        write_scf_u0(atoms, out / "scf", scratch, (4, 4, 4))
        run_pw(out / "scf")
    elif args.dry_run and not (scratch / f"{PREFIX}.save").exists() and not (out / "scf").exists():
        print("[1/2] scf (U~0, plain PBE reference) -- needed even for a dry run ...")
        write_scf_u0(atoms, out / "scf", scratch, (4, 4, 4))
        run_pw(out / "scf")

    print(f"[2/2] hp.x (dry_run={args.dry_run}, nq={args.nq}) ...")
    write_hp_input(out, scratch, args.nq, args.dry_run)
    hp_text = run_hp(out, args.nprocs)

    if args.dry_run:
        print("=" * 60)
        print("DRY RUN output (tail):")
        print("\n".join(hp_text.splitlines()[-40:]))
        print("=" * 60)
        return

    u_values = parse_hubbard_parameters_dat(out)
    q_note = "Gamma-only (nq=1,1,1)" if tuple(args.nq) == (1, 1, 1) else f"nq={tuple(args.nq)}"
    print("=" * 60)
    print(f"Hubbard U via linear-response ({q_note}):")
    for label, val in u_values.items():
        print(f"  U({label} 3d) = {val:.4f} eV")
    print("(literature value used so far: 3.5 eV)")
    if tuple(args.nq) == (1, 1, 1):
        print("Note: Gamma-only q-mesh tends to OVERESTIMATE U vs a denser mesh")
        print("      (missing long-range screening) -- treat as a first estimate.")
    print("=" * 60)

    conv_log = update_convergence_log(out, tuple(args.nq), u_values)
    write_hp_report(out, u_values, q_note, conv_log)

    links = publish_and_get_links(
        "Cr2O3", "05_hp_u", out,
        f"hp.x linear-response U ({q_note}). 결과: "
        + ", ".join(f"U({k} 3d)={v:.3f}eV" for k, v in u_values.items())
        + " (문헌값 3.5eV 대비 비교; q-mesh 수렴은 u_convergence.json 참고).",
    )
    print_links(links)


if __name__ == "__main__":
    main()
