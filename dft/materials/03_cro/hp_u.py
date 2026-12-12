r"""CrO AFM3* -- compute the Hubbard U on Cr 3d via linear-response (hp.x),
instead of borrowing the professor's literature value.

Motivation (see study_CrO.html 12장/19.5절): plugging the PPT's own "U=3.5 eV"
into QE's ortho-atomic Hubbard projector gave |m|=3.965 uB/Cr, 37% above the
PPT's reported 2.899 uB/Cr, even though the spin arrangement itself (net mag=0)
was verified correct. The likely cause is that "U=3.5 eV" is not a portable
number -- different codes define the Hubbard projector manifold differently.
hp.x sidesteps this: it computes U *from this exact QE setup* via
linear-response (U = chi0^-1 - chi^-1), instead of borrowing a number computed
under someone else's projector convention.

Workflow:
    scf (U~0, i.e. plain PBE, but with the HUBBARD card present so
         lda_plus_u stays active -- hp.x requires this)
    -> hp.x (linear-response over a q-point mesh)

Run:
    .\dft\run.ps1 dft\materials\03_cro\hp_u.py --dry-run   # just count perturbations
    .\dft\run.ps1 dft\materials\03_cro\hp_u.py             # full calculation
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
from run_cro import build_cro, set_afm3_moments  # noqa: E402


def hubbard_first(atoms):
    """hp.x requires all Hubbard-active atoms to come first in ATOMIC_POSITIONS."""
    order = sorted(range(len(atoms)), key=lambda i: 0 if atoms[i].symbol.startswith("Cr") else 1)
    return atoms[order]

PREFIX = "cro_hp"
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
        # CrO AFM3* is an insulator (gap=1.13 eV even at nominal U=3.5, and
        # remains gapped near U~0 too) -- same Fermi-shift divergence issue as
        # Cr2O3, same fix.
        "  no_metq0 = .true.\n"
        # nq=2,2,2 introduces off-Gamma k+q points where Davidson diagonalization
        # failed to converge at the default ethr_nscf=1e-11 ("too many bands are
        # not converged") -- loosen it. Gamma-only didn't need this.
        "  ethr_nscf = 1.0d-9\n"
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
    """Read <prefix>.Hubbard_parameters.dat -- the actual final result, NOT hp.out."""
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
            "<p>q-mesh가 하나뿐이라 아직 수렴 추세를 판단할 수 없다.</p>"
            if n_meshes < 2 else
            "<p>q-mesh가 조밀해질수록 장거리 screening이 더 잘 반영되어 U가 "
            "수렴 방향으로 움직인다 — 아래 표에서 그 추세를 확인.</p>"
        )
        conv_section = f"""<h2>q-mesh 수렴 비교 (신뢰도 확인)</h2>
{trend_note}
<table><tr><th>q-mesh</th><th>U</th></tr>{conv_rows}</table>"""

    overestimate_note = (
        "<div class=\"box warn\">경로 위 단일 q(Γ)만 썼기 때문에 <b>장거리 screening을 놓쳐 "
        "U를 과대평가하는 경향</b>이 있다 — 첫 이론적 추정치로 봐야 한다. 더 정확히 하려면 "
        "nq=2,2,2 이상의 조밀한 q-mesh가 필요하다.</div>"
        if q_note.startswith("Gamma") else
        "<div class=\"box good\">Γ-only보다 조밀한 q-mesh라 장거리 screening을 더 잘 반영한다.</div>"
    )

    html_doc = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"/>
<title>CrO hp.x Hubbard U</title>
<style>body{{font-family:Consolas,monospace;margin:28px;color:#111;background:#fff;line-height:1.6}}
table{{border-collapse:collapse;margin:12px 0}}th,td{{border:1px solid #ccc;padding:7px 12px}}
th{{background:#f2f4f8}}.box{{border-left:4px solid #4c78a8;background:#f6f8fb;padding:12px 16px;
margin:12px 0}}.box.warn{{border-left-color:#b5651d;background:#fdf3e9}}
.box.good{{border-left-color:#1f7a4d;background:#edf9f2}}
.kpi{{display:inline-block;min-width:160px;margin:6px 18px 6px 0}}
.kpi b{{display:block;color:#666;font-size:12px;font-weight:normal}}.kpi span{{font-size:22px}}
</style></head><body>
<h1>CrO AFM3* — Hubbard U via linear-response (hp.x)</h1>
<div class="box">교수님 PPT의 <code>U=3.5 eV</code>를 QE(ortho-atomic)에 그대로 넣었더니
|m|=3.965 μB/Cr로 PPT 보고값(2.899)보다 37% 컸다 — 코드마다 Hubbard 투영궤도 정의가
달라 같은 숫자 U가 다른 세기로 작동하기 때문으로 추정된다(study_CrO.html 12장). hp.x는
이 문제를 QE 자체 기준으로 우회한다: 문헌값을 빌리지 않고, <b>바로 이 QE 설정에서</b>
Cr 3d 궤도 점유수를 살짝 흔들어 U = χ0⁻¹ − χ⁻¹를 직접 역산한다.</div>

<h2>가장 최근 결과 ({q_note})</h2>
<div>
{''.join(f'<div class="kpi"><b>{label} 3d</b><span>{val:.3f} eV</span></div>' for label, val in u_values.items())}
<div class="kpi"><b>PPT(교수님 코드) 값</b><span>3.5 eV</span></div>
</div>
{overestimate_note}

{conv_section}

<h2>Hubbard U 요약표 (최신)</h2>
<table><tr><th>Manifold</th><th>U (linear-response)</th></tr>{rows}</table>

<h2>참고 — 이 값을 어떻게 쓸까</h2>
<p>여기서 나온 U를 <code>run_cro.py --u &lt;값&gt;</code>과 <code>bands.py --u &lt;값&gt;</code>에
넣어 SCF/밴드를 재계산하면, "QE 자체 기준으로 자기일관적인" |m|·갭·스핀분리 값을 얻을 수
있다 — 이게 PPT의 U=3.5(2.899 μB/Cr)와 우리의 U=3.5(3.965 μB/Cr) 불일치를 해소하는
근본적인 방법이다 (문헌값을 맞추려 하는 게 아니라, 애초에 "우리 코드에서 무엇이 맞는 U인가"를
직접 구하는 것).</p>

<h2>원본 파일</h2>
<ul>
<li><code>scf/</code> — U~0 참조 SCF (lda_plus_u는 켜져 있으나 U≈0)</li>
<li><code>hp.in</code> / <code>hp.out</code> — hp.x 입력/전체 로그 (가장 최근 q-mesh)</li>
<li><code>cro_hp.Hubbard_parameters.dat</code> — χ0/χ 행렬과 최종 U (가장 최근 q-mesh, 원본 수치)</li>
<li><code>u_convergence.json</code> — 지금까지 시도한 모든 q-mesh의 U 값 누적 기록</li>
</ul>
</body></html>"""
    (out / "hp_report.html").write_text(html_doc, encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="CrO AFM3* Hubbard U via hp.x linear-response.")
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
            "CrO", "03_hp_u", out,
            f"hp.x linear-response U ({q_note}). 결과: "
            + ", ".join(f"U({k} 3d)={v:.3f}eV" for k, v in u_values.items())
            + " (PPT값 3.5eV 대비 비교).",
        )
        print_links(links)
        return

    atoms = build_cro()
    set_afm3_moments(atoms, 3.0)
    atoms = hubbard_first(atoms)  # hp.x requires Hubbard atoms listed first

    if not args.skip_scf and not args.dry_run:
        print("[1/2] scf (U~0, plain PBE reference) ...")
        write_scf_u0(atoms, out / "scf", scratch, (6, 6, 2))
        run_pw(out / "scf")
    elif args.dry_run and not (scratch / f"{PREFIX}.save").exists() and not (out / "scf").exists():
        print("[1/2] scf (U~0, plain PBE reference) -- needed even for a dry run ...")
        write_scf_u0(atoms, out / "scf", scratch, (6, 6, 2))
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
    print("(PPT literature-style value used so far: 3.5 eV)")
    if tuple(args.nq) == (1, 1, 1):
        print("Note: Gamma-only q-mesh tends to OVERESTIMATE U vs a denser mesh")
        print("      (missing long-range screening) -- treat as a first estimate.")
    print("=" * 60)

    conv_log = update_convergence_log(out, tuple(args.nq), u_values)
    write_hp_report(out, u_values, q_note, conv_log)

    links = publish_and_get_links(
        "CrO", "03_hp_u", out,
        f"hp.x linear-response U ({q_note}). 결과: "
        + ", ".join(f"U({k} 3d)={v:.3f}eV" for k, v in u_values.items())
        + " (PPT값 3.5eV 대비 비교; q-mesh 수렴은 u_convergence.json 참고).",
    )
    print_links(links)


if __name__ == "__main__":
    main()
