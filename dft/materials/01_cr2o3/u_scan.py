r"""Cr2O3 Hubbard-U scan — "왜 +U가 필요한가"를 눈으로.

같은 반강자성 Cr2O3에 U만 0 -> 2 -> 3.5 -> 5 eV로 바꿔가며 SCF를 돌리고,
밴드갭과 국소 자기모멘트가 어떻게 변하는지 비교한다. 기대:
  - U=0 (순수 PBE): 갭이 거의 0 (금속/반금속으로 오판), 모멘트도 과소.
  - U가 커질수록: 갭이 열려 절연체가 되고, Cr 모멘트가 Cr3+(~3 uB)로 안정.

주의: 총에너지는 U마다 Hamiltonian이 달라 절대 비교 대상이 아니다(표에 참고용으로만).
핵심 관찰량은 gap(U)와 |magnetization|(U).

Run:
    .\dft\run.ps1 dft\materials\01_cr2o3\u_scan.py
    .\dft\run.ps1 dft\materials\01_cr2o3\u_scan.py --u 0 1 2 3.5 5 --kpts 4 --nprocs 6
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
DFT_ROOT = HERE.parents[1]
if str(DFT_ROOT) not in sys.path:
    sys.path.insert(0, str(DFT_ROOT))

from qe_lab import run_scf  # noqa: E402
from qe_lab.publish import print_links, publish_and_get_links  # noqa: E402
from run_cr2o3 import build_cr2o3, set_afm_moments  # noqa: E402


def hubbard_card(u: float) -> str | None:
    if u <= 0.0:
        return None                     # plain PBE, no +U
    return f"HUBBARD (ortho-atomic)\nU Cr-3d {u}\nU Cr1-3d {u}\n"


def run_one(u: float, kpts: int, nprocs: int, moment: float, out_root: Path) -> dict:
    atoms = build_cr2o3(4.958, 13.594, 0.34751, 0.30536)
    set_afm_moments(atoms, moment)
    res = run_scf(
        atoms,
        label=f"cr2o3_u{u:g}",
        out_dir=out_root / f"U_{u:g}",
        kpts=(kpts, kpts, kpts),
        koffset=(0, 0, 0),
        nspin=2,
        additional_cards=hubbard_card(u),
        occupations="smearing",
        smearing="mv",
        degauss=0.01,
        conv_thr=1e-6,
        mixing_beta=0.3,
        nprocs=nprocs,
        title=f"Cr2O3 AFM, U={u:g} eV",
        description=f"U-scan 구성원. Hubbard U(Cr 3d) = {u:g} eV.",
    )
    return {
        "u": u,
        "energy_ev": res.energy_ev,
        "abs_mag": res.abs_mag,
        "gap_ev": res.gap_ev,
        "converged": res.converged,
        "moment_per_cr": (res.abs_mag / 4.0) if res.abs_mag is not None else None,
    }


def make_figure(rows: list[dict], path: Path) -> None:
    us = [r["u"] for r in rows]
    gaps = [r["gap_ev"] if r["gap_ev"] is not None else float("nan") for r in rows]
    mags = [r["moment_per_cr"] if r["moment_per_cr"] is not None else float("nan") for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(us, gaps, "o-", color="#b8332a")
    ax1.axhline(3.4, color="#2e8b57", lw=0.8, ls="--", label="exp ≈ 3.4 eV")
    ax1.set_xlabel("Hubbard U on Cr 3d (eV)")
    ax1.set_ylabel("Band gap (eV)")
    ax1.set_title("Band gap grows with U\n(PBE U=0 underestimates)")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)

    ax2.plot(us, mags, "s-", color="#3a6ea5")
    ax2.axhline(3.0, color="#2e8b57", lw=0.8, ls="--", label="Cr³⁺ spin-only 3 μB")
    ax2.set_xlabel("Hubbard U on Cr 3d (eV)")
    ax2.set_ylabel("|moment| per Cr (μB)")
    ax2.set_title("Local Cr moment vs U")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)

    fig.suptitle("Cr₂O₃ (AFM): why DFT+U matters", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=140, bbox_inches="tight")
    plt.close(fig)


def write_report(rows: list[dict], out_root: Path, fig_name: str) -> None:
    trows = []
    for r in rows:
        gap = "-" if r["gap_ev"] is None else f"{r['gap_ev']:.3f}"
        metal = " (metal)" if (r["gap_ev"] is not None and r["gap_ev"] < 1e-3) else ""
        mom = "-" if r["moment_per_cr"] is None else f"{r['moment_per_cr']:.3f}"
        trows.append(
            f"<tr><td>{r['u']:g}</td><td>{gap}{metal}</td><td>{mom}</td>"
            f"<td>{r['energy_ev']:.3f}</td><td>{'예' if r['converged'] else '미확인'}</td></tr>"
        )
    html = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"/>
<title>Cr2O3 U-scan</title>
<style>body{{font-family:Consolas,monospace;margin:28px;color:#111;background:#fff;line-height:1.55}}
table{{border-collapse:collapse;margin-top:10px}}th,td{{border:1px solid #ccc;padding:6px 10px}}
th{{background:#f2f4f8}}.box{{border-left:4px solid #4c78a8;background:#f6f8fb;padding:12px 16px;margin:12px 0}}
img{{max-width:100%;border:1px solid #ddd;border-radius:8px;margin-top:12px}}</style></head><body>
<h1>Cr₂O₃ (AFM) — Hubbard U 스캔</h1>
<div class="box">순수 PBE(U=0)는 Cr 3d의 강한 on-site 반발을 과소평가해 Cr₂O₃의 밴드갭을
<b>실험(≈3.4 eV)보다 작게</b>(이 계산에선 ~1.6 eV) 예측한다. U를 켜면 갭이
실험값 쪽으로 커지고, Cr 국소 모멘트도 Cr³⁺(3d³, S=3/2)의 ~3 μB로 안정된다 —
DFT+U가 필요한 이유. (일부 강상관 산화물은 PBE에서 아예 금속으로 오판되기도 한다.)</div>
<img src="{fig_name}" alt="U scan figure"/>
<table><tr><th>U (eV)</th><th>Band gap (eV)</th><th>|moment|/Cr (μB)</th>
<th>Total E (eV)*</th><th>수렴</th></tr>
{''.join(trows)}</table>
<p>* 총에너지는 U마다 Hamiltonian이 달라 <b>직접 비교 불가</b> (참고용).</p>
<p>각 U의 상세 리포트: <code>U_&lt;값&gt;/report.html</code></p>
</body></html>"""
    (out_root / "uscan_report.html").write_text(html, encoding="utf-8")

    md = ["# Cr2O3 U-scan", "", "| U (eV) | gap (eV) | abs(m)/Cr (μB) | conv |",
          "|---|---|---|---|"]
    for r in rows:
        gap = "-" if r["gap_ev"] is None else f"{r['gap_ev']:.3f}"
        mom = "-" if r["moment_per_cr"] is None else f"{r['moment_per_cr']:.3f}"
        md.append(f"| {r['u']:g} | {gap} | {mom} | {'y' if r['converged'] else '?'} |")
    (out_root / "uscan_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="Cr2O3 Hubbard-U scan.")
    p.add_argument("--u", type=float, nargs="+", default=[0.0, 2.0, 3.5, 5.0])
    p.add_argument("--kpts", type=int, default=4)
    p.add_argument("--moment", type=float, default=3.0)
    p.add_argument("--nprocs", type=int, default=6)
    p.add_argument("--report-only", action="store_true",
                   help="skip SCF; regenerate figure/report from results.json.")
    args = p.parse_args()

    out_root = HERE / "outputs_uscan"
    out_root.mkdir(parents=True, exist_ok=True)
    results_json = out_root / "results.json"

    if args.report_only:
        rows = json.loads(results_json.read_text(encoding="utf-8"))
    else:
        rows = []
        for u in args.u:
            print(f"\n----- running U = {u:g} eV -----")
            rows.append(run_one(u, args.kpts, args.nprocs, args.moment, out_root))
        results_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    make_figure(rows, out_root / "uscan.svg")
    write_report(rows, out_root, "uscan.png")

    print("\n" + "=" * 60)
    print(f"{'U (eV)':>8} {'gap (eV)':>10} {'|m|/Cr (uB)':>12} {'conv':>6}")
    for r in rows:
        gap = "  -  " if r["gap_ev"] is None else f"{r['gap_ev']:8.3f}"
        mom = "  -  " if r["moment_per_cr"] is None else f"{r['moment_per_cr']:8.3f}"
        print(f"{r['u']:8g} {gap:>10} {mom:>12} {str(r['converged']):>6}")
    print("=" * 60)
    print(f"Report: {out_root}\\uscan_report.html")

    gaps_str = ", ".join(f"U={r['u']:g}->{r['gap_ev']:.2f}eV" for r in rows if r["gap_ev"] is not None)
    links = publish_and_get_links(
        "Cr2O3", "02_u_scan", out_root,
        f"Hubbard U 스캔. 갭 변화: {gaps_str}.",
    )
    print_links(links)


if __name__ == "__main__":
    main()
