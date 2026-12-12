r"""NiO Hubbard-U scan — Cr2O3 이후 남은 질문(왜 U=5.3에서도 갭이 실험보다 작은가)을 파본다.

U=0 -> 3 -> 5.3(문헌값) -> 8 eV로 SCF를 반복하며 밴드갭·Ni 국소 모멘트가 어떻게
바뀌는지 본다. Cr2O3와 달리 관심사는 "U=5.3으로 충분한가"다:
  - U를 8까지 올려도 갭이 실험(~4.0-4.3 eV) 근처로 안 붙으면 -> Ni-only DFT+U의
    한계(문헌에서 말하는 charge-transfer 성격)를 뒷받침하는 증거.
  - U=8 근처에서 실험과 잘 맞으면 -> 그냥 U가 더 컸어야 했던 것뿐.

주의: 이 스캔은 처음에 HUBBARD 카드에서 Ni1-3d를 빠뜨린 버그가 있었다가(README 참고)
수정한 뒤 실행한 버전이다 — 양쪽 Ni 부격자 모두 U가 걸린다.

Run:
    .\dft\run.ps1 dft\materials\02_nio\u_scan.py
    .\dft\run.ps1 dft\materials\02_nio\u_scan.py --u 0 3 5.3 8 --kpts 4 --nprocs 6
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
from run_nio import build_nio, set_afm2_moments  # noqa: E402


def hubbard_card(u: float) -> str | None:
    if u <= 0.0:
        return None  # plain PBE, no +U
    # BOTH sublattices required (Ni, Ni1) -- see README "버그 발견 및 수정".
    return f"HUBBARD (ortho-atomic)\nU Ni-3d {u}\nU Ni1-3d {u}\n"


def run_one(u: float, kpts: int, nprocs: int, moment: float, out_root: Path) -> dict:
    atoms = build_nio()
    set_afm2_moments(atoms, moment)
    res = run_scf(
        atoms,
        label=f"nio_u{u:g}",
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
        title=f"NiO AFM-II, U={u:g} eV",
        description=f"U-scan 구성원. Hubbard U(Ni 3d) = {u:g} eV.",
    )
    return {
        "u": u,
        "energy_ev": res.energy_ev,
        "abs_mag": res.abs_mag,
        "gap_ev": res.gap_ev,
        "converged": res.converged,
        "moment_per_ni": (res.abs_mag / 2.0) if res.abs_mag is not None else None,
    }


def make_figure(rows: list[dict], path: Path) -> None:
    us = [r["u"] for r in rows]
    gaps = [r["gap_ev"] if r["gap_ev"] is not None else float("nan") for r in rows]
    mags = [r["moment_per_ni"] if r["moment_per_ni"] is not None else float("nan") for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(us, gaps, "o-", color="#b8332a")
    ax1.axhspan(4.0, 4.3, color="#2e8b57", alpha=0.15)
    ax1.axhline(4.15, color="#2e8b57", lw=0.8, ls="--", label="exp ≈ 4.0-4.3 eV")
    ax1.set_xlabel("Hubbard U on Ni 3d (eV)")
    ax1.set_ylabel("Band gap (eV)")
    ax1.set_title("Does the gap reach experiment\nas U increases?")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)

    ax2.plot(us, mags, "s-", color="#3a6ea5")
    ax2.axhline(2.0, color="#7a5c00", lw=0.8, ls=":", label="Ni²⁺ spin-only 2.0 μB")
    ax2.axhspan(1.6, 1.9, color="#2e8b57", alpha=0.15)
    ax2.axhline(1.75, color="#2e8b57", lw=0.8, ls="--", label="exp ≈ 1.6-1.9 μB")
    ax2.set_xlabel("Hubbard U on Ni 3d (eV)")
    ax2.set_ylabel("|moment| per Ni (μB)")
    ax2.set_title("Local Ni moment vs U")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8)

    fig.suptitle("NiO (AFM-II): is Ni-only DFT+U enough?", fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=140, bbox_inches="tight")
    plt.close(fig)


def write_report(rows: list[dict], out_root: Path, fig_name: str) -> None:
    trows = []
    for r in rows:
        gap = "-" if r["gap_ev"] is None else f"{r['gap_ev']:.3f}"
        metal = " (metal)" if (r["gap_ev"] is not None and r["gap_ev"] < 1e-3) else ""
        mom = "-" if r["moment_per_ni"] is None else f"{r['moment_per_ni']:.3f}"
        trows.append(
            f"<tr><td>{r['u']:g}</td><td>{gap}{metal}</td><td>{mom}</td>"
            f"<td>{r['energy_ev']:.3f}</td><td>{'예' if r['converged'] else '미확인'}</td></tr>"
        )
    max_gap = max((r["gap_ev"] for r in rows if r["gap_ev"] is not None), default=None)
    verdict = ""
    if max_gap is not None:
        if max_gap < 3.8:
            verdict = (f"<div class=\"box warn\">스캔 범위 안 최댓값도 {max_gap:.2f} eV로 "
                      "실험(4.0~4.3 eV)에 못 미쳤다 — U를 더 올려야 하거나, Ni-only "
                      "DFT+U만으로는 부족한(charge-transfer 성격) 물리일 가능성을 뒷받침한다.</div>")
        else:
            verdict = (f"<div class=\"box good\">스캔 범위 안에서 갭이 실험 범위(4.0~4.3 eV)에 "
                      f"도달({max_gap:.2f} eV) — U가 부족했을 뿐, Ni-only DFT+U로 충분한 것으로 보인다.</div>")

    html = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"/>
<title>NiO U-scan</title>
<style>body{{font-family:Consolas,monospace;margin:28px;color:#111;background:#fff;line-height:1.55}}
table{{border-collapse:collapse;margin-top:10px}}th,td{{border:1px solid #ccc;padding:6px 10px}}
th{{background:#f2f4f8}}.box{{border-left:4px solid #4c78a8;background:#f6f8fb;padding:12px 16px;margin:12px 0}}
.box.warn{{border-left-color:#b5651d;background:#fdf3e9}}.box.good{{border-left-color:#1f7a4d;background:#edf9f2}}
img{{max-width:100%;border:1px solid #ddd;border-radius:8px;margin-top:12px}}</style></head><body>
<h1>NiO (AFM-II) — Hubbard U 스캔</h1>
<div class="box">Cr₂O₃는 U=3.5 eV에서 갭이 실험과 잘 맞았지만, NiO는 문헌값 U=5.3 eV로도
갭이 3.10 eV로 실험(≈4.0~4.3 eV)에 다소 못 미쳤다(버그 수정 후 값). U를 더 올리면
실험에 도달하는지, 아니면 Ni-only DFT+U 자체의 한계인지 이 스캔으로 확인한다.</div>
<img src="{fig_name}" alt="NiO U scan figure"/>
{verdict}
<table><tr><th>U (eV)</th><th>Band gap (eV)</th><th>|moment|/Ni (μB)</th>
<th>Total E (eV)*</th><th>수렴</th></tr>
{''.join(trows)}</table>
<p>* 총에너지는 U마다 Hamiltonian이 달라 <b>직접 비교 불가</b> (참고용).</p>
<p>각 U의 상세 리포트: <code>U_&lt;값&gt;/report.html</code></p>
</body></html>"""
    (out_root / "uscan_report.html").write_text(html, encoding="utf-8")

    md = ["# NiO U-scan", "", "| U (eV) | gap (eV) | abs(m)/Ni (μB) | conv |",
          "|---|---|---|---|"]
    for r in rows:
        gap = "-" if r["gap_ev"] is None else f"{r['gap_ev']:.3f}"
        mom = "-" if r["moment_per_ni"] is None else f"{r['moment_per_ni']:.3f}"
        md.append(f"| {r['u']:g} | {gap} | {mom} | {'y' if r['converged'] else '?'} |")
    (out_root / "uscan_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description="NiO Hubbard-U scan.")
    p.add_argument("--u", type=float, nargs="+", default=[0.0, 3.0, 5.3, 8.0])
    p.add_argument("--kpts", type=int, default=4)
    p.add_argument("--moment", type=float, default=2.0)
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
    print(f"{'U (eV)':>8} {'gap (eV)':>10} {'|m|/Ni (uB)':>12} {'conv':>6}")
    for r in rows:
        gap = "  -  " if r["gap_ev"] is None else f"{r['gap_ev']:8.3f}"
        mom = "  -  " if r["moment_per_ni"] is None else f"{r['moment_per_ni']:8.3f}"
        print(f"{r['u']:8g} {gap:>10} {mom:>12} {str(r['converged']):>6}")
    print("=" * 60)
    print(f"Report: {out_root}\\uscan_report.html")

    gaps_str = ", ".join(f"U={r['u']:g}->{r['gap_ev']:.2f}eV" for r in rows if r["gap_ev"] is not None)
    links = publish_and_get_links(
        "NiO", "02_u_scan", out_root,
        f"Hubbard U 스캔. 갭 변화: {gaps_str}.",
    )
    print_links(links)


if __name__ == "__main__":
    main()
