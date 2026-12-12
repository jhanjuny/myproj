"""CrO2: 강자성(FM) vs 알터자성 후보(RuO2형 반강자성) 비교.

2026-12-09 사용자 질문 "CrO2가 교자성(알터자성) 아니었나?" 확인용.
루틸에서 모서리 Cr(0,0,0)과 중심 Cr(1/2,1/2,1/2)의 스핀을 반대로 두면 두 부격자가
4₂ 나선축(회전+반병진)으로 이어지므로, 이 배열이 만약 바닥상태라면 RuO2처럼 알터자성이 된다.
FM 계산(cro2_electronic.py)과 같은 격자·k·cutoff·smearing으로 scf + bands만 돌려
  (1) E(AFM) − E(FM)  → 어느 쪽이 바닥상태인가
  (2) AFM 밴드에서 Γ–M, Z–A(대각 방향) 스핀 갈라짐, Γ–X·Γ–Z에서는 겹침 → 알터자성 지문
을 확인한다.

실행 (WSL): python cro2_afm_check.py --u 0 --nprocs 6
"""
from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import cro2_electronic as fm  # noqa: E402  (같은 폴더: 설정·Calc 재사용)
from qe_lab.paths import scratch_dir  # noqa: E402
from qe_lab.publish import print_links, publish_and_get_links  # noqa: E402

HERE = Path(__file__).resolve().parent


def build_afm():
    atoms = fm.build_cro2()
    syms = atoms.get_chemical_symbols()
    cr = [i for i, s in enumerate(syms) if s == "Cr"]
    mom = [0.0] * len(atoms)
    mom[cr[0]], mom[cr[1]] = fm.MOMENT0, -fm.MOMENT0
    atoms.set_initial_magnetic_moments(mom)
    return atoms


def split_by_segment(bu, bd, ef, xcoords, special_x, labels, window=3.0):
    """구간별 최대 |E_up − E_down| (E_F ±window 안 띠, 같은 띠 번호끼리)."""
    out = {}
    pairs = list(zip(special_x[:-1], special_x[1:], labels[:-1], labels[1:]))
    for x0, x1, l0, l1 in pairs:
        if abs(x1 - x0) < 1e-9:
            continue  # 경로 끊김
        m = (xcoords >= x0 - 1e-9) & (xcoords <= x1 + 1e-9)
        best = 0.0
        for b in range(bu.shape[0]):
            eu, ed = bu[b, m] - ef, bd[b, m] - ef
            sel = (np.abs(eu) < window) | (np.abs(ed) < window)
            if sel.any():
                best = max(best, float(np.max(np.abs(eu[sel] - ed[sel]))))
        out[f"{l0}-{l1}".replace("G", "Γ")] = round(best, 3)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--u", type=float, default=0.0)
    ap.add_argument("--nprocs", type=int, default=6)
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--no-publish", action="store_true")
    a = ap.parse_args()
    os.environ["OMP_NUM_THREADS"] = "1"

    c = fm.Calc(a.u, a.nprocs)
    tag = f"afm_u{a.u:g}"
    c.prefix = f"cro2_{tag}"
    c.out = HERE / f"outputs_{tag}"
    c.scratch = scratch_dir(c.prefix)
    # AFM이라 Cr이 Cr / Cr1 두 species로 나뉜다 -> U를 둘 다에 건다.
    c.hubbard = f"HUBBARD (ortho-atomic)\nU Cr-3d {a.u}\nU Cr1-3d {a.u}\n" if a.u > 0 else ""
    c.out.mkdir(parents=True, exist_ok=True)

    atoms = build_afm()
    bp = atoms.cell.bandpath(fm.PATH_STRING,
                             npoints=fm.NPOINTS_PER_SEG * (len(fm.PATH_STRING.replace(",", "")) - 1))
    kpath = np.hstack([bp.kpts, np.ones((len(bp.kpts), 1))])
    if not a.plot_only:
        print("[1/3] scf (AFM) ...", flush=True)
        c.write_pw(atoms, c.out / "scf", "scf", fm.KPTS_SCF)
        c.run_pw(c.out / "scf")
        print("[2/3] bands ...", flush=True)
        c.write_pw(atoms, c.out / "bands", "bands", kpath)
        c.run_pw(c.out / "bands")
        print("[3/3] bands.x ...", flush=True)
        c.run_bandsx()

    scf = fm.parse_scf((c.out / "scf" / "espresso.pwo").read_text(encoding="utf-8", errors="replace"))
    fm_sum = json.loads((HERE / f"outputs_u{a.u:g}" / "summary.json").read_text(encoding="utf-8"))
    de_ry = scf["energy_ry"] - fm_sum["energy_ry"]
    de_mev_cr = de_ry * 13.605693 * 1000 / 2

    xcoords, sx, lab = bp.get_linear_kpoint_axis()
    nks = len(xcoords)
    ru = np.loadtxt(c.out / "bands_up.dat.gnu")
    rd = np.loadtxt(c.out / "bands_dw.dat.gnu")
    nb = len(ru) // nks
    bu, bd = ru[:, 1].reshape(nb, nks), rd[:, 1].reshape(nb, nks)
    ef = scf["efermi"]
    seg = split_by_segment(bu, bd, ef, xcoords, list(sx), list(lab))

    fig, ax = plt.subplots(figsize=(10, 6))
    for b in range(nb):
        ax.plot(xcoords, bu[b] - ef, color="#b8332a", lw=0.9)
        ax.plot(xcoords, bd[b] - ef, color="#3a6ea5", lw=0.9, ls="--")
    tx, tl = [], []
    for x, s in zip(sx, lab):
        if tx and abs(x - tx[-1]) < 1e-9:
            tl[-1] = f"{tl[-1]}|{s}"
        else:
            tx.append(x); tl.append(s)
    for x in tx:
        ax.axvline(x, color="#ccc", lw=0.7)
    ax.axhline(0, color="green", ls="--", lw=0.8)
    ax.set_xticks(tx); ax.set_xticklabels([s.replace("G", "Γ") for s in tl])
    ax.set_xlim(xcoords[0], xcoords[-1]); ax.set_ylim(-8, 5)
    ax.set_ylabel("E − E$_F$ (eV)")
    ax.set_title(f"CrO$_2$ hypothetical RuO$_2$-type AFM (altermagnet candidate), U = {a.u:g} eV")
    ax.legend(handles=[plt.Line2D([0], [0], color="#b8332a", label="spin up"),
                       plt.Line2D([0], [0], color="#3a6ea5", ls="--", label="spin down")], loc="lower right")
    fig.tight_layout(); fig.savefig(c.out / "bands_afm.png", dpi=140); plt.close(fig)

    mags = scf.get("site_mags") or []
    winner = "강자성(FM)" if de_ry > 0 else "알터자성 후보 AFM"
    rows = "".join(f"<tr><td>{k}</td><td>{v:.3f}</td></tr>" for k, v in seg.items())
    html = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"/>
<title>CrO2 FM vs 알터자성 후보 AFM (U={a.u:g})</title><style>body{{font-family:'Malgun Gothic',sans-serif;margin:28px;
color:#111;line-height:1.6;max-width:1100px}}img{{max-width:100%;border:1px solid #ddd;border-radius:8px}}
table{{border-collapse:collapse;margin:10px 0}}td,th{{border:1px solid #ccc;padding:4px 10px}}
.box{{border-left:4px solid #4c78a8;background:#f6f8fb;padding:12px 16px;margin:12px 0}}</style></head><body>
<h1>CrO<sub>2</sub>: 강자성 vs 알터자성 후보(RuO<sub>2</sub>형 반강자성) — U = {a.u:g} eV</h1>
<div class="box">루틸 원시셀(Cr 2개)에서 모서리 Cr과 중심 Cr의 스핀을 반대로 둔 배열. 두 Cr 자리는 4₂ 나선축으로
연결되므로 이 배열이 바닥상태라면 RuO<sub>2</sub>와 같은 알터자성이 된다. 격자·k·cutoff는 강자성 계산과 동일.</div>
<table><tr><th>항목</th><th>값</th></tr>
<tr><td>E(AFM) − E(FM)</td><td><b>{de_ry*13.605693:+.3f} eV/셀 = {de_mev_cr:+.0f} meV/Cr</b></td></tr>
<tr><td>더 안정한 배열</td><td><b>{winner}</b></td></tr>
<tr><td>AFM 총 자화 / 절대 자화</td><td>{scf.get('total_mag')} / {scf.get('abs_mag')} μB/셀</td></tr>
<tr><td>AFM Cr 자리 모멘트</td><td>{', '.join(f'{x:+.3f}' for x in mags[:2])} μB</td></tr>
</table>
<h3>구간별 최대 스핀 갈라짐 (E<sub>F</sub> ±3 eV, eV)</h3>
<table><tr><th>구간</th><th>max |E↑−E↓|</th></tr>{rows}</table>
<div class="box">알터자성이라면 Γ–M·Z–A(대각 방향)에서만 갈라지고 Γ–X·Γ–Z·X–R 등에서는 0이어야 한다.</div>
<img src="bands_afm.png" alt="AFM bands"/>
</body></html>"""
    (c.out / "report.html").write_text(html, encoding="utf-8")
    summary = {"u": a.u, "E_afm_ry": scf["energy_ry"], "E_fm_ry": fm_sum["energy_ry"],
               "dE_eV_per_cell": de_ry * 13.605693, "dE_meV_per_Cr": de_mev_cr,
               "afm_total_mag": scf.get("total_mag"), "afm_abs_mag": scf.get("abs_mag"),
               "afm_site_mags": mags, "max_split_by_segment_eV": seg}
    (c.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if not a.no_publish:
        links = publish_and_get_links("CrO2", f"02_afm_altermagnet_check_u{a.u:g}", c.out,
                                      f"CrO2 FM vs RuO2형 AFM(알터자성 후보), U={a.u:g}: "
                                      f"E(AFM)-E(FM)={de_mev_cr:+.0f} meV/Cr → {winner} 안정")
        print_links(links)


if __name__ == "__main__":
    main()
