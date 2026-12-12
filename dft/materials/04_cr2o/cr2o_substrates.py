"""Cr2O 기판 비교 · STO로 덮기 · 멤브레인 (2026-12-09 사용자 요청)

배경: STO 위 T1에서 알터자성 대칭이 깨졌다(X 업 vs Y 다운 0.66 eV). 자유 단층은 버클링(h≈0.6 A)이 있고,
업/다운 Cr을 잇는 대칭이 S4(90° 회전 + 위아래 뒤집기)라서 한쪽 기판은 무조건 이를 깬다.
되살리는 길: (1) 버클링이 0이 되는 격자 → C4만으로 연결, (2) 위아래를 같게(STO로 덮기).

작업
  strain   : 기판 격자상수에 맞춘 자유 단층 (원자 위치 이완) — LAO, LSAT, DSO, KTO, MgO(001), MgO(111)
             MgO(111)은 육각 표면이라 1x1로 못 맞춤 → 3x4 일치격자의 직사각 변형(x +1.7 %, y -0.9 %)으로 근사.
  summary  : strain 결과(버클링·에너지·스핀 갈라짐 vs 격자상수) 한 장 요약
  capped   : TiO2/SrO/TiO2 | Cr2O | TiO2/SrO/TiO2 대칭 샌드위치 (T1 이완 구조에서 시작, 면내 a=3.905 고정)
  membrane : 같은 샌드위치를 기판에서 떼어 낸 막 — 면내 격자도 이완(vc-relax 2Dxy), 고정 원자 없음

실행 (WSL dft env):  python cr2o_substrates.py --job strain --sub LAO
각 작업이 끝나면 발행 → cr2o_bands.py로 밴드 → 발행 → 스크래치 삭제까지 한다(run_substrates_queue.sh).
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_cr2o as rc  # noqa: E402
from ase.constraints import FixAtoms  # noqa: E402
from ase.io import read as ase_read  # noqa: E402
from qe_lab.paths import scratch_dir  # noqa: E402
from qe_lab.publish import print_links, publish_and_get_links  # noqa: E402

A_MGO = 4.212
D_OO_111 = A_MGO / 2 ** 0.5          # MgO(111) 표면 O-O 거리 2.978 A
SUBS = {  # 이름: (a_x, a_y, 설명)
    "LAO": (3.789, 3.789, "LaAlO3 (유사입방 3.789 A), 압축 -3.0 %"),
    "LSAT": (3.868, 3.868, "LSAT (3.868 A), 압축 -0.9 %"),
    "DSO": (3.944, 3.944, "DyScO3(110) (면내 유사입방 약 3.944 A), 인장 +1.0 %"),
    "KTO": (3.989, 3.989, "KTaO3 (3.989 A), 인장 +2.2 %"),
    "MgO100": (A_MGO, A_MGO, "MgO(001) (4.212 A), 인장 +7.9 %. 45° 돌려 키워도 정사각 격자끼리라 변형률은 같다"),
    "MgO111": (4 * D_OO_111 / 3, 3 * D_OO_111 * 3 ** 0.5 / 4,
               "MgO(111) 근사: 육각 표면(O-O 2.978 A)에 3x4 일치격자 — x +1.7 %, y -0.9 % 직사각 변형. "
               "기판의 3회 대칭 자체가 C4와 맞지 않으므로 이 근사는 '변형만'의 효과"),
}


def try_strain(name: str) -> str:
    ax, ay, _ = SUBS[name]
    return f"12_strain_{ax:.3f}_{name}"


TRY_CAPPED = "14_capped_STO_Cr2O_STO"
TRY_MEMBRANE = "15_membrane_STO_Cr2O_STO"
SLAB_E = {"mixing_beta": 0.1, "mixing_ndim": 12, "electron_maxstep": 400, "mixing_mode": "local-TF"}


def finish(try_name: str, title: str, desc: str, res, fin, publish: bool, label: str,
           extra: dict | None = None) -> None:
    out_dir = rc.HERE / "outputs" / try_name
    pwo = (out_dir / "espresso.pwo").read_text(encoding="utf-8", errors="replace")
    info = rc.geometry_report(fin)
    info.update(extra or {})
    info["cell_b_A"] = round(float(fin.cell.lengths()[1]), 4)
    syms = fin.get_chemical_symbols()
    mom = rc.site_moments(pwo)
    if mom:
        info["site_moments_uB"] = {f"{s}{i}": round(m, 3) for i, (s, m) in enumerate(zip(syms, mom))
                                   if s in ("Cr", "Ti") and abs(m) > 0.005}
    if res.fermi_ev is not None:
        info["altermagnet_check"] = rc.altermagnet_check(pwo, res.fermi_ev)
    info["bfgs_converged"] = "bfgs converged" in pwo or "End final coordinates" in pwo
    rc.write_summary(out_dir, title, desc, res, info)
    print(json.dumps({"try": try_name, "E_eV": res.energy_ev, **info}, ensure_ascii=False, indent=1))
    if publish:
        print_links(publish_and_get_links("Cr2O", try_name, out_dir, f"{title}. {desc}"))
    shutil.rmtree(scratch_dir(label), ignore_errors=True)  # 발행 뒤 이완 스크래치 정리


def job_strain(name: str, nprocs: int, publish: bool) -> None:
    ax, ay, note = SUBS[name]
    tn = try_strain(name)
    at = rc.free_layer(ax)
    at.positions[:, 1] *= ay / ax
    at.set_cell([ax, ay, 15.0])
    rc.set_moments(at, "afm")
    title = f"Cr2O 자유 단층 — {name} 격자 (a={ax:.3f}, b={ay:.3f} A)"
    desc = (f"{note}. 기판 원자 없이 격자만 기판에 맞춘 자유 단층, 원자 위치 이완(버클링 h가 어떻게 바뀌는지), "
            f"초기 h=0.56 A(논문), AFM, U(Cr 3d)={rc.U_CR} eV, k 12x12x1. 비교 기준: 자유 단층(우리 이완) a=3.959 h=0.589, 논문 a=3.91 h=0.56, "
            f"STO 격자 a=3.905 h=0.667.")
    res, fin = rc.run_pw(at, label=f"cr2o_{tn}", out_dir=rc.HERE / "outputs" / tn, kpts=(12, 12, 1),
                         calculation="relax", nprocs=nprocs, magnetic=True, mag="afm", title=title, description=desc)
    finish(tn, title, desc, res, fin, publish, f"cr2o_{tn}")


def build_capped():
    t1 = ase_read(str(rc.HERE / "outputs" / "05_sto_T1_afm" / "espresso.pwo"), index=-1)
    t1.set_constraint()
    sub = t1[2:10].copy()              # TiO2 / SrO / TiO2(막에 닿는 층) — 맨 아래 SrO는 버림
    for o1, o2 in ((1, 2), (6, 7)):    # T1 이완에서 TiO2 층의 두 O 높이가 달라짐(최대 0.12 A) → 평균으로 맞춰 C4 복원
        zm = float(sub.positions[[o1, o2], 2].mean())
        sub.positions[[o1, o2], 2] = zm
    film = t1[10:13].copy()            # O, Cr(+), Cr(-)
    zc = float(film.positions[1:, 2].mean())
    h = 0.667                          # STO 격자 자유 단층의 버클링에서 출발
    up = 1 if film.positions[1, 2] >= film.positions[2, 2] else -1
    film.positions[0, 2] = zc
    film.positions[1, 2] = zc + up * h / 2
    film.positions[2, 2] = zc - up * h / 2
    top = sub.copy()
    top.positions[:, 2] = 2 * zc - top.positions[:, 2]   # 막의 가운데 면에 대한 거울상 → 위아래 같은 환경
    at = sub + film + top
    at.positions[:, 2] += 8.0 - at.positions[:, 2].min()
    span = at.positions[:, 2].max() - at.positions[:, 2].min()
    at.set_cell([rc.A_STO, rc.A_STO, span + 16.0])
    at.pbc = True
    fixed = [0, 1, 2, 11, 12, 13]      # 양쪽 바깥 TiO2 (벌크처럼 붙잡아 둠)
    return at, fixed


def job_capped(nprocs: int, publish: bool) -> None:
    at, fixed = build_capped()
    at.set_constraint(FixAtoms(indices=fixed))
    rc.set_moments(at, "afm")
    title = "Cr2O를 STO로 덮은 대칭 샌드위치 — TiO2/SrO/TiO2 | Cr2O | TiO2/SrO/TiO2"
    desc = ("STO 위 T1 이완 구조에서 기판 위 세 층과 막을 가져오고, 막 가운데 면에 대한 거울상으로 위쪽 덮개를 만듦 "
            "(위아래 환경이 같아 S4 대칭이 다시 성립할 수 있는 배치). 면내 a=3.905 A(STO 기판에 붙어 있다고 가정), "
            "양쪽 바깥 TiO2 고정, 나머지 이완, 대칭이라 쌍극자 보정 없음, AFM, U(Cr 3d)=3.5 eV, k 8x8x1, "
            "섞기 beta 0.1.")
    res, fin = rc.run_pw(at, label=f"cr2o_{TRY_CAPPED}", out_dir=rc.HERE / "outputs" / TRY_CAPPED, kpts=(8, 8, 1),
                         calculation="relax", nprocs=nprocs, magnetic=True, mag="afm", title=title,
                         description=desc, electrons_extra=SLAB_E)
    finish(TRY_CAPPED, title, desc, res, fin, publish, f"cr2o_{TRY_CAPPED}")


def job_membrane(nprocs: int, publish: bool) -> None:
    src = rc.HERE / "outputs" / TRY_CAPPED / "espresso.pwo"
    prev = rc.HERE / "outputs" / TRY_MEMBRANE / "espresso.pwo"
    def has_step(p):  # 끝난 이온 단계(! total energy)가 하나라도 있는 출력인지
        return any(ln.startswith("!") for ln in p.read_text(errors="ignore").splitlines())
    if prev.exists() and "End final coordinates" not in prev.read_text(errors="ignore"):
        # 중단된 vc-relax 이어 하기: 마지막으로 끝난 이온 단계(셀 포함)에서 출발, 이전 출력은 보관
        if has_step(prev):
            n = len(list(prev.parent.glob("espresso_part*.pwo"))) + 1
            shutil.copy2(prev, prev.parent / f"espresso_part{n}.pwo")
        parts = sorted(prev.parent.glob("espresso_part*.pwo"), key=lambda p: int(p.stem.split("part")[1]),
                       reverse=True)
        good = [p for p in parts if has_step(p)]
        if good:
            src = good[0]
            print(f"[membrane] 이전 중단 출력에서 이어 감: {src.name}", flush=True)
    at = ase_read(str(src), index=-1)
    at.set_constraint()
    rc.set_moments(at, "afm")
    title = "STO/Cr2O/STO 멤브레인 — 기판에서 떼어 낸 막 (면내 격자 이완)"
    desc = ("STO로 덮은 샌드위치(14_capped)의 이완 구조에서 출발해 기판 고정을 풀고 면내 격자까지 이완"
            "(vc-relax, cell_dofree=2Dxy, 고정 원자 없음). 희생층으로 떼어 낸 자유 산화물 막을 가정. "
            "AFM, U(Cr 3d)=3.5 eV, k 8x8x1, 섞기 beta 0.1.")
    res, fin = rc.run_pw(at, label=f"cr2o_{TRY_MEMBRANE}", out_dir=rc.HERE / "outputs" / TRY_MEMBRANE,
                         kpts=(8, 8, 1), calculation="vc-relax", nprocs=nprocs, magnetic=True, mag="afm",
                         cell_dofree="2Dxy", title=title, description=desc, electrons_extra=SLAB_E)
    finish(TRY_MEMBRANE, title, desc, res, fin, publish, f"cr2o_{TRY_MEMBRANE}")


TRY_MEMSYM = "16_membrane_symmetrized"
# 멤브레인 원자 짝: S4 = (x, y, z) -> (-y, x, 2zc - z), 축은 막 O(0,0)를 지난다.
# 아래 덮개 i <-> 위 덮개: Ti·Sr·꼭짓점 O는 i+11, TiO2 층의 두 O는 면내 (1/2,0) <-> (0,1/2)로 엇갈려 짝(1-13, 2-12, 6-18, 7-17).
# Cr+ 9 <-> Cr- 10, 막 O 8은 자기 자신. (단순 거울 짝으로 하면 S4가 허용하는 TiO2 층 O 높이 차 약 0.29 A를 지워 버린다.)
MEM_PAIRS = [(0, 11), (1, 13), (2, 12), (3, 14), (4, 15), (5, 16), (6, 18), (7, 17), (9, 10)]


def s4_deviation(at) -> dict:
    """멤브레인 구조가 S4 대칭에서 얼마나 벗어났는지 (Å). 짝 중점이 한 면에 모이는지와 a-b로 본다."""
    z = at.positions[:, 2]
    mids = np.array([(z[i] + z[j]) / 2 for i, j in MEM_PAIRS])
    zc = float(np.mean(np.append(mids, z[8])))
    a, b = at.cell.lengths()[:2]
    return {"zc_A": round(zc, 4), "pair_midpoint_spread_A": round(float(mids.max() - mids.min()), 4),
            "film_O_minus_zc_A": round(float(z[8] - zc), 4), "Cr_mid_minus_zc_A": round(float(mids[-1] - zc), 4),
            "a_minus_b_A": round(float(a - b), 4)}


def build_membrane_sym():
    """15_membrane 최종 구조를 a=b, S4 대칭으로 맞춘다: 짝마다 두 원자 간격은 그대로 두고 중점만 공통 zc에 놓는다."""
    src = ase_read(str(rc.HERE / "outputs" / TRY_MEMBRANE / "espresso.pwo"), index=-1)
    src.set_constraint()
    dev0 = s4_deviation(src)
    zc = dev0["zc_A"]
    at = src.copy()
    frac = src.get_scaled_positions()
    frac[:, :2] = np.round(frac[:, :2] * 2) / 2 % 1.0          # 면내 고대칭 자리(0, 1/2)로 정확히
    a, b, c = src.cell.lengths()
    am = (a + b) / 2
    at.set_cell([am, am, c], scale_atoms=False)
    at.set_scaled_positions(frac)
    z = src.positions[:, 2].copy()
    for i, j in MEM_PAIRS:
        half = (z[j] - z[i]) / 2
        z[i], z[j] = zc - half, zc + half
    z[8] = zc
    at.positions[:, 2] = z
    return at, dev0


def job_membrane_sym(nprocs: int, publish: bool) -> None:
    at, dev0 = build_membrane_sym()
    rc.set_moments(at, "afm")
    dev_start = s4_deviation(at)
    title = "STO/Cr2O/STO 멤브레인 — S4 대칭으로 맞춘 구조에서 다시 이완"
    desc = ("15_membrane 최종 구조(a 3.872 x b 3.880, 막이 샌드위치 중심보다 0.02~0.06 A 아래로 밀림)를 "
            "a=b=평균, 위아래 덮개와 두 Cr이 S4(90° 회전 + 막 가운데 면 뒤집기)로 이어지게 맞춘 뒤 같은 설정으로 다시 이완"
            "(vc-relax 2Dxy, 고정 원자 없음). 대칭 구조에서는 힘·응력도 대칭이라 이완해도 대칭이 유지된다 — "
            "이 결과가 비대칭 원구조보다 같거나 낮으면 15의 비대칭은 수치 표류, 확실히 높으면 실제 대칭 깨짐. "
            "AFM, U(Cr 3d)=3.5 eV, k 8x8x1, 섞기 beta 0.1.")
    res, fin = rc.run_pw(at, label=f"cr2o_{TRY_MEMSYM}", out_dir=rc.HERE / "outputs" / TRY_MEMSYM,
                         kpts=(8, 8, 1), calculation="vc-relax", nprocs=nprocs, magnetic=True, mag="afm",
                         cell_dofree="2Dxy", title=title, description=desc, electrons_extra=SLAB_E)
    ref = json.loads((rc.HERE / "outputs" / TRY_MEMBRANE / "results.json").read_text(encoding="utf-8"))
    pwo = (rc.HERE / "outputs" / TRY_MEMSYM / "espresso.pwo").read_text(encoding="utf-8", errors="replace")
    e_steps = [float(ln.split("=")[1].split()[0]) * 13.605693123 for ln in pwo.splitlines() if ln.startswith("!")]
    extra = {"S4_deviation_original_15": dev0, "S4_deviation_start": dev_start, "S4_deviation_final": s4_deviation(fin),
             "E_first_step_eV": round(e_steps[0], 5) if e_steps else None,
             "E_original_15_eV": ref["energy_ev"],
             "E_sym_minus_original_meV": round((res.energy_ev - ref["energy_ev"]) * 1000, 2) if res.energy_ev else None,
             "E_first_step_minus_original_meV": round((e_steps[0] - ref["energy_ev"]) * 1000, 2) if e_steps else None}
    finish(TRY_MEMSYM, title, desc, res, fin, publish, f"cr2o_{TRY_MEMSYM}", extra=extra)


def job_bands(try_name: str, nprocs: int) -> None:
    subprocess.run([sys.executable, str(HERE / "cr2o_bands.py"), "--try", try_name, "--nprocs", str(nprocs)],
                   check=False, stdin=subprocess.DEVNULL)
    shutil.rmtree(scratch_dir(f"cr2o_bands_{try_name}"), ignore_errors=True)


def job_summary(publish: bool) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = []
    cases = [("자유(이완)", "01_free_afm_vcrelax"), ("STO", "03_free_afm_a3905")] + \
            [(k, try_strain(k)) for k in SUBS]
    for lab, tn in cases:
        rj = rc.HERE / "outputs" / tn / "results.json"
        bj = rc.HERE / "outputs_bands" / tn / "summary.json"
        if not rj.exists():
            continue
        r = json.loads(rj.read_text(encoding="utf-8"))
        b = json.loads(bj.read_text(encoding="utf-8")) if bj.exists() else {}
        seg = b.get("max_split_by_segment_eV", {})
        cell = ase_read(str(rc.HERE / "outputs" / tn / "espresso.pwo"), index=-1).cell.lengths()
        rows.append({"label": lab, "try": tn, "a": round(float(cell[0]), 3), "b": round(float(cell[1]), 3),
                     "h": r.get("buckling_h_A"), "E": r.get("energy_ev"), "mag": r.get("total_mag"),
                     "GX": seg.get("Γ–X"), "GY": seg.get("Y–Γ"), "GM": seg.get("M–Γ"),
                     "dev": b.get("X_up_vs_Y_down_max_dev_eV")})
    rows.sort(key=lambda r: (r["a"] * r["b"]) ** 0.5)
    e0 = min(r["E"] for r in rows if r["E"] is not None)
    out = rc.HERE / "outputs" / "13_substrate_scan"
    out.mkdir(parents=True, exist_ok=True)
    aa = [(r["a"] * r["b"]) ** 0.5 for r in rows]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.3))
    axs[0].plot(aa, [r["h"] for r in rows], "o-")
    axs[0].set_ylabel("버클링 h (Å)"); axs[0].axhline(0, color="gray", lw=0.8)
    axs[1].plot(aa, [(r["E"] - e0) * 1000 for r in rows], "o-", color="C1")
    axs[1].set_ylabel("에너지 − 최저 (meV/셀)")
    axs[2].plot(aa, [r["GX"] for r in rows], "o-", label="Γ–X 갈라짐")
    axs[2].plot(aa, [r["GM"] for r in rows], "s--", label="Γ–M 갈라짐")
    axs[2].plot(aa, [r["dev"] for r in rows], "^:", label="X↑ vs Y↓ 차이")
    axs[2].set_ylabel("eV"); axs[2].legend()
    for ax in axs:
        ax.set_xlabel("면내 격자 √(ab) (Å)")
        for r, x in zip(rows, aa):
            ax.annotate(r["label"], (x, ax.get_ylim()[0]), fontsize=7, rotation=90, va="bottom", ha="center",
                        color="#888")
    fig.tight_layout(); fig.savefig(out / "substrate_scan.png", dpi=150); plt.close(fig)
    head = "<tr><th>기판</th><th>a</th><th>b</th><th>버클링 h</th><th>ΔE (meV/셀)</th><th>총 자화</th>" \
           "<th>Γ–X</th><th>Γ–Y</th><th>Γ–M</th><th>X↑−Y↓</th></tr>"
    body = "".join(
        f"<tr><td>{r['label']}</td><td>{r['a']}</td><td>{r['b']}</td><td>{r['h']}</td>"
        f"<td>{(r['E'] - e0) * 1000:.0f}</td><td>{r['mag']}</td><td>{r['GX']}</td><td>{r['GY']}</td>"
        f"<td>{r['GM']}</td><td>{r['dev']}</td></tr>" for r in rows)
    html = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"/><title>Cr2O 기판 격자 비교</title>
<style>body{{font-family:'Malgun Gothic',sans-serif;margin:28px;max-width:1150px;line-height:1.6}}
img{{max-width:100%}}table{{border-collapse:collapse}}td,th{{border:1px solid #ccc;padding:4px 9px;text-align:center}}
.box{{border-left:4px solid #4c78a8;background:#f6f8fb;padding:12px 16px;margin:12px 0}}</style></head><body>
<h1>Cr<sub>2</sub>O — 기판 격자상수별 비교 (자유 단층)</h1>
<div class="box">기판 원자는 넣지 않고 격자만 각 기판에 맞춘 자유 단층입니다. 보는 것: 버클링 h가 0으로 가는 격자가 있는가
(있으면 기판 위에서도 90° 회전만으로 업/다운 Cr이 이어져 알터자성이 유지될 수 있음), 변형 에너지, 스핀 갈라짐 크기.
정사각 격자(MgO(111) 제외)에서는 자유 단층 자체의 대칭 때문에 X↑−Y↓ 차이는 항상 0이어야 합니다.
MgO(111)은 직사각 변형이라 C4가 깨져 이 차이가 생깁니다. 기판 화학(결합·전하 이동) 효과는 이 표에 없습니다.</div>
<img src="substrate_scan.png" alt="scan"/>
<table>{head}{body}</table>
<p>단위: 길이 Å, 에너지·갈라짐 eV(ΔE만 meV/셀), 자화 μB/셀. 갈라짐은 E<sub>F</sub> ±2 eV 안 최대값.</p>
</body></html>"""
    (out / "report.html").write_text(html, encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(rows, ensure_ascii=False, indent=1))
    if publish:
        print_links(publish_and_get_links("Cr2O", "13_substrate_scan", out,
                                          "기판 격자상수별 자유 단층 비교 — 버클링·에너지·스핀 갈라짐"))


def main() -> None:
    import os
    os.environ["OMP_NUM_THREADS"] = "1"
    from matplotlib import font_manager
    import matplotlib.pyplot as plt
    for f in ("/mnt/c/Windows/Fonts/malgun.ttf", r"C:\Windows\Fonts\malgun.ttf"):
        if os.path.exists(f):
            font_manager.fontManager.addfont(f)
    plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    p = argparse.ArgumentParser()
    p.add_argument("--job", required=True, choices=["strain", "summary", "capped", "membrane", "membrane-sym", "bands", "build-only", "build-memsym"])
    p.add_argument("--sub", choices=list(SUBS))
    p.add_argument("--try", dest="try_name")
    p.add_argument("--nprocs", type=int, default=6)
    p.add_argument("--no-publish", action="store_true")
    a = p.parse_args()
    pub = not a.no_publish
    if a.job == "strain":
        job_strain(a.sub, a.nprocs, pub)
        job_bands(try_strain(a.sub), a.nprocs)
    elif a.job == "summary":
        job_summary(pub)
    elif a.job == "capped":
        job_capped(a.nprocs, pub)
        job_bands(TRY_CAPPED, a.nprocs)
    elif a.job == "membrane":
        job_membrane(a.nprocs, pub)
        job_bands(TRY_MEMBRANE, a.nprocs)
    elif a.job == "membrane-sym":
        job_membrane_sym(a.nprocs, pub)
        job_bands(TRY_MEMSYM, a.nprocs)
    elif a.job == "bands":
        job_bands(a.try_name, a.nprocs)
    elif a.job == "build-memsym":  # 대칭화 구조 점검용
        at, dev0 = build_membrane_sym()
        print("original", dev0)
        print("symmetrized", s4_deviation(at))
        for i, (s, q) in enumerate(zip(at.get_chemical_symbols(), at.positions)):
            print(i, s, np.round(q, 4))
        print("cell", np.round(at.cell.lengths(), 4))
    else:  # build-only: 구조 점검용
        at, fixed = build_capped()
        for i, (s, q) in enumerate(zip(at.get_chemical_symbols(), at.positions)):
            print(i, s, np.round(q, 3), "fixed" if i in fixed else "")
        print("cell", np.round(at.cell.lengths(), 3))
        for k in SUBS:
            print(k, try_strain(k), np.round(SUBS[k][:2], 4))


if __name__ == "__main__":
    main()
