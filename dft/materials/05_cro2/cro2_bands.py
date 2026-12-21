"""CrO2 밴드 구조 단계 (2026-12-20 사용자 지시: 벌크·변형 벌크·슬랩 전부 밴드까지 계산).

쓰는 법 두 가지:
  1) 다른 스크립트가 scf·nscf 뒤에 bands_stage()를 부른다 (cro2_phase2.job, cro2_phase01.electronic).
  2) python cro2_bands.py --backfill : 이미 끝나 발행된 결과(스크래치는 지워짐)에 밴드를 채워 넣는다.
     벌크는 scf를 다시 돌리고, 슬랩은 '총 자화를 묶은 scf -> 풀어 준 scf'로 발행된 자기 상태를 다시 만든 뒤
     에너지·자화가 발행값과 같은지 확인하고 밴드를 계산한다. 끝나면 보고서에 그림을 넣고 다시 발행, 스크래치 삭제.

입력은 그 결과 폴더의 scf/espresso.pwi 글자를 고쳐 만든다(calculation, K_POINTS 등) -> 원래 계산과 설정이 같다.
<prefix>.EXIT 로 멈추면 종료 코드 75. 끝난 단계는 건너뛰므로 다시 실행하면 이어 간다.
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import re
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from ase.io import read  # noqa: E402

HERE = Path(__file__).resolve().parent
DFT_ROOT = HERE.parents[1]
for p in (str(DFT_ROOT), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

from qe_lab.paths import PSEUDO_DIR, _bin, pw_command  # noqa: E402
from cro2_phase01 import nprocs_now, run  # noqa: E402  (nice 19, OMP_NUM_THREADS=1)

STOP_MARK = "Program stopped by user request"
NOCONV_MARK = "convergence NOT achieved"
RY = 13.605693122994

# 결정 좌표 특수점 (단순 정방/사방 공통). 슬랩은 면내 2차원 점만 쓴다.
_COMMON = {"G": (0, 0, 0), "X": (0.5, 0, 0), "Z": (0, 0, 0.5), "R": (0.5, 0, 0.5), "A": (0.5, 0.5, 0.5)}
PTS_SQ = {**_COMMON, "M": (0.5, 0.5, 0)}                     # a = b
PTS_RECT = {**_COMMON, "S": (0.5, 0.5, 0), "Y": (0, 0.5, 0)}  # a != b (같은 좌표라도 이름을 S로)
KINDS = {
    "bulk_tet": dict(pts=PTS_SQ, path="GXMGZRAZ", ylim=(-8, 5), split=False, note="정방 격자 Γ–X–M–Γ–Z–R–A–Z"),
    "bulk_orc": dict(pts=PTS_RECT, path="GXSYGZRAZ", ylim=(-8, 5), split=False,
                     note="사방 격자(a≠b) Γ–X–S–Y–Γ–Z–R–A–Z. X는 a축(막 법선), Y는 b축 방향"),
    "slab_sq": dict(pts=PTS_SQ, path="GXMG", ylim=(-4, 4), split=True, note="정사각 면내 격자 Γ–X–M–Γ (X = 면내 [100])"),
    "slab_rect": dict(pts=PTS_RECT, path="GXSYG", ylim=(-4, 4), split=True,
                      note="직사각 면내 격자 Γ–X–S–Y–Γ (X = 면내 [010], Y = 면내 [001] = 루틸 c축)"),
}
NPTS_PER_SEG = 20


def stage_done(pwo: Path) -> bool:
    if not pwo.exists():
        return False
    t = pwo.read_text(encoding="utf-8", errors="replace")
    return "JOB DONE" in t and STOP_MARK not in t and NOCONV_MARK not in t


def run_pw(d: Path) -> str:
    n = nprocs_now()
    cmd = pw_command(n).split() + (["-nk", str(n)] if n > 1 else []) + ["-in", "espresso.pwi"]
    run(cmd, d, d / "espresso.pwo")
    txt = (d / "espresso.pwo").read_text(encoding="utf-8", errors="replace")
    if STOP_MARK in txt:
        print(f"  정지 요청으로 멈춤 ({d.name}) — 다음 실행에서 이 단계를 다시 함", flush=True)
        raise SystemExit(75)
    if NOCONV_MARK in txt:
        raise RuntimeError(f"{d}: SCF 수렴 실패")
    return txt


# ---------------------------------------------------------------------------
# 입력 글자 고치기
# ---------------------------------------------------------------------------

def _set(txt: str, block: str, key: str, value: str | None) -> str:
    """&BLOCK 안의 key를 value로 (없으면 넣고, value가 None이면 지운다)."""
    pat = re.compile(rf"^\s*{re.escape(key)}\s*=.*\n", re.M)
    txt = pat.sub("", txt)
    if value is None:
        return txt
    return re.sub(rf"(&{block}\s*\n)", rf"\g<1>   {key} = {value}\n", txt, count=1, flags=re.I)


def _kpoints(txt: str, block: str) -> str:
    new, n = re.subn(r"K_POINTS[^\n]*\n[^\n]*\n", block, txt, count=1)
    if n != 1:
        raise RuntimeError("K_POINTS 줄을 못 찾음")
    return new


def pwi_get(txt: str, key: str) -> str:
    m = re.search(rf"^\s*{key}\s*=\s*'([^']*)'", txt, re.M)
    if not m:
        raise RuntimeError(f"입력에서 {key} 못 찾음")
    return m.group(1)


def localize(src: str) -> str:
    """다른 머신(집컴)에서 만든 입력의 outdir·pseudo_dir을 이 머신 경로로 바꾼다."""
    t = _set(src, "CONTROL", "outdir", f"'{Path.home() / 'dft_scratch' / pwi_get(src, 'prefix')}'")
    return _set(t, "CONTROL", "pseudo_dir", f"'{PSEUDO_DIR}'")


def make_scf(src: str, kgrid: str | None = None, tot_mag: float | None = None, from_file: bool = False) -> str:
    t = _set(src, "CONTROL", "calculation", "'scf'")
    t = _set(t, "CONTROL", "restart_mode", None)
    t = _set(t, "CONTROL", "disk_io", "'low'")
    t = _set(t, "ELECTRONS", "startingpot", "'file'" if from_file else None)
    t = _set(t, "SYSTEM", "tot_magnetization", None if tot_mag is None else f"{tot_mag:g}")
    t = _set(t, "SYSTEM", "nbnd", None)
    if kgrid:
        t = _kpoints(t, f"K_POINTS automatic\n{kgrid}\n")
    return t


def make_bands(src: str, kpts: np.ndarray, nbnd: int | None) -> str:
    t = _set(src, "CONTROL", "calculation", "'bands'")
    t = _set(t, "CONTROL", "restart_mode", None)
    t = _set(t, "CONTROL", "disk_io", "'medium'")
    t = _set(t, "CONTROL", "tprnfor", None)
    t = _set(t, "CONTROL", "tstress", None)
    t = _set(t, "ELECTRONS", "startingpot", None)
    t = _set(t, "SYSTEM", "tot_magnetization", None)
    t = _set(t, "SYSTEM", "nbnd", None if nbnd is None else str(nbnd))
    blk = "K_POINTS crystal\n%d\n" % len(kpts) + "".join(
        f"{k[0]:.10f} {k[1]:.10f} {k[2]:.10f} 1.0\n" for k in kpts)
    return _kpoints(t, blk)


# ---------------------------------------------------------------------------
# 밴드 단계
# ---------------------------------------------------------------------------

def _edges(b: np.ndarray, ef: float) -> dict:
    """경로 위에서 E_F를 가로지르는 띠 수와, E_F 아래 최고·위 최저 에너지(E_F 기준)."""
    cross = int(np.sum((b.min(axis=1) < ef) & (b.max(axis=1) > ef)))
    below = b[b <= ef]
    above = b[b > ef]
    return {"n_crossing": cross,
            "top_below_ef": float(below.max() - ef) if below.size else None,
            "bottom_above_ef": float(above.min() - ef) if above.size else None}


def bands_stage(src_pwi: Path, out: Path, kind: str, ef: float, title: str, nbnd: int | None = None) -> dict:
    """scf 전하밀도가 스크래치에 있는 상태에서 밴드를 계산·그림. 결과 dict (out/bands/bands.json에도 저장)."""
    bd = out / "bands"
    js = bd / "bands.json"
    if js.exists():
        return json.loads(js.read_text(encoding="utf-8"))
    K = KINDS[kind]
    src = src_pwi.read_text(encoding="utf-8")
    prefix, outdir = pwi_get(src, "prefix"), pwi_get(src, "outdir")
    at = read(str(src_pwi), format="espresso-in")
    path = K["path"]
    bp = at.cell.bandpath(path, npoints=NPTS_PER_SEG * (len(path) - 1) + 1,
                          special_points={k: np.array(v, float) for k, v in K["pts"].items()}, pbc=at.pbc)
    kpts = np.asarray(bp.kpts)
    x, sx, labels = bp.get_linear_kpoint_axis()
    bd.mkdir(parents=True, exist_ok=True)
    if not stage_done(bd / "espresso.pwo"):
        (bd / "espresso.pwi").write_text(make_bands(src, kpts, nbnd), encoding="utf-8")
        run_pw(bd)
    for ispin, tag in ((1, "up"), (2, "dw")):
        if (bd / f"bands_{tag}.dat.gnu").exists():
            continue
        (bd / f"bandsx_{tag}.in").write_text(
            f"&BANDS\n  prefix='{prefix}'\n  outdir='{outdir}'\n  filband='{bd / f'bands_{tag}.dat'}'\n"
            f"  spin_component={ispin}\n  lsym=.false.\n/\n", encoding="utf-8")
        run([str(_bin("bands.x")), "-in", f"bandsx_{tag}.in"], bd, bd / f"bandsx_{tag}.out")
    nks = len(kpts)
    raw = {t: np.loadtxt(bd / f"bands_{t}.dat.gnu") for t in ("up", "dw")}
    bu = raw["up"][:, 1].reshape(-1, nks)
    bw = raw["dw"][:, 1].reshape(-1, nks)

    lo, hi = K["ylim"]
    if K["split"]:
        fig, axes = plt.subplots(1, 2, figsize=(11, 6), sharey=True)
        sets = [(axes[0], bu, "#b8332a", "spin up (majority)"), (axes[1], bw, "#3a6ea5", "spin down (minority)")]
    else:
        fig, ax0 = plt.subplots(figsize=(9, 6))
        sets = [(ax0, bu, "#b8332a", "spin up (majority)"), (ax0, bw, "#3a6ea5", "spin down (minority)")]
        axes = [ax0]
    for ax, b, col, lab in sets:
        ls = "--" if (not K["split"] and col == "#3a6ea5") else "-"
        for i in range(b.shape[0]):
            if b[i].max() - ef < lo - 0.5 or b[i].min() - ef > hi + 0.5:
                continue
            ax.plot(x, b[i] - ef, color=col, lw=0.8, ls=ls)
        if K["split"]:
            ax.set_title(lab)
    for ax in axes:
        for v in sx:
            ax.axvline(v, color="#ccc", lw=0.7)
        ax.axhline(0, color="green", ls="--", lw=0.8)
        ax.set_xticks(sx)
        ax.set_xticklabels([s.replace("G", "Γ") for s in labels])
        ax.set_xlim(x[0], x[-1])
        ax.set_ylim(lo, hi)
    axes[0].set_ylabel("E − E$_F$ (eV)")
    if not K["split"]:
        axes[0].legend(handles=[plt.Line2D([0], [0], color="#b8332a", label="spin up (majority)"),
                                plt.Line2D([0], [0], color="#3a6ea5", ls="--", label="spin down (minority)")],
                       fontsize=9, loc="lower right")
    # 그림 글꼴(DejaVu)에 한글이 없다 -> 한글 제목이면 폴더 이름으로 대신한다
    fig.suptitle(title if title.isascii() else f"CrO2 {out.name} - bands ({K['path']})")
    fig.tight_layout()
    fig.savefig(out / "bands.png", dpi=140)
    plt.close(fig)

    info = {"kind": kind, "path": path, "path_note": K["note"], "n_kpoints": int(nks),
            "n_bands": int(bu.shape[0]), "efermi_used": ef,
            "up": _edges(bu, ef), "dw": _edges(bw, ef),
            "created": f"{dt.datetime.now():%Y-%m-%d %H:%M}"}
    js.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return info


MARK_A, MARK_B = "<!--bands-begin-->", "<!--bands-end-->"


def bands_html(info: dict) -> str:
    def side(name: str, e: dict) -> str:
        if e["n_crossing"]:
            return f"{name}: 경로 위에서 E_F를 가로지르는 띠 {e['n_crossing']}개(금속성)"
        a, b = e["top_below_ef"], e["bottom_above_ef"]
        rng = f"{a:+.2f} ~ {b:+.2f} eV" if a is not None and b is not None else "—"
        return f"{name}: 경로 위에서 E_F를 가로지르는 띠 없음(E−E_F = {rng} 구간이 비어 있음)"
    return (f"{MARK_A}<h2>밴드 구조</h2><p><img src=\"bands.png\" style=\"max-width:900px;width:100%\"></p>"
            f"<p>경로: {html.escape(info['path_note'])}. k점 {info['n_kpoints']}개, 띠 {info['n_bands']}개, "
            f"에너지 기준 E_F = {info['efermi_used']:.4f} eV(조밀한 k 격자 nscf 값).<br>"
            f"{side('다수 스핀(↑)', info['up'])}<br>{side('소수 스핀(↓)', info['dw'])}.<br>"
            f"주의: 이 판정은 그린 경로 위의 k점만 본 것이다. 반금속 여부의 기준은 전체 브릴루앙 영역을 적분한 DOS다.</p>"
            f"{MARK_B}")


def add_to_report(report: Path, info: dict) -> None:
    if not report.exists():
        return
    t = report.read_text(encoding="utf-8")
    t = re.sub(re.escape(MARK_A) + ".*?" + re.escape(MARK_B), "", t, flags=re.S)
    blk = bands_html(info)
    t = t.replace("</body>", blk + "\n</body>") if "</body>" in t else t + blk
    report.write_text(t, encoding="utf-8")


# ---------------------------------------------------------------------------
# 이미 끝난 결과에 채워 넣기
# ---------------------------------------------------------------------------

BACKFILL = [  # (결과 폴더, 발행 이름, 밴드 종류, 슬랩의 이완용 k 격자)
    ("phase01/relax_u0", "04_bulk_relax_u0", "bulk_tet", None),
    ("phase01/relax_u0.5", "04_bulk_relax_u0.5", "bulk_tet", None),
    ("phase01/relax_u1", "04_bulk_relax_u1", "bulk_tet", None),
    ("phase01/strain_001_f100", "05_strain_TiO2-001_f100_u0", "bulk_tet", None),
    ("phase01/strain_001_f50", "05_strain_TiO2-001_f50_u0", "bulk_tet", None),
    ("phase01/strain_100_f100", "05_strain_TiO2-100_f100_u0", "bulk_orc", None),
    ("phase01/strain_100_f50", "05_strain_TiO2-100_f50_u0", "bulk_orc", None),
    ("phase2/s001_n1", "06_slab_TiO2-001_n1_u0", "slab_sq", "4 4 1  0 0 0"),
    ("phase2/s001_n2", "06_slab_TiO2-001_n2_u0", "slab_sq", "4 4 1  0 0 0"),
    ("phase2/s100_n1", "06_slab_TiO2-100_n1_u0", "slab_rect", "4 6 1  0 0 0"),   # 집컴에서 계산, 12/21 가져옴
]
BULK_NBND = 40


def backfill_one(rel: str, pub: str, kind: str, kgrid_relax: str | None, publish: bool) -> None:
    out = HERE / rel
    sj = out / "summary.json"
    src_pwi = out / "scf" / "espresso.pwi"
    if not sj.exists() or not src_pwi.exists():
        print(f"[skip] {rel}: summary.json 또는 scf 입력 없음", flush=True)
        return
    r = json.loads(sj.read_text(encoding="utf-8"))
    if "bands" in r and (out / "bands.png").exists():
        print(f"[skip] {rel}: 밴드 이미 있음", flush=True)
        return
    print(f"[start] {rel} {dt.datetime.now():%F %T} nprocs={nprocs_now()}", flush=True)
    slab = kind.startswith("slab")
    ref = r["scf"] if slab else r["fm"]
    ef = r.get("efermi_nscf") if slab else r["dos"].get("efermi_nscf")
    ef = ef if ef is not None else ref["efermi"]
    src = localize(src_pwi.read_text(encoding="utf-8"))
    scratch = Path(pwi_get(src, "outdir"))
    bd = out / "bands"
    chk = bd / "state_check.json"
    if not chk.exists():
        if slab and not stage_done(bd / "scf" / "espresso.pwo"):
            # 발행된 자기 상태를 다시 만든다: 총 자화를 발행값(정수로 반올림)에 묶은 scf -> 풀어 준 scf
            d = bd / "fsm"
            if not stage_done(d / "espresso.pwo"):
                d.mkdir(parents=True, exist_ok=True)
                (d / "espresso.pwi").write_text(
                    make_scf(src, kgrid=kgrid_relax, tot_mag=float(round(ref["total_mag"]))), encoding="utf-8")
                run_pw(d)
        d = bd / "scf"
        if not stage_done(d / "espresso.pwo"):
            d.mkdir(parents=True, exist_ok=True)
            (d / "espresso.pwi").write_text(make_scf(src, from_file=slab), encoding="utf-8")
            run_pw(d)
        txt = (d / "espresso.pwo").read_text(encoding="utf-8", errors="replace")
        e = float(re.findall(r"^!\s+total energy\s*=\s*(-?\d+\.\d+)", txt, re.M)[-1])
        m = float(re.findall(r"total magnetization\s*=\s*(-?\d+\.\d+)", txt)[-1])
        de = (e - ref["energy_ry"]) * RY * 1000
        ok = abs(de) < 5.0 and abs(m - ref["total_mag"]) < 0.05
        state = {"energy_ry": e, "total_mag": m, "published_energy_ry": ref["energy_ry"],
                 "published_total_mag": ref["total_mag"], "dE_meV": de, "same_state": ok}
        chk.write_text(json.dumps(state, indent=2), encoding="utf-8")
    state = json.loads(chk.read_text(encoding="utf-8"))
    print(f"  상태 확인: E 차이 {state['dE_meV']:+.2f} meV, 자화 {state['total_mag']} (발행 {state['published_total_mag']})"
          f" -> {'같은 상태' if state['same_state'] else '다른 상태!'}", flush=True)
    if not state["same_state"]:
        print(f"[fail] {rel}: 다시 만든 scf가 발행된 상태와 다르다 — 밴드를 만들지 않음. 직접 확인 필요", flush=True)
        return
    title = re.search(r"<title>(.*?)</title>", (out / "report.html").read_text(encoding="utf-8"), re.S)
    title = html.unescape(title.group(1)) if title else rel
    info = bands_stage(bd / "scf" / "espresso.pwi", out, kind, ef, title + " — bands",
                       nbnd=None if slab else BULK_NBND)
    info["state_check"] = state
    r["bands"] = info
    sj.write_text(json.dumps(r, ensure_ascii=False, indent=2), encoding="utf-8")
    add_to_report(out / "report.html", info)
    if publish:
        from qe_lab.publish import print_links, publish_and_get_links
        print_links(publish_and_get_links("CrO2", pub, out, title))
    if scratch.name and scratch.parent.name == "dft_scratch":
        shutil.rmtree(scratch, ignore_errors=True)   # 이 채워 넣기가 만든 스크래치만
    print(f"[done] {rel} {dt.datetime.now():%F %T} 띠 교차 ↑{info['up']['n_crossing']} ↓{info['dw']['n_crossing']}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backfill", action="store_true")
    ap.add_argument("--only")
    ap.add_argument("--no-publish", action="store_true")
    args = ap.parse_args()
    if not args.backfill:
        ap.error("--backfill 필요")
    for rel, pub, kind, kg in BACKFILL:
        if args.only and Path(rel).name not in args.only.split(","):
            continue
        try:
            backfill_one(rel, pub, kind, kg, publish=not args.no_publish)
        except SystemExit:
            raise
        except Exception as e:  # noqa: BLE001  한 항목 실패가 나머지를 막지 않게
            print(f"[error] {rel}: {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
