"""Cr2O: 이완이 끝난 try에서 밴드 구조 계산 + 보기 좋은 구조 그림.

2026-12-09 사용자 지적: "real space 그림이 이상하고 밴드가 안 나왔다".
- 원래 그림(structure_side.png)은 1x1 셀 하나를 ASE 기본 렌더러로 옆에서 찍어 원자가 셀 밖으로
  삐져나오고 진공만 크게 보였다 → 위·옆 두 방향, 3x3 반복, 스핀 방향 표시로 다시 그린다.
- run_cr2o.py는 scf/relax만 하고 밴드 단계가 없었다 → 여기서 추가.

방법: outputs/<try>/espresso.pwi(원 계산 설정 그대로: U, 쌍극자 보정, smearing ...)를 읽고
원자 좌표·셀만 이완 끝 구조(espresso.pwo 마지막)로 바꿔 scf → bands(Y–Γ–X–M–Γ) → bands.x(up, down).
알터자성 지문: Γ–X와 Γ–Y에서 업/다운이 서로 뒤바뀌어 갈라지고, Γ–M에서는 겹친다.

실행 (WSL):
  python cr2o_bands.py --figs-only                 # 모든 try 구조 그림만 다시 그림
  python cr2o_bands.py --try 01_free_afm_vcrelax   # 밴드 계산 + 발행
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

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from ase.io import read as ase_read  # noqa: E402

HERE = Path(__file__).resolve().parent
DFT_ROOT = HERE.parents[1]
if str(DFT_ROOT) not in sys.path:
    sys.path.insert(0, str(DFT_ROOT))
from qe_lab.paths import _bin, pw_command, scratch_dir  # noqa: E402
from qe_lab.publish import print_links, publish_and_get_links  # noqa: E402

OUT = HERE / "outputs"
# 2D 정사각 BZ 경로 (crystal 좌표). 마지막 숫자 = 다음 점까지 점 개수
KPATH = [("Y", (0.0, 0.5, 0.0), 30), ("Γ", (0.0, 0.0, 0.0), 30), ("X", (0.5, 0.0, 0.0), 30),
         ("M", (0.5, 0.5, 0.0), 42), ("Γ", (0.0, 0.0, 0.0), 1)]
COLORS = {"Sr": "#3fae5a", "Ti": "#9aa7b8", "O": "#e03131", "Cr_up": "#f08c00", "Cr_dn": "#5f3dc4"}
RADII = {"Sr": 0.95, "Ti": 0.62, "O": 0.48, "Cr": 0.62}


# ---------------------------------------------------------------- 입력/출력 읽기
def species_labels(pwi: str) -> list[str]:
    block = pwi.split("ATOMIC_POSITIONS")[1].split("\n", 1)[1]
    labs = []
    for line in block.splitlines():
        t = line.split()
        if len(t) < 4 or not re.match(r"^[A-Z][a-z]?\d*$", t[0]):
            break
        labs.append(t[0])
    return labs


def final_moments(pwo: str, nat: int) -> list[float]:
    blk = pwo.split("Magnetic moment per site")[-1]
    mags = [float(x) for x in re.findall(r"magn=\s*(-?\d+\.\d+)", blk)[:nat]]
    return mags if len(mags) == nat else [0.0] * nat


def replace_block(text: str, card: str, new_body: str) -> str:
    """CARD 헤더 줄부터 다음 빈 줄 전까지를 new_body로 교체."""
    pat = re.compile(rf"^{card}[^\n]*\n(?:[^\n]+\n)*", re.M)
    return pat.sub(lambda _: new_body, text, count=1)


def set_param(text: str, key: str, value: str | None) -> str:
    pat = re.compile(rf"^\s*{key}\s*=.*\n", re.M)
    if value is None:
        return pat.sub("", text)
    if pat.search(text):
        return pat.sub(f"   {key} = {value}\n", text, count=1)
    return text


# ---------------------------------------------------------------- 구조 그림
def draw_structure(atoms, labels, moms, path: Path, title: str) -> None:
    pos = atoms.positions
    cell = atoms.cell.array
    a, b = cell[0], cell[1]
    zmin, zmax = pos[:, 2].min(), pos[:, 2].max()

    def style(i):
        el = re.sub(r"\d", "", labels[i])
        if el == "Cr":
            col = COLORS["Cr_up"] if moms[i] >= 0 else COLORS["Cr_dn"]
        else:
            col = COLORS.get(el, "#888")
        return el, col, RADII.get(el, 0.6)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.6), gridspec_kw={"width_ratios": [1, 1.25]})
    # 위에서 본 그림: 3x3 반복, 높이 순으로 그려 위층이 위에 오게
    items = []
    ztop_cut = zmax - 3.3  # 슬랩이면 막 + 바로 아래 TiO2 층만 (깊은 Sr이 덮지 않게)
    for n1 in range(-1, 2):
        for n2 in range(-1, 2):
            for i in range(len(atoms)):
                if pos[i, 2] < ztop_cut:
                    continue
                p = pos[i] + n1 * a + n2 * b
                items.append((p[2], p[0], p[1], i))
    items.sort()
    for z, x, y, i in items:
        el, col, r = style(i)
        alpha = 0.7 + 0.3 * (z - zmin) / max(zmax - zmin, 1e-6)
        ax1.add_patch(plt.Circle((x, y), r * 0.8, color=col, alpha=alpha, ec="k", lw=0.4))
        if el == "Cr":
            ax1.text(x, y, "↑" if moms[i] >= 0 else "↓", ha="center", va="center", fontsize=9, color="w", weight="bold")
    o = np.zeros(3)
    corners = np.array([o, a, a + b, b, o])
    ax1.plot(corners[:, 0], corners[:, 1], "k--", lw=1)
    ax1.set_xlim(-a[0] * 1.1, a[0] * 2.1); ax1.set_ylim(-b[1] * 1.1, b[1] * 2.1)
    ax1.set_aspect("equal")
    ax1.set_title("위에서 본 모습 (3×3, 점선 = 계산 셀)" + (" — 막 + 맨 위 TiO₂층" if len(atoms) > 3 else ""))
    ax1.set_xlabel("x (Å)"); ax1.set_ylabel("y (Å)")

    # 옆에서 본 그림: 축 방향이나 [110]에서 보면 막의 O·Cr↑·Cr↓ 중 둘이 늘 겹친다.
    # 그래서 y 방향으로 보되 뒤쪽 줄을 옆으로 비껴 그리는 사투영(h = x − 0.4·y)을 쓴다.
    items = []
    k = 0.4
    for n1 in range(-1, 3):
        for i in range(len(atoms)):
            p = pos[i] + n1 * a
            y = p[1] % b[1]
            items.append((-y, p[0] - k * y, p[2], i))
    items.sort()
    for _, h, z, i in items:
        el, col, r = style(i)
        ax2.add_patch(plt.Circle((h, z), r * 0.8, color=col, ec="k", lw=0.4))
        if el == "Cr":
            ax2.text(h, z, "↑" if moms[i] >= 0 else "↓", ha="center", va="center", fontsize=9, color="w", weight="bold")
    ax2.set_xlim(-0.2 * a[0], 2.0 * a[0]); ax2.set_ylim(zmin - 1.6, zmax + 1.6)
    ax2.set_aspect("equal"); ax2.set_title("옆에서 본 모습 (y 방향, 뒤 줄을 비껴 그림 · 진공 생략)")
    ax2.set_xlabel("x (Å)"); ax2.set_ylabel("z (Å)")

    present = []
    for i in range(len(atoms)):
        el, col, _ = style(i)
        key = (f"Cr {'↑' if moms[i] >= 0 else '↓'}" if el == "Cr" else el)
        if key not in [k for k, _ in present]:
            present.append((key, col))
    handles = [plt.Line2D([0], [0], marker="o", ls="", ms=11, mfc=c, mec="k", label=k) for k, c in present]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def load_try(try_name: str):
    d = OUT / try_name
    pwi = (d / "espresso.pwi").read_text(encoding="utf-8")
    pwo = (d / "espresso.pwo").read_text(encoding="utf-8", errors="replace")
    atoms = ase_read(str(d / "espresso.pwo"), index=-1)
    labels = species_labels(pwi)
    moms = final_moments(pwo, len(atoms))
    return d, pwi, pwo, atoms, labels, moms


def redraw_all() -> list[Path]:
    from matplotlib import font_manager
    done = []
    for d in sorted(p for p in OUT.iterdir() if (p / "espresso.pwo").exists()):
        try:
            _, _, _, atoms, labels, moms = load_try(d.name)
        except Exception as e:  # noqa: BLE001
            print(f"skip {d.name}: {e}")
            continue
        draw_structure(atoms, labels, moms, d / "structure_side.png", f"Cr$_2$O — {d.name}")
        done.append(d / "structure_side.png")
        print("drew", d.name)
    return done


# ---------------------------------------------------------------- 밴드
def run(cmd: list[str], cwd: Path, log: Path) -> None:
    with log.open("w", encoding="utf-8") as fh:
        subprocess.run(cmd, cwd=str(cwd), stdout=fh, stderr=subprocess.STDOUT, check=True)


def bands(try_name: str, nprocs: int, publish: bool, plot_only: bool) -> None:
    src, pwi, pwo, atoms, labels, moms = load_try(try_name)
    out = HERE / "outputs_bands" / try_name
    out.mkdir(parents=True, exist_ok=True)
    prefix = f"cr2o_bands_{try_name}"
    scr = scratch_dir(prefix)

    cell_txt = "CELL_PARAMETERS angstrom\n" + "".join(
        f"{v[0]:.10f} {v[1]:.10f} {v[2]:.10f}\n" for v in atoms.cell.array)
    pos_txt = "ATOMIC_POSITIONS angstrom\n" + "".join(
        f"{lab} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}\n" for lab, p in zip(labels, atoms.positions))
    base = replace_block(pwi, "CELL_PARAMETERS", cell_txt)
    base = replace_block(base, "ATOMIC_POSITIONS", pos_txt)
    base = set_param(base, "outdir", f"'{scr}'")
    base = set_param(base, "prefix", f"'{prefix}'")
    for k in ("nstep", "etot_conv_thr", "forc_conv_thr", "tstress", "tprnfor"):
        base = set_param(base, k, None)
    # relax용 이온/셀 namelist 내용은 scf/bands에서 무시되지만 깔끔하게 비운다
    base = re.sub(r"&IONS.*?\n/\n", "&IONS\n/\n", base, flags=re.S)
    base = re.sub(r"&CELL.*?\n/\n", "&CELL\n/\n", base, flags=re.S)

    scf_in = set_param(base, "calculation", "'scf'")
    if len(atoms) > 3:
        # 슬랩(쌍극자 보정)은 처음부터 scf를 돌리면 전하가 크게 출렁인다(12/9 T1: 71회 반복 후에도 42 Ry).
        # 섞기를 더 조심스럽게: beta 0.3→0.1, 기록 8→12, 최대 반복 400.
        scf_in = set_param(scf_in, "mixing_beta", "0.1")
        scf_in = set_param(scf_in, "electron_maxstep", "400")
        scf_in = scf_in.replace("&ELECTRONS\n", "&ELECTRONS\n   mixing_ndim = 12\n", 1)
    nks_line = re.findall(r"number of Kohn-Sham states=\s*(\d+)", pwo)
    nbnd = int(nks_line[-1]) + 10 if nks_line else None
    kp = "K_POINTS crystal_b\n" + f"{len(KPATH)}\n" + "".join(
        f"{k[0]:.4f} {k[1]:.4f} {k[2]:.4f} {n}\n" for _, k, n in KPATH)
    bands_in = set_param(base, "calculation", "'bands'")
    bands_in = replace_block(bands_in, "K_POINTS", kp)
    if nbnd:
        bands_in = bands_in.replace("&SYSTEM\n", f"&SYSTEM\n   nbnd = {nbnd}\n", 1)
    (out / "scf.in").write_text(scf_in, encoding="utf-8")
    (out / "bands.in").write_text(bands_in, encoding="utf-8")

    pw = shlex.split(pw_command(nprocs)) + ["-nk", str(nprocs)]
    if not plot_only:
        print(f"[{try_name}] scf ...", flush=True)
        run(pw + ["-in", "scf.in"], out, out / "scf.out")
        print(f"[{try_name}] bands ...", flush=True)
        run(pw + ["-in", "bands.in"], out, out / "bands.out")
        for ispin, tag in [(1, "up"), (2, "dw")]:
            f = out / f"bandsx_{tag}.in"
            f.write_text(f"&BANDS\n  prefix='{prefix}'\n  outdir='{scr}'\n  filband='bands_{tag}.dat'\n"
                         f"  spin_component={ispin}\n  lsym=.false.\n/\n", encoding="utf-8")
            run([str(_bin("bands.x")), "-in", f.name], out, out / f"bandsx_{tag}.out")

    scf_out = (out / "scf.out").read_text(encoding="utf-8", errors="replace")
    ef = float(re.findall(r"the Fermi energy is\s+(-?\d+\.\d+)\s+ev", scf_out)[-1])
    tot = re.findall(r"total magnetization\s+=\s+(-?\d+\.\d+)", scf_out)
    ru, rd = np.loadtxt(out / "bands_up.dat.gnu"), np.loadtxt(out / "bands_dw.dat.gnu")
    x = np.unique(ru[:, 0])
    nk = len(x)
    nb = len(ru) // nk
    bu, bd = ru[:, 1].reshape(nb, nk) - ef, rd[:, 1].reshape(nb, nk) - ef
    idx = np.cumsum([0] + [n for _, _, n in KPATH[:-1]])
    tick_x = x[idx]
    tick_l = [k[0] for k in KPATH]

    def seg_split(i0, i1, win=2.0):
        best = 0.0
        for b in range(nb):
            u, dd = bu[b, i0:i1 + 1], bd[b, i0:i1 + 1]
            m = (np.abs(u) < win) | (np.abs(dd) < win)
            if m.any():
                best = max(best, float(np.max(np.abs(u[m] - dd[m]))))
        return round(best, 3)

    segs = {f"{tick_l[j]}–{tick_l[j+1]}": seg_split(idx[j], idx[j + 1]) for j in range(len(idx) - 1)}
    # X에서 업 띠와 Y에서 다운 띠가 같은지 (알터자성 대칭: C4 회전이 스핀을 뒤집음)
    iX, iY = idx[2], idx[0]
    near = lambda arr: arr[np.abs(arr) < 2.0]  # noqa: E731
    sym_dev = float(np.max(np.abs(np.sort(bu[:, iX]) - np.sort(bd[:, iY])))) if nb else None

    fig, ax = plt.subplots(figsize=(9, 6))
    for bb in range(nb):
        ax.plot(x, bu[bb], color="#d9480f", lw=1.0)
        ax.plot(x, bd[bb], color="#1c7ed6", lw=1.0, ls="--")
    for t in tick_x:
        ax.axvline(t, color="#ccc", lw=0.7)
    ax.axhline(0, color="green", ls="--", lw=0.8)
    ax.set_xticks(tick_x); ax.set_xticklabels(tick_l)
    ax.set_xlim(x[0], x[-1]); ax.set_ylim(-4, 3)
    ax.set_ylabel("E - E$_F$ (eV)")
    ax.set_title(f"Cr$_2$O — {try_name}: spin-resolved bands")
    ax.legend(handles=[plt.Line2D([0], [0], color="#d9480f", label="spin up"),
                       plt.Line2D([0], [0], color="#1c7ed6", ls="--", label="spin down")], loc="lower right")
    fig.tight_layout(); fig.savefig(out / "bands.png", dpi=140); plt.close(fig)
    draw_structure(atoms, labels, moms, out / "structure.png", f"Cr$_2$O — {try_name} (이완 끝 구조)")

    rows = "".join(f"<tr><td>{k}</td><td>{v:.3f}</td></tr>" for k, v in segs.items())
    html = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"/>
<title>Cr2O 밴드 — {try_name}</title><style>body{{font-family:'Malgun Gothic',sans-serif;margin:28px;color:#111;
line-height:1.6;max-width:1100px}}img{{max-width:100%;border:1px solid #ddd;border-radius:8px;margin:8px 0}}
table{{border-collapse:collapse}}td,th{{border:1px solid #ccc;padding:4px 10px}}
.box{{border-left:4px solid #4c78a8;background:#f6f8fb;padding:12px 16px;margin:12px 0}}</style></head><body>
<h1>Cr<sub>2</sub>O 스핀 분해 밴드 구조 — {try_name}</h1>
<div class="box">원 계산(<code>outputs/{try_name}</code>)의 입력 설정을 그대로 쓰고 이완이 끝난 구조로 scf → bands(Y–Γ–X–M–Γ).
E<sub>F</sub> = {ef:.3f} eV, 총 자화 {tot[-1] if tot else '?'} μB/셀.</div>
<img src="bands.png" alt="bands"/>
<h3>구간별 최대 스핀 갈라짐 (E<sub>F</sub> ±2 eV)</h3>
<table><tr><th>구간</th><th>max |E↑−E↓| (eV)</th></tr>{rows}</table>
<div class="box">알터자성(d파)이라면 Γ–X와 Γ–Y에서 크게 갈라지되 부호가 반대(X의 업 띠 = Y의 다운 띠),
Γ–M에서는 업·다운이 겹친다. X의 업 띠와 Y의 다운 띠 차이(전체 띠 최대): {sym_dev:.3f} eV
(0에 가까우면 회전 대칭이 스핀을 뒤집는 알터자성 관계가 유지, 크면 기판 등으로 그 대칭이 깨진 것).</div>
<img src="structure.png" alt="structure"/>
</body></html>"""
    (out / "report.html").write_text(html, encoding="utf-8")
    summ = {"try": try_name, "efermi": ef, "total_mag": float(tot[-1]) if tot else None,
            "max_split_by_segment_eV": segs, "X_up_vs_Y_down_max_dev_eV": sym_dev}
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False, indent=1))
    if publish:
        n = {"01_free_afm_vcrelax": "09_bands_free_afm", "03_free_afm_a3905": "10_bands_free_afm_a3905",
             "05_sto_T1_afm": "11_bands_sto_T1_afm"}.get(try_name, f"{try_name}_bands")
        links = publish_and_get_links("Cr2O", n, out, f"Cr2O 스핀 분해 밴드 ({try_name} 이완 구조), "
                                                     f"구간별 최대 갈라짐 {segs}")
        print_links(links)


def main() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    from matplotlib import font_manager
    for f in ("/mnt/c/Windows/Fonts/malgun.ttf", r"C:\Windows\Fonts\malgun.ttf"):
        if os.path.exists(f):
            font_manager.fontManager.addfont(f)
    plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    ap = argparse.ArgumentParser()
    ap.add_argument("--try", dest="try_name")
    ap.add_argument("--nprocs", type=int, default=6)
    ap.add_argument("--figs-only", action="store_true")
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--no-publish", action="store_true")
    a = ap.parse_args()
    if a.figs_only:
        redraw_all()
        return
    bands(a.try_name, a.nprocs, not a.no_publish, a.plot_only)


if __name__ == "__main__":
    main()
