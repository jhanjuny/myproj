"""문서 1의 4장: Cr2O/STO(001) 계면 DFT 결과 (outputs/*/results.json에서 자동 집계)."""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT_ROOT = Path("D:/ml/projects/myproj/.claude/worktrees/dft-calculation-7227da/dft/materials/04_cr2o/outputs")
FIG_DIR = Path(__file__).resolve().parent / "figs"
FIG_DIR.mkdir(exist_ok=True)
NAS_UNC = "//100.114.91.97/research/학부연구생/코드/DFT/Cr2O"

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

# 흡착에너지 기준: 03 이완 구조를 슬랩과 같은 k 8x8x1로 다시 계산한 단일점 (12x12x1 값보다 0.012 eV 높음).
# 원자료: outputs/03_free_afm_a3905/k8_singlepoint/
E_FREE_K8 = -5338.483457797364

INTERP: dict = {
    "paragraphs": [
        "적층 위치와 결합. TiO2 종단 STO(001) 위에서는 T1이 가장 안정하다. Cr2O의 O가 표면 Ti 바로 위 2.26 Å에 앉아 "
        "페로브스카이트의 꼭짓점 산소 자리를 채우고, 아래쪽 Cr(Cr2)이 표면 O와 2.28 Å로 결합한다(1x1 셀당 결합 2개). "
        "흡착 에너지는 Cr2O 단위식(1x1 셀)당 -0.52 eV, 면적당 약 0.55 J/m^2다. T2(막의 O가 빈자리 위)는 Cr-표면 O "
        "결합 1개(2.24 Å)만 남아 0.07 eV/셀 높고, T3(막의 O가 표면 O 위)는 3 Å 안에 막-기판 결합이 하나도 없어 "
        "0.34 eV/셀 높다 — T3은 사실상 배제된다. T1과 T2의 차이는 600 °C의 열에너지(kT 약 0.075 eV)와 비슷하므로, "
        "작은 섬이 핵생성하는 단계에서는 두 배치가 섞여 반 셀 어긋난 도메인 경계가 생길 수 있다. 섬이 커지면 차이가 "
        "셀 수만큼 커지므로 큰 도메인은 T1로 정렬될 것으로 본다(추론).",
        "버클링. 세 배치 모두 버클링이 남는다. a = 3.905 Å 자유 단층의 h = 0.67 Å가 T1에서는 0.39 Å로 줄고, "
        "T2는 0.68 Å로 그대로, T3은 0.93 Å로 커진다. 기판 쪽 Cr(Cr2)은 TiO2면 위 2.41~2.57 Å에 머물고, 위쪽 "
        "Cr(Cr1)이 높이를 바꿔 차이를 흡수한다. 즉 기판은 Cr2O를 평평하게 펴지 않는다.",
        "자기 바닥상태와 전하 이동. 기판 위에서도 Neel AFM이 바닥상태다. FM보다 Cr당 0.32 eV(T1), 0.17 eV(T2), "
        "0.27 eV(T3) 낮다(자유 단층 0.30 eV). FM은 AFM 구조에서 스핀만 바꾼 단일점이라 실제 차이는 이보다 조금 "
        "작을 수 있지만 순서가 바뀔 크기는 아니다. Cr의 d 점유수(ortho-atomic)는 자유 단층(Cr당 4.56)과 0.1 이내로 "
        "같고, Ti 모멘트는 0.06 uB 이하다 — 이 계산에서는 계면 전하 이동이나 Ti3+ 국소화가 보이지 않는다.",
        "알터자성. 기판 위에서는 알터자성의 '정확한 상쇄'가 깨진다. 자유 단층에서는 두 Cr을 서로 바꾸는 대칭(90° 회전과 "
        "위아래 뒤집기의 조합)이 있어 up(X) = down(Y)가 0.000 eV로 성립하고 순자화가 정확히 0이었다. 기판은 위아래 "
        "뒤집기를 없애고 한쪽 Cr만 표면 O와 결합시켜 두 Cr을 서로 다른 자리로 만든다. 그 결과 모멘트가 3.25 / -3.04 uB(T1)로 "
        "달라지고 순자화 0.17 uB/셀이 생기며, up(X)와 down(Y)가 최대 0.50 eV(T1), 0.42 eV(T2), 0.23 eV(T3) 어긋난다. "
        "엄밀히 분류하면 기판 위 단층은 알터자성체가 아니라 순자화가 작은 페리자성 금속이다. 다만 X점의 큰 스핀 분열"
        "(T1 1.30 eV, 자유 단층 1.98 eV)은 남아 있어, 스핀 분열 밴드라는 성질 자체는 상당 부분 유지된다.",
        "실험에 주는 함의. (1) TiO2 단일 종단이 전제다 — 가장 안정한 T1의 결합(막 O-Ti, Cr-표면 O)은 TiO2면에서만 "
        "성립하며 SrO 종단은 계산하지 않았다(2.1절 전처리가 필수인 이유가 하나 더 생김). (2) '기판 위 단층 = 알터자성체'라는 "
        "주장은 그대로 성립하지 않는다. 측정 목표는 X, Y 방향의 스핀 분열 크기와 순자화 크기로 잡는 편이 맞다. 스핀 분해 "
        "없는 ARPES로도 X와 Y 스펙트럼이 같은지 비교할 수 있지만, 위·아래 Cr의 역할이 바뀐 90° 회전 도메인이 섞이면 "
        "평균되어 같아 보일 수 있다. (3) 본 계산의 자유 단층 격자(3.959 Å) 기준으로 STO 위 막은 1.4 % 압축된 상태다"
        "(논문 격자 3.91 Å 기준으로는 0.13 %).",
    ],
    "caveats": [
        "U(Cr 3d) = 3.5 eV 한 값만 썼다. 모멘트와 스핀 분열 크기는 U에 따라 달라지며 U 스캔은 하지 않았다.",
        "기판은 STO 2 단위포(아래 SrO+TiO2 고정)로 얇고, Ti에는 U를 넣지 않아 Ti3+ 국소화 경향은 과소평가될 수 있다. "
        "SrO 종단은 계산하지 않았다.",
        "1x1 셀에서 고대칭 적층 3곳만 비교했다. 재구성, 산소 빈자리, 계단, 도메인 경계는 없다. T3은 T1 이완 구조에서 막만 "
        "(1/2, 0) 옮겨 시작했으므로 다른 국소 최소점이 있을 수 있다.",
        "FM 에너지는 구조를 다시 이완하지 않은 단일점이라 E(FM) - E(AFM)은 상한값이다.",
        "알터자성 판정은 X, Y 두 점의 고유값만 비교했다(브릴루앙 영역 전체 밴드, 스핀궤도 결합은 없음).",
        "0 K 총에너지 비교다. 성장 온도의 운동학과 산소 화학 퍼텐셜(Cr2O가 Cr + Cr2O3로 갈라지지 않는지)은 다루지 않았다 — "
        "실제로 단층이 생길지는 이 계산으로 답할 수 없다.",
        "흡착 에너지의 자유 단층 기준값은 슬랩과 같은 k 8x8x1로 다시 계산한 단일점을 썼다(12x12x1 값과 0.012 eV 차이).",
        "T1, T2는 11/19에 중단된 계산을 12/8에 마지막 구조에서 이어 돌렸다(BFGS 기록은 새로 시작). 세 배치 모두 최종 힘이 "
        "수렴 기준 이하다.",
    ],
}


def load(name: str) -> dict | None:
    p = OUT_ROOT / name / "results.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def zone_edge(name: str) -> dict | None:
    """espresso.pwo 마지막 SCF에서 X, Y(영역 끝)의 스핀별 고유값 - E_F (eV). run_cr2o.zone_edge_eigs와 같은 규칙."""
    p = OUT_ROOT / name / "espresso.pwo"
    r = load(name)
    if not p.exists() or not r or r.get("fermi_ev") is None:
        return None
    tail = p.read_text(encoding="utf-8", errors="replace").split("End of self-consistent calculation")[-1]
    kb = {}
    for spin, tag in (("up", "SPIN UP"), ("down", "SPIN DOWN")):
        if tag not in tail:
            return None
        seg = tail.split(tag)[1]
        if spin == "up":
            seg = seg.split("SPIN DOWN")[0]
        kb[spin] = [((float(m.group(1)), float(m.group(2))), [float(v) for v in re.findall(r"-?\d+\.\d+", m.group(4))])
                    for m in re.finditer(r"k =\s*(-?\d+\.\d+)\s*(-?\d+\.\d+)\s*(-?\d+\.\d+)\s*\([^)]*\)\s*bands \(ev\):\s*\n(.*?)"
                                         r"(?=\n\s*\n\s*occupation|\n\s*\n\s*k =|\n\s*\n\s*the Fermi|\Z)", seg, re.S)]
    out = {}
    for nm, ax in (("X", 0), ("Y", 1)):
        for spin in ("up", "down"):
            cand = [(abs(k[ax]), e) for k, e in kb[spin] if abs(k[1 - ax]) < 1e-4 and abs(k[ax]) > 0.3]
            if not cand:
                return None
            out[(nm, spin)] = [v - r["fermi_ev"] for v in max(cand, key=lambda c: c[0])[1]]
    return out


def ladder_figure(items: list[tuple[str, str]], path: Path) -> bool:
    """X/Y 점의 스핀별 준위(E_F 기준 -3~+2 eV)를 나란히 그린 사다리 그림. 알터자성이면 up(X)=down(Y)."""
    data = [(lab, zone_edge(t)) for lab, t in items]
    data = [(lab, z) for lab, z in data if z]
    if not data:
        return False
    fig, axes = plt.subplots(1, len(data), figsize=(1.9 * len(data) + 0.6, 3.4), dpi=180, sharey=True)
    if len(data) == 1:
        axes = [axes]
    cols = {"up": "#c0392b", "down": "#2e6da4"}
    for ax, (lab, z) in zip(axes, data):
        for j, (nm, spin) in enumerate([("X", "up"), ("X", "down"), ("Y", "up"), ("Y", "down")]):
            x0 = j + (0.3 if j >= 2 else 0)
            for e in z[(nm, spin)]:
                if -3.0 <= e <= 2.0:
                    ax.hlines(e, x0 - 0.35, x0 + 0.35, color=cols[spin], lw=1.4)
        ax.axhline(0, color="k", lw=0.6, ls="--")
        ax.set_xticks([0, 1, 2.3, 3.3])
        ax.set_xticklabels(["X↑", "X↓", "Y↑", "Y↓"], fontsize=7)
        ax.set_title(lab, fontsize=8)
        ax.set_ylim(-3.0, 2.0)
    axes[0].set_ylabel("E - E_F (eV)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def structures_figure(pngs: dict, rel_e: dict, path: Path) -> Path | None:
    """적층별 structure_side.png에서 위아래 흰 여백(진공)을 잘라 나란히 붙인 그림."""
    import numpy as np
    from PIL import Image as PILImage
    crops = []
    for k, p in pngs.items():
        if not p.exists():
            continue
        im = np.asarray(PILImage.open(p).convert("RGB"))
        # 셀 경계 점선(세로선은 행마다 몇 픽셀, 가로선은 한두 행)은 버리고, 원자가 있는 가장 긴 연속 구간만 남긴다
        mask = (im < 230).any(axis=2).sum(axis=1) > 12
        runs, start = [], None
        for i, m in enumerate(list(mask) + [False]):
            if m and start is None:
                start = i
            elif not m and start is not None:
                runs.append((start, i))
                start = None
        if not runs:
            continue
        r0, r1 = max(runs, key=lambda r: r[1] - r[0])
        crops.append((k, im[max(r0 - 10, 0): r1 + 10]))
    if not crops:
        return None
    fig, axes = plt.subplots(1, len(crops), figsize=(2.0 * len(crops), 4.2), dpi=180)
    axes = np.atleast_1d(axes)
    for ax, (k, im) in zip(axes, crops):
        ax.imshow(im)
        ax.set_title(f"{k} (+{rel_e.get(k, 0):.2f} eV)", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def fmt(v, nd=3):
    return "-" if v is None else f"{v:.{nd}f}"


def d_occ(name: str) -> list[float]:
    """마지막 SCF의 Cr d 점유수 Tr[ns] total (ortho-atomic), 원자 순서."""
    p = OUT_ROOT / name / "espresso.pwo"
    if not p.exists():
        return []
    vals = re.findall(r"Tr\[ns\(\s*(\d+)\)\]\s*\(up, down, total\)\s*=\s*\S+\s+\S+\s+(\S+)",
                      p.read_text(encoding="utf-8", errors="replace"))
    last: dict[int, float] = {}
    for idx, tot in vals:
        last[int(idx)] = float(tot)
    return [last[k] for k in sorted(last)]


def cr_moments(r: dict) -> tuple[float | None, float | None]:
    sm = r.get("site_moments_uB", {}) or {}
    crs = [v for k, v in sm.items() if k.startswith("Cr")]
    return (crs[0], crs[1]) if len(crs) >= 2 else (None, None)


def add_dft_section(d) -> None:
    d.h1("4. Cr2O / SrTiO3(001) 계면 DFT 계산")
    d.h2("4.1 계산 설정")
    d.table([
        ["항목", "값"],
        ["코드", "Quantum ESPRESSO 7.5 (WSL dft 환경), ASE 3.29로 구성"],
        ["범함수 / U", "PBE + Hubbard U = 3.5 eV (Cr 3d, ortho-atomic). 03_cro(CrO) 계산과 같은 값. Ti에는 U 없음"],
        ["Pseudopotential", "SSSP 1.3.0 PBE efficiency (Cr, Sr, Ti: GBRV US / O: pslibrary PAW), 컷오프 50 / 400 Ry"],
        ["자유 단층", "진공 15 Å, k 12x12x1, 2D 격자 이완(cell_dofree=2Dxy). AFM(Neel)과 FM 비교"],
        ["슬랩", "SrO/TiO2/SrO/TiO2(위) 2 단위포, 면내 a = 3.905 Å(실험값), 아래 SrO+TiO2 고정, 위 두 층과 Cr2O 이완, "
                 "쌍극자 보정, k 8x8x1, 진공 약 15 Å"],
        ["적층 위치", "T1: Cr2O의 O가 표면 Ti 위, 두 Cr은 표면 O 위 / T2: O가 빈자리(Sr 기둥) 위, 두 Cr은 표면 O 위 / "
                   "T3: O가 표면 O 위, Cr1은 Ti 위, Cr2는 빈자리 위"],
        ["초기 구조", "논문 버클링(h = 0.56 Å)을 그대로 올림 (Cr2가 기판 쪽). T3은 T1 이완 구조에서 막만 (1/2, 0) 옮겨 시작. "
                     "기판이 버클링을 유지시키는지 없애는지가 관찰 대상"],
        ["실행 이력", "11/19 T1, T2 이완 중 중단 -> 12/8 마지막 구조에서 이어 계산, T3 새로 계산, FM 단일점 3개 추가 (12/9 완료)"],
        ["수렴 기준", "힘 1x10^-3 Ry/bohr, 에너지 1x10^-4 Ry, SCF 1x10^-7 Ry, MV smearing 0.01 Ry"],
    ], [32, 148], "DFT 계산 조건.")

    # ---- 자유 단층
    fv, ff, fs = load("01_free_afm_vcrelax"), load("02_free_fm_relax"), load("03_free_afm_a3905")
    d.h2("4.2 자유 단층: 논문 재현 검증")
    rows = [["항목", "본 계산: 격자 이완", "본 계산: a = 3.905 고정", "논문 (Zhang 2025)"]]
    if fv:
        ac_v = fv.get("altermagnet_check", {}) or {}
        ac_s = (fs or {}).get("altermagnet_check", {}) or {}
        mv, ms = cr_moments(fv), cr_moments(fs or {})
        rows += [["면내 격자 a (Å)", fmt(fv.get("cell_a_A"), 3), "3.905", "3.91"],
                 ["버클링 h (Å)", fmt(fv.get("buckling_h_A"), 3), fmt((fs or {}).get("buckling_h_A"), 3), "0.56"],
                 ["Cr-O 결합 (Å)", fmt((fv.get("Cr1_O_bonds_A") or [None])[0], 3),
                  fmt(((fs or {}).get("Cr1_O_bonds_A") or [None])[0], 3), "-"],
                 ["Cr 모멘트 Cr1 / Cr2 (uB, Lowdin)", f"{fmt(mv[0], 2)} / {fmt(mv[1], 2)}",
                  f"{fmt(ms[0], 2)} / {fmt(ms[1], 2)}", "약 3.75 (반평행)"],
                 ["순자화 (uB/cell)", fmt(fv.get("total_mag"), 2), fmt((fs or {}).get("total_mag"), 2), "0"],
                 ["X점 최대 스핀 분열 (E_F -3~+1.5 eV 창)", f"{ac_v.get('max_abs_split_X_eV', '-')} eV",
                  f"{ac_s.get('max_abs_split_X_eV', '-')} eV", "최대 1.83 eV (고대칭선 전체)"],
                 ["up(X) - down(Y) 최대 차 (0이면 알터자성)", f"{ac_v.get('max_abs_(up(X)-dn(Y))_eV', '-')} eV",
                  f"{ac_s.get('max_abs_(up(X)-dn(Y))_eV', '-')} eV", "0"]]
    if fv and ff and fv.get("energy_ev") and ff.get("energy_ev"):
        de = (ff["energy_ev"] - fv["energy_ev"]) / 2 * 1000
        rows.append(["E(FM) - E(AFM) (meV/Cr)", f"{de:.0f}", "-", "Neel AFM이 가장 낮음"])
        INTERP.setdefault("_dE_fm_afm", de)
    d.table(rows, [58, 40, 40, 42], "자유 단층 Cr2O 재현 결과. 모멘트는 ortho-atomic(Lowdin) 투영값이라 "
            "구(sphere) 적분값을 쓰는 다른 코드보다 작게 나오는 경향이 있다. 스핀 분열은 X점에서 같은 번호 밴드끼리 비교.")
    fig_free = FIG_DIR / "ladder_free.png"
    if ladder_figure([("자유 단층 a=3.959", "01_free_afm_vcrelax"), ("자유 단층 a=3.905", "03_free_afm_a3905")], fig_free):
        d.figure(fig_free, 95, "X, Y 점의 스핀별 에너지 준위(빨강 up, 파랑 down). X의 up 준위와 Y의 down 준위가 "
                 "완전히 같고(반대도 같음) X에서 up과 down이 크게 갈라진다 — d파형 알터자성의 지문.")

    # ---- 슬랩
    bare = load("04_sto_bare_slab")
    regs = {"T1": load("05_sto_T1_afm"), "T2": load("06_sto_T2_afm"), "T3": load("07_sto_T3_afm")}
    fm = {k: load(f"08_sto_{k}_fm") for k in ("T1", "T2", "T3")}
    from reportlab.lib.units import mm
    from reportlab.platypus import CondPageBreak
    d.story.append(CondPageBreak(70 * mm))  # 4.3 제목이 쪽 끝에 홀로 남지 않게
    d.h2("4.3 STO(001) 위 적층 위치 비교 (AFM)")
    e_ok = {k: v["energy_ev"] for k, v in regs.items() if v and v.get("energy_ev")}
    e_min = min(e_ok.values()) if e_ok else None
    rows = [["항목"] + list(regs)]
    def row(label, fn):
        rows.append([label] + [fn(v) if v else "계산 안 됨" for v in regs.values()])
    row("상대 에너지 (eV/셀)", lambda v: fmt(v["energy_ev"] - e_min, 3) if (e_min is not None and v.get("energy_ev")) else "-")
    if bare and bare.get("energy_ev"):
        row("흡착 에너지 (eV/Cr2O)", lambda v: fmt(v["energy_ev"] - bare["energy_ev"] - E_FREE_K8, 2) if v.get("energy_ev") else "-")
        row("흡착 에너지 (J/m^2)", lambda v: fmt((v["energy_ev"] - bare["energy_ev"] - E_FREE_K8) / v["cell_a_A"] ** 2 * 16.0218, 2)
            if v.get("energy_ev") and v.get("cell_a_A") else "-")
    row("BFGS 수렴", lambda v: "예" if v.get("bfgs_converged") else "아니오")
    row("Cr1 높이 (TiO2면 위, Å)", lambda v: fmt(v.get("Cr1_height_above_TiO2_A"), 2))
    row("Cr2 높이 (TiO2면 위, Å)", lambda v: fmt(v.get("Cr2_height_above_TiO2_A"), 2))
    row("버클링 Cr1 - Cr2 (Å)", lambda v: fmt(v.get("buckling_h_A"), 2))
    row("Cr1-O 결합 (Å)", lambda v: ", ".join(f"{x:.2f}" for x in v.get("Cr1_O_bonds_A", [])))
    row("Cr2-O 결합 (Å)", lambda v: ", ".join(f"{x:.2f}" for x in v.get("Cr2_O_bonds_A", [])))
    row("Cr 모멘트 Cr1 / Cr2 (uB)", lambda v: "{} / {}".format(*[fmt(x, 2) for x in cr_moments(v)]))
    row("순자화 (uB/cell)", lambda v: fmt(v.get("total_mag"), 3))
    occ_free = d_occ("03_free_afm_a3905")
    num = {"T1": "05", "T2": "06", "T3": "07"}
    rows.append(["Cr d 점유수 Cr1 / Cr2" + (f" (자유 {occ_free[0]:.2f})" if occ_free else "")]
                + [" / ".join(f"{x:.2f}" for x in d_occ(f"{num[k]}_sto_{k}_afm")) or "-" for k in regs])
    row("Ti 모멘트 (uB)", lambda v: ", ".join(f"{k}:{x:.2f}" for k, x in (v.get("site_moments_uB") or {}).items() if k.startswith("Ti")) or "0")
    row("X점 스핀 분열 최대 (eV)", lambda v: str((v.get("altermagnet_check") or {}).get("max_abs_split_X_eV", "-")))
    row("up(X)-down(Y) 최대 차 (eV)", lambda v: str((v.get("altermagnet_check") or {}).get("max_abs_(up(X)-dn(Y))_eV", "-")))
    row("up(Y)-down(X) 최대 차 (eV)", lambda v: str((v.get("altermagnet_check") or {}).get("max_abs_(up(Y)-dn(X))_eV", "-")))
    d.table(rows, [52, 42, 43, 43], "STO(001) 위 Cr2O 적층 위치별 이완 결과. 흡착 에너지 = E(슬랩+Cr2O) - E(맨 슬랩) - E(a=3.905 자유 단층, "
            "슬랩과 같은 k 8x8x1), 음수일수록 강하게 붙음. 1x1 셀 = Cr2O 단위식 1개.")

    if any(fm.values()):
        rows = [["적층", "E(FM) - E(AFM) (meV/Cr)", "FM 순자화 (uB/cell)"]]
        for k, v in fm.items():
            if v and regs.get(k) and v.get("energy_ev") and regs[k].get("energy_ev"):
                rows.append([k, f"{(v['energy_ev'] - regs[k]['energy_ev']) / 2 * 1000:.0f}", fmt(v.get("total_mag"), 2)])
        if len(rows) > 1:
            d.table(rows, [30, 75, 75], "기판 위에서도 AFM(Neel)이 바닥상태인지 확인. FM은 AFM으로 이완한 구조에서 스핀만 바꾼 단일점 계산.")

    # ---- 그림
    if e_ok:
        fig, ax = plt.subplots(figsize=(5.6, 2.8), dpi=180)
        ks = list(e_ok)
        vals = [e_ok[k] - e_min for k in ks]
        ax.bar(ks, vals, color=["#2e6da4" if v == 0 else "#9db7d5" for v in vals])
        for i, v in enumerate(vals):
            ax.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
        ax.set_ylabel("상대 에너지 (eV/셀)")
        ax.set_title("STO(001) 위 Cr2O 적층 위치별 에너지 (AFM)", fontsize=9)
        fig.tight_layout()
        fp = FIG_DIR / "registry_energy.png"
        fig.savefig(fp)
        plt.close(fig)
        d.figure(fp, 110, "적층 위치별 총에너지 차이. 가장 낮은 배치를 0으로 둠.")
    fp_s = structures_figure({k: OUT_ROOT / f"{num[k]}_sto_{k}_afm" / "structure_side.png" for k in regs if regs[k]},
                             {k: e_ok[k] - e_min for k in e_ok}, FIG_DIR / "structures_side.png")
    if fp_s:
        d.figure(fp_s, 120, "적층 위치별 이완 구조 측면도(ASE 렌더, 진공 부분은 잘라냄). 아래가 STO, 맨 위 세 원자가 Cr2O. "
                 "색: Sr 초록, Ti 회색, O 빨강, Cr 남색. 괄호 안은 T1 대비 에너지.")
    items = [("자유 a=3.905", "03_free_afm_a3905")] + [(f"STO 위 {k}", f"{n}_sto_{k}_afm")
                                                       for k, n in (("T1", "05"), ("T2", "06"), ("T3", "07")) if regs.get(k)]
    fig_l = FIG_DIR / "ladder_slab.png"
    if len(items) > 1 and ladder_figure(items, fig_l):
        d.figure(fig_l, 160, "자유 단층과 STO 위 적층별 X, Y 점 스핀 준위(E_F 기준). 슬랩에는 STO 밴드(스핀 분열 없음, "
                 "빨강·파랑이 겹침)도 함께 나온다. Cr2O 밴드에서 up(X) = down(Y)가 유지되는지가 알터자성 유지 판정.")

    d.h2("4.4 해석")
    for t in INTERP.get("paragraphs", ["(해석은 결과 확인 후 작성)"]):
        d.p(t)
    if INTERP.get("caveats"):
        d.h3("한계")
        d.bullets(INTERP["caveats"])
    d.note(f"계산 원자료(입력, 출력, report.html, summary.pdf)는 NAS에 발행: {NAS_UNC}/ (try 폴더 01~08, 흡착 에너지 기준 단일점은 03 폴더 안 k8_singlepoint)")
