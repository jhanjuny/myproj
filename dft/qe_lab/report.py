"""Render self-explaining reports for a DFT run.

For every calculation we emit:
  - parameters.html : an annotated table of *every* input parameter
  - report.html     : structure + parameters + results + concept callouts
  - summary.md      : a short plain-text digest

The philosophy (inherited from the tight-binding project) is that a run should
explain itself: you should be able to open one HTML file and learn both the
numbers and the meaning of every knob that produced them.
"""

from __future__ import annotations

import html
import re
from pathlib import Path

import numpy as np

from .param_docs import describe

FONT = "Consolas, 'DejaVu Sans Mono', monospace"


def _norm_key(key: str) -> str:
    # 'starting_magnetization(1)' -> 'starting_magnetization'
    return re.sub(r"\(.*?\)", "", key).strip().lower()


def _param_rows(result) -> list[tuple[str, str, str, str, str, str]]:
    """(section, key, value, ko, unit, note) for every input parameter."""
    rows: list[tuple[str, str, str, str, str, str]] = []
    for section in ("control", "system", "electrons"):
        for key, value in result.input_data.get(section, {}).items():
            doc = describe(_norm_key(key))
            rows.append((f"&{section}", key, str(value), doc["ko"], doc["unit"], doc["note"]))
    kdoc = describe("kpts")
    rows.append(("K_POINTS", "kpts (MP grid)", "x".join(map(str, result.kpts)),
                 kdoc["ko"], kdoc["unit"], kdoc["note"]))
    odoc = describe("koffset")
    rows.append(("K_POINTS", "koffset", ",".join(map(str, result.koffset)),
                 odoc["ko"], odoc["unit"], odoc["note"]))
    return rows


def _structure_summary(atoms) -> dict:
    cell = np.array(atoms.get_cell())
    lengths = atoms.cell.lengths()
    angles = atoms.cell.angles()
    return {
        "formula": atoms.get_chemical_formula(),
        "natoms": len(atoms),
        "cell": cell,
        "lengths": lengths,
        "angles": angles,
        "volume": atoms.get_volume(),
        "positions": atoms.get_positions(),
        "symbols": atoms.get_chemical_symbols(),
    }


def _fmt(v, nd=6):
    return "-" if v is None else f"{v:.{nd}f}"


# ---------------------------------------------------------------------------
# HTML rendering
# ---------------------------------------------------------------------------

_STYLE = f"""
  body {{ margin: 28px; font-family: {FONT}; line-height: 1.55; color: #111; background: #fff; }}
  h1 {{ margin-bottom: 4px; }} h2 {{ margin-top: 28px; border-bottom: 2px solid #eee; padding-bottom: 4px; }}
  .sub {{ color: #666; margin-top: 0; }}
  table {{ border-collapse: collapse; width: 100%; margin-top: 10px; }}
  th, td {{ border: 1px solid #d8d8d8; padding: 7px 9px; text-align: left; font-size: 13px; vertical-align: top; }}
  th {{ background: #f2f4f8; }}
  td.sec {{ color: #4c78a8; white-space: nowrap; font-weight: bold; }}
  td.key {{ white-space: nowrap; font-weight: bold; }} td.val {{ color: #b8332a; white-space: nowrap; }}
  .kpi {{ display: inline-block; min-width: 150px; margin: 6px 18px 6px 0; }}
  .kpi b {{ display: block; color: #666; font-size: 12px; font-weight: normal; }}
  .kpi span {{ font-size: 20px; }}
  .box {{ padding: 12px 16px; border-left: 4px solid #4c78a8; background: #f6f8fb; margin: 12px 0; }}
  .warn {{ border-left-color: #d08a00; background: #fff8ec; }}
  .ok {{ border-left-color: #2e8b57; background: #eefaf2; }}
  pre {{ background: #f7f7f7; border: 1px solid #e2e2e2; padding: 12px; overflow-x: auto; font-size: 12px; }}
  code {{ background: #f0f0f0; padding: 1px 4px; }}
"""


def _params_table_html(result) -> str:
    head = ("<tr><th>Namelist/Card</th><th>Parameter</th><th>Value</th>"
            "<th>의미 (한국어)</th><th>단위</th><th>선택 기준 / 주의</th></tr>")
    body = []
    for section, key, value, ko, unit, note in _param_rows(result):
        body.append(
            "<tr>"
            f"<td class='sec'>{html.escape(section)}</td>"
            f"<td class='key'>{html.escape(key)}</td>"
            f"<td class='val'>{html.escape(value)}</td>"
            f"<td>{html.escape(ko)}</td>"
            f"<td>{html.escape(unit)}</td>"
            f"<td>{html.escape(note)}</td>"
            "</tr>"
        )
    return f"<table>{head}{''.join(body)}</table>"


def _pseudo_table_html(result) -> str:
    head = ("<tr><th>Element</th><th>UPF file</th><th>SSSP ecutwfc [Ry]</th>"
            "<th>SSSP ecutrho [Ry]</th></tr>")
    body = []
    for src in result.cutoff_sources:
        body.append(
            "<tr>"
            f"<td class='key'>{html.escape(src['symbol'])}</td>"
            f"<td>{html.escape(src['filename'])}</td>"
            f"<td>{src['cutoff_wfc']:.1f}</td>"
            f"<td>{src['cutoff_rho']:.1f}</td>"
            "</tr>"
        )
    used = (f"<p>이 계산에 실제 사용된 값: <code>ecutwfc="
            f"{result.input_data['system']['ecutwfc']} Ry</code>, "
            f"<code>ecutrho={result.input_data['system']['ecutrho']} Ry</code> "
            f"(화합물이면 원소별 권장값의 최댓값을 채택).</p>")
    return f"<table>{head}{''.join(body)}</table>{used}"


def _structure_html(struct: dict) -> str:
    cell_rows = "".join(
        "<tr>" + "".join(f"<td class='val'>{v:.6f}</td>" for v in row) + "</tr>"
        for row in struct["cell"]
    )
    pos_rows = "".join(
        f"<tr><td class='key'>{html.escape(sym)}</td>"
        + "".join(f"<td class='val'>{p:.6f}</td>" for p in pos)
        + "</tr>"
        for sym, pos in zip(struct["symbols"], struct["positions"])
    )
    L, A = struct["lengths"], struct["angles"]
    return f"""
    <p>화학식 <b>{html.escape(struct['formula'])}</b> · 원자 수 <b>{struct['natoms']}</b>
       · 셀 부피 <b>{struct['volume']:.4f} Å³</b></p>
    <p>격자 길이 a,b,c = {L[0]:.4f}, {L[1]:.4f}, {L[2]:.4f} Å ·
       각도 α,β,γ = {A[0]:.3f}, {A[1]:.3f}, {A[2]:.3f}°</p>
    <p>Cell vectors (Å):</p>
    <table>{cell_rows}</table>
    <p style="margin-top:10px;">Atomic positions (Å, Cartesian):</p>
    <table><tr><th>Species</th><th>x</th><th>y</th><th>z</th></tr>{pos_rows}</table>
    """


def _results_html(result) -> str:
    conv = ("<div class='box ok'>SCF 수렴 완료 "
            f"({result.n_scf_iterations} iterations).</div>"
            if result.converged else
            "<div class='box warn'>SCF 수렴 미확인 — espresso.pwo를 확인하세요.</div>")

    kpis = []
    kpis.append(f"<div class='kpi'><b>Total energy</b><span>{_fmt(result.energy_ev, 4)} eV</span></div>")
    kpis.append(f"<div class='kpi'><b>Total energy</b><span>{_fmt(result.energy_ry, 6)} Ry</span></div>")
    if result.fermi_ev is not None:
        kpis.append(f"<div class='kpi'><b>Fermi energy</b><span>{_fmt(result.fermi_ev, 4)} eV</span></div>")
    if result.gap_ev is not None:
        gap_note = " (metal)" if result.gap_ev < 1e-3 else ""
        kpis.append(f"<div class='kpi'><b>Band gap (0=metal)</b><span>{_fmt(result.gap_ev, 3)} eV{gap_note}</span></div>")
    if result.total_mag is not None:
        kpis.append(f"<div class='kpi'><b>Total magnetization</b><span>{_fmt(result.total_mag, 3)} μB</span></div>")
    if result.abs_mag is not None:
        kpis.append(f"<div class='kpi'><b>|magnetization|</b><span>{_fmt(result.abs_mag, 3)} μB</span></div>")
    if result.wall_seconds is not None:
        kpis.append(f"<div class='kpi'><b>Wall time</b><span>{result.wall_seconds:.1f} s</span></div>")
    return conv + "<div>" + "".join(kpis) + "</div>"


def _magnetism_html(pwi_text: str) -> str:
    """Explain the spin / DFT+U setup by reading it back from the generated input.

    Returns '' for a non-magnetic, non-Hubbard run (e.g. Si), so the section is
    simply omitted there.
    """
    has_spin = re.search(r"nspin\s*=\s*2", pwi_text) is not None
    hub = re.search(r"^HUBBARD.*?(?=\n\s*\n|\Z)", pwi_text, re.M | re.S)
    if not has_spin and hub is None:
        return ""

    # map species index -> label from the ATOMIC_SPECIES card order
    species = re.findall(r"^([A-Za-z][A-Za-z0-9]*)\s+[\d.]+\s+\S+\.(?:UPF|upf)\s*$",
                         pwi_text, re.M)
    mag_rows = []
    for m in re.finditer(r"starting_magnetization\((\d+)\)\s*=\s*(-?\d+\.?\d*)", pwi_text):
        idx = int(m.group(1))
        label = species[idx - 1] if 0 < idx <= len(species) else f"species {idx}"
        mag_rows.append(
            f"<tr><td class='key'>{html.escape(label)}</td>"
            f"<td class='val'>{html.escape(m.group(2))}</td></tr>"
        )

    smd = describe("starting_magnetization")
    parts = ["<h2>자성(magnetism) &amp; DFT+U</h2>"]
    if has_spin:
        parts.append(
            "<div class='box'>스핀 분극 계산(<code>nspin=2</code>): up/down 전자밀도를 "
            "따로 푼다. 같은 Cr을 초기 스핀 부호로 나눠 반강자성(AFM) 바닥상태를 겨눈다.</div>"
        )
    if mag_rows:
        parts.append(
            "<p>초기 스핀 씨앗 <code>starting_magnetization</code> — "
            + html.escape(smd["ko"]) + " QE는 이 값을 [-1,1] 씨앗으로 읽으며(큰 값은 "
            "완전 편극 시작), <b>최종 자기모멘트는 SCF 결과</b>로 나온다.</p>"
            "<table><tr><th>species</th><th>starting_magnetization</th></tr>"
            + "".join(mag_rows) + "</table>"
        )
    if hub is not None:
        hud = describe("hubbard_u")
        parts.append(
            "<p>DFT+U (<code>HUBBARD</code> 카드) — " + html.escape(hud["ko"]) + "</p>"
            f"<pre>{html.escape(hub.group(0))}</pre>"
            "<div class='box warn'>U 값은 지금 문헌 기반 고정값이다. 이후 <code>hp.x</code>의 "
            "linear-response로 self-consistent하게 산출할 예정 (CONCEPTS.md §10).</div>"
        )
    return "\n".join(parts)


def write_reports(result, *, atoms, title: str, description: str) -> None:
    out = Path(result.out_dir)
    struct = _structure_summary(atoms)

    pwi = out / "espresso.pwi"
    pwi_text = pwi.read_text(encoding="utf-8", errors="replace") if pwi.exists() else "(not found)"
    magnetism_html = _magnetism_html(pwi_text)

    params_html = _params_table_html(result)
    pseudo_html = _pseudo_table_html(result)

    # standalone parameters.html
    (out / "parameters.html").write_text(
        f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{html.escape(title)} — parameters</title><style>{_STYLE}</style></head><body>
<h1>{html.escape(title)} — 입력 파라미터 해설</h1>
<p class="sub">{html.escape(description)}</p>
<h2>Plane-wave cutoff & pseudopotentials (SSSP)</h2>{pseudo_html}
<h2>모든 입력 파라미터</h2>{params_html}
<h2>실제 생성된 QE 입력 파일 (espresso.pwi)</h2><pre>{html.escape(pwi_text)}</pre>
</body></html>""",
        encoding="utf-8",
    )

    # full report.html
    (out / "report.html").write_text(
        f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{html.escape(title)} — DFT report</title><style>{_STYLE}</style></head><body>
<h1>{html.escape(title)}</h1>
<p class="sub">{html.escape(description)}</p>

<h2>1. 결과 요약</h2>
{_results_html(result)}

{magnetism_html}

<h2>2. 구조 (structure)</h2>
{_structure_html(struct)}

<h2>3. Plane-wave cutoff & pseudopotentials</h2>
{pseudo_html}

<h2>4. 모든 입력 파라미터 해설</h2>
<p>아래 표의 각 파라미터가 무엇이고 왜 그 값인지 설명합니다. 자세한 개념은
<code>dft/CONCEPTS.md</code> 참고.</p>
{params_html}

<h2>5. 원본 파일</h2>
<ul>
  <li><code>espresso.pwi</code> — pw.x가 실제로 읽은 입력</li>
  <li><code>espresso.pwo</code> — pw.x의 전체 출력 로그</li>
  <li><code>parameters.html</code> — 파라미터 해설 단독 문서</li>
</ul>
<h2>부록: espresso.pwi</h2><pre>{html.escape(pwi_text)}</pre>
</body></html>""",
        encoding="utf-8",
    )

    # summary.md
    lines = [
        f"# {title}",
        "",
        description,
        "",
        "## 결과",
        f"- 총에너지: {_fmt(result.energy_ev, 4)} eV ({_fmt(result.energy_ry, 6)} Ry)",
        f"- SCF 수렴: {'예' if result.converged else '미확인'}"
        + (f" ({result.n_scf_iterations} iterations)" if result.n_scf_iterations else ""),
    ]
    if result.fermi_ev is not None:
        lines.append(f"- Fermi 에너지: {_fmt(result.fermi_ev, 4)} eV")
    if result.gap_ev is not None:
        lines.append(f"- 밴드갭(HOMO-LUMO): {_fmt(result.gap_ev, 4)} eV")
    if result.total_mag is not None:
        lines.append(f"- 총 자기모멘트: {_fmt(result.total_mag, 3)} μB/cell")
    if result.abs_mag is not None:
        lines.append(f"- 절대 자기모멘트: {_fmt(result.abs_mag, 3)} μB/cell")
    if result.wall_seconds is not None:
        lines.append(f"- 벽시계 시간: {result.wall_seconds:.1f} s")
    lines += [
        "",
        "## 핵심 파라미터",
        f"- ecutwfc = {result.input_data['system']['ecutwfc']} Ry, "
        f"ecutrho = {result.input_data['system']['ecutrho']} Ry",
        f"- k-points (MP) = {'x'.join(map(str, result.kpts))}, koffset = {result.koffset}",
        f"- 함수/pseudo: SSSP efficiency (PBE)",
        "",
        "자세한 파라미터 해설은 report.html / parameters.html 참고.",
    ]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
