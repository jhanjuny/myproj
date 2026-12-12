"""Publish calculation outputs to the NAS share, and keep browsable indexes.

Problem this solves: raw outputs live deep inside the git worktree
(dft/materials/<x>/outputs*/), which is fine for the pipeline but terrible
for a human to browse -- you'd have to hunt through many folders and files.

Instead, every run publishes its output folder to:

    D:\\연구관련\\학부연구생\\코드\\DFT\\<Material>\\<NN_description>\\

which is the local path behind the NAS share \\\\100.114.91.97\\research, so
it's reachable at \\\\100.114.91.97\\research\\학부연구생\\코드\\DFT\\... too.
After publishing, an index.html is regenerated at the DFT root and at each
material folder so a single click gets you from "what have we done on Cr2O3"
down to any specific report.
"""

from __future__ import annotations

import html
import os
import shutil
from datetime import date
from pathlib import Path, PureWindowsPath

# The calculation scripts run inside WSL2 (Linux Python), where the NAS-share
# folder is reachable at /mnt/d/... . Utility/report scripts on the Windows
# side (this repo's tooling, ad-hoc publishing) use the native D:\ path
# instead. Pick the right root for whichever interpreter is running this.
#
# 2026-12-09: 발행 위치를 NAS에서 tight binding 웹 서버 폴더로 옮김(사용자 지시).
# 서버(portal_server.py)는 html/pdf만 목록에 보여 주고 원시 파일은 막는다.
# 옛 NAS 사본(D:\연구관련\학부연구생\코드\DFT)은 지우지 않고 그대로 둔다.
if os.name == "nt":
    NAS_DFT_ROOT = Path(r"C:\ml\projects\myproj\tight binding\DFT")
else:
    NAS_DFT_ROOT = Path("/mnt/c/ml/projects/myproj/tight binding/DFT")

WEB_DFT_ROOT = "https://desktop-esc-03.tail301747.ts.net/DFT"


def _unc(path: Path) -> str:
    """Map a NAS_DFT_ROOT-relative path to its public web URL (kept name for callers)."""
    from urllib.parse import quote
    rel_parts = path.relative_to(NAS_DFT_ROOT).parts
    url = WEB_DFT_ROOT + "/" + "/".join(quote(p) for p in rel_parts)
    return url + ("/" if path.is_dir() else "")


def publish(material: str, try_name: str, source_dir: Path, description: str = "") -> Path:
    """Copy source_dir's contents into DFT/<material>/<try_name>/ on the NAS share.

    Overwrites an existing try folder of the same name (so re-running a step
    refreshes it instead of piling up duplicates). Returns the destination path.
    """
    dest = NAS_DFT_ROOT / material / try_name
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for item in Path(source_dir).iterdir():
        target = dest / item.name
        if item.is_dir():
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)
    (dest / "_description.txt").write_text(
        f"{description}\n\npublished: {date.today().isoformat()}\nsource: {source_dir}\n",
        encoding="utf-8",
    )

    from .md_to_pdf import convert_all_markdown  # local import: reportlab is optional elsewhere
    convert_all_markdown(dest)
    write_cifs(dest)

    rebuild_indexes()
    return dest


def write_cifs(try_dir: Path) -> list[Path]:
    """VESTA로 볼 수 있게 계산 구조를 CIF로 남긴다 (2026-12-09 사용자 요청).

    try 폴더(와 한 단계 아래 하위 폴더)의 pw.x 출력(*.pwo/*.out, 없으면 입력 *.pwi/*.in)에서
    마지막 구조를 읽어 같은 폴더에 structure.cif로 쓴다. 이완 계산이면 이완 끝 구조다.
    파일당 1~3 KB. 자성(스핀 방향)은 CIF에 담기지 않는다.
    """
    try:
        from ase.io import read as ase_read
    except ImportError:
        return []
    target = try_dir / "structure.cif"   # try 폴더당 하나 (scf/nscf/bands는 같은 구조라 중복 안 만듦)
    if target.exists():
        return []
    subs = sorted((p for p in try_dir.iterdir() if p.is_dir()),
                  key=lambda p: (p.name not in ("scf", "relax"), p.name))
    outs, ins = [], []
    for d in [try_dir] + subs:
        outs += sorted(d.glob("*.pwo")) + sorted(d.glob("scf.out")) + sorted(d.glob("espresso.out"))
        ins += sorted(d.glob("*.pwi")) + sorted(d.glob("scf.in"))
    for f, fmt in [(f, "espresso-out") for f in outs] + [(f, "espresso-in") for f in ins]:
        try:
            at = ase_read(str(f), index=-1, format=fmt) if fmt == "espresso-out" else ase_read(str(f), format=fmt)
            at.write(str(target), format="cif")
            return [target]
        except Exception:  # noqa: BLE001  (잘린 출력 등은 건너뜀)
            continue
    return []


def _find_reports(try_dir: Path) -> list[Path]:
    """The 'headline' HTML file(s) to link from the index for one try folder."""
    names = ["report.html", "uscan_report.html", "dos_report.html", "bands_report.html",
              "hp_report.html"]
    found = [try_dir / n for n in names if (try_dir / n).exists()]
    if found:
        return found
    return sorted(try_dir.glob("*.html"))[:1]


def _find_pdfs(try_dir: Path) -> list[Path]:
    """PDF twins of any *.md this try folder published (recursive, e.g. U-scan's U_*/)."""
    return sorted(try_dir.rglob("*.pdf"))


def rebuild_indexes() -> None:
    if not NAS_DFT_ROOT.exists():
        return
    materials = sorted(p for p in NAS_DFT_ROOT.iterdir() if p.is_dir())

    # per-material index
    for mat_dir in materials:
        tries = sorted(p for p in mat_dir.iterdir() if p.is_dir())
        rows = []
        for t in tries:
            desc_file = t / "_description.txt"
            desc = desc_file.read_text(encoding="utf-8").splitlines()[0] if desc_file.exists() else ""
            reports = _find_reports(t)
            links = " / ".join(
                f'<a href="{t.name}/{r.name}">{html.escape(r.name)}</a>' for r in reports
            ) or "(리포트 없음, 폴더만 확인)"
            pdfs = _find_pdfs(t)
            pdf_links = " / ".join(
                f'<a href="{t.name}/{p.relative_to(t)}">{html.escape(p.name)}</a>' for p in pdfs
            ) or "-"
            rows.append(
                f'<tr><td><a href="{t.name}/">{html.escape(t.name)}</a></td>'
                f"<td>{html.escape(desc)}</td><td>{links}</td><td>{pdf_links}</td></tr>"
            )
        material = mat_dir.name
        study_name = f"study_{material}.html"
        final_name = f"final_report_{material}.html"
        top_bits = ['<a href="../index.html">&larr; DFT 전체 목록</a>']
        if (mat_dir / study_name).exists():
            top_bits.append(f'<a href="{study_name}">📘 {study_name} — 이론</a>')
        if (mat_dir / final_name).exists():
            top_bits.append(f'<a href="{final_name}">📄 {final_name} — 전체 결과 한 문서로</a>')
        (mat_dir / "index.html").write_text(
            f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"/>
<title>DFT - {html.escape(material)}</title>
<style>body{{font-family:Consolas,monospace;margin:28px;color:#111;background:#fff}}
table{{border-collapse:collapse;width:100%}}th,td{{border:1px solid #ccc;padding:8px 10px;
text-align:left;vertical-align:top}}th{{background:#f2f4f8}}
a{{color:#2255aa;margin-right:14px}}</style></head><body>
<p>{" ".join(top_bits)}</p>
<h1>{html.escape(material)}</h1>
<table><tr><th>try</th><th>설명</th><th>리포트(html)</th><th>요약(pdf)</th></tr>{''.join(rows)}</table>
</body></html>""",
            encoding="utf-8",
        )

    # root index -- just a directory of materials; each material carries its
    # own study_<Material>.html / final_report_<Material>.html (see below).
    mat_rows = []
    for mat_dir in materials:
        n_tries = len([p for p in mat_dir.iterdir() if p.is_dir()])
        extras = []
        if (mat_dir / f"study_{mat_dir.name}.html").exists():
            extras.append(f'<a href="{mat_dir.name}/study_{mat_dir.name}.html">study</a>')
        if (mat_dir / f"final_report_{mat_dir.name}.html").exists():
            extras.append(f'<a href="{mat_dir.name}/final_report_{mat_dir.name}.html">final report</a>')
        extra_html = " · " + " / ".join(extras) if extras else ""
        mat_rows.append(
            f'<tr><td><a href="{mat_dir.name}/index.html">{html.escape(mat_dir.name)}</a></td>'
            f"<td>{n_tries}개 결과{extra_html}</td></tr>"
        )
    (NAS_DFT_ROOT / "index.html").write_text(
        f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"/>
<title>DFT 프로젝트 결과 모음</title>
<style>body{{font-family:Consolas,monospace;margin:28px;color:#111;background:#fff}}
table{{border-collapse:collapse;width:100%}}th,td{{border:1px solid #ccc;padding:8px 10px;
text-align:left}}th{{background:#f2f4f8}}a{{color:#2255aa;margin-right:6px}}
</style></head><body>
<h1>DFT 프로젝트 — 물질별 결과</h1>
<p>각 물질을 클릭하면 그 물질의 계산(try) 목록·이론(study)·통합 리포트(final report)로
이어집니다. 모든 산출물은 물질 폴더 안에 자기완결적으로 들어 있습니다.</p>
<table><tr><th>물질</th><th>현황</th></tr>{''.join(mat_rows)}</table>
</body></html>""",
        encoding="utf-8",
    )

    for mat_dir in materials:
        rebuild_material_final_report(mat_dir)


def rebuild_material_final_report(mat_dir: Path) -> Path:
    """Bundle ONE material's own tries into DFT/<Material>/final_report_<Material>.html
    (each try embedded via <iframe> so independent CSS/JS don't collide).
    Always reflects everything published for this material so far -- called
    automatically at the end of every publish(), so it never goes stale.
    """
    material = mat_dir.name
    tries = sorted(p for p in mat_dir.iterdir() if p.is_dir())

    toc_rows = []
    sections = []
    for t in tries:
        toc_rows.append(f'<li><a href="#{html.escape(t.name)}">{html.escape(t.name)}</a></li>')
        desc_file = t / "_description.txt"
        desc = desc_file.read_text(encoding="utf-8").splitlines()[0] if desc_file.exists() else ""
        reports = _find_reports(t)
        sections.append(
            f'<div class="try-block" id="{html.escape(t.name)}">'
            f"<h2>{html.escape(material)} / {html.escape(t.name)}</h2>"
            f'<p class="desc">{html.escape(desc)}</p>'
        )
        # 2026-12-09: 그림을 iframe에만 맡기지 않고 본문에 직접 넣는다
        # (iframe이 막히는 환경에서도 밴드·DOS 그림이 보이도록).
        figs = sorted(p for p in t.rglob("*") if p.suffix.lower() in (".png", ".svg", ".jpg", ".jpeg")
                      and len(p.relative_to(t).parts) <= 2)
        if figs:
            sections.append('<div class="figs">')
            for fpath in figs:
                rel = "/".join(fpath.relative_to(mat_dir).parts)
                sections.append(
                    f'<figure><a href="{html.escape(rel)}"><img src="{html.escape(rel)}" loading="lazy" '
                    f'alt="{html.escape(fpath.name)}"/></a><figcaption>{html.escape(fpath.name)}</figcaption></figure>'
                )
            sections.append("</div>")
        else:
            sections.append('<p class="nofig">이 계산은 그림을 만들지 않는 단계입니다(scf·구조 이완 등). 수치는 아래 리포트에 있습니다.</p>')
        if reports:
            sections.append(
                f'<iframe src="{t.name}/{reports[0].name}" loading="lazy" '
                f'title="{html.escape(t.name)}"></iframe>'
            )
        else:
            sections.append('<p class="missing">(리포트 없음 — 폴더만 확인)</p>')
        sections.append("</div>")

    # 2026-12-09 사용자 지적("밴드 구조 어딨어"): 밴드·DOS 그림을 맨 위에 모아 보여 준다.
    band_figs = [p for t in tries for p in sorted(t.rglob("*"))
                 if p.suffix.lower() in (".png", ".svg") and len(p.relative_to(t).parts) <= 2
                 and any(k in p.stem.lower() for k in ("band", "dos"))]
    if band_figs:
        g = ['<div class="try-block" id="bands-gallery"><h2>밴드 구조 모아 보기</h2>'
             '<p class="desc">각 계산의 밴드·DOS 그림. 그림을 누르면 크게, 이름을 누르면 그 계산 칸으로 갑니다.</p>'
             '<div class="figs">']
        for fpath in band_figs:
            rel = "/".join(fpath.relative_to(mat_dir).parts)
            tname = fpath.relative_to(mat_dir).parts[0]
            g.append(f'<figure><a href="{html.escape(rel)}"><img src="{html.escape(rel)}" loading="lazy" '
                     f'alt="{html.escape(fpath.name)}"/></a><figcaption><a href="#{html.escape(tname)}">'
                     f'{html.escape(tname)}</a> — {html.escape(fpath.name)}</figcaption></figure>')
        g.append("</div></div>")
        sections.insert(0, "".join(g))
        toc_rows.insert(0, '<li><a href="#bands-gallery"><b>밴드 구조 모아 보기</b></a></li>')

    study_name = f"study_{material}.html"
    study_link = (
        f'<a href="{study_name}">📘 {study_name} — 이론 먼저 읽기</a>'
        if (mat_dir / study_name).exists() else ""
    )

    html_doc = f"""<!DOCTYPE html><html lang="ko"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>{html.escape(material)} — 전체 결과 통합 리포트</title>
<style>
  body{{font-family:Consolas,monospace;margin:0;color:#111;background:#fff}}
  .wrap{{max-width:1100px;margin:0 auto;padding:32px 24px 100px}}
  h1{{font-size:26px}}
  .top-links a{{color:#2255aa;text-decoration:none;margin-right:14px}}
  nav.toc{{background:#f4f7fb;border:1px solid #dfe3e8;border-radius:10px;padding:18px 24px;margin:20px 0 36px}}
  nav.toc a{{color:#2255aa;text-decoration:none}}
  h2{{margin-top:0;border-bottom:3px solid #2a5db0;padding-bottom:8px}}
  .try-block{{margin:28px 0 44px;border:1px solid #dfe3e8;border-radius:10px;padding:18px 20px;background:#fff}}
  .desc{{color:#555;margin-top:0}}
  iframe{{width:100%;height:900px;border:1px solid #dfe3e8;border-radius:8px;margin-top:10px}}
  .missing{{color:#b5651d}}
  .figs{{display:grid;grid-template-columns:1fr;gap:14px;margin:12px 0}}
  .figs figure{{margin:0;border:1px solid #dfe3e8;border-radius:8px;padding:10px;background:#fafbfc}}
  .figs img{{width:100%;height:auto;display:block}}
  .figs figcaption{{font-size:12px;color:#666;margin-top:6px}}
  .nofig{{color:#777;font-size:13px}}
</style></head><body>
<div class="wrap">
<h1>{html.escape(material)} — 전체 결과 통합 리포트</h1>
<p class="top-links">{study_link}
<a href="index.html">📂 {html.escape(material)} try 목록</a>
<a href="../index.html">🏠 DFT 전체 목록</a></p>
<p>{html.escape(material)}에서 지금까지 진행한 모든 계산의 리포트를 한 문서에 모았습니다.
이 파일은 이 물질에 계산이 추가될 때마다 자동으로 다시 만들어지므로 항상 최신 상태입니다.</p>
<nav class="toc"><ul>{''.join(toc_rows)}</ul></nav>
{''.join(sections)}
</div>
</body></html>"""

    out_path = mat_dir / f"final_report_{material}.html"
    out_path.write_text(html_doc, encoding="utf-8")
    return out_path


def publish_study_doc(material: str, source_path: Path) -> Path:
    """Copy a material's theory doc onto DFT/<Material>/study_<Material>.html."""
    dest_dir = NAS_DFT_ROOT / material
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"study_{material}.html"
    shutil.copy2(source_path, dest)
    rebuild_indexes()
    return dest


def publish_and_get_links(material: str, try_name: str, source_dir: Path, description: str = "") -> dict:
    """Convenience wrapper: publish, then return UNC paths for chat replies."""
    dest = publish(material, try_name, source_dir, description)
    reports = _find_reports(dest)
    pdfs = _find_pdfs(dest)
    study_path = NAS_DFT_ROOT / material / f"study_{material}.html"
    final_path = NAS_DFT_ROOT / material / f"final_report_{material}.html"
    return {
        "folder_unc": _unc(dest),
        "report_uncs": [_unc(r) for r in reports],
        "pdf_uncs": [_unc(p) for p in pdfs],
        "index_unc": _unc(NAS_DFT_ROOT / material / "index.html"),
        "root_index_unc": _unc(NAS_DFT_ROOT / "index.html"),
        "study_unc": _unc(study_path) if study_path.exists() else None,
        "final_report_unc": _unc(final_path) if final_path.exists() else None,
    }


def print_links(links: dict) -> None:
    """Human-readable link block for terminal output -- always show this after a run."""
    print("-" * 60)
    print("웹 서버 발행 완료 (링크):")
    print(f"  폴더:      {links['folder_unc']}")
    for r in links["report_uncs"]:
        print(f"  리포트:    {r}")
    for p in links.get("pdf_uncs", []):
        print(f"  요약(PDF): {p}")
    print(f"  물질 목록: {links['index_unc']}")
    print(f"  전체 목록: {links['root_index_unc']}")
    if links.get("study_unc"):
        print(f"  이론(study): {links['study_unc']}")
    if links.get("final_report_unc"):
        print(f"  통합리포트: {links['final_report_unc']}")
    print("-" * 60)
