"""Assemble report chapters into a print-ready HTML and PDF.

Chapters are plain Markdown files under chapters/, concatenated in filename
order. The Markdown subset supported here is the one the report uses:
headings, paragraphs, bullet/numbered lists, tables, fenced code, blockquotes,
horizontal rules, images and inline bold/code/links. PDF printing uses the
locally installed Edge in headless mode, so no extra Python packages are needed.
"""

import argparse
import html
import re
import tempfile
import time
import json
import subprocess
import sys
from pathlib import Path

PRINT_CSS = """
@page {
  size:A4; margin:19mm 17mm 17mm;
  @top-left {content:"RAGMENTOR    /    中文百科问答"; font:8pt "Microsoft YaHei"; color:#166960}
  @bottom-right {content:counter(page) "    /    " counter(pages); font:9pt Arial; color:#395367}
}
body {font:10.5pt/1.68 "Microsoft YaHei",sans-serif; color:#21364b; margin:0; print-color-adjust:exact}
section+section,.pagebreak {break-before:page}
h1 {font-size:21pt; margin:0 0 14pt; line-height:1.4; border-top:2.2pt solid #1b8178; padding-top:10pt}
h2 {font-size:13pt; color:#126a64; margin:14pt 0 5pt}
h3 {font-size:11pt; margin:9pt 0 4pt}
h1,h2,h3 {break-after:avoid}
p {margin:0 0 7pt; text-align:justify; overflow-wrap:anywhere}
li {margin-bottom:3pt}
ul,ol {padding-left:17pt; margin:5pt 0 8pt}
table {border-collapse:collapse; width:100%; margin:8pt 0 10pt; font-size:9.3pt; break-inside:avoid}
th,td {padding:4pt 5pt; text-align:left; border-bottom:.6pt solid #c7d9dc; vertical-align:top}
th {background:#163c50; color:white}
tbody tr:nth-child(even) {background:#eef6f5}
code {font:9pt Consolas,monospace; overflow-wrap:anywhere; color:#134f59}
pre,blockquote {background:#eef6f5; border-left:3pt solid #31a391; padding:9pt; margin:8pt 0; white-space:pre-wrap}
pre {font-size:9pt; line-height:1.45}
img {display:block; max-width:100%; max-height:72mm; margin:8pt auto}
a {color:#126a64; text-decoration:none}
section:first-child h1 {font-size:23pt; padding-top:32pt; margin-bottom:12pt; line-height:1.5}
section:first-child h2 {margin-top:22pt}
.data {font-size:9.2pt; line-height:1.5}
.data table {font-size:8.7pt}
.data td,.data th {padding:2pt 4pt}
.data img {max-height:46mm}
.compact {font-size:9.8pt; line-height:1.55}
.compact td,.compact th {padding:3pt 4pt}
"""

def replay_text(report_dir):
    root = report_dir.parent / "p3/results"
    if not (root / "summary.json").is_file():
        return "本次构建未加载回放结果。"
    policy = json.loads((root / "policy.json").read_text("utf-8"))
    results = json.loads((root / "summary.json").read_text("utf-8"))["holdout"]
    lines = [f"锁定阈值为 {policy['chosen_gap_delta']}。下表仅统计未参与校准的 3,169 道题。",
             "", "| 方案 | 答对题数 | EM | 字符 F1 | 平均段数 |", "|---|---:|---:|---:|---:|"]
    for name, label in [("hybrid_top1", "固定首段"), ("hybrid_top4", "固定四段"), ("hybrid_adaptive", "分差选段")]:
        r = results[name]
        lines.append(f"| {label} | {r['exact_match_count']} | {r['exact_match_percent']:.2f}% | "
                     f"{r['character_f1_percent']:.2f}% | {r['mean_chunks']:.2f} |")
    return "\n".join(lines)


INLINE_CODE = re.compile(r"`([^`]+)`")
BOLD = re.compile(r"\*\*([^*]+)\*\*")
LINK = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
IMAGE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")


def inline(text):
    escaped = html.escape(text)
    escaped = IMAGE.sub(lambda m: '<img alt="{}" src="{}"/>'.format(m.group(1), m.group(2)), escaped)
    escaped = LINK.sub(lambda m: '<a href="{}">{}</a>'.format(m.group(2), m.group(1)), escaped)
    escaped = BOLD.sub(lambda m: "<strong>{}</strong>".format(m.group(1)), escaped)
    return INLINE_CODE.sub(lambda m: "<code>{}</code>".format(m.group(1)), escaped)


def split_row(line):
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def convert(markdown):
    lines = markdown.splitlines()
    output = []
    index = 0
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()
        if not stripped:
            index += 1
            continue
        if stripped == "<!-- pagebreak -->":
            output.append('<div class="pagebreak"></div>')
            index += 1
            continue
        if stripped.startswith("```"):
            block = []
            index += 1
            while index < len(lines) and not lines[index].strip().startswith("```"):
                block.append(html.escape(lines[index]))
                index += 1
            index += 1
            output.append("<pre><code>{}</code></pre>".format("\n".join(block)))
            continue
        if stripped.startswith("#"):
            level = len(stripped) - len(stripped.lstrip("#"))
            text = stripped[level:].strip()
            output.append("<h{0}>{1}</h{0}>".format(level, inline(text)))
            index += 1
            continue
        if stripped in ("---", "***"):
            output.append("<hr/>")
            index += 1
            continue
        if stripped.startswith("|") and index + 1 < len(lines) and set(
                lines[index + 1].strip()) <= set("|-: "):
            header = split_row(stripped)
            index += 2
            body = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                body.append(split_row(lines[index]))
                index += 1
            table = ["<table><thead><tr>"]
            table += ["<th>{}</th>".format(inline(cell)) for cell in header]
            table.append("</tr></thead><tbody>")
            for row in body:
                table.append("<tr>" + "".join(
                    "<td>{}</td>".format(inline(cell)) for cell in row) + "</tr>")
            table.append("</tbody></table>")
            output.append("".join(table))
            continue
        if stripped.startswith(("- ", "* ")):
            items = []
            while index < len(lines) and lines[index].strip().startswith(("- ", "* ")):
                items.append("<li>{}</li>".format(inline(lines[index].strip()[2:])))
                index += 1
            output.append("<ul>{}</ul>".format("".join(items)))
            continue
        if re.match(r"^\d+\.\s", stripped):
            items = []
            while index < len(lines) and re.match(r"^\d+\.\s", lines[index].strip()):
                items.append("<li>{}</li>".format(
                    inline(re.sub(r"^\d+\.\s", "", lines[index].strip()))))
                index += 1
            output.append("<ol>{}</ol>".format("".join(items)))
            continue
        if stripped.startswith(">"):
            items = []
            while index < len(lines) and lines[index].strip().startswith(">"):
                items.append(inline(lines[index].strip().lstrip(">").strip()))
                index += 1
            output.append("<blockquote>{}</blockquote>".format("<br/>".join(items)))
            continue
        paragraph = []
        while index < len(lines) and lines[index].strip() and not lines[index].strip().startswith(
                ("#", "|", "```", "- ", "* ", ">", "---")) and not re.match(
                    r"^\d+\.\s", lines[index].strip()):
            paragraph.append(inline(lines[index].strip()))
            index += 1
        output.append("<p>{}</p>".format(" ".join(paragraph)))
    return "\n".join(output)


def resolve_images(markdown, base_dir):
    def replace(match):
        target = match.group(2)
        if target.startswith(("http://", "https://", "data:")):
            return match.group(0)
        path = (base_dir / target).resolve()
        return "![{}]({})".format(match.group(1), path.as_uri())

    return IMAGE.sub(replace, markdown)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--no-pdf", action="store_true")
    args = parser.parse_args()
    report_dir = (args.report_dir or Path(__file__).resolve().parent).resolve()
    chapters_dir = report_dir / "chapters"
    chapters = sorted(chapters_dir.glob("*.md"))
    if not chapters:
        raise RuntimeError("No chapters found in " + str(chapters_dir))
    output_html = (args.output or report_dir / "report.html").resolve()

    body = []
    combined = []
    for chapter in chapters:
        markdown = chapter.read_text(encoding="utf-8")
        markdown = markdown.replace("<!-- replay-results -->", replay_text(report_dir))
        combined.append(re.sub(r"\]\(\.\./([^)]*)\)", r"](\1)", markdown).strip())
        style = {"03": "data", "05": "compact", "07": "compact", "08": "compact"}.get(chapter.name[:2], "")
        markdown = re.sub(r"(?<!!)\[([^]]+)\]\((\.\./[^)]+)\)",
                          lambda m: m.group(1), markdown)
        body.append(f'<section class="{style}">' + convert(resolve_images(markdown, chapter.parent)) + "</section>")
    document = "<!doctype html><html lang=\"zh-CN\"><head><meta charset=\"utf-8\"/>" \
               "<title>课程报告</title><style>{}</style></head><body>{}</body></html>".format(
                   PRINT_CSS, "\n".join(body))
    output_html.write_text(document, encoding="utf-8")
    output_html.with_suffix(".md").write_text("\n\n".join(combined) + "\n", encoding="utf-8")
    print("HTML:", output_html)

    if args.no_pdf:
        return
    edge = Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe")
    if not edge.is_file():
        edge = Path("C:/Program Files/Microsoft/Edge/Application/msedge.exe")
    if not edge.is_file():
        print("Edge not found; PDF step skipped", file=sys.stderr)
        return
    pdf_path = output_html.with_suffix(".pdf")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        staged = Path(tmp) / "report.pdf"
        process = subprocess.Popen(
            [str(edge), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
             "--user-data-dir=" + str(Path(tmp) / "profile"),
             "--print-to-pdf=" + str(staged), output_html.as_uri()],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            for _ in range(240):
                if staged.exists() and staged.read_bytes().rstrip().endswith(b"%%EOF"):
                    break
                time.sleep(.25)
            else:
                raise RuntimeError("Edge did not produce a complete PDF")
            pdf_path.write_bytes(staged.read_bytes())
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    # Some Edge profiles keep a helper alive after printing.
                    pass
    print("PDF:", pdf_path, pdf_path.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
