"""Render a Markdown file to a Notion-styled A4 PDF with WeasyPrint.

Usage: python notion_pdf.py SRC.md OUT.pdf [--font-size 9.5] [--title "Project Proposal"]
"""
import argparse
import re
from pathlib import Path

import markdown
from weasyprint import HTML

CSS = """
@page { size: A4; margin: 14mm 16mm 14mm 16mm; }
html { font-family: 'Liberation Sans', 'DejaVu Sans', sans-serif; font-size: %(fs)spt;
       color: #37352f; line-height: 1.45; }
body { margin: 0; }
h1.page-title { font-size: 2.35em; font-weight: 700; margin: 0 0 0.35em; letter-spacing: -0.01em; }
h2 { font-size: 1.45em; font-weight: 600; line-height: 1.3; margin: 0.2em 0 0.3em; }
h3 { font-size: 1.2em; font-weight: 600; margin: 1.0em 0 0.25em; }
p { margin: 0.28em 0; }
strong { font-weight: 600; }
ul, ol { margin: 0.2em 0 0.3em; padding-left: 1.5em; }
li { margin: 0.12em 0; }
li > ul { margin: 0.1em 0; list-style-type: circle; }
code { font-family: 'DejaVu Sans Mono', monospace; font-size: 0.82em; color: #eb5757;
       background: rgba(135, 131, 120, 0.15); border-radius: 3px; padding: 0.1em 0.3em; }
table { border-collapse: collapse; margin: 0.45em 0 0.5em; font-size: 0.95em; break-inside: avoid; }
td:first-child { white-space: nowrap; }
th, td { border: 1px solid #e9e9e7; padding: 0.3em 0.6em; text-align: left; vertical-align: top; }
th { background: #f7f6f3; font-weight: 600; color: #37352f; }
.refs p { margin: 0.12em 0; font-size: 0.92em; }
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--font-size", type=float, default=9.5)
    ap.add_argument("--title", default="Project Proposal")
    args = ap.parse_args()

    md = args.src.read_text()
    # 표 바로 뒤에 목록이 붙어 있으면 표의 일부로 읽히므로 빈 줄을 넣는다.
    md = re.sub(r"(\|\s*\n)(- )", r"\1\n\2", md)
    body = markdown.markdown(md, extensions=["tables", "sane_lists"])
    # 참고문헌 절을 작은 글씨로 묶는다.
    body = re.sub(r"(<h3>4\. References</h3>)(.*)$", r'\1<div class="refs">\2</div>', body, flags=re.S)
    html = (f"<html><head><meta charset='utf-8'><style>{CSS % {'fs': args.font_size}}</style></head>"
            f"<body><h1 class='page-title'>{args.title}</h1>{body}</body></html>")
    doc = HTML(string=html).render()
    doc.write_pdf(args.out)
    print(f"pages={len(doc.pages)} -> {args.out}")


if __name__ == "__main__":
    main()
