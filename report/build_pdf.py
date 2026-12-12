"""Typeset report_final.md (needs: pip install markdown; Google Chrome).

Typeset report.md as a compact, academic-style PDF (letter, 11pt body).

Main report = everything through References (must be <= 8 pages).
Appendix (supplementary, allowed beyond the limit) = hyperparameter table + ball-speed figure.
"""
import re
import subprocess
import sys

import os

import markdown

HERE = os.path.dirname(os.path.abspath(__file__))

FIG = os.path.join(os.path.dirname(HERE), "figures") + "/"
src = open(os.path.join(HERE, "report_final.md")).read()
src = src.replace("FIG/", "file://" + FIG)
src = re.sub(r"\[image: (\S+) (\d+%)\]",
             lambda m: f'<div class="fig"><img src="file://{FIG}{m.group(1)}" style="width:{m.group(2)}"></div>', src)
# figure captions -> styled
src = re.sub(r"^\*(Figure [A0-9]+\..*?)\*$", r'<p class="cap">\1</p>', src, flags=re.M)

body = markdown.markdown(src, extensions=["tables", "sane_lists", "md_in_html"])
css = """
@page { size: letter; margin: 0.75in 0.8in; }
body { font-family: 'DejaVu Serif', serif; font-size: 11pt; line-height: 1.3; color: #111; }
h1 { font-size: 16pt; text-align: center; margin: 0 0 6pt; line-height: 1.2; }
h2 { font-size: 14pt; margin: 12pt 0 4pt; }
h3 { font-size: 12.2pt; margin: 9pt 0 3pt; }
p { margin: 0 0 5pt; text-align: justify; }
ul, ol { margin: 0 0 5pt; padding-left: 18pt; }
li { margin: 0 0 1.5pt; }
table { border-collapse: collapse; margin: 4pt auto 7pt; font-size: 8.8pt; line-height: 1.22; }
th, td { border-top: 0.5pt solid #999; border-bottom: 0.5pt solid #999; padding: 2pt 5pt; text-align: left; vertical-align: top; }
th { border-top: 1pt solid #111; border-bottom: 1pt solid #111; }
.fig { text-align: center; margin: 5pt 0 2pt; page-break-inside: avoid; }
.cap { font-size: 8.8pt; line-height: 1.25; margin: 0 0 8pt; text-align: left; }
code { font-size: 9pt; }
.refs p { padding-left: 16pt; text-indent: -16pt; margin: 0 0 3pt; text-align: left; }
body > p:nth-of-type(1) { text-align: center; }
.pagebreak { page-break-before: always; }
.row { display: flex; gap: 14pt; align-items: flex-start; page-break-inside: avoid; margin: 4pt 0 6pt; }
.row > div { flex: 1; }
.row > div:first-child { flex: 0.8; }
.row img { width: 100%; }
h2 + p, h3 + p { margin-top: 0; }
"""
html = f"<!DOCTYPE html><html><head><meta charset='utf-8'><style>{css}</style></head><body>{body}</body></html>"
open(os.path.join(HERE, "report.html"), "w").write(html)
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "report.pdf")
subprocess.run(["google-chrome", "--headless", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer",
                "--allow-file-access-from-files", f"--print-to-pdf={out}",
                "file://" + os.path.join(HERE, "report.html")], check=True, capture_output=True)
print("wrote", out)
