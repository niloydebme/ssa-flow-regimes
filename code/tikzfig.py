"""
Figures as pgfplots (TikZ), compiled to standalone PDFs with pdflatex.

Computer Modern, ticks outside on all four sides, no minor ticks, every axis ending on a
labelled tick and panel labels (a), (b), ... A figure is a grid of panels (groupplots) of equal
width and height. The data of each panel are written to .dat files next to the .tex source.
"""
import subprocess
from pathlib import Path
import numpy as np

COLORS = {'cB': '1A5E9E', 'cR': '9B2A1A', 'cG': '0D6E56', 'cA': 'B07318', 'cK': '000000', 'cGr': '8C8C8C', 'cD': '56B4E9', 'cE': 'CC79A7'}

PREAMBLE = r"""\documentclass[10pt,border=1pt]{standalone}
\usepackage{amsmath,amssymb,bm}
\usepackage{pgfplots}
\usepgfplotslibrary{groupplots}
\pgfplotsset{compat=1.17}
%s
\pgfplotsset{
  every axis/.append style={
    font=\footnotesize, scale only axis, set layers,
    tick align=outside, tick pos=both, minor tick num=0,
    xminorticks=false, yminorticks=false,
    axis line style={line width=0.6pt}, every tick/.style={line width=0.5pt, black},
    major tick length=2.5pt,
    xlabel style={yshift=2pt}, ylabel style={yshift=-2pt},
    title style={at={(0,1)}, anchor=south west, xshift=-2pt, yshift=-1pt, font=\footnotesize},
    log basis x=10, log basis y=10,
  },
  every axis legend/.append style={draw=none, fill=white, font=\scriptsize,
    inner sep=1.2pt, outer sep=0pt, nodes={inner sep=0.8pt}, /tikz/every odd column/.append style={column sep=1.8pt}, /tikz/every even column/.append style={column sep=4pt}},
  legend cell align=left,
  pts/.style={only marks, mark=*, mark size=2.1pt, mark options={draw=black, line width=0.4pt}},
  ln/.style={line width=1.2pt, mark=none},
}
\begin{document}
"""


def _colors():
    return "\n".join(rf"\definecolor{{{k}}}{{HTML}}{{{v}}}" for k, v in COLORS.items())


def write_dat(path, **cols):
    keys = list(cols)
    arr = np.column_stack([np.asarray(cols[k], float) for k in keys])
    with open(path, 'w') as f:
        f.write(' '.join(keys) + '\n')
        for row in arr:
            f.write(' '.join('nan' if not np.isfinite(v) else f'{v:.6g}' for v in row) + '\n')


# Every figure has the same frame on the page: FRAME_W x FRAME_H mm per row of
# panels, the first axis box LEFT mm from the left edge and TOP mm below the top
# edge. With a legend row below the figure the axes are AX_H high and the legend
# sits LEG mm below them; with legends inside the panels (or in a spare grid
# cell) the axes take the legend row's height, AX_H_FULL. Panel widths fill the frame.
FRAME_W, FRAME_H, AX_H, AX_H_FULL, LEFT, RIGHT, TOP, LEG, VSEP = 180, 50, 26, 32, 15, 3, 6, 11, 18


def _compile(dirpath, name, src, out_pdf):
    (dirpath / f"{name}.tex").write_text(src, encoding='utf-8')
    r = subprocess.run(['pdflatex', '-interaction=nonstopmode', f"{name}.tex"], cwd=dirpath,
                       capture_output=True, text=True)
    pdf = dirpath / f"{name}.pdf"
    if r.returncode != 0 or not pdf.exists():
        err = [l for l in r.stdout.splitlines() if l.startswith('!') or 'Error' in l][:8]
        raise RuntimeError(f"{name}: pdflatex failed: {err}")
    Path(out_pdf).write_bytes(pdf.read_bytes())
    return out_pdf


def build_raw(name, outdir, body, out_pdf, libs="calc,positioning,arrows.meta,decorations.pathreplacing", height_mm=None):
    """A TikZ drawing (schematic) in the same frame; body uses mm, origin at the lower-left corner.
    Default: FRAME_W x FRAME_H mm with y in units of FRAME_H/62 mm. With height_mm the drawing is
    FRAME_W x height_mm and y is in mm."""
    d = Path(outdir) / name; d.mkdir(parents=True, exist_ok=True)
    src = (PREAMBLE % (_colors() + "\n\\usetikzlibrary{" + libs + "}")).replace('border=1pt', 'border=0pt')
    yu, top = (FRAME_H / 62, 62) if height_mm is None else (1.0, height_mm)
    src += (f"\\begin{{tikzpicture}}[x=1mm, y={yu:.4f}mm, font=\\footnotesize]\n" + body +
            f"\n\\pgfresetboundingbox\\path (0,0) rectangle ({FRAME_W},{top});\n\\end{{tikzpicture}}\n\\end{{document}}\n")
    return _compile(d, name, src, out_pdf)


class Figure:
    """legend: 'below' (row under the figure, from the entries of panel (a); other panels may
    still carry their own inside legends), 'inside' (each panel's own legend), or 'cell'
    (the entries of panel (a) in the spare last cell of a grid)."""

    def __init__(self, name, outdir, n_cols, n_rows=1, hsep_mm=15, legend='below', legend_cols=4, legend_from=0, legend_span=None, ax_h=None, leg_rows=1, leg_font=None):
        self.name, self.dir = name, Path(outdir) / name
        self.dir.mkdir(parents=True, exist_ok=True)
        self.n, self.rows, self.hsep, self.lcols, self.legend, self.lfrom = n_cols, n_rows, hsep_mm, legend_cols, legend, legend_from
        self.lspan = legend_span   # (first, last) column under which a 'below' legend is centred; None: automatic
        self.w = (FRAME_W - LEFT - RIGHT - (n_cols - 1) * hsep_mm) / n_cols
        self.h = ax_h or (AX_H if legend == 'below' else AX_H_FULL)
        self.legfont = leg_font or r'\footnotesize'
        # frame height: the shared FRAME_H per row, or, with ax_h, the axes plus label and legend space
        self.frame_h = (FRAME_H * n_rows if ax_h is None else
                        TOP + n_rows * ax_h + (n_rows - 1) * VSEP + (LEG + 4.5 * leg_rows + 1 if legend == 'below' else 12))
        self.panels = []

    def dat(self, tag, **cols):
        fn = f"{tag}.dat"
        write_dat(self.dir / fn, **cols)
        return fn

    def panel(self, options, plots):
        """options: pgfplots axis options (str); plots: list of raw \\addplot lines."""
        self.panels.append((options, plots))

    def build(self, out_pdf):
        lab = 'abcdefghij'
        tag = 'leg' + self.name.replace('_', '')
        body = [r"\begin{tikzpicture}",
                rf"\begin{{groupplot}}[group style={{group size={self.n} by {self.rows}, horizontal sep={self.hsep}mm, vertical sep={VSEP}mm}},",
                rf"  width={self.w:.3f}mm, height={self.h}mm]"]
        named = self.legend in ('below', 'cell')
        for k, (opt, plots) in enumerate(self.panels):
            title = f"title={{({lab[k]})}}," if len(self.panels) > 1 else ""
            leg = ""
            if named and k == self.lfrom:
                leg = (rf"legend to name={tag}, legend columns={self.lcols}," +
                       (rf" legend style={{draw=none, font={self.legfont}, /tikz/every even column/.append style={{column sep=3mm}}}},"
                        if self.legend == 'below' else rf" legend style={{font={self.legfont}, inner sep=2pt}},"))
            body.append(rf"\nextgroupplot[{title}{leg}{opt}]")
            body += plots
        for _ in range(self.n * self.rows - len(self.panels)):
            body.append(r"\nextgroupplot[hide axis, xmin=0, xmax=1, ymin=0, ymax=1] \addplot[draw=none, forget plot] coordinates {(0.5,0.5)};")
        body.append(r"\end{groupplot}")
        if self.legend == 'below':
            span = self.lspan or ((1, self.n) if self.lfrom == 0 or self.lcols >= 5 else (self.lfrom + 1, self.lfrom + 1))
            body.append(rf"\node[anchor=north] at ($(group c{span[0]}r{self.rows}.south west)!0.5!(group c{span[1]}r{self.rows}.south east)+(0,-{LEG}mm)$) {{\pgfplotslegendfromname{{{tag}}}}};")
        elif self.legend == 'cell':
            body.append(rf"\node at (group c{self.n}r{self.rows}.center) {{\pgfplotslegendfromname{{{tag}}}}};")
        body.append(r"\pgfresetboundingbox")
        body.append(rf"\path ($(group c1r1.north west)+(-{LEFT}mm,{TOP}mm)$) rectangle ++({FRAME_W}mm,-{self.frame_h}mm);")
        body.append(r"\end{tikzpicture}")
        src = (PREAMBLE % (_colors() + "\n\\usetikzlibrary{calc}")).replace('border=1pt', 'border=0pt')
        src += "\n".join(body) + "\n\\end{document}\n"
        return _compile(self.dir, self.name, src, out_pdf)
