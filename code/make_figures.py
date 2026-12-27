"""
Figures of the paper as pgfplots (TikZ) drawings in one frame of 180 mm width (tikzfig.py).
PDFs go to figures/, the TikZ sources and their data tables to build/<name>/.

Fig. 1  method                      Fig. 7  detectability of a transition
Fig. 2  the 11 simulated cases      Fig. 8  detection and identification against noise
Fig. 3  checks of the theory        Fig. 9  types of gauge noise
Fig. 4  exponent estimates          Fig. 10 identification examples
Fig. 5  statistic on one record     Fig. 11 identification per case and noise type
Fig. 6  calibration                 Fig. 12 field tests

    python make_figures.py              all figures and the graphical abstract
    python make_figures.py fig05 ga     selected figures
"""
import sys, json
import numpy as np
from paths import RESULTS, FIGURES, BUILD
from tikzfig import Figure as _Figure, build_raw
from detect import hankel, bourdet_derivative, REGIMES
from transitions import intervals
from field_tests import FD
from progress import Progress

OUT = FIGURES; TZ = BUILD
D = np.load(RESULTS / "base_cases.npz"); T = D['t_hr']; TAU = np.log(T)
CASES = [c for c in D.files if c != 't_hr']
MP = {c: intervals(c, T, D[c])[1] for c in CASES}
NREG = dict((name, n) for n, name in REGIMES)
LOGX = r"xmode=log, ymode=log,"
AXH = {2: 34, 3: 30, 4: 30}           # one panel height per layout


def Figure(name, outdir, n_cols, n_rows=1, **kw):
    """Figure frame with the panel height and legend font shared by all figures of the paper."""
    kw.setdefault('ax_h', AXH[n_cols]); kw.setdefault('leg_font', r'\scriptsize')
    if n_cols == 2: kw['hsep_mm'] = 17
    return _Figure(name, outdir, n_cols, n_rows, **kw)


def ticks(lo, hi, step=1):
    return ",".join(f"1e{e}" for e in range(lo, hi + 1, step))


def fig01():
    """Schematic of the method: (a) record and windows in uniform log time with the regime model
    (Prop. 2.1), (b) Hankel embedding, base subspace and statistic (Eq. 1, Remark 2.4), (c) consensus,
    calibrated two-sided detection (Prop. 2.5) and identification from the recurrence root (Cor. 2.2)."""
    # (a) record curve below a row of sample cells
    xs = np.linspace(0, 1, 60)
    y = 0.45 / (1 + np.exp(-14 * (xs - 0.2))) + 0.45 * np.log1p(np.exp(25 * (xs - 0.55))) / 25 / 0.45 + 0.05
    curve = " ".join(f"({4 + 52 * a:.2f},{13 + 20 * b:.2f})" for a, b in zip(xs, y))
    ncell, x0, w = 13, 4, 4
    cx = [x0 + w / 2 + w * k for k in range(ncell)]
    cy = list(np.interp([(c - 4) / 52 for c in cx], xs, 13 + 20 * y))
    cells = []
    for k in range(ncell):
        fill = 'cB!25' if 3 <= k <= 7 else ('cR!25' if 8 <= k <= 10 else 'cG!8')
        cells.append(rf"\filldraw[fill={fill}, draw=cGr!70, line width=0.3pt] ({x0 + k * w},44) rectangle ++({w},5);")
        cells.append(rf"\draw[cGr!70, line width=0.3pt] ({cx[k]:.2f},{cy[k]:.2f}) -- ({cx[k]:.2f},44); \fill[cK] ({cx[k]:.2f},{cy[k]:.2f}) circle[radius=0.35mm];")

    # (b) Hankel grids, cells 6.5 mm wide so that 8 pt entries fit: base L=4 x K=4, test 4 x 3
    CW, CH = 7, 5
    def grid(xl, yt, nr, nc, col, off, entries, CW=CW):
        out = []
        for r_ in range(nr):
            for c_ in range(nc):
                lev = 12 + 7 * ((r_ + c_ + off) % 5)
                out.append(rf"\filldraw[fill={col}!{lev}, draw=white, line width=0.4pt] ({xl + c_ * CW},{yt - r_ * CH}) rectangle ++({CW},-{CH});")
        for (r_, c_), s_ in entries.items():
            out.append(rf"\node[inner sep=0pt] at ({xl + c_ * CW + CW / 2},{yt - r_ * CH - CH / 2}) {{{s_}}};")
        out.append(rf"\draw[line width=0.4pt] ({xl},{yt}) rectangle ++({nc * CW},{-nr * CH});")
        return out
    gb = grid(70, 55, 4, 4, 'cB', 0, {(0, 0): '$x_i$', (0, 1): '$x_{i+1}$', (1, 0): '$x_{i+1}$', (3, 3): r'$\ddots$'})
    gt = grid(101.5, 55, 4, 3, 'cR', 5, {(0, 0): '$x_{i+N}$', (1, 0): r'$\vdots$'}, CW=7.5)

    # (c) mini sketches
    zz = np.linspace(0, 1, 50)
    z = 0.15 + 0.08 * np.sin(23 * zz) + 0.7 * np.exp(-((zz - 0.3) / 0.06) ** 2) + 0.55 * np.exp(-((zz - 0.8) / 0.05) ** 2)
    zline = " ".join(f"({134 + 40 * a:.2f},{42 + 14 * b:.2f})" for a, b in zip(zz, z))
    body = rf"""
\tikzset{{arr/.style={{-{{Stealth[length=1.8mm, width=1.4mm]}}, line width=0.5pt}}}}
% ---------------- (a) record in uniform log time
\node[anchor=north west] at (0,62) {{(a)}};
\draw[line width=0.5pt, -{{Stealth[length=1.5mm]}}] (3,10) -- (58,10) node[below left, inner sep=1pt] {{$\tau_j=\ln t_0+j\Delta\tau$}};
\draw[cK, line width=0.7pt] plot[smooth] coordinates {{{curve}}};
{chr(10).join(cells)}
\node[anchor=east, inner sep=1pt] at ({x0 - 0.3},46.5) {{$x_j$}};
\draw[decorate, decoration={{brace, amplitude=1.4mm}}, line width=0.5pt, cB] ({x0 + 3 * w},49.6) -- ({x0 + 8 * w},49.6) node[midway, above=1.6mm] {{base, $N$}};
\draw[decorate, decoration={{brace, amplitude=1.4mm}}, line width=0.5pt, cR] ({x0 + 8 * w},49.6) -- ({x0 + 11 * w},49.6) node[midway, above=1.6mm] {{test, $M$}};
\node[fill=white, inner sep=0.8pt, align=center] at (41.5,38) {{one regime, rank $\le2$:\\ $x_j=a'+b'j$ or $a+b'c^{{\,j}}$}};
\node[fill=white, inner sep=0.8pt, align=left, anchor=west] at (3.5,31.5) {{despiked and\\ prewhitened}};
\draw[arr] ({x0 + 1 * w},4) -- ({x0 + 4 * w},4) node[right] {{slide $i$}};
% ---------------- (b) embedding, subspace and statistic
\node[anchor=north west] at (61.5,56.5) {{(b)}};
{chr(10).join(gb)}
{chr(10).join(gt)}
\draw[decorate, decoration={{brace, amplitude=1mm, mirror}}, line width=0.5pt] (69.3,55) -- (69.3,35) node[midway, left=1.3mm] {{$L$}};
\node at (84,31.5) {{$\bm{{X}}_{{\mathrm{{b}}}}\in\mathbb{{R}}^{{L\times K}}$}};
\node at (112.75,31.5) {{$\bm{{X}}_{{\mathrm{{t}}}}\in\mathbb{{R}}^{{L\times K_t}}$}};
\draw[arr, cB] ({x0 + 5.5 * w},56.5) .. controls (34,60) and (62,60) .. (76.5,55.4);
\draw[arr, cR] ({x0 + 9.5 * w},56.5) .. controls (60,59.3) and (100,59.3) .. (106,55.4);
\foreach \c in {{0,1}} {{ \filldraw[fill=cB!45, draw=cB, line width=0.4pt] (77.75+\c*5,24.5) rectangle ++(4,-13); }}
\node at (79.75,18) {{$\bm{{u}}_1$}}; \node at (84.75,18) {{$\bm{{u}}_2$}};
\node[below, align=center] at (81,11.3) {{$\bm{{U}}_r$, rank $r$\\ by Gavish--Donoho}};
\draw[arr] (82.25,28.6) -- (82.25,25) node[midway, left] {{SVD}};
\node[draw, circle, line width=0.5pt, minimum size=10.5mm, fill=white, inner sep=0pt] (S) at (112.75,18) {{$S_i(L)$}};
\draw[arr, cR] (112.75,28.6) -- (S.north);
\draw[arr, cB] (88,18) -- (S.west);
\node[align=center] at (113,5.6) {{$\dfrac{{\|(\bm{{I}}-\bm{{U}}_r\bm{{U}}_r^{{\mathsf T}})\bm{{X}}_{{\mathrm{{t}}}}\|_F^2/K_t}}{{\sum_{{k>r}}s_k^2/K}}$}};
% ---------------- (c) consensus, detection and identification
\node[anchor=north west] at (124,62) {{(c)}};
\node at (154,60.2) {{$Z_i=\mathrm{{med}}_{{L\in[7,N/2]}}\,\hat z_i(L)$}};
\draw[line width=0.5pt] (134,57.5) -- (134,42) -- (174,42);
\draw[cB, line width=0.7pt] plot[smooth] coordinates {{{zline}}};
\draw[cK, dashed, line width=0.5pt] (134,49) -- (174,49) node[right, text=cK] {{$z_\alpha$}};
\foreach \xx in {{143.8,163.9}} {{ \draw[cR, dashed, line width=0.5pt] (\xx,42) -- (\xx,57.5); }}
\node[anchor=north west, inner sep=1pt] at (134.5,57.5) {{$Z_i$}};
\draw[arr] (S.east) to[out=0, in=180] (133.5,49.5);
\draw[arr] (154,41) -- (154,35);
\node[anchor=west, align=left, inner sep=1pt] at (155,38.3) {{$\alpha=0.05$, $\rightleftarrows$\\ model-confirmed}};
\draw[line width=0.5pt] (134,34.5) -- (134,10) -- (174,10);
\draw[cK, line width=0.7pt] plot[smooth] coordinates {{(135,14) (138,24) (141,28) (145,24) (148,19) (152,18) (160,18) (165,19.5) (169,25) (173,31)}};
\draw[cA, line width=1.4pt] (135,14) -- (139.5,26);
\draw[cR, line width=1.4pt] (148.5,18) -- (163,18);
\draw[cA, line width=1.4pt] (166.5,21.5) -- (173,31);
\foreach \xx in {{143.8,163.9}} {{ \draw[cR, dashed, line width=0.5pt] (\xx,10) -- (\xx,34.5); }}
\node[anchor=north west, inner sep=1pt] at (134.5,34.5) {{$\Delta p'$}};
\node[text=cA] at (139.3,12.6) {{$n=1$}};
\node[text=cR] at (155.5,21.2) {{$n=0$, $m'$}};
\node[text=cA] at (169,12.6) {{$n=1$}};
\node at (154,13.2) {{$n=\ln|\hat c|/\Delta\tau$}};
\node[anchor=west] at (134,5.2) {{$kh=70.6\,qB\mu/m'$}};
"""
    build_raw('fig01', TZ, body, OUT / "fig01.pdf")


def fig02():
    """The 11 simulated cases in four families, derivative normalised by m' (codes as in Table 1)."""
    E = np.load(RESULTS / "ext_cases.npz")
    f = Figure('fig02', TZ, 4, hsep_mm=8, legend='inside')
    def g1(c):
        return T, np.gradient(D[c], TAU) / MP[c]
    def ex(c):
        t = E[c + '_t']; return t, np.abs(np.gradient(E[c], np.log(t))) / float(E[c + '_m'])
    fams = [[(g1, 'homog_k10_S5', 'H1'), (g1, 'homog_k50_S2', 'H2'), (g1, 'homog_k200_S0', 'H3')],
            [(g1, 'fault_k50_S2', 'F'), (g1, 'comp_k50_10_S2', 'C'), (ex, 'channel', 'CH')],
            [(ex, 'frac_inf', 'FI'), (ex, 'frac_fin', 'FF'), (ex, 'dualpor', 'DP')],
            [(ex, 'bu_homog', 'BH'), (ex, 'bu_fault', 'BF')]]
    for k, fam in enumerate(fams):
        pl = []
        for (src, c, code), col in zip(fam, ('cB', 'cR', 'cG')):
            t, d = src(c); keep = d > 1e-2
            fn = f.dat(f"{code}_d", t=t[keep][::2], d=d[keep][::2])
            pl.append(rf"\addplot[ln, {col}] table[x=t, y=d] {{{fn}}}; \addlegendentry{{{code}}}")
        xl = r'$t_e$ [hour]' if k == 3 else r'$t$ [hour]'
        left = k == 0
        yl = r", ylabel={$\Delta p'/m'$ [-]}" if left else r", yticklabels={}"
        rng = rf"xmin=1e-4, xmax=1e4, xtick={{{ticks(-4, 4, 2)}}}"     # as Figs. 10 and 12
        f.panel(LOGX + rng + rf", ymin=1e-2, ymax=1e2, ytick={{{ticks(-2, 2)}}},"
                rf"xlabel={{{xl}}}{yl}, legend pos={'south west' if k == 3 else 'north east' if k == 2 else 'south east'}", pl)
    f.build(OUT / "fig02.pdf")


def fig03():
    tc = json.load(open(RESULTS / "theory_checks.json"))
    f = Figure('fig03', TZ, 3, legend='inside')
    leg = (r"legend style={font=\scriptsize, fill=none, draw=none, /tikz/every even column/.append style={column sep=3pt}},"
           r" legend cell align=left")
    # (a) five regimes and a transition; pseudo-steady state has the form of storage plus a constant
    tau = TAU[:60]
    regs = [('radial', 1 + 0.3 * tau, 'cR', '*'), ('storage', np.exp(tau), 'cA', 'square*'),
            ('linear', 2 + np.exp(0.5 * tau), 'cG', 'triangle*'), ('bilinear', 2 + np.exp(0.25 * tau), 'cB', 'diamond*'),
            ('spherical', 5 - np.exp(-0.5 * tau), 'cGr', 'pentagon*'),
            ('transition', np.log1p(np.exp(tau - tau.mean())) + 0.2 * np.tanh(tau - tau.mean()), 'cK', '*')]
    plots = [r"\begin{pgfonlayer}{axis background}\fill[cGr!18] (axis cs:0,1e-20) rectangle (axis cs:10,1e-14);\end{pgfonlayer}"]
    for name, x, col, mk in regs:
        s = np.linalg.svd(hankel(x, 20), compute_uv=False)
        fn = f.dat(f"sv_{name}", k=np.arange(1, 10), s=np.maximum(s[:9] / s[0], 1e-19))
        plots.append(rf"\addplot[pts, mark={mk}, fill={col}] table[x=k, y=s] {{{fn}}}; \addlegendentry{{{name}}}")
    f.panel(r"ymode=log, xmin=0, xmax=10, xtick={0,2,...,10}, ymin=1e-20, ymax=1e0, ytick={1e-20,1e-15,1e-10,1e-5,1e0}, clip=false,"
            r"xlabel={index $k$}, ylabel={$s_k/s_1$ [-]}, legend columns=2, legend style={at={(0.02,0.31)}, anchor=south west}, " + leg, plots)
    # (b) single window lengths; the consensus is dashed in the colour of its measure
    labs = [k for k in tc['window'] if k != 'consensus']
    Ls = [int(k.split('=')[1]) for k in labs]
    plots = []
    for j, col, mk, name in [(0, 'cB', '*', 'hit rate'), (2, 'cG', 'triangle*', 'radial window'), (1, 'cR', 'square*', 'false alarms')]:
        fn = f.dat(f"L_{j}", L=Ls, v=[tc['window'][k][j] for k in labs])
        plots.append(rf"\addplot[pts, mark={mk}, fill={col}] table[x=L, y=v] {{{fn}}}; \addlegendentry{{{name}}}")
        plots.append(rf"\addplot[{col}, dashed, line width=0.7pt, forget plot] coordinates {{(5,{tc['window']['consensus'][j]}) (25,{tc['window']['consensus'][j]})}};")
    f.panel(r"xmin=5, xmax=25, xtick={5,10,15,20,25}, ymin=0, ymax=1, ytick={0,0.2,...,1},"
            r"xlabel={window length $L$}, ylabel={rate or count per record [-]}, legend style={at={(0.97,0.40)}, anchor=east}, " + leg, plots)
    # (c) direction of the test, the two transitions separated by a line
    plots = [r"\draw[cK, line width=0.4pt] (axis cs:1.5,0) -- (axis cs:1.5,1);"]
    for j, (k, col, mk) in enumerate([('forward', 'cB', '*'), ('backward', 'cA', 'square*'), ('both', 'cG', 'triangle*')]):
        x = np.array([1, 2]) + (j - 1) * 0.22
        coords = " ".join(f"({a:.2f},{b})" for a, b in zip(x, tc['asymmetry'][k]))
        plots.append(rf"\addplot[pts, mark={mk}, fill={col}] coordinates {{{coords}}}; \addlegendentry{{{k if k != 'both' else 'two-sided'}}}")
    f.panel(r"xmin=0.5, xmax=2.5, xtick={1,2}, xticklabel style={align=center}, xticklabels={storage to\\radial, radial to\\late regime},"
            r"ymin=0, ymax=1, ytick={0,0.2,...,1}, ylabel={hit rate [-]}, legend style={at={(0.03,0.03)}, anchor=south west}, " + leg, plots)
    f.build(OUT / "fig03.pdf")


def fig04():
    ec = json.load(open(RESULTS / "exponent_check.json"))   # columns: [differenced rank 1, undifferenced rank 2]
    LEG = (r"legend style={font=\scriptsize, fill=none, draw=none, /tikz/every even column/.append style={column sep=3pt}},"
           r" legend cell align=left")
    STY = [('cB', '*', 'differenced'), ('white', 'o', 'undifferenced')]
    EB = r"error bars/.cd, y dir=both, y explicit, error bar style={line width=0.4pt, black}"

    f = Figure('fig04', TZ, 2, hsep_mm=17, legend='inside')

    # (a) estimation error of the median against the true exponent, bars of the interquartile range
    syn = ec['synthetic']
    a = [r"\draw[cK, line width=0.4pt] (axis cs:-1,0) -- (axis cs:1.5,0);"]
    for col, (fill, mk, name) in enumerate(STY):
        xs = [v['true'] + (col - 0.5) * 0.06 for v in syn.values()]
        ys = [v['noisy']['median'][col] - v['true'] for v in syn.values()]
        es = [v['noisy']['iqr'][col] / 2 for v in syn.values()]
        fn = f.dat(f"syn_{col}", x=xs, y=ys, e=es)
        a.append(rf"\addplot[pts, mark={mk}, fill={fill}, {EB}] table[x=x, y=y, y error=e] {{{fn}}}; \addlegendentry{{{name}}}")
    f.panel(r"xmin=-1, xmax=1.5, ymin=-0.1, ymax=0.1, xtick={-1,-0.5,...,1.5}, ytick={-0.1,-0.05,...,0.1},"
            r" yticklabel style={/pgf/number format/fixed, /pgf/number format/precision=2},"
            r" xlabel={true $n$ [-]}, ylabel={error in $n$ [-]}, clip=false,"
            r" legend columns=2, legend style={at={(0.5,0.03)}, anchor=south}, " + LEG, a)

    # (b) one-decade segments of the simulated records: noise-free, eps = 0.01 and 0.05 at each case
    # radial segments first, pseudo-steady last, so the widest label has one neighbour
    segs = list(ec['segments'].items()); segs = [segs[0], segs[2], segs[3], segs[1]]
    NAMES = ['H2\\\\radial', 'F\\\\second radial', 'C\\\\outer radial', 'H3\\\\pseudo-steady']
    b = []
    for col, (fill, mk, name) in enumerate(STY):
        xs, ys, es = [], [], []
        for j, (k, v) in enumerate(segs):
            if col == 1 and 'radial' not in k:          # the undifferenced root only for the radial segments
                continue
            for q, key in enumerate(['noise_free', 'noise_0.01', 'noise_0.05']):
                med = v[key] if key == 'noise_free' else v[key]['median']
                iqr = 0.0 if key == 'noise_free' else v[key]['iqr'][col]
                xs.append(j + 1 + (q - 1) * 0.22 + (col - 0.5) * 0.08); ys.append(med[col]); es.append(iqr / 2)
        fn = f.dat(f"seg_{col}", x=xs, y=ys, e=es)
        b.append(rf"\addplot[pts, mark={mk}, fill={fill}, {EB}] table[x=x, y=y, y error=e] {{{fn}}}; \addlegendentry{{{name}}}")
    f.panel(r"xmin=0.5, xmax=4.5, xtick={1,2,3,4}, xticklabel style={align=center}, xticklabels={" + ", ".join("{" + n + "}" for n in NAMES) + "},"
            r" ymin=-1.5, ymax=1.5, ytick={-1.5,-1,...,1.5}, ylabel={estimated $n$ [-]}, clip=false,"
            r" legend style={at={(0.03,0.03)}, anchor=south west}, " + LEG, b)
    f.build(OUT / "fig04.pdf")


def fig05():
    ex = json.load(open(RESULTS / "extra_figdata.json")); tr = ex['trace']; M = ex['M']
    f = Figure('fig05', TZ, 2, hsep_mm=17, legend='inside')
    idx = np.arange(len(T))

    def series(v, shift):
        v = np.array(v, float); v[v < -50] = np.nan
        j = idx + shift; ok = (j >= 0) & (j < len(T)) & np.isfinite(v)
        return T[j[ok]], v[ok]
    a = []
    for k, (L, v) in enumerate(tr['forward']['perL'].items()):
        tx, vy = series(v, M)
        fn = f.dat(f"perL_{L}", t=tx[::2], z=vy[::2])
        a.append(r"\addplot[cGr, line width=0.4pt" + ("" if k == 0 else ", forget plot") + rf"] table[x=t, y=z] {{{fn}}};"
                 + (r"\addlegendentry{single $L$}" if k == 0 else ""))
    tx, vy = series(tr['forward']['consensus'], M)
    fn_f = f.dat("cons_f", t=tx, z=vy)
    a.append(rf"\addplot[cB, line width=1.2pt] table[x=t, y=z] {{{fn_f}}}; \addlegendentry{{consensus $Z_i$}}")
    a.append(r"\addplot[cK, dashed, line width=0.7pt, domain=1e-3:1e4, samples=2] {1}; \addlegendentry{threshold}")
    tx, vy = series(tr['backward']['consensus'], -M)
    fn_b = f.dat("cons_b", t=tx, z=vy)
    b = [rf"\addplot[cB, line width=1.2pt] table[x=t, y=z] {{{fn_f}}}; \addlegendentry{{forward}}",
         rf"\addplot[cA, line width=1.2pt] table[x=t, y=z] {{{fn_b}}}; \addlegendentry{{backward}}",
         r"\addplot[cK, dashed, line width=0.7pt, domain=1e-3:1e4, samples=2] {1}; \addlegendentry{threshold}",
         r"\addlegendimage{cB, dashed, line width=0.7pt}\addlegendentry{detection}"]
    for i in tr['detections']:
        b.append(rf"\draw[cB, dashed, line width=0.7pt] (axis cs:{T[i]:.5g},-2) -- (axis cs:{T[i]:.5g},4);")
    opt = (r"xmode=log, xmin=1e-3, xmax=1e4, xtick={" + ticks(-3, 4) + r"}, ymin=-2, ymax=4, ytick={-2,...,4},"
           r"xlabel={$t$ [hour]}, ylabel={$Z_i/z_\alpha$ [-]}, clip mode=individual, legend style={at={(0.6,0.97)}, anchor=north},")
    f.panel(opt, a)
    f.panel(opt, b)
    f.build(OUT / "fig05.pdf")


def fig06():
    ex = json.load(open(RESULTS / "extra_figdata.json"))
    tc = json.load(open(RESULTS / "theory_checks.json"))
    f = Figure('fig06', TZ, 3, legend='inside')
    LEG = (r"legend style={font=\scriptsize, fill=none, draw=none, /tikz/every even column/.append style={column sep=3pt}},"
           r" legend cell align=left")
    mx = np.array(ex['null_max'])
    edges = np.arange(0.0, 1.6001, 0.1)
    h, _ = np.histogram(mx, bins=edges)
    fn = f.dat("hist", x=edges, y=np.r_[h / len(mx), 0])
    a = [rf"\addplot[ybar interval, fill=cB!35, draw=cB, line width=0.4pt, area legend] table[x=x, y=y] {{{fn}}}; \addlegendentry{{null records}}",
         r"\addplot[cK, dashed, line width=0.7pt] coordinates {(1,0) (1,0.4)}; \addlegendentry{threshold}"]
    styles = [('linear', 'cG', 'triangle*'), ('bilinear', 'cB', 'diamond*'), ('pseudo-steady', 'cA', 'square*')]
    f.panel(r"xmin=0, xmax=1.6, xtick={0,0.4,...,1.6}, ymin=0, ymax=0.4, ytick={0,0.1,...,0.4},"
            r"xlabel={$\max_i Z_i/z_\alpha$ [-]}, ylabel={fraction of records [-]}, legend pos=north west, " + LEG, a)
    keys = list(tc['null_fa'])[:4]
    fn = f.dat("nullfa", k=np.arange(1, 5), fa=[tc['null_fa'][k] for k in keys])
    b = [rf"\addplot[pts, fill=cB] table[x=k, y=fa] {{{fn}}}; \addlegendentry{{measured}}",
         r"\addplot[cK, dashed, line width=0.7pt] coordinates {(0.5,0.05) (4.5,0.05)}; \addlegendentry{$\alpha$}"]
    f.panel(r"xmin=0.5, xmax=4.5, xtick={1,2,3,4}, xticklabel style={align=center}, xticklabels={calibration\\null, slope\\0.3, noise\\$10^{-2}$, noise\\$10^{-4}$}, ymin=0, ymax=0.1, ytick={0,0.02,...,0.1},"
            r"yticklabel style={/pgf/number format/fixed, /pgf/number format/precision=2}, clip=false,"
            r"ylabel={false-alarm rate [-]}, legend pos=north east, " + LEG, b)
    c = []
    Cf = json.load(open(RESULTS / "confirm_study.json"))
    conf = np.array([[Cf['curved'][f"{k}|{r}"]['confirmed'] for r in Cf['rel']] for k, _, _ in styles]).max(axis=0)
    fn = f.dat("curved_conf", r=Cf['rel'], fa=conf)   # all three regimes give zero after confirmation
    c.append(rf"\addplot[only marks, mark=o, mark size=3pt, cK, line width=0.5pt, forget plot] table[x=r, y=fa] {{{fn}}};")
    for k, col, mk in styles:
        fn = f.dat(f"curved_{k}", r=ex['curved']['rel'], fa=ex['curved'][k])
        c.append(rf"\addplot[pts, mark={mk}, fill={col}] table[x=r, y=fa] {{{fn}}}; \addlegendentry{{{k}}}")
    Cf = json.load(open(RESULTS / "confirm_study.json"))
    c.append(r"\addlegendimage{only marks, mark=o, mark size=3pt, cK, line width=0.5pt} \addlegendentry{confirmed}")
    f.panel(r"xmode=log, xmin=1e-7, xmax=1e-1, xtick={1e-7,1e-5,1e-3,1e-1}, ymin=0, ymax=1, ytick={0,0.2,...,1}, clip=false,"
            r"xlabel={noise / range [-]}, ylabel={false-alarm rate [-]}, legend style={at={(0.02,0.07)}, anchor=south west}, " + LEG, c)
    f.build(OUT / "fig06.pdf")


def eps50(eps, h):
    """Noise level at which the hit rate first falls below one half (log interpolation)."""
    for j in range(1, len(eps)):
        if h[j - 1] >= 0.5 > h[j]:
            w = (h[j - 1] - 0.5) / (h[j - 1] - h[j])
            return float(np.exp(np.log(eps[j - 1]) + w * (np.log(eps[j]) - np.log(eps[j - 1]))))
    return None


def fig07():
    """Detectability: predicted critical noise against observed, and hit rate against eps/eps*."""
    Dd = json.load(open(RESULTS / "detectability.json")); eps = Dd['eps']
    f = Figure('fig07', TZ, 2, hsep_mm=17, legend='inside')
    pr, ob, xs, hs = [], [], [], []
    for n, crit in Dd['critical'].items():
        for k, es in enumerate(crit):
            h = [Dd['hit'][f"{n}|{e}"][k] for e in eps]
            e5 = eps50(eps, h)
            if e5 is not None and es > 0:
                pr.append(es); ob.append(e5)
            xs += [e / es for e in eps]; hs += h
    fn = f.dat("pred_obs", p=pr, o=ob)
    a = [r"\addplot[cK, dashed, line width=0.7pt] coordinates {(1e-3,1e-3) (1e0,1e0)}; \addlegendentry{equal}",
         rf"\addplot[pts, fill=cB] table[x=p, y=o] {{{fn}}}; \addlegendentry{{transitions}}"]
    f.panel(LOGX + r"xmin=1e-3, xmax=1e0, ymin=1e-3, ymax=1e0, xtick={1e-3,1e-2,1e-1,1e0}, ytick={1e-3,1e-2,1e-1,1e0},"
            r"xlabel={predicted $\varepsilon^*$ [-]}, ylabel={observed $\varepsilon_{50}$ [-]}, legend pos=north west", a)
    xs, hs = np.array(xs), np.array(hs)
    keep = np.isfinite(xs) & (xs > 0)
    fn = f.dat("ratio", r=xs[keep], h=hs[keep])
    b = [rf"\addplot[only marks, mark=*, mark size=1.2pt, mark options={{draw=black, line width=0.3pt, fill=cB}}] table[x=r, y=h] {{{fn}}};",
         r"\addplot[cK, dashed, line width=0.7pt] coordinates {(1,0) (1,1)};"]
    f.panel(r"xmode=log, xmin=1e-3, xmax=1e5, xtick={1e-3,1e-1,1e1,1e3,1e5}, minor xtick={1e-2,1e0,1e2,1e4}, ymin=0, ymax=1, ytick={0,0.2,...,1}, clip=false,"
            r"xlabel={$\varepsilon/\varepsilon^*$ [-]}, ylabel={hit rate [-]}", b)
    f.build(OUT / "fig07.pdf")


EPSAX = (r"xmode=log, xmin=5e-3, xmax=2e-1, xtick={0.005,0.01,0.02,0.05,0.1,0.2}, xticklabels={0.005,0.01,0.02,0.05,0.1,0.2},"
         r"xlabel={$\sigma/m'$ [-]}, clip=false,")


def ext_mean(S, kind, eps, meth, q):
    names = list(S['_settings']['intervals'])
    v = [S[f"{n}|{kind}|{eps}"][meth][q] for n in names]
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else np.nan


def fig08():
    """Detection and seeded identification against white noise, 11 cases, 40 records per case and level."""
    S = json.load(open(RESULTS / "ext_study.json")); noise = S['_settings']['noise']
    f = Figure('fig08', TZ, 3, legend='below', legend_cols=6)
    meths = [('ssa', 'SSA (this work)', 'cB', '*'), ('rpelt', 'regime PELT, tuned', 'cG', 'triangle*'),
             ('rpelt_cal', 'regime PELT, calibrated', 'cA', 'diamond*'), ('lpelt', 'linear PELT', 'cR', 'square*'),
             ('bourdet', 'derivative picking', 'cGr', 'pentagon*'), ('none', 'no detections', 'white', 'o')]
    P = [[], [], []]
    for j, (m, lab, col, mk) in enumerate(meths):
        dx = 10 ** (0.035 * (j - 2.5))   # small horizontal offset per method so no marker hides another
        for p, q in enumerate(('hit_rate', 'fa', 'correct')):
            if m == 'none' and p < 2:
                continue
            fn = f.dat(f"{m}_{q}", e=[e * dx for e in noise], v=[ext_mean(S, 'white', e, m, q) for e in noise])
            leg = rf" \addlegendentry{{{lab}}}" if p == 0 else ""
            P[p].append(rf"\addplot[pts, mark={mk}, fill={col}{', forget plot' if not leg else ''}] table[x=e, y=v] {{{fn}}};{leg}")
    # 'none' must also appear in the legend of panel (a)
    P[0].append(r"\addlegendimage{pts, mark=o, fill=white} \addlegendentry{no detections}")
    base = EPSAX
    f.panel(base + r"ymin=0, ymax=1, ytick={0,0.2,...,1}, ylabel={hit rate [-]}", P[0])
    f.panel(base + r"ymin=0, ymax=6, ytick={0,1,...,6}, ylabel={false alarms per record [-]}", P[1])
    f.panel(base + r"ymin=0, ymax=1, ytick={0,0.2,...,1}, ylabel={interpreted correctly [-]}", P[2])
    f.build(OUT / "fig08.pdf")


def fig09():
    """Gauge noise types at sigma/m' = 0.02: false alarms, hit rate and identification."""
    S = json.load(open(RESULTS / "ext_study.json")); kinds = S['_settings']['kinds']
    C = json.load(open(RESULTS / "confirm_study.json"))['cells']
    H = json.load(open(RESULTS / "despike_study.json"))
    names = list(S['_settings']['intervals'])
    eps = 0.02
    cm = lambda kind, m, q: float(np.mean([(H if m in ('hd_conf', 'none_hd') else C)[f"{n}__{kind}__{eps}"][m][q] for n in names]))
    f = Figure('fig09', TZ, 3, legend='below', legend_cols=6)
    xt = r"xmin=0.5, xmax=5.5, xtick={1,...,5}, xticklabels={white, AR(1), drift, quant., spikes}, clip=false,"
    meths = [('ssa', 'SSA', 'cB', '*'), ('ssa_pw', 'SSA-pw', 'cA', 'diamond*'),
             ('hd_conf', 'SSA-f, conf.', 'cG', 'triangle*'),
             ('rpelt', 'regime PELT', 'cR', 'square*'), ('rpelt_pw', 'regime PELT-pw', 'cGr', 'pentagon*')]
    P = [[], [], []]
    k = np.arange(1, len(kinds) + 1)
    for j, (m, lab, col, mk) in enumerate(meths):
        dx = (j - 2) * 0.1
        src = (lambda kind, q, m=m: cm(kind, m, q)) if m == 'hd_conf' else (lambda kind, q, m=m: ext_mean(S, kind, eps, m, q))
        for p, q in enumerate(('fa', 'hit_rate', 'correct')):
            fn = f.dat(f"{m}_{q}", k=k + dx, v=[src(kd, q) for kd in kinds])
            leg = rf" \addlegendentry{{{lab}}}" if p == 0 else ""
            P[p].append(rf"\addplot[pts, mark={mk}, fill={col}] table[x=k, y=v] {{{fn}}};{leg}")
    fn = f.dat("none_hd_c", k=k + 0.3, v=[cm(kd, 'none_hd', 'correct') for kd in kinds])
    P[2].append(rf"\addplot[pts, mark=o, fill=white] table[x=k, y=v] {{{fn}}};")
    P[0].append(r"\addlegendimage{pts, mark=o, fill=white} \addlegendentry{no detections}")
    f.panel(xt + r"ymin=0, ymax=2.5, ytick={0,0.5,...,2.5}, ylabel={false alarms per record [-]}", P[0])
    f.panel(xt + r"ymin=0, ymax=1, ytick={0,0.2,...,1}, ylabel={hit rate [-]}", P[1])
    f.panel(xt + r"ymin=0, ymax=1, ytick={0,0.2,...,1}, ylabel={interpreted correctly [-]}", P[2])
    f.build(OUT / "fig09.pdf")


def fig10():
    """Identification on the first study record of six cases (white noise, sigma/m' = 0.02); data from identification_examples.py."""
    R = json.load(open(RESULTS / "identification_examples.json"))
    SHOW = [('homog_k50_S2', 'H2'), ('fault_k50_S2', 'F'), ('channel', 'CH'), ('comp_k50_10_S2', 'C'), ('frac_fin', 'FF'), ('dualpor', 'DP')]
    COL = {'radial': 'cR', 'storage or pseudo-steady': 'cA', 'linear': 'cG', 'bilinear': 'violet!75!black', 'spherical': 'cK'}
    f = Figure('fig10', TZ, 3, n_rows=2, hsep_mm=15, legend='below', legend_cols=4, leg_rows=2)
    LAB = {'H2': 'closed square', 'F': 'sealing fault', 'CH': 'channel', 'C': 'composite',
           'FF': r'fracture, $F_{cD}=1$', 'DP': 'double porosity'}
    for k, (name, code) in enumerate(SHOW):
        r = R[name]; t = np.array(r['t']); tau = np.log(t); x = np.array(r['x']); m = r['m']
        pl = []
        if k == 0:   # legend entries first, in reading order
            pl += [r"\addlegendimage{only marks, mark=o, mark size=1.6pt, cD, line width=0.55pt}\addlegendentry{noisy record}",
                   r"\addlegendimage{cK, line width=0.7pt}\addlegendentry{noise-free}",
                   r"\addlegendimage{cB, dashed, line width=0.7pt}\addlegendentry{detection}"]
            for reg, lab in [('radial', 'radial'), ('storage or pseudo-steady', 'storage, pseudo-steady'), ('linear', 'linear'), ('bilinear', 'bilinear')]:
                pl.append(rf"\addlegendimage{{{COL[reg]}, line width=1.5pt}}\addlegendentry{{{lab}}}")
        # layers from bottom to top: detections, noisy derivative, noise-free curve, regime fits
        for i in r['det']:
            pl.append(rf"\draw[cB, dashed, line width=0.7pt] (axis cs:{t[i]:.5g},1e-2) -- (axis cs:{t[i]:.5g},1e2);")
        segl = []
        for j, s in enumerate(r['segs']):
            if s['regime'] not in COL:
                continue
            a, b = s['start'], s['end']; n0 = NREG[s['regime']]
            ts, xs = tau[a:b], x[a:b]
            g = ts - ts[0] if n0 == 0 else np.expm1(n0 * (ts - ts[0]))
            coef = np.linalg.lstsq(np.c_[np.ones_like(ts), g], xs, rcond=None)[0]
            dm = np.full_like(ts, coef[1]) if n0 == 0 else coef[1] * n0 * np.exp(n0 * (ts - ts[0]))
            fn = f.dat(f"{code}_seg{j}", t=t[a:b], d=dm / m)
            segl.append(rf"\addplot[{COL[s['regime']]}, line width=1.5pt, forget plot] table[x=t, y=d] {{{fn}}};")
        d = bourdet_derivative(tau, x, 0.1) / m; ok = np.isfinite(d) & (d > 0)
        fn = f.dat(f"{code}_noisy", t=t[ok], d=d[ok])
        pl.append(rf"\addplot[only marks, mark=o, mark size=1.6pt, cD, line width=0.55pt, forget plot] table[x=t, y=d] {{{fn}}};")
        fn = f.dat(f"{code}_clean", t=t, d=np.gradient(np.array(r['clean']), tau) / m)
        pl.append(rf"\addplot[cK, line width=0.7pt, forget plot] table[x=t, y=d] {{{fn}}};")
        pl += segl   # regime fits on top
        pl.append(rf"\node[anchor=north west, font=\scriptsize, align=left, fill=white, inner sep=1.5pt] at (rel axis cs:0.03,0.97) {{{LAB[code]}}};")
        f.panel(r"xmode=log, ymode=log, clip mode=individual, xmin=1e-4, xmax=1e4, ymin=1e-2, ymax=1e2, xtick={1e-4,1e-2,1e0,1e2,1e4}, ytick={1e-2,1e-1,1e0,1e1,1e2},"
                r"ylabel={$\Delta p'/m'$ [-]}, xlabel={$t$ [hour]}", pl)
    f.build(OUT / "fig10.pdf")


def fig11():
    """Identification: fraction interpreted correctly per case (white noise) and per seed."""
    S = json.load(open(RESULTS / "ext_study.json")); noise = S['_settings']['noise']
    names = list(S['_settings']['intervals'])
    f = Figure('fig11', TZ, 2, legend='below', legend_cols=4, legend_span=(1, 1), hsep_mm=20)
    short = {'homog_k10_S5': 'H1', 'homog_k50_S2': 'H2', 'homog_k200_S0': 'H3', 'fault_k50_S2': 'F', 'comp_k50_10_S2': 'C',
             'frac_inf': 'FI', 'frac_fin': 'FF', 'channel': 'CH', 'dualpor': 'DP', 'bu_homog': 'BH', 'bu_fault': 'BF'}
    # faint vertical lines through each case
    a = ["".join(rf"\draw[black!15, line width=0.4pt] (axis cs:{k},0) -- (axis cs:{k},1);" for k in range(1, len(names) + 1))]
    for e, col, mk in zip(noise, ('cB', 'cG', 'cA', 'cR'), ('*', 'triangle*', 'diamond*', 'square*')):
        fn = f.dat(f"case_{e}", k=np.arange(1, len(names) + 1), v=[S[f"{n}|white|{e}"]['none']['correct'] for n in names])
        a.append(rf"\addplot[pts, mark={mk}, fill={col}] table[x=k, y=v] {{{fn}}}; \addlegendentry{{$\sigma/m'={e}$}}")
    f.panel(rf"xmin=0, xmax={len(names) + 1}, xtick={{1,...,{len(names)}}}, xticklabels={{{','.join(short[n] for n in names)}}},"
            r"ymin=0, ymax=1, ytick={0,0.2,...,1}, ylabel={interpreted correctly [-]}, xlabel={case}, clip=false", a)
    C = json.load(open(RESULTS / "despike_study.json"))
    b = []
    for kd, lab, col, mk in [('white', 'white', 'cB', '*'), ('ar1', 'AR(1)', 'cR', 'square*'), ('drift', 'drift', 'cG', 'triangle*'),
                             ('quant', 'quantised', 'cA', 'diamond*'), ('spike', 'spikes', 'cGr', 'pentagon*')]:
        fn = f.dat(f"kind_{kd}", e=noise, v=[float(np.mean([C[f"{n}__{kd}__{e}"]['none_hd']['correct'] for n in names])) for e in noise])
        b.append(rf"\addplot[pts, mark={mk}, fill={col}] table[x=e, y=v] {{{fn}}}; \addlegendentry{{{lab}}}")
    f.panel(EPSAX + r"ymin=0, ymax=1, ytick={0,0.2,...,1}, ylabel={interpreted correctly [-]}, legend pos=south west, legend style={font=\scriptsize, inner sep=2pt}", b)
    f.build(OUT / "fig11.pdf")


def fig12():
    """Published tests at the default settings: Horne (1995) Tests 1 and 15 binned at 60 per decade
    (field_tests_binned.py), the finite-conductivity fracture drawdown of Horne (1995) interpolated
    (field_test_drawdown.py), and Bourdet et al. (1983) Example 2 interpolated (field_tests.py)."""
    import field_tests_binned as fb
    RB = json.load(open(RESULTS / "field_tests_binned.json"))
    RI = json.load(open(RESULTS / "field_tests.json"))
    RD = json.load(open(RESULTS / "field_tests_drawdown.json"))
    COL = {'radial': 'cR', 'storage or pseudo-steady': 'cA', 'linear': 'cG', 'bilinear': 'violet!75!black', 'spherical': 'cK'}
    SHOW = [('Horne 1995, Test 1', 'stimulated well'), ('Horne 1995, Test 15', r'hydraulically\\ fractured well'),
            ('fracture drawdown', r'finite-conductivity\\ fracture'), ('Bourdet 1983, Example 2', 'acidised well')]
    f = Figure('fig12', TZ, 4, hsep_mm=8, legend='below', legend_cols=4, leg_rows=2)
    LEGS = {3: [r"\addlegendimage{only marks, mark=o, mark size=1.6pt, cD, line width=0.55pt}\addlegendentry{analysed record}",
                r"\addlegendimage{only marks, mark=o, mark size=1.6pt, cE, line width=0.55pt}\addlegendentry{earlier record}",
                r"\addlegendimage{cK, line width=0.7pt}\addlegendentry{published model}",
                r"\addlegendimage{cK, dotted, line width=0.8pt}\addlegendentry{radial level}"],
            2: [r"\addlegendimage{cB, dashed, line width=0.7pt}\addlegendentry{detection}",
                rf"\addlegendimage{{{COL['radial']}, line width=1.5pt}}\addlegendentry{{radial}}",
                rf"\addlegendimage{{{COL['linear']}, line width=1.5pt}}\addlegendentry{{linear}}",
                rf"\addlegendimage{{{COL['bilinear']}, line width=1.5pt}}\addlegendentry{{bilinear}}"]}
    for k, (name, lab) in enumerate(SHOW):
        pl = (LEGS[3] + LEGS[2]) if k == 0 else []
        if name == 'fracture drawdown':                                      # tabulated drawdown, F = ln dt
            d = np.loadtxt(FD / "horne1995" / "fracture_drawdown.csv", delimiter=',', skiprows=1)
            dt, dp = d[:, 0], d[:, 1]; m = RD['published']['m_prime']
            tt = dt; xx = dp; FF = np.log(dt); cps = RD['change_points_dt']; segs = RD['segments']
            tm = np.array(RD['model_curve']['t']); dm = np.array(RD['model_curve']['dpd_over_m'])
        else:
            tc = fb.TESTS[name]; m = 70.6 * tc['q'] * tc['B'] * tc['mu'] / tc['kh']
            dt, dp, F, edges, tau, x, cnt = fb.prepare(tc)
            if name in RB and 'segments' in RB[name] and len(x) >= 75:      # binned record
                r = RB[name]; tt = np.interp(tau, F, dt); xx = x; FF = tau; cps = r['change_points_dt']; segs = r['segments']
                de = bourdet_derivative(F, dp, 0.1) / m; early = np.isfinite(de) & (de > 0) & (dt < tt[0])   # record before the first full bin
                fn = f.dat(f"f{k}_early", t=dt[early], d=de[early])
                pl.append(rf"\addplot[only marks, mark=o, mark size=1.6pt, cE, line width=0.55pt, forget plot] table[x=t, y=d] {{{fn}}};")
            else:                                                            # tabulated record
                r = RI[name]; tt = dt; xx = dp; FF = F; cps = r['change_points_dt']; segs = r['segments']
            tm = np.logspace(max(np.log10(dt.min()), -3), np.log10(dt.max()), 300)
            dm = np.gradient(fb.model_dp(tc, tm), fb.F_of(tm, tc['rates'])) / m
        for c in cps:
            pl.append(rf"\draw[cB, dashed, line width=0.7pt] (axis cs:{c:.5g},1e-2) -- (axis cs:{c:.5g},1e1);")
        d = bourdet_derivative(FF, xx, 0.1) / m; ok = np.isfinite(d) & (d > 0)
        fn = f.dat(f"f{k}_rec", t=tt[ok], d=d[ok])
        pl.append(rf"\addplot[only marks, mark=o, mark size=1.6pt, cD, line width=0.55pt, forget plot] table[x=t, y=d] {{{fn}}};")
        fn = f.dat(f"f{k}_model", t=tm, d=dm)
        pl.append(rf"\addplot[cK, line width=0.7pt, forget plot] table[x=t, y=d] {{{fn}}};")
        pl.append(r"\addplot[cK, dotted, line width=0.8pt, forget plot] coordinates {(1e-3,1) (1e3,1)};")
        for j, s in enumerate(segs):
            if s['regime'] not in COL:
                continue
            w = (tt >= s['dt_start']) & (tt <= s['dt_end']); n0 = NREG[s['regime']]
            ts, xs = FF[w], xx[w]
            g = ts - ts[0] if n0 == 0 else np.expm1(n0 * (ts - ts[0]))
            coef = np.linalg.lstsq(np.c_[np.ones_like(ts), g], xs, rcond=None)[0]
            if n0 == 0 and s.get('slope_psi'):
                coef[1] = s['slope_psi']                                     # core slope reported by the method
            dd = np.full_like(ts, coef[1]) if n0 == 0 else coef[1] * n0 * np.exp(n0 * (ts - ts[0]))
            fn = f.dat(f"f{k}_seg{j}", t=tt[w], d=dd / m)
            pl.append(rf"\addplot[{COL[s['regime']]}, line width=1.5pt, forget plot] table[x=t, y=d] {{{fn}}};")
        pl.append(rf"\node[anchor=north west, font=\scriptsize, align=left, fill=white, inner sep=1.5pt] at (rel axis cs:0.03,0.97) {{{lab}}};")
        yl = r"ylabel={$\Delta p'/m'$ [-]}," if k == 0 else r"yticklabels={},"
        f.panel(r"xmode=log, ymode=log, clip mode=individual, xmin=1e-3, xmax=1e3, ymin=1e-2, ymax=1e1, xtick={1e-3,1e-1,1e1,1e3}, ytick={1e-2,1e-1,1e0,1e1},"
                + yl + r"xlabel={$\Delta t$ [hour]}", pl)
    f.build(OUT / "fig12.pdf")


def ga():
    """Graphical abstract, 180 x 86 mm. Six numbered panels read left to right, top row then bottom
    row: log-time sampling, Hankel embedding and SVD, singular spectrum, projection statistic,
    calibration and detection, derivative-free identification. Columns 44, 66, 44 mm with 13 mm gaps,
    every panel 32 mm high. Blue marks the base window, the regime and the subspace, red the test
    window, the transition and the detections."""
    CX = (0.0, 57.0, 136.0)
    CW = (44.0, 66.0, 44.0)
    RY = (47.0, 3.0)
    PH = 32.0
    LA, LC, LF, LD, LS = 0.4, 0.5, 1.1, 0.4, 0.25
    B = [rf"""\tikzset{{arr/.style={{-{{Stealth[length=1.6mm, width=1.2mm]}}, line width={LA}pt}},
    ax/.style={{-{{Stealth[length=1.3mm, width=1.0mm]}}, line width={LA}pt}},
    lab/.style={{font=\footnotesize, inner sep=1pt}}, sm/.style={{font=\scriptsize, inner sep=1pt}},
    head/.style={{font=\footnotesize, text=cK!80, inner sep=0pt, anchor=south}}}}"""]


    def pan(c, r):
        x0, y0 = CX[c], RY[r]
        return lambda u, v: (x0 + u, y0 + v)


    def pt(p):
        return f"({p[0]:.2f},{p[1]:.2f})"


    def line(T, pts):
        return " ".join(pt(T(u, v)) for u, v in pts)


    def axes(T, u0, v0, u1, v1, xl, yl):
        return [rf"\draw[ax] {pt(T(u0, v0))} -- {pt(T(u1, v0))};",
                rf"\draw[ax] {pt(T(u0, v0))} -- {pt(T(u0, v1))};",
                rf"\node[lab, anchor=north east] at {pt(T(u1, v0 - 0.4))} {{{xl}}};",
                rf"\node[lab, anchor=north west] at {pt(T(u0 + 0.6, v1))} {{{yl}}};"]


    def head(c, r, text, k):
        """Panel label with its number in a circle to the left."""
        return (rf"\node[head] (h{k}) at ({CX[c] + CW[c] / 2:.2f},{RY[r] + PH + 2.0:.2f}) {{{text}}};"
                rf"\node[circle, draw=cK!80, line width={LA}pt, inner sep=0pt, minimum size=3.6mm, font=\scriptsize, text=cK!80, anchor=east] "
                rf"at ([xshift=-1.2mm, yshift=0.75mm]h{k}.south west) {{{k}}};")


    def grid(T, ul, vt, nr, nc, col, off, C, hi=None, hir=None, diag=False, ent=None):
        out = []
        for r in range(nr):
            for c in range(nc):
                if diag:
                    lev = 45 - 9 * r if r == c else 0
                else:
                    lev = 12 + 7 * ((r + c + off) % 5)
                    if (hi is not None and c >= hi) or (hir is not None and r >= hir):
                        lev = 5
                fill = f"{col}!{lev}" if lev else "white"
                out.append(rf"\filldraw[fill={fill}, draw=white, line width=0.3pt] {pt(T(ul + c * C, vt - r * C))} rectangle ++({C},-{C});")
                if ent is not None:
                    e = ent(r, c)
                    if e:
                        out.append(rf"\node[font=\tiny, inner sep=0pt] at {pt(T(ul + (c + 0.5) * C, vt - (r + 0.5) * C))} {{{e}}};")
        out.append(rf"\draw[line width={LS + 0.1}pt] {pt(T(ul, vt))} rectangle ++({nc * C},{-nr * C});")
        return out


    TR = (0.27, 0.74)                      # transitions, as fractions of the tau axis
    TD = (0.22, 0.69)                      # detections, on the rising flank as in Fig. 1c

    # ================= 1. log-time sampling (top left)
    T = pan(0, 0)
    B.append(head(0, 0, "log-time sampling", 1))
    xs = np.linspace(0, 1, 60)
    yc = 0.45 / (1 + np.exp(-14 * (xs - 0.2))) + 0.45 * np.log1p(np.exp(25 * (xs - 0.55))) / 25 / 0.45 + 0.05
    U0, UW, V0, VH = 5.0, 37.0, 6.0, 12.0
    B.append(rf"\draw[cK, line width={LC}pt] plot[smooth] coordinates {{{line(T, zip(U0 + UW * xs, V0 + VH * yc))}}};")
    nc = 10
    w = UW / nc
    for k in range(nc):
        uc = U0 + w * (k + 0.5)
        vc = float(np.interp((uc - U0) / UW, xs, V0 + VH * yc))
        fill = 'cB!25' if 2 <= k <= 6 else ('cR!25' if 7 <= k <= 8 else 'cG!8')
        B.append(rf"\filldraw[fill={fill}, draw=cGr!70, line width={LS}pt] {pt(T(U0 + k * w, 22.5))} rectangle ++({w:.3f},3.7);")
        B.append(rf"\draw[cGr!70, line width={LS}pt] {pt(T(uc, vc))} -- {pt(T(uc, 22.5))}; \fill[cK] {pt(T(uc, vc))} circle[radius=0.3mm];")
    B.append(rf"\node[lab, anchor=east] at {pt(T(U0 - 0.3, 24.35))} {{$x_j$}};")
    B.append(rf"\draw[decorate, decoration={{brace, amplitude=0.9mm}}, cB, line width={LA}pt] {pt(T(U0 + 2 * w, 26.8))} -- {pt(T(U0 + 7 * w, 26.8))} node[sm, midway, above=0.9mm] {{$N$}};")
    B.append(rf"\draw[decorate, decoration={{brace, amplitude=0.9mm}}, cR, line width={LA}pt] {pt(T(U0 + 7 * w, 26.8))} -- {pt(T(U0 + 9 * w, 26.8))} node[sm, midway, above=0.9mm] {{$M$}};")
    B.append(rf"\draw[ax] {pt(T(U0 - 1, 3))} -- {pt(T(U0 + UW + 1.5, 3))};")
    B.append(rf"\node[lab, anchor=north east] at {pt(T(U0 + UW + 1.5, 2.6))} {{$\tau=\ln t$}};")
    B.append(rf"\draw[decorate, decoration={{brace, amplitude=0.7mm, mirror}}, line width={LA}pt] {pt(T(U0 + 0.5 * w, 2.4))} -- {pt(T(U0 + 1.5 * w, 2.4))} node[sm, midway, below=0.8mm] {{$\Delta\tau$}};")

    # ================= 2. Hankel embedding and SVD (top middle)
    T = pan(1, 0)
    B.append(head(1, 0, "Hankel embedding and SVD", 2))
    C = 3.5
    VT = 30.0
    gx = (2.0, 20.0, 35.5, 51.0)
    B += grid(T, gx[0], VT, 4, 4, 'cB', 0, C, ent=lambda r, c: rf"$x_{{{r + c + 1}}}$")
    B.append(rf"\node[lab] at {pt(T(gx[0] + 4 * C + 2.0, VT - 2 * C))} {{$=$}};")
    B += grid(T, gx[1], VT, 4, 4, 'cB', 2, C, hi=2)
    B += grid(T, gx[2], VT, 4, 4, 'cB', 0, C, diag=True, ent=lambda r, c: rf"$s_{{{r + 1}}}$" if r == c else None)
    B += grid(T, gx[3], VT, 4, 4, 'cB', 1, C, hir=2)
    for g, labl in zip(gx, (r'$\bm X_{\mathrm b}$', r'$\bm U$', r'$\bm\Sigma$', r'$\bm V^{\mathsf T}$')):
        B.append(rf"\node[lab, anchor=north] at {pt(T(g + 2 * C, VT - 4 * C - 0.5))} {{{labl}}};")
    B.append(rf"\draw[decorate, decoration={{brace, amplitude=0.7mm}}, cB, line width={LA}pt] {pt(T(gx[1], VT + 0.4))} -- {pt(T(gx[1] + 2 * C, VT + 0.4))} node[sm, midway, above=0.7mm] {{$\bm U_r$}};")
    B.append(rf"\draw[decorate, decoration={{brace, amplitude=0.7mm, mirror}}, line width={LA}pt] {pt(T(gx[0] - 0.4, VT))} -- {pt(T(gx[0] - 0.4, VT - 4 * C))} node[sm, midway, left=0.7mm] {{$L$}};")
    B.append(rf"\node[lab, anchor=north] at {pt(T(33, 9.6))} {{$x_j=a+b'c^{{\,j}}\ \Rightarrow\ x_{{j+2}}=(1+c)\,x_{{j+1}}-c\,x_j$}};")
    B.append(rf"\node[lab, anchor=north] at {pt(T(33, 4.4))} {{$c=e^{{\,n\Delta\tau}},\qquad \operatorname{{rank}}\bm X_{{\mathrm b}}\le 2$}};")

    # ================= 3. singular spectrum (top right)
    T = pan(2, 0)
    B.append(head(2, 0, "singular spectrum", 3))
    U0, V0, U1, V1 = 4.0, 3.0, 42.0, 29.0
    B += axes(T, U0, V0, U1, V1, r'$k$', r'$s_k$')
    lg = lambda v: V0 + (V1 - V0 - 3) * (np.log10(v) + 5) / 5
    sr = [1.0, 0.35, 4e-4, 3e-4]
    st = [1.0, 0.40, 0.09, 0.025]
    for k in range(4):
        u = U0 + 6.0 + 5.8 * k
        for du, v, col in ((-0.7, sr[k], 'cB'), (0.7, st[k], 'cR')):
            B.append(rf"\draw[{col}, line width={LC}pt] {pt(T(u + du, V0))} -- {pt(T(u + du, lg(v)))}; \fill[{col}] {pt(T(u + du, lg(v)))} circle[radius=0.4mm];")
    thr = lg(1.5e-3)
    B.append(rf"\draw[cK, dashed, line width={LD}pt] {pt(T(U0, thr))} -- {pt(T(U1 - 1, thr))};")
    B.append(rf"\node[sm, anchor=south east] at {pt(T(U1 - 0.5, thr + 0.3))} {{$\omega(\beta)\,\mathrm{{med}}(s)$}};")
    B.append(rf"\draw[decorate, decoration={{brace, amplitude=0.7mm}}, cB, line width={LA}pt] {pt(T(U0 + 4.5, lg(1.0) + 1.3))} -- {pt(T(U0 + 12.9, lg(1.0) + 1.3))} node[sm, midway, above=0.7mm, text=cB] {{$r=2$}};")

    B.append(rf"\node[sm, anchor=west, text=cB] at {pt(T(U0 + 21.0, 25.6))} {{regime}};")
    B.append(rf"\node[sm, anchor=west, text=cR] at {pt(T(U0 + 21.0, 22.6))} {{transition}};")

    # ================= 4. projection statistic (bottom right)
    T = pan(0, 1)
    B.append(head(0, 1, "projection statistic", 4))
    o = np.array([3.0, 15.5]); e1 = np.array([22.0, 0.0]); e2 = np.array([9.0, 5.5])
    poly = [o, o + e1, o + e1 + e2, o + e2]
    B.append(rf"\filldraw[fill=cB!14, draw=cB, line width={LS + 0.1}pt] {' -- '.join(pt(T(*p)) for p in poly)} -- cycle;")
    B.append(rf"\node[sm, anchor=north east, text=cB] at {pt(T(*(o + e1 + np.array([0.0, -0.3]))))} {{$\operatorname{{span}}\bm U_r$}};")
    pr = o + 0.62 * e1 + 0.55 * e2
    tp = pr + np.array([0.0, 11.5])
    B.append(rf"\draw[cR, line width={LC}pt, -{{Stealth[length=1.4mm, width=1.1mm]}}] {pt(T(*o))} -- {pt(T(*tp))};")
    B.append(rf"\node[lab, anchor=east, text=cR] at {pt(T(tp[0] - 0.4, tp[1]))} {{$\bm x_{{\mathrm t}}$}};")
    B.append(rf"\draw[cB, line width={LC}pt, -{{Stealth[length=1.4mm, width=1.1mm]}}] {pt(T(*o))} -- {pt(T(*pr))};")
    B.append(rf"\draw[cR, dashed, line width={LD}pt] {pt(T(*pr))} -- {pt(T(*tp))};")
    B.append(rf"\draw[line width={LS}pt] {pt(T(pr[0] + 1.4, pr[1] + 0.4))} -- {pt(T(pr[0] + 1.4, pr[1] + 1.8))} -- {pt(T(pr[0], pr[1] + 1.4))};")
    B.append(rf"\node[sm, anchor=west, text=cR] at {pt(T(tp[0] + 0.7, 0.5 * (pr[1] + tp[1]) + 1))} {{$(\bm I-\bm U_r\bm U_r^{{\mathsf T}})\bm x_{{\mathrm t}}$}};")
    B.append(rf"\node[lab, anchor=north] at {pt(T(22, 11.6))} {{$S_i(L)=\dfrac{{\|(\bm I-\bm U_r\bm U_r^{{\mathsf T}})\bm X_{{\mathrm t}}\|_{{\mathrm{{F}}}}^2/K_t}}{{\sum_{{k>r}}s_k^2/K}}$}};")

    # ================= 5. calibration and detection (bottom middle)
    T = pan(1, 1)
    B.append(head(1, 1, "calibration and detection", 5))
    U0, V0, U1, V1 = 6.0, 3.0, 50.0, 30.0
    B += axes(T, U0, V0, U1, V1, r'$\tau$', r'$Z_i$')
    zz = np.linspace(0, 1, 120)
    peak = 0.85 * np.exp(-((zz - TR[0]) / 0.05) ** 2) + 0.7 * np.exp(-((zz - TR[1]) / 0.05) ** 2)
    zu = lambda z: U0 + (U1 - U0 - 2) * z
    zv = lambda z: V0 + 20.0 * z / 1.2
    rng = np.random.default_rng(11)
    for L in range(5):
        zl = np.maximum(0.06, 0.2 + peak * (0.8 + 0.1 * L) + 0.22 * np.convolve(rng.standard_normal(len(zz)), np.ones(5) / 5, 'same'))
        B.append(rf"\draw[cGr!70, line width={LS}pt] plot[smooth] coordinates {{{line(T, zip(zu(zz[::3]), zv(zl[::3])))}}};")
    zc = 0.2 + peak + 0.03 * np.sin(29 * zz)
    B.append(rf"\draw[cB, line width={LC}pt] plot[smooth] coordinates {{{line(T, zip(zu(zz[::2]), zv(zc[::2])))}}};")
    za = 0.62
    for t in TD:
        B.append(rf"\draw[cR, dashed, line width={LD}pt] {pt(T(zu(t), V0))} -- {pt(T(zu(t), zv(1.25)))};")
    B.append(rf"\draw[cK, dashed, line width={LD}pt] {pt(T(U0, zv(za)))} -- {pt(T(64, zv(za)))};")
    B.append(rf"\node[lab, anchor=east] at {pt(T(U0 - 0.2, zv(za)))} {{$z_\alpha$}};")
    B.append(rf"\node[sm, anchor=north west] at {pt(T(zu(0.36), V1 + 0.2))} {{$Z_i=\mathrm{{med}}_L\,\hat z_i(L)\ \ \rightleftarrows$}};")
    H0 = 54.0
    zb = np.linspace(0, 0.975, 14)
    g = (zb[:-1] + 0.0375 - 0.30) / 0.10
    dens = np.exp(-g - np.exp(-g)) / np.exp(-1)
    for a, d in zip(zb[:-1], dens):
        tail = a + 0.0375 > za
        B.append(rf"\filldraw[fill={'cR!45' if tail else 'cB!30'}, draw={'cR' if tail else 'cB'}, line width={LS}pt] "
                 rf"{pt(T(H0, zv(a)))} rectangle {pt(T(H0 + 9.0 * d, zv(a + 0.075)))};")
    B.append(rf"\draw[line width={LA}pt] {pt(T(H0, V0))} -- {pt(T(H0, zv(1.1)))};")
    B.append(rf"\node[sm, anchor=south] at {pt(T(H0 + 4.5, zv(1.1)))} {{$H_0,\ n_{{\mathrm{{mc}}}}$}};")
    B.append(rf"\node[sm, anchor=west, text=cR] at {pt(T(H0 + 2.4, zv(za + 0.12)))} {{$\alpha$}};")

    # ================= 6. identification (bottom left)
    T = pan(2, 1)
    B.append(head(2, 1, "derivative-free identification", 6))
    U0, V0, U1, V1 = 4.0, 9.0, 42.0, 30.0
    B += axes(T, U0, V0, U1, V1, r'$\tau$', r"$\Delta p'$")
    ef = np.array([0.01, 0.06, 0.14, 0.20, 0.27, 0.35, 0.44, 0.52, 0.60, 0.66, 0.72, 0.80, 0.88, 0.95, 0.99])
    ev = np.array([0.06, 0.32, 0.60, 0.80, 0.88, 0.72, 0.48, 0.41, 0.40, 0.40, 0.43, 0.52, 0.66, 0.84, 0.96])
    fu = lambda f: U0 + (U1 - U0 - 2) * f
    fv = lambda v: V0 + (V1 - V0 - 4) * v
    for t in TD:
        B.append(rf"\draw[cR, dashed, line width={LD}pt] {pt(T(fu(t), V0))} -- {pt(T(fu(t), V1 - 1))};")
    B.append(rf"\draw[cK, line width={LC}pt] plot[smooth] coordinates {{{line(T, zip(fu(ef), fv(ev)))}}};")
    for (a, va), (b, vb), col in (((0.01, 0.06), (0.14, 0.60), 'cA'), ((0.50, 0.40), (0.66, 0.40), 'cR'), ((0.88, 0.66), (0.99, 0.96), 'cA')):
        B.append(rf"\draw[{col}, line width={LF}pt] {pt(T(fu(a), fv(va)))} -- {pt(T(fu(b), fv(vb)))};")
    B.append(rf"\node[sm, anchor=west, text=cA] at {pt(T(fu(0.02), fv(0.92)))} {{$n=1$}};")
    B.append(rf"\node[sm, text=cR] at {pt(T(fu(0.50), fv(0.22)))} {{$n=0$, $m'$}};")
    B.append(rf"\node[sm, anchor=north west, text=cA] at {pt(T(fu(0.78), fv(0.48)))} {{$n=1$}};")
    B.append(rf"\node[sm, anchor=north] at {pt(T(22, 5.0))} {{$n=\ln|\hat c|/\Delta\tau,\ \ kh=70.6\,qB\mu/m'$}};")

    build_raw('graphical_abstract', TZ, "\n".join(B), OUT / "graphical_abstract.pdf", height_mm=86)


if __name__ == "__main__":
    sel = sys.argv[1:] or [f'fig{i:02d}' for i in range(1, 13)] + ['ga']
    OUT.mkdir(exist_ok=True)
    bar = Progress('figures', len(sel))
    for s in sel:
        globals()[s](); bar.step(note=s); print(s, 'ok', flush=True)
