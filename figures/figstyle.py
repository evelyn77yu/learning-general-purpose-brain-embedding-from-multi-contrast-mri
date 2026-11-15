"""Figure standard for the MRI embedding project (v1.2, 2026-11-08: display numbering A2 = 5 mm, A3 = MAE; see disp(); restores save(formats=...) and title-aware panel letters from v1 thesis-v3 builds). Import this module in every plotting script:
    import figstyle as fs; fs.apply(); fig = fs.figure('full', 70); ...; fs.panel_label(ax, 'a'); fs.save(fig, path)
All sizes are in points at the FINAL printed size (A4 thesis text width 166 mm). Palette validated with the dataviz
validator (OKLab, Machado 2009 CVD simulation): family hues pass all-pairs CVD dE >= 12.6, normal-vision dE >= 17.1,
chroma >= 0.10, contrast >= 3:1 on white; ordinal ramps pass monotone-lightness and light-end >= 2:1."""
from pathlib import Path
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

MM = 1 / 25.4
WIDTH = {'single': 80 * MM, 'onehalf': 120 * MM, 'full': 166 * MM}     # thesis A4; poster figures are scaled separately

# ---------------- colour tokens
INK, INK2, INK3 = '#1B1B1B', '#55514B', '#8F897F'        # text: primary / secondary / muted (text never takes a series colour)
GRID, AXIS, PANEL_BG = '#E8E4DC', '#55514B', '#FFFFFF'
FAMILY = {'case': '#2A69A4', 'lr5mm': '#B23A23', 'mae': '#B7862F'}   # identity of the adaptation scheme (categorical, fixed order)
RAMP = {  # pool size 2k -> 8k inside a family (ordinal: one hue, light -> dark)
    'case': ['#9DB4CC', '#6A8FB6', '#2A69A4', '#1C4672'],
    'lr5mm': ['#E8A595', '#D46A55', '#B23A23', '#7E2214'],
    'neutral': ['#B3AB9F', '#8C8478', '#615A51', '#36322D']}
REF = {'V0': INK, 'bf16': INK3, 'chance': '#B3AB9F', 'covariate': '#615A51'}
MARKER = {'case': 'o', 'lr5mm': 's', 'mae': 'D', 'V0': '^', 'bf16': 'o'}   # redundant encoding: shape + colour
# DISPLAY numbering (user decision 2026-11-08, v1.1): A2 = simulated 5 mm 2k, A3 = MAE 2k. Archived result files written before
# 2026-11-08 (revision_evidence_20261107, E5, chapters 21-24) use the OLD keys A2 = MAE, A3 = 5 mm: always pass archived keys
# through disp() before styling or labelling.  model id -> (family, ramp index); A1/A2 are the 2k members of their families.
ARCHIVE_TO_DISPLAY = {'A2': 'A3', 'A3': 'A2', 'A2r': 'A3r'}
def disp(archived_id): return ARCHIVE_TO_DISPLAY.get(archived_id, archived_id)
MODEL = {'A1': ('case', 0), 'B1': ('case', 1), 'B2': ('case', 2), 'B3': ('case', 3),
         'A2': ('lr5mm', 0), 'C1': ('lr5mm', 1), 'C2': ('lr5mm', 2), 'C3': ('lr5mm', 3), 'A3': ('mae', None)}
NAME = {'V0': 'V0 unadapted', 'P1': 'BF16 control', 'A1': 'case-level 2k', 'A2': '5 mm 2k', 'A3': 'MAE 2k', 'B1': 'case-level 4k', 'B2': 'case-level 6k', 'B3': 'case-level 8k',
        'C1': '5 mm 4k', 'C2': '5 mm 6k', 'C3': '5 mm 8k'}
# diverging (polarity of a difference, e.g. delta BA): two hues + neutral mid; used only in heatmaps, never next to family colours
DIVERGING = LinearSegmentedColormap.from_list('delta', ['#3B3835', '#8C8478', '#F4F1EC', '#D9806B', '#8E2414'])

def color(model):
    if model == 'V0': return REF['V0']
    if model == 'P1': return REF['bf16']
    fam, i = MODEL[model]
    return FAMILY['mae'] if fam == 'mae' else RAMP[fam][i]

def marker(model):
    if model in ('V0', 'P1'): return MARKER['V0' if model == 'V0' else 'bf16']
    return MARKER[MODEL[model][0]]

# ---------------- typography and lines (points at final size)
FONT = ['Noto Sans CJK SC', 'DejaVu Sans']
from matplotlib import font_manager as _fm
for _f in (Path(__file__).parent / 'fonts').glob('NotoSansCJKsc-*.otf'): _fm.fontManager.addfont(str(_f))   # SC face extracted from the system TTC
SIZE = dict(tick=7, label=7.5, title=8, panel=10, legend=7, annot=6.5)
LW = dict(axis=0.6, data=1.2, err_sd=0.7, err_ci=1.3, ref=0.8, grid=0.4)
MS = 4.2  # marker size (pt)

def apply():
    mpl.rcParams.update({
        'font.family': FONT, 'font.size': SIZE['tick'], 'axes.titlesize': SIZE['title'], 'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
        'axes.titlepad': 4, 'axes.labelsize': SIZE['label'], 'axes.labelcolor': INK2, 'axes.edgecolor': AXIS, 'axes.linewidth': LW['axis'],
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.facecolor': PANEL_BG, 'figure.facecolor': 'white',
        'xtick.labelsize': SIZE['tick'], 'ytick.labelsize': SIZE['tick'], 'xtick.color': INK2, 'ytick.color': INK2,
        'xtick.major.width': LW['axis'], 'ytick.major.width': LW['axis'], 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
        'xtick.direction': 'out', 'ytick.direction': 'out', 'axes.grid': False, 'grid.color': GRID, 'grid.linewidth': LW['grid'],
        'legend.fontsize': SIZE['legend'], 'legend.frameon': False, 'legend.handlelength': 1.4, 'legend.handletextpad': .4, 'legend.borderaxespad': .2,
        'lines.linewidth': LW['data'], 'lines.markersize': MS, 'errorbar.capsize': 0, 'axes.unicode_minus': True,
        'svg.fonttype': 'none', 'pdf.fonttype': 42, 'savefig.dpi': 300, 'savefig.facecolor': 'white', 'figure.constrained_layout.use': True})

def figure(width='full', height_mm=60, **kw):
    return plt.figure(figsize=(WIDTH[width], height_mm * MM), **kw)

def panel_label(ax, letter, title=None):
    """Panel letter (bold, 10 pt) and a short statement title (bold, 8 pt) on one line above the axes. The letter is
    aligned with the left edge of the panel's tick-label/axis-label box, the title with the axes spine."""
    if title: ax.set_title(title, loc='left', fontsize=SIZE['title'], fontweight='bold', color=INK, pad=5)
    labels = getattr(ax.figure, '_panel_labels', []); labels.append((ax, letter)); ax.figure._panel_labels = labels

def _place_labels(fig):
    fig.canvas.draw(); r = fig.canvas.get_renderer(); inv = fig.transFigure.inverted()
    fig.set_layout_engine('none')   # freeze the constrained layout before adding figure-level text
    for ax, letter in getattr(fig, '_panel_labels', []):
        bb = ax.get_tightbbox(r, bbox_extra_artists=[])
        title_artist = ax._left_title if ax.get_title(loc='left') else ax.title
        title_bb = title_artist.get_window_extent(r)
        letter_gap = (SIZE['panel'] + 4) * fig.dpi / 72
        x0 = max(inv.transform((min(bb.x0, title_bb.x0 - letter_gap), 0))[0], 0.003)
        y = inv.transform((0, title_bb.y0 if title_artist.get_text() else ax.get_window_extent(r).y1))[1]
        fig.text(x0, y, letter, ha='left', va='bottom', fontsize=SIZE['panel'], fontweight='bold', color=INK)

def ygrid(ax): ax.grid(axis='y', color=GRID, lw=LW['grid']); ax.set_axisbelow(True)
def xgrid(ax): ax.grid(axis='x', color=GRID, lw=LW['grid']); ax.set_axisbelow(True)

def overlaps(fig):
    """Return pairs of text artists whose rendered boxes overlap (labels, ticks, legends, annotations). Must be empty."""
    fig.canvas.draw(); r = fig.canvas.get_renderer(); items = []
    drawn, ticklabels = set(), set()   # tick labels outside the view interval are never drawn: skip them
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            for tk in axis.get_major_ticks() + axis.get_minor_ticks(): ticklabels.update({id(tk.label1), id(tk.label2)})
            for tk in axis._update_ticks(): drawn.update({id(tk.label1), id(tk.label2)})
    for t in fig.findobj(mpl.text.Text):
        if not t.get_visible() or not t.get_text().strip(): continue
        if id(t) in ticklabels and id(t) not in drawn: continue
        bb = t.get_window_extent(r)
        if bb.width > 0 and bb.height > 0: items.append((t, bb))
    bad = []
    W, H = fig.bbox.width, fig.bbox.height
    for t, bb in items:   # 1) text must stay on the canvas
        if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > W + 1 or bb.y1 > H + 1: bad.append((t.get_text()[:30], 'OUTSIDE CANVAS'))
    for ln in fig.findobj(mpl.lines.Line2D):   # 2) text must not sit on a data marker
        if ln.get_marker() in (None, 'None', '') or not ln.get_visible() or ln.axes is None: continue
        pts = ln.get_transform().transform(ln.get_xydata()); rad = ln.get_markersize() / 72 * fig.dpi / 2
        for t, bb in items:
            if t in getattr(ln.axes, 'texts', []) or t.axes is ln.axes and t not in (ln.axes.title, ln.axes.xaxis.label, ln.axes.yaxis.label) and t.get_text() in [x.get_text() for x in ln.axes.texts]:
                for x, y in pts:
                    if bb.x0 - rad < x < bb.x1 + rad and bb.y0 - rad < y < bb.y1 + rad: bad.append((t.get_text()[:30], 'ON A DATA MARKER')); break
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i][1], items[j][1]
            if a.overlaps(b) and min(a.x1, b.x1) - max(a.x0, b.x0) > 1 and min(a.y1, b.y1) - max(a.y0, b.y0) > 1:
                bad.append((items[i][0].get_text()[:30], items[j][0].get_text()[:30]))
    return bad

def save(fig, path, check=True, formats=('svg', 'pdf', 'png')):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    _place_labels(fig)
    if check:
        bad = overlaps(fig)
        if bad: raise RuntimeError(f'text overlap in {path.name}: {bad[:6]}')
    for ext in formats: fig.savefig(path.with_suffix('.' + ext))
    plt.close(fig)

# ---------------- Plotly template for the interactive gallery (same tokens)
def plotly_template():
    return dict(layout=dict(font=dict(family='Noto Sans CJK SC, PingFang SC, Arial', size=12, color=INK2), paper_bgcolor='white', plot_bgcolor='white',
                            colorway=[FAMILY['case'], FAMILY['lr5mm'], FAMILY['mae'], INK, INK3],
                            xaxis=dict(showgrid=False, linecolor=AXIS, ticks='outside', zeroline=False), yaxis=dict(gridcolor=GRID, linecolor=AXIS, ticks='outside', zeroline=False),
                            legend=dict(orientation='h', y=1.08, x=0, font=dict(size=11)), margin=dict(l=60, r=20, t=40, b=50),
                            hoverlabel=dict(bgcolor='white', bordercolor=AXIS, font=dict(color=INK, size=12))))
