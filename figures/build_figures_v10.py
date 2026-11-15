"""v10 figures (round 7 restructure): per-cohort domain-shift figures, mean-shift PCA, token scaling,
missing-contrast panel, transfer slope panel and the redrawn encoding/training/evaluation diagram.

Aggregates come from the same archived JSON files as build_figures_v7.py. Three server-only views
(confusion matrices, Tao Wu PCA, mean-shift PCA) are read from VIEWS, written by
experiments/thesis_v10_views_20261111/compute_views.py from archived features (no retraining).
Optional per-seed values for the scaled configurations are read from SEEDS_EXTRA when present.
Run: MRI_FIGURE_FONT_DIR=../../figure_standard_20261107/fonts python build_figures_v10.py [names]
"""
from pathlib import Path
import json
import build_figures as bf
import build_figures_v7 as v7
import build_figures_v6 as v
from build_figures_v6 import fs, np, plt, Line2D, J, SC, SEED, TOK, CC
from matplotlib.patches import Patch, FancyBboxPatch

save, DISPLAY, PATHS, ORDER, XS = v7.save, v7.DISPLAY, v7.PATHS, v7.ORDER, v7.XS
VIEWS = Path('/path/to/FOMO300K/experiments/thesis_v10_views_20261111')
SEEDS_EXTRA = Path(__file__).resolve().parent / 'data_v10_seed_values.json'
EXTRA = J(SEEDS_EXTRA) if SEEDS_EXTRA.exists() else {}
COV = J(bf.D / 'revision_evidence_20261107/results/covariates_and_site.json')['baselines']
STRUCT = J(bf.D / 'thesis_v6_analyses_20261110/results/structure_controls.json')
DER = J(bf.D / 'thesis_v6_analyses_20261110/results/token_cos_derangement_v9.json')['models']
def tok(m, k):
    return DER[m]['derangement'] if k == 'cos_same_contrast_diff_position' else TOK[m][k]
SHORT = {'Contrastive': 'Contr.', '5 mm input': '5 mm', 'Contrastive + reconstruction': 'Contr. + recon.'}

def seeds(m, key):
    """Per-seed values when archived (2k from the seed table; scaled configs from SEEDS_EXTRA), else the mean only."""
    if m in SEED['results'] and key in SEED['results'][m]: return list(SEED['results'][m][key])
    if m in EXTRA and key in EXTRA[m]: return list(EXTRA[m][key])
    return [SC[m][key]]

def path_seeds(ax, key, ref=True):
    for ids, c, _ in PATHS:
        ys = [SC[m][key] for m in ids]
        ax.plot(XS, ys, color=c, lw=fs.LW['data'], zorder=3)
        for x, m in zip(XS, ids):
            s = seeds(m, key)
            if len(s) > 1:
                for j, y in enumerate(s): v.pt(ax, x + (j - 1) * .16, y, m, hollow=True, ms=fs.MS - 1.6, z=2)
            v.pt(ax, x, SC[m][key], m)
    if ref: ax.axhline(SC['V0'][key], **v.V0L)
    ax.set_xticks(XS); ax.set_xlabel('Training cases (thousands)'); fs.ygrid(ax)

def legend_paths(fig, extra=(), ncol=4):
    h = [Line2D([], [], color=c, marker=v.mk(ids[0]), ms=3.5, label=lab) for ids, c, lab in PATHS]
    h += [Line2D([], [], **v.V0L, marker='^', ms=3.5, label='Not adapted')] + list(extra)
    fig.legend(handles=h, loc='outside upper center', ncol=ncol, columnspacing=1.4)

CHANCE = Line2D([], [], color=fs.REF['chance'], ls=':', lw=fs.LW['ref'], label='Chance')
SEEDH = Line2D([], [], marker='o', mfc='white', color=fs.INK3, ls='none', ms=fs.MS - 1.6, label='Single seeds')

# ---------------------------------------------------------------- encoding / training / evaluation diagram
def architecture():
    box, arrow, canvas = bf.box, bf.arrow, bf.canvas
    T = fs.SIZE['tick'] - .4; A = fs.SIZE['annot']
    f = fs.figure('full', 128)
    gs = f.add_gridspec(2, 2, height_ratios=[.85, 1.05], width_ratios=[1.25, 1], hspace=.18, wspace=.08)
    a = f.add_subplot(gs[0, :]); fs.panel_label(a, 'a', 'From multi-contrast input to token, contrast and case embeddings'); canvas(a)
    cs = [('T1w', .70, '-'), ('T2w', .45, '-'), ('FLAIR', .20, '--')]
    for name, y, ls in cs:
        a.add_patch(FancyBboxPatch((0, y), .1, .17, boxstyle='round,pad=0.004,rounding_size=0.01', fc='#F4F1EC' if ls == '-' else 'white',
                                   ec=fs.INK3, lw=fs.LW['axis'], ls=ls))
        a.text(.05, y + .085, name + ('\n(missing)' if ls == '--' else '\n256×256×64'), ha='center', va='center', fontsize=T, color=fs.INK if ls == '-' else fs.INK3, linespacing=1.3)
        arrow(a, (.1, y + .085), (.145, y + .085), ls=ls)
    a.text(.05, .05, '$x_{ic}$, contrast $c\\in C_i$', ha='center', fontsize=A, color=fs.INK2)
    box(a, .145, .2, .15, .67, 'Patch embedding\n32×32×4 voxels\n↓\n1,024 tokens\n+ 3D position\nencoding', fsz=T)
    arrow(a, (.295, .535), (.33, .535))
    box(a, .33, .2, .15, .67, 'Shared 3D ViT\n(RadFM init.)\n12 layers\n768 d · 8 heads\nsame weights\nfor every contrast', fsz=T, fc='#E8EEF5')
    arrow(a, (.48, .535), (.515, .535))
    box(a, .515, .2, .14, .67, 'Tokens\n$f_\\theta(x_{ic})_p$\n1,024 × 768\nper contrast', fsz=T)
    arrow(a, (.655, .535), (.69, .535))
    box(a, .69, .2, .13, .67, 'Mean over\ntokens\n$h_{ic}$\n768 d\nper contrast', fsz=T)
    arrow(a, (.82, .535), (.855, .535))
    box(a, .855, .2, .145, .67, 'Mean over\navailable\ncontrasts\n$z_i$, 768 d\nper case', fsz=T, fc='#F4F1EC')
    for x, w, t in [(.515, .14, 'token analysis'), (.69, .13, 'cross-contrast transfer\ncontrast identity'), (.855, .145, 'clinical readouts, probes\nmissing-contrast test')]:
        a.text(x + w / 2, .1, t, ha='center', va='center', fontsize=A, color=fs.FAMILY['case'], linespacing=1.25)
    b = f.add_subplot(gs[1, 0]); fs.panel_label(b, 'b', 'Three adaptation schemes (training only)'); canvas(b)
    rows = [(.68, 'Contrastive', 'Two augmented\nviews of a case', 'Encoder → $z$\n→ projection', 'InfoNCE', fs.FAMILY['case']),
            (.37, '5 mm input', 'Views blurred\nto ≈5 mm slices', 'Encoder → $z$\n→ projection', 'InfoNCE', fs.FAMILY['lr5mm']),
            (.06, 'Contr. +\nrecon.', '25% of patches\nvisible', 'Visible-token mean\n→ proj. + decoder', 'InfoNCE +\nreconstruction', v.col('D1'))]
    for y, name, i1, i2, i3, c in rows:
        b.text(0, y + .12, name, fontsize=A, fontweight='bold', color=c, va='center', linespacing=1.2)
        box(b, .17, y, .25, .24, i1, fsz=A); arrow(b, (.42, y + .12), (.46, y + .12))
        box(b, .46, y, .25, .24, i2, fsz=A); arrow(b, (.71, y + .12), (.75, y + .12))
        box(b, .75, y, .25, .24, i3, fsz=A, fc='#F4F1EC')
    c = f.add_subplot(gs[1, 1]); fs.panel_label(c, 'c', 'Frozen evaluation (labels used only here)'); canvas(c)
    box(c, .0, .76, 1, .17, 'Adapted encoder frozen → embeddings extracted once', fsz=A, fc='#E8EEF5')
    box(c, .0, .44, .48, .26, 'Linear readout\nL2 logistic regression\nouter 10×5 CV, inner 3-fold C', fsz=A)
    box(c, .52, .44, .48, .26, 'Linear probes · CKA\neffective rank\nt-SNE / PCA', fsz=A)
    box(c, .0, .06, .48, .3, 'Clinical cohorts with\nage, sex and site baselines\ncross-contrast transfer\nmissing-contrast test', fsz=A, fc='#F4F1EC')
    box(c, .52, .06, .48, .3, 'Contrast, source, sex,\nage group; token position\nand tissue; mean shift', fsz=A, fc='#F4F1EC')
    for x in (.24, .76): arrow(c, (x, .76), (x, .7)); arrow(c, (x, .44), (x, .36))
    save(f, 'fig06_architecture', check=False)

# ---------------------------------------------------------------- pre-training methods (2k)

def meanshift():
    ms = J(VIEWS / 'meanshift_pca.json'); rng = np.random.default_rng(3); pick = rng.choice(ms['n'], 40, replace=False)
    f = fs.figure('full', 72); a, b, c = f.subplots(1, 3, gridspec_kw=dict(width_ratios=[1, 1, 1.05]))
    C1, C2 = fs.FAMILY['case'], fs.FAMILY['lr5mm']
    for ax, key, L, title in ((a, 'raw', 'a', 'Raw embeddings'), (b, 'centred', 'b', 'Per-contrast centred')):
        fs.panel_label(ax, L, title); t1, t2 = np.array(ms[key]['t1']), np.array(ms[key]['t2'])
        for i in pick: ax.plot([t1[i, 0], t2[i, 0]], [t1[i, 1], t2[i, 1]], color=fs.GRID, lw=.5, zorder=1)
        ax.scatter(*t1.T, s=5, color=C1, alpha=.75, lw=0, zorder=2); ax.scatter(*t2.T, s=5, color=C2, alpha=.75, lw=0, zorder=2)
        e = ms[key]['evr']; ax.set(xlabel=f'PC1 ({100*e[0]:.0f}%)', ylabel=f'PC2 ({100*e[1]:.0f}%)', xticks=[], yticks=[])
    fs.panel_label(c, 'c', 'T1 → own T2 retrieval (top-1)')
    res = STRUCT['cohorts']['T2']['per_method']; mods = ['V0', 'A1', 'A2', 'A3', 'B3', 'C3', 'D3']
    shades = ['#D9D4CC', '#9A948B', fs.INK]; w = .26
    for j, var in enumerate(['raw', 'global_centred', 'per_contrast_centred']):
        c.barh(np.arange(len(mods)) + (j - 1) * w, [res[m][var]['top1_all'] for m in mods], height=w, color=shades[j])
    c.set_yticks(range(len(mods)), [DISPLAY[m] for m in mods]); c.invert_yaxis(); c.set_xlabel('Top-1 (%)'); fs.xgrid(c); c.tick_params(axis='y', length=0)
    f.legend(handles=[Line2D([], [], marker='o', color=C1, ls='none', ms=3, label='T1'), Line2D([], [], marker='o', color=C2, ls='none', ms=3, label='T2'),
                      Line2D([], [], color=fs.GRID, label='Same person')] + [Patch(color=s, label=l) for s, l in zip(shades, ['Raw', 'Global centred', 'Per-contrast centred'])],
             loc='outside upper center', ncol=6)
    save(f, 'fig24_meanshift')

# ---------------------------------------------------------------- scaling: token relations
def token_scaling():
    keys = [('cos_same_position_diff_contrast', 'a', 'Same position, T1 vs T2', 'Cosine similarity'),
            ('cos_same_contrast_diff_position', 'b', 'Within T1, other positions', 'Cosine similarity'),
            ('si_T1_to_T2', 'c', 'Position probe, T1 → T2', 'Balanced accuracy'),
            ('tissue_T1_to_T2', 'd', 'Tissue probe', 'Balanced accuracy')]
    f = fs.figure('full', 128); axs = f.subplots(2, 2).ravel()
    for ax, (k, L, title, yl) in zip(axs, keys):
        fs.panel_label(ax, L, title)
        for ids, c, _ in PATHS:
            pts = [(x, m) for x, m in zip(XS, ids) if m in TOK]
            ls = '-' if len(pts) == len(ids) else (0, (3, 2))
            ax.plot([x for x, _ in pts], [tok(m, k) for _, m in pts], color=c, lw=fs.LW['data'], ls=ls)
            for x, m in pts: v.pt(ax, x, tok(m, k), m)
            if k == 'tissue_T1_to_T2':
                ax.plot([x for x, _ in pts], [TOK[m]['tissue_within_T1'] for _, m in pts], color=c, lw=.8, ls=ls)
                for x, m in pts: v.pt(ax, x, TOK[m]['tissue_within_T1'], m, hollow=True)
        ax.axhline(tok('V0', k), **v.V0L); ax.set(xticks=XS, xlabel='Training cases (thousands)', ylabel=yl); fs.ygrid(ax)
    axs[3].axhline(TOK['V0']['tissue_within_T1'], **v.V0L); axs[3].axhline(1 / 3, color=fs.REF['chance'], ls=':', lw=fs.LW['ref'])
    axs[3].text(5, .585, 'within T1 (hollow)', fontsize=fs.SIZE['annot'], color=fs.INK2, ha='center'); axs[3].text(5, .45, 'T1 → T2 (filled)', fontsize=fs.SIZE['annot'], color=fs.INK2, ha='center')
    axs[0].set_ylim(.18, .42); axs[1].set_ylim(.22, .48); axs[2].set_ylim(.76, 1.0); axs[3].set_ylim(.3, .6)
    legend_paths(f, extra=[Line2D([], [], color=fs.INK3, ls=(0, (3, 2)), label='2k and 8k only'), CHANCE], ncol=3)
    save(f, 'fig25_token_scaling')

# ---------------------------------------------------------------- domain shift: cohorts
def nigerian():
    cm = J(VIEWS / 'nigerian_confusion.json')
    f = fs.figure('full', 118); gs = f.add_gridspec(2, 4, height_ratios=[1, .95])
    a = f.add_subplot(gs[0, :2]); b = f.add_subplot(gs[0, 2:])
    for ax, k, L, t, ch in ((a, 'PT002 3-class', 'a', 'Three classes (chance 33%)', 33.3), (b, 'PT002 binary', 'b', 'Patients vs controls (chance 50%)', 50)):
        fs.panel_label(ax, L, t); path_seeds(ax, k); ax.set_ylabel('Balanced accuracy (%)'); ax.axhline(ch, color=fs.REF['chance'], ls=':', lw=fs.LW['ref'])
    a.set_ylim(31, 54); b.set_ylim(48, 78)
    labs = ['Control', 'Dementia', 'PD']
    for j, (key, title) in enumerate((('V0', 'Not adapted'), ('A2', '5 mm input · 2k (3 seeds pooled)'))):
        ax = f.add_subplot(gs[1, 2 * j:2 * j + 2]); fs.panel_label(ax, 'c' if j == 0 else '', title)
        M = np.array(cm[key]['row_norm']); ax.imshow(M, cmap='Greys', vmin=0, vmax=.8)
        for r in range(3):
            for q in range(3): ax.text(q, r, f'{100*M[r, q]:.0f}%', ha='center', va='center', fontsize=fs.SIZE['annot'], color='white' if M[r, q] > .45 else fs.INK)
        ax.set_xticks(range(3), labs); ax.set_yticks(range(3), labs if j == 0 else ['', '', '']); ax.set_xlabel('Predicted')
        if j == 0: ax.set_ylabel('True')
        ax.tick_params(length=0)
        for sp in ax.spines.values(): sp.set_visible(False)
    legend_paths(f, extra=[SEEDH, CHANCE], ncol=6)
    save(f, 'fig26_nigerian')

def brainlat_cov():
    f = fs.figure('full', 80); a, b = f.subplots(1, 2, gridspec_kw=dict(width_ratios=[.85, 1.15]))
    fs.panel_label(a, 'a', 'Effect of age matching')
    for m in ORDER:
        y0, y1 = SC[m]['BrainLat all'], SC[m]['BrainLat age-matched']
        if m == 'V0': a.plot([0, 1], [y0, y1], **v.V0L, zorder=5); continue
        a.plot([0, 1], [y0, y1], color=v.col(m), lw=.9, alpha=.85); v.pt(a, 0, y0, m, ms=fs.MS - 1); v.pt(a, 1, y1, m, ms=fs.MS - 1)
    a.set(xticks=[0, 1], xlim=(-.3, 1.3), ylabel='Balanced accuracy (%)', ylim=(48, 68)); a.set_xticklabels(['All', 'Age-matched']); fs.ygrid(a)
    fs.panel_label(b, 'b', 'Covariate baselines vs embeddings')
    B = COV['brainlat']; base = [('Age + sex', B['age_sex']), ('Site', B['site']), ('Age + sex + site', B['age_sex_site'])]
    for i, (n, x) in enumerate(base):
        b.barh(i, x, color='#D9D4CC', height=.6); b.text(x + .4, i, f'{x:.1f}', va='center', fontsize=fs.SIZE['annot'], color=fs.INK2)
    yy = len(base) + .6; rows = [('Not adapted', ['V0'])] + [(lab, ids) for ids, _, lab in PATHS]
    for j, (lab, ids) in enumerate(rows):
        y = yy + j
        for q, m in enumerate(ids): v.pt(b, SC[m]['BrainLat all'], y + (q - 1.5) * .13 * (len(ids) > 1), m)
    b.axhline(len(base) - .2, color=fs.GRID, lw=.7); b.axvline(50, color=fs.REF['chance'], ls=':', lw=fs.LW['ref'])
    b.set_yticks(list(range(len(base))) + [yy + j for j in range(len(rows))], [n for n, _ in base] + [r[0] + (' (2k–8k)' if r[0] != 'Not adapted' else '') for r in rows])
    b.invert_yaxis(); b.set(xlim=(45, 72), xlabel='Balanced accuracy (%)'); fs.xgrid(b); b.tick_params(axis='y', length=0)
    legend_paths(f, extra=[Line2D([], [], marker=v.mk('B3'), color=v.col('B3'), ls='none', label='Darker = larger pool'), CHANCE], ncol=3)
    save(f, 'fig27_brainlat')

def taowu():
    tw = J(VIEWS / 'taowu_pca.json'); dx = np.array(tw['diagnosis'])
    f = fs.figure('full', 76); gs = f.add_gridspec(1, 3, width_ratios=[1.25, 1, 1]); a = f.add_subplot(gs[0])
    fs.panel_label(a, 'a', 'PD vs control (n = 40)')
    for y, m in enumerate(ORDER):
        s = seeds(m, 'Tao Wu')
        if len(s) > 1:
            for z in s: v.pt(a, z, y, m, hollow=True, ms=fs.MS - 1.6, z=2)
        v.pt(a, SC[m]['Tao Wu'], y, m)
    a.axvline(SC['V0']['Tao Wu'], **v.V0L); a.axvline(50, color=fs.REF['chance'], ls=':', lw=fs.LW['ref'])
    a.set_yticks(range(len(ORDER)), [DISPLAY[m] for m in ORDER]); a.invert_yaxis(); a.set(xlim=(38, 72), xlabel='Balanced accuracy (%)'); fs.xgrid(a)
    for yy in [.5, 4.5, 8.5]: a.axhline(yy, color=fs.GRID, lw=.7)
    for j, (key, title) in enumerate((('V0', 'Not adapted'), ('A3', 'Contr. + recon. · 2k'))):
        ax = f.add_subplot(gs[j + 1]); fs.panel_label(ax, 'b' if j == 0 else '', title); xy = np.array(tw[key]['xy'])
        for d, c in (('Control', fs.INK3), ('PD', fs.FAMILY['lr5mm'])):
            ax.scatter(*xy[dx == d].T, s=12, color=c, lw=0, alpha=.85, label=d)
        e = tw[key]['evr']; ax.set(xlabel=f'PC1 ({100*e[0]:.0f}%)', ylabel=f'PC2 ({100*e[1]:.0f}%)', xticks=[], yticks=[])
    legend_paths(f, extra=[SEEDH, CHANCE, Line2D([], [], marker='o', color=fs.INK3, ls='none', label='Control'), Line2D([], [], marker='o', color=fs.FAMILY['lr5mm'], ls='none', label='PD')], ncol=4)
    save(f, 'fig28_taowu')

# ---------------------------------------------------------------- domain shift: transfer and missing contrast
def transfer():
    f = fs.figure('full', 119); axs = f.subplots(1, 3, gridspec_kw=dict(width_ratios=[1, 1, .8]))
    for ax, (tg, L) in zip(axs[:2], [('T2', 'a'), ('FLAIR', 'b')]):
        fs.panel_label(ax, L, f'T1 readout on {tg} (n = {CC[tg]["meta"]["n"]})')
        for y, m in enumerate(ORDER):
            q = CC[tg]['per_method'][m]; ax.plot(q['ci95'], [y, y], color=v.col(m), lw=1.3); v.pt(ax, q['point'], y, m)
        ax.axvline(0, color=fs.INK3, lw=.8); ax.axvline(CC[tg]['per_method']['V0']['point'], **v.V0L)
        ax.set(xlim=(-34, 10), xlabel='Transfer loss (pp)'); fs.xgrid(ax)
        for yy in [.5, 4.5, 8.5]: ax.axhline(yy, color=fs.GRID, lw=.7)
        ax.set_ylim(len(ORDER) - .5, -.5)
    axs[0].set_yticks(range(len(ORDER)), [DISPLAY[m] for m in ORDER]); axs[1].set_yticks(range(len(ORDER)), [''] * len(ORDER))
    c = axs[2]; fs.panel_label(c, 'c', 'Absolute BA, T2 group')
    for m in ORDER:
        q = CC['T2']['per_method'][m]; y0, y1 = q['mean_T1->T1'], q['mean_T1->T2']
        if m == 'V0': c.plot([0, 1], [y0, y1], **v.V0L, zorder=5); continue
        c.plot([0, 1], [y0, y1], color=v.col(m), lw=.9); v.pt(c, 0, y0, m, ms=fs.MS - 1); v.pt(c, 1, y1, m, ms=fs.MS - 1)
    c.axhline(50, color=fs.REF['chance'], ls=':', lw=fs.LW['ref'])
    for m, txt, dy in (('D2', 'Contr.+recon. 6k', 0), ('V0', 'Not adapted', 0), ('D3', 'Contr.+recon. 8k', -1.4), ('B3', 'Contr./5 mm 8k', 0)):
        c.text(1.1, CC['T2']['per_method'][m]['mean_T1->T2'] + dy, f"{txt} {CC['T2']['per_method'][m]['mean_T1->T2']:.1f}" if m != 'B3' else txt + ' ≈51.5', fontsize=fs.SIZE['annot'] - .5, va='center', color=fs.INK2)
    c.set(xticks=[0, 1], xlim=(-.25, 2.35), ylim=(45, 85), ylabel='Balanced accuracy (%)'); c.set_xticklabels(['T1 → T1', 'T1 → T2']); fs.ygrid(c)
    f.legend(handles=[Line2D([], [], color=cc, marker=v.mk(ids[0]), ms=3.5, label=lab) for ids, cc, lab in PATHS] + [Line2D([], [], color=fs.INK3, marker='o', label='a–b: estimate and 95% CI'),
                      Line2D([], [], **v.V0L, marker='^', ms=3.5, label='Not adapted'), CHANCE, Line2D([], [], marker='o', color=fs.INK3, ls='none', label='Darker = larger pool')], loc='outside upper center', ncol=4)
    save(f, 'fig19_transfer')

def missing():
    f = fs.figure('onehalf', 74); ax = f.subplots(); key = 'T1-only flip rate (%)'
    path_seeds(ax, key); ax.set(ylabel='Changed predictions (%)', ylim=(8, 38))
    h = [Line2D([], [], color=c, marker=v.mk(ids[0]), ms=3.5, label=lab) for ids, c, lab in PATHS] + [Line2D([], [], **v.V0L, label='Not adapted')]
    f.legend(handles=h, loc='outside upper center', ncol=2, columnspacing=1.0)
    save(f, 'fig29_missing')

def distribution():
    v7.distribution()

# ---------------------------------------------------------------- round 8: split method diagrams, flow chart, precision + convergence, probes
TONE = '#EEF2F7'; SAND = '#F4F1EC'
def _rbox(ax, x, y, w, h, t, fc='white', ec=None, fw='normal', fsz=None, color=None):
    bf.box(ax, x, y, w, h, t, fc=fc, ec=ec, fw=fw, fsz=fsz or fs.SIZE['annot'], color=color)

def preprocessing():
    f = fs.figure('full', 24); a = f.subplots(); bf.canvas(a); a.set_ylim(.05, .95)
    steps = ['Raw NIfTI', 'Reorient\nto RAS', 'N4 bias\ncorrection', 'HD-BET\nbrain mask', 'Rigid reg.\nto T1w', 'Min–max\nscaling', 'Resample\n256×256×64', '1,024\npatch tokens']
    n = len(steps); w = .102; gap = (1 - n * w) / (n - 1)
    for i, t in enumerate(steps):
        x = i * (w + gap); edge = i in (0, n - 1)
        _rbox(a, x, .2, w, .6, t, fc=TONE if edge else 'white', ec=fs.FAMILY['case'] if edge else fs.INK3, fw='bold' if edge else 'normal')
        if i < n - 1: bf.arrow(a, (x + w + .004, .5), (x + w + gap - .004, .5))
    save(f, 'fig04_preprocessing', check=False)

def embedding():
    T = fs.SIZE['annot']; f = fs.figure('full', 44); a = f.subplots(); bf.canvas(a); a.set_ylim(-.02, 1.0)
    for name, y, ls in (('T1w', .72, '-'), ('T2w', .47, '-'), ('FLAIR', .22, '--')):
        a.add_patch(FancyBboxPatch((0, y), .085, .18, boxstyle='round,pad=0.004,rounding_size=0.01', fc=SAND if ls == '-' else 'white', ec=fs.INK3, lw=fs.LW['axis'], ls=ls))
        a.text(.0425, y + .09, name if ls == '-' else 'FLAIR\n(missing)', ha='center', va='center', fontsize=T, color=fs.INK if ls == '-' else fs.INK3, linespacing=1.2)
        bf.arrow(a, (.085, y + .09), (.115, .56), ls=ls)
    blocks = [(.115, .15, 'Patch embedding\n32×32×4 voxels\n→ 1,024 tokens\n+ 3D position', 'white'),
              (.3, .15, 'Shared 3D ViT\n(RadFM init.)\n12 layers · 768 d\nsame for all contrasts', TONE),
              (.485, .15, 'Tokens\n$f_\\theta(x_{ic})_p$\n1,024 × 768', 'white'),
              (.67, .14, 'Mean over tokens\n$h_{ic}$ · 768 d\nper contrast', 'white'),
              (.845, .155, 'Mean over\navailable contrasts\n$z_i$ · 768 d · per case', SAND)]
    for k, (x, w, t, fc) in enumerate(blocks):
        _rbox(a, x, .3, w, .52, t, fc=fc)
        if k < len(blocks) - 1: bf.arrow(a, (x + w, .56), (blocks[k + 1][0], .56))
    for x, w, t in [(.485, .15, 'token analysis'), (.67, .14, 'cross-contrast transfer\ncontrast identity'), (.845, .155, 'clinical readouts · probes\nmissing-contrast test')]:
        a.text(x + w / 2, .14, t, ha='center', va='center', fontsize=T, color=fs.FAMILY['case'], linespacing=1.2)
    save(f, 'fig06a_embedding', check=False)

def schemes():
    T = fs.SIZE['annot']; f = fs.figure('full', 40); a = f.subplots(); bf.canvas(a); a.set_ylim(0, 1)
    rows = [('Contrastive', 'Two augmented views\nof the same case', 'Shared encoder → $z$\n→ projection head', 'InfoNCE: same case close,\nother cases apart', fs.FAMILY['case']),
            ('5 mm input', 'Views blurred to ≈5 mm\nslices (thin inputs only)', 'Shared encoder → $z$\n→ projection head', 'InfoNCE (unchanged)', fs.FAMILY['lr5mm']),
            ('Contrastive +\nreconstruction', '25% of patches\nvisible per view', 'Visible-token mean → proj.\n+ decoder 4 × 384', 'InfoNCE + masked\npatch reconstruction', v.col('D1'))]
    xs = [(.16, .24), (.43, .27), (.73, .27)]; h = .26
    for k, (name, i1, i2, i3, c) in enumerate(rows):
        y = .69 - k * .33
        a.text(0, y + h / 2, name, fontsize=T + .5, fontweight='bold', color=c, va='center', linespacing=1.15)
        for j, ((x, w), t) in enumerate(zip(xs, (i1, i2, i3))):
            _rbox(a, x, y, w, h, t, fc=SAND if j == 2 else 'white', ec=c if j == 0 else fs.INK3)
            if j < 2: bf.arrow(a, (x + w, y + h / 2), (xs[j + 1][0], y + h / 2))
    save(f, 'fig06b_schemes', check=False)

def evaluation():
    T = fs.SIZE['annot']; f = fs.figure('full', 36); a = f.subplots(); bf.canvas(a); a.set_ylim(0, 1)
    _rbox(a, 0, .2, .17, .6, 'Adapted encoder\nfrozen;\nembeddings\nextracted once', fc=TONE)
    bf.arrow(a, (.17, .5), (.2, .75)); bf.arrow(a, (.17, .5), (.2, .25))
    _rbox(a, .2, .56, .24, .38, 'Linear readout\nL2 logistic regression\n10 × 5 nested CV', fc='white')
    _rbox(a, .2, .06, .24, .38, 'Linear probes\neffective rank · CKA\nt-SNE · PCA', fc='white')
    outs_top = ['Clinical cohorts\n+ age, sex, site\nbaselines', 'Cross-contrast\ntransfer\nT1 → T2 / FLAIR', 'Missing-contrast\ntest (T1 only)']
    outs_bot = ['Contrast, source,\nsex, age group', 'Token position\nand tissue', 'Per-contrast\nmean shift']
    for row, (y, outs) in enumerate(((.56, outs_top), (.06, outs_bot))):
        bf.arrow(a, (.44, y + .19), (.47, y + .19))
        for j, t in enumerate(outs):
            _rbox(a, .47 + j * .18, y, .165, .38, t, fc=SAND)
    save(f, 'fig06c_evaluation', check=False)

def precision():
    M = bf.M; f = fs.figure('full', 60); a, b = f.subplots(1, 2)
    P, A = M['P1'], M['A1']; G, Rr = fs.REF['bf16'], fs.FAMILY['case']
    tb = [e['mean'] for e in P['train_loss']['per_epoch']]; tf = [e['mean'] for e in A['train_loss']['per_epoch']]
    vb = [A['val_curve'][0]['val499']] + [e['val499'] for e in P['val_curve']]; vf = [e['val499'] for e in A['val_curve']]
    fs.panel_label(a, 'a', 'Training loss')
    a.plot(range(1, 11), tb, '-o', ms=3, color=G, lw=fs.LW['data']); a.plot(range(1, 11), tf, '-o', ms=3, color=Rr, lw=fs.LW['data'])
    a.set(xlabel='Training epoch', ylabel='InfoNCE', xticks=[1, 5, 10], ylim=(0, .52)); fs.ygrid(a)
    fs.panel_label(b, 'b', 'Validation loss')
    b.plot(range(11), vb, '-o', ms=3, color=G, lw=fs.LW['data']); b.plot(range(11), vf, '-o', ms=3, color=Rr, lw=fs.LW['data'])
    for y, cc in ((vb[-1], G), (vf[-1], Rr)): b.annotate(f'{y:.2f}', (10, y), xytext=(4, 0), textcoords='offset points', va='center', color=cc, fontsize=fs.SIZE['annot'])
    b.set(xlabel='Training epoch', ylabel='InfoNCE', xticks=[0, 5, 10], ylim=(0, 2.05), xlim=(-.4, 12)); fs.ygrid(b)
    f.legend(handles=[Line2D([], [], color=G, marker='o', ms=3, label='BF16 parameter storage'), Line2D([], [], color=Rr, marker='o', ms=3, label='FP32 master weights')],
             loc='outside upper center', ncol=2)
    save(f, 'fig07_precision')

def convergence():
    M = bf.M; f = fs.figure('onehalf', 62); c = f.subplots()
    for arch, disp, lab in (('A1', 'A1', 'Contrastive'), ('A3', 'A2', '5 mm input'), ('A2', 'A3', 'Contrastive + reconstruction')):
        q = M[arch]['val_curve']; c.plot([v['epoch'] for v in q], [v['val499'] for v in q], color=v.col(disp), marker=v.mk(disp), ms=2.8, lw=fs.LW['data'], label=lab)
    c.set(xlabel='Training epoch', ylabel='Validation InfoNCE', xticks=[0, 5, 10], ylim=(0, 2.05)); fs.ygrid(c); c.legend(loc='upper right')
    save(f, 'fig08_convergence')

PD = J(bf.D / 'thesis_v6_analyses_20261110/results/probes_dseries.json')['models']
def organisation():
    from matplotlib.colors import LinearSegmentedColormap
    cid = J(bf.V5 / 'contrast_id.json')['models']; P = {(r['model_id'], r['label']): r for r in bf.PR}
    order = ['V0', 'A1', 'A2', 'A3', 'B3', 'C3', 'D3']
    labs = [('contrast_id', 'Contrast identity', 1 / 3), ('n_sequences', 'No. of contrasts', 1 / 3), ('source', 'Source', 1 / 16), ('sex', 'Sex', .5), ('age_group', 'Age group', .25)]
    def val(m, k):
        if m in PD: return PD[m][k]
        return cid[m]['BA'] if k == 'contrast_id' else P[(bf.ARCH_OF[m], k)]['BA_corrected_scaler_in_fold']
    ba = np.array([[val(m, k) for m in order] for k, _, _ in labs]); ch = np.array([c for *_, c in labs])[:, None]
    rel = (ba - ch) / (1 - ch)
    f = fs.figure('full', 128); gs = f.add_gridspec(2, 2, height_ratios=[1, 1.05]); a = f.add_subplot(gs[0, 0]); b = f.add_subplot(gs[0, 1]); h = f.add_subplot(gs[1, :])
    for ax, key, L, title in [(a, 'Effective rank', 'a', 'Effective rank (2k)'), (b, 'CKA to V0', 'b', 'CKA to initialization (2k)')]:
        fs.panel_label(ax, L, title)
        for x, m in enumerate(['A1', 'A2', 'A3']):
            ys = np.asarray(SEED['results'][m][key])
            for i, y in enumerate(ys): v.pt(ax, x + (i - 1) * .13, y, m, hollow=True, ms=3)
            v.pt(ax, x + .28, ys.mean(), m); ax.plot([x + .28] * 2, [ys.mean() - ys.std(ddof=1), ys.mean() + ys.std(ddof=1)], color=v.col(m), lw=.8)
        ax.axhline(SC['V0'][key], **v.V0L)
        ax.set_xticks([0, 1, 2], ['Contrastive', '5 mm\ninput', 'Contrastive\n+ recon.']); ax.set_xlim(-.4, 2.6); fs.ygrid(ax)
    a.set_ylim(155, 262); b.set_ylim(.55, 1.03)
    fs.panel_label(h, 'c', 'Attribute probes: balanced accuracy, coloured by gain over chance')
    cm = LinearSegmentedColormap.from_list('g', ['#FFFFFF', '#C9D6E6', fs.FAMILY['case'], '#173A5E'])
    h.imshow(rel, cmap=cm, vmin=0, vmax=1, aspect='auto')
    for i in range(len(labs)):
        for j in range(len(order)): h.text(j, i, f'{ba[i, j]:.2f}', ha='center', va='center', color='white' if rel[i, j] > .55 else fs.INK, fontsize=7)
    h.set_yticks(range(5), [f'{t} (chance {c:.2f})' for _, t, c in labs]); h.set_xticks(range(len(order)), [{'V0': 'Not\nadapted', 'A1': 'Contr.\n2k', 'A2': '5 mm\n2k', 'A3': 'Contr.+\nrecon. 2k', 'B3': 'Contr.\n8k', 'C3': '5 mm\n8k', 'D3': 'Contr.+\nrecon. 8k'}[m] for m in order]); h.tick_params(length=0)
    for sp in h.spines.values(): sp.set_visible(False)
    cb = f.colorbar(h.images[0], ax=h, fraction=.025, pad=.01); cb.set_label('(BA − chance) / (1 − chance)'); cb.outline.set_visible(False)
    f.legend(handles=[Line2D([], [], marker='o', mfc='white', color=fs.INK3, ls='none', label='Single training seeds'),
                      Line2D([], [], marker='o', color=fs.INK3, ls='none', label='Mean ± SD'),
                      Line2D([], [], **v.V0L, label='Not adapted')], loc='outside upper center', ncol=3)
    save(f, 'fig14_organisation')

if __name__ == '__main__':
    import sys
    only = sys.argv[1:]
    for fn in [preprocessing, embedding, schemes, evaluation, precision, convergence, organisation, meanshift, token_scaling, nigerian, brainlat_cov, taowu, transfer, missing, distribution]:
        if not only or fn.__name__ in only: fn()
