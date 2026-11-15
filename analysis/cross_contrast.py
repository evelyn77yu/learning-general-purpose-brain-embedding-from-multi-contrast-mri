"""v6.1 section 5.1: formal cross-contrast readout transfer (CPU only, read-only on existing features).

Question: does a linear readout fitted on one contrast's embedding still work when applied to another contrast of
different (held-out) people? Compared across V0, the 2k methods (3 seeds each) and the scaled models.

Primary task: sex on B4 (never used in adaptation or validation).
  Cohort T2:    cases with T1w + T2w and known sex   (HCP 224, IXI 124, NKI 1; n = 349)
  Cohort FLAIR: cases with T1w + FLAIR and known sex (NKI 161, BrainLat 4;    n = 165)
  Outer: 10 repeats x stratified 5-fold (by sex; seed 20260911 + repeat), identical for every model and condition.
  Inner: 3-fold on the training part only, selects C in {.001, .01, .1, 1} for each training contrast separately.
  StandardScaler fitted on the training part of the training contrast only, then applied to the test contrast.
  Conditions on the SAME test people:
    T1->T1  (readout fitted on T1, tested on T1)       same-contrast reference for T1
    X->X    (fitted on X, tested on X)                 same-contrast reference for the target contrast
    T1->X   (fitted on T1, tested on X)                cross-contrast transfer
    X->T1   (fitted on X, tested on T1)                reverse transfer (secondary)
  Primary metric: transfer loss L = BA(T1->X) - BA(X->X)  (same test people, same test contrast).
  Secondary:      BA(T1->X) - BA(T1->T1).
Secondary tasks (descriptive only, no tests):
  Age (ridge, MAE in years) on people with numeric age: IXI for T2 (n = 124), NKI + BrainLat for FLAIR.
  PT002 binary diagnosis (59 people, all three contrasts), the archived 10 x 5 folds (S2_downstream_20261103).
Uncertainty: subject cluster bootstrap (2,000 resamples). Each resample draws people once and is applied to every
  model, seed and condition together; BA is recomputed from the stored out-of-fold predictions of each repeat and
  averaged over repeats. Inference is conditional on the trained encoders. Method values are seed means computed
  inside each resample.
Pre-specified comparisons on L (per target contrast; Holm over all 10):
  A3 - A1, A3 - A2, A3 - V0, B3 - A1, C3 - A2.
Added 2026-11-11 (after D1-D3 training, before any D cross-contrast result; separate Holm family of 6):
  D3 - A3, D3 - B3, D3 - C3.
Outputs: results/cross_contrast.json (aggregates only); per-person out-of-fold predictions -> private/ (not published).
"""
import json, sys, hashlib
from pathlib import Path
import numpy as np, torch
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.metrics import balanced_accuracy_score
from joblib import Parallel, delayed
sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import X, B4KEY, PT002, METHODS

W = Path(__file__).resolve().parents[1]
CS = [.001, .01, .1, 1.]; AS = [1., 10., 100., 1000., 10000.]
NB = 2000; BSEED = 20261110
CH = {'T1': 0, 'T2': 1, 'FLAIR': 2}
COMPARISONS = [('A3', 'A1'), ('A3', 'A2'), ('A3', 'V0'), ('B3', 'A1'), ('C3', 'A2')]
# added 2026-11-11 after D1-D3 finished training and BEFORE any D cross-contrast result was computed; separate Holm family
COMPARISONS_D = [('D3', 'A3'), ('D3', 'B3'), ('D3', 'C3')]
logreg = lambda c: LogisticRegression(C=c, penalty='l2', solver='lbfgs', max_iter=3000, random_state=20260911)


def fage(a):
    try: return float(str(a).replace('+', '').split('-')[0]) if '-' not in str(a) else np.nan
    except ValueError: return np.nan


def outer_splits(y, n_rep=10, strat=True):
    out = []
    for rep in range(n_rep):
        seed = 20260911 + rep
        cv = StratifiedKFold(5, shuffle=True, random_state=seed) if strat else KFold(5, shuffle=True, random_state=seed)
        for k, (tr, te) in enumerate(cv.split(y, y) if strat else cv.split(y), 1):
            icv = StratifiedKFold(3, shuffle=True, random_state=seed * 100 + k) if strat else KFold(3, shuffle=True, random_state=seed * 100 + k)
            inner = list(icv.split(tr, y[tr]) if strat else icv.split(tr))
            out.append((rep, tr, te, inner))
    return out


def fit_cls(xtr, ytr, inner):
    sc = {}
    for c in CS:
        v = []
        for a, b in inner:
            s = StandardScaler().fit(xtr[a]); v.append(balanced_accuracy_score(ytr[b], logreg(c).fit(s.transform(xtr[a]), ytr[a]).predict(s.transform(xtr[b]))))
        sc[c] = np.mean(v)
    c = max(sc, key=lambda k: (sc[k], -k)); s = StandardScaler().fit(xtr)
    return s, logreg(c).fit(s.transform(xtr), ytr)


def fit_reg(xtr, ytr, inner):
    sc = {}
    for al in AS:
        v = []
        for a, b in inner:
            s = StandardScaler().fit(xtr[a]); v.append(np.mean(np.abs(Ridge(alpha=al).fit(s.transform(xtr[a]), ytr[a]).predict(s.transform(xtr[b])) - ytr[b])))
        sc[al] = np.mean(v)
    al = min(sc, key=lambda k: (sc[k], k)); s = StandardScaler().fit(xtr)
    return s, Ridge(alpha=al).fit(s.transform(xtr), ytr)


def one_fold(F, src, tgt, y, sp, kind):
    """F: n x 3 x 768. Returns (rep, test idx, dict condition -> predictions)."""
    rep, tr, te, inner = sp; fit = fit_cls if kind == 'cls' else fit_reg
    a, b = F[:, CH[src]], F[:, CH[tgt]]
    sa, ma = fit(a[tr], y[tr], inner); sb, mb = fit(b[tr], y[tr], inner)
    pred = lambda s, m, x: m.predict(s.transform(x))
    return rep, te, {f'{src}->{src}': pred(sa, ma, a[te]), f'{tgt}->{tgt}': pred(sb, mb, b[te]),
                     f'{src}->{tgt}': pred(sa, ma, b[te]), f'{tgt}->{src}': pred(sb, mb, a[te])}


def oof(F, src, tgt, y, S, kind):
    """Out-of-fold predictions: condition -> array (n_rep x n)."""
    recs = Parallel(n_jobs=40)(delayed(one_fold)(F, src, tgt, y, sp, kind) for sp in S)
    n_rep = 1 + max(r[0] for r in recs); P = {}
    for rep, te, d in recs:
        for k, v in d.items():
            P.setdefault(k, np.full((n_rep, len(y)), np.nan))[rep, te] = v
    assert all(not np.isnan(v).any() for v in P.values())
    return P


def ba_rows(y, P):   # P: n_rep x n -> BA averaged over repeats (binary or multi-class; mean per-class recall)
    cl = np.unique(y)
    return float(np.mean(np.mean([(P[:, y == c] == c).mean(1) for c in cl], axis=0)))


def mae_rows(y, P):
    return float(np.mean(np.abs(P - y[None]).mean(1)))


def boot_idx(y, nb, seed):
    rng = np.random.default_rng(seed); n = len(y); out = []
    while len(out) < nb:
        b = rng.integers(0, n, n)
        if len(np.unique(y[b])) == len(np.unique(y)): out.append(b)
    return out


def summarize(stat_boot, point):
    lo, hi = np.percentile(stat_boot, [2.5, 97.5])
    p = 2 * min(np.mean(stat_boot <= 0), np.mean(stat_boot >= 0)); p = min(1., max(p, 1. / len(stat_boot)))
    return dict(point=round(100 * point, 2), ci95=[round(100 * lo, 2), round(100 * hi, 2)], p_boot=round(float(p), 4))


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.
    for r, i in enumerate(order):
        run = max(run, (m - r) * ps[i]); adj[i] = min(1., run)
    return adj


def sex_task(idx, feats, tgt, priv):
    keep = [i for i, r in enumerate(idx) if 'T1w' in r['modalities'] and {'T2': 'T2w', 'FLAIR': 'FLAIR'}[tgt] in r['modalities'] and r['sex'] in ('F', 'M')]
    y = np.array([idx[i]['sex'] == 'M' for i in keep], int); S = outer_splits(y)
    P = {}
    for m, f in feats.items():
        P[m] = oof(f[keep], 'T1', tgt, y, S, 'cls'); print('sex', tgt, m, {k: round(100 * ba_rows(y, v), 1) for k, v in P[m].items()}, flush=True)
    np.savez_compressed(priv / f'oof_sex_{tgt}.npz', ids=np.array([idx[i]['id'] for i in keep]), y=y,
                        **{f'{m}|{k}': v for m, d in P.items() for k, v in d.items()})
    B = boot_idx(y, NB, BSEED)
    conds = list(next(iter(P.values())).keys()); c_same_t1, c_same_x, c_cross, c_rev = f'T1->T1', f'{tgt}->{tgt}', f'T1->{tgt}', f'{tgt}->T1'
    # per model point values and bootstrap draws of BA per condition
    pt = {m: {c: ba_rows(y, P[m][c]) for c in conds} for m in P}
    bt = {m: {c: np.array([ba_rows(y[b], P[m][c][:, b]) for b in B]) for c in conds} for m in P}
    loss = lambda d: d[c_cross] - d[c_same_x]; loss2 = lambda d: d[c_cross] - d[c_same_t1]
    per_model = {m: dict(n=len(y), **{c: round(100 * pt[m][c], 2) for c in conds},
                         transfer_loss=summarize(loss(bt[m]), loss(pt[m])), loss_vs_T1T1=summarize(loss2(bt[m]), loss2(pt[m])))
                 for m in P}
    meth_pt = {k: np.mean([loss(pt[m]) for m in v]) for k, v in METHODS.items()}
    meth_bt = {k: np.mean([loss(bt[m]) for m in v], axis=0) for k, v in METHODS.items()}
    per_method = {k: dict(seeds=v, **summarize(meth_bt[k], meth_pt[k]),
                          **{f'mean_{c}': round(100 * float(np.mean([pt[m][c] for m in v])), 2) for c in conds}) for k, v in METHODS.items()}
    comps = {f'{a}-{b}': summarize(meth_bt[a] - meth_bt[b], meth_pt[a] - meth_pt[b]) for a, b in COMPARISONS}
    comps_d = {f'{a}-{b}': summarize(meth_bt[a] - meth_bt[b], meth_pt[a] - meth_pt[b]) for a, b in COMPARISONS_D}
    meta = dict(n=len(y), male=int(y.sum()), female=int(len(y) - y.sum()),
                sources={s: sum(idx[i]['source'] == s for i in keep) for s in sorted({idx[i]['source'] for i in keep})})
    return dict(meta=meta, per_model=per_model, per_method=per_method, comparisons=comps, comparisons_D=comps_d)


def age_task(idx, feats, tgt):
    keep = [i for i, r in enumerate(idx) if 'T1w' in r['modalities'] and {'T2': 'T2w', 'FLAIR': 'FLAIR'}[tgt] in r['modalities'] and not np.isnan(fage(r['age']))]
    y = np.array([fage(idx[i]['age']) for i in keep]); S = outer_splits(y, strat=False); res = {}
    for m, f in feats.items():
        P = oof(f[keep], 'T1', tgt, y, S, 'reg'); res[m] = {k: round(mae_rows(y, v), 2) for k, v in P.items()}
        print('age', tgt, m, res[m], flush=True)
    meth = {k: {c: round(float(np.mean([res[m][c] for m in v])), 2) for c in next(iter(res.values()))} for k, v in METHODS.items()}
    return dict(meta=dict(n=len(y), age_mean=round(float(y.mean()), 1), age_sd=round(float(y.std()), 1),
                          sources={s: sum(idx[i]['source'] == s for i in keep) for s in sorted({idx[i]['source'] for i in keep})}),
                per_model_MAE_years=res, per_method_MAE_years=meth)


def pt002_task():
    rows = json.loads((X/'S4_training_20261027/features/index.json').read_text())
    y = np.array([r['group'] != 'Control' for r in rows], int)
    folds = json.loads((X/'S2_downstream_20261103/splits/folds.json').read_text()); assert len(folds) == 50
    S = [(f['repeat'] - 1, np.array(f['train']), np.array(f['test']), [(np.array(a), np.array(b)) for a, b in f['inner']]) for f in folds]
    res = {}
    for m, path in PT002.items():
        F = torch.load(path, weights_only=True).numpy(); assert F.shape == (59, 3, 768)
        res[m] = {}
        for tgt in ('T2', 'FLAIR'):
            P = oof(F, 'T1', tgt, y, S, 'cls'); res[m].update({k: round(100 * ba_rows(y, v), 2) for k, v in P.items()})
        print('pt002', m, res[m], flush=True)
    meth = {k: {c: round(float(np.mean([res[m][c] for m in v])), 2) for c in next(iter(res.values()))} for k, v in METHODS.items()}
    return dict(meta=dict(n=59, positives=int(y.sum())), per_model_BA=res, per_method_BA=meth)


def main():
    priv = W/'private'; priv.mkdir(exist_ok=True)
    idx = json.loads((X/'extended_tasks_20261106/features/b4_index.json').read_text())
    feats = {m: torch.load(X/f'extended_tasks_20261106/features/b4_{k}.pt', weights_only=False)['per_sequence'].numpy() for m, k in B4KEY.items()}
    out = dict(protocol=__doc__, code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), sex={}, age={})
    for tgt in ('T2', 'FLAIR'):
        out['sex'][tgt] = sex_task(idx, feats, tgt, priv)
    keys = [(t, k) for t in ('T2', 'FLAIR') for k in out['sex'][t]['comparisons']]
    adj = holm(np.array([out['sex'][t]['comparisons'][k]['p_boot'] for t, k in keys]))
    for (t, k), a in zip(keys, adj): out['sex'][t]['comparisons'][k]['p_holm'] = round(float(a), 4)
    keys = [(t, k) for t in ('T2', 'FLAIR') for k in out['sex'][t]['comparisons_D']]
    adj = holm(np.array([out['sex'][t]['comparisons_D'][k]['p_boot'] for t, k in keys]))
    for (t, k), a in zip(keys, adj): out['sex'][t]['comparisons_D'][k]['p_holm'] = round(float(a), 4)
    (W/'results'/'cross_contrast.json').write_text(json.dumps(out, indent=1, ensure_ascii=False))
    for tgt in ('T2', 'FLAIR'):
        out['age'][tgt] = age_task(idx, feats, tgt)
    out['pt002_binary'] = pt002_task()
    (W/'results'/'cross_contrast.json').write_text(json.dumps(out, indent=1, ensure_ascii=False)); print('SAVED', flush=True)


if __name__ == '__main__':
    main()
