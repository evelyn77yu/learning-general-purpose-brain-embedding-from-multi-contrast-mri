"""v6.1 section 5.2: minimal site control for the BrainLat FTD observation (CPU only, read-only on existing features).

Cohort: BrainLat FTD vs CN in B4 (n = 60; identical selection to extended_tasks_20261106 'brainlat_ftd').
Site = first component of the original BrainLat path (same definition as revision_evidence_20261107/code/c4_covariates_qc.py).
It is a data-derived proxy for acquisition site, not a verified scanner record.
Models: V0; A1, A2, A3 with three seeds each (current numbering; see models.py).

Main analysis (60 people; ONE fixed outer split shared by every readout and model):
  10 repeats x stratified 5-fold by diagnosis (seed 20260911 + repeat), inner 3-fold selects C in {.001,.01,.1,1};
  StandardScaler fitted on the training part only. Readouts:
    site                      site one-hot
    cov                       age + sex + site one-hot (common covariate baseline)
    emb:<model>               case embedding (mean of available contrasts)
    emb+cov:<model>           embedding + age + sex + site one-hot
  Pre-specified primary comparisons (Holm over the 3): BA(emb+cov) of A3 - A1, A3 - A2, A3 - V0 (seed means).
  Also reported: each model's increment BA(emb+cov) - BA(cov), and the same comparisons for emb alone.
Within-site sensitivity (CLB + COB only, the two sites that contain both classes; n = 47):
  outer folds stratified by site x diagnosis (10 x 5, same seeds); readouts fitted on the pooled training part;
  out-of-fold BA computed separately inside CLB and inside COB; summary = unweighted mean of the two site BAs
  (pre-specified). Readouts: emb and emb+cov (age + sex; site is constant within a site so it is dropped).
  Comparisons A3 - A1, A3 - A2, A3 - V0 on the summary (descriptive intervals; no extra correction).
Uncertainty: subject bootstrap (2,000; main analysis: resample people; within-site: resample people inside each
  site), the same draws for every model and readout; BA recomputed from stored out-of-fold predictions and averaged
  over repeats; conditional on the trained encoders.
Outputs: results/site_control.json (aggregates); out-of-fold predictions -> private/ (not published).
"""
import json, sys, glob, hashlib
from pathlib import Path
import numpy as np, torch
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score
from joblib import Parallel, delayed
sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import X, B4KEY, METHODS
from cross_contrast import ba_rows, summarize, holm

W = Path(__file__).resolve().parents[1]; NB = 2000; BSEED = 20261111
CS = [.001, .01, .1, 1.]
logreg = lambda c: LogisticRegression(C=c, penalty='l2', solver='lbfgs', max_iter=3000, random_state=20260911)
MODELS = ['V0'] + METHODS['A1'] + METHODS['A2'] + METHODS['A3'] + ['D1', 'D2', 'D3']   # D added 2026-11-11: descriptive only, no new comparisons
MAIN = {k: METHODS[k] for k in ('V0', 'A1', 'A2', 'A3')}
COMPS = [('A3', 'A1'), ('A3', 'A2'), ('A3', 'V0')]


def splits(strata):
    out = []
    for rep in range(10):
        seed = 20260911 + rep
        for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(strata, strata), 1):
            out.append((rep, tr, te, list(StratifiedKFold(3, shuffle=True, random_state=seed * 100 + k).split(tr, strata[tr]))))
    return out


def fold(x, y, sp):
    rep, tr, te, inner = sp; sc = {}
    for c in CS:
        v = []
        for a, b in inner:
            s = StandardScaler().fit(x[tr[a]]); v.append(balanced_accuracy_score(y[tr[b]], logreg(c).fit(s.transform(x[tr[a]]), y[tr[a]]).predict(s.transform(x[tr[b]]))))
        sc[c] = np.mean(v)
    c = max(sc, key=lambda k: (sc[k], -k)); s = StandardScaler().fit(x[tr])
    return rep, te, logreg(c).fit(s.transform(x[tr]), y[tr]).predict(s.transform(x[te]))


def oof(x, y, S):
    P = np.full((10, len(y)), -1)
    for rep, te, p in Parallel(n_jobs=40)(delayed(fold)(x, y, sp) for sp in S): P[rep, te] = p
    assert (P >= 0).all(); return P


def boot(y, groups, nb, seed):
    """People resampled with replacement inside each group (groups = None -> whole cohort); both classes required per group."""
    rng = np.random.default_rng(seed); G = [np.arange(len(y))] if groups is None else [np.where(groups == g)[0] for g in np.unique(groups)]
    out = []
    while len(out) < nb:
        b = [rng.choice(g, len(g)) for g in G]
        if all(len(np.unique(y[bi])) == 2 for bi in b): out.append(b)
    return out


def main():
    idx = json.loads((X/'extended_tasks_20261106/features/b4_index.json').read_text())
    plans = {}
    for f in glob.glob(str(X/'B4_production_20261104/plans/*.json')):
        r = json.load(open(f)); plans[(r['source'], r['participant'])] = r
    def site(r):
        s = plans[(r['source'], r['participant'])]['selected_files']['T1w']['old_path'].split('/')[0]
        return 'unknown' if s.startswith('BrainLat_dataset') else s
    keep = [i for i, r in enumerate(idx) if r['source'] == 'PT010_BrainLat' and r['diagnosis'] in ('FTD', 'CN')]
    R = [idx[i] for i in keep]; y = np.array([r['diagnosis'] == 'FTD' for r in R], int)
    age = np.array([float(r['age']) for r in R]); male = np.array([r['sex'] == 'M' for r in R], float)
    st = np.array([site(r) for r in R]); sites = sorted(set(st)); S1 = np.array([[s == k for k in sites] for s in st], float)
    assert len(y) == 60 and int(y.sum()) == 26
    tab = {s: dict(FTD=int(((st == s) & (y == 1)).sum()), CN=int(((st == s) & (y == 0)).sum())) for s in sites}
    E = {m: np.nanmean(torch.load(X/f'extended_tasks_20261106/features/b4_{B4KEY[m]}.pt', weights_only=False)['per_sequence'].numpy()[keep], 1) for m in MODELS}
    out = dict(protocol=__doc__, code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               meta=dict(n=60, FTD=26, CN=34, site_by_diagnosis=tab, site_definition='first path component of the original BrainLat T1w file'))
    priv = {}

    # ---------- main analysis (60 people)
    S = splits(y); cov = np.c_[age, male, S1]
    P = {'site': oof(S1, y, S), 'cov': oof(cov, y, S)}
    for m in MODELS:
        P[f'emb:{m}'] = oof(E[m], y, S); P[f'emb+cov:{m}'] = oof(np.c_[E[m], cov], y, S)
        print('main', m, round(100 * ba_rows(y, P[f'emb:{m}']), 2), round(100 * ba_rows(y, P[f'emb+cov:{m}']), 2), flush=True)
    priv.update({f'main|{k}': v for k, v in P.items()})
    B = [b[0] for b in boot(y, None, NB, BSEED)]
    pt = {k: ba_rows(y, v) for k, v in P.items()}; bt = {k: np.array([ba_rows(y[b], v[:, b]) for b in B]) for k, v in P.items()}
    mean = lambda d, pre, k: np.mean([d[f'{pre}:{m}'] for m in MAIN[k]], axis=0)
    main = dict(site=summarize(bt['site'], pt['site']) | dict(), cov=summarize(bt['cov'], pt['cov']))
    main['per_model'] = {m: dict(emb=round(100 * pt[f'emb:{m}'], 2), emb_cov=round(100 * pt[f'emb+cov:{m}'], 2),
                                 increment_over_cov=summarize(bt[f'emb+cov:{m}'] - bt['cov'], pt[f'emb+cov:{m}'] - pt['cov'])) for m in MODELS}
    main['per_method'] = {k: dict(emb=summarize(mean(bt, 'emb', k), mean(pt, 'emb', k)), emb_cov=summarize(mean(bt, 'emb+cov', k), mean(pt, 'emb+cov', k)),
                                  increment_over_cov=summarize(mean(bt, 'emb+cov', k) - bt['cov'], mean(pt, 'emb+cov', k) - pt['cov'])) for k in MAIN}
    prim = {f'{a}-{b}': summarize(mean(bt, 'emb+cov', a) - mean(bt, 'emb+cov', b), mean(pt, 'emb+cov', a) - mean(pt, 'emb+cov', b)) for a, b in COMPS}
    for k, a in zip(prim, holm(np.array([v['p_boot'] for v in prim.values()]))): prim[k]['p_holm'] = round(float(a), 4)
    main['primary_emb_cov'] = prim
    main['secondary_emb_only'] = {f'{a}-{b}': summarize(mean(bt, 'emb', a) - mean(bt, 'emb', b), mean(pt, 'emb', a) - mean(pt, 'emb', b)) for a, b in COMPS}
    out['main'] = main

    # ---------- within-site sensitivity (CLB + COB)
    w = np.isin(st, ['CLB', 'COB']); yw, sw = y[w], st[w]; strata = np.array([f'{s}|{v}' for s, v in zip(sw, yw)])
    Sw = splits(strata); covw = np.c_[age[w], male[w]]
    Pw = {}
    for m in MODELS:
        Pw[f'emb:{m}'] = oof(E[m][w], yw, Sw); Pw[f'emb+cov:{m}'] = oof(np.c_[E[m][w], covw], yw, Sw)
    Pw['cov'] = oof(covw, yw, Sw)
    priv.update({f'within|{k}': v for k, v in Pw.items()})
    def site_ba(P_, rows=None):
        rows = np.arange(len(yw)) if rows is None else rows
        vals = {}
        for s in ('CLB', 'COB'):
            r = rows[sw[rows] == s]; vals[s] = ba_rows(yw[r], P_[:, r])
        return vals
    Bw = [np.concatenate(b) for b in boot(yw, sw, NB, BSEED + 1)]
    ptw = {k: site_ba(v) for k, v in Pw.items()}
    btw = {k: np.array([np.mean(list(site_ba(v, b).values())) for b in Bw]) for k, v in Pw.items()}
    summ = {k: float(np.mean(list(v.values()))) for k, v in ptw.items()}
    within = dict(n=int(w.sum()), sites={s: tab[s] for s in ('CLB', 'COB')}, weights='unweighted mean of CLB and COB BA',
                  cov=dict(per_site={s: round(100 * v, 2) for s, v in ptw['cov'].items()}, **summarize(btw['cov'], summ['cov'])))
    within['per_model'] = {m: {ro: dict(per_site={s: round(100 * v, 2) for s, v in ptw[f'{ro}:{m}'].items()}, mean=round(100 * summ[f'{ro}:{m}'], 2))
                               for ro in ('emb', 'emb+cov')} for m in MODELS}
    meanw = lambda d, ro, k: np.mean([d[f'{ro}:{m}'] for m in MAIN[k]], axis=0)
    within['per_method'] = {k: {ro: dict(**summarize(meanw(btw, ro, k), meanw(summ, ro, k)),
                                         per_site={s: round(100 * float(np.mean([ptw[f'{ro}:{m}'][s] for m in MAIN[k]])), 2) for s in ('CLB', 'COB')})
                                for ro in ('emb', 'emb+cov')} for k in MAIN}
    within['comparisons'] = {ro: {f'{a}-{b}': summarize(meanw(btw, ro, a) - meanw(btw, ro, b), meanw(summ, ro, a) - meanw(summ, ro, b)) for a, b in COMPS}
                             for ro in ('emb', 'emb+cov')}
    out['within_site'] = within
    (W/'private').mkdir(exist_ok=True)
    np.savez_compressed(W/'private'/'oof_site_control.npz', ids=np.array([r['id'] for r in R]), y=y, site=st, **priv)
    (W/'results'/'site_control.json').write_text(json.dumps(out, indent=1, ensure_ascii=False)); print('SAVED', flush=True)


if __name__ == '__main__':
    main()
