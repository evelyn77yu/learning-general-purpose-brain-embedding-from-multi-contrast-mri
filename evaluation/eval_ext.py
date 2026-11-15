"""Extended downstream tasks, protocol identical to PT002: 10 repeats x stratified 5-fold (seed 20260911 + repeat),
inner stratified 3-fold (seed*100 + fold) selects C in {.001,.01,.1,1}; StandardScaler (+ PCA-8) fit on training
folds only; readouts full 768-d and PCA-8; balanced accuracy, AUROC; mean, SD over the 10 repeat means.
Tasks (python eval_ext.py <task>):
  brainlat     in-distribution held-out: BrainLat AD+FTD vs CN (B4, never in pretraining or validation)
  brainlat_am  same, nearest-age pairs (|age diff| <= 3 y, greedy without replacement)
  brainlat_ftd FTD vs CN (age-comparable subgroup)
  oasis2       OOD: OASIS2 baseline visit, Demented vs Nondemented (Converted excluded)
  taowu        OOD: Tao Wu PD vs Control
  b4_sex       representation diagnostic: sex on all B4 cases (case feature = mean of available sequences)
  b4_missing   representation diagnostic: T1-only vs all-sequence features on B4 multi-sequence cases
Baselines on the same folds: age + sex (disease tasks), data source one-hot + age (b4_sex)."""
import sys, json
from pathlib import Path
import numpy as np, torch
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from joblib import Parallel, delayed
T = Path(__file__).resolve().parents[1]; TASK = sys.argv[1]
import os
MODELS = os.environ.get('EXT_MODEL_LIST', 'V0,P1,A1,A2,A3,B1,B2,B3,C1,C2,C3').split(',')
SUFFIX = os.environ.get('EXT_SUFFIX', '')
CS = [.001, .01, .1, 1.]
model = lambda c: LogisticRegression(C=c, penalty='l2', solver='lbfgs', max_iter=3000, random_state=20260911)


def fage(a):
    try: return float(str(a).replace('+', '').split('-')[0])
    except ValueError: return np.nan


def load(SET):
    idx = json.load(open(T / 'features' / f'{SET}_index.json'))
    F = {m: torch.load(T / 'features' / f'{SET}_{m}.pt', weights_only=False)['per_sequence'].numpy() for m in MODELS}
    return idx, F


def splits(y):
    out = []
    for rep in range(10):
        seed = 20260911 + rep
        for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(y, y), 1):
            inner = [(a, b) for a, b in StratifiedKFold(3, shuffle=True, random_state=seed * 100 + fold).split(tr, y[tr])]
            out.append((rep + 1, fold, tr, te, inner))
    return out


def tf(a, b, d):
    s = StandardScaler().fit(a); a, b = s.transform(a), s.transform(b)
    if d: p = PCA(d, svd_solver='full', random_state=20260911).fit(a); a, b = p.transform(a), p.transform(b)
    return a, b


def fold(x, y, sp, d):
    rep, fo, tr, te, inner = sp; sc = {}
    for c in CS:
        v = []
        for a, b in inner:
            aa, bb = tf(x[tr[a]], x[tr[b]], d); v.append(balanced_accuracy_score(y[tr[b]], model(c).fit(aa, y[tr[a]]).predict(bb)))
        sc[c] = np.mean(v)
    c = max(sc, key=lambda k: (sc[k], -k)); aa, bb = tf(x[tr], x[te], d); pr = model(c).fit(aa, y[tr]).predict_proba(bb)
    return rep, float(balanced_accuracy_score(y[te], pr.argmax(1))), float(roc_auc_score(y[te], pr[:, 1]))


def run(x, y, d, S):
    recs = Parallel(n_jobs=24)(delayed(fold)(x, y, sp, d) for sp in S)
    rep = {}
    for r, ba, au in recs: rep.setdefault(r, []).append(ba)
    rm = [100 * np.mean(rep[k]) for k in sorted(rep)]
    return dict(mean=round(float(np.mean([r[1] for r in recs]) * 100), 2), sd=round(float(np.std(rm, ddof=1)), 2),
                auroc=round(float(np.mean([r[2] for r in recs])), 4), repeats=[round(v, 2) for v in rm])


def disease(SET, pick, label, matched=False):
    idx, F = load(SET)
    keep = [i for i, r in enumerate(idx) if pick(r)]
    if matched:   # nearest-age pairs, greedy, |diff| <= 3 years
        pos = sorted([i for i in keep if label(idx[i])], key=lambda i: fage(idx[i]['age'])); neg = [i for i in keep if not label(idx[i])]; used = set(); kept = []
        for i in pos:
            cand = [j for j in neg if j not in used and abs(fage(idx[j]['age']) - fage(idx[i]['age'])) <= 3]
            if cand:
                j = min(cand, key=lambda j: abs(fage(idx[j]['age']) - fage(idx[i]['age']))); used.add(j); kept += [i, j]
        keep = sorted(kept)
    y = np.array([int(label(idx[i])) for i in keep]); S = splits(y)
    age = np.array([fage(idx[i]['age']) for i in keep]); sex = np.array([idx[i]['sex'] == 'M' for i in keep], float)
    meta = dict(n=len(keep), positives=int(y.sum()), negatives=int(len(y) - y.sum()),
                age_pos=[round(float(np.nanmean(age[y == 1])), 1), round(float(np.nanstd(age[y == 1])), 1)],
                age_neg=[round(float(np.nanmean(age[y == 0])), 1), round(float(np.nanstd(age[y == 0])), 1)],
                female_pos=round(float(1 - sex[y == 1].mean()), 2), female_neg=round(float(1 - sex[y == 0].mean()), 2))
    res = {}
    for m in MODELS:
        x = np.nanmean(F[m][keep], axis=1)
        for ro, d in (('full768', None), ('pca8', 8)):
            res[f'{m}|{ro}'] = run(x, y, d, S); print(TASK, m, ro, res[f'{m}|{ro}']['mean'], '±', res[f'{m}|{ro}']['sd'], flush=True)
    base = np.c_[np.nan_to_num(age, nan=np.nanmean(age)), sex]
    res['baseline_age_sex'] = run(base, y, None, S); print(TASK, 'age+sex baseline', res['baseline_age_sex']['mean'], flush=True)
    return dict(task=TASK, meta=meta, results=res)


def b4_sex():
    idx, F = load('b4')
    keep = [i for i, r in enumerate(idx) if r['sex'] in ('F', 'M')]; y = np.array([idx[i]['sex'] == 'M' for i in keep], int); S = splits(y)
    srcs = sorted({idx[i]['source'] for i in keep}); age = np.array([fage(idx[i]['age']) for i in keep])
    base = np.c_[np.array([[idx[i]['source'] == s for s in srcs] for i in keep], float), np.nan_to_num(age, nan=np.nanmean(age))]
    res = {}
    for m in MODELS:
        x = np.nanmean(F[m][keep], axis=1)
        for ro, d in (('full768', None), ('pca8', 8)):
            res[f'{m}|{ro}'] = run(x, y, d, S); print(TASK, m, ro, res[f'{m}|{ro}']['mean'], flush=True)
    res['baseline_source_age'] = run(base, y, None, S); print('source+age baseline', res['baseline_source_age']['mean'], flush=True)
    return dict(task=TASK, meta=dict(n=len(keep), male=int(y.sum()), female=int(len(y) - y.sum()), sources=len(srcs)), results=res)


def b4_missing():
    idx, F = load('b4')
    keep = [i for i, r in enumerate(idx) if len(r['modalities']) >= 2 and r['sex'] in ('F', 'M')]
    y = np.array([idx[i]['sex'] == 'M' for i in keep], int); res = {}
    l2 = lambda a: a / np.linalg.norm(a, axis=1, keepdims=True)
    for m in MODELS:
        t1 = F[m][keep, 0]; full = np.nanmean(F[m][keep], axis=1)
        S_ = l2(t1) @ l2(full).T; same = np.diag(S_); n = len(keep)
        diff = (S_.sum() - same.sum()) / (n * n - n)
        reid = float(np.mean(S_.argmax(1) == np.arange(n)))
        ratio = float(np.mean(1 - same) / (1 - diff))
        flips, ba_full, ba_t1 = [], [], []
        for rep in range(10):
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=20260911 + rep).split(full, y):
                s = StandardScaler().fit(full[tr]); clf = model(.1).fit(s.transform(full[tr]), y[tr])
                pf, pt = clf.predict(s.transform(full[te])), clf.predict(s.transform(t1[te]))
                flips.append(np.mean(pf != pt)); ba_full.append(balanced_accuracy_score(y[te], pf)); ba_t1.append(balanced_accuracy_score(y[te], pt))
        res[m] = dict(reid_top1=round(reid, 4), same_cos=round(float(same.mean()), 4), other_cos=round(float(diff), 4), stability_ratio=round(ratio, 4),
                      sex_flip_rate=round(float(np.mean(flips)), 4), sex_ba_full=round(100 * float(np.mean(ba_full)), 2), sex_ba_t1_only=round(100 * float(np.mean(ba_t1)), 2))
        print(TASK, m, res[m], flush=True)
    return dict(task=TASK, meta=dict(n=len(keep), modalities={k: sum('+'.join(idx[i]['modalities']) == k for i in keep) for k in {'+'.join(idx[i]['modalities']) for i in keep}}), results=res)


BL = lambda r: r['source'] == 'PT010_BrainLat'
TASKS = {
    'brainlat': lambda: disease('b4', lambda r: BL(r) and r['diagnosis'] in ('AD', 'FTD', 'CN'), lambda r: r['diagnosis'] != 'CN'),
    'brainlat_am': lambda: disease('b4', lambda r: BL(r) and r['diagnosis'] in ('AD', 'FTD', 'CN'), lambda r: r['diagnosis'] != 'CN', matched=True),
    'brainlat_ftd': lambda: disease('b4', lambda r: BL(r) and r['diagnosis'] in ('FTD', 'CN'), lambda r: r['diagnosis'] == 'FTD'),
    'oasis2': lambda: disease('ood', lambda r: r['source'] == 'PT029_OASIS2', lambda r: r['diagnosis'] == 'Demented'),
    'taowu': lambda: disease('ood', lambda r: r['source'] == 'PT032_Tao_Wu', lambda r: r['diagnosis'] == 'PD'),
    'b4_sex': b4_sex, 'b4_missing': b4_missing}
out = TASKS[TASK]()
(T / 'results' / f'{TASK}{SUFFIX}.json').write_text(json.dumps(out, indent=1)); print('SAVED', TASK, flush=True)
