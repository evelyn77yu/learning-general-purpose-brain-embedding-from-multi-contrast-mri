"""PT002 tasks x readouts: 3-class (Control / Dementia / Parkinson) and binary (Control vs Dementia+Parkinson);
full 768-d vs fixed PCA-8, both with C chosen by inner 3-fold CV.
Same 59 PT002 subjects, same 10x5 outer folds and inner folds as all previous downstream evaluations
(S2_downstream_20261103/splits/folds.json, asserted). StandardScaler and PCA fit on training folds only.
Read-only on existing features; CPU only.
"""
import json, sys
from pathlib import Path
import numpy as np, torch
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from joblib import Parallel, delayed
X = Path('${EXPERIMENTS}'); E = Path(__file__).resolve().parents[1]
FEATS = {'V0': X/'S4_training_20261027/features/V0.pt',
 'BF16_2k': X/'S2_downstream_20261103/features/S2.pt', 'BF16_4k': X/'S4_training_20261027/features/S4.pt',
 'BF16_6k': X/'S4_training_20261027/features/S6.pt', 'BF16_8k': X/'S8_downstream_20261103/features/S8.pt',
 'FP32_case_2k': X/'S2_fp32_methods_20261104/features/control_fp16.pt', 'FP32_local_2k': X/'S2_fp32_methods_20261104/features/local_fp16.pt',
 'FP32_5mm_2k': X/'S2_fp32_methods_20261104/features/lr5mm_fp16.pt', 'FP32_case_4k': X/'scale_fp32_20261104/features/S4_fp16.pt',
 'FP32_case_6k': X/'scale_fp32_20261104/features/S6_fp16.pt', 'FP32_case_8k': X/'scale_fp32_20261104/features/S8_fp16.pt'}
IDX = [X/'S4_training_20261027/features/index.json', X/'S2_downstream_20261103/features/index.json', X/'S8_downstream_20261103/features/index.json',
       X/'S2_fp32_methods_20261104/features/index.json', X/'scale_fp32_20261104/features/index.json']
rows = json.loads(IDX[0].read_text())
for p in IDX: assert json.loads(p.read_text()) == rows, p
labels = ['Control', 'Dementia', 'Parkinson']; y3 = np.array([labels.index(r['group']) for r in rows]); yb = (y3 > 0).astype(int)
import os
TASK = os.environ.get('TASK', 'binary'); y = yb if TASK == 'binary' else y3
if len(sys.argv) > 1:   # extra feature files: name=path
    FEATS = dict(a.split('=', 1) for a in sys.argv[1:])
splits = json.loads((X/'S2_downstream_20261103/splits/folds.json').read_text()); assert len(splits) == 50
CS = [.001, .01, .1, 1.]
model = lambda c: LogisticRegression(C=c, penalty='l2', solver='lbfgs', max_iter=2000, random_state=20260911)

def tf(a, b, d):
    s = StandardScaler().fit(a); a, b = s.transform(a), s.transform(b)
    if d: p = PCA(d, svd_solver='full', random_state=20260911).fit(a); a, b = p.transform(a), p.transform(b)
    return a, b

def fold(x, sp, d):
    tr, te = np.array(sp['train']), np.array(sp['test']); sc = {}
    for c in CS:
        sc[c] = np.mean([balanced_accuracy_score(y[tr[b]], model(c).fit(*[tf(x[tr[a]], x[tr[b]], d)[0]], y[tr[a]]).predict(tf(x[tr[a]], x[tr[b]], d)[1]))
                         for a, b in sp['inner']])
    c = max(sc, key=lambda k: (sc[k], -k)); aa, bb = tf(x[tr], x[te], d); pr = model(c).fit(aa, y[tr]).predict_proba(bb)
    return dict(repeat=sp['repeat'], fold=sp['fold'], C=c, balanced_accuracy=float(balanced_accuracy_score(y[te], pr.argmax(1))),
                auroc=float(roc_auc_score(y[te], pr[:, 1]) if TASK == 'binary' else roc_auc_score(y[te], pr, multi_class='ovr', average='macro')))

out = {}
for name, path in FEATS.items():
    x = torch.load(path, weights_only=True).numpy().mean(1); assert x.shape == (59, 768)
    for proto, d in (('full768', None), ('pca8', 8)):
        recs = Parallel(n_jobs=16)(delayed(fold)(x, sp, d) for sp in splits)
        rep = {}
        for r in recs: rep.setdefault(r['repeat'], []).append(r['balanced_accuracy'])
        rm = [100 * np.mean(v) for v in rep.values()]
        out[f'{name}|{proto}'] = dict(folds=recs, BA_mean=round(float(np.mean([r['balanced_accuracy'] for r in recs])) * 100, 2),
                                      BA_repeat_sd=round(float(np.std(rm, ddof=1)), 2), AUROC=round(float(np.mean([r['auroc'] for r in recs])), 4))
        print(f"{name:14s} {proto:8s} BA {out[f'{name}|{proto}']['BA_mean']:6.2f} ± {out[f'{name}|{proto}']['BA_repeat_sd']:.2f} (SD over 10 repeats)  AUROC {out[f'{name}|{proto}']['AUROC']:.3f}", flush=True)
(E / 'results' / f"{TASK}_{os.environ.get('OUTTAG', 'existing')}.json").write_text(json.dumps(out))
