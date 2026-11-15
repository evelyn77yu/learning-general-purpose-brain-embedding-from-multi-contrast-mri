"""v10 figure views (CPU only, read-only on archived features). Outputs stay on the server (per-subject coordinates).
1. Nigerian Clinical 3-class: out-of-fold predictions with the archived 10x5 nested-CV protocol (eval_tasks.py), pooled
   over repeats -> row-normalised confusion for V0 and 5 mm 2k (three seeds pooled).
2. Tao Wu: case embeddings (T1) of V0 and hybrid 2k seed 1 -> standardise -> PCA(2).
3. Mean shift: hybrid 2k seed 1, 349 held-out people with T1+T2; raw vs per-contrast centred (499-case means) -> PCA(2)."""
import json, sys
from pathlib import Path
import numpy as np, torch
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from joblib import Parallel, delayed
sys.path.insert(0, '${DATA}/thesis_v6_analyses_20261110/code')
from models import X, B4KEY, VAL499, PT002
OUT = Path(__file__).resolve().parent
CS = [.001, .01, .1, 1.]
model = lambda c: LogisticRegression(C=c, penalty='l2', solver='lbfgs', max_iter=2000, random_state=20260911)
rows = json.loads((X/'S4_training_20261027/features/index.json').read_text())
labels = ['Control', 'Dementia', 'Parkinson']; y = np.array([labels.index(r['group']) for r in rows])
splits = json.loads((X/'S2_downstream_20261103/splits/folds.json').read_text())
def tf(a, b):
    s = StandardScaler().fit(a); return s.transform(a), s.transform(b)
def fold(x, sp):
    tr, te = np.array(sp['train']), np.array(sp['test']); sc = {}
    for c in CS:
        sc[c] = np.mean([balanced_accuracy_score(y[tr[b]], model(c).fit(tf(x[tr[a]], x[tr[b]])[0], y[tr[a]]).predict(tf(x[tr[a]], x[tr[b]])[1])) for a, b in sp['inner']])
    c = max(sc, key=lambda k: (sc[k], -k)); aa, bb = tf(x[tr], x[te])
    return te.tolist(), model(c).fit(aa, y[tr]).predict(bb).tolist()
res = {}
for name, keys in {'V0': ['V0'], 'A2': ['A2_s1', 'A2_s2', 'A2_s3'], 'A3': ['A3_s1', 'A3_s2', 'A3_s3'], 'A1': ['A1_s1', 'A1_s2', 'A1_s3']}.items():
    cm = np.zeros((3, 3)); bas = []
    for k in keys:
        x = torch.load(PT002[k], weights_only=True).numpy().mean(1)
        recs = Parallel(n_jobs=16)(delayed(fold)(x, sp) for sp in splits)
        yt = np.concatenate([y[t] for t, _ in recs]); yp = np.concatenate([p for _, p in recs])
        cm += confusion_matrix(yt, yp, labels=[0, 1, 2]); bas.append(balanced_accuracy_score(yt, yp))
    res[name] = dict(confusion=cm.tolist(), row_norm=(cm / cm.sum(1, keepdims=True)).tolist(), pooled_BA=float(np.mean(bas)), labels=labels)
    print(name, np.round(cm / cm.sum(1, keepdims=True), 2).tolist(), round(100 * np.mean(bas), 1), flush=True)
json.dump(res, open(OUT/'nigerian_confusion.json', 'w'), indent=1)
# Tao Wu PCA
oi = json.loads((X/'extended_tasks_20261106/features/ood_index.json').read_text()); keep = [i for i, r in enumerate(oi) if r['source'] == 'PT032_Tao_Wu']
dx = [oi[i]['diagnosis'] for i in keep]; tw = {}
for name, k in (('V0', 'V0'), ('A3', B4KEY['A3_s1'])):
    f = torch.load(X/f'extended_tasks_20261106/features/ood_{k}.pt', weights_only=False)['per_sequence'].numpy()[keep]
    z = np.nanmean(f, 1); p = PCA(2, random_state=0).fit(StandardScaler().fit_transform(z))
    tw[name] = dict(xy=p.transform(StandardScaler().fit_transform(z)).tolist(), evr=p.explained_variance_ratio_.tolist())
tw['diagnosis'] = dx; json.dump(tw, open(OUT/'taowu_pca.json', 'w'))
print('taowu', {d: dx.count(d) for d in set(dx)})
# mean shift
bi = json.loads((X/'extended_tasks_20261106/features/b4_index.json').read_text()); keep = [i for i, r in enumerate(bi) if 'T1w' in r['modalities'] and 'T2w' in r['modalities']]
f = torch.load(X/f'extended_tasks_20261106/features/b4_{B4KEY["A3_s1"]}.pt', weights_only=False)['per_sequence'].numpy()[keep]
v = torch.load(VAL499['A3_s1'], weights_only=False)['per_sequence'].numpy(); mu = np.nanmean(v, 0)
t1, t2 = f[:, 0], f[:, 1]; ms = {}
for name, (a, b) in {'raw': (t1, t2), 'centred': (t1 - mu[0], t2 - mu[1])}.items():
    p = PCA(2, random_state=0).fit(np.r_[a, b]); ms[name] = dict(t1=p.transform(a).tolist(), t2=p.transform(b).tolist(), evr=p.explained_variance_ratio_.tolist())
ms['n'] = len(keep); json.dump(ms, open(OUT/'meanshift_pca.json', 'w')); print('meanshift n', len(keep))
