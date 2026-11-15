"""v6.1: scaling table for the three objectives (A1->B, A2->C, A3->D) with V0. Read-only aggregation of archived readouts
plus representation metrics recomputed on the 499-case validation features (same functions as
thesis_v5_20261109/code/seed_table.py: effective rank, linear CKA to V0, 5-fold probes for number of sequences and source).
2k points are seed means (3 seeds; C3 has 2 seeds); 4k-8k points are single runs. Output: results/scaling_table.json."""
import json, math, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import balanced_accuracy_score
sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import X, VAL499
W = Path(__file__).resolve().parents[1]; EV = X/'eval_full768_20261105/results'; EXT = X/'extended_tasks_20261106/results'
# model -> (PT002 file stem, key) ; '{t}' = binary / 3class
PT = {'A1_s1': ('ORIG', 'FP32_case_2k'), 'A1_s2': ('{t}_rerun_case_2k', 'rerun_case_2k'), 'A1_s3': ('{t}_seed3_case_2k_s3', 'seed3_case_2k_s3'),
      'A2_s1': ('{t}_lr5mm_2k', 'lr5mm_2k'), 'A2_s2': ('{t}_rerun_lr5mm_2k', 'rerun_lr5mm_2k'), 'A2_s3': ('{t}_seed3_lr5mm_2k_s3', 'seed3_lr5mm_2k_s3'),
      'A3_s1': ('{t}_mae_2k', 'mae_2k'), 'A3_s2': ('{t}_rerun_mae_2k', 'rerun_mae_2k'), 'A3_s3': ('{t}_seed3_mae_2k_s3', 'seed3_mae_2k_s3'),
      'B1': ('{t}_case_4k', 'case_4k'), 'B2': ('{t}_case_6k', 'case_6k'), 'B3': ('{t}_case_8k', 'case_8k'),
      'C1': ('{t}_lr5mm_4k', 'lr5mm_4k'), 'C2': ('{t}_lr5mm_6k', 'lr5mm_6k'), 'C3_s1': ('{t}_lr5mm_8k', 'lr5mm_8k'), 'C3_s2': ('{t}_rerun_lr5mm_8k', 'rerun_lr5mm_8k'),
      'D1': ('{t}_dseries_mae_4k', 'dseries_mae_4k'), 'D2': ('{t}_dseries_mae_6k', 'dseries_mae_6k'), 'D3': ('{t}_dseries_mae_8k', 'dseries_mae_8k')}
ORIG = {'binary': 'binary_existing', '3class': 'full768_vs_pca8'}
# model -> (extended-task suffix, key)
EK = {'V0': ('', 'V0'), 'A1_s1': ('', 'A1'), 'A1_s2': ('_seed_supplement', 'A1r'), 'A1_s3': ('_seed3', 'case2k_s3'),
      'A2_s1': ('', 'A3'), 'A2_s2': ('_seed_supplement_a2', 'A3r'), 'A2_s3': ('_seed3', 'lr5mm2k_s3'),
      'A3_s1': ('', 'A2'), 'A3_s2': ('_rerun', 'A2r'), 'A3_s3': ('_seed3', 'mae2k_s3'),
      'B1': ('', 'B1'), 'B2': ('', 'B2'), 'B3': ('', 'B3'), 'C1': ('', 'C1'), 'C2': ('', 'C2'), 'C3_s1': ('', 'C3'), 'C3_s2': ('_rerun', 'C3r'),
      'D1': ('_dseries', 'D1'), 'D2': ('_dseries', 'D2'), 'D3': ('_dseries', 'D3')}
POINTS = {'V0': ['V0'], 'A1': ['A1_s1', 'A1_s2', 'A1_s3'], 'B1': ['B1'], 'B2': ['B2'], 'B3': ['B3'],
          'A2': ['A2_s1', 'A2_s2', 'A2_s3'], 'C1': ['C1'], 'C2': ['C2'], 'C3': ['C3_s1', 'C3_s2'],
          'A3': ['A3_s1', 'A3_s2', 'A3_s3'], 'D1': ['D1'], 'D2': ['D2'], 'D3': ['D3']}


def pt(task, m):
    if m == 'V0':
        d = json.load(open(EV/f'{ORIG[task]}.json')); return 100 * float(np.mean([x['balanced_accuracy'] for x in d['V0|full768']['folds']]))
    f, k = PT[m]; f = ORIG[task] if f == 'ORIG' else f.format(t=task)
    d = json.load(open(EV/f'{f}.json')); return 100 * float(np.mean([x['balanced_accuracy'] for x in d[f'{k}|full768']['folds']]))


def ext(task, m):
    suf, k = EK[m]; p = EXT/f'{task}{suf}.json'
    if not p.exists(): return None
    r = json.load(open(p))['results']
    if task == 'b4_missing': return None if k not in r else 100 * r[k]['sex_flip_rate']
    return r.get(f'{k}|full768', {}).get('mean')


rows = json.load(open(X/'S8_training_20261102/manifests/validation.json'))
LAB = {'n_sequences': np.array([str(len(r['modalities'])) for r in rows], object), 'source': np.array([r['source'] for r in rows], object)}
def probe(z, y):
    vc = pd.Series(y).value_counts(); keep = pd.Series(y).map(vc).values >= 5; z, y = z[keep], y[keep]
    pr = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=3000)), z, y, cv=StratifiedKFold(5, shuffle=True, random_state=0))
    return balanced_accuracy_score(y, pr)
def rankme(z):
    s = np.linalg.svd(z - z.mean(0), compute_uv=False); p_ = s / s.sum() + 1e-12; return float(math.exp(-(p_ * np.log(p_)).sum()))
def cka(a, b):
    a = a - a.mean(0); b = b - b.mean(0); return float(np.linalg.norm(a.T @ b) ** 2 / (np.linalg.norm(a.T @ a) * np.linalg.norm(b.T @ b)))
Z0 = np.nanmean(torch.load(VAL499['V0'], weights_only=False)['per_sequence'].numpy(), 1)
def rep(m):
    z = np.nanmean(torch.load(VAL499[m], weights_only=False)['per_sequence'].numpy(), 1)
    return dict(rank=rankme(z), cka=cka(z, Z0), nseq=probe(z, LAB['n_sequences']), source=probe(z, LAB['source']))


METRICS = ['PT002 binary', 'PT002 3-class', 'BrainLat all', 'BrainLat age-matched', 'BrainLat FTD', 'Tao Wu', 'T1-only flip rate (%)',
           'Effective rank', 'CKA to V0', 'Probe: no. of sequences', 'Probe: source']
def metrics(m):
    r = rep(m)
    return dict(zip(METRICS, [pt('binary', m), pt('3class', m), ext('brainlat', m), ext('brainlat_am', m), ext('brainlat_ftd', m), ext('taowu', m),
                              ext('b4_missing', m), r['rank'], r['cka'], r['nseq'], r['source']]))


per_model = {m: metrics(m) for ms in POINTS.values() for m in ms}
per_point = {p: {k: (None if any(per_model[m][k] is None for m in ms) else round(float(np.mean([per_model[m][k] for m in ms])), 4)) for k in METRICS} for p, ms in POINTS.items()}
out = dict(note=__doc__, points=POINTS, per_point=per_point, per_model={m: {k: (None if v is None else round(float(v), 4)) for k, v in d.items()} for m, d in per_model.items()})
(W/'results'/'scaling_table.json').write_text(json.dumps(out, indent=1))
cols = ['V0', 'A1', 'B1', 'B2', 'B3', 'A2', 'C1', 'C2', 'C3', 'A3', 'D1', 'D2', 'D3']
print('metric'.ljust(26) + ''.join(c.rjust(8) for c in cols))
for k in METRICS:
    print(k.ljust(26) + ''.join(('-' if per_point[c][k] is None else (f"{per_point[c][k]:.3f}" if per_point[c][k] < 2 else f"{per_point[c][k]:.1f}")).rjust(8) for c in cols))
