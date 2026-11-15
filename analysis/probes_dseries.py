"""Attribute and contrast-identity probes for the hybrid scaling models D1-D3 (first seed), identical protocol to
revision_evidence_20261107/code/b1_probe.py (corrected: scaler in fold) and thesis_v5 contrast_id.py. CPU only."""
import json
from pathlib import Path
import numpy as np, pandas as pd, torch
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import balanced_accuracy_score
X = Path('/path/to/FOMO300K/experiments'); FD = X / 'hybrid_scaling_20261110/features_val499'
NAMES = {'D1': 'D1_mae_4k', 'D2': 'D2_mae_6k', 'D3': 'D3_mae_8k'}
rows = json.load(open(X / 'S8_training_20261102/manifests/validation.json')); p = pd.read_csv('/path/to/FOMO300K/participants.tsv', sep='\t', low_memory=False)
age, sex = [], []
for r in rows:
    q = p[(p.dataset == r['source'].split('/')[0]) & (p.participant_id == r['subject'])]
    if len(q) == 0: q = p[(p.dataset == r['source']) & (p.participant_id == r['subject'])]
    a = pd.to_numeric(q.iloc[0]['age'], errors='coerce') if len(q) else np.nan; s = q.iloc[0]['sex'] if len(q) else np.nan
    age.append(a); sex.append(s if s in ('F', 'M') else None)
age = np.array(age, float)
LAB = {'age_group': np.array([None if np.isnan(a) else ('18-29' if a < 30 else '30-49' if a < 50 else '50-69' if a < 70 else '70+') for a in age], object),
       'sex': np.array(sex, object), 'n_sequences': np.array([str(len(r['modalities'])) for r in rows], object), 'source': np.array([r['source'] for r in rows], object)}
def prep(z, y):
    m = np.array([v is not None for v in y]); z, y = z[m], y[m]
    vc = pd.Series(y).value_counts()
    if vc.min() < 5: keep = pd.Series(y).map(vc).values >= 5; z, y = z[keep], y[keep]
    return z, y
out = {}
for mid, fn in NAMES.items():
    per = torch.load(FD / f'{fn}.pt', weights_only=False)['per_sequence'].numpy(); z = np.nanmean(per, axis=1); res = {}
    for lab, y0 in LAB.items():
        zz, y = prep(z, y0)
        res[lab] = round(balanced_accuracy_score(y, cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=3000)), zz, y, cv=StratifiedKFold(5, shuffle=True, random_state=0))), 4)
    Z, yc, g = [], [], []
    for i in range(per.shape[0]):
        for c in range(3):
            if not np.isnan(per[i, c]).any(): Z.append(per[i, c]); yc.append(c); g.append(i)
    Z, yc, g = np.array(Z), np.array(yc), np.array(g)
    pr = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=5000)), Z, yc, groups=g, cv=StratifiedGroupKFold(5, shuffle=True, random_state=0))
    res['contrast_id'] = round(balanced_accuracy_score(yc, pr), 4); out[mid] = res; print(mid, res, flush=True)
json.dump(dict(models=out, protocol=__doc__), open(Path(__file__).with_name('probes_dseries.json'), 'w'), indent=1)
