"""A19 recheck: same-contrast/different-position cosine with (a) original random within-case permutation (may include
fixed points; redrawn per model) and (b) one fixed derangement shared by all models (no same-position pairs)."""
import sys, json, numpy as np, torch
sys.argv = ['token_anatomy_d.py', 'none']
src = open('${EXPERIMENTS}/thesis_v6_analyses_20261110/code/token_anatomy_d.py').read()
src = src.split("if sys.argv[1] == 'fast':")[0]
g = {'__file__': '${EXPERIMENTS}/thesis_v6_analyses_20261110/code/token_anatomy_d.py', '__name__': 'x'}
exec(src, g)
lab, pos = g['labels'](); rs = np.random.RandomState(0); sel = []
for i, L in enumerate(lab):
    ok = np.where(L['brain'] >= .5)[0]; sel += [(i, t) for t in rs.choice(ok, min(150, len(ok)), replace=False)]
sel = np.array(sel); ci, ti = sel[:, 0], sel[:, 1]
order = np.concatenate([np.where(ci == c)[0] for c in np.unique(ci)])
rd = np.random.RandomState(1); der = []
for c in np.unique(ci):
    idx = np.where(ci == c)[0]
    while True:
        p = rd.permutation(len(idx))
        if not np.any(p == np.arange(len(idx))): break
    der.append(idx[p])
der = np.concatenate(der)
out = {}
fixed = []
for m in g['MODELS']:
    tok = torch.load(g['tokpath'](m)).float().numpy(); Z1 = tok[ci, 0, ti]
    n1 = Z1 / np.linalg.norm(Z1, axis=1, keepdims=True)
    perm = np.concatenate([rs.permutation(np.where(ci == c)[0]) for c in np.unique(ci)])  # replicates archived draw only if rs state matches; reported separately
    fixed.append(float(np.mean(order == perm)))
    out[m] = dict(derangement=round(float(np.mean(np.sum(n1[order] * n1[der], 1))), 4),
                  random_perm_fixed_point_fraction=round(fixed[-1], 4))
    print(m, out[m], flush=True)
json.dump(dict(n_pairs=int(len(sel)), models=out), open('token_cos_recheck.json', 'w'), indent=1)
