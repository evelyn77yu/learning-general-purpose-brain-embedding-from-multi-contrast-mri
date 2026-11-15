"""[v6 copy of thesis_v5_20261109/code/token_anatomy.py. Changes: D1-D3 (hybrid objective on S4/S6/S8) appended to MODELS
(after the v5 models, so the v5 models keep identical random draws); v5 token features and FAST labels are read from the v5
private folder, new D token features are written to this experiment's private folder; output results/token_anatomy_d.json.]
v5 supplementary analysis 3: how contrast and anatomy are organised at the token level (project card aim b).
80 held-out B4 participants with T1w+T2w (40 HCP, 40 IXI; seed 0). Each contrast is encoded separately exactly as in
the extended-task extraction (FP16 inference, no training) and the 1,024 token embeddings are kept (token t = h*128 + w*16 + f
for the 8 x 8 x 16 grid of 32 x 32 x 4 patches). Token labels: brain fraction; position (left/right, anterior/middle/
posterior, inferior/middle/superior thirds of the grid); dominant tissue from FSL FAST (CSF/GM/WM) on the T1w cache.
Analyses on brain tokens (brain fraction >= 0.5): grouped-by-participant linear probes for contrast, position and tissue,
within-contrast and cross-contrast (train T1w -> test T2w); cosine similarity of same-position/different-contrast versus
same-contrast/different-position token pairs. Token features and segmentations stay in private/; outputs are aggregates.
Usage: token_anatomy.py fast | extract <gpu> | analyse"""
import sys, os, json, subprocess, random
from pathlib import Path
import numpy as np, torch
X = Path('${EXPERIMENTS}'); W = Path(__file__).resolve().parents[1]; T = X / 'extended_tasks_20261106'
PRIV = X / 'thesis_v5_20261109/private/token_anatomy'; PNEW = W / 'private/token_anatomy'; PNEW.mkdir(parents=True, exist_ok=True)
H = X / 'hybrid_scaling_20261110/runs'
def tokpath(m): return (PNEW if m.startswith('D') else PRIV) / f'tokens_{m}.pt'
idx = json.load(open(T / 'features/b4_index.json'))
pool = [r for r in idx if r['modalities'] == ['T1w', 'T2w']]
rng = random.Random(0)
CASES = sorted(rng.sample([r for r in pool if r['source'].startswith('PT020')], 40) + rng.sample([r for r in pool if r['source'].startswith('PT021')], 40), key=lambda r: r['id'])
R = X / 'epoch10_20261105/runs'
MODELS = {'V0': None, 'A1': X / 'S2_fp32_methods_20261104/runs/control/vision_encoder.pt', 'A2': R / 'lr5mm_2k/vision_encoder.pt', 'A3': R / 'mae_2k/vision_encoder.pt',
          'B3': R / 'case_8k/vision_encoder.pt', 'C3': R / 'lr5mm_8k/vision_encoder.pt',   # display numbering
          'D1': H / 'mae_4k/vision_encoder.pt', 'D2': H / 'mae_6k/vision_encoder.pt', 'D3': H / 'mae_8k/vision_encoder.pt'}
def img(r): return torch.load(T / 'cache/b4' / f"{r['id']}.pt")

def fast_one(r):
    import nibabel as nib
    d = PRIV / 'fast' / r['id']; d.mkdir(parents=True, exist_ok=True)
    if (d / 't1_pveseg.nii.gz').exists(): return
    a = img(r)['T1w'].float().numpy(); nib.save(nib.Nifti1Image(a, np.diag([0.94, 0.94, 2.5, 1])), str(d / 't1.nii.gz'))
    subprocess.run(['fast', '-t', '1', '-n', '3', '-o', str(d / 't1'), str(d / 't1.nii.gz')], check=True, env=dict(os.environ, FSLOUTPUTTYPE='NIFTI_GZ'))

def patches(a):   # (256,256,64) -> (1024, 32*32*4) in token order h, w, f
    return a.reshape(8, 32, 8, 32, 16, 4).transpose(0, 2, 4, 1, 3, 5).reshape(1024, -1)

def labels():
    import nibabel as nib
    out = []
    for r in CASES:
        t1 = img(r)['T1w'].float().numpy(); seg = nib.load(str(PRIV / 'fast' / r['id'] / 't1_pveseg.nii.gz')).get_fdata()
        bf = (patches(t1) > 0).mean(1); s = patches(seg)
        frac = np.stack([(s == k).mean(1) for k in (1, 2, 3)], 1)   # FAST pveseg: 1 CSF, 2 GM, 3 WM
        out.append(dict(brain=bf, tissue=frac.argmax(1), tissue_frac=frac))
    t = np.arange(1024); h, w, f = t // 128, (t // 16) % 8, t % 16
    return out, dict(lr=(h >= 4).astype(int), ap=np.digitize(w, [3, 6]), si=np.digitize(f, [6, 11]))

if sys.argv[1] == 'fast':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(16) as ex: list(ex.map(fast_one, CASES))
    print('FAST done', len(CASES))
elif sys.argv[1] == 'extract':
    sys.path.insert(0, str(X / 'epoch10_20261105/code'))
    from legacy_visual import build_vision_encoder, CHECKPOINT
    for m, w in MODELS.items():
        dest = tokpath(m)
        if dest.exists(): continue
        v = build_vision_encoder(CHECKPOINT)
        if w is not None: v.load_state_dict(torch.load(w, map_location='cpu', weights_only=True))
        v = v.cuda().half().eval(); tok = torch.zeros(len(CASES), 2, 1024, 768, dtype=torch.float16)
        with torch.inference_mode():
            for i, r in enumerate(CASES):
                im = img(r); x = torch.stack([im[c].unsqueeze(0).repeat(3, 1, 1, 1) for c in ('T1w', 'T2w')]).cuda()
                tok[i] = v(x)[0].cpu()
        torch.save(tok, dest); print(m, 'tokens', tuple(tok.shape), flush=True); del v; torch.cuda.empty_cache()
elif sys.argv[1] == 'analyse':
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.metrics import balanced_accuracy_score
    lab, pos = labels(); rs = np.random.RandomState(0)
    sel = []   # (case, token) pairs: brain tokens, up to 150 per case
    for i, L in enumerate(lab):
        ok = np.where(L['brain'] >= .5)[0]; sel += [(i, t) for t in rs.choice(ok, min(150, len(ok)), replace=False)]
    sel = np.array(sel); ci, ti = sel[:, 0], sel[:, 1]
    Y = dict(lr=pos['lr'][ti], ap=pos['ap'][ti], si=pos['si'][ti], tissue=np.array([lab[c]['tissue'][t] for c, t in sel]))
    def probe(Ztr, ytr, gtr, Zte=None, yte=None, gte=None):
        bas = []
        for tr, te in GroupKFold(5).split(Ztr, ytr, gtr):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=3000)).fit(Ztr[tr], ytr[tr])
            if Zte is None: bas.append(balanced_accuracy_score(ytr[te], clf.predict(Ztr[te])))
            else:
                held = np.isin(gte, np.unique(gtr[te])); bas.append(balanced_accuracy_score(yte[held], clf.predict(Zte[held])))
        return round(float(np.mean(bas)), 4)
    res = dict(note=__doc__.split('\n')[0], n_participants=len(CASES), sources=dict(HCP=40, IXI=40), n_tokens_per_contrast=int(len(sel)),
               tissue_counts={k: int((Y['tissue'] == j).sum()) for j, k in enumerate(['CSF', 'GM', 'WM'])}, models={})
    for m in MODELS:
        tok = torch.load(tokpath(m)).float().numpy()
        Z1, Z2 = tok[ci, 0, ti], tok[ci, 1, ti]
        r = {}
        Zc = np.r_[Z1, Z2]; yc = np.r_[np.zeros(len(sel)), np.ones(len(sel))].astype(int); gc = np.r_[ci, ci]
        r['contrast_T1_vs_T2'] = probe(Zc, yc, gc)
        for k in ('si', 'ap', 'lr', 'tissue'):
            r[f'{k}_within_T1'] = probe(Z1, Y[k], ci); r[f'{k}_T1_to_T2'] = probe(Z1, Y[k], ci, Z2, Y[k], ci)
        n1 = Z1 / np.linalg.norm(Z1, axis=1, keepdims=True); n2 = Z2 / np.linalg.norm(Z2, axis=1, keepdims=True)
        same_pos_diff_con = float(np.mean(np.sum(n1 * n2, 1)))
        perm = np.concatenate([rs.permutation(np.where(ci == c)[0]) for c in np.unique(ci)]); order = np.concatenate([np.where(ci == c)[0] for c in np.unique(ci)])
        same_con_diff_pos = float(np.mean(np.sum(n1[order] * n1[perm], 1)))
        r['cos_same_position_diff_contrast'] = round(same_pos_diff_con, 4); r['cos_same_contrast_diff_position'] = round(same_con_diff_pos, 4)
        res['models'][m] = r; print(m, r, flush=True)
    res['chance'] = dict(contrast=.5, si=1 / 3, ap=1 / 3, lr=.5, tissue=1 / 3)
    json.dump(res, open(W / 'results/token_anatomy_d.json', 'w'), indent=1)
