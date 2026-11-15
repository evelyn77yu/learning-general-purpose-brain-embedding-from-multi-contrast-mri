"""v6.1 section 6: formal re-run of the three structure pilots (CPU only, read-only on existing features and masks).
Used only in the Chapter 4 structure paragraph, never as main-line evidence.

Cohorts (B4, never used in adaptation or validation): every case with T1w + T2w (n = 349) and every case with
T1w + FLAIR (n = 165). Retrieval query = a person's T1 embedding; gallery = the target-contrast embeddings of every
person in the cohort; cosine similarity; top-1 accuracy (chance 1 / n).

(1) Shared-mask confound. B4 preprocessing stores ONE brain mask per case (brain/mask.nii.gz, from the T1 image) and
    applies it to every contrast, so mask agreement across contrasts is 1 by construction. Seven mask-geometry numbers
    per case (volume in ml; centroid x, y, z in mm; bounding-box extent x, y, z in mm) are computed from that mask.
    Geometry-only retrieval (standardised Euclidean distance) therefore identifies the same person from the mask alone.
(2) Geometry-matched retrieval. For every query, the candidate set is the true match plus the 9 other people whose
    T1-mask geometry is nearest (chance 10%). Embedding top-1 in this set is reported for raw embeddings and for
    per-contrast-centred embeddings.
(3) Centring controls. raw; global-centred (subtract the mean over all available contrasts of the 499-case validation
    set); per-contrast-centred (subtract the per-contrast mean of the 499-case validation set). Means are estimated
    label-free on data disjoint from B4.
Uncertainty: 95% percentile intervals from 2,000 bootstrap resamples of queries (same draws for every model).
Outputs: results/structure_controls.json (aggregates only).
"""
import json, sys, hashlib
from pathlib import Path
import numpy as np, torch, nibabel as nib
from joblib import Parallel, delayed
sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import X, B4KEY, VAL499, METHODS

W = Path(__file__).resolve().parents[1]; CH = {'T2': 1, 'FLAIR': 2}; NB = 2000


def geom(qc_path):
    m = nib.load(str(Path(qc_path).parent.parent / 'brain' / 'mask.nii.gz')); a = np.asarray(m.dataobj) > 0
    ijk = np.argwhere(a); xyz = nib.affines.apply_affine(m.affine, ijk)
    vox = abs(np.linalg.det(m.affine[:3, :3]))
    return np.r_[a.sum() * vox / 1000., xyz.mean(0), xyz.max(0) - xyz.min(0)]


def l2(a): return a / np.linalg.norm(a, axis=1, keepdims=True)


def main():
    idx = json.loads((X/'extended_tasks_20261106/features/b4_index.json').read_text())
    feats = {m: torch.load(X/f'extended_tasks_20261106/features/b4_{k}.pt', weights_only=False)['per_sequence'].numpy() for m, k in B4KEY.items()}
    vals = {m: torch.load(p, weights_only=False)['per_sequence'].numpy() for m, p in VAL499.items()}
    out = dict(protocol=__doc__, code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), cohorts={})
    rng = np.random.default_rng(20261112)
    for tgt, ch in CH.items():
        keep = [i for i, r in enumerate(idx) if 'T1w' in r['modalities'] and {'T2': 'T2w', 'FLAIR': 'FLAIR'}[tgt] in r['modalities']]
        n = len(keep); G = np.array(Parallel(n_jobs=32)(delayed(geom)(idx[i]['qc']) for i in keep))
        Z = (G - G.mean(0)) / G.std(0)
        D = ((Z[:, None] - Z[None]) ** 2).sum(-1)
        geo_top1 = float(np.mean(D.argmin(1) == np.arange(n)))   # query T1-mask geometry vs gallery mask geometry (same mask)
        Dn = D.copy(); np.fill_diagonal(Dn, np.inf); nn9 = np.argsort(Dn, 1)[:, :9]
        cand = np.c_[np.arange(n), nn9]                           # true match first
        B = [rng.integers(0, n, n) for _ in range(NB)]
        res = {}
        for m in feats:
            f = feats[m][keep]; v = vals[m]
            mu_c = np.nanmean(v, 0); mu_g = np.nanmean(v.reshape(-1, 768), 0)
            variants = {'raw': (f[:, 0], f[:, ch]), 'global_centred': (f[:, 0] - mu_g, f[:, ch] - mu_g),
                        'per_contrast_centred': (f[:, 0] - mu_c[0], f[:, ch] - mu_c[ch])}
            res[m] = {}
            for name, (q, g) in variants.items():
                S = l2(q) @ l2(g).T
                hit_all = (S.argmax(1) == np.arange(n)).astype(float)
                sc = np.take_along_axis(S, cand, 1); hit_geo = (sc.argmax(1) == 0).astype(float)
                ci = lambda h: [round(100 * float(np.percentile([h[b].mean() for b in B], q_)), 1) for q_ in (2.5, 97.5)]
                res[m][name] = dict(top1_all=round(100 * hit_all.mean(), 1), top1_all_ci95=ci(hit_all),
                                    top1_geometry_matched=round(100 * hit_geo.mean(), 1), top1_geometry_matched_ci95=ci(hit_geo))
            print(tgt, m, {k: (v['top1_all'], v['top1_geometry_matched']) for k, v in res[m].items()}, flush=True)
        per_method = {k: {name: dict(top1_all=round(float(np.mean([res[m][name]['top1_all'] for m in ms])), 1),
                                     top1_geometry_matched=round(float(np.mean([res[m][name]['top1_geometry_matched'] for m in ms])), 1))
                          for name in ('raw', 'global_centred', 'per_contrast_centred')} for k, ms in METHODS.items()}
        out['cohorts'][tgt] = dict(n=n, chance_all=round(100 / n, 2), chance_geometry_matched=10.0,
                                   masks='one mask per case, applied to every contrast (agreement 1 by construction)',
                                   geometry_only_top1=round(100 * geo_top1, 1),
                                   geometry_summary=dict(zip(['volume_ml', 'cx', 'cy', 'cz', 'ex', 'ey', 'ez'], [round(float(x), 1) for x in G.mean(0)])),
                                   per_model=res, per_method=per_method)
    (W/'results'/'structure_controls.json').write_text(json.dumps(out, indent=1, ensure_ascii=False)); print('SAVED', flush=True)


if __name__ == '__main__':
    main()
