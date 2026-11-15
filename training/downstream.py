"""PT002 downstream for one arm: extraction (FP16 = formal protocol, and FP32 as check) + nested CV.

Extraction identical to S2_downstream_20261103/code/extract.py (same manifest, load_volume, per-modality token
means, no projection head). Evaluation identical to S2_downstream_20261103/code/evaluate.py (same folds file,
main = PCA{None,4,8,12,16} x C{.001,.01,.1,1} inner-selected, pca8 = fixed 8 dims). PT002 labels never used
for checkpoint or protocol selection.
"""
import os, sys, csv, json, time, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
E = Path(__file__).resolve().parents[1]
DS = Path('${EXPERIMENTS}/S2_downstream_20261103')


def extract(arm, pace):
    import torch
    from io_utils import atomic
    from legacy_visual import build_vision_encoder, CHECKPOINT, load_volume
    rows = list(csv.DictReader(open(DS / 'manifests/pt002_selected_triples.csv'))); assert len(rows) == 59
    (E / 'features').mkdir(exist_ok=True)
    atomic(E / 'features/index.json', [{k: r[k] for k in ['subject_id', 'session_id', 'group']} for r in rows])
    torch.set_num_threads(4)
    state = torch.load(E / 'runs' / arm / 'vision_encoder.pt', map_location='cpu', weights_only=True)
    for prec, dtype in (('fp16', torch.float16), ('fp32', torch.float32)):
        dest = E / 'features' / f'{arm}_{prec}.pt'
        if dest.exists(): continue
        v = build_vision_encoder(CHECKPOINT); v.load_state_dict(state); v = v.cuda().to(dtype).eval()
        outs = []
        with torch.inference_mode():
            for r in rows:
                t = time.monotonic()
                x = torch.stack([load_volume(r[k]) for k in ['t1_path', 't2_path', 'flair_path']]).cuda().to(dtype)
                outs.append(v(x)[0].float().mean(1).cpu()); torch.cuda.synchronize(); time.sleep(pace * (time.monotonic() - t))
        f = torch.stack(outs); assert f.shape == (59, 3, 768) and torch.isfinite(f).all()
        torch.save(f, dest.with_suffix('.partial')); dest.with_suffix('.partial').replace(dest)
        del v; torch.cuda.empty_cache()


def evaluate(tag):
    import numpy as np, torch
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score, confusion_matrix, f1_score
    rows = json.loads((E / 'features/index.json').read_text())
    assert rows == json.loads((DS / 'features/index.json').read_text())
    labels = ['Control', 'Dementia', 'Parkinson']; y = np.array([labels.index(r['group']) for r in rows]); splits = []
    for rep in range(10):
        seed = 20260911 + rep
        for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(y, y), 1):
            inner = [[a.tolist(), b.tolist()] for a, b in StratifiedKFold(3, shuffle=True, random_state=seed * 100 + fold).split(tr, y[tr])]
            splits.append(dict(repeat=rep + 1, fold=fold, train=tr.tolist(), test=te.tolist(), inner=inner))
    assert json.loads((DS / 'splits/folds.json').read_text()) == splits, 'fold drift'

    def transform(a, b, d):
        s = StandardScaler().fit(a); a = s.transform(a); b = s.transform(b)
        if d:
            p = PCA(d, svd_solver='full', random_state=20260911).fit(a); a = p.transform(a); b = p.transform(b)
        return a, b
    model = lambda c: LogisticRegression(C=c, penalty='l2', solver='lbfgs', max_iter=1000, random_state=20260911)

    def metrics(yy, pr):
        pred = pr.argmax(1)
        return dict(macro_f1=float(f1_score(yy, pred, average='macro')), accuracy=float(accuracy_score(yy, pred)),
                    balanced_accuracy=float(balanced_accuracy_score(yy, pred)), auroc=float(roc_auc_score(yy, pr, multi_class='ovr', average='macro')),
                    confusion=confusion_matrix(yy, pred, labels=[0, 1, 2]).tolist())
    x = torch.load(E / 'features' / f'{tag}.pt', weights_only=True).numpy().mean(1)
    res = {}
    for mode, dims in [('main', [None, 4, 8, 12, 16]), ('pca8', [8])]:
        recs = []
        for s in splits:
            tr = np.array(s['train']); te = np.array(s['test']); scores = {}
            for d in dims:
                for a, b in s['inner']:
                    aa, bb = transform(x[tr[a]], x[tr[b]], d)
                    for c in [.001, .01, .1, 1.]:
                        scores.setdefault((d, c), []).append(balanced_accuracy_score(y[tr[b]], model(c).fit(aa, y[tr[a]]).predict(bb)))
            d, c = max(scores, key=lambda k: (np.mean(scores[k]), -k[1], -(k[0] or 0)))
            aa, bb = transform(x[tr], x[te], d); pr = model(c).fit(aa, y[tr]).predict_proba(bb)
            recs.append(dict(repeat=s['repeat'], fold=s['fold'], test=te.tolist(), probabilities=pr.tolist(), pca=d, C=c, **metrics(y[te], pr)))
        res[f'{tag}_{mode}'] = dict(folds=recs, summary={k: dict(mean=float(np.mean([z[k] for z in recs])), std=float(np.std([z[k] for z in recs])))
                                                         for k in ['accuracy', 'balanced_accuracy', 'auroc', 'macro_f1']})
    (E / 'results').mkdir(exist_ok=True)
    (E / 'results' / f'{tag}.json').write_text(json.dumps(res))
    print('EVAL', tag, {k: round(v['summary']['balanced_accuracy']['mean'], 4) for k, v in res.items()}, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('stage', choices=['extract', 'evaluate']); ap.add_argument('--arm', required=True)
    ap.add_argument('--pace', type=float, default=1.0); a = ap.parse_args()
    if a.stage == 'extract': extract(a.arm, a.pace)
    else:
        for prec in ('fp16', 'fp32'): evaluate(f'{a.arm}_{prec}')
