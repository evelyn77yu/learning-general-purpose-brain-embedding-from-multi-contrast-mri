"""Frozen-encoder features for the extended tasks (B4 held-out in-distribution cases; OASIS2 / Tao Wu OOD cases).
Protocol identical to PT002 downstream: legacy load_volume (min-max, trilinear 256x256x64), FP16 encoder weights,
per-sequence token mean of the vision encoder output (768-d), no projection head. Missing sequences = NaN.
Step 1 builds a per-case input cache (fp16) once; step 2 runs the 11 models. Usage: extract_ext.py b4|ood"""
import sys, json, glob, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import torch
X = Path('${EXPERIMENTS}'); T = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(X / 'epoch10_20261105/code'))
from legacy_visual import build_vision_encoder, CHECKPOINT, load_volume
ORDER = ('T1w', 'T2w', 'FLAIR')
R = X / 'epoch10_20261105/runs'; M = X / 'S2_fp32_methods_20261104/runs'
MODELS = {'V0': None, 'P1': X / 'S2_training_20261102/S2/vision_encoder.pt', 'A1': M / 'control/vision_encoder.pt', 'A2': R / 'mae_2k/vision_encoder.pt',
          'A3': R / 'lr5mm_2k/vision_encoder.pt', 'B1': R / 'case_4k/vision_encoder.pt', 'B2': R / 'case_6k/vision_encoder.pt', 'B3': R / 'case_8k/vision_encoder.pt',
          'C1': R / 'lr5mm_4k/vision_encoder.pt', 'C2': R / 'lr5mm_6k/vision_encoder.pt', 'C3': R / 'lr5mm_8k/vision_encoder.pt'}
SET = sys.argv[1]
import os
if os.environ.get('EXT_MODELS'):   # E5 reruns: name=path,name=path
    MODELS = {k: Path(v) for k, v in (x.split('=', 1) for x in os.environ['EXT_MODELS'].split(','))}
PROD = {'b4': X / 'B4_production_20261104', 'ood': T / 'ood_production'}[SET]
q = json.load(open(PROD / 'queue.json'))
rows = []
for f in sorted(glob.glob(str(PROD / 'results/*.json'))):
    r = json.load(open(f))
    if r.get('state') != 'qc_pending': continue
    c = q[r['index']]
    rows.append(dict(id=f"{SET}_{r['index']:04d}", index=r['index'], source=c['source'], participant=c['participant'], diagnosis=c.get('diagnosis_raw'),
                     age=c.get('age_raw'), sex=c.get('sex_raw'), outputs=r['outputs'], qc=r['qc']))
CACHE = T / 'cache' / SET; CACHE.mkdir(parents=True, exist_ok=True)

def build(r):
    p = CACHE / f"{r['id']}.pt"
    if not p.exists():
        torch.set_num_threads(1)
        img = {m: load_volume(r['outputs'][m])[0].half() for m in ORDER if m in r['outputs']}
        torch.save(img, p.with_suffix('.partial')); p.with_suffix('.partial').replace(p)
    return r['id']

if __name__ == '__main__':
    t0 = time.time()
    with ProcessPoolExecutor(12) as ex: list(ex.map(build, rows, chunksize=4))
    print(f'{SET}: {len(rows)} cases cached in {time.time() - t0:.0f}s', flush=True)
    (T / 'features' / f'{SET}_index.json').write_text(json.dumps([{k: v for k, v in r.items() if k != 'outputs'} | {'modalities': [m for m in ORDER if m in r['outputs']]} for r in rows], indent=1))
    torch.set_num_threads(8); N = len(rows)
    imgs = [torch.load(CACHE / f"{r['id']}.pt") for r in rows]
    for name, w in MODELS.items():
        dest = T / 'features' / f'{SET}_{name}.pt'
        if dest.exists(): continue
        t1 = time.time(); v = build_vision_encoder(CHECKPOINT)
        if w is not None: v.load_state_dict(torch.load(w, map_location='cpu', weights_only=True))
        v = v.cuda().half().eval(); per = torch.full((N, 3, 768), float('nan'))
        with torch.inference_mode():
            for i, im in enumerate(imgs):
                mods = list(im); x = torch.stack([im[m].unsqueeze(0).repeat(3, 1, 1, 1) for m in mods]).cuda()
                f = v(x)[0].float().mean(1).cpu()
                for k, m in enumerate(mods): per[i, ORDER.index(m)] = f[k]
        assert torch.isfinite(per[:, 0]).all()
        torch.save(dict(per_sequence=per, ids=[r['id'] for r in rows], order=ORDER, weights=str(w)), dest)
        print(f'{SET} {name}: {time.time() - t1:.0f}s', flush=True); del v; torch.cuda.empty_cache()
    print('EXTRACT DONE', SET, flush=True)
