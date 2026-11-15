"""Simulated 5 mm caches for the S8 training pool (C line: 5 mm 4k / 6k / 8k), meeting 2026-11-05.

Rule (generalised from the historical BraTS definition to physical millimetres, along the RAS superior axis):
  s = native slice spacing (mm, axis 2 in RAS);  if s < 5:
      gaussian_filter1d(sigma = sqrt(5^2 - s^2) / sqrt(8 ln 2) / s voxels, axis 2, mode nearest, truncate 4)
      trilinear resample axis 2 to round(N_z * s / 5) slices (x, y unchanged)
  then trilinear resize to 256 x 256 x 64 (identical to the HR cache).  s >= 5: no blur / no downsampling.
For BraTS (240 x 240 x 155, s = 1) this is exactly the historical rule (sigma 2.0804, 31 slices).
Checks: (1) 10 legacy BraTS cases: new code reproduces the stored historical LR caches bit-for-bit;
(2) every expansion case: the HR tensor rebuilt from the same source files equals the stored HR cache bit-for-bit
(proves the right inputs are used); source hashes must match the manifest.
PT009 (2k core) rows reuse the existing historical LR caches (same files as the FP32 5 mm 2k run).
"""
import os, sys, json, csv, math
os.environ['OMP_NUM_THREADS'] = '1'; os.environ['OPENBLAS_NUM_THREADS'] = '1'
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, torch, nibabel as nib, torch.nn.functional as F
from scipy.ndimage import gaussian_filter1d
sys.path.insert(0, str(Path(__file__).resolve().parent))
from io_utils import atomic, read, sha, now
E = Path(__file__).resolve().parents[1]; X = Path('${EXPERIMENTS}')
OUT = E / 'cache_lr'; ORDER = ('T1w', 'T2w', 'FLAIR')
LEGACY_LR = X / 'pt009_resolution_20261015/cache_lr'; CORE_LR = X / 'S2_fp32_methods_20261104/cache/lr'
OLD_CSV = Path('/path/to/private')


def degrade_mm(a, s):
    if s < 5:
        sig = math.sqrt(25 - s * s) / math.sqrt(8 * math.log(2)) / s
        b = gaussian_filter1d(a, sig, axis=2, mode='nearest', truncate=4.)
        n = max(1, int(round(a.shape[2] * s / 5)))
        t = F.interpolate(torch.from_numpy(b)[None, None], size=(a.shape[0], a.shape[1], n), mode='trilinear', align_corners=False)
    else:
        t = torch.from_numpy(a)[None, None]
    return F.interpolate(t, size=(256, 256, 64), mode='trilinear', align_corners=False)[0].half()


def legacy_check(row):
    torch.set_num_threads(1); lr = []
    for k in ('t1_path', 't2_path', 'flair_path'):
        im = nib.load(row[k]); a = im.get_fdata(dtype=np.float32); a = (a - a.min()) / (a.max() - a.min())
        lr.append(degrade_mm(a, float(im.header.get_zooms()[2])))
    old = torch.load(LEGACY_LR / f"{row['subject_id']}.pt", weights_only=True)['image']
    return dict(subject=row['subject_id'], equal=bool(torch.equal(torch.stack(lr), old)))


def build(task):
    rid, outputs, hashes, hr_cache = task
    dest = OUT / f'{rid}.pt'
    try:
        if dest.exists(): return dict(id=rid, state='exists', path=str(dest))
        torch.set_num_threads(1)
        if {m: sha(Path(p)) for m, p in outputs.items()} != hashes: raise ValueError('source hash mismatch')
        hr_old = torch.load(hr_cache, weights_only=True)['image']; hr, lr, mods, sp = [], [], [], []
        for m in ORDER:
            if m not in outputs: continue
            im = nib.load(outputs[m]); assert ''.join(nib.aff2axcodes(im.affine)) == 'RAS', 'orientation'
            a = im.get_fdata(dtype=np.float32, caching='unchanged'); lo, hi = float(a.min()), float(a.max()); a = (a - lo) / (hi - lo)
            hr.append(F.interpolate(torch.from_numpy(a)[None, None], size=(256, 256, 64), mode='trilinear', align_corners=False)[0].half())
            s = float(im.header.get_zooms()[2]); lr.append(degrade_mm(a, s)); mods.append(m); sp.append(s)
        if not torch.equal(torch.stack(hr), hr_old): raise ValueError('HR rebuild differs from stored cache')
        lr = torch.stack(lr); assert torch.isfinite(lr).all() and lr.float().std() > 0
        tmp = dest.with_suffix('.partial'); torch.save({'image': lr, 'modalities': mods}, tmp); os.replace(tmp, dest)
        return dict(id=rid, state='built', path=str(dest), slice_mm=sp)
    except Exception as e:
        return dict(id=rid, state='failed', error=repr(e))


def main():
    OUT.mkdir(exist_ok=True)
    legacy = [r for r in csv.DictReader(open(OLD_CSV)) if r['split'] == 'train'][:10]
    S8 = read(X / 'S8_training_20261102/manifests/S8.json'); assert len(S8) == 8000
    inp = {r['id']: r for r in read(X / 'S8_preparation_20261102/S8_input_manifest_8000.json')}
    lr_map, tasks = {}, []
    # replacement B1 cases have no recorded output paths: locate their source files by content hash
    cand = [f for d in X.glob('S4_training_20261027/replacement*') for pat in ('cases/*/brain/brain.nii.gz', 'cases/*/align_T2w/masked.nii.gz', 'cases/*/align_FLAIR/masked.nii.gz', '*/brain/brain.nii.gz')
            for f in d.glob(pat)]
    by_hash = {sha(f): str(f) for f in cand}
    for r in S8:
        if r['id'].startswith('PT009'):
            p = LEGACY_LR / f"{r['subject']}.pt"; p = p if p.exists() else CORE_LR / f"{r['subject']}.pt"
            assert p.exists(), r['id']; lr_map[r['id']] = str(p); continue
        m = inp[r['id']]
        if 'outputs' in m: outputs = m['outputs']
        elif r['id'].split('__')[1].isdigit():
            i = int(r['id'].split('__')[1]); outputs = read(X / f'B1_production_20261022/results/{i:04d}.json')['outputs']
        else:
            outputs = {mod: by_hash[h] for mod, h in m['input_hashes'].items()}
        tasks.append((r['id'], outputs, m.get('output_hashes') or m['input_hashes'], r['cache']))   # B2/B3 store processed-file hashes in output_hashes
    with ProcessPoolExecutor(10) as ex:
        chk = list(ex.map(legacy_check, legacy))
    assert all(c['equal'] for c in chk), chk
    print('legacy LR reproduction OK (10/10)', flush=True)
    res = []
    with ProcessPoolExecutor(40) as ex:
        for i, r in enumerate(ex.map(build, tasks, chunksize=4)):
            res.append(r)
            if r['state'] in ('built', 'exists'): lr_map[r['id']] = r['path']
            if (i + 1) % 500 == 0: print(f'{i + 1}/{len(tasks)} failed={sum(x["state"] == "failed" for x in res)}', flush=True)
    failed = [r for r in res if r['state'] == 'failed']
    sp = [s for r in res for s in r.get('slice_mm', [])]
    summary = dict(at=now(), legacy_checks=chk, expansion_cases=len(tasks), built=sum(r['state'] == 'built' for r in res),
                   failed=failed, slice_mm=dict(min=min(sp) if sp else None, max=max(sp) if sp else None,
                   ge5=sum(s >= 5 for s in sp)), lr_map_entries=len(lr_map))
    atomic(E / 'cache_lr_summary.json', summary); atomic(E / 'code/lr_map.json', lr_map)
    print(json.dumps({k: v for k, v in summary.items() if k != 'legacy_checks'})[:800], flush=True)
    if not failed and len(lr_map) == 8000: (E / 'code/LR_READY').write_text(now())


if __name__ == '__main__':
    main()
