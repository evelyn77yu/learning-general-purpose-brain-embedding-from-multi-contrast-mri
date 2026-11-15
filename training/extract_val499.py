"""[seed_scaling_20261111 copy of hybrid_scaling extract_val499.py: MODELS = the 17 seed-supplement runs]
Representation diagnostics (meeting item 1): features of the fixed 499-case validation set for 11 models.
Per model: (a) clean per-sequence encoder features (token mean, 768-d) for every available sequence -> cross-sequence
retrieval, UMAP / t-SNE / PCA, kNN, linear probe, effective rank; (b) two augmented views per case (same augment and
fixed seeds 909000 + batch index as validation) pooled over available sequences -> alignment / uniformity.
Encoder only (no projection head), FP32 weights, BF16 autocast as in training. HR inputs for every model.
The 499 cases were never used to select checkpoints and no labels were used in pretraining."""
import sys, json, time
from pathlib import Path
import torch
X = Path('${EXPERIMENTS}'); F = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(X / 'epoch10_20261105/code'))
from legacy_visual import build_vision_encoder, CHECKPOINT, augment
from data import Cases, collate
from io_utils import read
RR = Path(__file__).resolve().parents[1] / 'runs'
# seed supplement for the scaling points (display ids: B = contrastive, C = 5 mm, D = hybrid; 1/2/3 = 4k/6k/8k; _s2/_s3 seeds)
MODELS = {}
DISP = {'case': 'B', 'lr5mm': 'C', 'mae': 'D'}
for _dir in sorted(RR.iterdir()):
    kind, k, sd = _dir.name.split('_'); _name = f"{DISP[kind]}{int(k[0]) // 2 - 1}_{sd}_{_dir.name}"
    if (_dir / 'summary.json').exists() and '"complete"' in (_dir / 'summary.json').read_text(): MODELS[_name] = _dir / 'vision_encoder.pt'
ORDER = ('T1w', 'T2w', 'FLAIR')
rows = read(X / 'S8_training_20261102/manifests/validation.json'); assert len(rows) == 499
data = Cases(rows); OUT = F / 'features_val499'; OUT.mkdir(exist_ok=True)
torch.set_num_threads(4)
for name, wpath in MODELS.items():
    dest = OUT / f'{name}.pt'
    if dest.exists(): continue
    t0 = time.time(); v = build_vision_encoder(CHECKPOINT)
    if wpath is not None: v.load_state_dict(torch.load(wpath, map_location='cpu', weights_only=True))
    v = v.cuda().float().eval()
    per = torch.full((499, 3, 768), float('nan')); aug = torch.zeros(2, 499, 768)
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for j in range(0, 499, 4):
            idx = list(range(j, min(j + 4, 499))); x, mask, _ = collate([data[i] for i in idx])
            x = x.cuda().float().repeat(1, 1, 3, 1, 1, 1); mask = mask.cuda()
            f = v(x[mask])[0].float().mean(1).cpu()                      # clean per-sequence features
            k = 0
            for bi, i in enumerate(idx):
                mods = rows[i]['modalities']
                for s, mname in enumerate(mods):
                    per[i, ORDER.index(mname)] = f[k]; k += 1
            g = torch.Generator(device='cuda').manual_seed(909000 + j // 4)
            for vi in range(2):
                xa = augment(x, g); fa = v(xa[mask])[0].float().mean(1)
                ci = torch.arange(len(idx), device='cuda')[:, None].expand_as(mask)[mask]
                pooled = torch.zeros((len(idx), 768), device='cuda').index_add(0, ci, fa) / mask.sum(1, keepdim=True)
                aug[vi, idx] = pooled.cpu()
    torch.save({'per_sequence': per, 'aug_views': aug, 'order': ORDER, 'ids': [r['id'] for r in rows], 'weights': str(wpath)}, dest)
    print(f'{name}: done in {time.time() - t0:.0f}s', flush=True); del v; torch.cuda.empty_cache()
print('ALL DONE', flush=True)
