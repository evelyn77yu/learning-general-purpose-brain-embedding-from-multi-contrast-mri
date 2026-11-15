"""[hybrid_scaling_20261110 copy of seed_supplement_20261107/code/train_mae.py. Changes: --scale selects the S2/S4/S6/S8
manifest (paths, hash prefixes and sizes copied from train_epoch.py, hash asserted); steps = 10 epochs = n * 10 // 4 unless
--steps is given; the three-sequence assertion applies to S2 only (S4-S8 contain one- and two-sequence cases, handled by
the same modality mask as the 499-case validation set). Training objective, hyper-parameters, init and seed handling unchanged.]
A2 · case-level contrast + MAE-style random-mask reconstruction (meeting 2026-11-05, option A).

Identical to A1 (FP32 case-level 2k: S2 manifest 2,000 three-sequence cases, official init, seed 20261015, batch
order, augmentation, AdamW lr 1e-5 / 1e-4, wd .01, clip 1.0, batch 4, 5,000 steps = 10 epochs, FP32 master + BF16
autocast) except:
  * each augmented view keeps a random 25% of the 1,024 patches per sequence (mask ratio 0.75, He et al. 2021);
    the encoder sees visible patches only (patch embedding + 3-D position embedding, then gather, then transformer);
  * case-level InfoNCE on the pooled visible-token features of the two masked views;
  * a lightweight decoder (4 blocks, width 384, learned positions) reconstructs per-patch-normalised voxels of the
    masked patches; loss = MSE on masked patches only; total = InfoNCE + lambda * MSE.
Downstream features are extracted without masking (standard MAE practice), exactly as for every other model.
Validation: unmasked case InfoNCE on 499 / 199 (comparable with A1) + masked reconstruction loss on 199.
"""
import os
os.environ['OMP_NUM_THREADS'] = '4'
import argparse, hashlib, json, signal, subprocess, sys, time
from pathlib import Path
import psutil, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parent))
from io_utils import atomic, read, sha, now
from legacy_visual import build_vision_encoder, CHECKPOINT, ProjectionHead, augment, info_nce, seed_everything, QUICK_DEMO
from data import Cases, collate, forward, batch_indices
sys.path.insert(0, str(QUICK_DEMO)); from Model.RadFM.vit_3d import Transformer

E = Path(__file__).resolve().parents[1]; X = Path('${EXPERIMENTS}')
import os
SEED = int(os.environ.get('RERUN_SEED', '20261015')); INIT_SHA = 'cf440c9d79c2b18c5204a1d4777833b8dcbb7ad274bbdcdac3f9deb27f863453'  # E5 rerun: seed from env
SCALES = {
    'S2': (X / 'S2_training_20261102/manifests/S2.json', 'fb977521a708660c', 2000),
    'S4': (X / 'S4_training_20261027/manifests/S4.json', '076e92ebd50eefbb', 4000),
    'S6': (X / 'B2_production_20261028/hold_followup_20261031/S6_verified_manifest_6000.json', '8cc5e395d9f9ba46', 6000),
    'S8': (X / 'S8_training_20261102/manifests/S8.json', 'fb35b02f035e417f', 8000)}
MANIFEST = None; VAL = X / 'S8_training_20261102/manifests/validation.json'
GRID = (8, 8, 16); NP = 8 * 8 * 16; PD = 32 * 32 * 4
stopping = False
def _stop(*a):
    global stopping; stopping = True
signal.signal(signal.SIGTERM, _stop); signal.signal(signal.SIGINT, _stop)


def resource(uuid):
    out = subprocess.check_output(['nvidia-smi', '-i', uuid, '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True, timeout=10)
    return dict(free_gpu_mib=int(out.strip()), available_ram_gib=psutil.virtual_memory().available / 1024**3)


class Decoder(nn.Module):
    def __init__(self, dim=384, depth=4):
        super().__init__()
        self.embed = nn.Linear(768, dim); self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, NP, dim)); nn.init.trunc_normal_(self.pos, std=.02); nn.init.trunc_normal_(self.mask_token, std=.02)
        self.blocks = Transformer(dim, depth, 6, 64, dim * 4, 0.); self.norm = nn.LayerNorm(dim); self.pred = nn.Linear(dim, PD)

    def forward(self, vis, keep):                      # vis: N,K,768 ; keep: N,K indices
        N = vis.shape[0]; e = self.embed(vis); t = self.mask_token.expand(N, NP, -1).to(e.dtype).clone()
        t = t.scatter(1, keep[..., None].expand(-1, -1, t.shape[-1]), e)
        return self.pred(self.norm(self.blocks(t + self.pos.to(t.dtype))))


def patchify(x):                                     # x: N,3,256,256,64 (channels are identical copies)
    p = x[:, :1].reshape(x.shape[0], 1, 8, 32, 8, 32, 16, 4)
    return p.permute(0, 2, 4, 6, 3, 5, 7, 1).reshape(x.shape[0], NP, PD)   # same (h w f)(p1 p2 pf) order as ViT


def encode_visible(v, x, keep):
    tok = v.to_patch_embedding(x); pos = v.pos_embedding(x.shape[0], *GRID, tok)
    tok = v.dropout(tok + pos)
    vis = torch.gather(tok, 1, keep[..., None].expand(-1, -1, tok.shape[-1]))
    return v.transformer(vis)


def random_keep(n, g, ratio=.75):
    k = int(round(NP * (1 - ratio)))
    return torch.rand(n, NP, device='cuda', generator=g).argsort(1)[:, :k]


def mae_step(v, h, dec, x, mask, g, lam):
    """x: B,S,3,H,W,D with modality mask. Two augmented + masked views; returns total, nce, rec."""
    a, b = augment(x, g), augment(x, g); feats, recs = [], []
    for view in (a, b):
        vols = view[mask]; keep = random_keep(len(vols), g)
        enc = encode_visible(v, vols, keep)
        target = patchify(vols.float()); mu, var = target.mean(-1, keepdim=True), target.var(-1, keepdim=True)
        target = (target - mu) / (var + 1e-6).sqrt()
        pred = dec(enc, keep).float()
        masked = torch.ones(len(vols), NP, dtype=torch.bool, device=x.device); masked.scatter_(1, keep, False)
        recs.append(((pred - target) ** 2).mean(-1)[masked].mean())
        f = enc.mean(1); ci = torch.arange(len(x), device=x.device)[:, None].expand_as(mask)[mask]
        pooled = torch.zeros((len(x), f.shape[-1]), device=f.device, dtype=f.dtype).index_add(0, ci, f) / mask.sum(1, keepdim=True).to(f.dtype)
        feats.append(h(pooled))
    nce = info_nce(feats[0], feats[1]); rec = (recs[0] + recs[1]) / 2
    return nce + lam * rec, nce, rec


@torch.inference_mode()
def validate(v, h, dec, rows, lam, with_rec):
    v.eval(); h.eval(); dec.eval(); nce_v, rec_v = [], []; data = Cases(rows)
    for j in range(0, len(data), 4):
        if stopping: raise InterruptedError('stop during validation')
        x, mask, _ = collate([data[i] for i in range(j, min(j + 4, len(data)))])
        x = x.cuda().bfloat16().repeat(1, 1, 3, 1, 1, 1); mask = mask.cuda()
        g = torch.Generator(device='cuda').manual_seed(909000 + j // 4)
        a, b = augment(x, g), augment(x, g)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            z = forward(v, h, torch.cat([a, b]), torch.cat([mask, mask])); nce_v.append(float(info_nce(z[:len(x)], z[len(x):])))
            if with_rec:
                g2 = torch.Generator(device='cuda').manual_seed(919000 + j // 4); rec_v.append(float(mae_step(v, h, dec, x, mask, g2, lam)[2]))
    v.train(); h.train(); dec.train()
    out = dict(case_loss=sum(nce_v) / len(nce_v))
    if rec_v: out['masked_rec_loss'] = sum(rec_v) / len(rec_v)
    return out


def save_ck(path, step, v, h, dec, opt, history):
    st = dict(step=step, vision=v.state_dict(), head=h.state_dict(), decoder=dec.state_dict(), optimizer=opt.state_dict(),
              cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(), history=history)
    tmp = path.with_suffix('.partial'); torch.save(st, tmp)
    with tmp.open('rb') as f: os.fsync(f.fileno())
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gpu-uuid', required=True); ap.add_argument('--tag', default='mae_2k')
    ap.add_argument('--scale', default='S2', choices=list(SCALES)); ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--steps', type=int, default=0); ap.add_argument('--lam', type=float, default=1.0)
    ap.add_argument('--mem-gib', type=float, default=24); ap.add_argument('--min-start-gib', type=float, default=26)
    ap.add_argument('--min-free-gib', type=float, default=4)
    a = ap.parse_args(); assert os.environ.get('CUDA_VISIBLE_DEVICES') == a.gpu_uuid
    global MANIFEST; MANIFEST, hpre, n_exp = SCALES[a.scale]; assert sha(MANIFEST).startswith(hpre), 'manifest hash'
    rows = read(MANIFEST); assert len(rows) == n_exp and all(1 <= len(r['modalities']) <= 3 for r in rows)
    if a.scale == 'S2': assert all(len(r['modalities']) == 3 for r in rows)
    if not a.steps: a.steps = n_exp * a.epochs // 4
    full = read(VAL); v199 = [r for r in full if r['source'].startswith('PT009')]; assert len(full) == 499 and len(v199) == 199
    out = E / 'runs' / a.tag; out.mkdir(parents=True, exist_ok=True); summary = out / 'summary.json'
    if summary.exists() and read(summary).get('completed_steps') == a.steps: return
    ck = out / 'resume.pt'
    if not ck.exists() and resource(a.gpu_uuid)['free_gpu_mib'] < a.min_start_gib * 1024: raise SystemExit(75)
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gib * 1024**3 / torch.cuda.get_device_properties(0).total_memory))
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    seed_everything(SEED)
    v = build_vision_encoder(CHECKPOINT).cuda().bfloat16(); h = ProjectionHead().cuda().bfloat16()
    hsh = hashlib.sha256()
    for t in list(v.state_dict().values()) + list(h.state_dict().values()): hsh.update(t.detach().float().cpu().numpy().tobytes())
    if SEED == 20261015:
        assert hsh.hexdigest() == INIT_SHA, 'init differs'
    else:   # E5 rerun: projection-head init depends on the seed; the encoder must still be the official V0
        he = hashlib.sha256(); ref = hashlib.sha256(); v_ref = build_vision_encoder(CHECKPOINT).bfloat16()
        for t in v.state_dict().values(): he.update(t.detach().float().cpu().numpy().tobytes())
        for t in v_ref.state_dict().values(): ref.update(t.detach().float().cpu().numpy().tobytes())
        assert he.hexdigest() == ref.hexdigest(), 'encoder init differs from official V0'; del v_ref
        print('rerun seed', SEED, 'encoder init == V0', he.hexdigest()[:12], 'full init', hsh.hexdigest()[:12], flush=True)
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(2111); torch.cuda.manual_seed_all(2111); dec = Decoder().cuda()   # separate RNG: shared init unchanged
    v, h = v.float(), h.float()
    # sanity: unmasked path through the custom encoder equals the original encoder
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        xx = torch.rand(1, 3, 256, 256, 64, device='cuda'); full_keep = torch.arange(NP, device='cuda')[None]
        v.eval(); d = (encode_visible(v, xx, full_keep) - v(xx)[0]).abs().max().item(); v.train()
    assert d < 1e-3, f'custom encoder path differs from ViT forward: {d}'
    params = list(v.parameters()) + list(h.parameters()) + list(dec.parameters())
    opt = torch.optim.AdamW([dict(params=v.parameters(), lr=1e-5), dict(params=h.parameters(), lr=1e-4), dict(params=dec.parameters(), lr=1e-4)], weight_decay=.01)
    atomic(out / 'config.json', dict(tag=a.tag, steps=a.steps, lam=a.lam, mask_ratio=.75, decoder=dict(depth=4, width=384), init_sha256=INIT_SHA,
                                     seed=SEED, scale=a.scale, epochs=a.epochs, cases=len(rows), manifest_sha256=sha(MANIFEST),
                                     precision='FP32 master params + FP32 AdamW; BF16 autocast forward/backward', gpu=a.gpu_uuid, encoder_path_check_max_abs=d,
                                     code_sha256=sha(Path(__file__)), started=now()))
    start = 0; history = []
    if ck.exists():
        st = torch.load(ck, map_location='cpu', weights_only=False)
        v.load_state_dict(st['vision']); h.load_state_dict(st['head']); dec.load_state_dict(st['decoder']); opt.load_state_dict(st['optimizer'])
        torch.set_rng_state(st['cpu_rng']); torch.cuda.set_rng_state(st['cuda_rng']); start = st['step']; history = st['history']; del st
    data = Cases(rows); v.train(); h.train(); dec.train(); completed = start; t0 = time.monotonic(); SPE = len(rows) // 4

    def run_val(step):
        history.append(dict(step=step, val499_formal=validate(v, h, dec, full, a.lam, False), val199=validate(v, h, dec, v199, a.lam, True), at=now()))
        atomic(out / 'validation.json', history)
    try:
        if start % SPE == 0 and not any(z['step'] == start for z in history): run_val(start)
        for step in range(start, a.steps):
            r = resource(a.gpu_uuid)
            if stopping or (E / 'PAUSE').exists() or r['free_gpu_mib'] < a.min_free_gib * 1024 or r['available_ram_gib'] < 32:
                raise InterruptedError('paused or resource pressure')
            x, mask, ids = collate([data[i] for i in batch_indices(len(data), step, SEED)])
            torch.cuda.synchronize(); beg = time.monotonic()
            x = x.cuda().bfloat16().repeat(1, 1, 3, 1, 1, 1); mask = mask.cuda()
            g = torch.Generator(device='cuda').manual_seed(SEED + step); opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss, nce, rec = mae_step(v, h, dec, x, mask, g, a.lam)
            if not torch.isfinite(loss): raise RuntimeError('nonfinite loss')
            loss.backward(); norm = torch.nn.utils.clip_grad_norm_(params, 1.)
            if not torch.isfinite(norm): raise RuntimeError('nonfinite grad')
            opt.step(); torch.cuda.synchronize(); el = time.monotonic() - beg; completed = step + 1
            rec_ = dict(step=completed, loss=float(loss.detach()), case=float(nce.detach()), rec=float(rec.detach()), grad_norm=float(norm),
                        subjects=ids, training_seconds=el, peak_allocated_gib=torch.cuda.max_memory_allocated() / 1024**3, free_gpu_mib=r['free_gpu_mib'], at=now())
            with (out / 'steps.jsonl').open('a') as f: f.write(json.dumps(rec_) + '\n')
            del x, mask, loss, nce, rec, norm
            atomic(out / 'status.json', dict(state='training', completed_steps=completed, total_steps=a.steps, updated_at=now(), latest=rec_))
            if completed % SPE == 0 or completed == a.steps: run_val(completed)
            if completed % 100 == 0 or completed == a.steps: save_ck(ck, completed, v, h, dec, opt, history)
        torch.save(v.state_dict(), out / 'vision_encoder.partial'); (out / 'vision_encoder.partial').replace(out / 'vision_encoder.pt')
        torch.save(h.state_dict(), out / 'head.pt'); torch.save(dec.state_dict(), out / 'decoder.pt')
        atomic(summary, dict(state='complete', tag=a.tag, completed_steps=completed, session_seconds=time.monotonic() - t0,
                             peak_allocated_gib=torch.cuda.max_memory_allocated() / 1024**3, at=now()))
        atomic(out / 'status.json', dict(state='complete', completed_steps=completed, total_steps=a.steps, updated_at=now()))
    except torch.OutOfMemoryError as e:
        atomic(out / 'status.json', dict(state='paused_resumable', completed_steps=completed, reason='CUDA OOM: ' + str(e)[:200], updated_at=now()))
        raise SystemExit(75)
    except InterruptedError as e:
        save_ck(ck, completed, v, h, dec, opt, history)
        atomic(out / 'status.json', dict(state='paused_resumable', completed_steps=completed, reason=str(e), updated_at=now()))
        raise SystemExit(75)
    except BaseException as e:
        atomic(out / 'status.json', dict(state='error', error=repr(e), completed_steps=completed, updated_at=now()))
        raise


if __name__ == '__main__':
    main()
