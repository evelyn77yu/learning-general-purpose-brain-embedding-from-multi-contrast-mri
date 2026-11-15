"""Epoch-matched (10 exposures per case) FP32 scaling runs (meeting 2026-11-05).
Case-level runs continue from the existing 5,000-step FP32 checkpoints: batch order depends only on
(seed + epoch, offset) and the learning rate is constant, so continuing equals a fresh 10-epoch run.
Original header follows.

FP32-master versions of the formal BF16 stratified-scaling runs S4 / S6 / S8.

Derived from S8_training_20261102/code/train.py (formal BF16 S2/S4/S6/S8 entry point). Identical: official init
(hash asserted), seed 20261015, batch_indices order, augment, valid-modality-mean forward (data.py, byte-copied),
case-level InfoNCE, lr 1e-5 / 1e-4, wd 0.01, clip 1.0, batch 4, 5000 steps, manifests (hash asserted).
Changed (only):
  * FP32 master parameters + FP32 AdamW states (built from the identical BF16 initial values, then .float());
    forward/backward under BF16 autocast — same as S2_fp32_methods control (= FP32 S2);
  * pacing: sleep 1x compute (formal 3x) — wall time only;
  * validation every 500 steps on the formal 499 set (primary, same as BF16 curves) AND its 199 PT009
    three-sequence subset (bridge to the method group). Validation never selects checkpoints.
Built-in check: step-1 batch must equal the BF16 run exactly; step-1 loss bitwise equal on the same GPU model, else within
1 BF16 ulp (BF16 kernels differ across GPU architectures); otherwise the run stops. Result in runs/S*/step1_check.json.
"""
import os
os.environ['OMP_NUM_THREADS'] = '4'; os.environ['OPENBLAS_NUM_THREADS'] = '1'
import argparse, hashlib, json, signal, subprocess, sys, time
from pathlib import Path
import psutil, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from io_utils import atomic, read, sha, now
from legacy_visual import build_vision_encoder, CHECKPOINT, ProjectionHead, augment, info_nce, seed_everything
from data import Cases, collate, forward, batch_indices

E = Path(__file__).resolve().parents[1]
X = Path('${EXPERIMENTS}')
import os
SEED = int(os.environ.get('RERUN_SEED', '20261015'))  # E5 rerun 2026-11-07: different batch order and augmentation, same init
INIT_SHA = 'cf440c9d79c2b18c5204a1d4777833b8dcbb7ad274bbdcdac3f9deb27f863453'
SCALES = {  # manifest, expected sha256 prefix, n, BF16 run dir (for the step-1 check)
    'S2': (X / 'S2_training_20261102/manifests/S2.json', 'fb977521a708660c', 2000, X / 'S2_training_20261102/S2'),   # A3 rerun (5 mm 2k) with per-epoch 499 + 199 validation
    'S4': (X / 'S4_training_20261027/manifests/S4.json', '076e92ebd50eefbb', 4000, X / 'S4_training_20261027/S4'),
    'S6': (X / 'B2_production_20261028/hold_followup_20261031/S6_verified_manifest_6000.json', '8cc5e395d9f9ba46', 6000, X / 'S4_training_20261027/S6'),
    'S8': (X / 'S8_training_20261102/manifests/S8.json', 'fb35b02f035e417f', 8000, X / 'S8_training_20261102/S8')}
VAL = X / 'S8_training_20261102/manifests/validation.json'
stopping = False
def _stop(*a):
    global stopping; stopping = True
signal.signal(signal.SIGTERM, _stop); signal.signal(signal.SIGINT, _stop)


def resource(uuid):
    out = subprocess.check_output(['nvidia-smi', '-i', uuid, '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True, timeout=10)
    return dict(free_gpu_mib=int(out.strip()), available_ram_gib=psutil.virtual_memory().available / 1024**3)


@torch.inference_mode()
def validate(v, h, rows, pace):
    """Formal validation code path (train.py::validate), any modality mix."""
    v.eval(); h.eval(); vals = []; data = Cases(rows)
    for j in range(0, len(data), 4):
        if stopping: raise InterruptedError('stop during validation')
        x, mask, _ = collate([data[i] for i in range(j, min(j + 4, len(data)))])
        torch.cuda.synchronize(); beg = time.monotonic()
        x = x.cuda().bfloat16().repeat(1, 1, 3, 1, 1, 1); mask = mask.cuda()
        g = torch.Generator(device='cuda').manual_seed(909000 + j // 4)
        a, b = augment(x, g), augment(x, g)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            z = forward(v, h, torch.cat([a, b]), torch.cat([mask, mask])); loss = info_nce(z[:len(x)], z[len(x):])
        if not torch.isfinite(loss): raise RuntimeError('nonfinite validation')
        vals.append(float(loss)); torch.cuda.synchronize(); pace(time.monotonic() - beg)
    v.train(); h.train(); return sum(vals) / len(vals)


def save_ck(path, step, v, h, opt, history):
    st = dict(step=step, vision=v.state_dict(), head=h.state_dict(), optimizer=opt.state_dict(),
              cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(), history=history)
    tmp = path.with_suffix('.partial'); torch.save(st, tmp)
    with tmp.open('rb') as f: os.fsync(f.fileno())
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scale', choices=list(SCALES), required=True)
    ap.add_argument('--gpu-uuid', required=True)
    ap.add_argument('--mem-gib', type=float, default=32)
    ap.add_argument('--min-start-gib', type=float, default=34)
    ap.add_argument('--min-free-gib', type=float, default=4)
    ap.add_argument('--pace', type=float, default=0.0)
    ap.add_argument('--epochs', type=int, default=10)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--lowres', action='store_true')
    a = ap.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == a.gpu_uuid
    mpath, mpre, n, bf16dir = SCALES[a.scale]
    assert sha(mpath).startswith(mpre), 'manifest changed'
    rows = read(mpath); assert len(rows) == n
    if a.lowres:   # C line: identical rows, simulated 5 mm caches (build_lr_cache.py); validation stays on HR inputs
        lr_map = read(Path(__file__).resolve().parent / 'lr_map.json'); rows = [dict(r, cache=lr_map[r['id']]) for r in rows]
    full = read(VAL); assert len(full) == 499
    v199 = [r for r in full if r['source'].startswith('PT009')]; assert len(v199) == 199 and all(len(r['modalities']) == 3 for r in v199)
    TARGET = n * a.epochs // 4; SPE = n // 4
    out = E / 'runs' / a.tag; out.mkdir(parents=True, exist_ok=True); summary = out / 'summary.json'
    if summary.exists() and read(summary).get('completed_steps') == TARGET: return
    ck = out / 'resume.pt'
    if not ck.exists() and resource(a.gpu_uuid)['free_gpu_mib'] < a.min_start_gib * 1024: raise SystemExit(75)
    pace = lambda t: time.sleep(a.pace * t)
    torch.set_num_threads(4)
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.mem_gib * 1024**3 / torch.cuda.get_device_properties(0).total_memory))
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    seed_everything(SEED)
    v = build_vision_encoder(CHECKPOINT).cuda().bfloat16(); h = ProjectionHead().cuda().bfloat16()
    hsh = hashlib.sha256()
    for t in list(v.state_dict().values()) + list(h.state_dict().values()): hsh.update(t.detach().float().cpu().numpy().tobytes())
    if SEED == 20261015:
        assert hsh.hexdigest() == INIT_SHA == read(bf16dir / 'initialization.json')['sha256'], 'init differs from BF16 scale runs'
    else:   # E5 rerun: projection-head init depends on the seed; the encoder must still be the official V0
        he = hashlib.sha256(); ref = hashlib.sha256(); v_ref = build_vision_encoder(CHECKPOINT).bfloat16()
        for t in v.state_dict().values(): he.update(t.detach().float().cpu().numpy().tobytes())
        for t in v_ref.state_dict().values(): ref.update(t.detach().float().cpu().numpy().tobytes())
        assert he.hexdigest() == ref.hexdigest(), 'encoder init differs from official V0'; del v_ref
        print('rerun seed', SEED, 'encoder init == V0', he.hexdigest()[:12], 'full init', hsh.hexdigest()[:12], flush=True)
    v, h = v.float(), h.float()   # FP32 master copies of the identical BF16 initial values
    params = list(v.parameters()) + list(h.parameters())
    opt = torch.optim.AdamW([dict(params=v.parameters(), lr=1e-5), dict(params=h.parameters(), lr=1e-4)], weight_decay=.01)
    bf16_step1 = json.loads(open(bf16dir / 'steps.jsonl').readline())
    atomic(out / 'config.json', dict(scale=a.scale, tag=a.tag, epochs=a.epochs, lowres=a.lowres, gpu=a.gpu_uuid, steps=TARGET, pace=a.pace, init_sha256=INIT_SHA, seed=SEED, cases=n,
        manifest=str(mpath), manifest_sha256=sha(mpath), validation=dict(val499_formal=str(VAL), val199='PT009 subset of val499'),
        precision='FP32 master params + FP32 AdamW; BF16 autocast forward/backward', code_sha256=sha(Path(__file__)),
        torch=torch.__version__, started=now()))
    start = 0; history = []
    if ck.exists():
        st = torch.load(ck, map_location='cpu', weights_only=False)
        v.load_state_dict(st['vision']); h.load_state_dict(st['head']); opt.load_state_dict(st['optimizer'])
        torch.set_rng_state(st['cpu_rng']); torch.cuda.set_rng_state(st['cuda_rng']); start = st['step']; history = st['history']; del st
    data = Cases(rows); v.train(); h.train(); completed = start; t0 = time.monotonic()

    def run_val(step):
        rec = dict(step=step, val499_formal=dict(case_loss=validate(v, h, full, pace)), val199=dict(case_loss=validate(v, h, v199, pace)), at=now())
        history.append(rec); atomic(out / 'validation.json', history)
    try:
        if start % 500 == 0 and not any(z['step'] == start for z in history): run_val(start)
        for step in range(start, TARGET):
            r = resource(a.gpu_uuid)
            if stopping or (E / 'PAUSE').exists() or r['free_gpu_mib'] < a.min_free_gib * 1024 or r['available_ram_gib'] < 32:
                raise InterruptedError('paused or resource pressure')
            inds = batch_indices(len(data), step, SEED); x, mask, ids = collate([data[i] for i in inds])
            torch.cuda.synchronize(); beg = time.monotonic()
            x = x.cuda().bfloat16().repeat(1, 1, 3, 1, 1, 1); mask = mask.cuda()
            g = torch.Generator(device='cuda').manual_seed(SEED + step)
            xa, xb = augment(x, g), augment(x, g); opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                z = forward(v, h, torch.cat([xa, xb]), torch.cat([mask, mask])); loss = info_nce(z[:len(x)], z[len(x):])
            if not torch.isfinite(loss): raise RuntimeError('nonfinite loss')
            if step == 0 and not a.lowres and SEED != 20261015:   # R10/E5: a new seed changes the batch order, so the BF16 step-1 check cannot apply
                atomic(out / 'step1_check.json', dict(skipped=True, reason=f'RERUN_SEED={SEED}: batch order differs from the BF16 run by design', step1_loss=float(loss.detach()), subjects=ids, gpu=torch.cuda.get_device_name(0)))
            elif step == 0 and not a.lowres:
                assert ids == bf16_step1['subjects'], 'step-1 batch differs from BF16 run'
                l1 = float(loss.detach()); ulp = 2.0 ** (torch.tensor(abs(bf16_step1['loss'])).log2().floor().item() - 7)
                atomic(out / 'step1_check.json', dict(fp32_run_loss=l1, bf16_run_loss=bf16_step1['loss'], diff=l1 - bf16_step1['loss'], bf16_ulp=ulp,
                       bitwise_equal=l1 == bf16_step1['loss'], gpu=torch.cuda.get_device_name(0), batch_equal=True))
                # Same GPU model -> expected bitwise; across GPU architectures BF16 kernels may differ by <= 1 BF16 ulp.
                assert abs(l1 - bf16_step1['loss']) <= ulp + 1e-12, f"step-1 loss {l1} vs BF16 {bf16_step1['loss']} differs by more than 1 BF16 ulp"
            loss.backward(); norm = torch.nn.utils.clip_grad_norm_(params, 1.)
            if not torch.isfinite(norm): raise RuntimeError('nonfinite grad')
            opt.step(); torch.cuda.synchronize(); el = time.monotonic() - beg; completed = step + 1
            rec = dict(step=completed, loss=float(loss.detach()), grad_norm=float(norm), subjects=ids, training_seconds=el,
                       peak_allocated_gib=torch.cuda.max_memory_allocated() / 1024**3, free_gpu_mib=r['free_gpu_mib'], at=now())
            with (out / 'steps.jsonl').open('a') as f: f.write(json.dumps(rec) + '\n')
            del x, mask, xa, xb, z, loss, norm
            atomic(out / 'status.json', dict(state='training', completed_steps=completed, total_steps=TARGET, updated_at=now(), latest=rec))
            pace(el)
            if completed % SPE == 0 or completed == TARGET: run_val(completed)
            if completed % 100 == 0 or completed == TARGET: save_ck(ck, completed, v, h, opt, history)
        torch.save(v.state_dict(), out / 'vision_encoder.partial'); (out / 'vision_encoder.partial').replace(out / 'vision_encoder.pt')
        torch.save(h.state_dict(), out / 'head.pt')
        atomic(summary, dict(state='complete', scale=a.scale, completed_steps=completed, session_seconds=time.monotonic() - t0,
                             peak_allocated_gib=torch.cuda.max_memory_allocated() / 1024**3, at=now()))
        atomic(out / 'status.json', dict(state='complete', completed_steps=completed, total_steps=TARGET, updated_at=now()))
    except torch.OutOfMemoryError as e:   # shared GPU filled by other processes: resume from the last 100-step checkpoint
        atomic(out / 'status.json', dict(state='paused_resumable', completed_steps=completed, reason='CUDA OOM (shared GPU): ' + str(e)[:200], updated_at=now()))
        raise SystemExit(75)
    except InterruptedError as e:
        save_ck(ck, completed, v, h, opt, history)
        atomic(out / 'status.json', dict(state='paused_resumable', completed_steps=completed, reason=str(e), updated_at=now()))
        raise SystemExit(75)
    except BaseException as e:
        atomic(out / 'status.json', dict(state='error', error=repr(e), completed_steps=completed, updated_at=now()))
        raise


if __name__ == '__main__':
    main()
