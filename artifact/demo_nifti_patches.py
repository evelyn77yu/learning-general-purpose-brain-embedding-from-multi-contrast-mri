"""Teaching pipeline on SYNTHETIC NIfTI volumes, CPU only (no patient data, no RadFM weights).
Steps mirror the real preprocessing order but use simplified estimators:
  1. write synthetic T1w/T2w/FLAIR NIfTI files (T2w deliberately mis-oriented, shifted and bias-corrupted);
  2. read with nibabel and reorient to RAS (closest canonical);
  3. ESTIMATE the T2w->T1w translation by phase correlation (rigid, translation only) and resample;
  4. ESTIMATE a smooth multiplicative bias field by a linear fit of log intensity in the mask (odd terms are
     nearly orthogonal to the symmetric anatomy here; N4 is used for real data);
  5. per-contrast z-normalisation inside the brain mask;
  6. resample to the encoder grid 256x256x64 and cut 32x32x4 patches -> 1,024 tokens in (h, w, f) order.
The real pipeline uses N4, HD-BET and 6-DOF rigid registration; these simplified estimators are for teaching only.
"""
from pathlib import Path
import argparse, json
import numpy as np, nibabel as nib
from scipy.ndimage import shift as nd_shift, zoom

GRID, PATCH = (256, 256, 64), (32, 32, 4)

def phantom(size=(96, 96, 32)):
    g = np.stack(np.meshgrid(*[np.linspace(-1, 1, s) for s in size], indexing='ij'))
    r = np.sqrt(g[0]**2 + g[1]**2 + (g[2] * 1.2)**2); mask = r < .85
    wm = np.exp(-(r / .45)**2); gm = np.exp(-((r - .6) / .12)**2); csf = np.exp(-((r - .78) / .05)**2)
    asym = (g[0] > .2) & (g[1] > .1) & (r < .5)          # off-centre structure so that translation is identifiable
    t1 = (1.0 * wm + .6 * gm + .1 * csf + .3 * asym) * mask
    t2 = (.4 * wm + .7 * gm + 1.0 * csf + .5 * asym) * mask
    fl = (.5 * wm + .8 * gm + .05 * csf + .6 * asym) * mask
    return g, mask, dict(T1w=t1, T2w=t2, FLAIR=fl)

def phase_correlation(fixed, moving):
    F = np.fft.fftn(fixed); M = np.fft.fftn(moving); R = F * np.conj(M); R /= np.abs(R) + 1e-12
    peak = np.array(np.unravel_index(np.argmax(np.abs(np.fft.ifftn(R))), fixed.shape))
    return np.where(peak > np.array(fixed.shape) / 2, peak - np.array(fixed.shape), peak).astype(float)

def estimate_bias(vol, mask, g, order=1):
    terms = [np.ones(mask.sum())] + [g[k][mask]**p for k in range(3) for p in range(1, order + 1)]
    A = np.stack(terms, 1); coef, *_ = np.linalg.lstsq(A, np.log(np.clip(vol[mask], 1e-3, None)), rcond=None)
    field = np.ones_like(vol); field[mask] = np.exp(A @ coef - coef[0]); return field

def patchify(a):
    h, w, f = (GRID[i] // PATCH[i] for i in range(3))
    return a.reshape(h, PATCH[0], w, PATCH[1], f, PATCH[2]).transpose(0, 2, 4, 1, 3, 5).reshape(h * w * f, -1)

def run(out):
    out.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(20261111)
    g, mask, vols = phantom(); affine = np.diag([2.0, 2.0, 5.0, 1.0])
    true_shift = np.array([3., -2., 1.]); true_bias = np.exp(.25 * g[0] - .15 * g[2]**2)
    for c, v in vols.items():
        v = v + rng.normal(0, .01, v.shape) * mask
        if c == 'T2w':
            v = nd_shift(v, true_shift, order=1) * true_bias
            nib.save(nib.Nifti1Image(v[::-1].astype(np.float32), np.diag([-2.0, 2.0, 5.0, 1.0]) @ np.array(
                [[1, 0, 0, -(v.shape[0] - 1)], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], float)), str(out / f'{c}.nii.gz'))
        else:
            nib.save(nib.Nifti1Image(v.astype(np.float32), affine), str(out / f'{c}.nii.gz'))
    loaded = {c: nib.as_closest_canonical(nib.load(str(out / f'{c}.nii.gz'))) for c in vols}
    orient = {c: ''.join(nib.aff2axcodes(im.affine)) for c, im in loaded.items()}
    data = {c: im.get_fdata(dtype=np.float32) for c, im in loaded.items()}
    est_shift = -phase_correlation(data['T1w'], data['T2w'])
    data['T2w'] = nd_shift(data['T2w'], -est_shift, order=1)
    bias_err = {}
    for c in data:
        field = estimate_bias(data[c], mask, g); data[c] = np.where(mask, data[c] / field, 0)
        if c == 'T2w':
            ref = true_bias[mask] / np.exp(np.mean(np.log(true_bias[mask])))
            est = field[mask] / np.exp(np.mean(np.log(field[mask])))
            bias_err[c] = float(np.mean(np.abs(est - ref) / ref)); bias_err['no_correction'] = float(np.mean(np.abs(1 - ref) / ref))
    tokens = {}
    for c, v in data.items():
        z = np.where(mask, (v - v[mask].mean()) / (v[mask].std() + 1e-8), 0)
        z = zoom(z, [GRID[i] / z.shape[i] for i in range(3)], order=1)
        tokens[c] = patchify(z.astype(np.float32))
    res = dict(scope='synthetic teaching example; simplified estimators, not N4/HD-BET/6-DOF registration',
               orientation_after_reorient=orient, true_shift_vox=true_shift.tolist(), estimated_shift_vox=est_shift.tolist(),
               T2w_bias_relative_error_without_correction=bias_err['no_correction'], T2w_bias_relative_error_after_fit=bias_err['T2w'], grid=list(GRID), patch=list(PATCH),
               tokens_per_contrast=int(tokens['T1w'].shape[0]), voxels_per_patch=int(tokens['T1w'].shape[1]))
    assert all(o == 'RAS' for o in orient.values())
    assert np.allclose(est_shift, true_shift), (est_shift, true_shift)
    assert bias_err['T2w'] < bias_err['no_correction']
    assert res['tokens_per_contrast'] == 1024 and res['voxels_per_patch'] == 4096
    np.savez_compressed(out / 'tokens.npz', **tokens)
    (out / 'nifti_demo_result.json').write_text(json.dumps(res, indent=2) + '\n'); print(json.dumps(res, indent=2))

if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--out', type=Path, default=Path('demo_output/nifti')); run(p.parse_args().out)
