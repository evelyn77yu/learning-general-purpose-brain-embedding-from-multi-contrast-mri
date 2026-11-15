"""Check key numbers quoted in thesis v9 against the archived aggregate JSONs (standard library only).
Run from the repository root or pass --data pointing to radfm/reports/2026-10-18/data."""
from pathlib import Path
import json, argparse
p = argparse.ArgumentParser()
p.add_argument('--data', type=Path, default=Path(__file__).resolve().parents[3] / 'radfm/reports/2026-10-18/data')
D = p.parse_args().data; J = lambda q: json.loads((D / q).read_text())
cc = J('thesis_v6_analyses_20261110/results/cross_contrast.json')
tok = J('thesis_v6_analyses_20261110/results/token_anatomy_d.json')
der = J('thesis_v6_analyses_20261110/results/token_cos_derangement_v9.json')
pr = J('revision_evidence_20261107/results/probe_corrected.json')
rr = J('seed_supplement_20261107/diagnostics/rerun_diagnostics.json')
checks = {}
def ck(name, cond): checks[name] = bool(cond); assert cond, name
T2, FL = cc['sex']['T2'], cc['sex']['FLAIR']
ck('T2 n=349, sources HCP224/IXI124/NKI1', T2['meta']['n'] == 349 and T2['meta']['sources'] == {'PT020_HCP_Wu_Minn': 224, 'PT021_IXI': 124, 'PT027_NKI': 1})
ck('FLAIR n=165, sources NKI161/BrainLat4', FL['meta']['n'] == 165 and FL['meta']['sources'] == {'PT010_BrainLat': 4, 'PT027_NKI': 161})
ck('8k minus 2k T2: -14.14 / -16.07, Holm .005', T2['comparisons']['B3-A1']['point'] == -14.14 and T2['comparisons']['C3-A2']['point'] == -16.07 and T2['comparisons']['C3-A2']['p_holm'] == .005)
ck('hybrid 8k vs other 8k T2: +10.22 / +12.11, Holm .003', T2['comparisons_D']['D3-B3']['point'] == 10.22 and T2['comparisons_D']['D3-C3']['point'] == 12.11 and T2['comparisons_D']['D3-C3']['p_holm'] == .003)
ck('hybrid 2k->8k: T2 -5.94, FLAIR -11.28 (Holm .004)', T2['comparisons_D']['D3-A3']['point'] == -5.94 and FL['comparisons_D']['D3-A3']['point'] == -11.28 and FL['comparisons_D']['D3-A3']['p_holm'] == .004)
did = (T2['comparisons_D']['D3-A3']['point'] - T2['comparisons']['B3-A1']['point'], T2['comparisons_D']['D3-A3']['point'] - T2['comparisons']['C3-A2']['point'])
ck('point difference-in-differences ~8.2 / ~10.1', round(did[0], 1) == 8.2 and round(did[1], 1) == 10.1)
ck('FLAIR 2k: baseline -0.56, hybrid -6.35; Holm .02/.006/.18', FL['per_method']['V0']['point'] == -.56 and FL['per_method']['A3']['point'] == -6.35 and [FL['comparisons'][k]['p_holm'] for k in ('A3-A1', 'A3-A2', 'A3-V0')] == [.02, .006, .18])
ck('absolute T1->T2: hybrid 8k 65.58, baseline 67.67', T2['per_method']['D3']['mean_T1->T2'] == 65.58 and T2['per_method']['V0']['mean_T1->T2'] == 67.67)
ck('contrastive T2->T2 76.94 -> 76.11', T2['per_method']['A1']['mean_T2->T2'] == 76.94 and T2['per_method']['B3']['mean_T2->T2'] == 76.11)
m = tok['models']
ck('token cross-contrast same-position cos: contrastive 0.2505 -> 0.2628; 5 mm 0.227 -> 0.2058', m['A1']['cos_same_position_diff_contrast'] == .2505 and m['B3']['cos_same_position_diff_contrast'] == .2628 and m['A2']['cos_same_position_diff_contrast'] == .227 and m['C3']['cos_same_position_diff_contrast'] == .2058)
ck('token counts 11278; CSF/GM/WM 110/5789/5379', tok['n_tokens_per_contrast'] == 11278 and tok['tissue_counts'] == {'CSF': 110, 'GM': 5789, 'WM': 5379})
ck('derangement recheck changes <= 0.006', max(abs(der['models'][k]['derangement'] - m[k]['cos_same_contrast_diff_position']) for k in m) <= .006)
ages = sorted(r['BA_corrected_scaler_in_fold'] for r in pr['rows'] if r['label'] == 'age_group' and r['model_id'] in ('V0', 'A1', 'A2', 'A3', 'B3', 'C3'))
ck('probe effective n: sex/age 300, source 491, n_sequences 499', [pr['label_meta'][k]['n'] for k in ('sex', 'age_group', 'source', 'n_sequences')] == [300, 300, 491, 499])
ck('rerun CKA: 2k .911-.927, 5 mm 8k .8225', sorted(round(v['cka_original_vs_rerun'], 4) for v in rr['stability'].values()) == [.8225, .9111, .9247, .9267])
print(json.dumps({'result': 'passed', 'n_checks': len(checks), 'age_group_BA_first_seed_six_configs': [round(a, 4) for a in ages]}, indent=1, ensure_ascii=False))
