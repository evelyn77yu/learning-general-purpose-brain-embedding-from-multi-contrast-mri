"""Model registry for v6 analyses (current numbering, v4 rule).
A1 = case-level contrastive 2k, A2 = simulated 5 mm 2k, A3 = contrastive + masked reconstruction 2k.
B1-B3 / C1-C3 = A1 / A2 scaled to S4, S6, S8. Seeds: s1 20261015, s2 20261107, s3 20261108.
B4 feature keys use the archive (pre-v4) names: archive A2 = MAE (now A3), archive A3 = 5 mm (now A2)."""
from pathlib import Path
X = Path('${EXPERIMENTS}')
# current name -> B4/ood feature key in extended_tasks_20261106/features/{set}_{key}.pt
B4KEY = {'V0': 'V0',
         'A1_s1': 'A1', 'A1_s2': 'A1r', 'A1_s3': 'case2k_s3',
         'A2_s1': 'A3', 'A2_s2': 'A3r', 'A2_s3': 'lr5mm2k_s3',
         'A3_s1': 'A2', 'A3_s2': 'A2r', 'A3_s3': 'mae2k_s3',
         'B1': 'B1', 'B2': 'B2', 'B3': 'B3', 'C1': 'C1', 'C2': 'C2', 'C3_s1': 'C3', 'C3_s2': 'C3r',
         'D1': 'D1', 'D2': 'D2', 'D3': 'D3'}   # D = hybrid objective (A3) scaled to S4 / S6 / S8, seed 20261015
# current name -> PT002 per-sequence feature file (59 x 3 x 768; FP16 extraction, as in eval_full768_20261105)
PT002 = {'V0': X/'S4_training_20261027/features/V0.pt',
         'A1_s1': X/'S2_fp32_methods_20261104/features/control_fp16.pt',
         'A1_s2': X/'seed_supplement_20261107/features/case_2k_fp16.pt',
         'A1_s3': X/'seed_supplement_20261107/features/case_2k_s3_fp16.pt',
         'A2_s1': X/'epoch10_20261105/features/lr5mm_2k_fp16.pt',
         'A2_s2': X/'seed_supplement_20261107/features/lr5mm_2k_fp16.pt',
         'A2_s3': X/'seed_supplement_20261107/features/lr5mm_2k_s3_fp16.pt',
         'A3_s1': X/'epoch10_20261105/features/mae_2k_fp16.pt',
         'A3_s2': X/'rerun_seed2_20261107/features/mae_2k_fp16.pt',
         'A3_s3': X/'seed_supplement_20261107/features/mae_2k_s3_fp16.pt',
         'B1': X/'epoch10_20261105/features/case_4k_fp16.pt', 'B2': X/'epoch10_20261105/features/case_6k_fp16.pt',
         'B3': X/'epoch10_20261105/features/case_8k_fp16.pt',
         'C1': X/'epoch10_20261105/features/lr5mm_4k_fp16.pt', 'C2': X/'epoch10_20261105/features/lr5mm_6k_fp16.pt',
         'C3_s1': X/'epoch10_20261105/features/lr5mm_8k_fp16.pt', 'C3_s2': X/'rerun_seed2_20261107/features/lr5mm_8k_fp16.pt',
         'D1': X/'hybrid_scaling_20261110/features/mae_4k_fp16.pt', 'D2': X/'hybrid_scaling_20261110/features/mae_6k_fp16.pt',
         'D3': X/'hybrid_scaling_20261110/features/mae_8k_fp16.pt'}
METHODS = {'V0': ['V0'], 'A1': ['A1_s1', 'A1_s2', 'A1_s3'], 'A2': ['A2_s1', 'A2_s2', 'A2_s3'], 'A3': ['A3_s1', 'A3_s2', 'A3_s3'],
           'B1': ['B1'], 'B2': ['B2'], 'B3': ['B3'], 'C1': ['C1'], 'C2': ['C2'], 'C3': ['C3_s1', 'C3_s2'],
           'D1': ['D1'], 'D2': ['D2'], 'D3': ['D3']}
# current name -> 499-case validation features (per_sequence 499 x 3 x 768), used for label-free centring means
_FO = X/'meeting_followup_20261105/features_val499'; _FR = X/'seed_supplement_20261107/features_val499'
VAL499 = {'V0': _FO/'V0.pt', 'A1_s1': _FO/'A1_case_2k.pt', 'A1_s2': _FR/'A1r_case_2k.pt', 'A1_s3': _FR/'A1s3_case_2k.pt',
          'A2_s1': _FO/'A3_5mm_2k.pt', 'A2_s2': _FR/'A2r_5mm_2k.pt', 'A2_s3': _FR/'A2s3_5mm_2k.pt',
          'A3_s1': _FO/'A2_mae_2k.pt', 'A3_s2': _FR/'A2r_mae_2k.pt', 'A3_s3': _FR/'A3s3_mae_2k.pt',
          'B1': _FO/'B1_case_4k.pt', 'B2': _FO/'B2_case_6k.pt', 'B3': _FO/'B3_case_8k.pt',
          'C1': _FO/'C1_5mm_4k.pt', 'C2': _FO/'C2_5mm_6k.pt', 'C3_s1': _FO/'C3_5mm_8k.pt', 'C3_s2': _FR/'C3r_5mm_8k.pt',
          'D1': X/'hybrid_scaling_20261110/features_val499/D1_mae_4k.pt', 'D2': X/'hybrid_scaling_20261110/features_val499/D2_mae_6k.pt',
          'D3': X/'hybrid_scaling_20261110/features_val499/D3_mae_8k.pt'}
