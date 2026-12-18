# ResNet-18 — milestone 2

## Summary

- **Final phase 2** — dropout=0.4, lr=0.0001. Run `resnet18_dropout0.4_early-stopping-patience5_epochs15_finetune-from-x_7af247`, selected by validation EER and ROC-AUC.
- **Test** — at the validation threshold of 0.843243, FAR was 0.220% (28/12,750) and FRR was 21.43% (6/28). Test EER was 0.847%.
- **Main finding** — at the validation threshold, the model rejected 6 of 28 allowed test clips despite an aggregate test FAR of 0.220%. It also accepted all seven clips from unauthorized group T. The selected run had lower EER on validation (0.047% vs 0.070% for the baseline) and higher EER on test (0.847% vs 0.627%).

## Setup

- data/training_main, contract v3, SHA-1 97305fb186bf7908636767210487c36394ca4f80. Allowed/rejected counts are 228/73,269 train, 28/6,395 validation and 28/12,750 test.
- 27 two-phase configurations, all with seed 42. Phase 1 uses `PHASE1_BASELINE` plus dropout=0.4 for the final model. It trains the full network from scratch with cross-entropy and 16:1 sampling. Phase 2 applies `PHASE2_OVERRIDES`, reuses the frozen backbone and trains the head at 1:1.
- Final preprocessing uses normalize_input=per_sample, normalize_wave=none, clip_outliers=0.0 and augmentation off. All settings are in the notebook.
- Train and validation share zero recording IDs or exact waveform hashes. VoxCeleb contributes 6,360 of 6,395 validation negatives. In a seed-42 waveform sample, median train RMS was −25.3 dBFS for VoxCeleb and −22.9 dBFS for locally recorded negatives. The 4σ and 6σ settings affect about 0.52–0.73% and 0.05–0.09% of samples respectively.

## All runs

Each cell gives **EER / FAR (false accepts) / FRR (false rejects)** in percent. FAR denominators are 6,395 for validation and 12,750 for test. The FRR denominator is 28. Test entries are for the stage-5 references. Rows sharing a phase-1 checkpoint repeat its metrics. The 3+2-epoch smoke check is outside the comparison budget.

| Variant | Val phase 1 | Val phase 2 | Test phase 1 | Test phase 2 |
|---|---:|---:|---:|---:|
| baseline | 0.086 / 0.172 (11) / 0.00 (0) | 0.070 / 0.141 (9) / 0.00 (0) | 0.627 / 0.173 (22) / 25.00 (7) | 0.627 / 0.165 (21) / 25.00 (7) |
| lr=0.0003 | 0.891 / 1.783 (114) / 0.00 (0) | 0.868 / 1.736 (111) / 0.00 (0) | — | — |
| lr=0.003 | 0.109 / 0.219 (14) / 0.00 (0) | 0.109 / 0.219 (14) / 0.00 (0) | — | — |
| dropout=0.0 | 0.047 / 0.094 (6) / 0.00 (0) | 0.047 / 0.094 (6) / 0.00 (0) | — | — |
| dropout=0.1 | 0.211 / 0.422 (27) / 0.00 (0) | 0.203 / 0.407 (26) / 0.00 (0) | — | — |
| dropout=0.4 | 0.047 / 0.094 (6) / 0.00 (0) | 0.047 / 0.094 (6) / 0.00 (0) | 0.753 / 0.243 (31) / 21.43 (6) | 0.847 / 0.220 (28) / 21.43 (6) |
| dropout=0.4,weight_decay=0.005 | 0.063 / 0.125 (8) / 0.00 (0) | 0.063 / 0.125 (8) / 0.00 (0) | — | — |
| dropout=0.4,weight_decay=0.1 | 0.133 / 0.266 (17) / 0.00 (0) | 0.133 / 0.266 (17) / 0.00 (0) | — | — |
| dropout=0.4,init=default | 0.383 / 0.766 (49) / 0.00 (0) | 0.352 / 0.704 (45) / 0.00 (0) | — | — |
| dropout=0.4,init=xavier | 0.039 / 0.078 (5) / 0.00 (0) | 0.047 / 0.094 (6) / 0.00 (0) | — | — |
| dropout=0.4,scheduler=step | 0.180 / 0.360 (23) / 0.00 (0) | 0.188 / 0.375 (24) / 0.00 (0) | — | — |
| dropout=0.4,warmup_epochs=0 | 0.156 / 0.313 (20) / 0.00 (0) | 0.149 / 0.297 (19) / 0.00 (0) | — | — |
| dropout=0.4,warmup_epochs=5 | 0.235 / 0.469 (30) / 0.00 (0) | 0.235 / 0.469 (30) / 0.00 (0) | — | — |
| clip_outliers=4.0,dropout=0.4 | 0.109 / 0.219 (14) / 0.00 (0) | 0.109 / 0.219 (14) / 0.00 (0) | — | — |
| clip_outliers=6.0,dropout=0.4 | 0.125 / 0.250 (16) / 0.00 (0) | 0.117 / 0.235 (15) / 0.00 (0) | — | — |
| dropout=0.4,normalize_input=global | 0.086 / 0.172 (11) / 0.00 (0) | 0.086 / 0.172 (11) / 0.00 (0) | — | — |
| dropout=0.4,normalize_input=none | 0.063 / 0.125 (8) / 0.00 (0) | 0.078 / 0.156 (10) / 0.00 (0) | — | — |
| augment={'spec': {}},dropout=0.4 | 0.102 / 0.203 (13) / 0.00 (0) | 0.070 / 0.141 (9) / 0.00 (0) | — | — |
| augment={'coloured_noise': {}},dropout=0.4 | 0.164 / 0.328 (21) / 0.00 (0) | 0.172 / 0.344 (22) / 0.00 (0) | — | — |
| augment={'background': {}},dropout=0.4 | 0.133 / 0.266 (17) / 0.00 (0) | 0.133 / 0.266 (17) / 0.00 (0) | — | — |
| augment={'reverb': {}},dropout=0.4 | 0.446 / 0.891 (57) / 0.00 (0) | 0.446 / 0.891 (57) / 0.00 (0) | — | — |
| dropout=0.4 + phase 2: lr=3e-05 | 0.047 / 0.094 (6) / 0.00 (0) | 0.047 / 0.094 (6) / 0.00 (0) | 0.753 / 0.243 (31) / 21.43 (6) | — |
| dropout=0.4 + phase 2: lr=0.0003 | 0.047 / 0.094 (6) / 0.00 (0) | 0.047 / 0.094 (6) / 0.00 (0) | 0.753 / 0.243 (31) / 21.43 (6) | — |
| dropout=0.4 + phase 2: weight_decay=0.005 | 0.047 / 0.094 (6) / 0.00 (0) | 0.047 / 0.094 (6) / 0.00 (0) | 0.753 / 0.243 (31) / 21.43 (6) | — |
| dropout=0.4 + phase 2: weight_decay=0.1 | 0.047 / 0.094 (6) / 0.00 (0) | 0.047 / 0.094 (6) / 0.00 (0) | 0.753 / 0.243 (31) / 21.43 (6) | — |
| dropout=0.4 + phase 2: dropout=0.0 | 0.047 / 0.094 (6) / 0.00 (0) | 0.047 / 0.094 (6) / 0.00 (0) | 0.753 / 0.243 (31) / 21.43 (6) | — |
| dropout=0.5 + phase 2: dropout=0.4 | 0.086 / 0.172 (11) / 0.00 (0) | 0.086 / 0.172 (11) / 0.00 (0) | — | — |

## Figures

- [Test comparison](plots/comparison.png) — FAR, FRR and EER for the stage-5 references.
- Learning curves by run — phase 1 [dropout=0.4, lr=0.001](plots/curves_p1_dropout0.4_lr0.001.png), phase 2 [dropout=0.4, lr=0.0001](plots/curves.png) and [dropout=0.4, lr=0.0003](plots/curves_p2_dropout0.4_lr0.0003.png), and baseline [phase 1](plots/curves_baseline_p1.png) / [phase 2](plots/curves_baseline_p2.png). The dotted line marks the saved epoch.
- [Final test scores](plots/scores.png) — score distributions and threshold, DET curve, and errors by group.

## Findings

- Phase-1 dropout 0.4 led the sweep with phase-2 validation EER 0.047% and six false accepts, compared with nine for the baseline. Dropout 0 and several phase-2 changes tied on EER. Validation ROC-AUC broke ties where it differed.
- The default phase-1 learning rate gave 0.070% validation EER, ahead of 0.0003 (0.868%) and 0.003 (0.109%). With dropout 0.4, the best weight-decay alternative gave 0.063%, Xavier tied at 0.047%, and the step scheduler and alternative warmups gave 0.149–0.235%.
- Without augmentation the leader reached 0.047%. SpecAugment led the augmentation trials at 0.070%. The best alternative input-normalization and clipping settings reached 0.078% and 0.109%, respectively. The phase-2 learning rate, weight decay and dropout changes tied at 0.047%.

## Diagnosis and second iteration

- Phase-1 loss declined while validation EER fluctuated. Three of the sweep leader’s six validation false accepts scored above 0.96. Raising only phase-1 dropout from 0.4 to 0.5 yielded 0.086% validation EER. Validation ranked dropout=0.4 first.
- For the selected configuration, validation EER was 0.047% after phase 1 and 0.047% after phase 2. Validation thresholds were 0.9101 and 0.8432.
- Final test FAR by group — N 0/28, T 7/7, VoxCeleb 21/12715. FRR by allowed speaker — D 0/7, M 3/7, MS 1/7, P 2/7.

## Limitations

- **The threshold did not transfer well to test.** At the validation threshold of 0.843243, the selected model rejected 0/28 allowed clips on validation and 6/28 on test (FRR 21.43%). The baseline showed a similar change at its own validation threshold, from 0/28 to 7/28. Test EER of 0.847% describes where the two error rates approximately meet as the threshold varies. At the fixed threshold, FAR and FRR differed by 21.21 percentage points.
- **The test set gives very different coverage to the two errors.** The 28 allowed clips come from six recordings on validation and eight on test. A single clip moves FRR by 3.57 percentage points. VoxCeleb makes up 12,715 of 12,750 unauthorized test clips (99.7%), so the aggregate FAR mostly reflects performance on VoxCeleb (21 false accepts). The 35 locally recorded unauthorized clips had 7 false accepts (20%), all in group T (7/7). The small number of local recordings limits how well these rates generalize to new recordings.
- **The validation-to-test gap raises a generalization concern.** Near-zero validation errors gave an optimistic picture of performance at the chosen threshold. With so few source recordings of allowed speakers and so few local negatives, this evaluation cannot tell how much of the gap comes from model overfitting or differences between the recordings in the two splits.

## Reproduce

Run the stages in [the experiment notebook](../../resnet18/experiments.ipynb) in order on the Coder GPU. The notebook reuses completed runs under the experiment topic. Freeze the final phase-2 checkpoint with its printed run path using the make freeze target. Training run code is in commit `2d89b3e`.
