# ConvNeXt Tiny: from-scratch two-phase training

## Summary

- **Final model:** `convnext_tiny_dropout0.6_early-stopping-patience5_epochs15_finetune-from-x_797437`, selected by phase-2 validation EER, with validation ROC-AUC as the tie-breaker.
- **Test:** EER 11.60%, FAR 6.02% (767/12750), FRR 17.86% (5/28).
- **Main finding:** Increasing phase-1 learning rate and dropout reduced validation EER from 14.29% to 7.14% (50% relative improvement).

## Setup

- Dataset: `data/training_main`, SHA1 `97305fb186bf7908636767210487c36394ca4f80`; allowed 228/28/28 and not_allowed 73,269/6,395/12,750 (train/val/test).
- Architecture: `convnext_tiny`, `pretrained=false`, seed 42. Phase 1 trains the whole network with `PHASE1_BASELINE` plus `lr=0.003`, `dropout=0.6`, `weight_decay=0.01`. Phase 2 trains the classifier head only, using `PHASE2_OVERRIDES` (LR 0.0001).
- Preprocessing: `clip_outliers=0.0`, `normalize_wave=none`, `normalize_input=per_sample`; augmentation disabled (`augment={}`).
- Budget: 11 two-phase configurations; cached phase-1 checkpoints reused where possible.
- Selection: phase-2 validation EER, ties broken by validation ROC-AUC (final: 0.982285). Decision threshold selected on validation and fixed for test.

## All runs

| variant                                             |   phase | val EER   | val FAR   | val FRR   | test EER   | test FAR   | test FRR   |
|:----------------------------------------------------|--------:|:----------|:----------|:----------|:-----------|:-----------|:-----------|
| augment={'spec': {}},dropout=0.6,lr=0.003           |       1 | 25.6%     | 26.2%     | 25.0%     | 36.3%      | 25.6%      | 53.6%      |
| augment={'coloured_noise': {}},dropout=0.6,lr=0.003 |       1 | 7.1%      | 7.1%      | 7.1%      | 10.7%      | 6.6%       | 17.9%      |
| augment={'spec': {}},dropout=0.6,lr=0.003           |       2 | 25.6%     | 26.2%     | 25.0%     | 36.3%      | 25.6%      | 53.6%      |
| augment={'coloured_noise': {}},dropout=0.6,lr=0.003 |       2 | 7.1%      | 7.1%      | 7.1%      | 10.7%      | 6.6%       | 17.9%      |
| lr=0.0003                                           |       1 | 14.3%     | 14.3%     | 14.3%     | 21.4%      | 12.5%      | 21.4%      |
| lr=0.003                                            |       1 | 10.7%     | 10.7%     | 10.7%     | 17.9%      | 8.9%       | 21.4%      |
| baseline                                            |       1 | 14.3%     | 14.3%     | 14.3%     | 11.4%      | 12.8%      | 10.7%      |
| lr=0.0003                                           |       2 | 14.3%     | 14.3%     | 14.3%     | 21.4%      | 12.5%      | 21.4%      |
| baseline                                            |       2 | 14.3%     | 14.3%     | 14.3%     | 11.4%      | 12.8%      | 10.7%      |
| lr=0.003                                            |       2 | 10.7%     | 10.7%     | 10.7%     | 17.9%      | 8.9%       | 21.4%      |
| dropout=0.4,lr=0.003                                |       1 | 7.9%      | 8.7%      | 7.1%      | 10.4%      | 7.7%       | 14.3%      |
| dropout=0.4,lr=0.003                                |       2 | 7.9%      | 8.7%      | 7.1%      | 10.4%      | 7.8%       | 14.3%      |
| dropout=0.6,lr=0.003,weight_decay=0.1               |       1 | 7.1%      | 7.1%      | 7.1%      | 14.3%      | 6.1%       | 25.0%      |
| dropout=0.6,lr=0.003                                |       1 | 7.1%      | 7.1%      | 7.1%      | 15.0%      | 6.7%       | 25.0%      |
| dropout=0.6,lr=0.003,weight_decay=0.01              |       1 | 7.1%      | 7.1%      | 7.1%      | 11.6%      | 6.0%       | 17.9%      |
| dropout=0.6,lr=0.003                                |       2 | 7.1%      | 7.1%      | 7.1%      | 15.0%      | 6.7%       | 25.0%      |
| dropout=0.6,lr=0.003 + phase 2: lr=0.0003           |       2 | 7.1%      | 7.1%      | 7.1%      | 14.9%      | 6.7%       | 25.0%      |
| dropout=0.6,lr=0.003,weight_decay=0.01              |       2 | 7.1%      | 7.1%      | 7.1%      | 11.6%      | 6.0%       | 17.9%      |
| dropout=0.6,lr=0.003 + phase 2: lr=5e-05            |       2 | 7.1%      | 7.1%      | 7.1%      | 15.0%      | 6.7%       | 25.0%      |
| dropout=0.6,lr=0.003,weight_decay=0.1               |       2 | 7.1%      | 7.1%      | 7.1%      | 14.3%      | 6.1%       | 25.0%      |


## Figures

![Test FAR / FRR / EER of baseline, stage-2 best and final](plots/comparison.png)

![Learning curves: loss, val EER and gradient norm per epoch](plots/curves.png)

![Final model on test: score histograms, DET curve, errors per group](plots/scores.png)


## Findings

- **Learning rate:** Phase-1 LR 0.0003 and 0.001 gave 14.30% and 14.29% validation EER; LR 0.003 improved it to 10.71%.
- **Dropout:** Raising dropout from 0.2 to 0.4 and 0.6 reduced validation EER to 7.93% and 7.14%.
- **Weight decay:** Values 0.01, 0.05 and 0.1 all achieved 7.14% validation EER. The 0.01 run had the highest validation ROC-AUC (0.982285).
- **Augmentation:** Default SpecAugment degraded validation EER to 25.6%; coloured noise reached 7.14%, without improving on the unaugmented model.
- **Phase-2 LR:** Values 0.00005, 0.0001 and 0.0003 all achieved 7.14% validation EER.

## Diagnosis and second iteration

- **Symptom:** Baseline validation EER was 14.29%. Increasing phase-1 LR to 0.003 reduced it to 10.71%; increasing dropout to 0.6 further reduced it to 7.14%.
- Phase 2 did not measurably improve validation EER over phase 1 in these experiments; it could still change scores and the decision threshold.
- Final-model test group errors: FAR was 5/28 (17.9%) for N, 7/7 (100%) for T, and 755/12,715 (5.9%) for VoxCeleb. FRR was 0/7 for D, 3/7 for M, 1/7 for MS and 1/7 for P.
- The major residual problems are false acceptance of T recordings and false rejection of M recordings. These findings are diagnostic and were not used for model selection.

## Limitations

- Only 28 allowed clips are present in each validation/test split: one error changes FRR by 3.57 percentage points.
- The T test group has only seven recordings. Group-level rates are therefore highly uncertain.
- Test EER (11.60%) exceeds validation EER (7.14%), indicating imperfect generalisation.
- The training pipeline records test metrics for runs; hyperparameter selection was based on validation EER and ROC-AUC only.

## Reproduce

Notebook: `notebooks/michal/convnext_tiny/experiments.ipynb`. Saved metrics and checkpoints: `runs/michal/convnext_tiny/`. Final frozen model: `app/models/speaker_verification/convnext_tiny`. Code base commit: `99f784a`.
