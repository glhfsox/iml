# RegNet-Y-800MF: from-scratch two-phase training

## Summary

- **Final model:** `regnet_y_800mf_augment-x_dropout0.2_early-stopping-patience5_epochs15_finet_158b45`
  (phase 2 of `lr=0.003, weight_decay=0.5, augment={"spec": {}}`), chosen by phase-2 val EER.
- **Test:** EER 3.6 %; at the val threshold (0.102) FAR 0.55 % (70/12 750), FRR 25.0 % (7/28).
  Baseline: EER 10.3 %, FAR 3.5 % (441/12 750), FRR 14.3 % (4/28).
- **Main finding:** strong weight decay is what makes RegNet generalise from scratch. With the protocol's 0.05
  it memorises the training *recordings* (train loss 1e-4) and rejects an allowed recording on another
  channel; 0.5 cuts val false accepts from 218 to 34 and val false rejects from 1 to 0. The val threshold still
  transfers poorly to test (FRR 0/28 → 7/28).

## Setup

- Dataset `data/training_main`, sha1 `97305fb186bf7908636767210487c36394ca4f80`: allowed 228 / 28 / 28,
  rejected 73 269 / 6 395 / 12 750 (train / val / test).
- `regnet_y_800mf` (timm `regnety_008_tv`, 5.65 M params, 1-channel stem), `pretrained=false`. Phase 1 =
  whole network, `PHASE1_BASELINE` + `lr=0.003, weight_decay=0.5, augment={"spec": {}}`; phase 2 = head only,
  `PHASE2_OVERRIDES` unchanged.
- Final preprocessing and augmentation: `clip_outliers=0` (off), `normalize_wave=none`,
  `normalize_input=per_sample`, `augment={"spec": {}}` (SpecAugment defaults: p 0.5, 2 freq masks ≤ 8 bins,
  2 time masks ≤ 25 frames).
- Budget: 16 two-phase variants (31 runs; the phase-2 LR variant reuses a phase-1 run), seed 42.
- Selection: phase-2 val EER (ties: val ROC-AUC); threshold = val FAR = FRR point, unchanged on test.

## All runs

Phase-2 runs (the phase-1 numbers are in the notebook; they differ by at most 8 false accepts except for the
`global` + `rms` variant, 214 → 165). Error counts are
false accepts / 6 395 (val) or 12 750 (test) and false rejects / 28. Test was computed for every run but
opened only in stage 5; nothing was selected on it.

| step | variant (changes vs `PHASE1_BASELINE`) | val EER | val FA | val FR | test EER | test FA | test FR |
|---|---|---:|---:|---:|---:|---:|---:|
| 0 | baseline | 3.57 % | 228 | 1 | 10.28 % | 441 | 4 |
| A | lr=0.0003 | 10.37 % | 641 | 3 | 18.35 % | 1 059 | 6 |
| A | **lr=0.003** | 3.49 % | 218 | 1 | 7.14 % | 389 | 3 |
| B | lr=0.003, dropout=0.0 | 3.04 % | 161 | 1 | 6.81 % | 265 | 6 |
| B | lr=0.003, dropout=0.4 | 3.57 % | 228 | 1 | 7.14 % | 445 | 6 |
| B | lr=0.003, weight_decay=0.005 | 3.19 % | 179 | 1 | 3.88 % | 294 | 2 |
| B | lr=0.003, weight_decay=0.2 | 0.34 % | 43 | 0 | 6.92 % | 85 | 5 |
| B | **lr=0.003, weight_decay=0.5** | 0.27 % | 34 | 0 | 3.06 % | 93 | 6 |
| C | … + augment spec | **0.23 %** | **30** | **0** | 3.57 % | 70 | 7 |
| C | … + augment background | 3.57 % | 228 | 1 | 6.39 % | 417 | 3 |
| C | … + augment coloured_noise | 4.01 % | 284 | 1 | 14.37 % | 514 | 11 |
| D | … spec + normalize_input=global, normalize_wave=rms | 3.08 % | 165 | 1 | 6.63 % | 258 | 10 |
| D | … spec + phase 2 lr=0.001 | 0.25 % | 32 | 0 | 3.57 % | 70 | 7 |
| 4 | … spec + epochs=90 | 3.57 % | 228 | 1 | 7.14 % | 378 | 3 |
| 4 | … spec + neg_per_pos=32 | 6.65 % | 394 | 2 | 13.39 % | 565 | 10 |
| 4 | … spec + epochs=90, early_stopping_patience=0 | 0.36 % | 46 | 0 | 7.14 % | 72 | 11 |

`…` = `lr=0.003, weight_decay=0.5`. Bold = the winner of its step.

## Figures

![Test FAR / FRR / EER of baseline, runner-up and final](plots/comparison.png)

![Learning curves (phase 1): loss, val EER and gradient norm per epoch](plots/curves.png)

![Final model on test: score histograms, DET curve, errors per group](plots/scores.png)

## Findings

- **Learning rate.** 3e-4 is too slow from scratch (3 of 28 val false rejects); 3e-3 is marginally ahead of
  1e-3 (218 vs 228 val false accepts) and every later step builds on it.
- **Weight decay is the lever; dropout is not.** Dropout 0 / 0.2 / 0.4 moves val false accepts only within
  161–228. Weight decay 0.2 and 0.5 remove the val false reject and cut false accepts to 43 and 34. It does
  not underfit: train EER stays ≤ 0.07 %; what changes is that train loss stops at ~1e-3 instead of collapsing
  to 1e-5 (curves). Most RegNet weights sit before a BatchNorm, so decay there mainly keeps the effective step
  size up; the head, which has no BatchNorm after it, is the one actually shrunk, and its scores are less extreme.
- **Augmentation.** SpecAugment is a tie with no augmentation (30 vs 34 val false accepts). Both additive-noise
  transforms bring the val false reject back (background 228 false accepts, coloured noise 284); the rejected
  clip is a quiet P recording.
- **Preprocessing.** Keeping the level (`global` + `rms`) also brings that false reject back (165 false
  accepts); `per_sample` stays.
- **Phase 2 does not help.** Phase 2 keeps an epoch ≤ 9 of at most 15 and changes at most 8 val false accepts and
  no val false rejects (except `global` + `rms`, where the level is not normalised: 214 → 165): after phase 1 the head's training loss is ~1e-4 and its gradient ~0.
  Head LR 1e-3 instead of 1e-4 ties (32 vs 30). Phase 2 moves neither the ranking nor the threshold.

## Diagnosis and second iteration

- **Baseline: overfits.** Train loss 0.18 → 1e-4 and gradient norm 0.9 → 0.01, while val EER is flat at 2
  missed clips from epoch ~12. Weight decay 0.5 (stage 1) is the fix.
- **lr 3e-3: unstable in the first half.** Val loss jumps between 0.01 and ~1 between epochs, and val EER
  between 4 % and 25 %, until the cosine decay brings the LR down (epoch ~35). It recovers, but it makes the
  kept epoch partly luck.
- **Best config: looks unconverged** (train loss still falling, kept epoch 55 of 60) → `epochs=90`. It stopped
  early at epoch 27 (kept epoch 12): with a longer schedule the LR stays high longer, val EER is spiky in that
  phase, and patience 15 ends the run first. `neg_per_pos=32` stopped the same way (epoch 22). Second
  iteration: `epochs=90` with early stopping off. It is worse (46 vs 30 false accepts); from epoch 75 on it
  settles at 1 false reject (the quiet P recording) again. So the limit is not convergence: trained longer,
  the network memorises the recordings again. `FINAL = BEST`.
- **Errors per group (test, final).** FAR: T 7/7, N 1/28, VoxCeleb 62/12 715. FRR: D 0/7, M 3/7, MS 1/7,
  P 3/7. On val T was 0/7 and FRR 0/28.

## Limitations

- **Few recordings, not few clips.** Allowed val clips come from 6 recordings (D, M, MS one each) and test from
  8; T has one val and two test recordings. Val EER at this level is decided by one or two recordings, so the
  val ranking of the top configs (30 vs 34 vs 43 false accepts) is within noise: on test the runner-up without
  SpecAugment has a lower EER (3.06 % vs 3.57 %).
- **Threshold transfer.** The val threshold (0.102) gives FRR 0/28 on val and 7/28 on test, and all seven
  test T clips (two new T recordings) are accepted, the most confident at 0.998. The model separates the training recordings, not
  the voices; new recordings of known speakers land on either side.
- One clip = 3.6 pp FRR; T has 7 test clips; seed 42 only.

## Reproduce

Run [`notebooks/dnlvtk/regnet_y_800mf/experiments.ipynb`](../../regnet_y_800mf/experiments.ipynb) top to
bottom (finished runs are loaded from `runs/dnlvtk/regnet_y_800mf/`, not retrained). Freeze:
`make freeze RUN=runs/dnlvtk/regnet_y_800mf/regnet_y_800mf_augment-x_dropout0.2_early-stopping-patience5_epochs15_finet_158b45`.
Code commit: `99f784a`.
