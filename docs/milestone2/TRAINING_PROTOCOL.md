# Milestone 2: training protocol

Each of us trains one architecture **from scratch** (`pretrained=false`) on `data/training_main`. The stored
clips and the two-phase scheme are fixed; the rest is your choice: preprocessing, augmentation, hyper-parameters,
optimizer. Work in a copy of
[`notebooks/_template/architecture/experiments.ipynb`](../../notebooks/_template/architecture/experiments.ipynb);
its cells follow the stages below.

## Two phases

Train has 228 allowed clips against 73 269 rejected ones, so every variant is trained in two phases by
`two_phase(cfg, data)`:

1. **Phase 1: the whole network, plain CE.** Each epoch = all allowed clips + 16× fresh random rejected clips (`neg_per_pos=16`).
2. **Phase 2: the head only**, starting from phase 1's `best.pt`. Each epoch is balanced, again with fresh rejected
   clips (`neg_per_pos=1`). Phase 2 is the model we ship.

Start from `PHASE1_BASELINE`; `PHASE2_OVERRIDES` is applied for you (both in `src/iml/config.py`).

## Preprocessing and augmentation

The clips on disk are raw 3 s excerpts: the dataset holds nothing normalised or augmented. Both happen at run time
from the config (the frozen model's app applies the same preprocessing), so you choose them yourself, like any
other hyper-parameter:

- `clip_outliers` (baseline 0 = off): clamps the samples of a clip to its mean ± that many standard deviations.
  Every split. On our clips 6 clamps about 0.02 % of the samples (clicks, overloads), 4 about 0.5 % (vowel peaks
  too).
- `normalize_wave`: `none` (baseline) / `peak` / `rms`, the level of the waveform. Every split. Only with
  `normalize_input=global` or `none`: a gain shifts the log-mel by a constant, which `per_sample` removes, so
  the config rejects that combination.
- `normalize_input`: `per_sample` (baseline) / `global` / `none`, the log-mel itself. Every split.
- `augment` (baseline `{}` = off): train split only, a fresh random version of each clip every epoch. Transforms
  `reverb`, `background`, `coloured_noise`, `spec`, each with a probability `p` and its own settings, e.g.
  `augment={"spec": {}, "background": {"p": 0.5, "snr_db": [5, 20]}}`. Defaults are `AUGMENT_DEFAULTS` in
  `src/iml/config.py`, the code is `src/iml/augment.py`. `background` and `reverb` need the banks once:
  `uv run iml-data augment-banks` (see DATA_CONTRACT.md).

Compare these choices on val like every other config and state the final ones in the report.

## Rules

- **Choose on val only.** Pick by the mean phase-2 val EER over seeds. Open test in stage 5 only.
- **Seeds 42 / 7 / 123** for every config you draw a conclusion from. A difference smaller than the baseline's seed
  std is not a difference.
- **Report FAR / FRR / EER** with counts (val and test have only 28 allowed clips: 1 clip = 3.6 pp). For the final
  model also report errors per group (FAR on T / N / VoxCeleb, FRR per speaker).
- **Every run you tried goes into the report.** All architectures get the same budget: about 30 two-phase runs.

## Stages

0. **Baseline** on 3 seeds.
1. **Explore** (seed 42). What you vary, the values and the order are up to you: the optimizer and its settings
   (`lr`, `momentum`, `weight_decay`), `scheduler` / `warmup_epochs`, `dropout`, `init`, `batch_size`,
   `neg_per_pos`, `mc_dropout_samples` (evaluation only), preprocessing and augmentation, the phase-2 settings.
   Change one thing at a time against your current best, otherwise the table cannot tell what helped.
2. **Seeds** for the best config and the runner-up; read the learning curves (loss, val EER, grad norm).
3. **Analysis** of the val-chosen run: score histograms, DET curve, errors per group, the most confident errors.
4. **Diagnosis**: what the curves and the analysis show (never learns, underfits, overfits, unstable), then one
   change per hypothesis, on 3 seeds.
5. **Final config on 3 seeds**, then open test. Freeze the chosen phase-2 run with `make freeze RUN=...`.

## Deliverable: the PR to main

- A short report, `notebooks/<member>/reports/<arch>/README.md`, from
  [the skeleton](../../notebooks/_template/reports/architecture/README.md), at most 2 pages. Its core is the
  comparison tables: every config you tried with its metrics. Keep the text to a few sentences per finding.
- `plots/comparison.png`, `curves.png`, `scores.png`, written by the notebook.
- The notebook itself, with outputs cleared.

## Assignment

One architecture each; what you try on it is up to you (stage 1).

| member | architecture |
|---|---|
| petr | resnet18 |
| michal | convnext_tiny |
| dnlvtk | regnet_y_800mf |
| spdsslg | efficientnetv2_s |
| TBD | resnest26d |
