# <Architecture>: from-scratch two-phase training

<!-- Skeleton for the milestone-2 report (docs/milestone2/TRAINING_PROTOCOL.md, Deliverable).
     Copy to notebooks/<member>/reports/<arch>/README.md. At most 2 pages: the tables are the report,
     keep the text short. Numbers come from the
     notebook's printed tables; figures from its PLOTS folder. Delete these comments. -->

## Summary

- **Final model:** `<run name of the phase-2 run>`, chosen by mean phase-2 val EER over 3 seeds.
- **Test (mean ± std over 3 seeds):** EER x.x ± x.x %, FAR x.x ± x.x %, FRR x.x ± x.x %
  (chosen seed: FAR k/n, FRR k/n).
- **Main finding:** <one sentence>.

## Setup

- Dataset `data/training_main`, sha1 `<data.json sha1>`: allowed 228 / 28 / 28, rejected
  73 269 / 6 395 / 12 750 (train / val / test).
- `<model>`, `pretrained=false`, two phases: phase 1 = whole network, `PHASE1_BASELINE` +
  `<overrides>`; phase 2 = head only, `PHASE2_OVERRIDES` + `<overrides>`.
- Final preprocessing and augmentation: `clip_outliers=<...>`, `normalize_wave=<...>`,
  `normalize_input=<...>`, `augment=<... or off>`.
- Budget: <N> two-phase runs, seeds 42 / 7 / 123 for every config in a conclusion.
- Selection: phase-2 val EER (ties: val ROC-AUC); threshold = val FAR = FRR point, unchanged on test.

## All runs

<!-- Paste `markdown_table(...)` from the notebook's last cell: every variant, both phases. -->

| variant | phase | seeds | val EER | val FAR | val FRR | test EER | test FAR | test FRR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|

## Figures

![Test FAR / FRR / EER of baseline, stage-2 best and final, mean ± std over seeds](plots/comparison.png)

![Learning curves: loss, val EER and gradient norm per epoch](plots/curves.png)

![Final model on test: score histograms, DET curve, errors per group](plots/scores.png)

## Findings

<!-- One or two sentences per thing you varied (optimizer, LR, regularisation, preprocessing and
     augmentation, ...), each with numbers and the baseline's seed std next to the difference. -->

## Diagnosis and second iteration

<!-- Symptom → what you checked → hypothesis → the one change you made → result on val (3 seeds).
     Also: did phase 2 help over phase 1, or only move the threshold? FAR on T vs VoxCeleb. -->

## Limitations

<!-- 28 allowed clips per val/test split: one clip = 3.6 pp FRR; T has 7 test clips; anything else. -->

## Reproduce

Run `notebooks/<member>/<arch>/experiments.ipynb` top to bottom (finished runs are loaded from
`runs/<member>/<arch>/`, not retrained). Code commit: `<sha>`.
