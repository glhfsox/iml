### Observations: training_main

- **92698 clips**, **40380 recording IDs**, and **2259 inferred/metadata speaker IDs**. Identifiers use clip_provenance.csv, verified against manifest paths and labels.
- Allowed-class clips cover **52 recording IDs**, including **6** in validation. Correlated excerpts mean clip count overstates independent evidence.
- **0 recording IDs cross splits**. There are **0 exact waveform duplicate groups**, with **0** crossing splits. These checks do not establish absence of acoustic near duplicates or shared sessions.
- **361 clips** contain int16 PCM-limit samples. This does not prove analog clipping or rule out other distortion.
- Median RMS spans **10.6 dB** across displayed groups (VoxCeleb1: -26.9 dBFS; T: -16.3 dBFS). Voice and recording conditions may both contribute.
- **37 external speakers** appear in more than one split. **1 of 19201 validation/test clips** are closer to a training clip than 95% of half-overlapping training pairs are (suspected near duplicates).
- Shortcut probe (channel/level features only, speaker-held-out folds): out-of-fold AUC **0.873** for allowed vs all invalid; vs T: 0.55, vs External N: 0.74, vs VoxCeleb1: 0.89, vs VoxCeleb2: 0.86. Values well above 0.5 mean recording conditions alone carry label information.
- Shortcut probe on augmented training clips (allowed vs all invalid): AUC **0.87 → 0.81 → 0.76** (Stored → Default augmentation → Every clip augmented).
- Features for all **92698 clips** use the shared loader and normalization, with shape **80 × 301**. Normalization changes feature scale; it does not denoise waveforms.
- Dataset fingerprint unchanged: `97305fb186bf7908636767210487c36394ca4f80`. No waveform, class label, or split was modified.
