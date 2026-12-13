# Understanding the recording dataset

This notebook helps answer: **Is the data balanced? How many different recordings do the
clips represent? How does audio quality vary? What does the model receive?**

It performs descriptive analysis: counts, distributions, audio-level measurements, duplicate
checks, and visual inspection. The notebook works with v2,
v3, v4, or another dataset in the same format. **The findings below cover v2 and
`training_main`** (v2 plus 92,059 invalid VoxCeleb clips; see
[the builder README](../../../src/data_migration/README.md)).

## Terms used here

- A **clip** is a three-second excerpt. Several clips can come from one recording and may overlap.
- A **recording ID** identifies a source recording. Different IDs can still share a room,
  microphone, or session; they are not proof of independent recording conditions.
- **Allowed / 1** means the person may enter; **invalid / 0** means they should be rejected.
  “Invalid” is an access label, not an audio-quality judgment.
- **M, P, MS, D** are four allowed people; **T** is one invalid person. **External N** combines
  40 other invalid speakers, not one person. **VoxCeleb1** (789 speakers) and **VoxCeleb2**
  (1,425 speakers) are the invalid speakers added in `training_main`, taken from YouTube
  interview audio.
- **Training** teaches the model; **validation** helps choose settings; **test** assesses the
  chosen model. Avoid repeatedly using test plots or results to select model settings.

**Important:** “before/after normalization” compares features computed from the **same stored,
already-processed clip**. It does not compare original audio with processed audio. No matched
original v2 recordings were available, so these plots cannot establish how preprocessing
changed v2's audio level. Waveform measurements describe only the stored clips.

**The analysed data is not augmented.** Augmentation (`cfg.augment`, see `src/iml/augment.py`)
is applied on the fly in the training loop, to the training split only, and is never stored in
a dataset. When enabled, it adds room reverb, recorded background noise and synthetic coloured
noise to the waveform, then SpecAugment masks to the spectrogram, with a fresh random version of
each clip in every epoch. This notebook loads clips with `train=False` and no augmentation, so
every figure shows the stored clips exactly as validation and test see them. During training
with augmentation, the model sees noisier and more varied versions of the training clips. In
particular, the recording-condition differences in sections 3, 4, 7 and 9 are partly blurred
during augmented training. They are not blurred in validation or test, or in runs without
augmentation.

## Running the notebook

Open [recordings.ipynb](recordings.ipynb) with the `iml` environment. Select `DATASET_NAME`
in the configuration cell, then run all cells:

```python
DATASET_NAME = "training_dataset_v2"  # or training_dataset_v3 / training_dataset_v4
```

The existing setting also accepts an `IML_EDA_DATASET` environment override; the notebook
prints the actual input path. Absolute dataset paths work too. CSVs determine the labels;
matching provenance files or documented filename conventions supply recording/speaker IDs.

Results are kept separately for each dataset:

```text
notebooks/spdsslg/eda/
  DATA_ANALYSIS.md
  recordings.ipynb
  reports/
    training_dataset_v2/
    training_main/
```

Each report folder contains ten figures (sections 1–9 below, with 9b), summary tables, per-clip measurements,
`observations.md`, and metadata recording the settings, software versions, seed, and input
checksum. The checksum confirms that input data stayed unchanged. The v2 PNG figures and
`observations.md` are included as the example report. Other reports are generated locally;
JSON metadata and CSV files are also ignored. Tables and per-clip measurements are displayed in
the notebook. Figure links in sections 1–5 point to the v2 example report, and in sections 6–9
to the `training_main` report, which you generate by running the notebook with
`DATASET_NAME = "training_main"` (about 6 minutes, about 1.5 GB of RAM).

## v2 at a glance

| Split | Allowed clips | Invalid clips | Total |
|---|---:|---:|---:|
| Training | 228 | 285 | 513 |
| Validation | 28 | 35 | 63 |
| Test | 28 | 35 | 63 |
| **All data** | **284** | **355** | **639** |

The split is approximately **80% / 10% / 10%**. These 639 clips come from **259 recording IDs**:
52 for allowed people and 207 for invalid people.

## training_main at a glance

| Split | Allowed clips | Invalid clips | Total | Invalid per allowed |
|---|---:|---:|---:|---:|
| Training | 228 | 73,269 | 73,497 | 321 |
| Validation | 28 | 6,395 | 6,423 | 228 |
| Test | 28 | 12,750 | 12,778 | 455 |
| **All data** | **284** | **92,414** | **92,698** | **325** |

All 639 v2 clips are kept unchanged, with their labels and splits. The 92,059 added clips are
all invalid and come from 40,121 VoxCeleb recordings of 2,214 speakers. Each VoxCeleb speaker
is in one split only. In total, **40,380 recording IDs**; the allowed class still has the same
**52 recording IDs** as in v2.

**How training uses these splits.** The library's two-phase fine-tuning
(`src/iml/train.py`, `src/iml/imbalance.py`) uses the data like this:

| | What trains | Training data |
|---|---|---|
| **Phase 1:** ordinary `fit` | The whole network | **The full imbalanced train split** (228 vs 73,269), shuffled, without resampling. Imbalance is handled only in the loss: `class_weight=balanced`, `loss=focal` or `loss=soft_f1` |
| **Phase 2:** `fit(..., finetune_from=...)`, optional | Only the classification head | `balanced_subset`: all 228 allowed clips plus 228 invalid clips drawn at random |

Validation and test are never resampled, so FAR/FRR are measured on their natural ratios. The
counts above are therefore exactly what phase 1, validation and test use. Phase 2 draws its 228
invalid clips uniformly from 73,269, so on average it contains **about 0.2 clips of T** and
**about 0.7 of External N**; the other ~227 are VoxCeleb.

## Reading the figures

### 1. Class and group counts

[Open the figure](reports/training_dataset_v2/dataset_composition.png).

**Left:** bars count allowed/invalid clips in each split. **Right:** each bar represents a
person or source group; its colors show the training, validation, and test portions.

**v2 insight:** all splits have 1.25 invalid clips per allowed clip, a modest imbalance.
Every local person contributes 71 clips: 57 training, seven validation, seven test.
External N contributes 284 clips from 40 people. Equal clip counts for the allowed people
hide unequal recording variety, shown next.

**training_main insight:** the imbalance is extreme. The allowed class is **0.3%** of the
training split: 321 invalid clips per allowed clip in training, 228 in validation and 455 in
test. On the linear axis, the allowed bars and every group except VoxCeleb are invisible,
which is itself the finding. VoxCeleb is **99.6% of the invalid training clips** (72,984 of
73,269); T (57) and External N (228) are a tiny minority of the negatives. Always answering
"invalid" would be 99.7% accurate, so compare models by FAR/FRR/EER, not accuracy. A threshold
chosen on validation is applied to a test set with twice as many negatives per positive.

### 2. Recording counts and the staircase graph

[Open the figure](reports/training_dataset_v2/recording_groups.png).

**Left:** bars count recording IDs rather than clips. **Right:** each staircase answers:
**“What percentage of this group's recordings have this many clips or fewer?”**

Choose a clip count on the horizontal axis, move up to a colored line, and read the percentage.
In older outputs labelled 0–1, 0.4 means 40%.

For **D**, the line reaches **40% at seven clips**: two of five recordings contribute seven
clips each. It stays flat until 19, then reaches 100%: the remaining three recordings each
contribute 19 clips. A flat section means no recordings have clip counts in that interval;
it is not a gap in recording time.

The percentage counts **recordings**, not clips. Those two seven-clip recordings are 40% of
D's recordings but contribute only 14/71, about 20%, of D's clips. Curves farther right mean
more excerpts per recording, not better model accuracy or audio quality.

| Person/source | Recording IDs | Largest number of clips from one recording |
|---|---:|---:|
| M | 12 | 13 |
| P | 30 | 6 |
| MS | 5 | 20 |
| D | 5 | 19 |
| T | 13 | 10 |
| External N | 194 | 6 |

**v2 insight:** P's 71 clips span 30 recordings, while D's and MS's each span only five.
Their equal clip counts therefore represent very different amounts of recording variety.
Closely related excerpts provide less independent evidence than the clip count suggests.

**training_main insight:** the allowed and T rows are unchanged from v2. VoxCeleb adds the
opposite pattern: **13,730 VoxCeleb1 and 26,391 VoxCeleb2 recordings**, mostly short. The
median recording gives 2 clips and 41–47% give exactly one (at most 42 and 48). The negatives
therefore cover thousands of speakers and sessions, while the 284 allowed clips still come from
52 recordings. Training reuses audio heavily: **37,908 overlapping adjacent clip pairs**
(1.5-second hop); validation and test use a 3-second hop and have none. The summed 3,675
training minutes are not independent audio.

### 3. Audio levels and quality checks

[Open the figure](reports/training_dataset_v2/waveform_quality.png).

In each box plot, the line is the middle value and the box contains the middle half of the
clips. Dots mark values farther from the main range; they are not automatically bad audio.

- **Typical waveform level (RMS):** average signal strength. In dBFS, −16 is stronger than
  −26. This measures the stored digital signal, not perceived loudness or how loudly someone spoke.
- **Peaks:** the strongest moment in each clip. Zero dBFS is the digital ceiling.
- **Low-energy frames:** the fraction of short intervals below a fixed −45 dBFS threshold.
  It describes low-level audio; it is not a reliable silence/speech percentage.
- **PCM-limit samples:** the percentage of clips containing samples exactly at the digital
  minimum/maximum. These are inspection flags, not proof of audible clipping.

**v2 insights:** T has the highest median RMS (−16.3 dBFS), and M the lowest (−26.5 dBFS),
a **10.2 dB difference**. T also has fewer low-energy frames: median 3.3%, versus M's 20.7%.
Voice, microphone distance, background sound, and recording settings could all contribute.

**33/639 clips** contain PCM-limit samples: T has 18, M eight, P six, D one. That includes
about 25% of T's clips. Listen to these before deciding whether anything needs fixing.
These differences between stored groups do not establish a pre/post-processing level change.

**training_main insights:** median RMS is −26.9 dBFS for VoxCeleb1 and −25.3 for VoxCeleb2,
close to M (−26.5) and External N (−23.9), so the negatives are not simply quieter or louder.
They are much more varied, though: VoxCeleb ranges from about −43 to −6 dBFS, while each of our
own groups stays within a few dB. **PCM-limit hits occur almost only in our own recordings:**
361 clips overall, of which 33 are the v2 clips above (about 25% of T's, 11% of M's, 8% of P's,
1% of D's), against 328 of the 92,059 VoxCeleb clips (0.36%). That is a recording-chain trait,
not a voice trait, and the shortcut probe (section 9) uses it.

### 4. Frequency profiles before and after input normalization

[Open the figure](reports/training_dataset_v2/spectral_profiles.png).

Lines summarize the strength of different frequency ranges. Low mel-band numbers represent
lower frequencies; high numbers represent higher frequencies. Each line is a group's median
profile. Shading covers the middle half of its clip profiles, not a confidence interval.

**Left:** log-mel features before normalization. **Right:** the same features rescaled to a
common numerical reference. The vertical units differ, so heights cannot be compared directly
as an audio-level change. No waveform is altered.

**v2 insights:** T's unnormalized profile is generally above M's, consistent with their signal
levels. Normalization brings the curves closer, but D still has relatively weak upper-frequency
content. It reduces broad scale differences without making all groups identical or removing
noise. The plots cannot tell whether remaining differences come from voices or recording
conditions, or whether the model uses them. But knowing our data, it is reasonable to assume that the difference comes not from voices but from recording conditions.

**training_main insights:** VoxCeleb1 and VoxCeleb2 have almost identical profiles, so the two
corpora behave as one source. Their curves lie in the middle of our groups before normalization
and blend with them after it. D remains the clear outlier: its energy falls steeply above about
band 40 and ends about 20 dB below every other group, and it is still the lowest in the upper
bands after normalization, so the model receives this difference. Normalization removes most
overall loudness; what remains is spectral shape (tilt, high-frequency content), which is where
recording-chain differences show.

### 5. Waveforms and model inputs

[Open the figure](reports/training_dataset_v2/waveforms_and_model_inputs.png).

Each row shows a clip close to its group's median signal level, identified in the notebook.
**Left:** amplitude over three seconds. **Middle:** the spectrogram before input normalization.
**Right:** the normalized spectrogram supplied to the model. Time runs left to right; frequency
bands run bottom to top. Lighter areas indicate stronger values within that panel's scale.

**v2 insight:** T's example has stronger waveform excursions than M's, consistent with the
all-clip statistics. Both spectrogram columns retain gaps and frequency patterns: normalization
rescales features rather than cleaning audio. Their units differ, so brightness cannot measure
a loudness change. These are representative examples, not every clip in each group.

**training_main insight:** the VoxCeleb examples look like ordinary speech with clear harmonics
and are not visibly degraded, so the new negatives are not trivially "bad audio". D's example
shows an empty upper half of the spectrogram, matching section 4. Use sections 3, 4 and 7 for
statements about whole groups.

Pictures share fixed color limits within each mode: raw log-mel uses −80 to 40 dB,
`global` uses −1 to 2 (the same dB range after its scaling), and `per_sample` uses −3 to 5.
This makes colors comparable across images and datasets using the same mode. Values outside
these ranges use the endpoint colors; the underlying tensors are unchanged. Different modes
still use different units, so colors are not directly comparable between modes.

## Separation and shortcut checks (figures 6–9)

These four figures were added for `training_main`, where 2,214 VoxCeleb speakers make class
counts alone uninformative. They work for every dataset. The v2 example report predates them, so
it has no PNGs for them; the v2 numbers quoted below come from running the current notebook on v2.

Figures 6 and 8 use one compact description per clip: for each mel band, the time mean and
spread of the normalized model input (160 numbers, standardized). It mixes voice and channel.

### 6. Speaker and near-duplicate leakage

[Open the figure](reports/training_main/split_leakage.png).

**Left:** the share of each group's speakers that appear in one, two, or all three splits.
External speakers should sit in one split. The allowed people and T are in all three by design:
the task is to recognise these same people. **Right:** each validation/test clip's distance to
its closest training clip. The grey histogram shows distances between training clips of one
recording that share half their audio, as a reference. Held-out clips closer than 95% of those
pairs (dashed line) are listed as suspected near duplicates; `held_out_nearest_train.csv` keeps
every clip's nearest training clip.

**v2 insight:** 37 of the 40 External N speakers appear in more than one split. The v2 split
separates recordings, not external speakers. Held-out distances overlap the half-overlap
reference; none pile up near zero.

**training_main insight:** the new data is clean. **All 2,214 VoxCeleb speakers are in exactly
one split**, no recording crosses splits, and there are no exact waveform duplicates. Only
**1 of 19,201 held-out clips** (one External N test clip) is flagged as a near duplicate. The
inherited External N issue remains: test FAR on External N can be slightly optimistic. Those are
28 of the 12,750 invalid test clips, so the effect on overall FAR is negligible, but it is worth
one sentence in the report. Held-out allowed clips sit slightly closer to training than invalid
clips do; that is expected because the same four people are in training, and it is not leakage.

### 7. Recording-channel features

[Open the figure](reports/training_main/channel_features.png).

Violins (distribution shapes with the median line) of three channel descriptors per group.
**Bandwidth:** the frequency below which 99% of the energy of the louder half of the frames
lies; codecs and microphones cap it. **Level range:** 95th minus 10th percentile of 20 ms frame
levels, a rough SNR estimate rather than a calibrated one. **Spectral flatness:** near 0 for
tonal speech, closer to 1 for noise-like audio. Groups that separate here can be told apart
without listening to the voice.

**v2 insight:** D stands out on its own: median bandwidth under 1 kHz and flatness 30–60× below
the other groups, which points to heavy low-pass filtering or a very different recording chain.

| Group | Median bandwidth (Hz) | Median level range (dB) | Median flatness |
|---|---:|---:|---:|
| M | 2,375 | 33.4 | 0.0006 |
| P | 2,000 | 28.9 | 0.0010 |
| MS | 1,844 | 33.0 | 0.0007 |
| D | 844 | 31.2 | 0.00002 |
| T | 3,063 | 25.5 | 0.0013 |
| External N | 3,422 | 31.7 | 0.0013 |
| VoxCeleb1 | 3,094 | 25.4 | 0.0022 |
| VoxCeleb2 | 2,781 | 25.1 | 0.0019 |

**training_main insight:** the allowed people differ systematically from VoxCeleb: narrower
bandwidth (0.8–2.4 kHz against about 3 kHz), a quieter background (level range 29–33 dB
against 25 dB) and lower flatness (0.0006–0.0010 against about 0.002). D is about 100× below
VoxCeleb in flatness. **T sits with VoxCeleb, not with the allowed people**, on all three
measures. That makes T the hardest and fairest negative: it is the only one that cannot be
rejected by recording conditions alone.

### 8. t-SNE map

[Open the figure](reports/training_main/feature_map_tsne.png).

The same sampled clips (at most 2,000 per group) placed so that similar clips are close
together. **Left:** coloured by class. **Right:** coloured by group. Islands that follow groups
rather than people show how much of the structure is recording source. t-SNE preserves
neighbourhoods only: gaps and island sizes carry no meaning.

**v2 insight:** D forms an isolated island; M and MS form their own regions, while P and T mix.

**training_main insight:** 4,639 clips are mapped. **VoxCeleb1 and VoxCeleb2 mix completely**,
confirming that they are one source in practice. D is still an isolated island at the edge of
the map, and M and MS form small clusters, while P and T are scattered among the VoxCeleb
points. Allowed clips do not form one "allowed" region: the structure follows individual people
and their recording conditions, so a model has to learn each allowed person separately.

### 9. Shortcut probe

[Open the figure](reports/training_main/shortcut_probe.png).

A logistic regression sees only 7 level and channel numbers per clip (RMS, peak, low-energy
fraction, PCM-limit fraction, bandwidth, level range, flatness: sections 3 and 7) and predicts
`allowed`. It sees no spectrogram, so it has almost no voice information. Folds hold out whole
speakers, so each allowed person is scored by a model that never saw them. No CNN is trained and
no fine-tuning is involved: it measures the data, not our models.

**Left:** ROC curves for all allowed clips against each invalid group. AUC is the probability
that a random allowed clip scores higher than a random invalid clip (0.5 = chance, 1 = perfect).
**Right:** the probe's weights on standardized features; positive values push towards allowed.

**v2 insight:** AUC 0.73 overall: 0.77 against External N but only 0.56 against T, who was
recorded under conditions like ours. Recording conditions alone partly reveal the label.

| Allowed vs | AUC in training_main |
|---|---:|
| All invalid | **0.873** |
| VoxCeleb1 | 0.892 |
| VoxCeleb2 | 0.863 |
| External N | 0.735 |
| T | **0.550** |

**training_main insights:** with only these 7 numbers, the probe ranks a random allowed clip
above a random VoxCeleb clip about 87% of the time. It does that for people it never saw, so it
is not recognising M or P: it picks up what our recordings have in common (home microphones and
rooms) compared with YouTube interview audio. **Against T it is near chance (0.55).** T was
recorded under conditions like ours, and when recording conditions match, the cue disappears.
The weights agree with sections 3 and 7: higher peaks, a quieter background and PCM-limit hits
push towards allowed; higher flatness, wider bandwidth and higher RMS push towards invalid.

What the probe does **not** show:

- **It does not show that our CNNs use this shortcut**, only that the information is there to
  use. A CNN sees the full spectrogram, so it has even more channel detail available than these
  7 numbers. The probe is a lower bound on how much the recording source gives away.
- **It is not a usable classifier on its own.** AUC averages over all thresholds. At the strict
  thresholds an intercom needs (accepting only about 1–5% of invalid clips), the probe accepts
  only part of the allowed clips. The real risk is a model that leans on this cue for part of
  its decision.
- **The features are not purely about the recording channel.** Loudness and flatness also depend
  somewhat on voice and speaking style. Holding out whole speakers limits that, but does not
  remove it.

**How to check whether a trained model uses the shortcut:** report test FAR separately for each
negative group rather than one number. If FAR on **T** is much higher than FAR on **VoxCeleb**,
the model rejects VoxCeleb clips for how they were recorded, not for who is speaking. T has only
7 test clips, so that number will be noisy. Comparing runs with and without `cfg.augment` (noise
and reverb) also helps, since augmentation should weaken the channel cue. The probe itself was
measured on unaugmented clips (see the note at the top), so it describes the data before
augmentation, which is also what validation and test contain.

#### 9b. Shortcut probe on augmented training clips

[Open the figure](reports/training_main/shortcut_probe_augmented.png).

The same probe, rerun on training clips augmented in memory with the training code
(`iml.augment.Augmenter`), to see whether augmentation hides the recording-condition cue. It
uses the training split: all clips of the small groups and a fixed sample of 8,000 clips from
each VoxCeleb corpus. There are three conditions:

- **Stored:** the same clips without augmentation (the reference).
- **Default augmentation:** reverb, background noise and coloured noise with their default
  probabilities (20%, 30%, 30%), as a training run with these transforms enabled would see them.
- **Every clip augmented:** all three with probability 1, the most these transforms can remove.

**Left:** AUC per negative group and condition. **Right:** the overall ROC curve per condition.
SpecAugment acts on the spectrogram rather than the waveform, so it is not covered.

| Allowed vs | Stored | Default augmentation | Every clip augmented |
|---|---:|---:|---:|
| T | 0.54 | 0.54 | 0.44 |
| External N | 0.76 | 0.74 | 0.71 |
| VoxCeleb1 | 0.89 | 0.84 | 0.80 |
| VoxCeleb2 | 0.85 | 0.79 | 0.74 |
| **All invalid** | **0.87** | **0.81** | **0.76** |

**training_main insights:** augmentation **weakens the cue but does not remove it**. With the
default probabilities, the overall AUC drops from 0.87 to 0.81. Even when every clip is
augmented, the probe still separates the allowed people from VoxCeleb with AUC 0.74–0.80. The
added noise and reverb are drawn the same way for both classes, so they blur the differences
without erasing what lies underneath, such as D's narrow bandwidth. Against T, the probe stays
at chance; 0.44 with every clip augmented is within the noise of 57 T clips, not a real
reversal. The ROC curves show that the drop also holds at the strict thresholds on the left.

Two limits apply. Validation and test are never augmented, so the cue is still fully present at
evaluation time: a lower AUC here means the cue is less reliable during training, which makes
the model less likely to rely on it, not that it is gone. And the probe sees only 7 summary
numbers; a CNN can find cues these numbers miss. If the cue needs to be weakened further,
transforms that target it directly would help more than more noise: random band-limiting or
equalisation (against the bandwidth and flatness differences) and random gain (against the
level and peak differences). The current augmentation code has neither.

A possible wording for the report: *"Recording conditions alone partly separate the allowed
speakers from VoxCeleb negatives (AUC 0.87), but not from T, who was recorded under similar
conditions (AUC 0.55). Models trained on this data may partly exploit this, so we report FAR
separately for each negative group."*

## General observations from v2

- **Recording coverage is uneven.** The four allowed people have 284 clips but only 52 recording
  IDs, particularly few for D and MS. New independent sessions would add variation that repeated
  crops cannot supply.
- **Validation has limited independent evidence.** Its 28 allowed clips come from six recording
  IDs: one each for M/MS/D and three for P. One additional false rejection moves its rejection
  error rate by about 3.6 percentage points; one false acceptance moves its acceptance error
  rate by about 2.9 points.
- **Training reuses audio.** There are 148 overlapping adjacent clip pairs within training
  recordings, and none in validation/test by their known offsets. The summed 31.95 minutes
  of clips are not 31.95 minutes of independent source audio.
- **Basic separation checks pass.** No recording ID crosses splits, and no clips have identical
  waveform hashes. Similar excerpts, shared sessions, or shared recording conditions remain possible.
- **Visible differences may offer shortcuts.** The model could learn recording conditions as
  well as voice characteristics. These plots identify that possibility and we need to account for it!

## General observations from training_main

- **The imbalance is extreme and phase 1 trains on it as is.** 1:321 in training and 1:455 in
  test. Report FAR/FRR/EER, not accuracy, and keep the different validation/test ratios in mind
  when moving a threshold from one to the other.
- **The new data is cleanly split.** No VoxCeleb speaker, recording or exact duplicate crosses
  splits, and only 1 of 19,201 held-out clips looks like a near duplicate. Only the 37 inherited
  External N speakers cross splits.
- **The allowed class did not grow.** It is still 284 clips from 52 recordings (MS and D from
  5 each), against negatives from more than 40,000 recordings. The model sees thousands of
  different negative sessions but very little variation in the allowed people.
- **Recording conditions partly reveal the label.** Channel features alone separate the allowed
  people from VoxCeleb (probe AUC 0.87) but not from T (0.55). D is the most extreme case.
- **T is the decisive negative, and it is nearly absent.** It is the only negative recorded like
  the allowed people, yet it is 57 of 73,269 training negatives and on average about 0.2 of the
  228 negatives in the phase-2 balanced subset. Report FAR on T separately.