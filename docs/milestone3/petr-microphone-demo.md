# Voice intercom microphone test

**Result — 1 accepted, 2 rejected. The closest enrolled speaker was `P` in all 3 clips.**

## Setup

- Demo tested on 19 December 2026 using the triplet-loss ResNet-34 from `main` at commit `39b7391`.
- One 14.88-second recording of enrolled speaker `P`, captured with a Mac microphone and split into three consecutive, non-overlapping 4.96-second WAV files.
- Each WAV was submitted separately through the Streamlit **File** tab at the default validation threshold shown as **0.645**. All three produced a decision.

## Results

| Time in original recording | Similarity score | Closest speaker | Decision |
| --- | ---: | --- | --- |
| 0.00–4.96 s | 0.785 | `P` | ALLOWED |
| 4.96–9.92 s | 0.549 | `P` | NOT ALLOWED |
| 9.92–14.88 s | 0.075 | `P` | NOT ALLOWED |

The demo ranked `P` first for every clip. Two scores fell below the threshold, so the demo rejected both clips from the enrolled speaker. These counts describe three clips from a single microphone recording.
