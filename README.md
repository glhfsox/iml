# IML voice intercom (speaker verification on spectrograms)

The task comes from the course project (`2026_2027_IML_project_descr.pdf`). It is binary: class 1 = allowed
person, class 0 = not allowed. The input is the log-mel spectrogram of a 3 s clip, the models are CNNs, and the
metrics are FAR / FRR / EER on train, val and test.

**Milestone 2:** every member trains one architecture from scratch, in two phases, following
[docs/milestone2/TRAINING_PROTOCOL.md](docs/milestone2/TRAINING_PROTOCOL.md).

## Setup

```bash
uv sync --group dev          # + --group data for iml-data build from raw audio
uv run pytest tests          # fast tests only (config, data contract, metrics, sampler, report)
uv run python -c "import torch; print(torch.cuda.is_available(), torch.version.hip)"
```

On the AMD server PyTorch runs through HIP but calls the device `cuda`. `get_device()` picks it, and AMP
works as on NVIDIA.

## Where things are

```
src/iml/            shared library, imported by notebooks: config, data, models, train loop (fit), report, CLIs
notebooks/<member>/ your work: <arch>/experiments.ipynb + reports/<arch>/ (README + plots)
notebooks/_template/ copy this to start (architecture/ = protocol notebook, reports/ = report skeleton)
docs/milestone2/    the training protocol
app/                production side: one frozen model classifies a recording (app/models/README.md)
data/               datasets (gitignored); runs/ = run folders (gitignored)
tests/              fast pytest; models are checked by real GPU runs, not by tests
```

## Data

- **Training dataset:** `data/training_main`. It holds the team recordings of `training_dataset_v2` plus VoxCeleb
  rejected speakers, split by speaker.
- **Format:** [DATA_CONTRACT.md](DATA_CONTRACT.md) (`train/val/test.csv` with `path,allowed` + int16 `.npy` clips).
  Check a dataset with `uv run iml-data validate data/training_main`.
- **Augmentation** (`cfg.augment`, train split only, off by default): SpecAugment, coloured noise, background
  noise and reverb, applied on the fly. The last two need the noise / room-impulse banks:
  `uv run iml-data augment-banks`. See "Training-time augmentation" in [DATA_CONTRACT.md](DATA_CONTRACT.md).
- `data/our_voices` (enrollment banks) and `data/sv_*` (speaker-embedding manifests) use other formats and are
  not training input.

## Training

In a notebook, start from the template and follow the protocol:

```python
from iml import ExperimentConfig, PHASE1_BASELINE, two_phase, results_table
cfg = ExperimentConfig(model="resnet18", member="<you>", topic="resnet18", **PHASE1_BASELINE)
phase1, phase2 = two_phase(cfg, "data/training_main")   # cached: finished runs are loaded, not retrained
results_table([phase1, phase2])
```

Headless, e.g. in tmux on the server (`make configs` writes the per-model baseline JSONs):

```bash
uv run iml-train --config app/models/configs/resnet18.json --data data/training_main --member <you> --topic x --set lr=3e-4
uv run iml-sweep --config app/models/configs/resnet18.json --grid grid.json --data data/training_main --member <you> --topic x
uv run iml-compare runs/<you>/x                      # table.csv + loss.png + val_metrics.png
```

Every run writes `runs/<member>/<topic>/<model>_<changed fields>_<hash>/`, containing:
- `config.json`, `data.json` (dataset sha1);
- `metrics.json` (per split, at the val FAR = FRR threshold);
- `history.csv`, `loss.png`, `metrics.png`;
- `best.pt` (lowest val EER), `last.pt`;
- `predictions_<split>.npz`, `model.onnx`.

A finished folder is reused, never retrained (`--overwrite` / `overwrite=True` to redo). A finished folder trained
on other data raises an error instead of being reused.

When `MLFLOW_TRACKING_URI` is set, `fit` logs the val/test quality metrics to MLflow (`make mlflow-up` on the
server).

## Server, weights, demo

```bash
make sync SERVER=<host>            # push code (no data, runs, venv); make pull-runs SERVER=<host> fetches runs/
make init-models                   # ImageNet-initialised model.onnx per architecture (the app works without training)
make freeze RUN=runs/<member>/<arch>/<run>   # ship a trained run as app/models/speaker_verification/<model>/model.onnx
uv run python -m app.main --model resnet18 --wav recording.wav
```

Weights (`*.pt`, `*.onnx`) are not in git. Model targets live in `app/models/Makefile`. To build your own
CNN from blocks (`model="custom"`), see [src/iml/models/README.md](src/iml/models/README.md).
