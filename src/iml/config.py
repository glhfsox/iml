"""Single experiment configuration object shared by notebooks, scripts and the app.

Every knob that an experiment may vary lives here, so that a run is fully described by
one JSON file and its folder name is derived from the *differences* from the defaults.
"""

from __future__ import annotations

import copy
import hashlib
import json
import warnings
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

MODEL_NAMES = (
    "resnet18",
    "efficientnetv2_s",
    "convnext_tiny",
    "resnest26d",
    "regnet_y_800mf",
    "custom",
)

# Architecture knobs of the old hand-written models; old checkpoints may still carry them.
_LEGACY_KEYS = {"width", "depth", "bn_position", "activation"}

LOSSES = ("ce", "focal", "soft_f1")  # iml.imbalance.criterion

# Fields that do not change the experiment itself and are excluded from the run name/hash.
_BOOKKEEPING = {"member", "topic", "tags", "notes", "num_workers", "export_onnx"}

# Fields added after runs existed: hashed only when changed, so older run folders keep their names.
_HASHED_IF_SET = {
    "loss",
    "focal_gamma",
    "finetune_from",
    "neg_per_pos",
    "warmup_epochs",
    "clip_outliers",
    "normalize_wave",
}

# Training-time augmentation (``cfg.augment``, applied by ``iml.augment.Augmenter``). A transform
# is on when its name is a key of ``cfg.augment``; its settings are these defaults, overridden by
# the keys given, e.g. ``{"spec": {}, "background": {"snr_db": [5, 20]}}``. ``p`` is the
# probability that the transform is applied to a training clip; every draw is independent of the
# clip's label. Keys are listed in the order the transforms run (DATA_CONTRACT.md, "Training-time
# augmentation"). ``dir`` paths are relative to the working directory, like ``--data``.
AUGMENT_DEFAULTS: dict[str, dict[str, Any]] = {
    # convolve with a room impulse response from the bank (iml-data augment-banks)
    "reverb": {"p": 0.2, "dir": "data/augment/reverb/train", "max_rir_sec": 1.0},
    # mix in a random excerpt of a recorded noise from the bank, SNR drawn uniformly in dB
    "background": {"p": 0.3, "dir": "data/augment/background/train", "snr_db": [10.0, 30.0]},
    # synthetic noise with power spectrum ~ 1/f^exponent, exponent drawn uniformly:
    # -2 violet, -1 blue, 0 white, 1 pink, 2 brown
    "coloured_noise": {"p": 0.3, "snr_db": [15.0, 35.0], "exponent": [-1.0, 2.0]},
    # SpecAugment on the normalised log-mel: each mask width drawn uniformly in [0, *_width]
    "spec": {"p": 0.5, "freq_masks": 2, "freq_width": 8, "time_masks": 2, "time_width": 25},
}
_AUGMENT_RANGES = {"snr_db", "exponent"}  # [low, high] pairs
_AUGMENT_COUNTS = {"freq_masks", "freq_width", "time_masks", "time_width"}  # integers >= 0


def augment_settings(augment: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The enabled transforms of ``cfg.augment`` with defaults filled in, in pipeline order.

    Raises ``ValueError`` for unknown transforms or keys and out-of-range values. ``{}`` (the
    default) means no augmentation.
    """
    if not isinstance(augment, dict):
        raise ValueError(f"augment must be a dict, got {type(augment).__name__}")
    unknown = set(augment) - set(AUGMENT_DEFAULTS)
    if unknown:
        raise ValueError(
            f"unknown augment transform(s) {sorted(unknown)}; expected {list(AUGMENT_DEFAULTS)}"
        )
    out = {}
    for name, defaults in AUGMENT_DEFAULTS.items():
        if name not in augment:
            continue
        given = augment[name]
        if not isinstance(given, dict):
            raise ValueError(f"augment.{name} must be a dict of settings ({{}} = defaults)")
        bad = set(given) - set(defaults)
        if bad:
            raise ValueError(
                f"unknown augment.{name} key(s) {sorted(bad)}; expected {list(defaults)}"
            )
        s = {**defaults, **given}
        if not 0.0 <= s["p"] <= 1.0:
            raise ValueError(f"augment.{name}.p must be in [0, 1], got {s['p']}")
        for key in _AUGMENT_RANGES & set(s):
            r = s[key]
            if not (isinstance(r, list | tuple) and len(r) == 2 and r[0] <= r[1]):
                raise ValueError(f"augment.{name}.{key} must be [low, high] with low <= high")
        for key in _AUGMENT_COUNTS & set(s):
            if not (isinstance(s[key], int) and s[key] >= 0):
                raise ValueError(f"augment.{name}.{key} must be an integer >= 0")
        if "max_rir_sec" in s and not s["max_rir_sec"] > 0:
            raise ValueError(f"augment.{name}.max_rir_sec must be > 0")
        out[name] = s
    return out


@dataclass
class ExperimentConfig:
    """All hyper-parameters of one training run.

    Attributes are grouped by what they control; the dataclass defaults are the ``resnet18``
    baseline. Per-model baselines live in ``app/models/configs/<model>.json`` (``make configs``).
    All models are ImageNet CNNs sharing the same knobs: ``pretrained`` (ImageNet weights),
    ``init`` (applied only when training from scratch; ``build_model`` rejects a non-default
    ``init`` together with ``pretrained=True``) and ``dropout`` (before the final classifier).
    ``model="custom"`` is assembled from ``arch`` (``iml.models.spec.build_from_spec``)
    and needs ``pretrained=False``.
    """

    # --- identity / bookkeeping ---
    member: str = "anon"  # notebooks/<member>/
    topic: str = "default"  # comparisons/<topic>/
    tags: list[str] = field(default_factory=list)
    notes: str = ""

    # --- model ---
    model: str = "resnet18"  # one of MODEL_NAMES
    init: str = "he"  # he | xavier | uniform | default; only when pretrained=False
    dropout: float = 0.0  # dropout before the final classifier (stochastic depth not exposed)
    pretrained: bool = True  # ImageNet weights (transfer learning); False = from scratch
    # model="custom" only: declarative block list, see iml/models/README.md.
    # custom has no ImageNet weights, so its configs must set pretrained=false explicitly.
    arch: list[dict[str, Any]] = field(default_factory=list)

    # --- input / spectrogram ---
    sample_rate: int = 16000
    excerpt_sec: float = 3.0  # length of one excerpt (= the 3 s clips of DATA_CONTRACT.md)
    n_fft: int = 512
    hop_length: int = 160  # 10 ms at 16 kHz
    n_mels: int = 80
    normalize_input: str = "per_sample"  # none | per_sample | global
    # waveform preprocessing before the log-mel, on every split and in the app (iml.augment)
    clip_outliers: float = 0.0  # >0: clamp samples to mean +- this many std of the clip; 0 = off
    # none | peak (max |x| = 1) | rms (RMS = 0.1, i.e. -20 dBFS); not with per_sample (no-op)
    normalize_wave: str = "none"
    # training-time augmentation of the train split: {} = off; see AUGMENT_DEFAULTS / iml.augment
    augment: dict[str, Any] = field(default_factory=dict)

    # --- train-split sampling (class imbalance), see iml.data.BalancedEpochSampler ---
    neg_per_pos: float = 0.0  # >0: epoch = all positives + neg_per_pos x as many fresh negatives

    # --- optimisation ---
    optimizer: str = "adam"  # sgd | adam | adamw
    lr: float = 1e-3
    momentum: float = 0.9  # sgd only
    weight_decay: float = 0.0
    class_weight: str = "none"  # none | balanced (inverse-frequency CE weights from the train set)
    loss: str = "ce"  # ce | focal | soft_f1 (differentiable macro-F1), see iml.imbalance
    focal_gamma: float = 2.0  # loss=focal only
    # two-phase training, phase 2: phase-1 run folder whose best.pt initialises the model; only
    # the head trains, on a fixed balanced subset of the train split (iml.imbalance) or, with
    # neg_per_pos > 0, on epochs of that many fresh negatives per positive
    finetune_from: str = ""
    scheduler: str = "none"  # none | cosine | step
    warmup_epochs: int = 0  # linear LR warmup; the scheduler runs over the remaining epochs
    batch_size: int = 32
    epochs: int = 20
    early_stopping_patience: int = 0  # 0 = off; counts epochs without val improvement
    grad_clip: float = 0.0  # 0 = off
    amp: bool = True  # mixed precision on the GPU (HIP/ROCm or CUDA); ignored on MPS/CPU
    torch_compile: bool = (
        False  # torch.compile the model before training (Linux GPU: HIP/ROCm or CUDA)
    )
    seed: int = 42
    num_workers: int = 2

    # --- evaluation ---
    mc_dropout_samples: int = 0  # >0: Monte-Carlo dropout with that many stochastic passes
    export_onnx: bool = True  # write + verify <run>/model.onnx at the end of fit (iml.export)

    def __post_init__(self) -> None:
        if self.model not in MODEL_NAMES:
            raise ValueError(f"unknown model {self.model!r}; expected one of {MODEL_NAMES}")
        if not isinstance(self.arch, list | tuple):
            raise ValueError(f"arch must be a list of layer dicts, got {type(self.arch).__name__}")
        self.arch = copy.deepcopy(list(self.arch))  # never alias a caller's (shared) spec
        if self.model == "custom" and not self.arch:
            raise ValueError('model="custom" needs a non-empty arch (list of layer dicts)')
        if self.model != "custom" and self.arch:
            raise ValueError(f"arch is only used by model='custom'; {self.model} needs arch=[]")
        if self.epochs < 1:
            raise ValueError("epochs must be >= 1")
        if self.loss not in LOSSES:
            raise ValueError(f"loss must be one of {LOSSES}, got {self.loss!r}")
        if self.loss == "soft_f1" and self.class_weight != "none":
            raise ValueError("soft_f1 weighs the classes equally by itself; set class_weight=none")
        if self.loss != "focal" and self.focal_gamma != 2.0:
            raise ValueError("focal_gamma is only used by loss=focal")
        augment_settings(self.augment)  # fail at config time, not in a DataLoader worker
        if not self.clip_outliers >= 0:  # also rejects NaN
            raise ValueError("clip_outliers must be >= 0 (0 = off)")
        if self.normalize_wave not in ("none", "peak", "rms"):
            raise ValueError(f"normalize_wave must be none|peak|rms, got {self.normalize_wave!r}")
        if self.normalize_wave != "none" and self.normalize_input == "per_sample":
            raise ValueError(
                "normalize_wave is a no-op under normalize_input=per_sample (a gain only shifts "
                "the log-mel by a constant); use normalize_input=global or none"
            )
        if self.mc_dropout_samples > 0 and self.dropout <= 0:
            raise ValueError(
                "mc_dropout_samples > 0 needs dropout > 0, otherwise MC dropout is a no-op"
            )
        if self.neg_per_pos < 0:
            raise ValueError("neg_per_pos must be >= 0 (0 = plain shuffled epochs)")
        if self.neg_per_pos > 0 and self.class_weight != "none":
            raise ValueError("neg_per_pos already rebalances the epochs; set class_weight=none")
        if not 0 <= self.warmup_epochs < self.epochs:
            raise ValueError("warmup_epochs must be in [0, epochs)")

    # ------------------------------------------------------------------ serialisation
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False))

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ExperimentConfig:
        legacy = sorted(_LEGACY_KEYS & set(d))
        if legacy:
            warnings.warn(
                f"dropping legacy config keys {legacy} (removed model knobs)", stacklevel=2
            )
            d = {k: v for k, v in d.items() if k not in _LEGACY_KEYS}
        known = {f.name for f in fields(cls)}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**d)

    @classmethod
    def from_json(cls, path: str | Path) -> ExperimentConfig:
        return cls.from_dict(json.loads(Path(path).read_text()))

    def with_overrides(self, *overrides: str) -> ExperimentConfig:
        """Return a copy with ``key=value`` overrides applied (CLI style).

        Non-string fields are parsed as JSON (``lr=0.01``, ``pretrained=true``,
        ``tags=["a","b"]``); string fields are taken verbatim (``optimizer=sgd``, ``topic=1``).
        """
        d = self.to_dict()
        for item in overrides:
            if "=" not in item:
                raise ValueError(f"override must look like key=value, got {item!r}")
            key, raw = item.split("=", 1)
            if key not in d:
                raise ValueError(f"unknown config key {key!r}")
            if isinstance(d[key], str):
                value: Any = raw  # string fields are taken verbatim (member=123 stays "123")
            else:
                try:
                    value = json.loads(raw)
                except json.JSONDecodeError as e:
                    raise ValueError(f"cannot parse {item!r} for field {key!r}: {e}") from e
            d[key] = value
        return ExperimentConfig.from_dict(d)

    # ------------------------------------------------------------------ naming
    def diff_from_default(self) -> dict[str, Any]:
        """Experiment-relevant fields whose value differs from the default."""
        default = ExperimentConfig(model=self.model, arch=self.arch).to_dict()
        default["arch"] = []  # a custom arch always counts as a difference
        mine = self.to_dict()
        return {
            k: v
            for k, v in mine.items()
            if k not in _BOOKKEEPING and k != "model" and v != default[k]
        }

    def config_hash(self, n: int = 6) -> str:
        defaults = {f.name: f.default for f in fields(self) if f.name in _HASHED_IF_SET}
        payload = {
            k: v
            for k, v in self.to_dict().items()
            if k not in _BOOKKEEPING and not (k in defaults and v == defaults[k])
        }
        return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:n]

    def run_name(self, max_slug: int = 60) -> str:
        """``<model>_<slug of non-default fields>_<hash>``, e.g. ``resnet18_lr0.01_3f9a1c``.

        The hash guarantees uniqueness; the slug is only there to make folders readable.
        """
        parts = []
        for k, v in sorted(self.diff_from_default().items()):
            if isinstance(v, dict | list) or k == "finetune_from":
                v = "x"  # content is in config.json; keep the name short (and free of "/")
            parts.append(f"{k.replace('_', '-')}{'-' if isinstance(v, str) else ''}{v}")
        slug = "_".join(parts)[:max_slug].rstrip("_-")
        return "_".join(p for p in (self.model, slug, self.config_hash()) if p)


# =================================================================================================
# milestone-2 protocol (docs/milestone2/TRAINING_PROTOCOL.md): from-scratch two-phase training.
# Phase 1 trains the whole network on 16:1 epochs with fresh negatives; phase 2 (finetune_from)
# retrains only the head on balanced epochs with fresh negatives. Use via iml.cli.two_phase.
# =================================================================================================

PHASE1_BASELINE: dict[str, Any] = {
    "pretrained": False,
    "init": "he",
    "optimizer": "adamw",
    "lr": 1e-3,
    "weight_decay": 0.05,
    "scheduler": "cosine",
    "warmup_epochs": 2,
    "neg_per_pos": 16,
    "epochs": 60,
    "early_stopping_patience": 15,
    "batch_size": 32,
    "grad_clip": 1.0,
    "dropout": 0.2,
}

PHASE2_OVERRIDES: dict[str, Any] = {
    "neg_per_pos": 1,
    "lr": 1e-4,
    "epochs": 15,
    "early_stopping_patience": 5,
    "warmup_epochs": 0,
}
