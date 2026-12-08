"""Training-time data augmentation (``cfg.augment``), applied on the fly to the train split.

Nothing here is stored in a dataset: ``SpectrogramDataset`` (``iml.data``) builds an
``Augmenter`` for the train split only, so every epoch sees a fresh random version of each clip
while val/test stay untouched. Each step runs independently with its probability ``p``, the same
way for both classes, in this order::

    waveform (float, [-1, 1], 16 kHz)
      -> reverb          convolve with a room impulse response (RIR) from the reverb bank
      -> background      add a recorded noise excerpt from the background bank at a random SNR
      -> coloured_noise  add synthetic 1/f^exponent noise at a random SNR
    clip_outliers, normalize_wave (preprocessing of every split, off by default)
    log-mel + input normalisation (iml.data.LogMelSpectrogram)
      -> spec            SpecAugment: frequency and time masks

Settings, defaults and validation live in ``iml.config`` (``AUGMENT_DEFAULTS``,
``augment_settings``); ``{}`` (the default) disables everything, so existing configs and run
names are unchanged.

Design choices:

* Order: reverb acts on the speech only (the room the speaker is in), noises are added after it,
  and masking comes last because it needs the normalised spectrogram.
* SNR: signal power is the mean square of the whole 3 s clip (clips are >= 60 % speech by the
  data contract). A mixture that would exceed full scale is scaled down to a peak of 1.
* Masks are filled with the spectrogram's own mean (0 under ``per_sample`` normalisation). A fill
  of 0 dB before normalisation would be the *loudest* possible value, not "nothing".
* Randomness comes from torch's generator only (``generator=None`` = the global one). DataLoader
  seeds torch separately in each worker from the run seed, so a run is reproducible for a given
  seed and ``num_workers``.
* Banks are folders of ``.npy`` arrays at 16 kHz (int16 or float32) read with ``mmap``, so nothing
  is held in RAM and DataLoader workers share nothing. ``iml-data augment-banks`` builds them from
  OpenSLR 28 (RIRS_NOISES); it splits rooms/noise files into ``train/`` and ``test/`` so a noisy
  evaluation can use noises and rooms that training never saw. Training uses ``train/``.

Sections: transforms (pure functions), banks (``AudioBank``), ``Augmenter`` (what the dataset
calls) and bank building (``build_banks``).
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import shutil
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional as AF

from iml.config import augment_settings

__all__ = [
    "BANK_SAMPLE_RATE",
    "RIRS_NOISES_URL",
    # transforms
    "mix_at_snr",
    "coloured_noise",
    "add_coloured_noise",
    "add_reverb",
    "spec_augment",
    # preprocessing
    "clip_outliers",
    "normalize_wave",
    # banks
    "AudioBank",
    "Augmenter",
    "build_banks",
]

BANK_SAMPLE_RATE = 16000
RIRS_NOISES_URL = "https://www.openslr.org/resources/28/rirs_noises.zip"


def _uniform(low: float, high: float, generator: torch.Generator | None) -> float:
    return low + (high - low) * float(torch.rand((), generator=generator))


def _randint(low: int, high: int, generator: torch.Generator | None) -> int:
    """Uniform integer in [low, high] (inclusive)."""
    return int(torch.randint(low, high + 1, (), generator=generator))


def _limit_peak(wave: torch.Tensor) -> torch.Tensor:
    peak = wave.abs().max()
    return wave / peak if peak > 1.0 else wave


# =================================================================================================
# transforms: pure functions on one clip
# =================================================================================================


def mix_at_snr(wave: torch.Tensor, noise: torch.Tensor, snr_db: float) -> torch.Tensor:
    """``wave + noise`` with the noise scaled to ``snr_db`` relative to the clip's power.

    Silent clips or silent noise are returned unchanged; the result is scaled to a peak <= 1.
    """
    p_signal = wave.pow(2).mean()
    p_noise = noise.pow(2).mean()
    if p_signal <= 0 or p_noise <= 0:
        return wave
    scale = torch.sqrt(p_signal / (p_noise * 10.0 ** (snr_db / 10.0)))
    return _limit_peak(wave + scale * noise)


def coloured_noise(
    n: int, exponent: float, generator: torch.Generator | None = None
) -> torch.Tensor:
    """``n`` samples of unit-variance noise with power spectral density ~ 1/f^exponent.

    White Gaussian noise shaped in the frequency domain: 0 = white, 1 = pink, 2 = brown (red),
    -1 = blue, -2 = violet. The DC component is removed.
    """
    spectrum = torch.fft.rfft(torch.randn(n, generator=generator))
    f = torch.fft.rfftfreq(n)
    f[0] = 1.0  # placeholder, DC is zeroed below
    spectrum = spectrum * f.pow(-exponent / 2.0)
    spectrum[0] = 0.0
    noise = torch.fft.irfft(spectrum, n=n)
    return noise / noise.std().clamp_min(1e-12)


def add_coloured_noise(
    wave: torch.Tensor, snr_db: float, exponent: float, generator: torch.Generator | None = None
) -> torch.Tensor:
    return mix_at_snr(wave, coloured_noise(wave.shape[-1], exponent, generator), snr_db)


def add_reverb(wave: torch.Tensor, rir: torch.Tensor) -> torch.Tensor:
    """Convolve with a room impulse response, keeping the clip's length, timing and RMS.

    The output is aligned on the RIR's direct path (its largest tap), so speech does not shift
    in time; the tail that runs past the clip's end is cut.
    """
    if rir.numel() == 0 or rir.abs().max() == 0:
        return wave
    direct = int(rir.abs().argmax())
    # FFT convolution padded to a power of two: ~10x faster than torchaudio's fftconvolve,
    # whose odd length (len(wave) + len(rir) - 1) is a slow FFT size
    n = 1 << (wave.shape[-1] + rir.shape[-1] - 2).bit_length()
    wet = torch.fft.irfft(torch.fft.rfft(wave, n) * torch.fft.rfft(rir, n), n)
    wet = wet[direct : direct + wave.shape[-1]]
    rms_in, rms_out = wave.pow(2).mean().sqrt(), wet.pow(2).mean().sqrt()
    if rms_out <= 0:
        return wave
    return _limit_peak(wet * (rms_in / rms_out))


def spec_augment(
    spec: torch.Tensor,
    freq_masks: int,
    freq_width: int,
    time_masks: int,
    time_width: int,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """SpecAugment (Park et al., 2019) without time warping on a ``(..., n_mels, T)`` spectrogram.

    Draws ``freq_masks`` bands of ``0..freq_width`` mel bins and ``time_masks`` stretches of
    ``0..time_width`` frames and fills them with the spectrogram's mean. Returns a new tensor.
    """
    out = spec.clone()
    fill = out.mean()
    n_mels, n_frames = out.shape[-2], out.shape[-1]
    for _ in range(freq_masks):
        w = min(_randint(0, freq_width, generator), n_mels)
        start = _randint(0, n_mels - w, generator)
        out[..., start : start + w, :] = fill
    for _ in range(time_masks):
        w = min(_randint(0, time_width, generator), n_frames)
        start = _randint(0, n_frames - w, generator)
        out[..., start : start + w] = fill
    return out


# =================================================================================================
# preprocessing: deterministic, not augmentation. ``iml.data.LogMelSpectrogram`` applies these
# to every waveform it gets (all splits and the app), after the waveform augmentations
# =================================================================================================


def clip_outliers(wave: torch.Tensor, n_std: float) -> torch.Tensor:
    """Clamp the samples of each ``(..., L)`` clip to its mean +- ``n_std`` standard deviations.

    Speech is heavy-tailed: on our clips 4 std clamps about 0.5 % of the samples (ordinary vowel
    peaks too), 6 std about 0.02 % (clicks and overloads only). ``n_std <= 0`` = unchanged.
    """
    if n_std <= 0:
        return wave
    mean = wave.mean(dim=-1, keepdim=True)
    limit = n_std * wave.std(dim=-1, keepdim=True)
    return wave.clamp(mean - limit, mean + limit)


def normalize_wave(wave: torch.Tensor, mode: str) -> torch.Tensor:
    """Level normalisation of each ``(..., L)`` clip. ``peak``: max |x| = 1. ``rms``: RMS = 0.1
    (-20 dBFS; samples may exceed 1). ``none``: unchanged. A silent clip stays silent."""
    if mode == "none":
        return wave
    if mode == "peak":
        level, target = wave.abs().amax(dim=-1, keepdim=True), 1.0
    elif mode == "rms":
        level, target = wave.pow(2).mean(dim=-1, keepdim=True).sqrt(), 0.1
    else:
        raise ValueError(f"normalize_wave must be none|peak|rms, got {mode!r}")
    return wave * (target / level.clamp_min(1e-8))


# =================================================================================================
# banks: folders of 16 kHz .npy recordings (background noises, room impulse responses)
# =================================================================================================


class AudioBank:
    """A folder of ``*.npy`` mono 16 kHz arrays (int16 scaled by 1/32768, or float32).

    Files are listed once and read with ``mmap`` on demand, so the bank costs no RAM and can be
    pickled into DataLoader workers.
    """

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        self.files = sorted(self.folder.glob("*.npy")) if self.folder.is_dir() else []
        if not self.files:
            raise FileNotFoundError(
                f"augmentation bank {self.folder} is missing or empty; build it with "
                "`uv run iml-data augment-banks` (DATA_CONTRACT.md, 'Training-time augmentation')"
            )
        info = self.folder.parent.parent / "bank.json"
        if info.exists():
            sr = json.loads(info.read_text()).get("sample_rate", BANK_SAMPLE_RATE)
            if sr != BANK_SAMPLE_RATE:
                raise ValueError(f"{info}: bank sample rate {sr}, expected {BANK_SAMPLE_RATE}")

    def __len__(self) -> int:
        return len(self.files)

    def read(self, i: int, start: int = 0, length: int | None = None) -> torch.Tensor:
        a = np.load(self.files[i], mmap_mode="r", allow_pickle=False)
        a = a[start : None if length is None else start + length]
        scale = 1 / 32768.0 if a.dtype == np.int16 else 1.0
        return torch.from_numpy(np.asarray(a, dtype=np.float32) * scale)

    def pick(self, generator: torch.Generator | None = None) -> int:
        return _randint(0, len(self.files) - 1, generator)

    def excerpt(self, n: int, generator: torch.Generator | None = None) -> torch.Tensor:
        """``n`` samples from a random file at a random offset; short files are looped."""
        i = self.pick(generator)
        total = np.load(self.files[i], mmap_mode="r", allow_pickle=False).shape[0]
        if total >= n:
            return self.read(i, _randint(0, total - n, generator), n)
        whole = self.read(i)
        return whole.repeat(math.ceil(n / total))[:n] if total else torch.zeros(n)


# =================================================================================================
# Augmenter: what SpectrogramDataset calls for training clips
# =================================================================================================


class Augmenter:
    """Applies ``cfg.augment`` to one training clip: ``wave(...)`` before the log-mel,
    ``spec(...)`` after normalisation. Banks are opened (and checked) at construction."""

    def __init__(self, augment: dict[str, Any], sample_rate: int):
        self.settings = augment_settings(augment)
        needs_bank = {"reverb", "background"} & set(self.settings)
        if needs_bank and sample_rate != BANK_SAMPLE_RATE:
            raise ValueError(
                f"augmentation banks are {BANK_SAMPLE_RATE} Hz; cfg.sample_rate is {sample_rate}"
            )
        self.reverb = AudioBank(self.settings["reverb"]["dir"]) if "reverb" in needs_bank else None
        self.background = (
            AudioBank(self.settings["background"]["dir"]) if "background" in needs_bank else None
        )

    def __bool__(self) -> bool:
        return bool(self.settings)

    def _on(self, name: str, generator) -> dict[str, Any] | None:
        s = self.settings.get(name)
        return s if s and float(torch.rand((), generator=generator)) < s["p"] else None

    def wave(self, wave: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        if (s := self._on("reverb", generator)) is not None:
            n = int(s["max_rir_sec"] * BANK_SAMPLE_RATE)
            wave = add_reverb(wave, self.reverb.read(self.reverb.pick(generator), 0, n))
        if (s := self._on("background", generator)) is not None:
            noise = self.background.excerpt(wave.shape[-1], generator)
            wave = mix_at_snr(wave, noise, _uniform(*s["snr_db"], generator))
        if (s := self._on("coloured_noise", generator)) is not None:
            snr, exponent = _uniform(*s["snr_db"], generator), _uniform(*s["exponent"], generator)
            wave = add_coloured_noise(wave, snr, exponent, generator)
        return wave

    def spec(self, spec: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
        if (s := self._on("spec", generator)) is not None:
            keys = ("freq_masks", "freq_width", "time_masks", "time_width")
            spec = spec_augment(spec, *(s[k] for k in keys), generator=generator)
        return spec


# =================================================================================================
# bank building: OpenSLR 28 (RIRS_NOISES, Apache 2.0) -> data/augment/<bank>/{train,test}
# =================================================================================================

_SIM_ROOMS = ("smallroom", "mediumroom")  # largeroom RIRs are long and very reverberant


def _decode(data: bytes, keep_channel0: bool = True) -> np.ndarray:
    """WAV bytes -> float32 mono at 16 kHz (channel 0: averaging mics would smear an RIR)."""
    a, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    a = a[:, 0] if keep_channel0 else a.mean(axis=1)
    if sr != BANK_SAMPLE_RATE:
        a = AF.resample(torch.from_numpy(a), sr, BANK_SAMPLE_RATE).numpy()
    return np.ascontiguousarray(a, dtype=np.float32)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path) -> Path:
    """Fetch ``url`` to ``dest`` (via ``dest.part``); an existing ``dest`` is reused."""
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    print(f"downloading {url} -> {dest}")
    with urllib.request.urlopen(url) as r, open(part, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    part.rename(dest)
    return dest


def _split(names: list[str], test_share: float, rng: np.random.Generator) -> dict[str, str]:
    """Seeded assignment of whole groups (rooms or noise files) to train/test."""
    order = sorted(names)
    rng.shuffle(order)
    n_test = max(1, round(len(order) * test_share)) if len(order) > 1 else 0
    return {name: ("test" if i < n_test else "train") for i, name in enumerate(order)}


def build_banks(
    zip_path: str | Path,
    out: str | Path,
    rirs_per_room: int = 10,
    test_share: float = 0.1,
    min_noise_sec: float = 0.25,
    seed: int = 42,
) -> dict[str, Any]:
    """Build ``<out>/reverb/{train,test}`` and ``<out>/background/{train,test}`` + ``bank.json``.

    * reverb: simulated small- and medium-room RIRs, ``rirs_per_room`` per room (seeded), float32.
      Rooms (not single RIRs) are split train/test, so test rooms are unseen.
    * background: every point-source noise and the isotropic (diffuse) noise recordings, channel
      0, int16 (peak-normalised). Files shorter than ``min_noise_sec`` are skipped.

    Written to ``<out>.building`` and moved into place at the end; ``out`` must not exist.
    """
    zip_path, out = Path(zip_path), Path(out)
    if out.exists():
        raise FileExistsError(f"{out} exists; remove it to rebuild the banks")
    stage = out.with_name(out.name + ".building")
    shutil.rmtree(stage, ignore_errors=True)
    rng = np.random.default_rng(seed)
    counts: dict[str, dict[str, int]] = {
        b: {"train": 0, "test": 0} for b in ("reverb", "background")
    }
    seconds: dict[str, dict[str, float]] = {
        b: {"train": 0.0, "test": 0.0} for b in ("reverb", "background")
    }
    skipped: list[str] = []

    def save(bank: str, split: str, name: str, a: np.ndarray) -> None:
        folder = stage / bank / split
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / f"{name}.npy", a, allow_pickle=False)
        counts[bank][split] += 1
        seconds[bank][split] += len(a) / BANK_SAMPLE_RATE

    with zipfile.ZipFile(zip_path) as z:
        wavs = sorted(n for n in z.namelist() if n.lower().endswith(".wav"))
        # reverb: RIRS_NOISES/simulated_rirs/<roomtype>/<RoomNNN>/<RoomNNN-xxxxx>.wav
        rooms: dict[str, list[str]] = {}
        for n in wavs:
            p = PurePosixPath(n).parts
            if len(p) >= 5 and p[-4] == "simulated_rirs" and p[-3] in _SIM_ROOMS:
                rooms.setdefault(f"{p[-3]}_{p[-2]}", []).append(n)
        room_split = _split(list(rooms), test_share, rng)
        for room in sorted(rooms):
            members = sorted(rooms[room])
            take = sorted(rng.choice(len(members), min(rirs_per_room, len(members)), replace=False))
            for i in take:
                a = _decode(z.read(members[i]))
                peak = np.abs(a).max()
                if peak == 0:
                    skipped.append(members[i])
                    continue
                # room ids repeat across room types (smallroom/Room001, mediumroom/Room001)
                room_type = PurePosixPath(members[i]).parts[-3]
                name = f"{room_type}_{PurePosixPath(members[i]).stem}"
                save("reverb", room_split[room], name, a / peak)
        # background: pointsource_noises/*.wav and real_rirs_isotropic_noises/*noise*.wav
        noises = [
            n
            for n in wavs
            if "/pointsource_noises/" in n
            or ("/real_rirs_isotropic_noises/" in n and "noise" in PurePosixPath(n).stem.lower())
        ]
        noise_split = _split(noises, test_share, rng)
        for n in sorted(noises):
            a = _decode(z.read(n))
            peak = np.abs(a).max()
            if len(a) < min_noise_sec * BANK_SAMPLE_RATE or peak == 0:
                skipped.append(n)
                continue
            pcm = np.round(a / peak * 32767).astype(np.int16)
            parent = PurePosixPath(n).parent.name
            save("background", noise_split[n], f"{parent}_{PurePosixPath(n).stem}", pcm)

    if not all(counts[b]["train"] for b in counts):
        shutil.rmtree(stage, ignore_errors=True)
        raise ValueError(f"{zip_path} does not look like OpenSLR 28 RIRS_NOISES: {counts}")
    info = {
        "source": RIRS_NOISES_URL,
        "source_name": "OpenSLR 28: Room Impulse Response and Noise Database (RIRS_NOISES)",
        "license": "Apache-2.0",
        "zip_sha256": _sha256(zip_path),
        "sample_rate": BANK_SAMPLE_RATE,
        "seed": seed,
        "rirs_per_room": rirs_per_room,
        "simulated_room_types": list(_SIM_ROOMS),
        "test_share": test_share,
        "min_noise_sec": min_noise_sec,
        "files": counts,
        "hours": {b: {s: round(v / 3600, 3) for s, v in d.items()} for b, d in seconds.items()},
        "skipped": skipped,
    }
    (stage / "bank.json").write_text(json.dumps(info, indent=2) + "\n")
    stage.rename(out)
    return info
