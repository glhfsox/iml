"""Training-time augmentation (iml.augment, cfg.augment): settings, transforms, banks, dataset."""

from __future__ import annotations

import io
import json
import pickle
import zipfile

import numpy as np
import pytest
import soundfile as sf
import torch

from iml.augment import (
    AudioBank,
    Augmenter,
    add_reverb,
    build_banks,
    coloured_noise,
    mix_at_snr,
    spec_augment,
)
from iml.config import AUGMENT_DEFAULTS, ExperimentConfig, augment_settings
from iml.data import SpectrogramDataset, read_split

SR = 16000


def speechlike(seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(3 * SR) / SR
    return 0.3 * torch.sin(2 * torch.pi * 220 * t) + 0.05 * torch.randn(3 * SR, generator=g)


@pytest.fixture
def banks(tmp_path):
    """A tiny bank folder in the layout of `iml-data augment-banks`."""
    rng = np.random.default_rng(0)
    for split in ("train", "test"):
        (tmp_path / "reverb" / split).mkdir(parents=True)
        (tmp_path / "background" / split).mkdir(parents=True)
        rir = np.zeros(800, np.float32)
        rir[40], rir[300] = 1.0, 0.3
        np.save(tmp_path / "reverb" / split / "room.npy", rir)
        noise = (rng.normal(0, 0.2, 2 * SR) * 32767).clip(-32768, 32767).astype(np.int16)
        np.save(tmp_path / "background" / split / "long.npy", noise)
        np.save(tmp_path / "background" / split / "short.npy", noise[:4000])  # looped
    (tmp_path / "bank.json").write_text(json.dumps({"sample_rate": SR}))
    return tmp_path


def all_on(banks, p: float = 1.0) -> dict:
    return {
        "reverb": {"p": p, "dir": str(banks / "reverb/train")},
        "background": {"p": p, "dir": str(banks / "background/train")},
        "coloured_noise": {"p": p},
        "spec": {"p": p},
    }


# --- settings ---------------------------------------------------------------------------------


def test_settings_fill_defaults_in_pipeline_order():
    s = augment_settings({"spec": {"time_width": 10}, "coloured_noise": {}})
    assert list(s) == ["coloured_noise", "spec"]  # pipeline order, not the given order
    assert s["spec"] == {**AUGMENT_DEFAULTS["spec"], "time_width": 10}
    assert augment_settings({}) == {}


@pytest.mark.parametrize(
    "bad",
    [
        {"time_mask": 20},
        {"spec": {"widht": 3}},
        {"spec": {"p": 1.5}},
        {"spec": {"freq_width": -1}},
        {"spec": {"freq_masks": 1.5}},
        {"background": {"snr_db": [30, 10]}},
        {"coloured_noise": {"exponent": 1}},
        {"reverb": {"max_rir_sec": 0}},
        {"spec": True},
    ],
)
def test_bad_settings_rejected_at_config_time(bad):
    with pytest.raises(ValueError, match="augment"):
        ExperimentConfig(augment=bad)


def test_augment_changes_run_name_but_default_does_not():
    assert ExperimentConfig(augment={}).run_name() == ExperimentConfig().run_name()
    assert ExperimentConfig(augment={"spec": {}}).run_name() != ExperimentConfig().run_name()


# --- transforms --------------------------------------------------------------------------------


def test_mix_at_snr_is_exact_and_safe():
    wave = speechlike()
    noise = coloured_noise(len(wave), 0.0, torch.Generator().manual_seed(1))
    for snr in (5.0, 20.0):
        out = mix_at_snr(wave, noise, snr)
        got = 10 * torch.log10(wave.pow(2).mean() / (out - wave).pow(2).mean())
        assert abs(float(got) - snr) < 1e-3
    assert mix_at_snr(wave, noise, -20.0).abs().max() <= 1.0  # peak-limited
    silent = torch.zeros(SR)
    assert torch.equal(mix_at_snr(silent, noise[:SR], 10.0), silent)


@pytest.mark.parametrize("exponent", [-1.0, 0.0, 1.0, 2.0])
def test_coloured_noise_has_requested_spectral_slope(exponent):
    x = coloured_noise(2**16, exponent, torch.Generator().manual_seed(0))
    assert abs(float(x.std()) - 1.0) < 1e-3 and abs(float(x.mean())) < 1e-3
    psd = torch.fft.rfft(x).abs().pow(2)[1:].numpy()
    slope = -np.polyfit(np.log(np.arange(1, len(psd) + 1)), np.log(psd + 1e-12), 1)[0]
    assert abs(slope - exponent) < 0.05


def test_reverb_keeps_length_timing_and_rms():
    wave = speechlike()
    delayed_impulse = torch.zeros(500)
    delayed_impulse[123] = 1.0  # a pure delay: aligned on the direct path = no change
    assert torch.allclose(add_reverb(wave, delayed_impulse), wave, atol=1e-5)
    rir = delayed_impulse.clone()
    rir[400] = 0.5
    out = add_reverb(wave, rir)
    assert out.shape == wave.shape
    assert torch.isclose(out.pow(2).mean(), wave.pow(2).mean(), rtol=1e-4)
    assert torch.equal(add_reverb(wave, torch.zeros(10)), wave)


def test_spec_augment_masks_with_mean_and_keeps_input():
    g = torch.Generator().manual_seed(0)
    spec = torch.randn(1, 80, 301)
    out = spec_augment(spec, 2, 8, 2, 25, g)
    assert out.shape == spec.shape and not torch.equal(out, spec)
    changed = out != spec
    assert torch.allclose(out[changed], spec.mean().expand(int(changed.sum())))
    assert torch.equal(spec_augment(spec, 2, 0, 2, 0, g), spec)  # zero widths = no-op
    assert spec_augment(spec, 1, 500, 0, 0, g).shape == spec.shape  # too-wide mask is clipped


# --- banks and the Augmenter -------------------------------------------------------------------


def test_bank_excerpts_and_missing_bank(banks, tmp_path):
    bank = AudioBank(banks / "background/train")
    assert len(bank) == 2
    g = torch.Generator().manual_seed(0)
    for _ in range(10):
        x = bank.excerpt(3 * SR, g)
        assert x.shape == (3 * SR,) and x.dtype == torch.float32 and x.abs().max() <= 1.0
    with pytest.raises(FileNotFoundError, match="augment-banks"):
        AudioBank(tmp_path / "nope")


def test_augmenter_p0_is_identity_and_seeded_runs_repeat(banks):
    wave = speechlike()
    assert torch.equal(Augmenter(all_on(banks, p=0.0), SR).wave(wave), wave)
    on = Augmenter(all_on(banks), SR)
    a = on.wave(wave, torch.Generator().manual_seed(3))
    b = on.wave(wave, torch.Generator().manual_seed(3))
    assert torch.equal(a, b) and not torch.equal(a, wave) and a.abs().max() <= 1.0
    with pytest.raises(ValueError, match="16000"):
        Augmenter(all_on(banks), 8000)


def test_dataset_augments_train_only(banks, tiny_data):
    items = read_split(tiny_data, "train")[:4]
    cfg = ExperimentConfig(augment=all_on(banks))
    train = SpectrogramDataset(items, cfg, train=True)
    clean = SpectrogramDataset(items, ExperimentConfig(), train=True)
    evaluation = SpectrogramDataset(items, cfg, train=False)
    assert evaluation.augment is None and clean.augment is None
    assert torch.equal(evaluation[0][0], clean[0][0])  # val/test always see the stored clip
    torch.manual_seed(0)
    x, y = train[0]
    assert x.shape == clean[0][0].shape and y == clean[0][1]
    assert not torch.equal(x, clean[0][0]) and torch.isfinite(x).all()


def test_augmented_dataset_pickles_into_workers(banks, tiny_data):
    cfg = ExperimentConfig(augment=all_on(banks))
    ds = SpectrogramDataset(read_split(tiny_data, "train"), cfg, train=True)
    assert pickle.loads(pickle.dumps(ds))[0][0].shape[0] == 1


# --- bank building -----------------------------------------------------------------------------


def _wav(a: np.ndarray, sr: int = SR, channels: int = 1) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.tile(a[:, None], (1, channels)), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def test_build_banks_from_openslr28_layout(tmp_path):
    rng = np.random.default_rng(0)
    z = tmp_path / "rirs_noises.zip"
    with zipfile.ZipFile(z, "w") as f:
        for room_type in ("smallroom", "mediumroom", "largeroom"):
            for room in range(4):
                for k in range(3):
                    rir = np.zeros(400)
                    rir[10 + k] = 0.9
                    name = f"RIRS_NOISES/simulated_rirs/{room_type}/Room{room:03d}/R{room}-{k}.wav"
                    f.writestr(name, _wav(rir))
        for i in range(10):
            f.writestr(
                f"RIRS_NOISES/pointsource_noises/noise-free-sound-{i:04d}.wav",
                _wav(rng.normal(0, 0.1, SR)),
            )
        f.writestr("RIRS_NOISES/pointsource_noises/tiny.wav", _wav(rng.normal(0, 0.1, 100)))
        iso = "RIRS_NOISES/real_rirs_isotropic_noises"
        f.writestr(f"{iso}/RVB_noise_room1_1.wav", _wav(rng.normal(0, 0.1, 3 * SR), 48000, 8))
        f.writestr(f"{iso}/RVB_rir_room1_1.wav", _wav(np.eye(1, 400)[0]))  # a real RIR: skipped
    info = build_banks(z, tmp_path / "augment", rirs_per_room=2, test_share=0.25)
    out = tmp_path / "augment"
    assert info["files"]["reverb"] == {"train": 12, "test": 4}  # 8 rooms x 2, largeroom excluded
    assert sum(info["files"]["background"].values()) == 11  # 10 point-source + 1 isotropic
    assert any("tiny" in s for s in info["skipped"])
    assert json.loads((out / "bank.json").read_text())["sample_rate"] == SR
    assert not (tmp_path / "augment.building").exists()
    held_out = {p.stem.split("-")[0] for p in (out / "reverb/test").glob("*.npy")}
    trained = {p.stem.split("-")[0] for p in (out / "reverb/train").glob("*.npy")}
    assert held_out and not held_out & trained  # whole rooms are held out
    on_disk = sum(1 for _ in (out / "reverb").rglob("*.npy"))
    assert on_disk == 16  # same room ids in small/medium rooms must not overwrite each other
    iso_noise = np.load(next((out / "background").rglob("*RVB_noise*.npy")))
    assert iso_noise.dtype == np.int16 and len(iso_noise) == SR  # 48 kHz -> 16 kHz
    assert AudioBank(out / "background/train").excerpt(3 * SR).shape == (3 * SR,)
    with pytest.raises(FileExistsError):
        build_banks(z, out)
