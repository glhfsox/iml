"""Milestone-2 protocol pieces that need no model: config fields, sampler, scheduler, report."""

import math
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch

from iml.augment import clip_outliers, normalize_wave
from iml.cli import evaluate_run_test, load_splits, run_configs
from iml.config import PHASE1_BASELINE, PHASE2_OVERRIDES, ExperimentConfig
from iml.data import BalancedEpochSampler, LogMelSpectrogram
from iml.report import group_of, markdown_table, plot_comparison, results_table, variant
from iml.runs import RunRecord
from iml.train import _selection_score, build_scheduler


def test_old_run_names_are_unchanged():
    # pinned before the protocol fields existed: cached run folders must keep their names
    assert ExperimentConfig().run_name() == "resnet18_a187f1"
    cfg = ExperimentConfig(
        model="convnext_tiny", lr=2e-4, dropout=0.2, optimizer="adamw", weight_decay=0.05
    )
    assert cfg.run_name().endswith("_647477")
    cfg = ExperimentConfig(pretrained=False, init="xavier", finetune_from="runs/a/b/c")
    assert cfg.with_overrides("neg_per_pos=4").run_name() != cfg.run_name()


@pytest.mark.parametrize(
    "bad",
    [
        {"neg_per_pos": -1},
        {"neg_per_pos": 4, "class_weight": "balanced"},
        {"warmup_epochs": 20},
        {"clip_outliers": -1},
        {"clip_outliers": float("nan")},
        {"normalize_wave": "loud"},
        {"normalize_wave": "rms"},  # a no-op under the default normalize_input=per_sample
    ],
)
def test_protocol_fields_are_validated(bad):
    with pytest.raises(ValueError):
        ExperimentConfig(**bad)


def test_wave_preprocessing():
    torch.manual_seed(0)
    wave = 0.1 * torch.randn(2, 16000)
    wave[0, 100] = 1.0  # a click
    clipped = clip_outliers(wave, 4.0)
    assert clipped[0, 100] < 0.5 and (clipped != wave).float().mean() < 0.01
    assert clip_outliers(wave, 0.0) is wave and normalize_wave(wave, "none") is wave
    assert torch.allclose(normalize_wave(wave, "peak").abs().amax(-1), torch.ones(2))
    assert torch.allclose(normalize_wave(wave, "rms").pow(2).mean(-1).sqrt(), torch.full((2,), 0.1))
    assert torch.equal(normalize_wave(torch.zeros(8), "rms"), torch.zeros(8))
    # the spectrogram applies each of them from the config
    raw = ExperimentConfig(normalize_input="none")
    for knob in ({"clip_outliers": 4.0}, {"normalize_wave": "rms"}, {"normalize_wave": "peak"}):
        cfg = replace(raw, **knob)
        diff = LogMelSpectrogram(cfg)(0.2 * wave) - LogMelSpectrogram(raw)(0.2 * wave)
        assert diff.abs().max() > 1 and cfg.run_name() != raw.run_name()


def test_baselines_build():
    p1 = ExperimentConfig(model="regnet_y_800mf", **PHASE1_BASELINE)
    p2 = p1.with_overrides(*(f"{k}={v}" for k, v in PHASE2_OVERRIDES.items()))
    assert not p1.pretrained and p2.neg_per_pos == 1 and p2.lr < p1.lr


def test_balanced_epoch_sampler_draws_fresh_negatives():
    labels = np.array([1] * 5 + [0] * 100)
    s = BalancedEpochSampler(labels, neg_per_pos=4, seed=0)
    epochs = [list(s), list(s)]
    for idx in epochs:
        assert len(idx) == len(s) == 25 and len(set(idx)) == 25
        assert set(range(5)) <= set(idx)  # every positive, every epoch
    assert set(epochs[0]) != set(epochs[1])  # negatives rotate
    assert list(BalancedEpochSampler(labels, 4, seed=0)) == epochs[0]  # reproducible
    assert len(BalancedEpochSampler(labels, neg_per_pos=1000)) == 105  # capped at all negatives
    with pytest.raises(ValueError, match="no negatives"):
        BalancedEpochSampler(labels, neg_per_pos=0.01)


def test_loader_uses_the_sampler(tiny_data):
    cfg = ExperimentConfig(batch_size=4, num_workers=0, neg_per_pos=1)
    loader = load_splits(cfg, data_dir=tiny_data)["train"]
    assert isinstance(loader.sampler, BalancedEpochSampler) and len(loader.sampler) == 16


def test_warmup_then_cosine():
    opt = torch.optim.SGD([torch.zeros(1, requires_grad=True)], lr=1.0)
    sched = build_scheduler(ExperimentConfig(scheduler="cosine", warmup_epochs=2, epochs=6), opt)
    lrs = []
    for _ in range(6):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step(), sched.step()
    assert lrs[:3] == pytest.approx([1 / 3, 2 / 3, 1.0])
    assert lrs[3:] == pytest.approx([0.5 * (1 + math.cos(math.pi * e / 4)) for e in (1, 2, 3)])
    assert build_scheduler(ExperimentConfig(), opt) is None


def test_selection_breaks_eer_ties_by_auc():
    a, b = {"eer": 0.1, "auc": 0.90}, {"eer": 0.1, "auc": 0.95}
    assert _selection_score(b) > _selection_score(a) > _selection_score({"eer": 0.2, "auc": 1})


def test_group_of():
    paths = ["audio/MS_01_x_000360.npy", "N2803_a_000000.npy", "vox2_id1_x_00001_003000.npy"]
    assert [group_of(p) for p in paths] == ["MS", "N", "VoxCeleb"]


def _record(path, cfg, eer):
    m = {"eer": eer, "far": 0.1, "frr": 1 / 28, "macro_f1": 0.8, "n_pos": 28, "n_neg": 100}
    return RunRecord(path, cfg, {"val": m, "best_epoch": 3, "eval_version": 2}, pd.DataFrame())


def test_variants_and_report_table(tmp_path):
    base = ExperimentConfig(model="resnet18", **PHASE1_BASELINE)
    lr = base.with_overrides("lr=0.0003")
    p1 = tmp_path / "p1"
    p1.mkdir()
    lr.to_json(p1 / "config.json")
    p2 = lr.with_overrides(
        f"finetune_from={p1}", *(f"{k}={v}" for k, v in PHASE2_OVERRIDES.items())
    )
    assert (variant(base), variant(lr), variant(p2)) == ("baseline", "lr=0.0003", "lr=0.0003")
    runs = [_record(tmp_path / "r1", base, 0.1), _record(tmp_path / "r3", p2, 0.05)]
    table = results_table(runs, splits=("val",))
    assert table.loc[0, "val_frr_count"] == "1/28"
    md = markdown_table(table, splits=("val",))
    assert "10.0%" in md and "5.0%" in md and "±" not in md and "seed" not in md
    assert len(plot_comparison(table, split="val").axes) == 3  # one panel per metric


def test_deferred_test_uses_validation_threshold_and_clears_stale_scores(
    tiny_data, tmp_path, monkeypatch
):
    """Use a tiny classifier while exercising the real train and test data paths."""
    monkeypatch.setattr(
        "iml.train.build_model",
        lambda *args, **kwargs: torch.nn.Sequential(
            torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(1, 2)
        ),
    )
    cfg = ExperimentConfig(
        pretrained=False, epochs=1, batch_size=16, num_workers=0, export_onnx=False
    )
    options = dict(runs_root=tmp_path, device=torch.device("cpu"), track=False)
    (run,) = run_configs([cfg], tiny_data, defer_test=True, **options)
    predictions = run.path / "predictions_test.npz"
    assert "test" not in run.metrics and not predictions.exists()

    checkpoint = (run.path / "best.pt").read_bytes()
    evaluated = evaluate_run_test(run, tiny_data, device=options["device"])
    assert evaluated.metrics["test"]["threshold"] == run.metrics["decision_threshold"]
    with np.load(predictions) as scores:
        accepted = scores["scores"] >= run.metrics["decision_threshold"]
        labels = scores["labels"]
        assert evaluated.metrics["test"]["far"] == np.mean(accepted[labels == 0])
        assert evaluated.metrics["test"]["frr"] == np.mean(~accepted[labels == 1])
    assert (run.path / "best.pt").read_bytes() == checkpoint

    (retrained,) = run_configs([cfg], tiny_data, defer_test=True, overwrite=True, **options)
    assert "test" not in retrained.metrics and not predictions.exists()
    (cached,) = run_configs([cfg], tiny_data, **options)
    assert cached.metrics["test"]["threshold"] == retrained.metrics["decision_threshold"]
