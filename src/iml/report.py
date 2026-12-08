"""Report helpers for the milestone-2 protocol (``docs/milestone2/TRAINING_PROTOCOL.md``): the
tables and the three figures every member's report uses, built from finished run folders.

* tables: ``results_table`` (one row per run; every FAR/FRR also as error counts ``k/n``),
  ``aggregate_seeds`` (mean and std over seeds per variant and phase), ``markdown_table`` (the
  report's all-runs table), ``group_rates`` (FAR per
  rejected group, FRR per allowed speaker), ``hardest`` (most confident errors);
* figures: ``plot_comparison`` (variants x phases, mean ± std over seeds), ``plot_learning_curves``,
  ``plot_scores`` (score histograms, DET curve, group rates of one run).

Test stays hidden by default (``split="val"``, ``splits=("train", "val")``): open it in Stage 5.
A *variant* names what a run changed relative to the protocol baseline (``PHASE1_BASELINE``; for a
phase-2 run, its phase-1 variant plus any change to ``PHASE2_OVERRIDES``), so seeds of one config
share a variant.
"""

from __future__ import annotations

import math
import re
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator, PercentFormatter  # noqa: E402

from iml.config import PHASE1_BASELINE, PHASE2_OVERRIDES, ExperimentConfig  # noqa: E402
from iml.runs import RUNS_ROOT, RunRecord  # noqa: E402

__all__ = [
    "variant",
    "group_of",
    "results_table",
    "aggregate_seeds",
    "markdown_table",
    "group_rates",
    "hardest",
    "plot_comparison",
    "plot_learning_curves",
    "plot_scores",
]

# fixed categorical order (blue, orange, aqua, yellow, magenta, green, violet, red); never cycled
COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
_TEXT, _GRID = "#191919", "#e5e5e5"
_P2 = " + phase 2: "  # separates a phase-2 run's own changes from its phase-1 variant
# not part of a variant: bookkeeping, the seed (aggregated over) and the phase-1 link
_IGNORE = {"member", "topic", "tags", "notes", "num_workers", "export_onnx", "model", "seed"}
_IGNORE.add("finetune_from")


def _label(d: dict, ref: dict) -> str:
    return ",".join(f"{k}={v}" for k, v in sorted(d.items()) if k not in _IGNORE and v != ref[k])


def _parent(cfg: ExperimentConfig) -> Path:
    src = Path(cfg.finetune_from)
    src = src if src.is_absolute() else RUNS_ROOT.parent / src  # as fit resolves it
    return src.parent if src.suffix == ".pt" else src


def variant(cfg: ExperimentConfig) -> str:
    """What ``cfg`` changes relative to the protocol baseline (``"baseline"`` if nothing)."""
    base = {**ExperimentConfig(model=cfg.model, arch=cfg.arch).to_dict(), **PHASE1_BASELINE}
    if not cfg.finetune_from:
        return _label(cfg.to_dict(), base) or "baseline"
    parent_json = _parent(cfg) / "config.json"
    if not parent_json.exists():
        return f"phase-1 run missing: {parent_json.parent.name}"
    parent = ExperimentConfig.from_json(parent_json)
    p2 = _label(cfg.to_dict(), {**parent.to_dict(), **PHASE2_OVERRIDES})
    return variant(parent) + (f"{_P2}{p2}" if p2 else "")


def group_of(path: str | Path) -> str:
    """Speaker group of a clip from its file name ``<SPEAKER>_..._<start_ms>.npy``: the allowed
    speakers and T by name, ``N`` for the N<id> strangers, ``VoxCeleb`` for vox1/vox2."""
    speaker = Path(path).name.split("_")[0]
    if re.fullmatch(r"N\d+", speaker):
        return "N"
    return "VoxCeleb" if speaker in ("vox1", "vox2") else speaker


def results_table(runs: list[RunRecord], splits=("train", "val")) -> pd.DataFrame:
    """One row per run: variant, phase, seed, best epoch, and per split EER, FAR, FRR, macro-F1
    plus ``<split>_far_count`` / ``<split>_frr_count`` as error counts ``k/n``. A run passed twice
    (e.g. the baseline that is also a sweep's starting point) gets one row."""
    runs = list({r.path: r for r in runs}.values())
    versions = {r.metrics.get("eval_version", 1) for r in runs}
    if len(versions) > 1:
        warnings.warn(
            f"runs mix eval_version {sorted(versions)}: train metrics of version 1 come from the "
            "shuffled train loader, version 2 from the whole ordered split; retrain the old ones",
            stacklevel=2,
        )
    rows = []
    for r in runs:
        row = {
            "run": r.name,
            "model": r.cfg.model,
            "variant": variant(r.cfg),
            "phase": 2 if r.cfg.finetune_from else 1,
            "seed": r.cfg.seed,
            "best_epoch": r.metrics.get("best_epoch"),
            "epochs_run": r.metrics.get("epochs_run"),
        }
        for s in splits:
            m = r.metrics.get(s)
            if m is None:
                continue
            row.update({f"{s}_{k}": m.get(k) for k in ("eer", "far", "frr", "macro_f1")})
            for rate, n in (("far", m["n_neg"]), ("frr", m["n_pos"])):
                k = m[rate] * n
                row[f"{s}_{rate}_count"] = f"{round(k)}/{n}" if math.isfinite(k) else "–"
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate_seeds(table: pd.DataFrame) -> pd.DataFrame:
    """Mean and std over seeds of every numeric metric, per (model, variant, phase); ``n_seeds``
    counts the runs. A difference smaller than the std is not a finding."""
    metric_cols = [c for c in table if re.match(r"^(train|val|test)_(eer|far|frr|macro_f1)$", c)]
    g = table.groupby(["model", "variant", "phase"], sort=False)
    out = g[metric_cols].agg(["mean", "std"])
    out.columns = [f"{c}_{stat}" for c, stat in out.columns]
    out.insert(0, "n_seeds", g.size())
    return out.reset_index()


def markdown_table(
    table: pd.DataFrame, splits=("val", "test"), metrics=("eer", "far", "frr")
) -> str:
    """The report's all-runs table: one row per variant and phase, ``mean ± std`` over seeds."""
    agg = aggregate_seeds(table)
    out = agg[["variant", "phase", "n_seeds"]].rename(columns={"n_seeds": "seeds"})
    for s in splits:
        for m in metrics:
            mean, std = agg[f"{s}_{m}_mean"], agg[f"{s}_{m}_std"].fillna(0)
            out[f"{s} {m.upper()}"] = [f"{a:.1%} ± {b:.1%}" for a, b in zip(mean, std, strict=True)]
    return out.to_markdown(index=False)


def _predictions(run: RunRecord, split: str) -> dict[str, np.ndarray]:
    p = np.load(run.path / f"predictions_{split}.npz")
    if "paths" not in p:
        raise ValueError(f"{run.name}: predictions_{split}.npz has no clip paths; retrain the run")
    return dict(p)


def group_rates(run: RunRecord, split: str = "val") -> pd.DataFrame:
    """Errors per group at the run's decision threshold: FAR for each rejected group (T, N,
    VoxCeleb, ...), FRR for each allowed speaker, with the error counts ``k`` of ``n``."""
    p = _predictions(run, split)
    accepted = p["scores"] >= run.metrics["decision_threshold"]
    df = pd.DataFrame(
        {"group": [group_of(x) for x in p["paths"]], "label": p["labels"], "accepted": accepted}
    )
    df["error"] = df["accepted"] != (df["label"] == 1)
    rows = []
    for (label, group), d in df.groupby(["label", "group"]):
        k, n = int(d["error"].sum()), len(d)
        rate = "FRR" if label == 1 else "FAR"
        rows.append({"group": group, "rate": rate, "k": k, "n": n, "value": k / n})
    return pd.DataFrame(rows).sort_values(["rate", "group"]).reset_index(drop=True)


def hardest(run: RunRecord, split: str = "val", k: int = 10) -> pd.DataFrame:
    """The ``k`` most confident false accepts and false rejects (listen to them)."""
    p = _predictions(run, split)
    thr = run.metrics["decision_threshold"]
    df = pd.DataFrame({"path": p["paths"], "label": p["labels"], "score": p["scores"]})
    df["group"] = df["path"].map(group_of)
    fa = df[(df.label == 0) & (df.score >= thr)].nlargest(k, "score").assign(error="false accept")
    fr = df[(df.label == 1) & (df.score < thr)].nsmallest(k, "score").assign(error="false reject")
    return pd.concat([fa, fr], ignore_index=True)


def _style(ax) -> None:
    ax.grid(color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _save(fig, path) -> None:
    fig.tight_layout()
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")


def plot_comparison(
    table: pd.DataFrame,
    split: str = "val",
    metrics=("eer", "far", "frr"),
    baseline: str = "baseline",
    path=None,
):
    """One architecture's runs, one panel per metric: per variant a phase-1 and a phase-2 bar
    (mean ± std over seeds; a phase-2 variant is drawn next to the phase-1 run it started from),
    the baseline's phase-2 mean ± std as a grey band, the seed count in the label."""
    agg = aggregate_seeds(table)
    p1 = agg[agg.phase == 1].set_index("variant")
    p2 = agg[agg.phase == 2].set_index("variant")
    covered = {v.split(_P2)[0] for v in p2.index}
    variants = list(p2.index) + [v for v in p1.index if v not in covered]
    parents = [v.split(_P2)[0] for v in variants]
    n1 = pd.Series(p1["n_seeds"].reindex(parents).to_numpy(), index=variants)
    n = p2["n_seeds"].reindex(variants).fillna(n1)
    y, height = np.arange(len(variants)), 0.4
    fig, axes = plt.subplots(
        1, len(metrics), figsize=(4 * len(metrics) + 3, 0.5 * len(variants) + 1.5), sharey=True
    )
    axes = np.atleast_1d(axes)
    for ax, m in zip(axes, metrics, strict=True):
        col = f"{split}_{m}"
        base = [v for v in p2.index if v.split(_P2)[0] == baseline][:1]  # also with P2 changes
        if base:
            mu, sd = p2.loc[base[0], f"{col}_mean"], np.nan_to_num(p2.loc[base[0], f"{col}_std"])
            ax.axvspan(mu - sd, mu + sd, color="#d9d9d9", zorder=0, label="baseline phase 2 ± std")
        for j, d in enumerate((p1.reindex(parents), p2.reindex(variants))):
            ax.barh(
                y + (j - 0.5) * height,
                d[f"{col}_mean"],
                height - 0.04,
                xerr=d[f"{col}_std"].fillna(0),
                color=COLORS[j],
                error_kw={"elinewidth": 1, "capsize": 2, "ecolor": _TEXT},
                label=f"phase {j + 1}",
            )
        ax.set_title(f"{split} {m.upper()} (mean ± std over seeds)", color=_TEXT)
        ax.set_xlim(left=0)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        _style(ax)
    axes[0].set_yticks(y, [f"{v} (n={int(k)})" for v, k in zip(variants, n, strict=True)])
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        fontsize=7,
        frameon=False,
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.5, 0),
    )
    _save(fig, path)
    return fig


def plot_learning_curves(runs: list[RunRecord], path=None):
    """Per run: train (solid) and val (dashed) loss, val EER and gradient norm per epoch; a dot
    marks the kept (best-val) epoch. At most 8 runs (one colour each)."""
    runs = list({r.path: r for r in runs}.values())
    if len(runs) > len(COLORS):
        raise ValueError(f"at most {len(COLORS)} runs per figure; split them into several")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for r, color in zip(runs, COLORS, strict=False):
        h, best = r.history, r.metrics.get("best_epoch")
        label = f"{variant(r.cfg)} (p{2 if r.cfg.finetune_from else 1}, s{r.cfg.seed})"
        axes[0].plot(h["epoch"], h["train_loss"], color=color, lw=2, label=label)
        axes[0].plot(h["epoch"], h["val_loss"], color=color, lw=2, ls="--")
        axes[1].plot(h["epoch"], h["val_eer"], color=color, lw=2)
        if "grad_norm" in h:
            axes[2].plot(h["epoch"], h["grad_norm"], color=color, lw=2)
        if best is not None and best in set(h["epoch"]):
            axes[1].plot(best, h.set_index("epoch").loc[best, "val_eer"], "o", color=color, ms=8)
    for ax, title in zip(
        axes, ("loss (train solid, val dashed)", "val EER", "grad norm"), strict=True
    ):
        ax.set_title(title, color=_TEXT)
        ax.set_xlabel("epoch")
        _style(ax)
    axes[0].set_yscale("log")
    axes[2].set_yscale("log")
    for ax in axes:
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 0), ncol=2)
    _save(fig, path)
    return fig


def plot_scores(run: RunRecord, split: str = "val", path=None):
    """Three panels for one run: P(allowed) histograms per class with the decision threshold,
    the DET curve (FRR vs FAR over all thresholds) with the operating point, and the errors per
    group at that threshold (k/n next to each bar)."""
    p = _predictions(run, split)
    thr = run.metrics["decision_threshold"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))

    bins = np.linspace(0, 1, 41)
    for label, name, color in ((1, "allowed", COLORS[0]), (0, "rejected", COLORS[1])):
        axes[0].hist(
            p["scores"][p["labels"] == label], bins, histtype="step", lw=2, color=color, label=name
        )
    axes[0].axvline(thr, color=_TEXT, lw=1, ls="--", label=f"threshold {thr:.3f}")
    axes[0].set_yscale("log")
    axes[0].set(xlabel="P(allowed)", ylabel="clips (log)")
    axes[0].set_title(f"{split} scores", color=_TEXT)
    axes[0].legend(fontsize=7, frameon=False)

    fpr, tpr, _ = roc_curve(p["labels"], p["scores"])
    n_neg, n_pos = int((p["labels"] == 0).sum()), int((p["labels"] == 1).sum())
    f_far, f_frr = 0.5 / n_neg, 0.5 / n_pos  # log axes: a zero rate is drawn at half a clip
    axes[1].plot(np.maximum(fpr, f_far), np.maximum(1 - tpr, f_frr), color=COLORS[0], lw=2)
    m = run.metrics[split]
    op = (max(m["far"], f_far), max(m["frr"], f_frr))
    axes[1].plot(*op, "o", color=COLORS[1], ms=8)
    axes[1].annotate("  operating point", op, fontsize=7)
    axes[1].set(xscale="log", yscale="log", xlabel="FAR", ylabel="FRR")
    axes[1].set_title(f"DET, EER {m['eer']:.1%}", color=_TEXT)

    g = group_rates(run, split)
    y = np.arange(len(g))
    colors = [COLORS[0] if r == "FRR" else COLORS[1] for r in g["rate"]]
    axes[2].barh(y, g["value"], color=colors)
    for yi, (_, row) in zip(y, g.iterrows(), strict=True):
        axes[2].text(row["value"] + 0.01, yi, f"{row['k']}/{row['n']}", va="center", fontsize=7)
    axes[2].set_yticks(y, [f"{r} {grp}" for r, grp in zip(g["rate"], g["group"], strict=True)])
    axes[2].set_xlim(0, 1.1)
    axes[2].set_title("errors per group", color=_TEXT)
    for ax in axes:
        _style(ax)
    _save(fig, path)
    return fig
