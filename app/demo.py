"""Streamlit demo of the triplet-loss speaker embedder (ResNet-34 trained from scratch).

    make demo        # uv run --group demo streamlit run app/demo.py

A recording from the microphone or a file is decoded to 16 kHz mono and cut into 3 s windows with
at least 60 % speech (the dataset rule, ``iml.preprocess``). Each window becomes an 80-band log-mel
spectrogram and then a 256-d unit vector. The score of a speaker is the cosine between that vector
and the speaker's centroid, averaged over the windows; the recording is **allowed** if the best
score reaches the threshold. For one 3 s clip this is the decision of the training notebook
(``notebooks/glhfsox/stage2/resnet34``): largest cosine to the centroids of M, P, MS and D, the
threshold being the EER point of the validation split.

Everything the demo needs is one file, the *bundle*
``app/models/speaker_verification/resnet34_triplet/model.pt``: weights, speaker centroids, the
threshold and the val / test metrics. When it is missing, :func:`load_bundle` builds it once from
the training run and the allowed train clips of ``data/training_main`` (:func:`build_bundle`);
delete the file to rebuild it after the run or the data changed.

The model, the features and the decision are importable without Streamlit::

    from app.demo import load_bundle, verify
    from iml.preprocess import load_pcm

    result = verify(load_pcm("recording.wav"), load_bundle())
"""

from __future__ import annotations

import os

os.environ.setdefault("MIOPEN_FIND_MODE", "FAST")  # read when torch loads MIOpen (ROCm)

import hashlib
import json
import math
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchaudio.transforms as T
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet34

from iml.data import normalize
from iml.models import to_single_channel
from iml.preprocess import (
    CLIP_FRAMES,
    FRAME,
    HOP_FRAMES,
    MIN_SPEECH_RATIO,
    SR,
    clip_starts,
    load_pcm,
    speech_frames,
)

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "app" / "models" / "speaker_verification" / "resnet34_triplet" / "model.pt"
RUN = ROOT / "runs" / "glhfsox" / "stage2_triplet" / "baseline" / "phase2"  # source of the bundle
DATA = ROOT / "data" / "training_main"

CLIP = CLIP_FRAMES * FRAME  # 48 000 samples = 3 s
N_FFT, HOP, N_MELS, TOP_DB = 512, 160, 80, 80.0  # 10 ms mel frames
N_FRAMES = 300  # mel frames of one clip
TARGET_DBFS, PEAK_DBFS = -26.0, -1.0  # speech level fed to the model, and its peak limit
BATCH = 8  # every forward pass has this size: MIOpen searches its kernels once per input shape
KEPT_METRICS = ("eer", "far", "frr", "accuracy", "f1_macro")

_MEL = T.MelSpectrogram(sample_rate=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS, power=2.0)
_TO_DB = T.AmplitudeToDB(stype="power", top_db=TOP_DB)


# --- model ----------------------------------------------------------------------------------------


class Embedder(nn.Module):
    """``(B, 1, 80, T)`` normalised log-mel -> ``(B, emb_dim)`` unit-norm speaker embedding.

    The inference part of the training model: a torchvision ResNet-34 trunk with a 1-channel stem
    and no classifier, then ``Linear(512, emb_dim) -> BatchNorm1d``. Module names follow the
    training code, so its state dict loads with ``strict=True`` (the training head also has a
    dropout layer, which has no weights and does nothing at inference)."""

    def __init__(self, emb_dim: int = 256) -> None:
        super().__init__()
        self.trunk = resnet34(weights=None)
        self.trunk.conv1 = to_single_channel(self.trunk.conv1, pretrained=False)
        self.trunk.fc = nn.Identity()
        self.head = nn.ModuleDict({"fc": nn.Linear(512, emb_dim), "bn": nn.BatchNorm1d(emb_dim)})

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.head["bn"](self.head["fc"](self.trunk(x))).float(), dim=1)


# --- features -------------------------------------------------------------------------------------


def clip_features(pcm: np.ndarray) -> torch.Tensor:
    """One 3 s int16 clip -> ``[80, 300]`` log-mel in dB, as the model saw it in training.

    The speech frames (dataset VAD) are scaled to -26 dBFS RMS with the peak kept under -1 dBFS;
    the log-mel is clamped to 80 dB below its own maximum and stored with float16 precision."""
    x = np.asarray(pcm, dtype=np.float32) / 32768.0
    mask = speech_frames(pcm)
    frames = x[: len(mask) * FRAME].reshape(len(mask), FRAME)
    speech = frames[mask] if mask.any() else x
    power = float(np.mean(speech.astype(np.float64) ** 2)) if len(speech) else 0.0
    if power > 1e-20:
        gain_db = TARGET_DBFS - 10 * math.log10(power)
        peak = float(np.abs(x).max())
        if 20 * math.log10(peak) + gain_db > PEAK_DBFS:
            gain_db = PEAK_DBFS - 20 * math.log10(peak)
        x = x * np.float32(10 ** (gain_db / 20))
    with torch.no_grad():
        mel = _TO_DB(_MEL(torch.from_numpy(x)))  # [80, T]; top_db is taken over this clip only
    return mel[:, torch.arange(N_FRAMES) % mel.shape[1]].half().float()


@torch.no_grad()
def embed(model: Embedder, clips: list[np.ndarray], norm: str = "per_sample") -> torch.Tensor:
    """Unit embeddings ``[N, emb_dim]`` (CPU) of 3 s int16 clips; ``norm`` = the run's input
    normalisation. The last batch is zero-padded to ``BATCH`` (BatchNorm is in eval mode, so the
    padding does not change the other rows)."""
    device = next(model.parameters()).device
    x = torch.stack([clip_features(c) for c in clips]).unsqueeze(1)
    out = []
    for a in range(0, len(x), BATCH):
        xb = x[a : a + BATCH]
        k = len(xb)
        if k < BATCH:
            xb = torch.cat([xb, xb.new_zeros(BATCH - k, *xb.shape[1:])])
        out.append(model(normalize(xb.to(device), norm))[:k].cpu())
    return torch.cat(out)


# --- bundle ---------------------------------------------------------------------------------------


@dataclass
class Bundle:
    """The model with everything the decision needs."""

    model: Embedder
    speakers: list[str]  # enrolled team speakers, rows of ``centroids``
    centroids: torch.Tensor  # [S, emb_dim], unit rows
    threshold: float  # EER point of the validation split
    metrics: dict[str, dict[str, float]]  # val / test metrics of the run at ``threshold``
    source: str  # training run the bundle was built from
    norm: str = "per_sample"


def build_bundle(run: Path = RUN, data: Path = DATA, out: Path = BUNDLE) -> Path:
    """Freeze a training run into ``out``: weights, the centroid of every allowed speaker over the
    allowed train clips of ``data``, the val threshold and the val / test metrics."""
    ck = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    variant, excerpt = ck["config"].get("variant"), ck["config"].get("excerpt_s")
    if (variant, excerpt) != ("base", CLIP / SR):  # the only features ``clip_features`` makes
        raise ValueError(f"{run}: features {variant!r} / {excerpt} s, expected 'base' / 3.0 s")
    metrics = json.loads((run / "metrics.json").read_text())
    columns = ["path", "allowed", "split", "speaker"]
    clips = pd.read_csv(data / "clip_provenance.csv", usecols=columns)
    ref = clips[(clips.split == "train") & (clips.allowed == 1)]
    model = Embedder(ck["config"]["emb_dim"])
    model.load_state_dict(ck["model"])
    model.eval().to(_device())
    norm = ck["config"]["normalize_input"]
    emb = embed(model, [np.load(data / p) for p in ref.path], norm)
    speakers = sorted(ref.speaker.unique())
    centroids = torch.stack([emb[(ref.speaker == s).to_numpy()].mean(dim=0) for s in speakers])
    try:
        source = str(run.resolve().relative_to(ROOT))
    except ValueError:
        source = str(run)
    bundle = {
        "model": ck["model"],
        "emb_dim": ck["config"]["emb_dim"],
        "norm": norm,
        "speakers": speakers,
        "centroids": F.normalize(centroids, dim=1),
        "threshold": float(metrics["val"]["threshold"]),
        "metrics": {s: {k: float(metrics[s][k]) for k in KEPT_METRICS} for s in ("val", "test")},
        "source": source,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    torch.save(bundle, tmp)
    tmp.replace(out)
    return out


def load_bundle(path: Path = BUNDLE, device: torch.device | None = None) -> Bundle:
    """The bundle at ``path`` with the model in eval mode on ``device`` (default: the GPU if there
    is one). The default bundle is built from the training run on first use."""
    path = Path(path)
    if not path.exists():
        if path != BUNDLE:
            raise FileNotFoundError(path)
        if not (RUN / "best.pt").exists():
            raise FileNotFoundError(
                f"{path} not found and there is no training run at {RUN} to build it from: "
                "copy model.pt from a machine that has it"
            )
        build_bundle()
    b = torch.load(path, map_location="cpu", weights_only=True)
    model = Embedder(b["emb_dim"])
    model.load_state_dict(b["model"])
    model.eval().to(device or _device())
    return Bundle(
        model, b["speakers"], b["centroids"], b["threshold"], b["metrics"], b["source"], b["norm"]
    )


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# --- decision -------------------------------------------------------------------------------------


@dataclass
class Windows:
    """The 3 s windows of one recording that hold enough speech, and their embeddings."""

    start_s: np.ndarray  # [N] window start, seconds from the beginning of the recording
    speech: np.ndarray  # [N] share of speech frames in the window
    emb: torch.Tensor  # [N, emb_dim], unit rows

    def __len__(self) -> int:
        return len(self.start_s)


@dataclass
class Result:
    """Decision for one recording."""

    allowed: bool
    speaker: str  # the closest enrolled speaker (also when the recording is rejected)
    score: float  # mean cosine to that speaker's centroid over the windows
    threshold: float
    scores: dict[str, float]  # mean cosine per enrolled speaker
    windows: pd.DataFrame = field(repr=False)  # per window: start_s, speech, speaker, score


def decode(data: bytes, suffix: str = ".wav") -> np.ndarray:
    """Audio file content -> int16 mono 16 kHz, with the dataset's decoder (``load_pcm``)."""
    with tempfile.NamedTemporaryFile(suffix=suffix) as f:
        f.write(data)
        f.flush()
        return load_pcm(f.name)


def window_embeddings(pcm: np.ndarray, bundle: Bundle) -> Windows:
    """Cut ``pcm`` (int16, 16 kHz) like a train recording (3 s windows every 1.5 s between the
    first and the last speech frame, kept if >= 60 % speech) and embed every window."""
    active = speech_frames(pcm)
    starts = clip_starts(active, HOP_FRAMES["train"])
    if not starts:
        return Windows(np.zeros(0), np.zeros(0), torch.zeros(0, bundle.centroids.shape[1]))
    clips = [pcm[k * FRAME : k * FRAME + CLIP] for k in starts]
    return Windows(
        np.array(starts) * FRAME / SR,
        np.array([active[k : k + CLIP_FRAMES].mean() for k in starts]),
        embed(bundle.model, clips, bundle.norm),
    )


def decide(
    windows: Windows,
    bundle: Bundle,
    threshold: float | None = None,
    extra: dict[str, torch.Tensor] | None = None,
) -> Result | None:
    """Decision from embedded windows; None if there is no window. ``extra``: centroids of
    speakers enrolled on top of the bundle's (name -> unit vector). ``threshold=None``: the
    bundle's validation threshold."""
    if len(windows) == 0:
        return None
    thr = bundle.threshold if threshold is None else float(threshold)
    names = bundle.speakers + list(extra or {})
    cents = torch.cat([bundle.centroids, *(c[None] for c in (extra or {}).values())])
    cos = (windows.emb @ cents.T).numpy()  # [N windows, S speakers]
    mean = cos.mean(axis=0)
    best = int(mean.argmax())
    table = pd.DataFrame(
        {
            "start_s": windows.start_s,
            "speech": windows.speech,
            "speaker": [names[i] for i in cos.argmax(axis=1)],
            "score": cos.max(axis=1),
        }
    )
    scores = {n: float(v) for n, v in zip(names, mean, strict=True)}
    return Result(bool(mean[best] >= thr), names[best], float(mean[best]), thr, scores, table)


def verify(
    pcm: np.ndarray,
    bundle: Bundle,
    threshold: float | None = None,
    extra: dict[str, torch.Tensor] | None = None,
) -> Result | None:
    """Decision for an int16 16 kHz recording; None if no 3 s window holds enough speech."""
    return decide(window_embeddings(pcm, bundle), bundle, threshold, extra)


def centroid(windows: list[Windows]) -> torch.Tensor | None:
    """Unit centroid of every window of several recordings (enrollment); None without windows."""
    emb = torch.cat([w.emb for w in windows]) if windows else torch.zeros(0, 1)
    return F.normalize(emb.mean(dim=0), dim=0) if len(emb) else None


# --- user interface -------------------------------------------------------------------------------

AUDIO_TYPES = ["wav", "flac", "ogg", "oga", "mp3", "m4a"]
NO_SPEECH = (
    f"No 3-second window with at least {MIN_SPEECH_RATIO:.0%} speech in this recording. "
    "Speak without long pauses for 4 seconds or more."
)
# one-hue ramp of the spectrogram (light -> dark blue) and the inks of each Streamlit theme
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
INK = {
    "light": {"bar": "#257de0", "text": "#191919", "muted": "#666666", "grid": "#e6e6e6"},
    "dark": {"bar": "#338ced", "text": "#efefef", "muted": "#9c9c9c", "grid": "#383838"},
}


def _scores_chart(result: Result, ink: dict[str, str]):
    """Bar per enrolled speaker (mean cosine, best first) with the threshold as a dashed line."""
    import altair as alt

    df = pd.DataFrame({"speaker": list(result.scores), "cosine": list(result.scores.values())})
    low = min(0.0, float(df.cosine.min()) - 0.05)
    x = alt.X(
        "cosine:Q",
        title="mean cosine to the speaker's centroid",
        scale=alt.Scale(domain=[low, 1.0]),
        axis=alt.Axis(
            tickCount=5,
            gridColor=ink["grid"],
            domainColor=ink["grid"],
            tickColor=ink["grid"],
            labelColor=ink["muted"],
            titleColor=ink["muted"],
        ),
    )
    names = alt.Axis(domain=False, ticks=False, labelColor=ink["text"])
    y = alt.Y("speaker:N", sort="-x", title=None, axis=names)
    tip = [alt.Tooltip("speaker:N"), alt.Tooltip("cosine:Q", format=".3f")]
    bars = alt.Chart(df).mark_bar(size=18, cornerRadiusEnd=4, color=ink["bar"])
    values = alt.Chart(df).mark_text(align="left", dx=5, color=ink["text"])
    limit = alt.Chart(pd.DataFrame({"threshold": [result.threshold]}))
    rule = limit.mark_rule(strokeWidth=1.5, strokeDash=[6, 4], color=ink["muted"])
    name = limit.mark_text(align="left", dx=4, dy=-6, baseline="bottom", color=ink["muted"])
    return alt.layer(
        bars.encode(x=x, y=y, tooltip=tip),
        rule.encode(x="threshold:Q", tooltip=[alt.Tooltip("threshold:Q", format=".3f")]),
        values.encode(x=x, y=y, text=alt.Text("cosine:Q", format=".3f")),
        name.encode(
            x="threshold:Q", y=alt.value(0), text=alt.value(f"threshold {result.threshold:.3f}")
        ),
    ).properties(
        height=max(96, 34 * len(df)),
        padding={"top": 18, "bottom": 5, "left": 5, "right": 5},
        view=alt.ViewConfig(strokeWidth=0),
    )


def _spectrogram(pcm: np.ndarray, windows: Windows, dark: bool):
    """Log-mel of the whole recording (dB, 80 dB range); brackets mark the scored windows."""
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import Figure  # not pyplot: its figure registry is global and grows

    ink = INK["dark" if dark else "light"]
    with torch.no_grad():
        mel = _TO_DB(_MEL(torch.from_numpy(np.asarray(pcm, dtype=np.float32) / 32768.0))).numpy()
    ramp = BLUE_RAMP[::-1] if dark else BLUE_RAMP  # quiet bands recede towards the page
    fig = Figure(figsize=(7.0, 2.3), dpi=150)
    fig.patch.set_alpha(0.0)
    ax = fig.subplots()
    ax.imshow(
        mel,
        origin="lower",
        aspect="auto",
        cmap=LinearSegmentedColormap.from_list("blue", ramp),
        extent=(0.0, len(pcm) / SR, 0, N_MELS),
    )
    for i, a in enumerate(windows.start_s):  # two rows: neighbouring windows overlap by half
        ends, row = [a + 0.04, a + CLIP / SR - 0.04], N_MELS + 3 + 4 * (i % 2)
        ax.plot(ends, [row, row], color=ink["muted"], lw=1.5, marker="|", ms=7, mew=1.5)
    ax.set_ylim(0, N_MELS + 10 if len(windows) else N_MELS)
    ax.set_yticks([0, 40, 80])
    ax.set_xlabel("time, s", color=ink["muted"])
    ax.set_ylabel("mel band", color=ink["muted"])
    ax.tick_params(colors=ink["muted"], length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.tight_layout()
    return fig


def main() -> None:
    """The Streamlit page."""
    import streamlit as st

    st.set_page_config(page_title="Voice intercom", layout="centered")
    bundle = st.cache_resource(load_bundle, show_spinner="Loading the model…")()
    dark = st.context.theme.type == "dark"
    ink = INK["dark" if dark else "light"]
    state = st.session_state
    state.setdefault("enrolled", {})  # name -> unit centroid; lives as long as the browser tab
    state.setdefault("enroll_round", 0)  # bumped after an enrollment: gives its inputs fresh keys

    @st.cache_data(show_spinner="Listening…", max_entries=64)
    def analyse(digest: str, _data: bytes, suffix: str) -> tuple[np.ndarray, ...]:
        """Decoded samples and the fields of ``Windows`` for one recording, cached by content
        hash. Plain arrays only: the cache pickles its values, and the classes of this script are
        redefined on every rerun."""
        pcm = decode(_data, suffix)
        w = window_embeddings(pcm, bundle)
        return pcm, w.start_s, w.speech, w.emb.numpy()

    def read(upload) -> tuple[np.ndarray, Windows] | None:
        """``analyse`` an uploaded / recorded file; shows the decoder's error instead of raising."""
        data = upload.getvalue()
        suffix = Path(upload.name or "").suffix.lower() or ".wav"
        try:
            pcm, start_s, speech, emb = analyse(hashlib.sha256(data).hexdigest(), data, suffix)
        except Exception as e:  # noqa: BLE001  (any decoder failure is a message, not a crash)
            st.error(f"Could not read {upload.name or 'the recording'}: {e}")
            return None
        return pcm, Windows(start_s, speech, torch.from_numpy(emb))

    # --- sidebar: threshold and enrollment --------------------------------------------------------
    with st.sidebar:
        st.header("Decision threshold")
        default = round(bundle.threshold, 3)
        threshold = st.slider(
            "Accept when the score is at least",
            0.0,
            1.0,
            default,
            0.001,
            format="%.3f",
            help="The default is the EER point of the validation split (FAR = FRR there).",
        )
        if threshold == default:  # the slider shows 3 decimals; decide with the exact value
            threshold = bundle.threshold
        st.caption(f"Validation threshold: {bundle.threshold:.3f}")

        st.header("Enrolled speakers")
        st.write("Team: " + ", ".join(bundle.speakers))
        for name in list(state.enrolled):
            left, right = st.columns([3, 2], vertical_alignment="center")
            left.write(f"{name} (this session)")
            if right.button("Remove", key=f"remove-{name}"):
                del state.enrolled[name]
                st.rerun()

        st.subheader("Add a voice")
        st.caption("Allowed until this browser tab is closed. Use 10 seconds of speech or more.")
        k = state.enroll_round
        new_name = st.text_input("Name", key=f"enroll-name-{k}").strip()
        new_mic = st.audio_input("Record", key=f"enroll-mic-{k}")
        new_files = st.file_uploader(
            "or upload recordings", AUDIO_TYPES, accept_multiple_files=True, key=f"enroll-files-{k}"
        )
        if st.button("Enroll", type="primary"):
            uploads = [u for u in [new_mic, *new_files] if u is not None]
            if not new_name:
                st.error("Enter a name.")
            elif new_name in bundle.speakers or new_name in state.enrolled:
                st.error(f"{new_name} is already enrolled.")
            elif not uploads:
                st.error("Record or upload at least one recording.")
            else:
                analysed = [r for r in map(read, uploads) if r is not None]
                vector = centroid([w for _, w in analysed])
                if len(analysed) < len(uploads):
                    pass  # ``read`` has shown which file failed; nothing is enrolled
                elif vector is None:
                    st.error(NO_SPEECH)
                else:
                    state.enrolled[new_name] = vector
                    state.enroll_round += 1
                    st.rerun()

    # --- page: recording -> decision --------------------------------------------------------------
    st.title("Voice intercom")
    val, test = bundle.metrics["val"], bundle.metrics["test"]
    st.caption(
        "ResNet-34 speaker embedder trained from scratch with a triplet loss. "
        f"Per 3-second clip: EER {val['eer']:.2%} on validation and {test['eer']:.2%} on test. "
        f"At the validation threshold the test FAR is {test['far']:.2%} "
        f"and the test FRR is {test['frr']:.2%}."
    )
    mic_tab, file_tab = st.tabs(["Microphone", "File"])
    with mic_tab:
        mic = st.audio_input("Record 4 seconds of speech or more")
    with file_tab:
        file = st.file_uploader("Upload a recording", AUDIO_TYPES)
        if file is not None:
            st.audio(file)
    upload = file if file is not None else mic
    if upload is None:
        st.info("Record or upload a voice to check it.")
        return
    if file is not None and mic is not None:
        st.caption(f"Checking the uploaded file {file.name}. Remove it to check the microphone.")
    analysed = read(upload)
    if analysed is None:
        return
    pcm, windows = analysed
    result = decide(windows, bundle, threshold, state.enrolled)
    if result is None:
        st.warning(NO_SPEECH)
        if len(pcm) > N_FFT:  # the mel transform needs more than half an FFT window
            st.pyplot(_spectrogram(pcm, windows, dark))
        return

    if result.allowed:
        st.success(f"**ALLOWED**: the voice matches {result.speaker}.", icon=":material/lock_open:")
    else:
        st.error(
            f"**NOT ALLOWED**: the closest speaker is {result.speaker}, below the threshold.",
            icon=":material/lock:",
        )
    a, b, c = st.columns(3)
    a.metric("Score", f"{result.score:.3f}")
    b.metric("Threshold", f"{result.threshold:.3f}")
    c.metric("Margin", f"{result.score - result.threshold:+.3f}")

    st.subheader("Score per enrolled speaker")
    st.altair_chart(_scores_chart(result, ink))

    st.subheader("Spectrogram")
    st.caption(
        f"Log-mel of the recording, {len(pcm) / SR:.1f} s. The lines above it are the "
        f"{len(windows)} scored 3-second window(s)."
    )
    st.pyplot(_spectrogram(pcm, windows, dark))

    st.subheader("Windows")
    st.dataframe(
        result.windows,
        hide_index=True,
        column_config={
            "start_s": st.column_config.NumberColumn("Start, s", format="%.2f"),
            "speech": st.column_config.NumberColumn("Speech", format="percent"),
            "speaker": st.column_config.TextColumn("Closest speaker"),
            "score": st.column_config.NumberColumn("Cosine", format="%.3f"),
        },
    )
    with st.expander("How the decision is made"):
        st.markdown(
            "1. The recording is resampled to 16 kHz mono and cut into 3-second windows every "
            f"1.5 s; a window is used if at least {MIN_SPEECH_RATIO:.0%} of it is speech.\n"
            "2. Each window is scaled to the same speech level and turned into an 80-band "
            "log-mel spectrogram, the input of the network.\n"
            "3. ResNet-34 maps the spectrogram to a 256-number vector of unit length.\n"
            "4. The score of an enrolled speaker is the cosine between that vector and the "
            "speaker's mean vector, averaged over the windows.\n"
            "5. The door opens if the best score reaches the threshold.\n\n"
            f"Model: `{bundle.source}`."
        )


if __name__ == "__main__":
    main()
