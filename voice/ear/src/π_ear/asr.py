"""The recognisers: *what* was said. Frozen sensors, pluggable, measured.

Every recogniser is a callable ``samples -> Hypothesis``: a text, its words with
their times and their log-probabilities when the model gives them, and the
language. Nothing here decides which reading is right; that is ``words.py``.

International by default, measured 2026-10-20 on real and synthetic speech
(``voice/ear/IDEAS.md``, "v2, the what"):

    recogniser            WER en   WER fr   s per s of audio   words invented on noise
    parakeet-v3 (fast)     3 %      6 %         0.16                2 / 10
    whisper-turbo (slow)   2 %      9 %         1.14                8 / 10
    whisper-small          2 %     19 %         0.89                6 / 10
    canary-180m            1 %     15 %         0.25                2-9 / 10

Parakeet TDT 0.6b v3 (25 European languages, punctuation, word times) hears
first; Whisper turbo (99 languages) hears again in the silences. Two different
models on purpose: where they disagree is where the ear does not know.

Anything else plugs in by name (``REGISTRY``) or by import path
(``PI_EAR_FAST=mypackage.module:factory``): a factory takes the models directory
and returns a callable ``samples -> Hypothesis``, optionally ``language=`` too.
"""

from __future__ import annotations

import importlib
import inspect
import json
import math
import re
import shutil
import subprocess
import tempfile
import threading
import wave
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from π_ear import contract


@dataclass(frozen=True, slots=True)
class Word:
    text: str
    t0: float
    t1: float
    logp: float | None  # mean token log-probability, when the recogniser gives one


@dataclass(frozen=True, slots=True)
class Hypothesis:
    text: str
    words: tuple[Word, ...] = field(default_factory=tuple)
    language: str | None = None
    source: str = ""

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "language": self.language,
            "source": self.source,
            "words": [[w.text, round(w.t0, 2), round(w.t1, 2), w.logp] for w in self.words],
        }

    @classmethod
    def from_dict(cls, raw: dict | None) -> Hypothesis | None:
        if not raw:
            return None
        words = tuple(Word(t, a, b, p) for t, a, b, p in raw.get("words", []))
        return cls(raw["text"], words, raw.get("language"), raw.get("source", ""))


Recognizer = Callable[[np.ndarray], Hypothesis]


def takes_language(recognizer) -> bool:
    try:
        parameters = inspect.signature(recognizer).parameters
    except (TypeError, ValueError):
        return False
    return "language" in parameters or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters.values()
    )


def read(recognizer, samples: np.ndarray, language: str | None = None) -> Hypothesis:
    """Call any recogniser; the language goes only to those that take one."""
    if language is not None and takes_language(recognizer):
        return recognizer(samples, language=language)
    return recognizer(samples)


def words_of(tokens, times, logps, end: float) -> tuple[Word, ...]:
    """Tokens to words: a token that starts with a space (or ``▁``) starts a word."""
    words: list[Word] = []
    current, start, scores = "", 0.0, []

    def at(index: int) -> float:
        return times[index] if index < len(times) else end

    for index, token in enumerate(tokens):
        begins = token.startswith((" ", "▁")) or not current
        if begins and current.strip():
            words.append(_word(current, start, at(index), scores))
            current, scores = "", []
        if begins and not current:
            start = at(index)
        current += token.replace("▁", " ")
        if logps is not None and index < len(logps):
            scores.append(float(logps[index]))
    if current.strip():
        words.append(_word(current, start, end, scores))
    return tuple(words)


def words_of_segments(texts, starts, end: float) -> tuple[Word, ...]:
    """Whisper's sentences with their start times, to words: each sentence's words share
    its span evenly (sherpa-onnx's Whisper gives segment times, not token times). Coarse,
    but enough to give each piece of a long reading the words said during it."""
    words: list[Word] = []
    bounds = list(starts) + [end]
    for text, t0, t1 in zip(texts, bounds, bounds[1:], strict=False):
        said = text.split()
        step = (max(t1, t0) - t0) / max(len(said), 1)
        words += [Word(w, t0 + i * step, t0 + (i + 1) * step, None) for i, w in enumerate(said)]
    return tuple(words)


def _word(text: str, t0: float, t1: float, scores: list[float]) -> Word:
    return Word(text.strip(), float(t0), float(t1), float(np.mean(scores)) if scores else None)


class Sherpa:
    """Any sherpa-onnx offline recogniser, wrapped into a ``Recognizer``.

    ``language``: the model's own setting (``whisper.language`` or Canary's source and
    target), changed in place per call and back (measured: no cost), so one loaded
    model serves every voice in its own language. Models without one ignore it.
    """

    def __init__(self, name: str, recognizer, language: str | None = None, setting=None):
        self.name = name
        self.recognizer = recognizer
        self.language = language
        self.setting = setting  # config -> the object and attribute(s) that hold the language
        self.current = language or ""
        self.lock = threading.Lock()  # one model, shared: its language is set per call

    def _set(self, language: str) -> None:
        if self.setting is None or language == self.current:
            return
        config = self.recognizer.config
        for holder, attribute in self.setting(config):
            setattr(holder, attribute, language)
        self.recognizer.recognizer.set_config(config)
        self.current = language

    def __call__(self, samples: np.ndarray, language: str | None = None) -> Hypothesis:
        with self.lock:
            return self._read(samples, language)

    def _read(self, samples: np.ndarray, language: str | None) -> Hypothesis:
        self._set(language or self.language or "")
        stream = self.recognizer.create_stream()
        stream.accept_waveform(contract.RATE, samples)
        self.recognizer.decode_stream(stream)
        result = stream.result
        logps = list(result.ys_log_probs) if len(result.ys_log_probs) else None
        end = len(samples) / contract.RATE
        if len(result.timestamps) or not len(result.segment_timestamps):
            words = words_of(list(result.tokens), list(result.timestamps), logps, end)
        else:
            words = words_of_segments(
                list(result.segment_texts), list(result.segment_timestamps), end
            )
        language = (result.lang or "").strip("<|>") or self.language
        return Hypothesis(result.text.strip(), words, language, self.name)


def _parakeet(models: Path) -> Sherpa:
    import sherpa_onnx

    root = models / "sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8"
    return Sherpa(
        "parakeet-v3",
        sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(root / "encoder.int8.onnx"),
            decoder=str(root / "decoder.int8.onnx"),
            joiner=str(root / "joiner.int8.onnx"),
            tokens=str(root / "tokens.txt"),
            num_threads=contract.THREADS,
            model_type="nemo_transducer",
        ),
    )


WHISPER_FILES = {
    "tiny": "ggml-tiny.bin",
    "base": "ggml-base.bin",
    "small": "ggml-small.bin",
    "turbo": "ggml-large-v3-turbo-q5_0.bin",
}


def _whisper_device() -> tuple[str, list[str]]:
    binary = shutil.which("whisper-cli")
    if not binary:
        raise RuntimeError("whisper-cli is absent")
    runtime = Path(binary).resolve().parent.parent
    backend_file = runtime / "backend"
    backend = backend_file.read_text(encoding="utf-8").strip() if backend_file.exists() else ""
    libs = subprocess.run(["ldd", binary], capture_output=True, text=True, check=True).stdout
    pci = subprocess.run(["lspci"], capture_output=True, text=True, check=False).stdout
    xpu = (backend == "vulkan" or "libggml-vulkan" in libs) and bool(
        re.search(r"(?:VGA|3D|Display).*Intel", pci, re.IGNORECASE)
    )
    cuda = (backend == "cuda" or "libggml-cuda" in libs) and shutil.which("nvidia-smi") is not None
    requested = contract.WHISPER_DEVICE
    if requested == "auto":
        selected = (
            "xpu"
            if xpu
            else "cuda"
            if cuda
            else "gpu"
            if backend == "vulkan" or "libggml-vulkan" in libs
            else "cpu"
        )
    else:
        selected = requested
    if selected == "xpu" and not xpu:
        raise RuntimeError("PI_WHISPER_DEVICE=xpu mais Intel/Vulkan est indisponible")
    if selected == "cuda" and not cuda:
        raise RuntimeError("PI_WHISPER_DEVICE=cuda mais NVIDIA/CUDA est indisponible")
    if selected not in {"xpu", "cuda", "gpu", "cpu"}:
        raise RuntimeError("PI_WHISPER_DEVICE doit etre auto, xpu, cuda ou cpu")
    return selected, ["--no-gpu"] if selected == "cpu" else ["--device", "0"]


def _wav(path: Path, samples: np.ndarray) -> None:
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as out:
        out.setnchannels(contract.CHANNELS)
        out.setsampwidth(contract.SAMPLE_BYTES)
        out.setframerate(contract.RATE)
        out.writeframes(pcm.tobytes())


def _whisper_read(size: str, samples: np.ndarray, language: str | None = None) -> Hypothesis:
    model = contract.WHISPER_MODELS / WHISPER_FILES[size]
    if not model.exists():
        raise RuntimeError(f"modele whisper.cpp absent: {model}")
    selected, device = _whisper_device()
    with tempfile.TemporaryDirectory(prefix="pi-whisper-") as directory:
        root = Path(directory)
        audio, output = root / "audio.wav", root / "reading"
        _wav(audio, samples)
        command = [
            "whisper-cli",
            "-m",
            str(model),
            "-f",
            str(audio),
            "-l",
            language or "auto",
            "-t",
            str(contract.THREADS),
            "-ojf",
            "-of",
            str(output),
            "-np",
            *device,
        ]
        subprocess.run(command, check=True, capture_output=True, text=True)
        raw = json.loads(output.with_suffix(".json").read_text(encoding="utf-8"))
    tokens = [
        token
        for segment in raw.get("transcription", [])
        for token in segment.get("tokens", [])
        if not token.get("text", "").startswith("[_")
    ]
    words = words_of(
        [token.get("text", "") for token in tokens],
        [token.get("offsets", {}).get("from", 0) / 1000 for token in tokens],
        [math.log(max(float(token.get("p", 0)), 1e-12)) for token in tokens],
        len(samples) / contract.RATE,
    )
    text = "".join(segment.get("text", "") for segment in raw.get("transcription", [])).strip()
    return Hypothesis(
        text, words, raw.get("result", {}).get("language"), f"whisper-{size}-{selected}"
    )


def detect_language(samples: np.ndarray, size: str = "base") -> str:
    return _whisper_read(size, samples).language or ""


class WhisperCpp:
    """GPU-aware whisper.cpp recogniser backed by the shared GGML model store."""

    window_s = 30.0

    def __init__(self, size: str):
        self.size = size
        self.name = f"whisper-{size}"

    def __call__(self, samples: np.ndarray, language: str | None = None) -> Hypothesis:
        return _whisper_read(self.size, samples, language or contract.LANGUAGE or None)


def _whisper(size: str):
    def build(models: Path) -> WhisperCpp:
        del models
        return WhisperCpp(size)

    return build


def _canary(models: Path) -> Sherpa:
    """Canary needs its language: the ear's ``PI_EAR_LANGUAGE``, English otherwise."""
    import sherpa_onnx

    root = models / "sherpa-onnx-nemo-canary-180m-flash-en-es-de-fr-int8"
    language = contract.LANGUAGE or "en"
    return Sherpa(
        "canary-180m",
        sherpa_onnx.OfflineRecognizer.from_nemo_canary(
            encoder=str(root / "encoder.int8.onnx"),
            decoder=str(root / "decoder.int8.onnx"),
            tokens=str(root / "tokens.txt"),
            src_lang=language,
            tgt_lang=language,
            num_threads=contract.THREADS,
        ),
        language,
        lambda config: [
            (config.model_config.canary, "src_lang"),
            (config.model_config.canary, "tgt_lang"),
        ],
    )


REGISTRY: dict[str, tuple[str, Callable[[Path], Recognizer]]] = {
    "parakeet-v3": ("sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8", _parakeet),
    "whisper-turbo": (WHISPER_FILES["turbo"], _whisper("turbo")),
    "whisper-small": (WHISPER_FILES["small"], _whisper("small")),
    "whisper-base": (WHISPER_FILES["base"], _whisper("base")),
    "canary-180m": ("sherpa-onnx-nemo-canary-180m-flash-en-es-de-fr-int8", _canary),
}
# The languages a model can be told (its source language): Canary's four.
TELLS = {"canary-180m": ("en", "es", "de", "fr")}
# The longest audio a model reads whole: Whisper's encoder sees 30 s. The scribe
# cuts pieces strictly shorter.
WINDOW_S = {"whisper-turbo": 30.0, "whisper-small": 30.0, "whisper-base": 30.0}


def window_s(recognizer) -> float | None:
    """The longest audio this recogniser reads whole, if it has one."""
    return getattr(recognizer, "window_s", None) or WINDOW_S.get(getattr(recognizer, "name", ""))


def available(name: str, models: Path) -> bool:
    if not name or name == "none":
        return False
    if ":" in name:
        return True
    if name not in REGISTRY:
        return False
    if name.startswith("whisper-"):
        size = name.removeprefix("whisper-")
        return (contract.WHISPER_MODELS / WHISPER_FILES[size]).exists()
    return (models / REGISTRY[name][0]).exists()


_LOADED: dict[tuple[str, str], Recognizer] = {}
_LOADING = threading.Lock()


def build(name: str, models: Path) -> Recognizer | None:
    """A recogniser by registry name or ``module:factory``; None if absent or ``none``.

    One instance per model and process: Whisper turbo is a gigabyte, and every ear that
    loaded its own (tests, a reset) ran this container out of memory (measured)."""
    if not available(name, models):
        return None
    with _LOADING:
        key = (name, str(models))
        if key not in _LOADED:
            if ":" in name:
                module, factory = name.split(":", 1)
                _LOADED[key] = getattr(importlib.import_module(module), factory)(models)
            else:
                _LOADED[key] = REGISTRY[name][1](models)
        return _LOADED[key]
