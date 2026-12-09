from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Protocol

import numpy as np

from .audio import AudioReadError, read_wav
from .context_split import POSITIVE_CONTROLS, _stratum, context_label
from .contrast_calibration import EQUIVALENCE_MARGIN, FAMILY_ALPHA
from .mandarin import collect_observations, structure_for
from .oto import OtoEntry, load_voicebank
from .prefixmap import affix_pairs, load_prefix_maps


VOWEL_MS = 200.0
WINDOW_AFTER_BOUNDARY_MS = 100.0
CROSSFADE_MS = 5.0
BOOTSTRAP = 2000
SIGN_FLIPS = 4000
DEFAULT_MODEL = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"


class Judge(Protocol):
    def posteriors(self, audio: np.ndarray, sample_rate: int) -> tuple[np.ndarray, float]:
        """Frame-wise class probabilities (frames x classes) and frames per second."""


class Wav2Vec2Judge:
    def __init__(self, model: str = DEFAULT_MODEL, device: str | None = None) -> None:
        import os

        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        import torch
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

        self._torch = torch
        if device is None:
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = device
        self.extractor = Wav2Vec2FeatureExtractor.from_pretrained(model)
        self.model = Wav2Vec2ForCTC.from_pretrained(model).to(device).eval()
        self.rate = self.extractor.sampling_rate
        blank = self.model.config.pad_token_id
        size = self.model.config.vocab_size
        self.keep = np.array([index for index in range(size) if index != blank])

    def posteriors(self, audio: np.ndarray, sample_rate: int) -> tuple[np.ndarray, float]:
        if sample_rate != self.rate:
            positions = np.arange(0, len(audio), sample_rate / self.rate)
            audio = np.interp(positions, np.arange(len(audio)), audio)
        inputs = self.extractor(audio, sampling_rate=self.rate, return_tensors="pt")
        with self._torch.no_grad():
            logits = self.model(inputs.input_values.to(self.device)).logits[0]
        probabilities = self._torch.softmax(logits, dim=-1).cpu().numpy()[:, self.keep]
        frames_per_second = len(probabilities) / (len(audio) / self.rate)
        return probabilities, frames_per_second


def _patch_torchaudio() -> None:
    import torchaudio

    for name in ("set_audio_backend", "get_audio_backend"):
        if not hasattr(torchaudio, name):
            setattr(torchaudio, name, lambda *args, **kwargs: None)


class EmbeddingJudge:
    def __init__(self, model: str = DEFAULT_MODEL, device: str | None = None, layer: int | None = None) -> None:
        import os

        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        import torch
        from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

        self._torch = torch
        if device is None:
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = device
        self.extractor = Wav2Vec2FeatureExtractor.from_pretrained(model)
        self.model = Wav2Vec2Model.from_pretrained(model).to(device).eval()
        self.rate = self.extractor.sampling_rate
        layers = self.model.config.num_hidden_layers
        self.layer = layer if layer is not None else layers // 2

    def represent(self, audio: np.ndarray, sample_rate: int, boundary: int) -> np.ndarray:
        if sample_rate != self.rate:
            positions = np.arange(0, len(audio), sample_rate / self.rate)
            audio = np.interp(positions, np.arange(len(audio)), audio)
            boundary = int(boundary * self.rate / sample_rate)
        inputs = self.extractor(audio, sampling_rate=self.rate, return_tensors="pt")
        with self._torch.no_grad():
            output = self.model(inputs.input_values.to(self.device), output_hidden_states=True)
        states = output.hidden_states[self.layer][0].cpu().numpy()
        frames_per_second = len(states) / (len(audio) / self.rate)
        seconds = boundary / self.rate + WINDOW_AFTER_BOUNDARY_MS / 1000.0
        frames = max(1, min(len(states), int(round(seconds * frames_per_second))))
        return states[:frames].mean(axis=0)

    def distance(self, original: np.ndarray, substituted: np.ndarray) -> float:
        return cosine_distance(original, substituted)


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denominator <= 0:
        return 0.0
    return 1.0 - float(np.dot(a, b)) / denominator


class SingMOSJudge:
    def __init__(self, model: str = "singmos_pro", device: str | None = None) -> None:
        import torch

        _patch_torchaudio()

        self._torch = torch
        if device is None:
            device = "cpu"
        self.device = device
        self.rate = 16000
        self.model = torch.hub.load("South-Twilight/SingMOS:v1.1.2", model, trust_repo=True).to(device).eval()

    def represent(self, audio: np.ndarray, sample_rate: int, boundary: int) -> float:
        if sample_rate != self.rate:
            positions = np.arange(0, len(audio), sample_rate / self.rate)
            audio = np.interp(positions, np.arange(len(audio)), audio)
        wave = self._torch.tensor(audio, dtype=self._torch.float32).unsqueeze(0).to(self.device)
        length = self._torch.tensor([wave.shape[1]], dtype=self._torch.long).to(self.device)
        with self._torch.no_grad():
            return float(self.model(wave, length).reshape(-1)[0])

    def distance(self, original: float, substituted: float) -> float:
        return original - substituted


@dataclass(frozen=True)
class CvSample:
    base_unit: str
    context: str
    stratum: str
    audio: np.ndarray
    sample_rate: int
    boundary: int


@dataclass(frozen=True)
class JudgedPair:
    left: str
    right: str
    targets: int
    effect: float | None
    upper_bound: float | None
    margin: float | None
    p_value: float | None
    verdict: str


@dataclass(frozen=True)
class BaseJudgement:
    base_unit: str
    counts: dict[str, int]
    pairs: tuple[JudgedPair, ...]


@dataclass(frozen=True)
class RecognizerAnalysis:
    voicebank: Path
    renders: int
    positive_scale: float | None
    bases: dict[str, BaseJudgement]


def collect_cv_samples(root: Path, bases: set[str] | None = None) -> list[CvSample]:
    root = root.expanduser().resolve()
    entries, _ = load_voicebank(root)
    entries = [entry for entry in entries if entry.wav_path.exists()]
    affixes = affix_pairs(load_prefix_maps(root))
    samples: list[CvSample] = []
    cache: dict[Path, tuple[np.ndarray, int]] = {}
    seen: set[tuple[Path, int]] = set()
    for observation in collect_observations(entries, affixes):
        structure = structure_for(observation)
        base = structure.onset
        if base is None or (bases is not None and base not in bases):
            continue
        context = context_label(base, structure.final)
        if context is None:
            continue
        entry = observation.entry
        key = (entry.wav_path, round(entry.offset))
        if key in seen:
            continue
        seen.add(key)
        try:
            sample = _cut(entry, cache)
        except AudioReadError:
            continue
        audio, sample_rate, boundary = sample
        samples.append(
            CvSample(base, context, _stratum(root, entry, affixes), audio, sample_rate, boundary)
        )
    return samples


def _cut(entry: OtoEntry, cache: dict) -> tuple[np.ndarray, int, int]:
    if entry.wav_path not in cache:
        cache.clear()
        cache[entry.wav_path] = read_wav(entry.wav_path)
    audio, sample_rate = cache[entry.wav_path]
    start = int(max(entry.offset, 0.0) * sample_rate / 1000.0)
    boundary = int((entry.offset + entry.preutterance) * sample_rate / 1000.0)
    end = boundary + int(VOWEL_MS * sample_rate / 1000.0)
    if boundary - start < int(0.01 * sample_rate) or end > len(audio):
        raise AudioReadError("CV region is too short or outside the WAV")
    return audio[start:end].copy(), sample_rate, boundary - start


def _rms(samples: np.ndarray) -> float:
    return float(np.sqrt(np.mean(samples ** 2))) if len(samples) else 0.0


def splice(target: CvSample, donor: CvSample) -> tuple[np.ndarray, int]:
    consonant = donor.audio[: donor.boundary].copy()
    reference = _rms(target.audio[: target.boundary])
    level = _rms(consonant)
    if level > 1e-9 and reference > 1e-9:
        consonant *= reference / level
    vowel = target.audio[target.boundary:]
    fade = min(int(CROSSFADE_MS * target.sample_rate / 1000.0), len(consonant), len(vowel))
    if fade > 1:
        ramp = np.linspace(0.0, 1.0, fade)
        joint = consonant[-fade:] * (1 - ramp) + vowel[:fade] * ramp
        audio = np.concatenate([consonant[:-fade], joint, vowel[fade:]])
    else:
        audio = np.concatenate([consonant, vowel])
    return audio, len(consonant) - max(fade, 0) // 2


def _distribution(judge: Judge, audio: np.ndarray, sample_rate: int, boundary: int) -> np.ndarray:
    probabilities, frames_per_second = judge.posteriors(audio, sample_rate)
    seconds = boundary / sample_rate + WINDOW_AFTER_BOUNDARY_MS / 1000.0
    frames = max(1, min(len(probabilities), int(round(seconds * frames_per_second))))
    mean = probabilities[:frames].mean(axis=0)
    return mean / mean.sum()


def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
    m = 0.5 * (p + q)

    def kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0
        return float(np.sum(a[mask] * np.log(a[mask] / b[mask])))

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


class _Scorer:
    def __init__(self, judge, progress=None) -> None:
        self.judge = judge
        self.progress = progress
        self.renders = 0
        self._original: dict[int, object] = {}

    def _represent(self, audio: np.ndarray, sample_rate: int, boundary: int):
        if hasattr(self.judge, "represent"):
            return self.judge.represent(audio, sample_rate, boundary)
        return _distribution(self.judge, audio, sample_rate, boundary)

    def _distance(self, original, substituted) -> float:
        if hasattr(self.judge, "distance"):
            return self.judge.distance(original, substituted)
        return js_divergence(original, substituted)

    def original(self, sample: CvSample):
        key = id(sample)
        if key not in self._original:
            self._original[key] = self._represent(sample.audio, sample.sample_rate, sample.boundary)
            self.renders += 1
        return self._original[key]

    def change(self, target: CvSample, donors: list[CvSample]) -> float:
        scores = []
        for donor in donors:
            audio, boundary = splice(target, donor)
            scores.append(self._distance(self.original(target), self._represent(audio, target.sample_rate, boundary)))
            self.renders += 1
            if self.progress is not None and self.renders % 100 == 0:
                self.progress(self.renders)
        return float(np.median(scores))


def _pick(pool: list[CvSample], exclude: CvSample, count: int, rng: np.random.Generator) -> list[CvSample]:
    candidates = [item for item in pool if item is not exclude]
    if not candidates:
        return []
    order = rng.permutation(len(candidates))[:count]
    return [candidates[i] for i in order]


def analyze_recognizer(
    root: Path,
    judge,
    bases: set[str] | None = None,
    max_targets: int = 3,
    donors: int = 2,
    seed: int = 0,
    progress=None,
) -> RecognizerAnalysis:
    rng = np.random.default_rng(seed)
    partners: dict[str, set[str]] = defaultdict(set)
    for left, right in POSITIVE_CONTROLS:
        partners[left].add(right)
        partners[right].add(left)
    wanted = None if bases is None else bases | {p for base in bases for p in partners.get(base, ())}
    samples = collect_cv_samples(root, wanted)

    pools: dict[tuple[str, str], dict[str, list[CvSample]]] = defaultdict(lambda: defaultdict(list))
    by_base: dict[tuple[str, str], list[CvSample]] = defaultdict(list)
    for sample in samples:
        pools[(sample.stratum, sample.base_unit)][sample.context].append(sample)
        by_base[(sample.stratum, sample.base_unit)].append(sample)

    scorer = _Scorer(judge, progress)
    rows: dict[tuple[str, str, str], list[tuple[float, float]]] = defaultdict(list)
    positives: list[float] = []
    targets_base = sorted({s.base_unit for s in samples if bases is None or s.base_unit in bases})
    for (stratum, base), contexts in pools.items():
        if base not in targets_base:
            continue
        labels = sorted(contexts)
        for target_context in labels:
            targets = contexts[target_context]
            chosen = [targets[i] for i in rng.permutation(len(targets))[:max_targets]]
            for target in chosen:
                same = _pick(targets, target, donors, rng)
                if not same:
                    continue
                null = scorer.change(target, same)
                for partner in partners.get(base, ()):
                    other = by_base.get((stratum, partner), [])
                    if other:
                        positives.append(scorer.change(target, _pick(other, target, donors, rng)) - null)
                for other_context in labels:
                    if other_context == target_context:
                        continue
                    donors_other = _pick(contexts[other_context], target, donors, rng)
                    if donors_other:
                        key = (base, *sorted((target_context, other_context)))
                        rows[key].append((scorer.change(target, donors_other), null))

    scale = float(np.median(positives)) if positives else None
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for sample in samples:
        if sample.base_unit in targets_base:
            counts[sample.base_unit][sample.context] += 1

    results: dict[str, BaseJudgement] = {}
    for base in targets_base:
        labels = sorted(counts[base])
        comparisons = max(1, len(labels) * (len(labels) - 1) // 2)
        pairs = tuple(
            _judge_pair(base, left, right, rows.get((base, left, right), []), scale, comparisons, rng)
            for left, right in combinations(labels, 2)
        )
        results[base] = BaseJudgement(base, dict(counts[base]), pairs)
    return RecognizerAnalysis(root.expanduser().resolve(), scorer.renders, scale, results)


def _judge_pair(
    base: str,
    left: str,
    right: str,
    rows: list[tuple[float, float]],
    scale: float | None,
    comparisons: int,
    rng: np.random.Generator,
) -> JudgedPair:
    if len(rows) < 4 or scale is None or scale <= 0:
        return JudgedPair(left, right, len(rows), None, None, None, None, "untested")
    deltas = np.array([sub - null for sub, null in rows])
    effect = float(deltas.mean())
    boots = np.array([rng.choice(deltas, len(deltas)).mean() for _ in range(BOOTSTRAP)])
    upper = float(np.quantile(boots, 1 - FAMILY_ALPHA))
    signs = rng.choice((-1.0, 1.0), size=(SIGN_FLIPS, len(deltas)))
    flipped = (signs * np.abs(deltas)).mean(axis=1)
    p_value = float((1 + np.sum(flipped >= effect)) / (1 + SIGN_FLIPS))
    margin = EQUIVALENCE_MARGIN * scale
    if upper < margin:
        verdict = "mergeable"
    elif effect > 0 and p_value < FAMILY_ALPHA / comparisons:
        verdict = "distinct"
    else:
        verdict = "unclear"
    return JudgedPair(left, right, len(rows), effect, upper, margin, p_value, verdict)
