from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

from .audio import AudioReadError, read_wav
from .contrast_calibration import (
    CalibratedPair,
    Calibration,
    calibrate,
    calibrated_pair,
    choose_subsample,
    cluster_labels,
    settle_unclear,
    group_by_stratum,
)
from .mandarin import collect_observations, context_for, normalize_alias, structure_for
from .oto import OtoEntry, load_voicebank
from .prefixmap import affix_pairs, load_prefix_maps
from .vowel_tail import mel_cepstrum


POSITIVE_CONTROLS = (
    ("s", "sh"), ("s", "x"), ("sh", "x"), ("z", "zh"), ("c", "ch"), ("j", "z"), ("q", "c"),
    ("b", "d"), ("d", "g"), ("p", "t"), ("t", "k"), ("m", "n"), ("n", "l"), ("f", "h"),
    ("f", "s"), ("h", "x"),
)
MIN_CONSONANT_MS = 12.0


@dataclass(frozen=True)
class ConsonantSample:
    base_unit: str
    context: str
    stratum: str
    vector: np.ndarray


@dataclass(frozen=True)
class BaseContextResult:
    base_unit: str
    counts: dict[str, int]
    pairs: tuple[CalibratedPair, ...]
    clusters: tuple[tuple[str, ...], ...]

    @property
    def tested(self) -> bool:
        return any(pair.verdict != "untested" for pair in self.pairs)


@dataclass(frozen=True)
class ContextSplitAnalysis:
    voicebank: Path
    samples: int
    skipped: int
    calibration: Calibration
    bases: dict[str, BaseContextResult]


def context_label(base: str, final: str) -> str | None:
    label = context_for(base, final)
    if label is not None:
        return label
    if base in {"sh", "zh", "ch", "s", "z", "c", "r", "j", "q", "x"}:
        return None
    if final.startswith("i"):
        return "i_series"
    if final.startswith("u"):
        return "u_series"
    if final.startswith("v") or final == "ü":
        return "v_series"
    return "other"


def _stratum(root: Path, entry: OtoEntry, affixes) -> str:
    directory = entry.oto_path.parent
    oto_set = "." if directory == root else str(directory.relative_to(root))
    normalized = normalize_alias(entry.alias, affixes)
    affix = entry.alias.replace(normalized, "|", 1) if normalized != entry.alias else ""
    role = "initial" if normalized.strip().startswith("-") else "internal"
    return f"{oto_set}#{affix}#{role}"


def _features(audio: np.ndarray, sample_rate: int, entry: OtoEntry) -> np.ndarray:
    start = max(entry.offset, 0.0)
    boundary = entry.offset + entry.preutterance
    if boundary - start < MIN_CONSONANT_MS:
        raise AudioReadError("consonant region is too short")
    segment = audio[int(start * sample_rate / 1000.0):int(boundary * sample_rate / 1000.0)]
    return mel_cepstrum(segment, sample_rate)


def collect_consonant_samples(root: Path) -> tuple[list[ConsonantSample], int]:
    root = root.expanduser().resolve()
    entries, _ = load_voicebank(root)
    entries = [entry for entry in entries if entry.wav_path.exists()]
    affixes = affix_pairs(load_prefix_maps(root))

    samples: list[ConsonantSample] = []
    skipped = 0
    seen: set[tuple[Path, int, int]] = set()
    cache: dict[Path, tuple[np.ndarray, int]] = {}
    for observation in collect_observations(entries, affixes):
        structure = structure_for(observation)
        if structure.onset is None:
            continue
        context = context_label(structure.onset, structure.final)
        if context is None:
            continue
        entry = observation.entry
        key = (entry.wav_path, round(entry.offset), round(entry.offset + entry.preutterance))
        if key in seen:
            continue
        seen.add(key)
        try:
            if entry.wav_path not in cache:
                cache.clear()
                cache[entry.wav_path] = read_wav(entry.wav_path)
            audio, sample_rate = cache[entry.wav_path]
            vector = _features(audio, sample_rate, entry)
        except (AudioReadError, ValueError):
            skipped += 1
            continue
        samples.append(
            ConsonantSample(
                base_unit=structure.onset,
                context=context,
                stratum=_stratum(root, entry, affixes),
                vector=vector,
            )
        )
    return samples, skipped


def analyze_context_splits(root: Path, seed: int = 0, merge_unclear: bool = False) -> ContextSplitAnalysis:
    root = root.expanduser().resolve()
    samples, skipped = collect_consonant_samples(root)
    rng = np.random.default_rng(seed)

    by_context = group_by_stratum(
        (sample.stratum, f"{sample.base_unit}:{sample.context}", sample.vector) for sample in samples
    )
    by_base = group_by_stratum((sample.stratum, sample.base_unit, sample.vector) for sample in samples)
    calibration = calibrate(by_base, POSITIVE_CONTROLS, rng, choose_subsample(by_context))

    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for sample in samples:
        counts[sample.base_unit][sample.context] += 1

    bases: dict[str, BaseContextResult] = {}
    for base, context_counts in sorted(counts.items()):
        contexts = tuple(sorted(context_counts))
        comparisons = len(contexts) * (len(contexts) - 1) // 2
        pairs = {
            frozenset((left, right)): calibrated_pair(
                by_context, f"{base}:{left}", f"{base}:{right}", calibration, rng, comparisons
            )
            for left, right in combinations(contexts, 2)
        }
        if merge_unclear:
            pairs = settle_unclear(pairs)
        clusters = cluster_labels(contexts, pairs)
        bases[base] = BaseContextResult(
            base_unit=base,
            counts=dict(context_counts),
            pairs=tuple(pairs.values()),
            clusters=clusters,
        )
    return ContextSplitAnalysis(
        voicebank=root,
        samples=len(samples),
        skipped=skipped,
        calibration=calibration,
        bases=bases,
    )
