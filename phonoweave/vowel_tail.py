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
    group_by_stratum,
)
from .mandarin import collect_observations, normalize_alias, structure_for
from .oto import OtoEntry, load_voicebank
from .prefixmap import affix_pairs, load_prefix_maps


TAIL_GROUPS: dict[str, tuple[str, ...]] = {
    "a": ("a", "ia", "ua"),
    "o": ("o", "uo"),
    "e": ("e",),
    "ê": ("ie", "ve"),
    "i": ("i", "ai", "ei", "ui", "uai"),
    "u": ("u", "ou", "iu", "ao", "iao"),
    "v": ("v",),
    "i_dental": ("i_dental",),
    "i_retroflex": ("i_retroflex",),
    "n": ("an", "ian", "uan", "van", "en", "in", "un", "vn"),
    "ng": ("ang", "iang", "uang", "eng", "ing", "ong", "iong", "ueng"),
}

POSITIVE_CONTROLS = (
    ("a", "i"), ("a", "u"), ("i", "u"), ("e", "i"), ("o", "i"), ("a", "v"), ("e", "u"),
)
MIN_VOWEL_MS = 100.0
END_GUARD_MS = 15.0
TAIL_MS = 50.0
TAIL_ENERGY_RATIO = 0.3
MIN_FRAME_MS = 10.0
RELATIVE_FLOOR = 1e-5


@dataclass(frozen=True)
class TailSample:
    final: str
    stratum: str
    vector: np.ndarray


@dataclass(frozen=True)
class TailUnit:
    id: str
    finals: tuple[str, ...]


@dataclass(frozen=True)
class TailGroupResult:
    group: str
    observed_finals: tuple[str, ...]
    counts: dict[str, int]
    pairs: tuple[CalibratedPair, ...]
    units: tuple[TailUnit, ...]


@dataclass(frozen=True)
class VowelTailAnalysis:
    voicebank: Path
    samples: int
    skipped: int
    calibration: Calibration
    groups: tuple[TailGroupResult, ...]


def tail_final(onset: str | None, final: str) -> str:
    if final == "ü":
        final = "v"
    if final == "i" and onset in {"z", "c", "s"}:
        return "i_dental"
    if final == "i" and onset in {"zh", "ch", "sh", "r"}:
        return "i_retroflex"
    return final


def _group_of(final: str) -> str | None:
    for name, finals in TAIL_GROUPS.items():
        if final in finals:
            return name
    return None


def _mel_filterbank(sample_rate: int, n_fft: int, bands: int = 40) -> np.ndarray:
    high = min(8000.0, sample_rate / 2.0)
    mel = np.linspace(2595 * np.log10(1 + 80.0 / 700), 2595 * np.log10(1 + high / 700), bands + 2)
    hz = 700 * (10 ** (mel / 2595) - 1)
    bins = np.fft.rfftfreq(n_fft, 1.0 / sample_rate)
    fb = np.zeros((bands, len(bins)))
    for k in range(bands):
        lo, mid, hi = hz[k], hz[k + 1], hz[k + 2]
        up = (bins - lo) / max(mid - lo, 1e-9)
        down = (hi - bins) / max(hi - mid, 1e-9)
        fb[k] = np.clip(np.minimum(up, down), 0.0, None)
    return fb


def _dct_matrix(n_in: int, n_out: int) -> np.ndarray:
    k = np.arange(n_out)[:, None]
    n = np.arange(n_in)[None, :]
    return np.cos(np.pi * k * (2 * n + 1) / (2 * n_in))


def mel_cepstrum(samples: np.ndarray, sample_rate: int, coefficients: int = 13) -> np.ndarray:
    frame = int(0.03 * sample_rate)
    hop = int(0.01 * sample_rate)
    if len(samples) < frame:
        if len(samples) < int(MIN_FRAME_MS * sample_rate / 1000.0):
            raise AudioReadError("segment is shorter than the minimum analysis frame")
        frame = len(samples)
    n_fft = 1 << (frame - 1).bit_length()
    window = np.hanning(frame)
    fb = _mel_filterbank(sample_rate, n_fft)
    dct = _dct_matrix(fb.shape[0], coefficients + 1)
    frames = []
    for start in range(0, len(samples) - frame + 1, hop):
        chunk = samples[start:start + frame]
        chunk = np.append(chunk[0], chunk[1:] - 0.97 * chunk[:-1]) * window
        power = np.abs(np.fft.rfft(chunk, n_fft)) ** 2
        bands = fb @ power
        frames.append(dct @ np.log(bands + RELATIVE_FLOOR * bands.max() + 1e-12))
    cepstra = np.array(frames)[:, 1:]
    return cepstra.mean(axis=0)


def _tail_window(entry: OtoEntry, audio: np.ndarray, sample_rate: int) -> tuple[float, float] | None:
    duration_ms = 1000.0 * len(audio) / sample_rate
    vowel_start = entry.offset + entry.preutterance
    if entry.cutoff < 0:
        end = entry.offset - entry.cutoff
    else:
        end = duration_ms - entry.cutoff
    end = min(end, duration_ms) - END_GUARD_MS
    if end - vowel_start < MIN_VOWEL_MS:
        return None

    step = int(0.01 * sample_rate)
    first = int(vowel_start * sample_rate / 1000.0)
    last = int(end * sample_rate / 1000.0)
    rms = np.array([
        np.sqrt(np.mean(audio[i:i + step] ** 2)) for i in range(first, last - step + 1, step)
    ])
    if len(rms) == 0:
        return None
    reference = np.max(rms[-10:])
    voiced = np.nonzero(rms >= TAIL_ENERGY_RATIO * reference)[0]
    tail_end = vowel_start + 10.0 * (voiced[-1] + 1)
    if tail_end - vowel_start < MIN_VOWEL_MS:
        return None
    return tail_end - TAIL_MS, tail_end


def _stratum(root: Path, entry: OtoEntry, affixes) -> str:
    directory = entry.oto_path.parent
    oto_set = "." if directory == root else str(directory.relative_to(root))
    normalized = normalize_alias(entry.alias, affixes)
    affix = entry.alias.replace(normalized, "|", 1) if normalized != entry.alias else ""
    return f"{oto_set}{'#' + affix if affix else ''}"


def collect_tail_samples(root: Path) -> tuple[list[TailSample], int]:
    root = root.expanduser().resolve()
    entries, _ = load_voicebank(root)
    entries = [entry for entry in entries if entry.wav_path.exists()]
    affixes = affix_pairs(load_prefix_maps(root))

    samples: list[TailSample] = []
    skipped = 0
    seen: set[tuple[Path, int, int]] = set()
    cache: dict[Path, tuple[np.ndarray, int]] = {}
    for observation in collect_observations(entries, affixes):
        structure = structure_for(observation)
        final = tail_final(structure.onset, structure.final)
        if _group_of(final) is None:
            continue
        entry = observation.entry
        try:
            if entry.wav_path not in cache:
                cache.clear()
                cache[entry.wav_path] = read_wav(entry.wav_path)
            audio, sample_rate = cache[entry.wav_path]
            window = _tail_window(entry, audio, sample_rate)
            if window is None:
                skipped += 1
                continue
            key = (entry.wav_path, round(window[0]), round(window[1]))
            if key in seen:
                continue
            seen.add(key)
            start = int(window[0] * sample_rate / 1000.0)
            end = int(window[1] * sample_rate / 1000.0)
            vector = mel_cepstrum(audio[max(start, 0):end], sample_rate)
        except (AudioReadError, ValueError):
            skipped += 1
            continue
        samples.append(TailSample(final=final, stratum=_stratum(root, entry, affixes), vector=vector))
    return samples, skipped


def analyze_vowel_tails(root: Path, seed: int = 0) -> VowelTailAnalysis:
    root = root.expanduser().resolve()
    samples, skipped = collect_tail_samples(root)
    rng = np.random.default_rng(seed)
    counts: dict[str, int] = defaultdict(int)
    for sample in samples:
        counts[sample.final] += 1

    data = group_by_stratum((sample.stratum, sample.final, sample.vector) for sample in samples)
    calibration = calibrate(data, POSITIVE_CONTROLS, rng, choose_subsample(data))

    groups = []
    for name, finals in TAIL_GROUPS.items():
        observed = tuple(final for final in finals if counts.get(final))
        if not observed:
            continue
        comparisons = len(observed) * (len(observed) - 1) // 2
        pair_results = {
            frozenset((left, right)): calibrated_pair(data, left, right, calibration, rng, comparisons)
            for left, right in combinations(observed, 2)
        }
        clusters = cluster_labels(observed, pair_results, joinable=frozenset({"mergeable", "untested"}))
        groups.append(
            TailGroupResult(
                group=name,
                observed_finals=observed,
                counts={final: counts[final] for final in observed},
                pairs=tuple(pair_results.values()),
                units=tuple(TailUnit(id=cluster[0], finals=cluster) for cluster in clusters),
            )
        )
    return VowelTailAnalysis(
        voicebank=root,
        samples=len(samples),
        skipped=skipped,
        calibration=calibration,
        groups=tuple(groups),
    )
