from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np

from .audio import AudioReadError, read_wav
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

MERGE_MAX_BA = 0.70
DISTINCT_MIN_BA = 0.80
MIN_PER_CLASS = 3
MIN_VOWEL_MS = 100.0
END_GUARD_MS = 15.0


@dataclass(frozen=True)
class TailSample:
    final: str
    stratum: str
    vector: np.ndarray


@dataclass(frozen=True)
class PairResult:
    left: str
    right: str
    strata: int
    median_balanced_accuracy: float | None
    pooled_balanced_accuracy: float | None
    verdict: str


@dataclass(frozen=True)
class TailUnit:
    id: str
    finals: tuple[str, ...]


@dataclass(frozen=True)
class TailGroupResult:
    group: str
    observed_finals: tuple[str, ...]
    counts: dict[str, int]
    pairs: tuple[PairResult, ...]
    units: tuple[TailUnit, ...]


@dataclass(frozen=True)
class VowelTailAnalysis:
    voicebank: Path
    samples: int
    skipped: int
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
        raise AudioReadError("tail is shorter than one analysis frame")
    n_fft = 1 << (frame - 1).bit_length()
    window = np.hanning(frame)
    fb = _mel_filterbank(sample_rate, n_fft)
    dct = _dct_matrix(fb.shape[0], coefficients + 1)
    frames = []
    for start in range(0, len(samples) - frame + 1, hop):
        chunk = samples[start:start + frame]
        chunk = np.append(chunk[0], chunk[1:] - 0.97 * chunk[:-1]) * window
        power = np.abs(np.fft.rfft(chunk, n_fft)) ** 2
        frames.append(dct @ np.log(fb @ power + 1e-12))
    cepstra = np.array(frames)[:, 1:]
    return cepstra.mean(axis=0)


def _tail_window(entry: OtoEntry, duration_ms: float) -> tuple[float, float] | None:
    vowel_start = entry.offset + entry.preutterance
    if entry.cutoff < 0:
        end = entry.offset - entry.cutoff
    else:
        end = duration_ms - entry.cutoff
    end = min(end, duration_ms) - END_GUARD_MS
    vowel = end - vowel_start
    if vowel < MIN_VOWEL_MS:
        return None
    length = float(np.clip(0.3 * vowel, 60.0, 150.0))
    return end - length, end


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
            window = _tail_window(entry, 1000.0 * len(audio) / sample_rate)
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


def _balanced_accuracy(left: np.ndarray, right: np.ndarray) -> float | None:
    if len(left) < MIN_PER_CLASS or len(right) < MIN_PER_CLASS:
        return None
    data = np.vstack([left, right])
    scale = data.std(axis=0)
    scale[scale < 1e-9] = 1.0
    data = (data - data.mean(axis=0)) / scale
    labels = np.array([0] * len(left) + [1] * len(right))
    correct = np.zeros(2)
    for index in range(len(data)):
        mask = np.ones(len(data), dtype=bool)
        mask[index] = False
        centroids = [data[mask & (labels == cls)].mean(axis=0) for cls in (0, 1)]
        guess = int(np.argmin([np.linalg.norm(data[index] - c) for c in centroids]))
        correct[labels[index]] += guess == labels[index]
    return float((correct[0] / len(left) + correct[1] / len(right)) / 2)


def compare_finals(samples: list[TailSample], left: str, right: str) -> PairResult:
    strata: dict[str, dict[str, list[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
    pooled: dict[str, list[np.ndarray]] = defaultdict(list)
    for sample in samples:
        if sample.final in (left, right):
            strata[sample.stratum][sample.final].append(sample.vector)
            pooled[sample.final].append(sample.vector)

    scores = []
    for layer in strata.values():
        score = _balanced_accuracy(np.array(layer[left]), np.array(layer[right]))
        if score is not None:
            scores.append(score)

    pooled_score = None
    if pooled[left] and pooled[right]:
        pooled_score = _balanced_accuracy(np.array(pooled[left]), np.array(pooled[right]))

    reference = float(np.median(scores)) if scores else pooled_score
    if reference is None:
        verdict = "untested"
    elif reference <= MERGE_MAX_BA:
        verdict = "mergeable"
    elif reference >= DISTINCT_MIN_BA:
        verdict = "distinct"
    else:
        verdict = "unclear"

    return PairResult(
        left=left,
        right=right,
        strata=len(scores),
        median_balanced_accuracy=float(np.median(scores)) if scores else None,
        pooled_balanced_accuracy=pooled_score,
        verdict=verdict,
    )


def _cluster(finals: tuple[str, ...], pairs: dict[frozenset, PairResult]) -> tuple[TailUnit, ...]:
    clusters: list[list[str]] = [[final] for final in finals]
    merged = True
    while merged:
        merged = False
        for a, b in combinations(range(len(clusters)), 2):
            if all(
                pairs[frozenset((x, y))].verdict in {"mergeable", "untested"}
                for x in clusters[a]
                for y in clusters[b]
            ):
                clusters[a].extend(clusters[b])
                del clusters[b]
                merged = True
                break
    order = {final: index for index, final in enumerate(finals)}
    units = []
    for cluster in clusters:
        cluster.sort(key=order.__getitem__)
        units.append(TailUnit(id=cluster[0], finals=tuple(cluster)))
    return tuple(units)


def analyze_vowel_tails(root: Path) -> VowelTailAnalysis:
    root = root.expanduser().resolve()
    samples, skipped = collect_tail_samples(root)
    counts: dict[str, int] = defaultdict(int)
    for sample in samples:
        counts[sample.final] += 1

    groups = []
    for name, finals in TAIL_GROUPS.items():
        observed = tuple(final for final in finals if counts.get(final))
        if not observed:
            continue
        pair_results = {
            frozenset((left, right)): compare_finals(samples, left, right)
            for left, right in combinations(observed, 2)
        }
        groups.append(
            TailGroupResult(
                group=name,
                observed_finals=observed,
                counts={final: counts[final] for final in observed},
                pairs=tuple(pair_results.values()),
                units=_cluster(observed, pair_results),
            )
        )
    return VowelTailAnalysis(voicebank=root, samples=len(samples), skipped=skipped, groups=tuple(groups))
