from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import combinations
from typing import Iterable

import numpy as np


SUBSAMPLE = 4
REPEATS = 10
PERMUTATIONS = 400
FAMILY_ALPHA = 0.05
MAX_DISTINCT_QUANTILE = 0.995
EQUIVALENCE_MARGIN = 0.35
MIN_POSITIVE_BA = 0.70

StrataData = dict[str, dict[str, list[np.ndarray]]]


@dataclass(frozen=True)
class Calibration:
    subsample: int
    positive_draws: int
    positive_median: float | None
    usable: bool


@dataclass(frozen=True)
class CalibratedPair:
    left: str
    right: str
    strata: int
    balanced_accuracy: float | None
    same_threshold: float | None
    distinct_threshold: float | None
    verdict: str
    leans_same: bool = False


def group_by_stratum(items: Iterable[tuple[str, str, np.ndarray]]) -> StrataData:
    data: StrataData = defaultdict(lambda: defaultdict(list))
    for stratum, label, vector in items:
        data[stratum][label].append(vector)
    return data


def _loo_balanced_accuracy(left: np.ndarray, right: np.ndarray) -> float:
    data = np.vstack([left, right])
    scale = data.std(axis=0)
    scale[scale < 1e-9] = 1.0
    data = (data - data.mean(axis=0)) / scale
    a, b = data[: len(left)], data[len(left):]
    sum_a, sum_b = a.sum(axis=0), b.sum(axis=0)
    na, nb = len(a), len(b)

    own_a = (sum_a - a) / (na - 1)
    hit_a = np.linalg.norm(a - own_a, axis=1) < np.linalg.norm(a - sum_b / nb, axis=1)
    own_b = (sum_b - b) / (nb - 1)
    hit_b = np.linalg.norm(b - own_b, axis=1) < np.linalg.norm(b - sum_a / na, axis=1)
    return float((hit_a.mean() + hit_b.mean()) / 2)


def _subsampled(left: np.ndarray, right: np.ndarray, rng: np.random.Generator, k: int) -> float:
    scores = [
        _loo_balanced_accuracy(
            left[rng.choice(len(left), k, replace=False)],
            right[rng.choice(len(right), k, replace=False)],
        )
        for _ in range(REPEATS)
    ]
    return float(np.mean(scores))


def _layers(data: StrataData, left: str, right: str, k: int) -> list[tuple[np.ndarray, np.ndarray]]:
    layers = []
    for layer in data.values():
        a, b = layer.get(left, []), layer.get(right, [])
        if len(a) >= k and len(b) >= k:
            layers.append((np.array(a), np.array(b)))
    return layers


def choose_subsample(data: StrataData, minimum_pools: int = 10) -> int:
    for k in (SUBSAMPLE, SUBSAMPLE - 1):
        pools = sum(len(vectors) >= k for layer in data.values() for vectors in layer.values())
        if pools >= minimum_pools:
            return k
    return SUBSAMPLE - 1


def calibrate(
    data: StrataData,
    positive_pairs: Iterable[tuple[str, str]],
    rng: np.random.Generator,
    k: int,
) -> Calibration:
    draws = [
        _subsampled(a, b, rng, k)
        for left, right in positive_pairs
        for a, b in _layers(data, left, right, k)
    ]
    if not draws:
        return Calibration(k, 0, None, False)
    median = float(np.median(draws))
    return Calibration(k, len(draws), median, median >= MIN_POSITIVE_BA)


def calibrated_pair(
    data: StrataData,
    left: str,
    right: str,
    calibration: Calibration,
    rng: np.random.Generator,
    comparisons: int = 1,
) -> CalibratedPair:
    k = calibration.subsample
    layers = _layers(data, left, right, k)
    if not layers or not calibration.usable:
        return CalibratedPair(left, right, len(layers), None, None, None, "untested")

    observed = float(np.mean([_subsampled(a, b, rng, k) for a, b in layers]))
    permuted = []
    for _ in range(PERMUTATIONS):
        scores = []
        for a, b in layers:
            pool = np.vstack([a, b])[rng.permutation(len(a) + len(b))]
            scores.append(_subsampled(pool[: len(a)], pool[len(a):], rng, k))
        permuted.append(float(np.mean(scores)))

    median = float(np.median(permuted))
    quantile = min(1 - FAMILY_ALPHA / max(comparisons, 1), MAX_DISTINCT_QUANTILE)
    distinct = float(np.quantile(permuted, quantile))
    margin = EQUIVALENCE_MARGIN * (calibration.positive_median - median)
    same = median + margin - (distinct - median)

    if observed <= same:
        verdict = "mergeable"
    elif observed >= distinct:
        verdict = "distinct"
    else:
        verdict = "unclear"
    leans_same = verdict == "unclear" and observed <= median + margin
    return CalibratedPair(left, right, len(layers), observed, same, distinct, verdict, leans_same)


def settle_unclear(pairs: dict[frozenset, CalibratedPair]) -> dict[frozenset, CalibratedPair]:
    return {
        key: replace(pair, verdict="mergeable") if pair.leans_same else pair
        for key, pair in pairs.items()
    }


def cluster_labels(
    labels: tuple[str, ...],
    pairs: dict[frozenset, CalibratedPair],
    joinable: frozenset[str] = frozenset({"mergeable"}),
) -> tuple[tuple[str, ...], ...]:
    clusters: list[list[str]] = [[label] for label in labels]
    merged = True
    while merged:
        merged = False
        for a, b in combinations(range(len(clusters)), 2):
            if all(
                pairs[frozenset((x, y))].verdict in joinable
                for x in clusters[a]
                for y in clusters[b]
            ):
                clusters[a].extend(clusters[b])
                del clusters[b]
                merged = True
                break
    order = {label: index for index, label in enumerate(labels)}
    return tuple(tuple(sorted(cluster, key=order.__getitem__)) for cluster in clusters)
