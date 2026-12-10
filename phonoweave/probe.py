from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .auto_oto import syllable_parts
from .context_split import context_label
from .final_table import standard_final_class
from .starter import _TABLE


LINE_LENGTH = 8
TOKENS_PER_CONTEXT = 6
TOKENS_PER_TAIL = 6
EXCLUDED = {"lo"}


def syllable_pool() -> dict[tuple[str, str], list[str]]:
    pool: dict[tuple[str, str], list[str]] = defaultdict(list)
    for onset_spelling, finals in _TABLE.items():
        for final_spelling in finals.split():
            syllable = onset_spelling + final_spelling
            if syllable in EXCLUDED:
                continue
            onset, final = syllable_parts(syllable)
            if onset is None:
                continue
            context = context_label(onset, final)
            if context is not None:
                pool[(onset, context)].append(syllable)
    return dict(pool)


def _tail(syllable: str) -> str:
    onset, final = syllable_parts(syllable)
    return standard_final_class(onset or "", final)


def _arrange(tokens: list[str], line_length: int, rng: np.random.Generator) -> list[list[str]]:
    order = [tokens[i] for i in rng.permutation(len(tokens))]
    lines: list[list[str]] = []
    current: list[str] = []
    for token in order:
        if current and current[-1] == token:
            for index, other in enumerate(order):
                if other != token and other not in current[-1:]:
                    order.append(token)
                    token = other
                    break
        current.append(token)
        if len(current) == line_length:
            lines.append(current)
            current = []
    if current:
        lines.append(current)
    return lines


def tail_counts(lines: list[list[str]]) -> Counter:
    counts: Counter = Counter()
    for line in lines:
        for token, nxt in zip(line, line[1:]):
            if syllable_parts(nxt)[0] is not None:
                counts[_tail(token)] += 1
    return counts


def context_counts(lines: list[list[str]]) -> Counter:
    counts: Counter = Counter()
    for line in lines:
        for token in line[1:]:
            onset, final = syllable_parts(token)
            if onset is not None:
                counts[(onset, context_label(onset, final))] += 1
    return counts


def targeted_tokens(
    contexts: dict[tuple[str, str], int],
    tails: dict[str, int],
    rng: np.random.Generator,
) -> list[str]:
    pool = syllable_pool()
    tokens: list[str] = []
    for key, count in contexts.items():
        choices = pool.get(key, [])
        if not choices:
            continue
        cycle = [choices[i] for i in rng.permutation(len(choices))]
        tokens.extend(cycle[i % len(cycle)] for i in range(count))

    by_tail: dict[str, list[str]] = defaultdict(list)
    for choices in pool.values():
        for syllable in choices:
            by_tail[_tail(syllable)].append(syllable)
    have = Counter(_tail(token) for token in tokens)
    for tail, count in tails.items():
        choices = sorted(set(by_tail.get(tail, [])))
        missing = count - have[tail]
        if missing <= 0 or not choices:
            continue
        tokens.extend(choices[int(i)] for i in rng.integers(0, len(choices), missing))
    return tokens


def probe_lines(
    tokens_per_context: int = TOKENS_PER_CONTEXT,
    tokens_per_tail: int = TOKENS_PER_TAIL,
    line_length: int = LINE_LENGTH,
    seed: int = 0,
) -> list[list[str]]:
    rng = np.random.default_rng(seed)
    pool = syllable_pool()
    all_tails = sorted({_tail(s) for choices in pool.values() for s in choices})
    contexts = {key: tokens_per_context for key in pool}
    tokens = targeted_tokens(contexts, {tail: tokens_per_tail for tail in all_tails}, rng)
    lines = _arrange(tokens, line_length, rng)

    for _ in range(10):
        short_contexts = {
            key: tokens_per_context - have + 1
            for key in pool
            if (have := context_counts(lines)[key]) < tokens_per_context
        }
        counts = tail_counts(lines)
        short_tails = {tail: tokens_per_tail - counts[tail] + 1 for tail in all_tails if counts[tail] < tokens_per_tail}
        if not short_contexts and not short_tails:
            break
        extra = targeted_tokens(short_contexts, short_tails, rng)
        lines.extend(_arrange(extra, line_length, rng))
    return lines


def write_probe_session(root: Path, layers: list[str], bpm: int, lines: list[list[str]]) -> Path:
    from .supplement_session import create_session

    return create_session(root, [tuple(line) for line in lines], layers, bpm)
