from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .auto_oto import build_session_oto
from .context_split import ContextSplitAnalysis, analyze_context_splits
from .probe import LINE_LENGTH, TOKENS_PER_CONTEXT, TOKENS_PER_TAIL, _arrange, targeted_tokens
from .vowel_tail import VowelTailAnalysis, analyze_vowel_tails


MAX_ROUNDS = 2
PENDING = {"unclear", "untested"}


@dataclass(frozen=True)
class Pending:
    contexts: dict[tuple[str, str], int]
    tails: dict[str, int]
    descriptions: tuple[str, ...]
    leans_same: tuple[bool, ...] = ()

    @property
    def empty(self) -> bool:
        return not self.contexts and not self.tails


def pending_items(
    contexts: ContextSplitAnalysis,
    tails: VowelTailAnalysis,
    tokens_per_context: int = TOKENS_PER_CONTEXT,
    tokens_per_tail: int = TOKENS_PER_TAIL,
) -> Pending:
    need_contexts: dict[tuple[str, str], int] = {}
    need_tails: dict[str, int] = {}
    descriptions: list[str] = []
    leans: list[bool] = []
    for base, result in sorted(contexts.bases.items()):
        for pair in result.pairs:
            if pair.verdict not in PENDING:
                continue
            left, right = pair.left.split(":")[-1], pair.right.split(":")[-1]
            for label in (left, right):
                need_contexts[(base, label)] = tokens_per_context
            descriptions.append(f"{base}: {left} vs {right} ({pair.verdict})")
            leans.append(pair.leans_same)
    for group in tails.groups:
        for pair in group.pairs:
            if pair.verdict not in PENDING:
                continue
            for label in (pair.left, pair.right):
                need_tails[label] = tokens_per_tail
            descriptions.append(f"VC final {pair.left} vs {pair.right} ({pair.verdict})")
            leans.append(pair.leans_same)
    return Pending(need_contexts, need_tails, tuple(descriptions), tuple(leans))


def _rounds(meta: dict) -> list[dict]:
    return meta.get("rounds") or [{"round": 1, "first_line": 0, "lines": len(meta["lines"])}]


def append_round(session: Path, pending: Pending, seed: int = 0) -> list[list[str]]:
    session = session.expanduser().resolve()
    path = session / "session.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    rounds = _rounds(meta)
    rng = np.random.default_rng(seed + len(rounds))
    tokens = targeted_tokens(
        {key: count + 1 for key, count in pending.contexts.items()},
        pending.tails,
        rng,
    )
    lines = _arrange(tokens, LINE_LENGTH, rng) if tokens else []
    if lines:
        rounds.append({"round": len(rounds) + 1, "first_line": len(meta["lines"]), "lines": len(lines)})
        meta["lines"].extend(lines)
        meta["rounds"] = rounds
        path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return lines


def recorded_everything(session: Path) -> tuple[int, int]:
    from .supplement_session import load_session

    loaded = load_session(session)
    total = len(loaded["lines"]) * len(loaded["layers"])
    done = sum(len(indexes) for indexes in loaded["completed"].values())
    return done, total


@dataclass(frozen=True)
class AdaptResult:
    round: int
    flagged: int
    pending: Pending
    new_lines: list[list[str]]
    finished: bool


def adapt(session: Path, max_rounds: int = MAX_ROUNDS, seed: int = 0) -> AdaptResult:
    session = session.expanduser().resolve()
    meta = json.loads((session / "session.json").read_text(encoding="utf-8"))
    current = len(_rounds(meta))
    report = build_session_oto(session)
    contexts = analyze_context_splits(session, seed=seed)
    tails = analyze_vowel_tails(session, seed=seed)
    pending = pending_items(contexts, tails)
    if pending.empty or current >= max_rounds:
        return AdaptResult(current, report["flagged"], pending, [], True)
    lines = append_round(session, pending, seed)
    return AdaptResult(current, report["flagged"], pending, lines, not lines)
