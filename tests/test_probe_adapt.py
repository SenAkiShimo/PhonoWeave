import json
from pathlib import Path

from phonoweave.adapt import Pending, append_round, pending_items
from phonoweave.context_split import BaseContextResult, ContextSplitAnalysis
from phonoweave.contrast_calibration import CalibratedPair, Calibration
from phonoweave.probe import context_counts, probe_lines, syllable_pool, tail_counts
from phonoweave.supplement_session import create_session
from phonoweave.vowel_tail import TailGroupResult, TailUnit, VowelTailAnalysis


def test_probe_covers_every_context_and_tail() -> None:
    lines = probe_lines(seed=1)
    pool = syllable_pool()
    contexts = context_counts(lines)
    assert all(contexts[key] >= 6 for key in pool)
    assert min(tail_counts(lines).values()) >= 6
    assert all(a != b for line in lines for a, b in zip(line, line[1:]))
    assert len(lines) < 60


def _pair(left, right, verdict):
    return CalibratedPair(left, right, 1, 0.6, 0.5, 0.6, verdict)


def test_pending_items_collect_unclear_contexts_and_tails() -> None:
    calibration = Calibration(4, 10, 0.9, True)
    contexts = ContextSplitAnalysis(Path("."), 0, 0, calibration, {
        "z": BaseContextResult("z", {}, (_pair("z:plain", "z:rounded", "unclear"),), (("plain",), ("rounded",))),
        "s": BaseContextResult("s", {}, (_pair("s:plain", "s:rounded", "distinct"),), (("plain",), ("rounded",))),
    })
    tails = VowelTailAnalysis(Path("."), "vc", 0, 0, calibration, (
        TailGroupResult("i", ("i", "ai"), {}, (_pair("i", "ai", "unclear"),), (TailUnit("i", ("i",)), TailUnit("ai", ("ai",)))),
    ))
    pending = pending_items(contexts, tails)
    assert set(pending.contexts) == {("z", "plain"), ("z", "rounded")}
    assert set(pending.tails) == {"i", "ai"}
    assert len(pending.descriptions) == 2


def test_append_round_extends_the_session(tmp_path: Path) -> None:
    session = create_session(tmp_path, [("sa", "su")], ["C4"], 100)
    lines = append_round(session, Pending({("z", "rounded"): 8}, {"ai": 8}, ("x",)))
    meta = json.loads((session / "session.json").read_text())
    assert meta["lines"][0] == ["sa", "su"]
    assert meta["rounds"] == [
        {"round": 1, "first_line": 0, "lines": 1},
        {"round": 2, "first_line": 1, "lines": len(lines)},
    ]
    flat = [token for line in lines for token in line]
    assert sum(token in {"zu", "zuo", "zui", "zuan", "zun"} for token in flat) >= 8


def test_the_final_list_covers_every_standard_syllable_without_short_lines(tmp_path) -> None:
    import argparse

    from phonoweave.reclist import UnitMap, build_reclist
    from phonoweave.reclist_cli import load_syllables
    from phonoweave.starter import starter_inventory

    syllables = load_syllables(argparse.Namespace(standard_syllables=True, voicebank=tmp_path))
    texts = {item.text for item in syllables}
    assert "lo" not in texts and {"yi", "wu", "yu", "ma", "er", "a", "ai", "ou"} <= texts
    reclist = build_reclist(syllables, UnitMap(starter_inventory()), 10, 4, 0)
    assert min(len(line) for line in reclist.lines) >= 3


def test_zero_initial_connections_are_grouped_by_their_start() -> None:
    from phonoweave.reclist import zero_group

    assert [zero_group(text) for text in ("yu", "yue", "ya", "wo", "ai", "ou", "er")] == [
        "v", "v", "y", "w", "a", "o", "e"
    ]
