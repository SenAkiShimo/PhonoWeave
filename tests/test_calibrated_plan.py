from pathlib import Path

from phonoweave.calibrated_plan import apply_calibrated_initials, apply_tail_mapping
from phonoweave.context_split import BaseContextResult, ContextSplitAnalysis
from phonoweave.contrast_calibration import CalibratedPair, Calibration
from phonoweave.reclist import Syllable, UnitMap, build_requirements
from phonoweave.synthesis_inventory import SynthesisInventory, SynthesisUnit


def _unit(base, unit_id, contexts, decision="unresolved"):
    return SynthesisUnit(unit_id, base, contexts, unit_id, None, decision, "low", "weak", "not_tested")


def _analysis(bases):
    return ContextSplitAnalysis(Path("."), 0, 0, Calibration(4, 10, 0.9, True), bases)


def _result(base, clusters, verdicts):
    pairs = tuple(CalibratedPair("a", "b", 4, 0.5, 0.5, 0.6, verdict) for verdict in verdicts)
    return BaseContextResult(base, {}, pairs, clusters)


def test_unresolved_stop_follows_calibrated_clusters() -> None:
    inventory = SynthesisInventory(
        "speaker",
        "mandarin",
        Path("."),
        (
            _unit("b", "b_internal_i_series_unresolved", ("internal:i_series",)),
            _unit("b", "b_internal_other_unresolved", ("internal:other",)),
            _unit("s", "s_plain", ("plain",), "split_recommended"),
            _unit("s", "s_rounded", ("rounded",), "split_recommended"),
        ),
    )
    contexts = _analysis(
        {
            "b": _result("b", (("i_series",), ("other", "u_series")), ("distinct", "distinct", "mergeable")),
            "s": _result("s", (("plain", "rounded"),), ("mergeable",)),
        }
    )
    updated, notes = apply_calibrated_initials(inventory, contexts)
    ids = [unit.id for unit in updated.units]
    assert ids == ["b_i_series", "b_other_u_series", "s_plain", "s_rounded"]
    assert notes == ["b: i_series | other+u_series (calibrated)"]

    units = UnitMap(updated)
    assert units.unit(Syllable("bi", "b", "i"), "internal") == "b_i_series"
    assert units.unit(Syllable("bu", "b", "u"), "initial") == "b_other_u_series"


def test_tail_mapping_merges_vc_finals() -> None:
    syllables = (
        Syllable("dou", "d", "ou"),
        Syllable("diu", "d", "iu"),
        Syllable("du", "d", "u"),
        Syllable("da", "d", "a"),
    )
    mapped, changed = apply_tail_mapping(syllables, {"u": "u", "ou": "u", "a": "a"})
    assert [item.tail for item in mapped] == ["u", "u", "u", "a"]
    assert changed == {"ou": "u", "iu": "u"}
    requirements = build_requirements(mapped, UnitMap())
    assert {final for final, _ in requirements.vc} == {"u", "a"}


def test_judges_merge_only_when_all_agree(tmp_path) -> None:
    import json

    from phonoweave.calibrated_plan import load_judge_verdicts

    inventory = SynthesisInventory(
        "speaker", "mandarin", Path("."),
        (_unit("z", "z_plain_unresolved", ("plain",)), _unit("z", "z_rounded_unresolved", ("rounded",))),
    )
    contexts = _analysis({"z": BaseContextResult("z", {"plain": 9, "rounded": 9},
        (CalibratedPair("z:plain", "z:rounded", 8, 0.76, 0.48, 0.51, "distinct"),), (("plain",), ("rounded",)))})

    def judge(path, verdict):
        path.write_text(json.dumps({"positive_scale": 0.03, "bases": {"z": {"pairs": [{"left": "plain", "right": "rounded", "verdict": verdict}]}}}))
        return path

    agree = load_judge_verdicts([judge(tmp_path / "a.json", "mergeable"), judge(tmp_path / "b.json", "mergeable")])
    merged, notes = apply_calibrated_initials(inventory, contexts, agree)
    assert [unit.id for unit in merged.units] == ["z_shared"]
    assert "merged by every judge: plain+rounded" in notes[0]

    split = load_judge_verdicts([judge(tmp_path / "a.json", "mergeable"), judge(tmp_path / "c.json", "unclear")])
    kept, _ = apply_calibrated_initials(inventory, contexts, split)
    assert [unit.id for unit in kept.units] == ["z_plain", "z_rounded"]


def test_judges_that_failed_their_control_are_ignored(tmp_path) -> None:
    import json

    from phonoweave.calibrated_plan import load_judge_verdicts

    good = tmp_path / "good.json"
    good.write_text(json.dumps({"positive_scale": 0.03, "bases": {"z": {"pairs": [{"left": "plain", "right": "rounded", "verdict": "mergeable"}]}}}))
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"positive_scale": -0.003, "bases": {"z": {"pairs": [{"left": "plain", "right": "rounded", "verdict": "untested"}]}}}))
    rejected = []
    judges = load_judge_verdicts([good, bad], rejected)
    assert len(judges) == 1
    assert rejected == ["bad.json"]


def test_judge_rules() -> None:
    from phonoweave.calibrated_plan import judges_allow_merge

    assert judges_allow_merge(["mergeable", "mergeable"], "unanimous")
    assert not judges_allow_merge(["mergeable", "unclear"], "unanimous")
    assert judges_allow_merge(["mergeable", "unclear"], "no-objection")
    assert judges_allow_merge(["mergeable", None], "no-objection")
    assert not judges_allow_merge(["mergeable", "distinct"], "no-objection")
    assert not judges_allow_merge(["unclear", "unclear"], "no-objection")
    assert not judges_allow_merge([], "no-objection")
