from phonoweave.inventory import InventoryDecision
from phonoweave.working_decision import working_decision


def _decision(base, class_name, decision, acoustic, notes=()):
    return InventoryDecision(
        base_unit=base,
        class_name=class_name,
        acoustic_evidence=acoustic,
        synthesis_evidence="not_tested",
        decision=decision,
        confidence="low",
        notes=tuple(notes),
    )


def test_evidential_split_is_kept() -> None:
    result = working_decision(_decision("sh", "fricative", "split_recommended", "supported"))
    assert result.working_decision == "split"
    assert result.basis == "evidence"
    assert [group.id for group in result.groups] == ["sh_plain", "sh_rounded"]


def test_unresolved_with_acoustic_difference_splits_roughly() -> None:
    result = working_decision(_decision("zh", "affricate", "unresolved", "supported"))
    assert result.working_decision == "split"
    assert result.confidence == "rough"
    assert [group.id for group in result.groups] == ["zh_plain", "zh_rounded"]


def test_unresolved_without_acoustic_difference_merges() -> None:
    result = working_decision(_decision("q", "affricate", "unresolved", "weak_or_inconsistent"))
    assert result.working_decision == "merge"
    assert [group.id for group in result.groups] == ["q_shared"]
    assert result.groups[0].contexts == ("plain", "rounded")


def test_unresolved_stop_merges_role_scoped_families() -> None:
    notes = ("role_scope=internal", "context_families=i_series,u_series,other")
    result = working_decision(_decision("b", "stop", "unresolved", "weak_or_inconsistent", notes))
    assert result.working_decision == "merge"
    assert result.groups[0].contexts == (
        "internal:i_series",
        "internal:u_series",
        "internal:other",
    )


def test_rhotic_plain_rounded_split_merges_front_into_plain() -> None:
    notes = ("front_acoustic_supported=False", "plain_rounded_split_supported=True")
    result = working_decision(_decision("r", "rhotic", "unresolved", "mixed", notes))
    assert result.working_decision == "split"
    assert [(group.id, group.contexts) for group in result.groups] == [
        ("r_plain", ("plain", "front")),
        ("r_rounded", ("rounded",)),
    ]


def _contexts(clusters, verdicts):
    from phonoweave.context_split import BaseContextResult
    from phonoweave.contrast_calibration import CalibratedPair

    pairs = tuple(
        CalibratedPair("a", "b", 3, 0.5, 0.5, 0.6, verdict) for verdict in verdicts
    )
    return BaseContextResult(base_unit="b", counts={}, pairs=pairs, clusters=clusters)


def test_calibrated_contexts_replace_rough_policy() -> None:
    from phonoweave.working_decision import calibrated_working_decision

    decision = _decision("b", "stop", "unresolved", "weak_or_inconsistent")
    contexts = _contexts((("i_series",), ("other", "u_series")), ("distinct", "distinct", "mergeable"))
    result = calibrated_working_decision(decision, contexts)
    assert result.working_decision == "split"
    assert result.basis == "calibrated"
    assert [group.id for group in result.groups] == ["b_i_series", "b_other_u_series"]


def test_untested_contexts_keep_rough_policy() -> None:
    from phonoweave.working_decision import calibrated_working_decision

    decision = _decision("q", "affricate", "unresolved", "weak_or_inconsistent")
    contexts = _contexts((("plain",), ("rounded",)), ("untested",))
    result = calibrated_working_decision(decision, contexts)
    assert result.basis == "rough:no_reliable_acoustic_difference"


def test_evidential_split_is_not_overridden_by_calibration() -> None:
    from phonoweave.working_decision import calibrated_working_decision

    decision = _decision("sh", "fricative", "split_recommended", "supported")
    contexts = _contexts((("plain", "rounded"),), ("mergeable",))
    assert calibrated_working_decision(decision, contexts).basis == "evidence"
