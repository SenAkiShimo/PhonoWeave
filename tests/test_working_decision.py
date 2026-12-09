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
