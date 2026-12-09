from __future__ import annotations

from dataclasses import dataclass

from .context_split import BaseContextResult
from .inventory import InventoryDecision
from .profile import RealizationGroup, _groups, _note_value


_ACOUSTIC_DIFFERENCE = {
    "strongly_supported",
    "supported",
    "front_distinct",
    "front_distinct_plain_rounded_mixed",
}


@dataclass(frozen=True)
class WorkingDecision:
    base_unit: str
    class_name: str
    evidential_decision: str
    working_decision: str
    basis: str
    confidence: str
    groups: tuple[RealizationGroup, ...]


def _strip_unresolved(groups: tuple[RealizationGroup, ...]) -> tuple[RealizationGroup, ...]:
    return tuple(
        RealizationGroup(
            id=group.id.removesuffix("_unresolved"),
            contexts=group.contexts,
            canonical_context=group.canonical_context,
        )
        for group in groups
    )


def _merged(base: str, groups: tuple[RealizationGroup, ...]) -> tuple[RealizationGroup, ...]:
    contexts: list[str] = []
    for group in groups:
        for context in group.contexts:
            if context not in contexts:
                contexts.append(context)
    return (RealizationGroup(id=f"{base}_shared", contexts=tuple(contexts)),)


def _rhotic(decision: InventoryDecision) -> WorkingDecision:
    front_distinct = _note_value(decision, "front_acoustic_supported") == "True"
    plain_rounded = _note_value(decision, "plain_rounded_split_supported") == "True"
    if plain_rounded and front_distinct:
        groups = (
            RealizationGroup(id="r_plain", contexts=("plain",)),
            RealizationGroup(id="r_front", contexts=("front",)),
            RealizationGroup(id="r_rounded", contexts=("rounded",)),
        )
        working, basis = "split", "rough:plain_rounded_proxy_and_front_acoustic"
    elif plain_rounded:
        groups = (
            RealizationGroup(id="r_plain", contexts=("plain", "front")),
            RealizationGroup(id="r_rounded", contexts=("rounded",)),
        )
        working, basis = "split", "rough:plain_rounded_proxy_front_merged"
    elif front_distinct:
        groups = (
            RealizationGroup(id="r_plain", contexts=("plain", "rounded")),
            RealizationGroup(id="r_front", contexts=("front",)),
        )
        working, basis = "split", "rough:front_acoustic_only"
    else:
        groups = (RealizationGroup(id="r_shared", contexts=("plain", "front", "rounded")),)
        working, basis = "merge", "rough:no_reliable_acoustic_difference"
    return WorkingDecision(
        base_unit="r",
        class_name=decision.class_name,
        evidential_decision=decision.decision,
        working_decision=working,
        basis=basis,
        confidence="rough",
        groups=groups,
    )


def working_decision(decision: InventoryDecision) -> WorkingDecision:
    groups = _groups(decision)

    if decision.decision in {"split_recommended", "three_realizations_provisional"}:
        return WorkingDecision(
            base_unit=decision.base_unit,
            class_name=decision.class_name,
            evidential_decision=decision.decision,
            working_decision="split",
            basis="evidence",
            confidence=decision.confidence,
            groups=groups,
        )

    if decision.decision == "merge_supported":
        return WorkingDecision(
            base_unit=decision.base_unit,
            class_name=decision.class_name,
            evidential_decision=decision.decision,
            working_decision="merge",
            basis="evidence",
            confidence=decision.confidence,
            groups=groups,
        )

    if decision.decision != "unresolved":
        raise ValueError(f"unsupported inventory decision: {decision.decision}")

    if decision.base_unit == "r":
        return _rhotic(decision)

    if decision.acoustic_evidence in _ACOUSTIC_DIFFERENCE:
        return WorkingDecision(
            base_unit=decision.base_unit,
            class_name=decision.class_name,
            evidential_decision=decision.decision,
            working_decision="split",
            basis="rough:acoustic_difference_proxy_inconclusive",
            confidence="rough",
            groups=_strip_unresolved(groups),
        )

    return WorkingDecision(
        base_unit=decision.base_unit,
        class_name=decision.class_name,
        evidential_decision=decision.decision,
        working_decision="merge",
        basis="rough:no_reliable_acoustic_difference",
        confidence="rough",
        groups=_merged(decision.base_unit, groups),
    )


def calibrated_working_decision(
    decision: InventoryDecision,
    contexts: BaseContextResult | None,
) -> WorkingDecision:
    rough = working_decision(decision)
    if rough.basis == "evidence" or contexts is None or not contexts.tested:
        return rough

    base = decision.base_unit
    if len(contexts.clusters) == 1:
        groups = (RealizationGroup(id=f"{base}_shared", contexts=contexts.clusters[0]),)
    else:
        groups = tuple(
            RealizationGroup(id=f"{base}_{'_'.join(cluster)}", contexts=cluster)
            for cluster in contexts.clusters
        )
    complete = all(pair.verdict in {"distinct", "mergeable"} for pair in contexts.pairs)
    return WorkingDecision(
        base_unit=base,
        class_name=decision.class_name,
        evidential_decision=decision.decision,
        working_decision="split" if len(groups) > 1 else "merge",
        basis="calibrated" if complete else "calibrated_partial",
        confidence="calibrated" if complete else "calibrated_partial",
        groups=groups,
    )
