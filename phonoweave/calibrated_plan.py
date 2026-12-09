from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

from .context_split import BaseContextResult, ContextSplitAnalysis
from .contrast_calibration import cluster_labels
from .final_table import standard_final_class
from .reclist import Syllable
from .synthesis_inventory import SynthesisInventory, SynthesisUnit
from .vowel_tail import VowelTailAnalysis

_FAMILIES = {"i_series", "u_series", "v_series", "other"}
_FH = {"f", "h"}


def tail_mapping(tails: VowelTailAnalysis) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for group in tails.groups:
        for unit in group.units:
            for label in unit.finals:
                mapping[label] = unit.id
    return mapping


def apply_tail_mapping(
    syllables: tuple[Syllable, ...],
    mapping: dict[str, str],
) -> tuple[tuple[Syllable, ...], dict[str, str]]:
    changed: dict[str, str] = {}
    output = []
    for item in syllables:
        label = item.vc_final or standard_final_class(item.onset, item.final)
        target = mapping.get(label, label)
        if label in mapping and target != item.tail:
            changed[item.tail] = target
            item = replace(item, vc_final=target)
        output.append(item)
    return tuple(output), changed


def _context_keys(base: str, label: str) -> tuple[str, ...]:
    if label not in _FAMILIES:
        return (label,)
    family = label
    if base in _FH:
        family = "rounded" if label == "u_series" else "other"
    return (f"internal:{family}", f"initial:{family}")


def load_judge_verdicts(
    paths: list[Path],
    rejected: list[str] | None = None,
) -> list[dict[tuple[str, frozenset], str]]:
    judges = []
    for path in paths:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        scale = payload.get("positive_scale")
        if scale is None or scale <= 0:
            if rejected is not None:
                rejected.append(Path(path).name)
            continue
        verdicts = {}
        for base, block in payload["bases"].items():
            for pair in block["pairs"]:
                verdicts[(base, frozenset((pair["left"], pair["right"])))] = pair["verdict"]
        judges.append(verdicts)
    return judges


JUDGE_RULES = ("unanimous", "no-objection")


def judges_allow_merge(verdicts: list[str | None], rule: str) -> bool:
    if not verdicts:
        return False
    if rule == "unanimous":
        return all(verdict == "mergeable" for verdict in verdicts)
    if rule == "no-objection":
        return "mergeable" in verdicts and "distinct" not in verdicts
    raise ValueError(f"unknown judge rule: {rule}")


def _with_judges(
    result: BaseContextResult,
    judges: list[dict[tuple[str, frozenset], str]],
    rule: str = "unanimous",
) -> tuple[BaseContextResult, list[str]]:
    if not judges:
        return result, []
    merged = []
    pairs = {}
    labels = tuple(sorted(result.counts))
    for pair in result.pairs:
        left, right = pair.left.split(":")[-1], pair.right.split(":")[-1]
        key = (result.base_unit, frozenset((left, right)))
        if pair.verdict != "mergeable" and judges_allow_merge([judge.get(key) for judge in judges], rule):
            pair = replace(pair, verdict="mergeable")
            merged.append(f"{left}+{right}")
        pairs[frozenset((left, right))] = pair
    if not merged:
        return result, []
    clusters = cluster_labels(labels, pairs)
    return replace(result, pairs=tuple(pairs.values()), clusters=clusters), merged


def apply_calibrated_initials(
    inventory: SynthesisInventory,
    contexts: ContextSplitAnalysis,
    judges: list[dict[tuple[str, frozenset], str]] | None = None,
    rule: str = "unanimous",
) -> tuple[SynthesisInventory, list[str]]:
    by_base: dict[str, list[SynthesisUnit]] = {}
    for unit in inventory.units:
        by_base.setdefault(unit.base_unit, []).append(unit)

    notes: list[str] = []
    units: list[SynthesisUnit] = []
    for base, current in by_base.items():
        result = contexts.bases.get(base)
        if any(unit.decision != "unresolved" for unit in current) or result is None or not result.tested:
            units.extend(current)
            continue
        result, judged = _with_judges(result, judges or [], rule)
        complete = all(pair.verdict in {"distinct", "mergeable"} for pair in result.pairs)
        confidence = "calibrated" if complete else "calibrated_partial"
        decision = "calibrated_split" if len(result.clusters) > 1 else "calibrated_merge"
        for cluster in result.clusters:
            unit_id = f"{base}_shared" if len(result.clusters) == 1 else f"{base}_{'_'.join(cluster)}"
            keys = tuple(key for label in cluster for key in _context_keys(base, label))
            units.append(
                SynthesisUnit(
                    id=unit_id,
                    base_unit=base,
                    contexts=tuple(dict.fromkeys(keys)),
                    source_group=unit_id,
                    canonical_context=None,
                    decision=decision,
                    confidence=confidence,
                    acoustic_evidence="calibrated",
                    synthesis_evidence="not_tested",
                )
            )
        groups = " | ".join("+".join(cluster) for cluster in result.clusters)
        reason = "every judge" if rule == "unanimous" else "judges without objection"
        judged_text = f"; merged by {reason}: {', '.join(judged)}" if judged else ""
        notes.append(f"{base}: {groups} ({confidence}{judged_text})")
    return replace(inventory, units=tuple(units)), notes
