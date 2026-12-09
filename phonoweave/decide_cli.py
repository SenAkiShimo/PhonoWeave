from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

from .context_split import ContextSplitAnalysis, analyze_context_splits
from .contrast_calibration import CalibratedPair, Calibration
from .coverage import analyze_coverage
from .inventory import analyze_voicebank_inventory
from .vowel_tail import VowelTailAnalysis, analyze_vowel_tails
from .working_decision import WorkingDecision, calibrated_working_decision


def _yaml_scalar(value: object) -> str:
    if value is None:
        return "null"
    if isinstance(value, float):
        return f"{value:.3f}"
    text = str(value)
    if not text or any(char in text for char in ":#[]{},\n") or text.strip() != text:
        return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return text


def _calibration(item: Calibration) -> dict:
    return {
        "usable": item.usable,
        "subsample": item.subsample,
        "positive_draws": item.positive_draws,
        "positive_median": item.positive_median,
    }


def _pair(pair: CalibratedPair) -> dict:
    return {
        "left": pair.left.split(":")[-1],
        "right": pair.right.split(":")[-1],
        "strata": pair.strata,
        "balanced_accuracy": pair.balanced_accuracy,
        "same_threshold": pair.same_threshold,
        "distinct_threshold": pair.distinct_threshold,
        "verdict": pair.verdict,
    }


def _payload(
    voicebank: Path,
    consonants: list[WorkingDecision],
    contexts: ContextSplitAnalysis | None,
    tails: VowelTailAnalysis,
) -> dict:
    payload: dict[str, object] = {
        "voicebank": str(voicebank),
        "initial_calibration": _calibration(contexts.calibration) if contexts else None,
        "initials": [],
        "tail_calibration": _calibration(tails.calibration),
        "tails": {"source": tails.source, "samples": tails.samples, "skipped": tails.skipped, "groups": []},
    }
    for item in consonants:
        result = contexts.bases.get(item.base_unit) if contexts else None
        payload["initials"].append(
            {
                "base_unit": item.base_unit,
                "class": item.class_name,
                "evidential_decision": item.evidential_decision,
                "working_decision": item.working_decision,
                "basis": item.basis,
                "confidence": item.confidence,
                "units": [{"id": group.id, "contexts": list(group.contexts)} for group in item.groups],
                "context_counts": dict(result.counts) if result else {},
                "pairs": [_pair(pair) for pair in result.pairs] if result else [],
            }
        )
    for group in tails.groups:
        payload["tails"]["groups"].append(
            {
                "group": group.group,
                "counts": group.counts,
                "units": [{"id": unit.id, "finals": list(unit.finals)} for unit in group.units],
                "pairs": [_pair(pair) for pair in group.pairs],
            }
        )
    return payload


def _yaml_pairs(lines: list[str], pairs: list[dict], indent: str) -> None:
    lines.append(f"{indent}pairs:")
    if not pairs:
        lines[-1] += " []"
    for pair in pairs:
        lines.append(
            f"{indent}  - {{left: {_yaml_scalar(pair['left'])}, right: {_yaml_scalar(pair['right'])}, "
            f"strata: {pair['strata']}, ba: {_yaml_scalar(pair['balanced_accuracy'])}, "
            f"same_below: {_yaml_scalar(pair['same_threshold'])}, "
            f"distinct_above: {_yaml_scalar(pair['distinct_threshold'])}, verdict: {pair['verdict']}}}"
        )


def _yaml_calibration(lines: list[str], name: str, block: dict | None) -> None:
    if block is None:
        lines.append(f"{name}: null")
        return
    lines.append(f"{name}:")
    for key, value in block.items():
        text = "true" if value is True else "false" if value is False else _yaml_scalar(value)
        lines.append(f"  {key}: {text}")


def _yaml(payload: dict) -> str:
    lines = ["schema_version: 2", f"voicebank: {_yaml_scalar(payload['voicebank'])}"]
    _yaml_calibration(lines, "initial_calibration", payload["initial_calibration"])
    lines.append("initials:")
    for item in payload["initials"]:
        lines.append(f"  - base_unit: {_yaml_scalar(item['base_unit'])}")
        for key in ("class", "evidential_decision", "working_decision", "basis", "confidence"):
            lines.append(f"    {key}: {_yaml_scalar(item[key])}")
        lines.append("    units:")
        for unit in item["units"]:
            contexts = ", ".join(_yaml_scalar(context) for context in unit["contexts"])
            lines.append(f"      - id: {_yaml_scalar(unit['id'])}")
            lines.append(f"        contexts: [{contexts}]")
        _yaml_pairs(lines, item["pairs"], "    ")
    _yaml_calibration(lines, "tail_calibration", payload["tail_calibration"])
    tails = payload["tails"]
    lines.extend(["tails:", f"  source: {tails['source']}", f"  samples: {tails['samples']}", f"  skipped: {tails['skipped']}", "  groups:"])
    for group in tails["groups"]:
        lines.append(f"    - group: {_yaml_scalar(group['group'])}")
        lines.append("      units:")
        for unit in group["units"]:
            finals = ", ".join(_yaml_scalar(final) for final in unit["finals"])
            lines.append(f"        - id: {_yaml_scalar(unit['id'])}")
            lines.append(f"          finals: [{finals}]")
        _yaml_pairs(lines, group["pairs"], "      ")
    lines.extend(
        [
            "metadata:",
            "  generator: phonoweave",
            "  stage: working_decisions",
            "  perceptual_validation: not_tested",
        ]
    )
    return "\n".join(lines) + "\n"


def _calibration_line(name: str, block: dict | None) -> str:
    if block is None:
        return f"{name}: skipped"
    if block["positive_median"] is None:
        return f"{name}: unavailable (no known-different pairs with enough samples)"
    status = "ok" if block["usable"] else "unusable (known-different pairs are not separable)"
    return (
        f"{name}: {status}; known-different median = {block['positive_median']:.2f} "
        f"from {block['positive_draws']} layers, subsample = {block['subsample']}"
    )


def _pair_text(pair: dict) -> str:
    def number(value: float | None) -> str:
        return f"{value:.2f}" if value is not None else "n/a"

    return (
        f"{pair['left']} vs {pair['right']}: ba={number(pair['balanced_accuracy'])} "
        f"(same <= {number(pair['same_threshold'])}, distinct >= {number(pair['distinct_threshold'])}, "
        f"layers={pair['strata']}) -> {pair['verdict']}"
    )


def _print_report(payload: dict) -> None:
    print(f"Voicebank: {payload['voicebank']}")
    print()
    print(_calibration_line("Initial calibration", payload["initial_calibration"]))
    print(_calibration_line("Tail calibration", payload["tail_calibration"]))
    if payload["initials"]:
        print()
        print("Initials")
        print(f"  {'base':5}{'evidence':30}{'working':9}{'basis':46}units")
        for item in payload["initials"]:
            units = ", ".join(unit["id"] for unit in item["units"])
            print(
                f"  {item['base_unit']:5}{item['evidential_decision']:30}{item['working_decision']:9}"
                f"{item['basis']:46}{units}"
            )
            if item["basis"].startswith("calibrated"):
                for pair in item["pairs"]:
                    print(f"        {_pair_text(pair)}")
    tails = payload["tails"]
    print()
    source = "VC entries" if tails["source"] == "vc" else "end of CV entries"
    print(f"Vowel tails from {source} (samples={tails['samples']}, skipped={tails['skipped']})")
    for group in tails["groups"]:
        units = "  ".join(
            unit["id"] + ("(" + "+".join(unit["finals"]) + ")" if len(unit["finals"]) > 1 else "")
            for unit in group["units"]
        )
        counts = ", ".join(f"{final}={count}" for final, count in group["counts"].items())
        print(f"  [{group['group']}] {units}")
        print(f"      samples: {counts}")
        for pair in group["pairs"]:
            print(f"      {_pair_text(pair)}")
    total_initial = sum(len(item["units"]) for item in payload["initials"])
    total_tail = sum(len(group["units"]) for group in tails["groups"])
    print()
    print(f"Working inventory: {total_initial} initial units, {total_tail} vowel-tail units")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="phonoweave decide")
    parser.add_argument("voicebank", type=Path)
    parser.add_argument("-o", "--output", type=Path, default=Path("working_inventory.yaml"))
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--tails-only", action="store_true", help="skip the (slow) initial analysis")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--tail-source",
        choices=("auto", "vc", "cv"),
        default="auto",
        help="auto uses VC entries when the voicebank has them",
    )
    args = parser.parse_args(argv)

    voicebank = args.voicebank.expanduser().resolve()
    consonants: list[WorkingDecision] = []
    contexts = None
    if not args.tails_only:
        print("Analyzing initials (evidence)...", file=sys.stderr, flush=True)
        analysis = analyze_voicebank_inventory(voicebank)
        print("Analyzing initials (calibrated contexts)...", file=sys.stderr, flush=True)
        contexts = analyze_context_splits(voicebank, seed=args.seed)
        observed = {item.base_unit: item.observations for item in analyze_coverage(voicebank).items}
        for decision in analysis.decisions:
            item = calibrated_working_decision(decision, contexts.bases.get(decision.base_unit))
            if observed.get(item.base_unit, 0) == 0:
                item = replace(item, basis="no_observations", confidence="none")
            consonants.append(item)
    print("Analyzing vowel tails...", file=sys.stderr, flush=True)
    tails = analyze_vowel_tails(voicebank, seed=args.seed, source=args.tail_source)

    payload = _payload(voicebank, consonants, contexts, tails)
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(_yaml(payload), encoding="utf-8")

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        _print_report(payload)
        print(f"Output: {output}")
    return 0
