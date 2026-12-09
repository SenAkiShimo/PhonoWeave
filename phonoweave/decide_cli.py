from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

from .coverage import analyze_coverage
from .inventory import analyze_voicebank_inventory
from .vowel_tail import VowelTailAnalysis, analyze_vowel_tails
from .working_decision import WorkingDecision, working_decision


def _yaml_scalar(value: object) -> str:
    if value is None:
        return "null"
    if isinstance(value, float):
        return f"{value:.3f}"
    text = str(value)
    if not text or any(char in text for char in ":#[]{},\n") or text.strip() != text:
        return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return text


def _payload(voicebank: Path, consonants: list[WorkingDecision], tails: VowelTailAnalysis | None) -> dict:
    payload: dict[str, object] = {"voicebank": str(voicebank), "initials": [], "tails": None}
    for item in consonants:
        payload["initials"].append(
            {
                "base_unit": item.base_unit,
                "class": item.class_name,
                "evidential_decision": item.evidential_decision,
                "working_decision": item.working_decision,
                "basis": item.basis,
                "confidence": item.confidence,
                "units": [{"id": group.id, "contexts": list(group.contexts)} for group in item.groups],
            }
        )
    if tails is not None:
        payload["tails"] = {
            "samples": tails.samples,
            "skipped": tails.skipped,
            "groups": [
                {
                    "group": group.group,
                    "counts": group.counts,
                    "units": [{"id": unit.id, "finals": list(unit.finals)} for unit in group.units],
                    "pairs": [
                        {
                            "left": pair.left,
                            "right": pair.right,
                            "strata": pair.strata,
                            "median_balanced_accuracy": pair.median_balanced_accuracy,
                            "pooled_balanced_accuracy": pair.pooled_balanced_accuracy,
                            "verdict": pair.verdict,
                        }
                        for pair in group.pairs
                    ],
                }
                for group in tails.groups
            ],
        }
    return payload


def _yaml(payload: dict) -> str:
    lines = ["schema_version: 1", f"voicebank: {_yaml_scalar(payload['voicebank'])}", "initials:"]
    for item in payload["initials"]:
        lines.append(f"  - base_unit: {_yaml_scalar(item['base_unit'])}")
        for key in ("class", "evidential_decision", "working_decision", "basis", "confidence"):
            lines.append(f"    {key}: {_yaml_scalar(item[key])}")
        lines.append("    units:")
        for unit in item["units"]:
            contexts = ", ".join(_yaml_scalar(context) for context in unit["contexts"])
            lines.append(f"      - id: {_yaml_scalar(unit['id'])}")
            lines.append(f"        contexts: [{contexts}]")
    tails = payload["tails"]
    if tails is None:
        lines.append("tails: null")
    else:
        lines.extend(["tails:", f"  samples: {tails['samples']}", f"  skipped: {tails['skipped']}", "  groups:"])
        for group in tails["groups"]:
            lines.append(f"    - group: {_yaml_scalar(group['group'])}")
            lines.append("      units:")
            for unit in group["units"]:
                finals = ", ".join(_yaml_scalar(final) for final in unit["finals"])
                lines.append(f"        - id: {_yaml_scalar(unit['id'])}")
                lines.append(f"          finals: [{finals}]")
            lines.append("      pairs:")
            for pair in group["pairs"]:
                lines.append(
                    f"        - {{left: {_yaml_scalar(pair['left'])}, right: {_yaml_scalar(pair['right'])}, "
                    f"strata: {pair['strata']}, "
                    f"median_ba: {_yaml_scalar(pair['median_balanced_accuracy'])}, "
                    f"pooled_ba: {_yaml_scalar(pair['pooled_balanced_accuracy'])}, "
                    f"verdict: {pair['verdict']}}}"
                )
    lines.extend(["metadata:", "  generator: phonoweave", "  stage: working_decisions", "  perceptual_validation: not_tested"])
    return "\n".join(lines) + "\n"


def _print_report(payload: dict) -> None:
    print(f"Voicebank: {payload['voicebank']}")
    print()
    print("Initials")
    print(f"  {'base':5}{'evidence':32}{'working':9}{'basis':46}units")
    for item in payload["initials"]:
        units = ", ".join(unit["id"] for unit in item["units"])
        print(
            f"  {item['base_unit']:5}{item['evidential_decision']:32}{item['working_decision']:9}"
            f"{item['basis']:46}{units}"
        )
    tails = payload["tails"]
    if tails is None:
        return
    print()
    print(f"Vowel tails (samples={tails['samples']}, skipped={tails['skipped']})")
    for group in tails["groups"]:
        units = "  ".join(
            unit["id"] + ("(" + "+".join(unit["finals"]) + ")" if len(unit["finals"]) > 1 else "")
            for unit in group["units"]
        )
        counts = ", ".join(f"{final}={count}" for final, count in group["counts"].items())
        print(f"  [{group['group']}] {units}")
        print(f"      samples: {counts}")
        for pair in group["pairs"]:
            ba = pair["median_balanced_accuracy"]
            pooled = pair["pooled_balanced_accuracy"]
            ba_text = f"{ba:.2f}" if ba is not None else "n/a"
            pooled_text = f"{pooled:.2f}" if pooled is not None else "n/a"
            print(
                f"      {pair['left']} vs {pair['right']}: ba={ba_text} "
                f"(strata={pair['strata']}, pooled={pooled_text}) -> {pair['verdict']}"
            )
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
    args = parser.parse_args(argv)

    voicebank = args.voicebank.expanduser().resolve()
    consonants: list[WorkingDecision] = []
    if not args.tails_only:
        analysis = analyze_voicebank_inventory(voicebank)
        observed = {item.base_unit: item.observations for item in analyze_coverage(voicebank).items}
        consonants = []
        for decision in analysis.decisions:
            item = working_decision(decision)
            if observed.get(item.base_unit, 0) == 0:
                item = replace(item, basis="no_observations", confidence="none")
            consonants.append(item)
    tails = analyze_vowel_tails(voicebank)

    payload = _payload(voicebank, consonants, tails)
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(_yaml(payload), encoding="utf-8")

    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        _print_report(payload)
        print(f"Output: {output}")
    return 0
