from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .bank_audit import audit_bank, format_audit
from .bank_concordance import compare_with_bank, format_concordance
from .bank_supplement import (
    build_bank_supplement,
    control_rows,
    include_different_axis,
    select_rows,
    uncovered_connections,
)
from .diagnostic_selector import select_diagnostic_items
from .evidence_gap import build_evidence_completion_plan
from .evidence_gap_cli import _payload
from .inventory import analyze_voicebank_inventory
from .profile import build_speaker_profile
from .reclist_cli import (
    add_reclist_arguments,
    compile_reclist,
    load_syllables,
    print_summary,
)
from .supplement_plan import build_supplement_plan
from .supplement_reclist import build_supplement_reclist
from .plan_summary import build_summary
from .tolerance import apply_tolerance
from .transition_evidence import apply_transition_evidence, collect_reports
from .synthesis_inventory import (
    build_synthesis_inventory,
    load_synthesis_inventory,
    merge_inventories,
    synthesis_inventory_yaml,
)


def _recorded_lines(path: Path | None) -> list[list[str]] | None:
    if path is None:
        return None
    return [line.split("_") for line in path.read_text(encoding="utf-8").split() if line]


def syllable_units(syllables, units) -> dict[str, dict[str, str | None]]:
    return {
        item.text: {
            "onset": item.onset or None,
            "final": item.final,
            "tail": item.tail,
            "initial": units.unit(item, "initial"),
            "connection": units.connection(item),
        }
        for item in syllables
    }


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="phonoweave plan")
    parser.add_argument("voicebank", type=Path)
    parser.add_argument("-o", "--output-dir", type=Path, default=Path("phonoweave_plan"))
    parser.add_argument(
        "--with-supplement",
        action="store_true",
        help="also write the optional supplementary recording list and evidence gaps",
    )
    parser.add_argument(
        "--transition-evidence",
        action="store_true",
        help="split m, n and l along the axes the transition analysis supports",
    )
    parser.add_argument("--transition-permutations", type=int, default=4000)
    parser.add_argument(
        "--supplement-control",
        nargs="+",
        metavar="ONSET",
        help="also list these onsets in bank_supplement.txt even without evidence, "
        "to record them as controls",
    )
    parser.add_argument(
        "--supplement-onsets",
        nargs="+",
        metavar="ONSET",
        help="only include these onsets in bank_supplement.txt",
    )
    parser.add_argument(
        "--supplement-different-axis",
        action="store_true",
        help="also record the extra variant for onsets the voicebank splits along a "
        "different axis than the evidence does",
    )
    parser.add_argument(
        "--single-layer-evidence",
        action="store_true",
        help="for a voicebank with one usable layer, judge s, sh, x and the affricates "
        "from within-layer tests (low confidence)",
    )
    parser.add_argument(
        "--inventory",
        nargs="+",
        type=Path,
        metavar="FILE",
        help="use the decisions from these synthesis_inventory.yaml files (analyses of the "
        "same speaker, for example from a CV-only voicebank) instead of analysing this "
        "voicebank; a split called by any of them is kept",
    )
    parser.add_argument(
        "--calibrated",
        action="store_true",
        help="decide unresolved onsets and VC final classes against speaker-internal "
        "controls (see phonoweave decide)",
    )
    parser.add_argument(
        "--judge-results",
        nargs="+",
        type=Path,
        metavar="FILE",
        help="with --calibrated: JSON files from phonoweave judge; a context pair is merged "
        "when every file calls it mergeable",
    )
    parser.add_argument(
        "--recorded",
        type=Path,
        metavar="FILE",
        help="lines already recorded (one per line, syllables joined by _); what they "
        "cover is left out of the new list",
    )
    parser.add_argument("--drop", nargs="+", default=[], metavar="SYLLABLE", help="syllables to leave out")
    parser.add_argument(
        "--skip-zero-vc",
        action="store_true",
        help="do not record vowel connections into syllables without an initial",
    )
    parser.add_argument(
        "--glide-onsets",
        action="store_true",
        help="treat the y and w of y- and w- syllables as initials with their own VC",
    )
    parser.add_argument(
        "--split-zero-vc",
        action="store_true",
        help="record vowel connections into syllables without an initial once per group "
        "(y, w, yu, and a/o/e) instead of once for all of them",
    )
    parser.add_argument(
        "--unclear",
        choices=("split", "merge"),
        default="split",
        help="with --calibrated: split keeps pairs the test could not settle apart; merge "
        "joins them, since no difference was found",
    )
    parser.add_argument(
        "--judge-rule",
        choices=("unanimous", "no-objection"),
        default="unanimous",
        help="unanimous: every judge calls the pair mergeable; no-objection: at least one "
        "judge calls it mergeable and none calls it distinct",
    )
    add_reclist_arguments(parser)
    args = parser.parse_args(argv)
    if args.judge_results and not args.calibrated:
        parser.error("--judge-results needs --calibrated")
    missing = [str(path) for path in args.judge_results or [] if not path.exists()]
    if missing:
        parser.error(f"judge result file not found: {', '.join(missing)}")
    if args.inventory and args.calibrated:
        parser.error("--inventory cannot be combined with --calibrated")
    if args.inventory and (
        args.with_supplement or args.transition_evidence or args.single_layer_evidence
    ):
        parser.error(
            "--inventory cannot be combined with --with-supplement, "
            "--transition-evidence or --single-layer-evidence"
        )

    syllables = tuple(item for item in load_syllables(args) if item.text not in set(args.drop))
    if not syllables:
        print("No Mandarin syllables recognized in the voicebank.", file=sys.stderr)
        return 1

    analysis = None
    transition_notes: list[str] = []
    if args.inventory:
        inventory = merge_inventories(
            [load_synthesis_inventory(path) for path in args.inventory]
        )
    else:
        analysis = analyze_voicebank_inventory(args.voicebank, args.single_layer_evidence)
        profile = build_speaker_profile(args.voicebank, analysis)
        inventory = build_synthesis_inventory(args.voicebank, profile)
    if args.transition_evidence:
        inventory, transition_notes = apply_transition_evidence(
            inventory,
            collect_reports(args.voicebank, permutations=args.transition_permutations),
        )
    calibrated_notes: list[str] = []
    if args.calibrated:
        from .calibrated_plan import (
            apply_calibrated_initials,
            apply_tail_mapping,
            load_judge_verdicts,
            tail_mapping,
        )
        from .context_split import analyze_context_splits
        from .vowel_tail import analyze_vowel_tails

        rejected: list[str] = []
        judges = load_judge_verdicts(args.judge_results or [], rejected)
        inventory, calibrated_notes = apply_calibrated_initials(
            inventory,
            analyze_context_splits(args.voicebank, seed=args.seed, merge_unclear=args.unclear == "merge"),
            judges,
            args.judge_rule,
        )
        calibrated_notes[:0] = [
            f"judge result {name} ignored: the judge failed its known-different control"
            for name in rejected
        ]
        syllables, tail_changes = apply_tail_mapping(
            syllables, tail_mapping(
                analyze_vowel_tails(args.voicebank, seed=args.seed, merge_unclear=args.unclear == "merge")
            )
        )
        calibrated_notes.extend(
            f"VC final {label} -> {target}" for label, target in sorted(tail_changes.items())
        )
    raw_inventory = inventory
    inventory, merged = apply_tolerance(inventory, args.tolerance)

    directory = args.output_dir.expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    inventory_path = directory / "synthesis_inventory.yaml"
    inventory_path.write_text(synthesis_inventory_yaml(raw_inventory), encoding="utf-8")

    try:
        compiled = compile_reclist(
            syllables,
            inventory,
            directory / "reclist.txt",
            directory / "reclist.report.json",
            args.max_syllables,
            args.restarts,
            args.seed,
            args.unresolved,
            args.stop_vc,
            _recorded_lines(args.recorded),
            args.skip_zero_vc,
            args.split_zero_vc and not args.skip_zero_vc,
        )
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1

    (directory / "syllable_units.json").write_text(
        json.dumps(syllable_units(syllables, compiled.units), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    audit = audit_bank(args.voicebank)
    audit_path = directory / "bank_audit.txt"
    audit_path.write_text(format_audit(audit) + "\n", encoding="utf-8")
    (directory / "bank_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    rows = compare_with_bank(audit, inventory, syllables, args.tolerance)
    if args.supplement_different_axis:
        rows = include_different_axis(rows, args.supplement_onsets)
    supplement_rows = select_rows(rows, args.supplement_onsets)
    controls = control_rows(args.supplement_control, syllables, supplement_rows)
    supplement_rows = supplement_rows + controls
    bank_supplement = build_bank_supplement(supplement_rows, syllables, args.max_syllables)
    missing_connections = uncovered_connections(bank_supplement, supplement_rows, syllables)
    if missing_connections:
        print(f"Supplement coverage check failed: {sorted(missing_connections)}", file=sys.stderr)
        return 1
    bank_supplement_path = directory / "bank_supplement.txt"
    if bank_supplement.lines:
        bank_supplement_path.write_text(bank_supplement.text(), encoding="utf-8")
    elif bank_supplement_path.exists():
        bank_supplement_path.unlink()

    concordance_path = directory / "bank_concordance.txt"
    concordance_path.write_text(
        format_concordance(rows) + "\n",
        encoding="utf-8",
    )

    gaps = build_evidence_completion_plan(analysis) if analysis is not None else None
    supplement_path = directory / "supplement_reclist.txt"
    gaps_path = directory / "evidence_gaps.json"
    supplement_reclist = None
    if args.with_supplement:
        supplement = build_supplement_plan(gaps)
        selection = select_diagnostic_items(args.voicebank, supplement)
        supplement_reclist = build_supplement_reclist(selection)
        supplement_path.write_text(supplement_reclist.text(), encoding="utf-8")
        gaps_path.write_text(
            json.dumps(
                _payload(gaps, supplement, selection, supplement_reclist),
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    for note in transition_notes:
        print(f"Transition evidence: {note}")
    for note in calibrated_notes:
        print(f"Calibrated: {note}")
    summary_path = directory / "summary.txt"
    summary_path.write_text(
        build_summary(
            rows + controls,
            inventory,
            bank_supplement,
            {
                "tolerance": args.tolerance,
                "transition evidence": "on" if args.transition_evidence else "off",
                "single-layer evidence": "on" if args.single_layer_evidence else "off",
                "calibrated": "on" if args.calibrated else "off",
                "judge rule": args.judge_rule if args.judge_results else "none",
                **(
                    {"inventory": ", ".join(path.name for path in args.inventory)}
                    if args.inventory
                    else {}
                ),
                "supplement different axis": "on" if args.supplement_different_axis else "off",
                "supplement onsets": " ".join(args.supplement_onsets) if args.supplement_onsets else "all",
            },
            len(audit["usable_layers"]),
            [row.base for row in controls],
        ),
        encoding="utf-8",
    )

    if merged:
        print(f"Merged under tolerance {args.tolerance}: {' '.join(merged)}")
    print_summary(compiled, len(syllables), args.unresolved)
    unresolved_count = (
        len(gaps.gaps)
        if gaps is not None and not args.calibrated
        else len({u.base_unit for u in raw_inventory.units if u.decision == "unresolved"})
    )
    print(
        f"Unresolved decisions: {unresolved_count} "
        "(treated as one unit per onset; no recording needed)"
    )
    print(f"Summary: {summary_path}")
    print(f"Inventory: {inventory_path}")
    print(f"Bank audit: {audit_path}")
    print(f"Comparison with the voicebank's own splits: {concordance_path}")
    if bank_supplement.lines:
        print(
            f"Supplement for this voicebank: {len(bank_supplement.lines)} lines for "
            f"{', '.join(bank_supplement.labels)} ({bank_supplement_path})"
        )
    else:
        print("Supplement for this voicebank: nothing to record at this tolerance")
    if supplement_reclist is not None:
        print(f"Supplement reclist lines: {len(supplement_reclist.lines)}")
        print(f"Supplement reclist: {supplement_path}")
        print(f"Evidence gaps: {gaps_path}")
    return 0
