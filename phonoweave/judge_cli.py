from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .recognizer_judge import DEFAULT_MODEL, Wav2Vec2Judge, analyze_recognizer


def _number(value: float | None, digits: int = 4) -> str:
    return f"{value:.{digits}f}" if value is not None else "n/a"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="phonoweave judge")
    parser.add_argument("voicebank", type=Path)
    parser.add_argument("--bases", nargs="+", metavar="ONSET", help="onsets to test (default: all)")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", help="cpu, mps or cuda (default: mps when available)")
    parser.add_argument("--max-targets", type=int, default=3, help="target syllables per context and layer")
    parser.add_argument("--donors", type=int, default=2, help="donor syllables per substitution")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", type=Path, help="also write the result as JSON")
    args = parser.parse_args(argv)

    try:
        judge = Wav2Vec2Judge(args.model, args.device)
    except ImportError:
        print(
            "The recognizer judge needs PyTorch and transformers: "
            "python -m pip install -e '.[judges]'",
            file=sys.stderr,
        )
        return 1
    print(f"Model: {args.model} on {judge.device}", file=sys.stderr)

    def progress(count: int) -> None:
        print(f"  {count} renders", file=sys.stderr, flush=True)

    result = analyze_recognizer(
        args.voicebank,
        judge,
        set(args.bases) if args.bases else None,
        args.max_targets,
        args.donors,
        args.seed,
        progress,
    )

    print(f"Voicebank: {result.voicebank}")
    print(f"Renders: {result.renders}")
    print(f"Known-different substitution change (scale): {_number(result.positive_scale)}")
    print()
    for base, judgement in sorted(result.bases.items()):
        counts = ", ".join(f"{name}={count}" for name, count in sorted(judgement.counts.items()))
        print(f"{base} ({counts})")
        for pair in judgement.pairs:
            print(
                f"  {pair.left} vs {pair.right}: extra change={_number(pair.effect)} "
                f"(upper {_number(pair.upper_bound)}, merge below {_number(pair.margin)}, "
                f"p={_number(pair.p_value)}, targets={pair.targets}) -> {pair.verdict}"
            )

    if args.json is not None:
        payload = {
            "voicebank": str(result.voicebank),
            "model": args.model,
            "renders": result.renders,
            "positive_scale": result.positive_scale,
            "bases": {
                base: {
                    "counts": judgement.counts,
                    "pairs": [pair.__dict__ for pair in judgement.pairs],
                }
                for base, judgement in result.bases.items()
            },
        }
        args.json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"JSON: {args.json}")
    return 0
