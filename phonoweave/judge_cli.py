from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .recognizer_judge import (
    DEFAULT_MODEL,
    EmbeddingJudge,
    SingMOSJudge,
    Wav2Vec2Judge,
    analyze_recognizer,
)


def _number(value: float | None, digits: int = 4) -> str:
    return f"{value:.{digits}f}" if value is not None else "n/a"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="phonoweave judge")
    parser.add_argument("voicebank", type=Path)
    parser.add_argument("--bases", nargs="+", metavar="ONSET", help="onsets to test (default: all)")
    parser.add_argument(
        "--judge",
        choices=("recognizer", "embedding", "naturalness"),
        default="recognizer",
        help="recognizer: phone posteriors (wav2vec2); embedding: a middle hidden layer of the "
        "same model; naturalness: predicted singing MOS (SingMOS)",
    )
    parser.add_argument("--layer", type=int, help="hidden layer for --judge embedding (default: middle)")
    parser.add_argument("--model", help=f"default: {DEFAULT_MODEL} or singmos_pro")
    parser.add_argument("--device", help="cpu, mps or cuda (default: mps when available)")
    parser.add_argument("--max-targets", type=int, default=3, help="target syllables per context and layer")
    parser.add_argument("--donors", type=int, default=2, help="donor syllables per substitution")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", type=Path, help="also write the result as JSON")
    args = parser.parse_args(argv)

    try:
        if args.judge == "recognizer":
            model = args.model or DEFAULT_MODEL
            judge = Wav2Vec2Judge(model, args.device)
        elif args.judge == "embedding":
            model = args.model or DEFAULT_MODEL
            judge = EmbeddingJudge(model, args.device, args.layer)
        else:
            model = args.model or "singmos_pro"
            judge = SingMOSJudge(model, args.device)
    except ImportError as error:
        if args.judge == "naturalness":
            print(
                f"Could not load the SingMOS predictor ({error.name}). It depends on s3prl, "
                "which needs an older PyTorch/torchaudio than recent releases; run this judge "
                "in an environment with Python 3.11, torch/torchaudio 2.4, s3prl, scipy and librosa.",
                file=sys.stderr,
            )
        else:
            print(
                f"Missing dependency ({error.name}). Install the optional judges: "
                "python -m pip install -e '.[judges]'",
                file=sys.stderr,
            )
        return 1
    print(f"Judge: {args.judge}, model {model} on {judge.device}", file=sys.stderr)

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
    print(f"Judge: {args.judge} ({model})")
    print(f"Known-different substitution change (scale): {_number(result.positive_scale)}")
    if result.positive_scale is None or result.positive_scale <= 0:
        print(
            "This judge failed its control: substituting a different onset does not change its "
            "score more than a same-context substitution, so none of its verdicts are usable."
        )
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
            "judge": args.judge,
            "model": model,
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
