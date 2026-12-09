from __future__ import annotations

import argparse
from pathlib import Path
import sys

from .adapt import MAX_ROUNDS, adapt, recorded_everything
from .probe import probe_lines, write_probe_session


def new_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="phonoweave new-session")
    parser.add_argument("root", type=Path, help="folder in which the session folder is created")
    parser.add_argument("--layers", default="C4", help="pitch layers, e.g. C4 or 'C4 G4'")
    parser.add_argument("--bpm", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    from .supplement_session import parse_layers

    lines = probe_lines(seed=args.seed)
    session = write_probe_session(args.root, parse_layers(args.layers), args.bpm, lines)
    print(f"Session: {session}")
    print(f"Round 1: {len(lines)} lines, {sum(map(len, lines))} syllables per pitch layer")
    print("Record it on the supplement page, then run: phonoweave adapt <session>")
    return 0


def adapt_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="phonoweave adapt")
    parser.add_argument("session", type=Path)
    parser.add_argument("--max-rounds", type=int, default=MAX_ROUNDS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true", help="analyze even if some lines are not recorded")
    args = parser.parse_args(argv)

    session = args.session.expanduser().resolve()
    done, total = recorded_everything(session)
    if done < total and not args.force:
        print(f"{total - done} of {total} takes are not recorded yet.", file=sys.stderr)
        return 1

    result = adapt(session, args.max_rounds, args.seed)
    print(f"Round {result.round} analyzed. Boundaries flagged for review: {result.flagged}")
    if result.pending.descriptions:
        print("Still undecided:")
        for line in result.pending.descriptions:
            print(f"  {line}")
    if result.new_lines:
        print(
            f"Round {result.round + 1}: {len(result.new_lines)} new lines were added to the session. "
            "Record them, then run phonoweave adapt again."
        )
        return 0

    from .plan_cli import main as plan_main

    if result.pending.descriptions:
        print(f"Round limit reached ({args.max_rounds}); undecided pairs stay separate.")
    output = session / "plan"
    print("Building the recording list...")
    return plan_main([str(session), "-o", str(output), "--calibrated", "--finals-from-bank"])
