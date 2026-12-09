from __future__ import annotations

import argparse
from pathlib import Path

from .auto_oto import build_session_oto


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="phonoweave auto-oto")
    parser.add_argument("session", type=Path, help="recording session folder (contains session.json)")
    args = parser.parse_args(argv)

    report = build_session_oto(args.session)
    for layer, takes in report["layers"].items():
        print(f"{layer}: {len(takes)} takes, oto.ini written")
    print(f"Tokens: {report['tokens']}, flagged for review: {report['flagged']}")
    for layer, takes in report["layers"].items():
        for take in takes:
            for token in take["tokens"]:
                if token["flags"] and list(token["flags"]) != ["manual"]:
                    print(f"  {layer}/{take['wav']} #{token['index'] + 1} {token['syllable']}: {', '.join(token['flags'])}")
    print(f"Boundaries: {Path(args.session).expanduser().resolve() / 'boundaries_auto.json'}")
    return 0
