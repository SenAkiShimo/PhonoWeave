from __future__ import annotations

import argparse
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path


def _units(session: Path) -> dict:
    path = session.expanduser() / "plan" / "syllable_units.json"
    if not path.is_file():
        raise SystemExit(f"{path} not found: finish the testing rounds of this session first")
    return json.loads(path.read_text(encoding="utf-8"))


def partitions(units: dict) -> dict[str, dict[str, str]]:
    groups: dict[str, dict[str, str]] = defaultdict(dict)
    for info in units.values():
        if info["onset"]:
            groups[info["onset"]][info["final"]] = info["connection"]
        groups["VC"][info["final"]] = info["tail"]
    return groups


def _blocks(mapping: dict[str, str]) -> list[list[str]]:
    blocks: dict[str, list[str]] = defaultdict(list)
    for item, label in sorted(mapping.items()):
        blocks[label].append(item)
    return sorted(blocks.values())


def compare(left: dict, right: dict) -> list[dict]:
    rows = []
    a, b = partitions(left), partitions(right)
    for name in sorted(set(a) & set(b), key=lambda key: (key == "VC", key)):
        shared = sorted(set(a[name]) & set(b[name]))
        pairs = list(combinations(shared, 2))
        flips = [
            (x, y)
            for x, y in pairs
            if (a[name][x] == a[name][y]) != (b[name][x] == b[name][y])
        ]
        rows.append(
            {
                "name": name,
                "left": _blocks({key: a[name][key] for key in shared}),
                "right": _blocks({key: b[name][key] for key in shared}),
                "pairs": len(pairs),
                "flips": flips,
            }
        )
    return rows


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="phonoweave compare-sessions")
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    args = parser.parse_args(argv)
    rows = compare(_units(args.left), _units(args.right))
    total = sum(row["pairs"] for row in rows)
    flipped = sum(len(row["flips"]) for row in rows)
    for row in rows:
        if row["left"] == row["right"]:
            print(f"{row['name']}: same  {' | '.join(' '.join(block) for block in row['left'])}")
            continue
        print(f"{row['name']}: differs")
        print(f"  {args.left.name}: {' | '.join(' '.join(block) for block in row['left'])}")
        print(f"  {args.right.name}: {' | '.join(' '.join(block) for block in row['right'])}")
        print(f"  pairs that changed: {', '.join(f'{x}/{y}' for x, y in row['flips'])}")
    agreement = 1 - flipped / total if total else 1.0
    print(f"\nPair agreement: {agreement:.1%} ({total - flipped} of {total} pairs decided the same way)")
    return 0
