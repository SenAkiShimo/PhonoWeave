from __future__ import annotations

import json
from pathlib import Path

FIELDS = ("offset", "consonant", "cutoff", "preutter", "overlap")


def kind_of(alias: str) -> str:
    if alias.startswith("- "):
        return "start"
    if alias.endswith(" R"):
        return "end"
    if " " in alias:
        return "vc"
    return "cv"


def parse_line(line: str) -> dict | None:
    if "=" not in line:
        return None
    wav, rest = line.split("=", 1)
    parts = rest.split(",")
    if len(parts) < 6:
        return None
    try:
        values = [float(value) for value in parts[1:6]]
    except ValueError:
        return None
    return {"wav": wav, "alias": parts[0], **dict(zip(FIELDS, values))}


def format_line(entry: dict) -> str:
    values = ",".join(f"{float(entry[field]):.1f}" for field in FIELDS)
    return f"{entry['wav']}={entry['alias']},{values}"


def _manual_path(session: Path) -> Path:
    return session / "oto_manual.json"


def load_manual(session: Path) -> dict:
    path = _manual_path(session)
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return {"lines": data.get("lines", {}), "checked": data.get("checked", {})}


def _store_manual(session: Path, manual: dict) -> None:
    _manual_path(session).write_text(json.dumps(manual, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _presamp(folder: Path) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    vowels: dict[str, list[str]] = {}
    consonants: dict[str, list[str]] = {}
    section = None
    path = folder / "presamp.ini"
    if not path.exists():
        return vowels, consonants
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("["):
            section = line
            continue
        parts = line.split("=")
        if section == "[VOWEL]" and len(parts) >= 3:
            vowels[parts[0]] = parts[2].split(",")
        elif section == "[CONSONANT]" and len(parts) >= 2:
            consonants[parts[0]] = parts[1].split(",")
    return vowels, consonants


def oto_items(session: Path) -> dict:
    session = session.expanduser().resolve()
    folder = session / "voicebank"
    if not (folder / "presamp.ini").exists():
        raise ValueError("no voicebank yet: record the remaining lines and analyze first")
    meta = json.loads((session / "session.json").read_text(encoding="utf-8"))
    manual = load_manual(session)
    vowels, consonants = _presamp(folder)
    items = []
    missing: list[str] = []
    for layer in meta["layers"]:
        path = folder / layer / "oto.ini"
        if not path.exists():
            continue
        aliases = set()
        for line in path.read_text(encoding="utf-8").splitlines():
            entry = parse_line(line)
            if entry is None:
                continue
            key = f"{layer}/{entry['alias']}"
            aliases.add(entry["alias"])
            items.append(
                {
                    **entry,
                    "layer": layer,
                    "key": key,
                    "kind": kind_of(entry["alias"]),
                    "edited": key in manual["lines"],
                    "checked": manual["checked"].get(key) == line,
                }
            )
        suffix = ""
        if aliases and all(alias.endswith(f"_{layer}") for alias in aliases):
            suffix = f"_{layer}"
        expected = {syllable for members in vowels.values() for syllable in members}
        expected |= {f"{tail} {consonant}" for tail in vowels for consonant in consonants}
        expected |= {f"{tail} R" for tail in vowels}
        missing += [f"{layer}: {alias}" for alias in sorted(expected) if alias + suffix not in aliases]
    order = {"cv": 0, "start": 1, "vc": 2, "end": 3}
    items.sort(key=lambda item: (item["layer"], order[item["kind"]], item["alias"]))
    return {
        "items": items,
        "vowels": vowels,
        "consonants": consonants,
        "missing": missing,
        "folder": str(folder),
    }


def save_entry(session: Path, entry: dict) -> dict:
    session = session.expanduser().resolve()
    layer, alias = str(entry["layer"]), str(entry["alias"])
    path = session / "voicebank" / layer / "oto.ini"
    if not path.exists() or "/" in layer or ".." in layer:
        raise ValueError("unknown pitch layer")
    lines = path.read_text(encoding="utf-8").splitlines()
    position = next(
        (index for index, line in enumerate(lines) if (parsed := parse_line(line)) and parsed["alias"] == alias),
        None,
    )
    if position is None:
        raise ValueError("unknown alias")
    current = parse_line(lines[position])
    updated = {**current, **{field: float(entry[field]) for field in FIELDS if field in entry}}
    if updated["offset"] < 0 or updated["preutter"] < 0 or updated["consonant"] < 0:
        raise ValueError("positions must not be before the start of the file")
    line = format_line(updated)
    key = f"{layer}/{alias}"
    manual = load_manual(session)
    if line != lines[position]:
        lines[position] = line
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        manual["lines"][key] = line
    manual["checked"][key] = line
    _store_manual(session, manual)
    return {**updated, "layer": layer, "key": key, "kind": kind_of(alias), "edited": key in manual["lines"], "checked": True}
