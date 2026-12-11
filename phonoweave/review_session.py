from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path

from .adapt import adapt, recorded_everything
from .auto_oto import build_session_oto, take_boundaries
from .probe import probe_lines, write_probe_session


def new_probe_session(root: Path, layers: list[str], bpm: int) -> Path:
    return write_probe_session(root, layers, bpm, probe_lines())


def review_items(session: Path, show_all: bool = False) -> dict:
    session = session.expanduser().resolve()
    report = build_session_oto(session)
    items = []
    for layer, takes in report["layers"].items():
        for take in takes:
            key = f"{layer}/{take['wav']}"
            for token in take["tokens"]:
                flags = list(token["flags"])
                if show_all or (flags and flags != ["manual"]):
                    items.append(_token_item(layer, take["wav"], token))
    return {"tokens": report["tokens"], "items": items}


def _token_item(layer: str, wav: str, token: dict) -> dict:
    return {
        "key": f"{layer}/{wav}",
        "layer": layer,
        "wav": wav,
        "index": token["index"],
        "syllable": token["syllable"],
        "onset": token["onset"],
        "consonant_ms": token["consonant_ms"],
        "vowel_ms": token["vowel_ms"],
        "end_ms": token["end_ms"],
        "beat_ms": token["beat_ms"],
        "flags": list(token["flags"]),
    }


def take_review(session: Path, key: str) -> list[dict]:
    from dataclasses import asdict

    layer, _, wav = key.partition("/")
    wav_for(session, layer, wav)
    return [_token_item(layer, wav, asdict(token)) for token in take_boundaries(session, key)]


def wav_for(session: Path, layer: str, wav: str) -> Path:
    session = session.expanduser().resolve()
    path = (session / layer / wav).resolve()
    if path.parent.parent != session or path.suffix.lower() != ".wav" or not path.is_file():
        raise ValueError("unknown recording")
    return path


def save_boundary(session: Path, key: str, index: int, consonant_ms: float, vowel_ms: float) -> None:
    session = session.expanduser().resolve()
    layer, _, wav = key.partition("/")
    wav_for(session, layer, wav)
    if not 0 <= consonant_ms <= vowel_ms:
        raise ValueError("the consonant must start before the vowel")
    path = session / "boundaries_manual.json"
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    data.setdefault(key, {})[str(int(index))] = {
        "consonant_ms": round(float(consonant_ms), 1),
        "vowel_ms": round(float(vowel_ms), 1),
    }
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def list_sessions(root: Path) -> list[dict]:
    from .supplement_session import load_session

    root = root.expanduser().resolve()
    if not root.is_dir():
        return []
    sessions = []
    for directory in sorted(root.glob("session_*"), reverse=True):
        if not (directory / "session.json").is_file():
            continue
        try:
            loaded = load_session(directory)
        except (ValueError, KeyError, json.JSONDecodeError):
            continue
        total = len(loaded["lines"]) * len(loaded["layers"])
        done = sum(len(indexes) for indexes in loaded["completed"].values())
        sessions.append(
            {
                "directory": str(directory),
                "name": directory.name,
                "layers": loaded["layers"],
                "recorded": done,
                "total": total,
                "rounds": len(loaded.get("rounds") or [1]),
                "finished": (directory / "voicebank" / "presamp.ini").is_file(),
            }
        )
    return sessions


OPTIONS = ("drop_er", "skip_zero_vc", "glides_as_vowels")


def _options(session: Path) -> dict:
    meta = json.loads((session / "session.json").read_text(encoding="utf-8"))
    return {key: bool(meta.get("options", {}).get(key)) for key in OPTIONS}


def set_options(session: Path, options: dict) -> dict:
    session = session.expanduser().resolve()
    path = session / "session.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    current = meta.get("options", {})
    current.update({key: bool(value) for key, value in options.items() if key in OPTIONS})
    meta["options"] = current
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return _options(session)


def _final_round(session: Path) -> dict | None:
    meta = json.loads((session / "session.json").read_text(encoding="utf-8"))
    return next((block for block in meta.get("rounds", []) if block.get("final")), None)


def _plan_remaining(session: Path, options: dict) -> list[list[str]]:
    from .plan_cli import main as plan_main

    meta = json.loads((session / "session.json").read_text(encoding="utf-8"))
    output = session / "plan"
    output.mkdir(parents=True, exist_ok=True)
    recorded = output / "recorded.txt"
    recorded.write_text("\n".join("_".join(line) for line in meta["lines"]) + "\n", encoding="utf-8")
    argv = [
        str(session), "-o", str(output), "--calibrated", "--unclear", "merge",
        "--standard-syllables", "--recorded", str(recorded),
    ]
    argv.append("--skip-zero-vc" if options.get("skip_zero_vc") else "--split-zero-vc")
    if not options.get("glides_as_vowels"):
        argv.append("--glide-onsets")
    if options.get("drop_er"):
        argv += ["--drop", "er"]
    log = io.StringIO()
    with redirect_stdout(log):
        code = plan_main(argv)
    if code != 0:
        raise ValueError("building the recording list failed")
    text = (output / "reclist.txt").read_text(encoding="utf-8")
    return [line.split("_") for line in text.split() if line]


def _append_final(session: Path, lines: list[list[str]]) -> None:
    path = session / "session.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    rounds = meta.get("rounds") or [{"round": 1, "first_line": 0, "lines": len(meta["lines"])}]
    rounds.append(
        {"round": len(rounds) + 1, "first_line": len(meta["lines"]), "lines": len(lines), "final": True}
    )
    meta["lines"].extend(lines)
    meta["rounds"] = rounds
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _bank(session: Path) -> dict:
    from .personal_bank import export_bank

    report = export_bank(session)
    return {
        "status": "bank",
        "folder": report["folder"],
        "guide": str(Path(report["folder"]) / "拆音说明.md"),
        "entries": report["layers"],
        "unchecked": len(report["unchecked"]),
    }


def run_round(session: Path, force: bool = False, options: dict | None = None) -> dict:
    session = session.expanduser().resolve()
    done, total = recorded_everything(session)
    if done < total:
        return {"status": "incomplete", "missing": total - done}
    if not force:
        unchecked = review_items(session)["items"]
        if unchecked:
            return {"status": "needs_review", "flagged": len(unchecked)}
    if _final_round(session) is not None:
        return _bank(session)
    result = adapt(session)
    payload = {
        "round": result.round,
        "flagged": result.flagged,
        "undecided": list(result.pending.descriptions),
        "new_lines": len(result.new_lines),
    }
    if result.new_lines:
        return {**payload, "status": "next_round"}

    pending = result.pending
    payload["undecided"] = []
    settled = {
        "merged": [text.rsplit(" (", 1)[0] for text, same in zip(pending.descriptions, pending.leans_same) if same],
        "separate": [
            text.rsplit(" (", 1)[0] for text, same in zip(pending.descriptions, pending.leans_same) if not same
        ],
    }
    options = {**_options(session), **{key: bool((options or {}).get(key)) for key in ("drop_er", "skip_zero_vc")}}
    lines = _plan_remaining(session, options)
    if not lines:
        return {**payload, **settled, **_bank(session)}
    _append_final(session, lines)
    return {
        **payload,
        **settled,
        "status": "final_round",
        "options": options,
        "new_lines": len(lines),
        "reclist": str(session / "plan" / "reclist.txt"),
    }
