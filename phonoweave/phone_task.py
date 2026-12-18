from __future__ import annotations

import base64
import io
import json
import re
import time
import zipfile
import zlib
from pathlib import Path

from .supplement_session import MAX_WAV_BYTES, load_session, save_take, take_path

SESSION_NAME = re.compile(r"session_\d{8}_\d{6}")

PHONE_PAGE = "https://senakishimo.github.io/PhonoWeave/record/"
MAX_ZIP_BYTES = 512 * 1024 * 1024


def task_payload(session: Path, layer: str | None = None) -> dict:
    session = session.expanduser().resolve()
    state = load_session(session)
    layer = layer or state["layers"][0]
    if layer not in state["layers"]:
        raise ValueError("unknown pitch layer")
    done = set(state["completed"].get(layer, []))
    indices = [index for index in range(len(state["lines"])) if index not in done]
    return {
        "s": session.name,
        "l": layer,
        "b": state["bpm"],
        "i": indices,
        "t": ["_".join(state["lines"][index]) for index in indices],
    }


def encode_task(payload: dict, compress: bool = False) -> str:
    raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if not compress:
        return "j" + base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    compressor = zlib.compressobj(9, zlib.DEFLATED, -15)
    packed = compressor.compress(raw) + compressor.flush()
    return base64.urlsafe_b64encode(packed).decode("ascii").rstrip("=")


def task_url(session: Path, base: str = PHONE_PAGE, layer: str | None = None) -> dict:
    payload = task_payload(session, layer)
    return {"url": f"{base}#{encode_task(payload)}", "lines": len(payload["i"]), "layer": payload["l"]}


def import_phone_zip(root: Path, data: bytes) -> dict:
    if len(data) > MAX_ZIP_BYTES:
        raise ValueError("file is too large")
    root = root.expanduser().resolve()
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as error:
        raise ValueError("not a recording package from the phone page") from error
    with archive:
        try:
            manifest = json.loads(archive.read("manifest.json").decode("utf-8"))
        except (KeyError, ValueError) as error:
            raise ValueError("the package has no readable manifest") from error
        name = str(manifest.get("session", ""))
        session = (root / name).resolve()
        if name and SESSION_NAME.fullmatch(name) and not session.exists() and "session.json" in archive.namelist():
            meta = json.loads(archive.read("session.json").decode("utf-8"))
            if not isinstance(meta.get("lines"), list) or not meta.get("layers"):
                raise ValueError("the package carries a broken session")
            session.mkdir(parents=True)
            (session / "session.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            for layer_name in meta["layers"]:
                (session / layer_name).mkdir(exist_ok=True)
        if not name or session.parent != root or not (session / "session.json").is_file():
            raise ValueError(f"no session named {name!r} in {root}")
        state = load_session(session)
        default_layer = str(manifest.get("layer", ""))
        saved = 0
        for take in manifest.get("takes", []):
            layer = str(take.get("layer", default_layer))
            index = int(take["index"])
            if not 0 <= index < len(state["lines"]):
                raise ValueError("the package refers to a line that is not in the session")
            if list(take.get("tokens", [])) != list(state["lines"][index]):
                raise ValueError(f"line {index + 1} does not match the session")
            info = archive.getinfo(str(take["file"]))
            if info.file_size > MAX_WAV_BYTES:
                raise ValueError("a recording is too large")
            audio = archive.read(info)
            try:
                existing = take_path(session, layer, index)
            except ValueError:
                existing = None
            if existing is not None:
                if existing.read_bytes() == audio:
                    continue
                _forget_boundaries(session, f"{layer}/{existing.name}")
            save_take(
                session,
                layer,
                index,
                audio,
                int(take["sample_rate"]),
                [float(value) for value in take["beats_ms"]],
                bool(take.get("click", True)),
            )
            saved += 1
    return {"session": str(session), "saved": saved}


def _forget_boundaries(session: Path, key: str) -> None:
    path = session / "boundaries_manual.json"
    if not path.is_file():
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.pop(key, None) is not None:
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def export_takes(session: Path, output_dir: Path) -> Path:
    session = session.expanduser().resolve()
    state = load_session(session)
    meta = json.loads((session / "session.json").read_text(encoding="utf-8"))
    output_dir.mkdir(parents=True, exist_ok=True)
    target = output_dir / f"{session.name}_recordings_{time.strftime('%Y%m%d_%H%M%S')}.zip"
    takes = []
    with zipfile.ZipFile(target, "w", zipfile.ZIP_STORED) as archive:
        archive.writestr("session.json", json.dumps(meta, ensure_ascii=False, indent=2))
        for layer, done in state["completed"].items():
            for index in done:
                wav = take_path(session, layer, index)
                info = json.loads(wav.with_suffix(".json").read_text(encoding="utf-8"))
                name = f"{layer}/{wav.name}"
                archive.write(wav, name)
                takes.append(
                    {
                        "index": index,
                        "layer": layer,
                        "tokens": state["lines"][index],
                        "file": name,
                        "sample_rate": info["sample_rate"],
                        "beats_ms": info["beats_ms"],
                        "click": info.get("click", True),
                    }
                )
        manifest = {"session": session.name, "layer": state["layers"][0], "bpm": state["bpm"], "takes": takes}
        archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False))
    return target


def export_lines(session: Path) -> dict:
    session = session.expanduser().resolve()
    meta = json.loads((session / "session.json").read_text(encoding="utf-8"))
    return {"session": session.name, "lines": meta["lines"], "rounds": meta.get("rounds", [])}


def import_lines(root: Path, data: dict) -> Path:
    root = root.expanduser().resolve()
    name = str(data.get("session", ""))
    session = (root / name).resolve()
    if not name or session.parent != root or not (session / "session.json").is_file():
        raise ValueError(f"no session named {name!r} in {root}")
    path = session / "session.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    lines = [list(line) for line in data.get("lines", [])]
    if lines[: len(meta["lines"])] != [list(line) for line in meta["lines"]]:
        raise ValueError("this list does not continue the session on this computer")
    meta["lines"] = lines
    meta["rounds"] = data.get("rounds", meta.get("rounds", []))
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return session
