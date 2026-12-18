from __future__ import annotations

import base64
import io
import json
import zipfile
import zlib
from pathlib import Path

from .supplement_session import MAX_WAV_BYTES, load_session, save_take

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
        if not name or session.parent != root or not (session / "session.json").is_file():
            raise ValueError(f"no session named {name!r} in {root}")
        state = load_session(session)
        layer = str(manifest.get("layer", ""))
        saved = 0
        for take in manifest.get("takes", []):
            index = int(take["index"])
            if not 0 <= index < len(state["lines"]):
                raise ValueError("the package refers to a line that is not in the session")
            if list(take.get("tokens", [])) != list(state["lines"][index]):
                raise ValueError(f"line {index + 1} does not match the session")
            info = archive.getinfo(str(take["file"]))
            if info.file_size > MAX_WAV_BYTES:
                raise ValueError("a recording is too large")
            save_take(
                session,
                layer,
                index,
                archive.read(info),
                int(take["sample_rate"]),
                [float(value) for value in take["beats_ms"]],
                bool(take.get("click", True)),
            )
            saved += 1
    return {"session": str(session), "saved": saved}
