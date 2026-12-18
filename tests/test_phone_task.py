import base64
import io
import json
import struct
import zipfile
import zlib
from pathlib import Path

import pytest

from phonoweave.phone_task import encode_task, import_phone_zip, task_payload
from phonoweave.supplement_session import create_session, load_session


def _wav(samples: int = 800, rate: int = 16000) -> bytes:
    data = b"\x00\x00" * samples
    header = b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVEfmt " + struct.pack(
        "<IHHIIHH", 16, 1, 1, rate, rate * 2, 2, 16
    ) + b"data" + struct.pack("<I", len(data))
    return header + data


def _package(session: Path, takes: list[dict]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        manifest = {"session": session.name, "layer": "C4", "bpm": 100, "takes": takes}
        archive.writestr("manifest.json", json.dumps(manifest))
        for take in takes:
            archive.writestr(take["file"], _wav())
    return buffer.getvalue()


def test_task_lists_unrecorded_lines_and_decodes(tmp_path: Path) -> None:
    session = create_session(tmp_path, [("ba", "ma"), ("ni", "hao")], ["C4"], 100)
    payload = task_payload(session)
    assert payload["i"] == [0, 1] and payload["t"] == ["ba_ma", "ni_hao"]
    packed = base64.urlsafe_b64decode(encode_task(payload, compress=True) + "==")
    assert json.loads(zlib.decompress(packed, -15)) == payload
    plain = encode_task(payload)
    assert plain[0] == "j"
    assert json.loads(base64.urlsafe_b64decode(plain[1:] + "==")) == payload


def test_import_saves_takes_into_the_named_session(tmp_path: Path) -> None:
    session = create_session(tmp_path, [("ba", "ma"), ("ni", "hao")], ["C4"], 100)
    take = {"index": 1, "tokens": ["ni", "hao"], "file": "take_001.wav", "sample_rate": 16000,
            "beats_ms": [600, 1200], "click": False}
    assert import_phone_zip(tmp_path, _package(session, [take]))["saved"] == 1
    assert load_session(session)["completed"]["C4"] == [1]
    assert task_payload(session)["i"] == [0]
    with pytest.raises(ValueError):
        import_phone_zip(tmp_path, _package(session, [{**take, "tokens": ["ni", "ma"]}]))


def test_a_computer_session_travels_to_the_organizer_and_back(tmp_path: Path) -> None:
    from phonoweave.phone_task import export_lines, export_takes, import_lines
    from phonoweave.supplement_session import save_take

    singer, organizer = tmp_path / "singer", tmp_path / "organizer"
    session = create_session(singer, [("ba", "ma"), ("ni", "hao")], ["C4"], 100)
    save_take(session, "C4", 0, _wav(), 16000, [600, 1200], True)
    package = export_takes(session, tmp_path / "out")
    organizer.mkdir()
    assert import_phone_zip(organizer, package.read_bytes())["saved"] == 1
    copy = organizer / session.name
    assert load_session(copy)["completed"]["C4"] == [0]

    meta = json.loads((copy / "session.json").read_text())
    meta["lines"].append(["shi", "jie"])
    (copy / "session.json").write_text(json.dumps(meta))
    import_lines(singer, export_lines(copy))
    assert load_session(session)["lines"][-1] == ["shi", "jie"]
    with pytest.raises(ValueError):
        import_lines(singer, {"session": session.name, "lines": [["la"]]})


def test_a_second_package_keeps_checked_boundaries_of_unchanged_takes(tmp_path: Path) -> None:
    from phonoweave.phone_task import export_takes
    from phonoweave.review_session import save_boundary
    from phonoweave.supplement_session import save_take

    singer, organizer = tmp_path / "singer", tmp_path / "organizer"
    session = create_session(singer, [("ba", "ma"), ("ni", "hao")], ["C4"], 100)
    save_take(session, "C4", 0, _wav(), 16000, [600, 1200], True)
    organizer.mkdir()
    import_phone_zip(organizer, export_takes(session, tmp_path / "a").read_bytes())
    copy = organizer / session.name
    key = "C4/" + next((copy / "C4").glob("*.wav")).name
    save_boundary(copy, key, 0, 500.0, 600.0)

    save_take(session, "C4", 1, _wav(), 16000, [600, 1200], True)
    assert import_phone_zip(organizer, export_takes(session, tmp_path / "b").read_bytes())["saved"] == 1
    assert key in json.loads((copy / "boundaries_manual.json").read_text())
