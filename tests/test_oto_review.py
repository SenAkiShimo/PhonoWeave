import json
from pathlib import Path

import pytest

from phonoweave.oto_review import format_line, kind_of, oto_items, parse_line, save_entry


def _bank(tmp_path: Path) -> Path:
    (tmp_path / "session.json").write_text(json.dumps({"layers": ["C4"], "lines": [], "bpm": 100}))
    folder = tmp_path / "voicebank"
    (folder / "C4").mkdir(parents=True)
    (folder / "presamp.ini").write_text("[VOWEL]\na=a=ba\n[CONSONANT]\nb=ba\n")
    (folder / "C4" / "oto.ini").write_text(
        "x.wav=ba,100.0,90.0,-300.0,50.0,16.7\nx.wav=- ba,90.0,100.0,-310.0,60.0,0.0\nx.wav=a b,300.0,180.0,-220.0,150.0,30.0\n"
    )
    return tmp_path


def test_kinds_and_round_trip() -> None:
    assert [kind_of(a) for a in ("ba", "- ba", "a b", "a R")] == ["cv", "start", "vc", "end"]
    line = "x.wav=a b,300.0,180.0,-220.0,150.0,30.0"
    assert format_line(parse_line(line)) == line


def test_items_report_missing_entries_and_saving_marks_checked(tmp_path: Path) -> None:
    session = _bank(tmp_path)
    data = oto_items(session)
    assert data["missing"] == ["C4: a R"]
    saved = save_entry(session, {"layer": "C4", "alias": "ba", "offset": 110.0})
    assert saved["edited"] and saved["checked"]
    again = {item["alias"]: item for item in oto_items(session)["items"]}
    assert again["ba"]["offset"] == 110.0 and again["ba"]["checked"]
    assert not again["a b"]["checked"]
    with pytest.raises(ValueError):
        save_entry(session, {"layer": "../x", "alias": "ba"})
