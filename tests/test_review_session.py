import json
from pathlib import Path

import pytest

from phonoweave.review_session import review_items, save_boundary, wav_for
from session_synth import build


def test_review_lists_flagged_tokens_and_manual_saves_clear_them(tmp_path: Path) -> None:
    build(tmp_path, [["sa", "mu", "nu", "ka", "lu", "pa", "ti", "shi"]], layers=(("C4", 262.0),))
    first = review_items(tmp_path)
    assert first["tokens"] == 8
    assert first["items"]
    item = first["items"][0]
    save_boundary(tmp_path, item["key"], item["index"], item["consonant_ms"] - 5, item["vowel_ms"])
    saved = json.loads((tmp_path / "boundaries_manual.json").read_text())
    assert saved[item["key"]][str(item["index"])]["consonant_ms"] == round(item["consonant_ms"] - 5, 1)
    assert len(review_items(tmp_path)["items"]) == len(first["items"]) - 1


def test_review_rejects_paths_outside_the_session(tmp_path: Path) -> None:
    build(tmp_path, [["sa", "su"]], layers=(("C4", 262.0),))
    with pytest.raises(ValueError):
        wav_for(tmp_path, "C4", "../session.json")
    with pytest.raises(ValueError):
        save_boundary(tmp_path, "C4/../../x.wav", 0, 1.0, 2.0)
    wav = next((tmp_path / "C4").glob("*.wav")).name
    with pytest.raises(ValueError):
        save_boundary(tmp_path, f"C4/{wav}", 0, 300.0, 200.0)


def test_takes_without_metronome_list_every_syllable(tmp_path: Path) -> None:
    build(tmp_path, [["sa", "su", "ba", "bi", "ma", "ta", "ti", "shi"]], layers=(("C4", 262.0),))
    info = next((tmp_path / "C4").glob("*.json"))
    take = json.loads(info.read_text())
    take["click"] = False
    info.write_text(json.dumps(take))
    items = review_items(tmp_path)["items"]
    assert len(items) == 8
    assert all("no_metronome" in item["flags"] for item in items)


def test_show_all_lists_unflagged_syllables(tmp_path: Path) -> None:
    build(tmp_path, [["sa", "su", "ba", "bi", "ma", "ta", "ti", "shi"]], layers=(("C4", 262.0),))
    assert len(review_items(tmp_path, show_all=True)["items"]) == 8
