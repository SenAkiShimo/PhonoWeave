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


def test_list_sessions_reports_progress(tmp_path: Path) -> None:
    from phonoweave.review_session import list_sessions
    from phonoweave.supplement_session import create_session

    first = create_session(tmp_path, [("sa", "su")], ["C4"], 100)
    sessions = list_sessions(tmp_path)
    assert [item["directory"] for item in sessions] == [str(first)]
    assert sessions[0]["recorded"] == 0 and sessions[0]["total"] == 1
    assert list_sessions(tmp_path / "missing") == []


def test_round_waits_for_boundary_review(tmp_path: Path) -> None:
    from phonoweave.review_session import run_round

    build(tmp_path, [["sa", "mu", "nu", "ka", "lu", "pa", "ti", "shi"]], layers=(("C4", 262.0),))
    meta = json.loads((tmp_path / "session.json").read_text())
    meta.setdefault("layers", ["C4"])
    (tmp_path / "session.json").write_text(json.dumps(meta))
    if not review_items(tmp_path)["items"]:
        return
    assert run_round(tmp_path)["status"] == "needs_review"


def test_a_manual_shift_moves_the_rest_of_the_take(tmp_path: Path) -> None:
    from phonoweave.review_session import take_review

    build(tmp_path, [["sa", "ba", "ma", "ta", "ka", "la", "pa", "shi"]], layers=(("C4", 262.0),))
    key = "C4/" + next((tmp_path / "C4").glob("*.wav")).name
    before = take_review(tmp_path, key)
    save_boundary(tmp_path, key, 0, before[1]["consonant_ms"], before[1]["vowel_ms"])
    after = take_review(tmp_path, key)
    assert after[0]["flags"] == ["manual"]
    assert all(abs(a["vowel_ms"] - b["vowel_ms"]) < 25 for a, b in zip(after[1:-1], before[2:]))


def test_detection_survives_a_large_beat_offset(tmp_path: Path) -> None:
    lines = [["ning", "kan", "la", "zan", "peng", "dian", "guai", "shun"]]
    build(tmp_path, lines, layers=(("C4", 262.0),), lag=0.6)
    truth = json.loads((tmp_path / "truth.json").read_text())
    key = "C4/" + next((tmp_path / "C4").glob("*.wav")).name
    from phonoweave.review_session import take_review

    tokens = take_review(tmp_path, key)
    assert all(abs(t["vowel_ms"] - m["vowel_ms"]) < 25 for t, m in zip(tokens, truth[key]))


def test_saved_boundaries_come_back_after_reloading(tmp_path: Path) -> None:
    from phonoweave.review_session import take_review

    build(tmp_path, [["sa", "ba", "ma", "ta", "ka", "la", "pa", "shi"]], layers=(("C4", 262.0),))
    key = "C4/" + next((tmp_path / "C4").glob("*.wav")).name
    first = take_review(tmp_path, key)[3]
    save_boundary(tmp_path, key, 3, first["consonant_ms"] - 7, first["vowel_ms"] + 13)
    items = [x for x in review_items(tmp_path, show_all=True)["items"] if x["key"] == key and x["index"] == 3]
    assert items[0]["vowel_ms"] == round(first["vowel_ms"] + 13, 1)
    assert items[0]["flags"] == ["manual"]


def test_consonant_aliases_follow_the_split() -> None:
    from phonoweave.personal_bank import consonant_aliases

    units = {
        "la": {"onset": "l", "connection": "l_i_series_other"},
        "lu": {"onset": "l", "connection": "l_u_series"},
        "ba": {"onset": "b", "connection": "b"},
        "ya": {"onset": None, "connection": "0"},
    }
    assert consonant_aliases(units) == {"l_i_series_other": "l", "l_u_series": "lw", "b": "b"}
