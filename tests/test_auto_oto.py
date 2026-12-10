import json
from pathlib import Path

from phonoweave.auto_oto import build_session_oto, syllable_parts
from phonoweave.bank_audit import classify
from session_synth import build

LINES = [["sa", "su", "ba", "bi", "ma", "ta", "ti", "shi"]]


def test_syllable_parts() -> None:
    assert syllable_parts("shu") == ("sh", "u")
    assert syllable_parts("ju") == ("j", "v")
    assert syllable_parts("yan") == (None, "ian")
    assert syllable_parts("ai") == (None, "ai")
    assert syllable_parts("er") == (None, "er")


def test_boundaries_follow_the_recording_and_unflagged_ones_are_close(tmp_path: Path) -> None:
    build(tmp_path, LINES, layers=(("C4", 262.0),), lag=0.06)
    report = build_session_oto(tmp_path)
    truth = json.loads((tmp_path / "truth.json").read_text())
    take = report["layers"]["C4"][0]
    assert 40 <= take["lag_ms"] <= 80
    for token, mark in zip(take["tokens"], truth[f"C4/{take['wav']}"]):
        if token["flags"]:
            continue
        assert abs(token["vowel_ms"] - mark["vowel_ms"]) < 25
        assert abs(token["consonant_ms"] - mark["consonant_ms"]) < 30


def test_oto_has_start_cv_vc_and_end_entries(tmp_path: Path) -> None:
    build(tmp_path, LINES, layers=(("C4", 262.0),))
    build_session_oto(tmp_path)
    aliases = [line.split("=", 1)[1].split(",")[0] for line in (tmp_path / "C4" / "oto.ini").read_text().splitlines()]
    kinds = {classify(alias)[0] for alias in aliases}
    assert {"initial", "cv", "vc", "end"} <= kinds
    assert "- sa" in aliases and "a s" in aliases and "u b" in aliases and "ir R" in aliases


def test_manual_boundaries_override_detection(tmp_path: Path) -> None:
    build(tmp_path, LINES, layers=(("C4", 262.0),))
    first = build_session_oto(tmp_path)["layers"]["C4"][0]
    wav = first["wav"]
    (tmp_path / "boundaries_manual.json").write_text(
        json.dumps({f"C4/{wav}": {"2": {"consonant_ms": 1234.0, "vowel_ms": 1290.0}}})
    )
    token = build_session_oto(tmp_path)["layers"]["C4"][0]["tokens"][2]
    assert token["consonant_ms"] == 1234.0 and token["vowel_ms"] == 1290.0
    assert token["flags"] == ["manual"] or token["flags"] == ("manual",)


def test_labial_o_is_uo() -> None:
    assert syllable_parts("bo") == ("b", "uo")
    assert syllable_parts("fo") == ("f", "uo")
    assert syllable_parts("lo") == ("l", "o")


def test_probe_skips_lo() -> None:
    from phonoweave.probe import probe_lines

    assert all("lo" not in line for line in probe_lines())
