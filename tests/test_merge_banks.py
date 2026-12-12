from pathlib import Path

from phonoweave.personal_bank import merge_banks


def _bank(root: Path, layer: str, tails: str) -> Path:
    folder = root / layer / "voicebank"
    (folder / layer).mkdir(parents=True)
    (folder / "presamp.ini").write_text(f"[VOWEL]\n{tails}\n[CONSONANT]\nn=na,nan=1\n")
    (folder / layer / "x.wav").write_bytes(b"RIFF")
    (folder / layer / "oto.ini").write_text("x.wav=na,10.0,50.0,-200.0,40.0,10.0\nx.wav=a n,5.0,30.0,-80.0,20.0,10.0\n")
    return root / layer


def test_banks_keep_their_own_scheme_per_pitch(tmp_path: Path) -> None:
    low = _bank(tmp_path, "C4", "a=a=na\nan=an=nan")
    high = _bank(tmp_path, "C#5", "a=a=na,nan")
    out = tmp_path / "merged"
    result = merge_banks(out, [low, high])
    assert result["entries"] == {"C4": 2, "C#5": 2}
    assert "=na_C#5," in (out / "C#5" / "oto.ini").read_text()
    assert "nan" in (out / "presamp_C4.ini").read_text().split("an=an=")[1]
    assert (out / "presamp_C#5.ini").read_text().count("a=a=na,nan") == 1
    yaml = (out / "character.yaml").read_text()
    assert "suffix: '_C4'" in yaml and "suffix: '_C#5'" in yaml and "ChineseCVVCSwitchPhonemizer" in yaml
    assert (out / "C4" / "x.wav").is_file()


def test_pictures_and_name_are_written(tmp_path: Path) -> None:
    low = _bank(tmp_path, "C4", "a=a=na")
    head = tmp_path / "head.PNG"
    head.write_bytes(b"png")
    out = tmp_path / "merged"
    merge_banks(out, [low], name="离散集", image=head)
    yaml = (out / "character.yaml").read_text(encoding="utf-8")
    assert "name: 离散集" in yaml and "image: image.png" in yaml
    assert (out / "image.png").is_file()


def test_a_missing_picture_stops_before_writing(tmp_path: Path) -> None:
    import pytest

    low = _bank(tmp_path, "C4", "a=a=na")
    out = tmp_path / "merged"
    with pytest.raises(ValueError):
        merge_banks(out, [low], image=tmp_path / "nope.png")
    assert not out.exists()


def test_switch_note_sets_the_ranges() -> None:
    from phonoweave.personal_bank import _subbanks

    text = _subbanks(["C#5", "C4"], ["D5"])
    assert "C1-C#5" in text and "D5-B7" in text


def test_every_pitch_is_also_a_voice_color() -> None:
    from phonoweave.personal_bank import _subbanks

    text = _subbanks(["C4", "C#5"], ["D5"])
    assert "- color: 'C#5'\n  prefix: ''\n  suffix: '_C#5'\n  tone_ranges:\n  - C1-B7" in text
    assert text.count("- color: ''") == 2
