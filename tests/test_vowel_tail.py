from pathlib import Path
import wave

import numpy as np

from phonoweave.vowel_tail import analyze_vowel_tails, tail_final

SR = 16000
END_STATES = {
    "a": (850, 1300, 2700),
    "ia": (850, 1300, 2700),
    "ua": (850, 1300, 2700),
    "i": (300, 2600, 3200),
    "ai": (550, 1900, 2600),
}
ONSETS = {
    "a": ("b", "d", "g", "m", "t", "k", "p", "f", "n", "l"),
    "ia": ("j", "q", "x", "l", "d", "n", "b", "p", "m", "t"),
    "ua": ("g", "k", "h", "zh", "ch", "sh", "d", "t", "n", "l"),
    "i": ("b", "p", "m", "d", "t", "n", "l", "j", "q", "x"),
    "ai": ("b", "p", "m", "d", "t", "g", "k", "h", "n", "l"),
}


def _resonate(x: np.ndarray, freq: float, bw: float) -> np.ndarray:
    r = np.exp(-np.pi * bw / SR)
    c = 2 * r * np.cos(2 * np.pi * freq / SR)
    y = np.zeros_like(x)
    y1 = y2 = 0.0
    for n, value in enumerate(x):
        yn = (1 - c + r * r) * value + c * y1 - r * r * y2
        y[n] = yn
        y2, y1 = y1, yn
    return y


def _vowel(formants, f0: float, rng) -> np.ndarray:
    n = int(0.35 * SR)
    phase = np.cumsum(np.full(n, f0 / SR) * (1 + 0.003 * rng.standard_normal(n)))
    source = np.diff(np.floor(phase), prepend=0.0)
    for k in range(1, n):
        source[k] += 0.95 * source[k - 1]
    out = source + 0.001 * rng.standard_normal(n)
    for freq, bw in zip(formants, (90, 110, 160)):
        out = _resonate(out, freq * (1 + 0.02 * rng.standard_normal()), bw)
    return out / (np.max(np.abs(out)) + 1e-9) * 0.5


def _write(path: Path, samples: np.ndarray) -> None:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SR)
        handle.writeframes((samples * 32767).astype("<i2").tobytes())


def _build_bank(root: Path, seed: int = 3) -> None:
    rng = np.random.default_rng(seed)
    for folder, f0 in (("low", 180.0), ("mid", 240.0), ("high", 300.0)):
        directory = root / folder
        directory.mkdir(parents=True)
        lines = []
        for final, onsets in ONSETS.items():
            for onset in onsets:
                syllable = onset + final
                name = f"{syllable}.wav"
                _write(directory / name, _vowel(END_STATES[final], f0, rng))
                lines.append(f"{name}={syllable},0,40,-340,30,10")
        (directory / "oto.ini").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_tail_final_distinguishes_apical_vowels() -> None:
    assert tail_final("z", "i") == "i_dental"
    assert tail_final("sh", "i") == "i_retroflex"
    assert tail_final("b", "i") == "i"
    assert tail_final(None, "ü") == "v"


def test_same_end_state_merges_and_different_end_state_splits(tmp_path: Path) -> None:
    _build_bank(tmp_path)
    result = analyze_vowel_tails(tmp_path)
    groups = {group.group: group for group in result.groups}

    a_units = [unit.finals for unit in groups["a"].units]
    assert a_units == [("a", "ia", "ua")]

    i_units = sorted(unit.finals for unit in groups["i"].units)
    assert i_units == [("ai",), ("i",)]
    pair = groups["i"].pairs[0]
    assert pair.verdict == "distinct"
    assert pair.strata == 3


TARGETS = {"a": (850, 1300, 2700), "e": (500, 1700, 2600), "i": (300, 2600, 3200), "u": (350, 750, 2600), "o": (500, 900, 2700)}
DIPHTHONGS = {
    "i": ("i", "i"),
    "ai": ("a", "i"),
    "ei": ("e", "i"),
    "u": ("u", "u"),
    "ao": ("a", "o"),
}
DIPHTHONG_ONSETS = ("b", "p", "m", "d", "t", "n", "l", "g")


def _resonate_track(x: np.ndarray, freqs: np.ndarray, bw: float) -> np.ndarray:
    r = np.exp(-np.pi * bw / SR)
    y = np.zeros_like(x)
    y1 = y2 = 0.0
    for n, value in enumerate(x):
        c = 2 * r * np.cos(2 * np.pi * freqs[n] / SR)
        yn = (1 - c + r * r) * value + c * y1 - r * r * y2
        y[n] = yn
        y2, y1 = y1, yn
    return y


def _diphthong(nucleus, end, f0: float, rng) -> np.ndarray:
    n = int(0.4 * SR)
    t = np.arange(n) / SR
    progress = np.clip((t - 0.22) / 0.08, 0.0, 1.0)
    phase = np.cumsum(np.full(n, f0 / SR) * (1 + 0.003 * rng.standard_normal(n)))
    source = np.diff(np.floor(phase), prepend=0.0)
    for k in range(1, n):
        source[k] += 0.95 * source[k - 1]
    out = source + 0.001 * rng.standard_normal(n)
    for k, bw in zip(range(3), (90, 110, 160)):
        start, stop = TARGETS[nucleus][k], TARGETS[end][k]
        track = (start + (stop - start) * progress) * (1 + 0.02 * rng.standard_normal())
        out = _resonate_track(out, track, bw)
    return out / (np.max(np.abs(out)) + 1e-9) * 0.5


def _build_diphthong_bank(root: Path, seed: int = 300) -> None:
    rng = np.random.default_rng(seed)
    for folder, f0 in (("low", 180.0), ("mid", 240.0), ("high", 300.0)):
        directory = root / folder
        directory.mkdir(parents=True)
        lines = []
        for final, (nucleus, end) in DIPHTHONGS.items():
            for onset in DIPHTHONG_ONSETS:
                syllable = onset + final
                _write(directory / f"{syllable}.wav", _diphthong(nucleus, end, f0, rng))
                lines.append(f"{syllable}.wav={syllable},0,40,-390,30,10")
        (directory / "oto.ini").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_tail_reflects_end_state_not_nucleus(tmp_path: Path) -> None:
    _build_diphthong_bank(tmp_path)
    groups = {group.group: group for group in analyze_vowel_tails(tmp_path).groups}

    assert [unit.finals for unit in groups["i"].units] == [("i", "ai", "ei")]
    assert sorted(unit.finals for unit in groups["u"].units) == [("ao",), ("u",)]


VC_CONSONANTS = ("b", "p", "d", "t", "g", "k", "m", "n", "l", "h", "s", "sh")


def _build_vc_bank(root: Path, seed: int = 400) -> None:
    rng = np.random.default_rng(seed)
    for folder, f0 in (("low", 180.0), ("mid", 240.0), ("high", 300.0)):
        directory = root / folder
        directory.mkdir(parents=True)
        lines = []
        for label, (nucleus, end) in DIPHTHONGS.items():
            for consonant in VC_CONSONANTS:
                vowel = _diphthong(nucleus, end, f0, rng)[: int(0.36 * SR)]
                closure = 0.002 * rng.standard_normal(int(0.08 * SR))
                name = f"{label}_{consonant}.wav"
                _write(directory / name, np.concatenate([vowel, closure]))
                lines.append(f"{name}={label} {consonant},100,300,-420,260,30")
        (directory / "oto.ini").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_tail_group_reads_voicebank_labels() -> None:
    from phonoweave.vowel_tail import tail_group

    assert tail_group("en0") == "n"
    assert tail_group("ir") == "i_retroflex"
    assert tail_group("i0") == "i_dental"
    assert tail_group("uo") == "o"
    assert tail_group("iao") == "u"


def test_vc_entries_are_preferred_and_compared_at_the_consonant(tmp_path: Path) -> None:
    _build_vc_bank(tmp_path)
    result = analyze_vowel_tails(tmp_path)
    assert result.source == "vc"
    groups = {group.group: group for group in result.groups}
    assert [unit.finals for unit in groups["i"].units] == [("i", "ai", "ei")]
    assert sorted(unit.finals for unit in groups["u"].units) == [("ao",), ("u",)]
