from pathlib import Path
import wave

import numpy as np

from phonoweave.context_split import analyze_context_splits, context_label

SR = 22050
FINALS = {
    "s": {
        "plain": ("a", "ai", "an", "ang", "e", "en", "eng", "ao"),
        "rounded": ("u", "uo", "ui", "uan", "un", "ua", "uai", "uang"),
    },
    "f": {
        "other": ("a", "ai", "an", "ang", "ei", "en", "eng", "ou"),
        "u_series": ("u", "ua", "uo", "ui", "uan", "un", "uai", "uang"),
    },
}
CENTERS = {("s", "plain"): 7000.0, ("s", "rounded"): 4800.0, ("f", "other"): 3000.0, ("f", "u_series"): 3000.0}


def _noise(center: float, rng) -> np.ndarray:
    n = int(0.09 * SR)
    spectrum = np.fft.rfft(rng.standard_normal(n))
    freqs = np.fft.rfftfreq(n, 1.0 / SR)
    center *= 1 + 0.04 * rng.standard_normal()
    spectrum *= np.exp(-0.5 * ((freqs - center) / (0.25 * center)) ** 2)
    out = np.fft.irfft(spectrum, n)
    return out / (np.max(np.abs(out)) + 1e-9) * 0.3


def _vowel(f0: float) -> np.ndarray:
    t = np.arange(int(0.2 * SR)) / SR
    return 0.3 * np.sin(2 * np.pi * f0 * t) * np.hanning(len(t))


def _write(path: Path, samples: np.ndarray) -> None:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(SR)
        handle.writeframes((samples * 32767).astype("<i2").tobytes())


def _build_bank(root: Path, seed: int = 200) -> None:
    rng = np.random.default_rng(seed)
    for folder, f0 in (("low", 180.0), ("mid", 240.0), ("high", 300.0)):
        directory = root / folder
        directory.mkdir(parents=True)
        lines = []
        for base, contexts in FINALS.items():
            for context, finals in contexts.items():
                for final in finals:
                    syllable = base + final
                    audio = np.concatenate([_noise(CENTERS[(base, context)], rng), _vowel(f0)])
                    _write(directory / f"{syllable}.wav", audio)
                    lines.append(f"{syllable}.wav={syllable},0,90,-290,90,20")
        (directory / "oto.ini").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_context_label_uses_families_outside_sibilants() -> None:
    assert context_label("s", "u") == "rounded"
    assert context_label("b", "ian") == "i_series"
    assert context_label("f", "ou") == "other"
    assert context_label("x", "a") is None


def test_rounding_split_and_identical_contexts_merge(tmp_path: Path) -> None:
    _build_bank(tmp_path)
    result = analyze_context_splits(tmp_path)
    assert result.calibration.usable

    s = result.bases["s"]
    assert sorted(s.clusters) == [("plain",), ("rounded",)]
    assert s.pairs[0].verdict == "distinct"

    f = result.bases["f"]
    assert f.clusters == (("other", "u_series"),)
    assert f.pairs[0].verdict == "mergeable"


def test_short_stop_bursts_are_analyzed() -> None:
    from phonoweave.vowel_tail import mel_cepstrum

    burst = np.random.default_rng(0).standard_normal(int(0.015 * SR))
    assert mel_cepstrum(burst, SR).shape == (13,)
