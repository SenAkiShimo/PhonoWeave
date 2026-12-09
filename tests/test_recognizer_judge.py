from pathlib import Path

import numpy as np

from phonoweave.recognizer_judge import analyze_recognizer, js_divergence, splice, CvSample
from test_context_split import _build_bank


class BandJudge:
    def posteriors(self, audio, sample_rate):
        frame = int(0.02 * sample_rate)
        edges = np.geomspace(100, sample_rate / 2 - 1, 17)
        rows = []
        for start in range(0, len(audio) - frame + 1, frame):
            power = np.abs(np.fft.rfft(audio[start:start + frame] * np.hanning(frame))) ** 2
            freqs = np.fft.rfftfreq(frame, 1.0 / sample_rate)
            bands = np.array([power[(freqs >= lo) & (freqs < hi)].sum() for lo, hi in zip(edges[:-1], edges[1:])])
            rows.append((bands + 1e-9) / (bands + 1e-9).sum())
        return np.array(rows), 50.0


def test_js_divergence_is_zero_for_identical_distributions() -> None:
    p = np.array([0.2, 0.3, 0.5])
    assert js_divergence(p, p) == 0.0
    assert js_divergence(p, np.array([0.5, 0.3, 0.2])) > 0.0


def test_splice_keeps_target_vowel_and_donor_length() -> None:
    target = CvSample("s", "plain", "x", np.ones(300), 1000, 100)
    donor = CvSample("s", "rounded", "x", np.full(300, 2.0), 1000, 60)
    audio, boundary = splice(target, donor)
    assert len(audio) == 60 + 200 - 5
    assert abs(boundary - 58) <= 1
    assert np.allclose(audio[:50], 1.0)


def test_rounding_substitution_is_flagged_and_identical_contexts_merge(tmp_path: Path) -> None:
    _build_bank(tmp_path)
    result = analyze_recognizer(tmp_path, BandJudge(), bases={"s", "f"}, max_targets=4, donors=2)
    assert result.positive_scale is not None and result.positive_scale > 0
    assert result.bases["s"].pairs[0].verdict == "distinct"
    assert result.bases["f"].pairs[0].verdict == "mergeable"


class SharpnessJudge:
    def represent(self, audio, sample_rate, boundary):
        return float(np.std(np.diff(audio[:boundary])))

    def distance(self, original, substituted):
        return abs(original - substituted)


def test_scalar_judges_use_the_same_substitution_framework(tmp_path: Path) -> None:
    _build_bank(tmp_path)
    result = analyze_recognizer(tmp_path, SharpnessJudge(), bases={"s", "f"}, max_targets=4, donors=2)
    assert result.positive_scale is not None
    assert {pair.verdict for pair in result.bases["f"].pairs} <= {"mergeable", "unclear"}


def test_cosine_distance() -> None:
    from phonoweave.recognizer_judge import cosine_distance

    assert cosine_distance(np.array([1.0, 0.0]), np.array([2.0, 0.0])) == 0.0
    assert abs(cosine_distance(np.array([1.0, 0.0]), np.array([0.0, 1.0])) - 1.0) < 1e-12
