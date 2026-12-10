from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np

from .audio import read_wav
from .final_table import standard_final_class
from .mandarin import MandarinObservation, _FINALS, _split_syllable, structure_for
from .oto import OtoEntry


HOP_MS = 5.0
WINDOW_MS = 20.0
FIRST_SEARCH_MS = 200.0
SECOND_SEARCH_MS = 120.0
LEAD_MS = 30.0
VC_LEAD_MS = 150.0
CV_TAIL_GUARD_MS = 20.0
CONFIDENT_RISE = 0.6
LABIAL_O = {"b", "p", "m", "f"}

CONSONANT_MS = {
    "b": (20, 50, 150), "d": (20, 50, 150), "g": (20, 50, 150),
    "p": (40, 100, 220), "t": (40, 100, 220), "k": (40, 100, 220),
    "f": (50, 120, 250), "s": (50, 130, 250), "sh": (50, 130, 250),
    "x": (50, 130, 250), "h": (40, 100, 220), "r": (30, 80, 180),
    "z": (40, 100, 220), "zh": (40, 100, 220), "j": (40, 100, 220),
    "c": (60, 140, 260), "ch": (60, 140, 260), "q": (60, 140, 260),
    "m": (30, 80, 200), "n": (30, 80, 200), "l": (20, 60, 160),
}


@dataclass(frozen=True)
class TokenBoundary:
    index: int
    syllable: str
    onset: str | None
    final: str
    beat_ms: float
    consonant_ms: float
    vowel_ms: float
    end_ms: float
    flags: tuple[str, ...]


@dataclass(frozen=True)
class TakeBoundaries:
    wav: str
    layer: str
    lag_ms: float
    tokens: tuple[TokenBoundary, ...]


def syllable_parts(token: str) -> tuple[str | None, str]:
    token = token.lower().replace("ü", "v")
    if token == "er" or (token in _FINALS and _split_syllable(token) is None):
        return None, token
    parsed = _split_syllable(token)
    if parsed is None:
        raise ValueError(f"not a Mandarin syllable: {token}")
    base, final = parsed
    stub = OtoEntry(Path("."), Path("."), token, 0.0, 0.0, 0.0, 0.0, 0.0, 0)
    structure = structure_for(MandarinObservation(stub, base, final, token))
    if structure.onset in LABIAL_O and structure.final == "o":
        return structure.onset, "uo"
    return structure.onset, structure.final


def _envelopes(
    audio: np.ndarray, sample_rate: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    hop = int(HOP_MS * sample_rate / 1000.0)
    window = int(WINDOW_MS * sample_rate / 1000.0)
    n_fft = 1 << (2 * window - 1).bit_length()
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sample_rate)
    low = (freqs >= 80) & (freqs < 900)
    mid = (freqs >= 1000) & (freqs < 4000)
    taper = np.hanning(window)
    taper_ac = np.fft.irfft(np.abs(np.fft.rfft(taper, n_fft)) ** 2)
    shortest = max(int(sample_rate / 600.0), 1)
    longest = min(int(sample_rate / 80.0), window - 1)
    low_energy, mid_energy, total, periodic = [], [], [], []
    for start in range(0, max(len(audio) - window, 0) + 1, hop):
        spectrum = np.fft.rfft(audio[start:start + window] * taper, n_fft)
        power = np.abs(spectrum) ** 2
        low_energy.append(power[low].sum())
        mid_energy.append(power[mid].sum())
        total.append(power.sum())
        ac = np.fft.irfft(power)
        if ac[0] <= 0:
            periodic.append(0.0)
            continue
        normalized = (ac[shortest:longest] / ac[0]) / (taper_ac[shortest:longest] / taper_ac[0])
        periodic.append(float(np.clip(normalized.max(), 0.0, 1.0)))
    return (
        np.log(np.array(low_energy) + 1e-10),
        np.log(np.array(mid_energy) + 1e-10),
        np.log(np.array(total) + 1e-10),
        np.array(periodic),
    )


def _frame(ms: float) -> int:
    return int(round(ms / HOP_MS))


def _ms(frame: int) -> float:
    return frame * HOP_MS


def _vowel_onset(
    low: np.ndarray,
    mid: np.ndarray,
    periodic: np.ndarray,
    center_ms: float,
    radius_ms: float,
) -> tuple[float, float]:
    first = max(_frame(center_ms - radius_ms), 1)
    last = min(_frame(center_ms + radius_ms), len(low) - 8)
    if last <= first:
        return center_ms, 0.0
    kernel = np.ones(3) / 3

    def rise(values: np.ndarray) -> np.ndarray:
        smooth = np.convolve(values, kernel, mode="same")
        return np.clip(smooth[first + 2:last + 2] - smooth[first - 1:last - 1], 0.0, None)

    after = np.array([periodic[i + 2:i + 7].mean() for i in range(first, last)])
    combined = rise(mid) + 0.5 * rise(low)
    score = combined * after ** 2
    best = int(np.argmax(score))
    return _ms(first + best + 1), float(combined[best] * after[best])


def _vowel_level(low: np.ndarray, start_ms: float, length_ms: float = 150.0) -> float:
    segment = low[_frame(start_ms + 30):_frame(start_ms + 30 + length_ms)]
    return float(np.median(segment)) if len(segment) else float(np.median(low))


def detect_take(
    audio: np.ndarray,
    sample_rate: int,
    tokens: list[str],
    beats_ms: list[float],
    beat_period_ms: float,
    click: bool = True,
) -> tuple[float, list[TokenBoundary]]:
    low, mid, total, periodic = _envelopes(audio, sample_rate)
    parts = [syllable_parts(token) for token in tokens]
    first_radius = FIRST_SEARCH_MS if click else 0.45 * beat_period_ms
    second_radius = SECOND_SEARCH_MS if click else 0.35 * beat_period_ms

    first_pass = [_vowel_onset(low, mid, periodic, beat, first_radius) for beat in beats_ms]
    confident = [onset - beat for (onset, rise), beat in zip(first_pass, beats_ms) if rise >= CONFIDENT_RISE]
    lag = float(np.median(confident)) if confident else 0.0

    vowels: list[tuple[float, float]] = [
        _vowel_onset(low, mid, periodic, beat + lag, second_radius) for beat in beats_ms
    ]
    noise = float(np.percentile(total, 10))
    duration_ms = _ms(len(low))

    boundaries: list[TokenBoundary] = []
    for index, (token, (onset, final), beat) in enumerate(zip(tokens, parts, beats_ms)):
        vowel, rise = vowels[index]
        flags: list[str] = [] if click else ["no_metronome"]
        if rise < CONFIDENT_RISE:
            flags.append("weak_vowel_onset")
        if abs(vowel - (beat + lag)) > 0.8 * second_radius:
            flags.append("vowel_far_from_beat")

        consonant = vowel
        if onset is not None:
            shortest, typical, longest = CONSONANT_MS.get(onset, (30, 80, 200))
            if index == 0:
                floor = noise + 3.0
                frame = _frame(vowel)
                start = max(_frame(vowel - longest), 0)
                above = np.nonzero(total[start:frame] > floor)[0]
                detected = _ms(start + int(above[0])) if len(above) else vowel - typical
            else:
                previous = _vowel_level(low, vowels[index - 1][0])
                frame = _frame(vowel)
                start = max(_frame(vowel - longest - 40), 0)
                sustained = np.nonzero(low[start:frame] >= previous - np.log(2.0))[0]
                detected = _ms(start + int(sustained[-1]) + 1) if len(sustained) else vowel - typical
            length = vowel - detected
            if length < shortest or length > longest:
                flags.append("consonant_length_clamped")
                length = float(np.clip(length, shortest, longest))
            consonant = vowel - length

        if index + 1 < len(tokens):
            end = beats_ms[index + 1] + lag - 0.5 * beat_period_ms
        else:
            level = _vowel_level(low, vowel)
            frame = _frame(vowel + 80)
            after = np.nonzero(low[frame:] < level - np.log(8.0))[0]
            end = _ms(frame + int(after[0])) if len(after) else min(vowel + beat_period_ms, duration_ms)
        boundaries.append(
            TokenBoundary(index, token, onset, final, float(beat), float(consonant), float(vowel), float(end), tuple(flags))
        )

    for index in range(len(boundaries) - 1):
        nxt = boundaries[index + 1]
        current = boundaries[index]
        boundaries[index] = TokenBoundary(**{**asdict(current), "end_ms": min(current.end_ms, nxt.consonant_ms)})
    return lag, boundaries


def _apply_overrides(boundaries: list[TokenBoundary], overrides: dict) -> list[TokenBoundary]:
    output = []
    for item in boundaries:
        change = overrides.get(str(item.index))
        if change:
            item = TokenBoundary(
                **{
                    **asdict(item),
                    "consonant_ms": float(change.get("consonant_ms", item.consonant_ms)),
                    "vowel_ms": float(change.get("vowel_ms", item.vowel_ms)),
                    "flags": ("manual",),
                }
            )
        output.append(item)
    for index in range(len(output) - 1):
        current, nxt = output[index], output[index + 1]
        output[index] = TokenBoundary(**{**asdict(current), "end_ms": min(current.end_ms, nxt.consonant_ms)})
    return output


def _fmt(value: float) -> str:
    return f"{value:.1f}"


def oto_lines(wav: str, boundaries: list[TokenBoundary]) -> list[str]:
    lines = []

    def entry(alias: str, offset: float, consonant: float, end: float, preutter: float, overlap: float) -> None:
        offset = max(offset, 0.0)
        lines.append(
            f"{wav}={alias},{_fmt(offset)},{_fmt(consonant)},{_fmt(-(end - offset))},"
            f"{_fmt(preutter)},{_fmt(overlap)}"
        )

    for item in boundaries:
        offset = max(item.consonant_ms - (LEAD_MS if item.index == 0 else 10.0), 0.0)
        preutter = item.vowel_ms - offset
        end = max(item.end_ms - CV_TAIL_GUARD_MS, item.vowel_ms + 50.0)
        if item.index == 0:
            entry(f"- {item.syllable}", offset, preutter + 40.0, end, preutter, 0.0)
        entry(item.syllable, offset, preutter + 40.0, end, preutter, min(30.0, preutter / 3))

    for item, nxt in zip(boundaries, boundaries[1:]):
        if nxt.onset is None:
            continue
        tail = standard_final_class(item.onset or "", item.final)
        offset = max(nxt.consonant_ms - VC_LEAD_MS, item.vowel_ms + 50.0)
        preutter = nxt.consonant_ms - offset
        entry(f"{tail} {nxt.onset}", offset, preutter + 30.0, nxt.vowel_ms, preutter, 30.0)

    last = boundaries[-1]
    tail = standard_final_class(last.onset or "", last.final)
    offset = max(last.end_ms - VC_LEAD_MS, last.vowel_ms + 50.0)
    entry(f"{tail} R", offset, last.end_ms - offset + 20.0, last.end_ms + 100.0, last.end_ms - offset, 30.0)
    return lines


def take_stem(index: int, tokens: list[str]) -> str:
    from .supplement_session import _stem

    return _stem(index, tokens)


def build_session_oto(session: Path) -> dict:
    session = session.expanduser().resolve()
    meta = json.loads((session / "session.json").read_text(encoding="utf-8"))
    beat_period = 60000.0 / meta["bpm"]
    overrides_path = session / "boundaries_manual.json"
    overrides = json.loads(overrides_path.read_text(encoding="utf-8")) if overrides_path.exists() else {}

    report: dict = {"layers": {}, "flagged": 0, "tokens": 0}
    for layer in meta["layers"]:
        lines: list[str] = []
        takes: list[dict] = []
        for index, tokens in enumerate(meta["lines"]):
            stem = take_stem(index, tokens)
            wav = session / layer / f"{stem}.wav"
            info = wav.with_suffix(".json")
            if not wav.is_file() or not info.is_file():
                continue
            take = json.loads(info.read_text(encoding="utf-8"))
            audio, sample_rate = read_wav(wav)
            lag, boundaries = detect_take(
                audio, sample_rate, list(tokens), take["beats_ms"], beat_period, take.get("click", True)
            )
            boundaries = _apply_overrides(boundaries, overrides.get(f"{layer}/{wav.name}", {}))
            lines.extend(oto_lines(wav.name, boundaries))
            takes.append(asdict(TakeBoundaries(wav.name, layer, lag, tuple(boundaries))))
            report["tokens"] += len(boundaries)
            report["flagged"] += sum(1 for item in boundaries if item.flags and item.flags != ("manual",))
        (session / layer / "oto.ini").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        report["layers"][layer] = takes
    (session / "boundaries_auto.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report
