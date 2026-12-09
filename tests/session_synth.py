import json
from pathlib import Path
import wave

import numpy as np

from phonoweave.supplement_session import _stem
from phonoweave.auto_oto import syllable_parts

SR = 22050
VOWELS = {"a": (850, 1300, 2700), "i": (300, 2600, 3200), "u": (350, 750, 2600), "e": (500, 1700, 2600),
          "o": (500, 900, 2700), "v": (300, 1900, 2500)}
NOISE = {"s": (6500, 0.13), "sh": (3500, 0.13), "x": (4500, 0.13), "f": (5000, 0.11), "h": (1500, 0.09),
         "r": (2500, 0.08)}
AFFRICATE = {"z": (6000, 0.03), "c": (6000, 0.09), "zh": (3200, 0.03), "ch": (3200, 0.09),
             "j": (4200, 0.03), "q": (4200, 0.09)}
STOP = {"b": (0.04, 0.0, 800), "d": (0.04, 0.0, 4000), "g": (0.04, 0.0, 2000),
        "p": (0.04, 0.07, 800), "t": (0.04, 0.07, 4000), "k": (0.04, 0.07, 2000)}
NASAL = {"m": (0.08, (250, 1100, 2200)), "n": (0.08, (250, 1700, 2600)), "l": (0.06, (350, 1200, 2900))}

def vowel_quality(final):
    return final[-1] if final[-1] in VOWELS else ("a" if "a" in final else "e")

def harmonic(f0, dur, formants, rng, rounded=False):
    t = np.arange(int(dur * SR)) / SR
    out = np.zeros_like(t)
    shift = 0.9 if rounded else 1.0
    for k in range(1, int(5000 / f0)):
        f = k * f0
        amp = sum(np.exp(-0.5 * ((f - F * shift) / 80) ** 2) for F in formants) + 0.02
        out += amp / k ** 0.5 * np.sin(2 * np.pi * f * t + rng.uniform(0, 6.28))
    return out / (np.abs(out).max() + 1e-9) * 0.4

def noise(center, dur, rng, rounded=False):
    n = int(dur * SR)
    spec = np.fft.rfft(rng.standard_normal(n)); f = np.fft.rfftfreq(n, 1 / SR)
    c = center * (0.8 if rounded else 1.0)
    spec *= np.exp(-0.5 * ((f - c) / (0.3 * c)) ** 2)
    out = np.fft.irfft(spec, n)
    return out / (np.abs(out).max() + 1e-9) * 0.15

def consonant(onset, final, f0, rng):
    rounded = final.startswith("u")
    if onset in NOISE:
        c, d = NOISE[onset]; return noise(c, d, rng, rounded)
    if onset in AFFRICATE:
        c, d = AFFRICATE[onset]
        return np.concatenate([np.zeros(int(0.03 * SR)), noise(c, d, rng, rounded)])
    if onset in STOP:
        closure, asp, burst = STOP[onset]
        return np.concatenate([np.zeros(int(closure * SR)), noise(burst, 0.012, rng, rounded) * 2,
                               noise(burst, asp, rng, rounded) if asp else np.zeros(0)])
    if onset in NASAL:
        duration, formants = NASAL[onset]
        return harmonic(f0, duration, formants, rng, rounded) * 0.35
    return np.zeros(0)

def build(root, lines, layers=(("C4", 262.0), ("G4", 392.0)), bpm=90, lag=0.06, seed=0):
    rng = np.random.default_rng(seed)
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    json.dump({"lines": lines, "layers": [l for l, _ in layers], "bpm": bpm}, open(root / "session.json", "w"))
    beat = 60 / bpm; truth = {}
    for layer, f0 in layers:
        (root / layer).mkdir(exist_ok=True)
        for index, tokens in enumerate(lines):
            first = 0.55 + beat
            beats = [first + i * beat for i in range(len(tokens))]
            total = int((beats[-1] + 2 * beat) * SR)
            audio = 0.0005 * rng.standard_normal(total)
            marks = []
            plan = []
            for k, (tok, b) in enumerate(zip(tokens, beats)):
                onset, final = syllable_parts(tok)
                v = b + lag + rng.uniform(-0.02, 0.02)
                cons = consonant(onset, final, f0, rng) if onset else np.zeros(0)
                plan.append((onset, final, v, cons))
            for k, (onset, final, v, cons) in enumerate(plan):
                start = v - len(cons) / SR
                if k + 1 < len(plan):
                    end = plan[k + 1][2] - len(plan[k + 1][3]) / SR
                else:
                    end = v + 0.8 * beat
                q = vowel_quality(final); rounded = final.startswith("u")
                vow = harmonic(f0, end - v, VOWELS[q], rng, rounded)
                seg = np.concatenate([cons, vow])
                a = int(start * SR); audio[a:a + len(seg)] += seg[: total - a]
                marks.append({"consonant_ms": start * 1000, "vowel_ms": v * 1000})
            stem = _stem(index, tokens)
            pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2")
            with wave.open(str(root / layer / f"{stem}.wav"), "wb") as h:
                h.setnchannels(1); h.setsampwidth(2); h.setframerate(SR); h.writeframes(pcm.tobytes())
            json.dump({"tokens": tokens, "layer": layer, "sample_rate": SR, "bpm": bpm,
                       "beats_ms": [round(b * 1000) for b in beats]}, open(root / layer / f"{stem}.json", "w"))
            truth[f"{layer}/{stem}.wav"] = marks
    json.dump(truth, open(root / "truth.json", "w"))
