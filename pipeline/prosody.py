"""Prosody shaping ("option 3"): make a Malayalam TTS line follow the *performance* of the original Japanese line.

Words differ between the languages, so the exact melody cannot be copied. What does transfer, measured
relative to the character's usual voice so voice-actor and TTS-voice differences cancel out:

  level    how much higher/lower than usual the actor speaks this line (shouts go up)      -> semitone shift
  range    how much the pitch swings (flat and tired vs. wild and excited)                 -> pitch-range scale
  contour  the coarse melody over the line (rising question, falling statement, peak)      -> blended in, softly
  stress   where the line is loud vs. soft (5 segments)                                    -> gentle gain envelope

Pitch is edited with Praat's PSOLA resynthesis (keeps the voice natural for moderate changes).
"""
import numpy as np
import parselmouth
from parselmouth.praat import call

BINS = 5


def _st(f):
    return 12 * np.log2(np.maximum(f, 1e-3) / 100.0)


def measure(y, sr, floor=75, ceiling=800):
    """Pitch level/range/contour and loudness envelope of a voice clip (mono float array)."""
    snd = parselmouth.Sound(np.asarray(y, dtype=np.float64), sampling_frequency=sr)
    pitch = snd.to_pitch_ac(time_step=0.01, pitch_floor=floor, pitch_ceiling=ceiling)
    f = pitch.selected_array["frequency"]
    t = pitch.xs()
    voiced = f > 0
    out = {"dur": len(y) / sr}
    if voiced.sum() < 5:
        return out
    st = _st(f[voiced])
    tv = t[voiced] / out["dur"]
    out["med"] = float(np.median(st))
    out["range"] = float(np.percentile(st, 90) - np.percentile(st, 10))
    contour = []
    for b in range(BINS):
        m = (tv >= b / BINS) & (tv < (b + 1) / BINS)
        contour.append(float(np.median(st[m])) - out["med"] if m.sum() >= 2 else np.nan)
    c = np.array(contour)
    if np.isnan(c).all():
        c[:] = 0
    else:   # fill gaps from neighbours
        idx = np.arange(BINS)
        good = ~np.isnan(c)
        c = np.interp(idx, idx[good], c[good])
    out["contour"] = c.tolist()
    # loudness envelope (dB relative to the line's mean) over the same 5 segments
    hop = max(1, len(y) // BINS)
    env = [20 * np.log10(np.sqrt(np.mean(np.square(y[b * hop:(b + 1) * hop])) + 1e-9)) for b in range(BINS)]
    env = np.array(env)
    out["env"] = (env - env.max()).tolist()
    return out


def shape(y, sr, orig, char_med, char_range, strength=1.0):
    """Return (shaped audio, info). orig = measure() of the Japanese line; char_med / char_range = the character's
    usual pitch (semitones re 100 Hz) and swing in the original, so only *this line's* deviation is transferred."""
    tts = measure(y, sr, floor=70, ceiling=700)
    if "med" not in orig or "med" not in tts:
        return y, {"skipped": "no pitch"}
    # 1. level: this line vs the character's usual pitch (shouting is typically +3..+8 st)
    shift = float(np.clip(0.6 * (orig["med"] - char_med) * strength, -3.0, 6.0))
    # 2. range: swing more (or less) than the Malayalam voice normally does, as much as the actor did vs. usual
    k = float(np.clip(1 + (orig["range"] / max(char_range, 1.0) - 1) * strength, 0.85, 1.8))
    # 3. contour: blend in the original's coarse melody (it has different words, so only softly)
    oc = np.array(orig["contour"])
    alpha = 0.45 * strength

    snd = parselmouth.Sound(np.asarray(y, dtype=np.float64), sampling_frequency=sr)
    manip = call(snd, "To Manipulation", 0.01, 70, 700)
    tier = call(manip, "Extract pitch tier")
    n = int(call(tier, "Get number of points"))
    pts = [(call(tier, "Get time from index", i), call(tier, "Get value at index", i)) for i in range(1, n + 1)]
    if not pts:
        return y, {"skipped": "no pitch points"}
    dur = len(y) / sr
    xs = (np.arange(BINS) + 0.5) / BINS
    call(tier, "Remove points between", 0, dur)
    for t, f in pts:
        s = _st(f)
        dev = s - tts["med"]
        c = float(np.interp(t / dur, xs, oc)) - float(np.interp(t / dur, xs, tts["contour"]))
        new = tts["med"] + shift + k * dev + alpha * c
        new = float(np.clip(new, s - 8, s + 9))
        call(tier, "Add point", t, 100 * 2 ** (new / 12))
    call([tier, manip], "Replace pitch tier")
    out = call(manip, "Get resynthesis (overlap-add)").values[0].astype(np.float32)
    out = out[: len(y)] if len(out) >= len(y) else np.pad(out, (0, len(y) - len(out)))

    # 4. stress: gentle loudness envelope from the original (max ±5 dB, smoothed)
    env_o = np.array(orig.get("env", [0.0] * BINS))
    env_t = np.array(measure(out, sr).get("env", [0.0] * BINS))
    gain_db = np.clip(0.6 * (env_o - env_t) * strength, -5, 5)
    curve = np.interp(np.linspace(0, 1, len(out)), xs, gain_db)
    out = out * (10 ** (curve / 20)).astype(np.float32)
    return out, {"shift_st": round(shift, 1), "range_x": round(k, 2), "orig_range": round(orig["range"], 1),
                 "tts_range": round(tts["range"], 1)}
