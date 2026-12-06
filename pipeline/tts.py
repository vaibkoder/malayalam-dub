"""Stage: speak every translated line with the character's Malayalam voice (runs in envs/tts).

  ./dub voice EP [--only 12,13,40] [--range 2:00-5:00]

Uses the cast in shows/SHOW/show.json:
  "Meenu": {"voice": "Kili", "pitch": 2, "pace": 1.05, "color": "#8be36b", "about": "...", "speech": "..."}
Lines whose voice is unnamed (SPK_xx / Extra) get a spare voice matched to the original pitch.
If a line is longer than its time slot it is re-spoken faster (up to 1.2x); `finish` does the rest.
"""
import argparse
import os
import hashlib
import re
import time

import numpy as np
import soundfile as sf

from .common import (MAX_TTS_SPEED, VOICES, ep_dir, in_ranges, line_windows, load_json, load_show,
                     parse_ranges, save_json)

SR = 24000


def trim(a, thr_db=-42, pad=0.03):
    if len(a) == 0:
        return a
    frame = 240
    n = len(a) // frame
    if n == 0:
        return a
    rms = np.sqrt((a[: n * frame].reshape(n, frame) ** 2).mean(1) + 1e-12)
    db = 20 * np.log10(rms)
    on = np.where(db > max(thr_db, db.max() - 40))[0]
    if len(on) == 0:
        return a
    s = max(0, on[0] * frame - int(pad * SR))
    e = min(len(a), (on[-1] + 1) * frame + int(pad * SR))
    return a[s:e]


def spare_voices(show, lines, ep):
    """Pick consistent voices for unnamed voices / extras, avoiding the main cast's voices."""
    used = {c.get("voice") for c in show["characters"].values() if c.get("voice")}
    assigned = dict(ep.get("extra_voices", {}))
    groups = {}
    for l in lines:
        sp = l.get("speaker") or "unknown"
        if sp.startswith("SPK_") or sp in ("Extra", "unknown") or not show["characters"].get(sp, {}).get("voice"):
            key = sp if sp.startswith("SPK_") or sp not in ("Extra", "unknown") else f"{sp}:{l['id']}"
            groups.setdefault(key, []).append(l.get("f0"))
    for key, f0s in groups.items():
        if key in assigned:
            continue
        f0s = [f for f in f0s if f]
        f0 = float(np.median(f0s)) if f0s else 150.0
        gender = "female" if f0 >= 185 else "male"
        pool = [v for v, (g, _, _) in VOICES.items() if g == gender and v not in used] or \
               [v for v, (g, _, _) in VOICES.items() if g == gender]
        target = f0 if gender == "male" else min(f0, 300)
        assigned[key] = min(pool, key=lambda v: abs(VOICES[v][1] - target))
    ep["extra_voices"] = assigned
    return assigned


def cast_for(line, show, extras):
    sp = line.get("speaker") or "unknown"
    c = show["characters"].get(sp, {})
    if c.get("voice"):
        return c["voice"], float(c.get("pace", 1.0))
    key = sp if sp in extras else f"{sp}:{line['id']}"
    return extras.get(key, "Vishnu"), 1.0


def tts_text(t, voice, lead=None):
    """(text for Mozhi incl. emotion tag, plain text that will be spoken)."""
    ml = t["ml"].replace("…", ".").replace("...", ".").replace("—", ",").replace('"', "").replace("'", "")
    ml = re.sub(r"\s+", " ", ml).strip()
    if not re.search(r"[.?!]$", ml):
        ml += "."
    ml = merge_tiny_sentences(ml)
    if lead:
        ml = f"{lead.strip().rstrip(',.')}, {ml}"
    emo, inten = t.get("emotion", "neutral"), t.get("intensity")
    if t.get("delivery") == "shout" and emo != "neutral" and inten in (None, "slightly"):
        inten = "very"
    if VOICES[voice][2] and emo != "neutral":
        return f"[{inten + ' ' if inten else ''}{emo}] {ml}", ml
    return ml, ml


def merge_tiny_sentences(ml):
    """Mozhi speaks every sentence on its own, so 'യെസ്! യെസ്! യെസ്!' becomes three tiny, weak utterances.
    Join a sentence of 1-2 words onto the next one with a comma (the line's final mark is kept)."""
    parts = re.findall(r"[^.?!]+[.?!]", ml)
    if len(parts) < 2 or "".join(parts).strip() != ml.strip():
        return ml
    out = []
    for i, p in enumerate(parts):
        p = p.strip()
        if i < len(parts) - 1 and len(p.split()) <= 2:
            out.append(p[:-1] + ",")
        else:
            out.append(p)
    return " ".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episode")
    ap.add_argument("--only", default="")
    ap.add_argument("--range", default="")
    ap.add_argument("--no-carriers", action="store_true", help="ignore carriers.json (plain short lines)")
    a = ap.parse_args()
    d = ep_dir(a.episode)
    ep = load_json(d / "episode.json")
    show = load_show(ep["show"])
    lines = load_json(d / "lines.json")
    trans = load_json(d / "translation.json", {})
    windows = line_windows(lines)
    only = {int(x) for x in a.only.split(",") if x.strip()}
    rng = parse_ranges(a.range)
    extras = spare_voices(show, lines, ep)
    save_json(d / "episode.json", ep)

    out = d / "work" / "tts"
    out.mkdir(parents=True, exist_ok=True)
    index = load_json(out / "index.json", {})

    todo = []
    for l in lines:
        t = trans.get(str(l["id"]))
        if not l.get("dub", True) or not t or l["id"] not in windows:
            continue
        if only and l["id"] not in only:
            continue
        if rng and not in_ranges(l["start"], l["end"], rng):
            continue
        todo.append((l, t))
    print(f"• Speaking {len(todo)} lines…")

    # lead-in phrases for short lines (spoken in the same sentence, cropped off later by `crop`)
    carriers = {} if a.no_carriers else {k: v for k, v in load_json(d / "carriers.json", {}).items()
                                          if not k.startswith("_")}

    import mozhi_tts
    tts = mozhi_tts.load(model=os.environ.get("MOZHI_MODEL", "full"), threads=6)
    t0 = time.time()
    made = 0
    for n, (l, t) in enumerate(todo, 1):
        voice, pace = cast_for(l, show, extras)
        lead = carriers.get(str(l["id"]))
        text, say = tts_text(t, voice, lead)
        a0, b0 = windows[l["id"]]
        slot = b0 - a0
        key = hashlib.sha1(f"{text}|{voice}|{pace}|{slot:.2f}".encode()).hexdigest()[:16]
        wav = out / f"{l['id']}.wav"
        padded = out / f"{l['id']}.padded.wav"
        old = index.get(str(l["id"]), {})
        if old.get("key") == key and (wav.exists() or padded.exists()):
            continue
        # share of the audio that belongs to the real line (the rest is the lead-in)
        share = 1.0
        if lead:
            from .common import ml_syllables
            share = ml_syllables(say.split(", ", 1)[1] if ", " in say else say) / max(1, ml_syllables(say))
        speed = min(MAX_TTS_SPEED, max(0.8, pace))
        audio, sr = tts(text, voice=voice, speed=speed)
        audio = trim(np.asarray(audio, dtype=np.float32))
        dur = len(audio) / SR * share
        if dur > slot and speed < MAX_TTS_SPEED:
            speed = min(MAX_TTS_SPEED, speed * dur / slot * 1.03)
            audio, sr = tts(text, voice=voice, speed=speed)
            audio = trim(np.asarray(audio, dtype=np.float32))
            dur = len(audio) / SR * share
        entry = {"key": key, "voice": voice, "speed": round(speed, 3), "dur": round(dur, 3),
                 "slot": round(slot, 3), "text": text}
        if lead:
            sf.write(padded, audio, SR)
            wav.unlink(missing_ok=True)                  # `crop` makes the real clip
            entry.update({"padded": True, "say": say,
                          "lead_words": len(lead.strip().rstrip(",.").split())})
        else:
            sf.write(wav, audio, SR)
            padded.unlink(missing_ok=True)
        index[str(l["id"])] = entry
        made += 1
        if n % 25 == 0:
            print(f"  {n}/{len(todo)}")
            save_json(out / "index.json", index)
    save_json(out / "index.json", index)
    print(f"  spoke {made} new lines in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
