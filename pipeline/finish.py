"""Stage: fit, time, mix and package (runs in envs/audio).

  ./dub finish EP [--range 2:00-5:00] [--burn] [--no-fallback]

- fits each spoken line into its slot (gentle speed-up with rubberband, no pitch change)
- applies a character's pitch shift (e.g. children) and matches each line's loudness to the original
- prosody shaping: each line follows the Japanese actor's pitch level, swing, melody and stress, relative to
  that character's usual voice (strength per character: "prosody" in show.json, default show
  "prosody_strength" or 1.0; 0 = off; --no-prosody turns it off for the whole render)
- finds when every Malayalam word starts and ends (forced alignment)
- writes the three-row karaoke subtitles
- mixes Malayalam voices over the original music + effects
- packages: episodes/EP/out/EP.ml.mkv  (Malayalam audio + Japanese audio + karaoke + original subs)
  --range: a quick preview MP4 of just that stretch, subtitles drawn into the picture
  --burn:  the full episode as MP4 with subtitles drawn in (plays anywhere)
Lines that are still too long are listed for `./dub gemini EP --shorten`.
"""
import argparse
import os
import subprocess
import tempfile
import time

import numpy as np
import soundfile as sf

from .common import (FFMPEG, FFPROBE, FONT_ML, MAX_STRETCH, ep_dir, fmt_time, line_windows, load_json,
                     load_show, parse_ranges, run, save_json)
from .karaoke import KaraokeBuilder, hex_to_ass
from .prosody import measure, shape

SR = 44100
PALETTE = ["#7FE3A0", "#FF9F9F", "#9FC8FF", "#FFD27F", "#D7A6FF", "#7FE0E0", "#FFB3E1", "#C9E37F"]


def db_of(y, sr):
    hop, fl = int(sr * 0.02), int(sr * 0.04)
    if len(y) < fl:
        return -60.0
    n = (len(y) - fl) // hop + 1
    idx = np.arange(fl)[None, :] + hop * np.arange(n)[:, None]
    rms = np.sqrt((y[idx] ** 2).mean(1) + 1e-12)
    db = 20 * np.log10(rms)
    on = db[db > db.max() - 28]
    return float(np.percentile(on, 90)) if len(on) else -60.0


def rubberband(y, sr, tempo=1.0, semitones=0.0):
    if abs(tempo - 1) < 0.01 and abs(semitones) < 0.05:
        return y
    with tempfile.TemporaryDirectory() as td:
        a, b = os.path.join(td, "in.wav"), os.path.join(td, "out.wav")
        sf.write(a, y, sr)
        cmd = ["rubberband", "-q", "--fine", "-T", f"{tempo:.4f}"]
        if abs(semitones) >= 0.05:
            cmd += ["-p", f"{semitones:.2f}"]
        run(cmd + [a, b])
        out, _ = sf.read(b, dtype="float32")
    return out if out.ndim == 1 else out.mean(1)


class Aligner:
    def __init__(self):
        import torch
        from ctc_forced_aligner import load_alignment_model
        self.torch = torch
        self.model, self.tok = load_alignment_model("cpu", dtype=torch.float32)

    def words(self, y16, text):
        from ctc_forced_aligner import (generate_emissions, get_alignments, get_spans, postprocess_results,
                                        preprocess_text)
        wav = self.torch.from_numpy(y16).float()
        em, stride = generate_emissions(self.model, wav, batch_size=1)
        ts, txs = preprocess_text(text, romanize=True, language="mal")
        segs, scores, blank = get_alignments(em, ts, self.tok)
        spans = get_spans(ts, segs, blank)
        return postprocess_results(txs, spans, stride, scores)


def prosody_profiles(lines, vmono, work):
    """Each character's usual pitch and swing in the original (needs 3+ measurable lines). Cached."""
    cache = work / "prosody_profiles.json"
    key = str(sorted((l["id"], l.get("speaker"), l.get("speech_start")) for l in lines))
    old = load_json(cache, {})
    if old.get("key") == key:
        return old["profiles"]
    print("• Measuring each character's usual pitch in the original…")
    per = {}
    for l in lines:
        sp = l.get("speaker")
        if not sp or not l.get("dub", True) or l.get("speech_end") is None:
            continue
        m = measure(vmono[int(l["speech_start"] * SR): int(l["speech_end"] * SR)], SR)
        if "med" in m:
            per.setdefault(sp, []).append((m["med"], m["range"]))
    prof = {sp: {"med": float(np.median([v[0] for v in vs])), "range": float(np.median([v[1] for v in vs])),
                 "lines": len(vs)} for sp, vs in per.items() if len(vs) >= 3}
    save_json(cache, {"key": key, "profiles": prof})
    return prof


def video_size(video):
    out = run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
               "-of", "csv=p=0", str(video)])
    w, h = out.strip().split("\n")[0].split(",")[:2]
    return int(w), int(h)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episode")
    ap.add_argument("--range", default="")
    ap.add_argument("--burn", action="store_true")
    ap.add_argument("--no-fallback", action="store_true", help="silence (not Japanese) where a line has no Malayalam yet")
    ap.add_argument("--tag", default="", help="version label added to output names, e.g. v2")
    ap.add_argument("--rows", default="mg,en", help="karaoke word rows: any of ml (Malayalam script), mg, en")
    ap.add_argument("--no-prosody", action="store_true", help="don't reshape lines to follow the Japanese delivery")
    a = ap.parse_args()
    t_start = time.time()
    d = ep_dir(a.episode)
    ep = load_json(d / "episode.json")
    show = load_show(ep["show"])
    lines = load_json(d / "lines.json")
    trans = load_json(d / "translation.json", {})
    work = d / "work"
    index = load_json(work / "tts" / "index.json", {})
    windows = line_windows(lines)
    rng = parse_ranges(a.range)

    import librosa
    print("• Loading audio…")
    background, _ = sf.read(work / "background.wav", dtype="float32", always_2d=True)
    vocals, _ = sf.read(work / "vocals.wav", dtype="float32", always_2d=True)
    original, _ = sf.read(work / "original.wav", dtype="float32", always_2d=True)
    n = min(len(background), len(vocals), len(original))
    background, vocals, original = background[:n], vocals[:n], original[:n]
    dub = np.zeros(n, dtype=np.float32)
    profiles = {} if a.no_prosody else prosody_profiles(lines, vocals.mean(1), work)
    covered = np.zeros(n, dtype=bool)

    colors = {}
    for i, name in enumerate(sorted(show["characters"])):
        colors[name] = show["characters"][name].get("color") or PALETTE[i % len(PALETTE)]

    report = {"too_long": [], "stretched": 0, "lines": 0, "prosody": 0}
    W, H = video_size(ep["video"])
    kb = KaraokeBuilder(W, H, rows=[r.strip() for r in a.rows.split(",") if r.strip()])
    aligner = Aligner()
    print("• Fitting, timing and placing lines…")
    lines_sorted = sorted((l for l in lines if str(l["id"]) in index), key=lambda l: l["start"])
    for l in lines_sorted:
        if rng and not any(l["start"] < b + 2 and l["end"] > a_ - 2 for a_, b in rng):
            continue
        info = index[str(l["id"])]
        t = trans.get(str(l["id"]))
        clip = work / "tts" / f"{l['id']}.wav"
        if not t or not clip.exists() or l["id"] not in windows:
            continue
        w0, w1 = windows[l["id"]]
        slot = w1 - w0
        y, sr0 = sf.read(clip, dtype="float32")
        y = librosa.resample(y, orig_sr=sr0, target_sr=SR)
        ch = show["characters"].get(l.get("speaker") or "", {})
        dur = len(y) / SR
        tempo = min(MAX_STRETCH, dur / slot) if dur > slot else 1.0
        y = rubberband(y, SR, tempo, float(ch.get("pitch", 0)))
        dur = len(y) / SR
        if tempo > 1.01:
            report["stretched"] += 1
        if dur > slot + 0.25:
            total = info.get("speed", 1.0) * tempo * dur / slot
            report["too_long"].append({"id": l["id"], "slot": round(slot, 2), "dur": round(dur, 2),
                                       "ratio": round(dur / slot * info.get("speed", 1.0) * tempo, 2),
                                       "needs_speed": round(total, 2)})
        # prosody: follow the Japanese actor's delivery
        sp = l.get("speaker") or ""
        strength = float(ch.get("prosody", show.get("prosody_strength", 1.0)))
        if sp in profiles and strength > 0:
            orig = measure(vocals[int(l["speech_start"] * SR): int(l["speech_end"] * SR)].mean(1), SR)
            y2, pinfo = shape(y, SR, orig, profiles[sp]["med"], profiles[sp]["range"], strength=strength)
            if "skipped" not in pinfo and np.isfinite(y2).all():
                y = y2
                report["prosody"] += 1
        # loudness: follow the original performance (quiet stays quiet, shouts stay loud)
        target = l.get("loud_db", -24.0)
        gain_db = float(np.clip(target - db_of(y, SR), -12, 12))
        if t.get("delivery") == "shout":
            gain_db += 2
        y = y * (10 ** (gain_db / 20))
        peak = np.abs(y).max()
        if peak > 0.95:
            y = y * (0.95 / peak)
        s = int(w0 * SR)
        e = min(n, s + len(y))
        dub[s:e] += y[: e - s]
        covered[int(l["start"] * SR): int(l["end"] * SR)] = True
        covered[s:e] = True
        report["lines"] += 1

        # word timings
        ml_words = t["ml"].split(" ")
        try:
            y16 = librosa.resample(y, orig_sr=SR, target_sr=16000)
            aw = aligner.words(y16, t["ml"])
        except Exception as ex:                      # noqa: BLE001
            print(f"  ! line {l['id']}: word timing failed ({ex}); spreading evenly")
            aw = []
        if len(aw) != len(ml_words):
            step = dur / max(1, len(ml_words))
            aw = [{"start": k * step, "end": (k + 1) * step} for k in range(len(ml_words))]
        words = [{"ml": ml_words[k], "mg": t["mg"][k] if k < len(t["mg"]) else "",
                  "en": t["en"][k] if k < len(t["en"]) else "",
                  "start": w0 + aw[k]["start"], "end": w0 + aw[k]["end"]} for k in range(len(ml_words))]
        label = sp if sp and not sp.startswith("SPK_") and sp not in ("Extra", "unknown") else None
        kb.add_line(words, w0 - 0.15, w0 + dur + 0.6, label, hex_to_ass(colors.get(sp)), l["text"],
                    speech_end=w0 + dur)

    # where there is no Malayalam yet, keep the Japanese voice so nothing goes silent
    voice_fallback = np.zeros((n, 2), dtype=np.float32)
    if not a.no_fallback:
        for l in lines:
            if l.get("dub", True) and not covered[int(l["start"] * SR): int(l["end"] * SR)].any():
                s, e = int(l["start"] * SR), min(n, int(l["end"] * SR))
                voice_fallback[s:e] = vocals[s:e]
    mix = background + dub[:, None] + voice_fallback
    # leave chosen stretches (opening/ending songs) completely original
    fade = int(SR * 0.3)
    for ka, kbb in ep.get("keep_original", []):
        s, e = int(ka * SR), min(n, int(kbb * SR))
        if e <= s:
            continue
        ramp = np.ones(e - s, dtype=np.float32)
        f = min(fade, (e - s) // 2)
        ramp[:f] = np.linspace(0, 1, f)
        ramp[-f:] = np.linspace(1, 0, f)
        mix[s:e] = mix[s:e] * (1 - ramp[:, None]) + original[s:e] * ramp[:, None]
    peak = np.abs(mix).max()
    if peak > 0.99:
        mix = np.tanh(mix / peak * 1.4) / np.tanh(1.4) * 0.98
    print("• Writing audio and subtitles…")
    sf.write(work / "mix.wav", mix, SR, subtype="PCM_16")
    out = d / "out"
    out.mkdir(exist_ok=True)
    name = f"{a.episode}.{a.tag}" if a.tag else a.episode
    ass = out / f"{name}.ml-karaoke.ass"
    kb.write(ass)
    save_json(work / "fit_report.json", report)

    video = ep["video"]
    if rng:
        r0, r1 = rng[0]
        dst = out / f"{name}.preview-{int(r0)}-{int(r1)}.mp4"
        print(f"• Rendering preview {fmt_time(r0)}–{fmt_time(r1)} with subtitles drawn in…")
        run([FFMPEG, "-y", "-v", "error", "-i", video, "-i", str(work / "mix.wav"),
             "-map", "0:v:0", "-map", "1:a", "-vf", f"ass='{ass.as_posix()}'",
             "-ss", str(r0), "-to", str(r1), "-c:v", "h264_videotoolbox", "-b:v", "8M",
             "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(dst)])
    elif a.burn:
        dst = out / f"{name}.ml-burned.mp4"
        print("• Rendering full episode with subtitles drawn in…")
        run([FFMPEG, "-y", "-v", "error", "-i", video, "-i", str(work / "mix.wav"),
             "-map", "0:v:0", "-map", "1:a", "-vf", f"ass='{ass.as_posix()}'",
             "-c:v", "h264_videotoolbox", "-b:v", "8M", "-c:a", "aac", "-b:a", "192k",
             "-movflags", "+faststart", str(dst)])
    else:
        dst = out / f"{name}.ml.mkv"
        print("• Packaging MKV (Malayalam + Japanese audio, karaoke + original subtitles)…")
        cmd = [FFMPEG, "-y", "-v", "error", "-i", video, "-i", str(work / "mix.wav"), "-i", str(ass),
               "-i", ep["subtitles"],
               "-map", "0:v:0", "-map", "1:a", "-map", f"0:a:{ep.get('audio_track', 0)}", "-map", "2", "-map", "3",
               "-c:v", "copy", "-c:a:0", "aac", "-b:a:0", "192k", "-c:a:1", "copy", "-c:s", "ass",
               "-metadata:s:a:0", "language=mal", "-metadata:s:a:0", "title=Malayalam (AI dub)",
               "-metadata:s:a:1", "language=jpn", "-metadata:s:a:1", "title=Japanese (original)",
               "-metadata:s:s:0", "language=mal", "-metadata:s:s:0", "title=Malayalam karaoke",
               "-metadata:s:s:1", "language=eng", "-metadata:s:s:1", "title=English (original)",
               "-disposition:a:0", "default", "-disposition:a:1", "0",
               "-disposition:s:0", "default", "-disposition:s:1", "0",
               "-attach", FONT_ML, "-metadata:s:t:0", "mimetype=font/ttf", str(dst)]
        run(cmd)

    print(f"\nDone in {time.time() - t_start:.0f}s → {dst}")
    print(f"{report['lines']} lines placed, {report['stretched']} sped up slightly, "
          f"{report['prosody']} reshaped to the Japanese delivery, {len(report['too_long'])} still too long"
          + (" (run ./dub gemini EP --shorten)" if report["too_long"] else ""))


if __name__ == "__main__":
    main()
