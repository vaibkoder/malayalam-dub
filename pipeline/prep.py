"""Stage 1: get an episode ready.

  ./dub prep VIDEO SUBTITLES --show SHOW [--name EP] [--keep 0:00-1:30,22:10-23:40] [--audio-track N]

- copies the original (Japanese) audio out of the video
- splits it into voices and background (music + sound effects)
- reads the subtitles into numbered lines
- finds when each line's voice actually starts/ends, how loud and how high it is
- works out which lines are spoken by the same voice and matches voices against the
  show's voice library (characters named in earlier episodes)
- exports a short listening sample for every voice that is still unnamed
"""
import argparse
import re
import shutil
import sys
from pathlib import Path

import numpy as np

from .common import (EPISODES, FFMPEG, FFPROBE, MODELS, fmt_time, in_ranges, load_json, load_show,
                     parse_ranges, run, save_json, show_dir, slug)

SR = 16000
SKIP_STYLE = re.compile(r"sign|^op|^ed|song|kara|title|insert|note|lyric|caption|screen", re.I)


# ------------------------------------------------------------------ audio
def pick_audio_track(video, wanted):
    import json as _json
    info = _json.loads(run([FFPROBE, "-v", "error", "-show_streams", "-select_streams", "a", "-of", "json", str(video)]))
    streams = info.get("streams", [])
    if not streams:
        raise SystemExit("This video has no audio track.")
    if wanted is not None:
        return wanted
    for i, s in enumerate(streams):
        if s.get("tags", {}).get("language", "").lower() in ("jpn", "ja", "jp"):
            return i
    return 0


def extract_audio(video, track, out_dir):
    orig = out_dir / "original.wav"
    if not orig.exists():
        print("• Copying the original audio out of the video…")
        run([FFMPEG, "-y", "-v", "error", "-i", str(video), "-map", f"0:a:{track}", "-ac", "2", "-ar", "44100",
             "-c:a", "pcm_s16le", str(orig)])
    return orig


def separate(orig, out_dir):
    vocals, background = out_dir / "vocals.wav", out_dir / "background.wav"
    if vocals.exists() and background.exists():
        return vocals, background
    print("• Separating voices from music and sound effects (a few minutes)…")
    # MLX port of python-audio-separator: same BS-RoFormer model and output, several times faster on Apple Silicon
    exe = Path(sys.executable).parent / "mlx-audio-separator"
    run([str(exe), str(orig), "-m", "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
         "--model_file_dir", str(MODELS / "separator"), "--output_dir", str(out_dir), "--output_format", "WAV",
         "--normalization", "1.0", "--log_level", "warning",
         "--custom_output_names", '{"Vocals": "vocals", "Instrumental": "background"}'])
    return vocals, background


# ------------------------------------------------------------------ subtitles
def read_subtitles(path):
    import pysubs2
    subs = pysubs2.load(str(path))
    lines = []
    for ev in subs:
        if ev.is_comment or ev.end <= ev.start:
            continue
        if SKIP_STYLE.search(ev.style or "") or re.search(r"\\(pos|move)\(", ev.text):
            continue
        text = ev.plaintext.strip()
        if not text:
            continue
        actor = (ev.name or "").strip()
        parts = [p.strip() for p in text.split("\n") if p.strip()]
        # "- Hi!\n- Hello." = two speakers sharing one subtitle
        if len(parts) >= 2 and all(p.startswith(("-", "–")) for p in parts):
            chunks = [p.lstrip("-– ").strip() for p in parts]
        else:
            chunks = [" ".join(parts)]
        total = sum(len(c) for c in chunks) or 1
        t = ev.start / 1000
        dur = (ev.end - ev.start) / 1000
        for c in chunks:
            d = dur * len(c) / total
            a = actor
            m = re.match(r"^([A-Z][A-Za-z .'-]{1,25}):\s+(.*)$", c)   # "MEENU: Wait!" (SDH style)
            if m:
                a, c = m.group(1).title(), m.group(2)
            lines.append({"start": round(t, 3), "end": round(t + d, 3), "text": c, "actor": a})
            t += d
    lines.sort(key=lambda l: l["start"])
    for i, l in enumerate(lines, 1):
        l["id"] = i
        stripped = re.sub(r"[\[(（].*?[\])）]|♪|♫", "", l["text"]).strip()
        l["dub"] = bool(re.search(r"[A-Za-z0-9]", stripped))       # skip "[music]" / "♪ ... ♪"
    return lines


# ------------------------------------------------------------------ analysis
def analyse_lines(lines, vocals_path):
    import librosa
    y, _ = librosa.load(str(vocals_path), sr=SR, mono=True)
    hop = 320                                  # 20 ms
    rms = librosa.feature.rms(y=y, frame_length=640, hop_length=hop)[0]
    db = 20 * np.log10(np.maximum(rms, 1e-6))
    for l in lines:
        a = max(0, int((l["start"] - 0.25) * SR / hop))
        b = min(len(db), int((l["end"] + 0.25) * SR / hop))
        seg = db[a:b]
        if len(seg) == 0:
            continue
        thr = max(-48.0, seg.max() - 28)
        on = np.where(seg > thr)[0]
        if len(on) == 0 or seg.max() < -50:
            l["speech_start"], l["speech_end"], l["loud_db"] = l["start"], l["end"], -40.0
            l["quiet"] = True          # nobody speaks here: an on-screen caption, not dialogue
            l["dub"] = False
            continue
        s = (a + on[0]) * hop / SR
        e = (a + on[-1] + 1) * hop / SR
        l["speech_start"] = round(max(l["start"] - 0.25, s), 3)
        l["speech_end"] = round(min(l["end"] + 0.25, e), 3)
        l["loud_db"] = round(float(np.percentile(seg[on], 90)), 1)
        # pitch, to tell high/low voices apart and to judge shouting
        ys = y[int(l["speech_start"] * SR): int(l["speech_end"] * SR)]
        if len(ys) > SR * 0.3:
            f0, _, _ = librosa.pyin(ys[: SR * 4], fmin=70, fmax=700, sr=SR, frame_length=1024)
            f0 = f0[~np.isnan(f0)]
            if len(f0) > 5:
                l["f0"] = round(float(np.median(f0)), 1)
    return y


def embed_lines(lines, y):
    import torch
    from pyannote.audio import Inference, Model
    from pyannote.core import Segment
    model = Model.from_pretrained("pyannote/wespeaker-voxceleb-resnet34-LM")
    inf = Inference(model, window="whole")
    try:
        inf.to(torch.device("mps"))
    except Exception:
        pass
    audio = {"waveform": torch.from_numpy(y).float().unsqueeze(0), "sample_rate": SR}
    ids, vecs = [], []
    for l in lines:
        if not l["dub"] or l.get("quiet"):
            continue
        a, b = l.get("speech_start", l["start"]), l.get("speech_end", l["end"])
        if b - a < 0.35:
            continue
        v = np.asarray(inf.crop(audio, Segment(a, min(b, len(y) / SR)))).reshape(-1)
        v = v / (np.linalg.norm(v) + 1e-9)
        ids.append(l["id"])
        vecs.append(v)
    return ids, np.array(vecs)


def cluster(lines, ids, vecs, show, threshold=0.75):
    """Group lines by voice, then match groups to characters in the show's voice library.

    threshold: cosine distance for average-linkage grouping. 0.75 suits anime (the same character
    sounds very different calm vs shouting); lower it if two characters end up in one group.
    """
    from scipy.cluster.hierarchy import fcluster, linkage
    by_id = {l["id"]: l for l in lines}
    dur = np.array([by_id[i]["speech_end"] - by_id[i]["speech_start"] for i in ids])
    long_ = dur >= 1.0
    labels = np.full(len(ids), -1)
    if long_.sum() >= 2:
        Z = linkage(vecs[long_], method="average", metric="cosine")
        labels[long_] = fcluster(Z, t=threshold, criterion="distance")
    elif long_.sum() == 1:
        labels[long_] = 1
    cents = {c: vecs[labels == c].mean(0) for c in set(labels) if c != -1}
    cents = {c: v / np.linalg.norm(v) for c, v in cents.items()}
    # short lines join the closest group if they are similar enough
    for k in np.where(~long_)[0]:
        if cents:
            c, s = max(((c, float(vecs[k] @ v)) for c, v in cents.items()), key=lambda x: x[1])
            if s > 0.35:
                labels[k] = c

    # voice library: shows/<show>/voices.json  {character: {episode: centroid}}
    raw = load_json(show_dir(show) / "voices.json", {})
    library = {ch: np.array(list(eps.values())) for ch, eps in raw.items() if eps}

    order = sorted(cents, key=lambda c: -dur[labels == c].sum())
    names = {}
    n_unknown = 0
    for c in order:
        best, best_s = None, 0.0
        for ch, arr in library.items():
            s = float(np.max(np.atleast_2d(arr) @ cents[c]))
            if s > best_s:
                best, best_s = ch, s
        if best and best_s >= 0.55:
            names[c] = (best, round(best_s, 2))
        else:
            n_unknown += 1
            names[c] = (f"SPK_{n_unknown:02d}", round(best_s, 2))

    # subtitle actor names win if the file has them for most lines
    for k, i in enumerate(ids):
        l = by_id[i]
        l["cluster"] = int(labels[k])
        if labels[k] != -1:
            l["speaker"], l["voice_match"] = names[labels[k]]
    for l in lines:
        if l.get("actor"):
            l["speaker"] = l["actor"]
    return {f"c{c}": cents[c].tolist() for c in cents}, names


def export_samples(lines, y, out_dir):
    """A listening clip + example lines for every unnamed voice."""
    import soundfile as sf
    spk_dir = out_dir / "speakers"
    if spk_dir.exists():
        shutil.rmtree(spk_dir)
    spk_dir.mkdir()
    groups = {}
    for l in lines:
        sp = l.get("speaker")
        if sp:
            groups.setdefault(sp, []).append(l)
    md = ["# Voices found in this episode", "",
          "Unnamed voices are SPK_xx. Name them with:  ./dub name EPISODE SPK_01=Arjun SPK_02=Meenu", ""]
    for sp, ls in sorted(groups.items(), key=lambda kv: -sum(x["speech_end"] - x["speech_start"] for x in kv[1])):
        secs = sum(x["speech_end"] - x["speech_start"] for x in ls)
        f0s = [x["f0"] for x in ls if x.get("f0")]
        md.append(f"## {sp}  — {len(ls)} lines, {secs:.0f}s, median pitch {np.median(f0s):.0f} Hz" if f0s else
                  f"## {sp}  — {len(ls)} lines, {secs:.0f}s")
        longest = sorted(ls, key=lambda x: -(x["speech_end"] - x["speech_start"]))[:5]
        clip = []
        for x in sorted(longest, key=lambda x: x["start"]):
            a, b = int(x["speech_start"] * SR), int(min(x["speech_end"], x["speech_start"] + 4) * SR)
            clip += [y[a:b], np.zeros(int(SR * 0.4))]
        if clip:
            sf.write(spk_dir / f"{sp}.wav", np.concatenate(clip), SR)
        for x in ls[:12]:
            md.append(f"- [{x['id']}] {fmt_time(x['start'])}  {x['text']}")
        md.append("")
    (out_dir / "speakers.md").write_text("\n".join(md), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("subtitles")
    ap.add_argument("--show", required=True, help="short show id, e.g. example")
    ap.add_argument("--name", help="episode id (default: from the video file name)")
    ap.add_argument("--keep", default="", help="time ranges to leave in the original audio, e.g. opening/ending songs")
    ap.add_argument("--audio-track", type=int, default=None)
    ap.add_argument("--redo", action="store_true", help="re-run separation and analysis")
    ap.add_argument("--threshold", type=float, default=0.75, help="voice grouping looseness (lower = more voices)")
    a = ap.parse_args()

    video, subs = Path(a.video).expanduser().resolve(), Path(a.subtitles).expanduser().resolve()
    for p in (video, subs):
        if not p.exists():
            raise SystemExit(f"Not found: {p}")
    name = a.name or slug(video.stem)
    out = EPISODES / name
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    if a.redo:
        for f in ("vocals.wav", "background.wav"):
            (work / f).unlink(missing_ok=True)

    ep = load_json(out / "episode.json", {})
    keep = parse_ranges(a.keep) if a.keep else [tuple(r) for r in ep.get("keep_original", [])]
    ep.update({"video": str(video), "subtitles": str(subs), "show": a.show, "keep_original": keep})
    show_dir(a.show).mkdir(parents=True, exist_ok=True)
    if not (show_dir(a.show) / "show.json").exists():
        save_json(show_dir(a.show) / "show.json", load_show(a.show))

    track = pick_audio_track(video, a.audio_track)
    ep["audio_track"] = track
    save_json(out / "episode.json", ep)

    orig = extract_audio(video, track, work)
    vocals, _ = separate(orig, work)

    emb_path = work / "embeddings.npz"
    old = load_json(out / "lines.json")
    if old and emb_path.exists() and not a.redo and ep.get("analysed_subs") == str(subs):
        # analysis already done for these subtitles: only regroup the voices (seconds, not minutes)
        print("• Reusing earlier analysis; regrouping voices…")
        import librosa
        lines = old
        for l in lines:
            for k in ("speaker", "cluster", "voice_match", "speaker_fixed"):
                l.pop(k, None)
        y, _ = librosa.load(str(vocals), sr=SR, mono=True)
        z = np.load(emb_path)
        ids, vecs = z["ids"].tolist(), z["vecs"]
    else:
        print("• Reading subtitles…")
        lines = read_subtitles(subs)
        for l in lines:
            if in_ranges(l["start"], l["end"], keep):
                l["dub"] = False
                l["kept_original"] = True
        print("• Listening to each line (timing, loudness, pitch)…")
        y = analyse_lines(lines, vocals)
        print("• Telling voices apart…")
        ids, vecs = embed_lines(lines, y)
        np.savez(emb_path, ids=np.array(ids), vecs=vecs)
        ep["analysed_subs"] = str(subs)
        save_json(out / "episode.json", ep)
    print(f"  {len(lines)} lines, {sum(l['dub'] for l in lines)} to dub")
    cents, names = cluster(lines, ids, vecs, a.show, a.threshold)
    save_json(work / "clusters.json", {"centroids": cents, "names": {f"c{c}": v for c, v in names.items()}})
    save_json(out / "lines.json", lines)
    export_samples(lines, y, out)

    known = sorted({v[0] for v in names.values() if not v[0].startswith("SPK_")})
    unknown = sorted({v[0] for v in names.values() if v[0].startswith("SPK_")})
    print(f"\nDone. Recognised: {', '.join(known) or 'nobody yet'}. Unnamed voices: {', '.join(unknown) or 'none'}.")
    print(f"See {out / 'speakers.md'} and the clips in {out / 'speakers'}/")


if __name__ == "__main__":
    sys.exit(main())
