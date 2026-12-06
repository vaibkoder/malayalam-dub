"""Render sample lines with and without prosody shaping, plus a comparison page.

  envs/audio/bin/python -m tools.prosody_samples EP 21,36,48,54   (line IDs to compare; needs a rendered episode)

Writes episodes/EP/prosody-test/index.html: original vs. plain TTS vs. prosody-shaped, with and without music.
"""
import argparse
import html
import json
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from pipeline.common import EPISODES, line_windows, load_json, load_show
from pipeline.finish import db_of, rubberband
from pipeline.prosody import measure, shape

_ap = argparse.ArgumentParser()
_ap.add_argument("episode")
_ap.add_argument("ids", help="comma-separated line IDs, e.g. 21,36,48")
_args = _ap.parse_args()
EP = _args.episode
SAMPLES = [int(x) for x in _args.ids.split(",") if x.strip()]
SR = 44100

d = EPISODES / EP
out = d / "prosody-test"
out.mkdir(exist_ok=True)
ep = load_json(d / "episode.json")
show = load_show(ep["show"])
lines = {l["id"]: l for l in load_json(d / "lines.json")}
trans = load_json(d / "translation.json")
windows = line_windows(list(lines.values()))
vocals, _ = sf.read(d / "work/vocals.wav", dtype="float32", always_2d=True)
background, _ = sf.read(d / "work/background.wav", dtype="float32", always_2d=True)
original, _ = sf.read(d / "work/original.wav", dtype="float32", always_2d=True)
vmono = vocals.mean(1)


def seg(a, b, arr):
    return arr[max(0, int(a * SR)): int(b * SR)]


# each character's usual pitch in the original performance
char_med, char_rng = {}, {}
for sp in {lines[i]["speaker"] for i in SAMPLES}:
    meds, rngs = [], []
    for l in lines.values():
        if l.get("speaker") == sp and l.get("dub", True) and not l.get("quiet"):
            m = measure(seg(l["speech_start"], l["speech_end"], vmono), SR)
            if "med" in m:
                meds.append(m["med"]); rngs.append(m["range"])
    char_med[sp], char_rng[sp] = float(np.median(meds)), float(np.median(rngs))
print("usual pitch / swing (st):", {k: (round(v, 1), round(char_rng[k], 1)) for k, v in char_med.items()})


def finish_like(y, l, t):
    """Same loudness rule as the real pipeline."""
    g = float(np.clip(l.get("loud_db", -24) - db_of(y, SR), -12, 12)) + (2 if t.get("delivery") == "shout" else 0)
    y = y * 10 ** (g / 20)
    p = np.abs(y).max()
    return y * (0.95 / p) if p > 0.95 else y


rows = []
for i in SAMPLES:
    l, t = lines[i], trans[str(i)]
    ch = show["characters"].get(l["speaker"], {})
    w0, w1 = windows[i]
    y, sr0 = sf.read(d / f"work/tts/{i}.wav", dtype="float32")
    y = librosa.resample(y, orig_sr=sr0, target_sr=SR)
    dur = len(y) / SR
    tempo = min(1.2, dur / (w1 - w0)) if dur > (w1 - w0) else 1.0
    y = rubberband(y, SR, tempo, float(ch.get("pitch", 0)))
    orig = measure(seg(l["speech_start"], l["speech_end"], vmono), SR)
    versions = {"v2": finish_like(y, l, t)}
    infos = {}
    for name, s in (("v3", 1.0), ("v3s", 1.6)):
        z, info = shape(y, SR, orig, char_med[l["speaker"]], char_rng[l["speaker"]], strength=s)
        versions[name] = finish_like(z, l, t)
        infos[name] = info
    a, b = l["speech_start"] - 0.2, max(l["speech_end"], w0 + len(y) / SR) + 0.35
    files = {}
    sf.write(out / f"{i}_jp.wav", seg(a, b, original), SR)
    files["jp"] = f"{i}_jp.wav"
    for name, v in versions.items():
        dry = np.zeros(int((b - a) * SR), np.float32)
        s0 = int((w0 - a) * SR)
        dry[s0:s0 + len(v)] = v[: len(dry) - s0]
        scene = seg(a, b, background)[: len(dry)] + dry[:, None]
        sf.write(out / f"{i}_{name}_scene.wav", np.clip(scene, -1, 1), SR)
        sf.write(out / f"{i}_{name}_dry.wav", dry, SR)
        files[name] = f"{i}_{name}"
    rows.append({"id": i, "speaker": l["speaker"], "en": l["text"], "mg": " ".join(t["mg"]),
                 "emotion": " ".join(x for x in (t.get("intensity"), t["emotion"], t.get("delivery")) if x),
                 "files": files, "info": infos})
    print(i, l["speaker"], infos)

json.dump(rows, open(out / "rows.json", "w"), ensure_ascii=False, indent=1)

page = """<!doctype html><html><head><meta charset="utf-8"><title>Prosody test</title>
<style>
:root{--bg:#14161a;--card:#1d2026;--ink:#e9e9ea;--mute:#9aa0a8;--acc:#f5c542}
body{background:var(--bg);color:var(--ink);font:15px/1.45 -apple-system,system-ui,sans-serif;margin:0;padding:24px 16px 60px}
main{max-width:1100px;margin:auto} h1{font-size:22px;margin:0 0 4px} p.lead{color:var(--mute);margin:0 0 18px}
.bar{display:flex;gap:16px;align-items:center;margin:0 0 18px;flex-wrap:wrap}
.card{background:var(--card);border-radius:12px;padding:14px 16px;margin:0 0 12px}
.top{display:flex;gap:10px;align-items:baseline;flex-wrap:wrap} .sp{color:var(--acc);font-weight:600}
.mg{font-weight:600;font-size:17px} .en{color:var(--mute);font-style:italic} .emo{color:var(--mute);font-size:13px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:10px;margin-top:10px}
.grid div{background:#252932;border-radius:8px;padding:8px 10px} .grid b{font-size:13px;display:block;margin-bottom:4px}
.grid small{color:var(--mute);font-size:12px;display:block;margin-top:2px} audio{width:100%;height:34px}
label{color:var(--mute)}
</style></head><body><main>
<h1>Prosody test</h1>
<p class="lead">Same Malayalam words in each row. <b>v2</b> = current dub. <b>v3</b> = reshaped to follow the Japanese
actor's pitch level, swing, melody and stress (moderate). <b>v3 strong</b> = same, pushed harder.
Which column sounds most alive without sounding robotic?</p>
<div class="bar"><label><input type="radio" name="mode" value="scene" checked> with music &amp; effects</label>
<label><input type="radio" name="mode" value="dry"> voice only</label></div>
"""
for r in rows:
    f = r["files"]
    i3, i3s = r["info"]["v3"], r["info"]["v3s"]
    def note(x):
        return "skipped" if "skipped" in x else f"pitch {x['shift_st']:+.1f} st · swing ×{x['range_x']}"
    page += f"""<section class="card"><div class="top"><span class="sp">{html.escape(r['speaker'])}</span>
<span class="mg">{html.escape(r['mg'])}</span><span class="en">“{html.escape(r['en'])}”</span>
<span class="emo">· {html.escape(r['emotion'])}</span></div><div class="grid">
<div><b>Japanese original</b><audio controls preload="none" src="{f['jp']}"></audio></div>
<div><b>v2 (current)</b><audio controls preload="none" data-base="{f['v2']}"></audio></div>
<div><b>v3</b><audio controls preload="none" data-base="{f['v3']}"></audio><small>{note(i3)}</small></div>
<div><b>v3 strong</b><audio controls preload="none" data-base="{f['v3s']}"></audio><small>{note(i3s)}</small></div>
</div></section>"""
page += """<script>
function setMode(m){document.querySelectorAll('audio[data-base]').forEach(a=>{a.src=a.dataset.base+'_'+m+'.wav'})}
document.querySelectorAll('input[name=mode]').forEach(r=>r.addEventListener('change',e=>setMode(e.target.value)));
setMode('scene');
document.addEventListener('play',e=>{document.querySelectorAll('audio').forEach(a=>{if(a!==e.target)a.pause()})},true);
</script></main></body></html>"""
(out / "index.html").write_text(page, encoding="utf-8")
print("page:", out / "index.html")
