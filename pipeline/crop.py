"""Stage: cut the lead-in off short lines that were spoken inside a longer sentence (runs in envs/audio).

  ./dub crop EP

Why: Mozhi (a Kokoro / StyleTTS2 model) is weak on very short inputs; its voice style is even picked by input
length, so a two-word line uses the least-trained style. `voice` speaks such lines after a lead-in phrase
from carriers.json, in the same sentence ("<lead-in>, <line>"). Here forced alignment finds where the real
line starts; the cut goes in the quietest spot of the comma gap, with a short fade-in.
"""
import sys

import numpy as np
import soundfile as sf

from .common import ep_dir, load_json, save_json

SR = 24000


def cut_point(y, prev_end, tgt_start):
    """Quietest 5 ms frame between the end of the lead-in and the start of the line."""
    if tgt_start - prev_end < 0.06:          # words run together: look a little either side of the boundary
        prev_end, tgt_start = prev_end - 0.04, tgt_start + 0.02
    a = int(max(0.0, prev_end) * SR)
    b = int(max(prev_end + 0.01, tgt_start) * SR)
    hop = int(0.005 * SR)
    seg = y[a:b]
    n = max(1, len(seg) // hop)
    e = np.array([np.sqrt((seg[i * hop:(i + 1) * hop] ** 2).mean() + 1e-12) for i in range(n)])
    return a + int(np.argmin(e)) * hop


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    d = ep_dir(sys.argv[1])
    tdir = d / "work" / "tts"
    index = load_json(tdir / "index.json", {})
    todo = [i for i, e in index.items()
            if e.get("padded") and (e.get("cropped_key") != e["key"] or not (tdir / f"{i}.wav").exists())]
    if not todo:
        print("• Nothing to crop.")
        return
    print(f"• Cropping lead-ins off {len(todo)} short lines…")
    import librosa
    from .finish import Aligner
    aligner = Aligner()
    fallback = 0
    for i in todo:
        e = index[i]
        y, _ = sf.read(tdir / f"{i}.padded.wav", dtype="float32")
        words_say = e["say"].split()
        n_lead = e["lead_words"]
        try:
            aw = aligner.words(librosa.resample(y, orig_sr=SR, target_sr=16000), e["say"])
        except Exception:                                   # noqa: BLE001
            aw = []
        if len(aw) == len(words_say) and n_lead < len(aw):
            cut = cut_point(y, aw[n_lead - 1]["end"], aw[n_lead]["start"])
        else:                                               # fall back to the syllable share
            from .common import ml_syllables
            lead_txt = " ".join(words_say[:n_lead])
            cut = int(len(y) * ml_syllables(lead_txt) / max(1, ml_syllables(e["say"])))
            fallback += 1
        out = y[cut:].copy()
        f = min(len(out), int(0.012 * SR))
        out[:f] *= np.linspace(0, 1, f, dtype=np.float32)
        sf.write(tdir / f"{i}.wav", out, SR)
        e.update({"cropped_key": e["key"], "crop_at": round(cut / SR, 3), "dur": round(len(out) / SR, 3)})
    save_json(tdir / "index.json", index)
    print(f"  done ({fallback} cut by estimate because word timing failed)")


if __name__ == "__main__":
    main()
