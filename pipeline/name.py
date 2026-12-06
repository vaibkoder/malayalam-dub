"""Name the voices found by `prep`, and teach the show's voice library.

  ./dub name EP SPK_01=Arjun SPK_02=Meenu SPK_07=Extra 45=Arjun

- SPK_xx=Name   every line of that voice gets that character
- 45=Name       fix a single line (line number from speakers.md / lines.json)
- Extra         minor/background characters: get a generic voice picked by pitch
After naming, each character's voice print from this episode is stored so later episodes
recognise them automatically.
"""
import sys

import numpy as np

from .common import ep_dir, load_json, load_show, save_json, save_show, show_dir


def learn(ep_name, lines, show):
    """Store this episode's average voice print for every named character."""
    work = ep_dir(ep_name) / "work"
    z = np.load(work / "embeddings.npz")
    vec_by_id = dict(zip(z["ids"].tolist(), z["vecs"]))
    groups = {}
    for l in lines:
        sp = l.get("speaker")
        if sp and not sp.startswith("SPK_") and sp != "Extra" and l["id"] in vec_by_id \
                and l.get("speech_end", 0) - l.get("speech_start", 0) >= 1.0:
            groups.setdefault(sp, []).append(vec_by_id[l["id"]])
    lib = load_json(show_dir(show) / "voices.json", {})
    for sp, vs in groups.items():
        if len(vs) < 2:
            continue
        c = np.mean(vs, 0)
        lib.setdefault(sp, {})[ep_name] = (c / np.linalg.norm(c)).round(5).tolist()
    save_json(show_dir(show) / "voices.json", lib)
    return sorted(groups)


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    ep_name, pairs = sys.argv[1], sys.argv[2:]
    d = ep_dir(ep_name)
    ep = load_json(d / "episode.json")
    lines = load_json(d / "lines.json")
    show = load_show(ep["show"])
    changed = 0
    for p in pairs:
        key, _, name = p.partition("=")
        name = name.strip()
        if not name:
            continue
        for l in lines:
            if (key.isdigit() and l["id"] == int(key)) or (not key.isdigit() and l.get("speaker") == key):
                l["speaker"] = name
                l["speaker_fixed"] = True
                changed += 1
        if name != "Extra" and name not in show["characters"]:
            show["characters"][name] = {}
    save_json(d / "lines.json", lines)
    save_show(ep["show"], show)
    learned = learn(ep_name, lines, ep["show"])
    left = sorted({l["speaker"] for l in lines if (l.get("speaker") or "").startswith("SPK_")})
    print(f"Updated {changed} lines. Voice prints saved for: {', '.join(learned) or 'nobody'}.")
    print(f"Still unnamed: {', '.join(left) or 'none'}")


if __name__ == "__main__":
    main()
