"""Make the text you paste into Gemini.

  ./dub gemini EP                 # full translation, split into parts (paste them in order, one chat)
  ./dub gemini EP --shorten       # only the lines that came out too long to fit their time slot
  ./dub gemini EP --chunk 60      # smaller parts if Gemini cuts replies short

Writes episodes/EP/gemini/NN_prompt.txt. Save each Gemini reply next to it as NN_reply.txt
(or just hand it to Claude), then run ./dub ingest EP.
"""
import argparse

from .common import (SYLLABLES_PER_SEC, ep_dir, fmt_time, line_windows, load_json, load_show,
                     ml_syllables)

RULES = """\
You are the dialogue translator for a Malayalam fan-dub of an anime. The audio will be voiced by a Malayalam
text-to-speech engine and timed to the original Japanese, and the viewer is a beginner learning SPOKEN Malayalam.

LANGUAGE — this matters most
- Write everyday SPOKEN Malayalam, the way characters talk in contemporary Malayalam films (central Kerala, Kochi/Thrissur).
  Never textbook, news or literary Malayalam. Prefer short, common words over Sanskrit-heavy ones.
- Use spoken forms, for example:
  എന്താണ് → എന്താ · എവിടെയാണ് → എവിടെയാ · ചെയ്യുകയാണ് → ചെയ്യുവാ · വരുന്നു → വരുന്നുണ്ട് / വരുവാ
  വരൂ → വാ · പോകൂ → പോ · ഇരിക്കൂ → ഇരിക്ക് · പോകാം → പോവാം · ഉണ്ടായിരുന്നു → ഉണ്ടാർന്നു · അല്ലയോ → അല്ലേ
  കുറച്ച് → കൊറച്ച് · മകൻ → മോൻ · കയറി → കേറി · എനിക്ക് അറിയില്ല → എനിക്കറിയില്ല / അറിയില്ല
- Use particles and address words naturally where the character would: ഡാ, ഡീ, ടാ, ട്ടോ, അല്ലേ, ലേ, ഓ, ചേട്ടാ, ചേച്ചി, മോനേ.
- Match each character's personality and politeness (see CHARACTERS). Friends use നീ; strangers/elders get നിങ്ങൾ or ചേട്ടാ etc.
- Keep the English words Keralites really use in speech (OK, sorry, plan, exam, phone, boss…) — write them in Malayalam script.
- Keep names and special terms (titles, techniques, attack names) as they sound, in Malayalam script.
- Translate the meaning and the feeling, not word for word. Jokes and insults should land in Malayalam.

TIMING
- Each line shows how long the character speaks and a syllable budget ("max N syl"). The Malayalam must be speakable in
  that time. Stay at or under the budget; shorter is fine. Drop filler words before dropping meaning.

TEXT RULES (the speech engine reads exactly what you write)
- Malayalam script only, words separated by single spaces, punctuation attached to the word before it.
- Every sentence ends with . ? or !   No "...", "—", quotes, brackets, emojis, digits or abbreviations (write numbers as words).
- Sounds are still lines: gasps, laughs, "huh?", "eh?!" → short Malayalam interjections (ഏ?, ആ!, ഹ ഹ ഹ., ങേ?, അയ്യോ!).

OUTPUT FORMAT — for every line, exactly this block:
[ID] EMOTION
ML: Malayalam sentence
MG: the same words in Manglish
EN: the same words in English

- ML, MG and EN must have EXACTLY the same number of space-separated words: MG and EN are word-by-word, in Malayalam word order.
- MG = casual Manglish exactly as Keralites type it in WhatsApp (nee, enthaa, ivide, cheyyunne, vegam, poda, alle).
- EN = a short meaning for each Malayalam word. If it needs several English words, join them with hyphens:
  "ninakku" → "to-you", "cheyyunnath" → "the-doing", "vannu" → "came". Punctuation stays attached as in ML.
- EMOTION = neutral, happy, sad, angry, fearful, surprised or disgusted, optionally preceded by slightly / very / extremely,
  and followed by "shout" or "whisper" if the line is shouted or whispered. Example: "[12] very angry shout"
- Output every requested ID exactly once, in order, all inside ONE code block. No commentary before or after.

Example:
[7] surprised
ML: നീ എന്താ ഇവിടെ ചെയ്യുന്നേ?
MG: nee enthaa ivide cheyyunne?
EN: you what here doing?
"""


def characters_block(show, speakers):
    out = []
    chars = show.get("characters", {})
    for name in speakers:
        if name.startswith("SPK_") or name == "Extra":
            continue
        c = chars.get(name, {})
        about = c.get("about", "")
        speech = c.get("speech", "")
        about = about.rstrip(". ")
        out.append(f"- {name}: {about}{'. Speaks: ' + speech if speech else ''}".rstrip())
    if any(s.startswith("SPK_") or s == "Extra" for s in speakers):
        out.append("- Extra / unknown voices: minor characters — judge from context.")
    return "\n".join(out)


def script_listing(lines, windows, ids=None):
    rows = []
    for l in lines:
        if not l.get("dub", True) or (ids is not None and l["id"] not in ids):
            continue
        a, b = windows[l["id"]]
        dur = b - a
        syl = max(2, int(dur * SYLLABLES_PER_SEC * 1.1))
        sp = l.get("speaker") or "unknown"
        if sp.startswith("SPK_"):
            sp = "unknown"
        rows.append(f"[{l['id']}] {fmt_time(l['start'])} · {dur:.1f}s · max {syl} syl · {sp}: {l['text']}")
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episode")
    ap.add_argument("--chunk", type=int, default=80)
    ap.add_argument("--shorten", action="store_true")
    a = ap.parse_args()
    d = ep_dir(a.episode)
    ep = load_json(d / "episode.json")
    show = load_show(ep["show"])
    lines = load_json(d / "lines.json")
    windows = line_windows(lines)
    gdir = d / "gemini"
    gdir.mkdir(exist_ok=True)
    dub = [l for l in lines if l.get("dub", True)]
    speakers = sorted({l.get("speaker") or "unknown" for l in dub})
    title = show.get("title", ep["show"])

    if a.shorten:
        report = load_json(d / "work" / "fit_report.json", {})
        over = report.get("too_long", [])
        if not over:
            print("Nothing to shorten — every line fits.")
            return
        trans = load_json(d / "translation.json", {})
        by_id = {l["id"]: l for l in lines}
        rows = []
        for o in over:
            l = by_id[o["id"]]
            t = trans.get(str(o["id"]), {})
            budget = max(2, int(ml_syllables(t.get("ml", "")) / o["ratio"] * 0.95))
            rows.append(f"[{o['id']}] {o['slot']:.1f}s · max {budget} syl (now {ml_syllables(t.get('ml', ''))}) · "
                        f"{l.get('speaker')}: {l['text']}\n    current: {t.get('ml', '')}")
        n = len(list(gdir.glob("shorten_*_prompt.txt"))) + 1
        text = (f"{RULES}\nSHOW: {title}\n\nThese Malayalam lines are too long for the time the character speaks. "
                f"Rewrite each one SHORTER (stay under the new syllable budget) keeping the meaning, tone and spoken style. "
                f"Same output format, same emotion unless it was wrong.\n\n" + "\n".join(rows))
        p = gdir / f"shorten_{n}_prompt.txt"
        p.write_text(text, encoding="utf-8")
        print(f"{len(over)} lines to shorten → {p}")
        return

    for old in gdir.glob("[0-9][0-9]_prompt.txt"):
        old.unlink()
    parts = [dub[i:i + a.chunk] for i in range(0, len(dub), a.chunk)]
    header = (f"{RULES}\nSHOW: {title}\nEPISODE: {ep.get('episode_title', a.episode)}\n\nCHARACTERS\n"
              f"{characters_block(show, speakers)}\n\n"
              f"FULL EPISODE SCRIPT (English subtitles; ID · time · speaking time · syllable budget · speaker: line)\n"
              f"{script_listing(lines, windows)}\n")
    for k, part in enumerate(parts, 1):
        first, last = part[0]["id"], part[-1]["id"]
        if k == 1:
            body = header + f"\nTranslate lines {first} to {last} now."
            if len(parts) > 1:
                body += f" (There are {len(parts)} parts; I will ask for the rest next.)"
        else:
            body = (f"Next part: translate lines {first} to {last}, same rules and format as before "
                    f"(spoken Malayalam, ML/MG/EN with equal word counts, one code block).")
        (gdir / f"{k:02d}_prompt.txt").write_text(body, encoding="utf-8")
    print(f"{len(parts)} prompt(s) written to {gdir}/ — paste them into one Gemini chat, in order.")


if __name__ == "__main__":
    main()
