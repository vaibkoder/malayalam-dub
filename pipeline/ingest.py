"""Read Gemini's replies into translation.json, check them, and write a fix-up prompt if needed.

  ./dub ingest EP

Reads every episodes/EP/gemini/*_reply.txt (oldest first, so later replies — fixes and
shortenings — replace earlier versions of the same line).
"""
import re
import sys

from .common import EMOTIONS, INTENSITIES, ep_dir, load_json, save_json

BLOCK = re.compile(
    r"\[(\d+)\][ \t]*([^\n]*)\n+\s*ML\s*:\s*([^\n]+)\n+\s*MG\s*:\s*([^\n]+)\n+\s*EN\s*:\s*([^\n]+)", re.I)
MAL = re.compile(r"[ഀ-ൿ]")


def parse_emotion(text):
    words = re.findall(r"[a-z]+", text.lower())
    emo = next((w for w in words if w in EMOTIONS), "neutral")
    inten = next((w for w in words if w in INTENSITIES), None)
    delivery = "shout" if "shout" in words else "whisper" if "whisper" in words else None
    return emo, inten, delivery


def clean(text):
    text = text.replace("**", "").replace("`", "").strip()
    return re.sub(r"\s+", " ", text)


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    d = ep_dir(sys.argv[1])
    lines = load_json(d / "lines.json")
    want = [l["id"] for l in lines if l.get("dub", True)]
    gdir = d / "gemini"
    replies = sorted(gdir.glob("*_reply.txt"), key=lambda p: p.stat().st_mtime)
    if not replies:
        raise SystemExit(f"No replies yet. Save Gemini's answers as {gdir}/01_reply.txt, 02_reply.txt, …")

    trans = {}
    for p in replies:
        text = p.read_text(encoding="utf-8").replace("\r", "")
        for m in BLOCK.finditer(text):
            i, emo_s, ml, mg, en = m.groups()
            ml, mg, en = clean(ml), clean(mg), clean(en)
            emo, inten, delivery = parse_emotion(emo_s)
            trans[i] = {"ml": ml, "mg": mg.split(" "), "en": en.split(" "),
                        "emotion": emo, "intensity": inten, "delivery": delivery, "source": p.name}

    problems = {}
    for i, t in trans.items():
        n = len(t["ml"].split(" "))
        issues = []
        if not MAL.search(t["ml"]):
            issues.append("ML is not in Malayalam script")
        if re.search(r"[0-9]", t["ml"]):
            issues.append("ML contains digits (write numbers as words)")
        if len(t["mg"]) != n or len(t["en"]) != n:
            issues.append(f"word counts differ (ML {n}, MG {len(t['mg'])}, EN {len(t['en'])})")
            # keep going with a best-effort alignment so a test render still works
            t["mg"] = (t["mg"] + [""] * n)[:n]
            t["en"] = (t["en"] + [""] * n)[:n]
        t["ok"] = not issues
        if issues:
            problems[i] = issues
    missing = [i for i in want if str(i) not in trans]
    save_json(d / "translation.json", trans)

    print(f"{len(trans)} lines read from {len(replies)} reply file(s); {len(want)} needed.")
    fix = gdir / "fix_prompt.txt"
    if problems or missing:
        rows = [f"[{i}] {'; '.join(v)}" for i, v in sorted(problems.items(), key=lambda kv: int(kv[0]))]
        msg = []
        if missing:
            msg.append(f"These line IDs were missing from your answers: {', '.join(map(str, missing))}. Translate them.")
        if rows:
            msg.append("These lines broke the format rules — redo them:\n" + "\n".join(rows))
        fix.write_text("\n\n".join(msg) + "\n\nSame rules and output format as before, one code block.", encoding="utf-8")
        print(f"Missing: {len(missing)}  ·  Format problems: {len(problems)}  →  {fix}")
    else:
        fix.unlink(missing_ok=True)
        print("All lines present and well-formed.")


if __name__ == "__main__":
    main()
