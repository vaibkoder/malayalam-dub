"""Shared paths, helpers and data used by every stage of the Malayalam dub pipeline.

Only standard-library imports here: this file is used from both Python environments
(envs/audio and envs/tts).
"""
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EPISODES = ROOT / "episodes"
SHOWS = ROOT / "shows"
MODELS = ROOT / "models"



def _tool(name):
    """ffmpeg-full (libass + rubberband) from Homebrew if present, else whatever is on PATH. Override with env vars."""
    env = os.environ.get(name.upper())
    if env:
        return env
    brew = Path("/opt/homebrew/opt/ffmpeg-full/bin") / name
    return str(brew) if brew.exists() else (shutil.which(name) or name)


FFMPEG = _tool("ffmpeg")
FFPROBE = _tool("ffprobe")

# Fonts used to measure and draw the karaoke subtitles (override with env vars on other systems).
FONT_ML = os.environ.get("DUB_FONT_ML", str(Path.home() / "Library/Fonts/NotoSansMalayalam[wdth,wght].ttf"))
FONT_LATIN = os.environ.get("DUB_FONT_LATIN", "/System/Library/Fonts/Supplemental/Arial.ttf")
FONT_LATIN_BOLD = os.environ.get("DUB_FONT_LATIN_BOLD", "/System/Library/Fonts/Supplemental/Arial Bold.ttf")

# Mozhi-TTS voices (median pitch of a test sentence, measured with tools/voice_probe.py).
VOICES = {
    # name     gender   pitch Hz  has emotions
    "Arjun":  ("male",   111, True),
    "Kannan": ("male",   123, False),
    "Sooraj": ("male",   137, False),
    "Vishnu": ("male",   150, True),
    "Manu":   ("male",   157, False),
    "Nila":   ("female", 231, True),
    "Thara":  ("female", 229, True),
    "Kili":   ("female", 257, True),
    "Veena":  ("female", 270, True),
    "Vani":   ("female", 296, True),
}
EMOTIONS = ["neutral", "happy", "sad", "angry", "fearful", "surprised", "disgusted"]
INTENSITIES = ["slightly", "very", "extremely"]

# Spoken Malayalam with Mozhi runs at roughly this many syllables per second at speed 1.0.
SYLLABLES_PER_SEC = 5.0
MAX_TTS_SPEED = 1.2          # Mozhi's own pace control (cleanest way to go faster)
MAX_STRETCH = 1.2            # extra speed-up after synthesis (rubberband, no pitch change)


def load_json(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def run(cmd, **kw):
    """Run a command, raise with its stderr on failure."""
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(map(str, cmd))}\n{r.stderr[-3000:]}")
    return r.stdout


def slug(text):
    s = re.sub(r"[^A-Za-z0-9]+", "-", text).strip("-").lower()
    return s[:60] or "episode"


def ep_dir(name):
    d = EPISODES / name
    if not d.exists():
        raise SystemExit(f"No episode called '{name}'. Known: {', '.join(sorted(p.name for p in EPISODES.glob('*'))) or 'none'}")
    return d


def show_dir(show):
    return SHOWS / show


def load_show(show):
    return load_json(show_dir(show) / "show.json", {"title": show, "characters": {}})


def save_show(show, data):
    save_json(show_dir(show) / "show.json", data)


def parse_time(t):
    """'1:23.5' / '01:02:03' / '83.5' -> seconds."""
    parts = [float(p) for p in str(t).split(":")]
    s = 0.0
    for p in parts:
        s = s * 60 + p
    return s


def fmt_time(s):
    m, sec = divmod(max(0.0, s), 60)
    return f"{int(m)}:{sec:04.1f}"


def parse_ranges(text):
    """'0:00-1:30,22:10-23:40' -> [(0, 90), (1330, 1420)]"""
    out = []
    for part in (text or "").split(","):
        part = part.strip()
        if part:
            a, b = part.split("-")
            out.append((parse_time(a), parse_time(b)))
    return out


def in_ranges(t0, t1, ranges):
    return any(t0 < b and t1 > a for a, b in ranges)


# ---------------------------------------------------------------- Malayalam text
_CONS = "ക-ഹഺ"           # consonants
_VIRAMA = "്"
_IND_VOWELS = "അ-ഔൠൡ"


def ml_syllables(text):
    """Rough syllable (akshara) count for Malayalam script."""
    n = 0
    chars = list(text)
    for i, c in enumerate(chars):
        if re.match(f"[{_IND_VOWELS}]", c):
            n += 1
        elif re.match(f"[{_CONS}]", c):
            nxt = chars[i + 1] if i + 1 < len(chars) else ""
            nxt2 = chars[i + 2] if i + 2 < len(chars) else ""
            if nxt == _VIRAMA and re.match(f"[{_CONS}]", nxt2 or " "):
                continue            # first half of a conjunct
            n += 1
    # Latin words mixed in (code-mixing): ~1 syllable per 3 letters
    n += sum(max(1, len(w) // 3) for w in re.findall(r"[A-Za-z]+", text))
    return n


def line_windows(lines):
    """For each dubbable line, the time window the Malayalam audio may occupy.

    Starts where the original voice starts (detected speech onset, else subtitle start).
    May run past the subtitle end by up to 0.6 s, but never into the next line.
    """
    dub = [l for l in lines if l.get("dub", True)]
    dub.sort(key=lambda l: l["start"])
    out = {}
    for i, l in enumerate(dub):
        start = l.get("speech_start", l["start"])
        nxt = dub[i + 1]["start"] if i + 1 < len(dub) else 1e9
        if i + 1 < len(dub):
            nxt = dub[i + 1].get("speech_start", nxt)
        end = min(max(l["end"], l.get("speech_end", l["end"])) + 0.6, nxt - 0.08)
        end = max(end, start + 0.4)
        out[l["id"]] = (start, end)
    return out
