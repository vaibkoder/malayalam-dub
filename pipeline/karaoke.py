"""Three-row word-by-word karaoke subtitles (ASS), one column per Malayalam word:

        Meenu                     <- speaker name (character colour)
   നീ     എന്താ    ഇവിടെ   ചെയ്യുന്നേ?     <- Malayalam   (current word lights up)
   nee    enthaa   ivide   cheyyunne?      <- Manglish    (lights up with it)
   you    what     here    doing?          <- English     (lights up with it)
        What are you doing here?           <- original subtitle, small

Every word cell is placed at an exact position (measured with HarfBuzz using the same fonts
libass will use), so the three rows stay in columns. Long lines are split into pages that
change as the speech moves on. If two lines overlap in time, the second goes to the top.
"""
import struct

import uharfbuzz as hb

from .common import FONT_LATIN, FONT_LATIN_BOLD, FONT_ML

ML_FONT_NAME = "Noto Sans Malayalam"
LATIN_FONT_NAME = "Arial"

# Colours are &HAABBGGRR
WHITE = "&H00FFFFFF&"
SOFT = "&H00E6E6E6&"
GLOSS = "&H00F5D9A8&"        # pale blue
HIGHLIGHT = "&H0000D7FF&"    # gold
SENTENCE = "&H00CFCFCF&"
OUTLINE = "&H00101010&"


class Font:
    def __init__(self, path):
        blob = hb.Blob.from_file_path(path)
        self.face = hb.Face(blob)
        self.font = hb.Font(self.face)
        self.upem = self.face.upem
        os2 = self.face.reference_table("OS/2").data
        win_a, win_d = struct.unpack(">HH", bytes(os2[74:78]))
        ext = self.font.get_font_extents("ltr")
        # libass sizes a font so that (winAscent + winDescent) == font size
        self.box = (win_a + win_d) or (ext.ascender - ext.descender)

    def fs_for_em(self, em_px):
        """ASS font size that gives glyphs of em_px pixels."""
        return em_px * self.box / self.upem

    def width(self, text, fs):
        buf = hb.Buffer()
        buf.add_str(text)
        buf.guess_segment_properties()
        hb.shape(self.font, buf, {})
        adv = sum(p.x_advance for p in buf.glyph_positions)
        return adv * fs / self.box


def ass_time(t):
    t = max(0.0, t)
    cs = int(round(t * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def esc(text):
    return (text or "").replace("\\", "").replace("{", "(").replace("}", ")").replace("\n", " ")


def hex_to_ass(color, default=WHITE):
    if not color or not color.startswith("#") or len(color) != 7:
        return default
    r, g, b = color[1:3], color[3:5], color[5:7]
    return f"&H00{b}{g}{r}&".upper()


class KaraokeBuilder:
    def __init__(self, width, height, rows=("mg", "en")):
        """rows: which word rows to show, top to bottom, from "ml" (Malayalam script), "mg" (Manglish), "en"."""
        self.rows = tuple(rows)
        self.W, self.H = width, height
        k = height / 1080
        self.k = k
        self.ml = Font(FONT_ML)
        self.lat = Font(FONT_LATIN)
        self.latb = Font(FONT_LATIN_BOLD)
        self.fs_ml = self.ml.fs_for_em(50 * k)
        # without the Malayalam row, Manglish becomes the big main row
        self.fs_mg = self.latb.fs_for_em((33 if "ml" in self.rows else 44) * k)
        self.fs_en = self.lat.fs_for_em((30 if "ml" in self.rows else 33) * k)
        self.fs_sent = self.lat.fs_for_em(28 * k)
        self.fs_name = self.latb.fs_for_em(26 * k)
        self.gap = 30 * k
        self.max_w = width * 0.9
        self.events = []
        self.busy_bottom_until = -1.0
        self.bottom_events = []

    # ---------------------------------------------------------------- layout
    def _rows(self, top):
        """y positions (row box tops when top=True, bottoms otherwise) for name/ml/mg/en/sentence."""
        k = self.k
        # (row, box height, extra space after the row going downwards)
        size = {"ml": (self.fs_ml, -4 * k), "mg": (self.fs_mg, 0), "en": (self.fs_en, 0)}
        spec = [("name", self.fs_name, -2 * k)] + [(r, *size[r]) for r in self.rows]
        spec[-1] = (spec[-1][0], spec[-1][1], 12 * k)          # breathing room above the sentence
        spec.append(("sent", self.fs_sent, 0))
        out = {}
        if top:                       # \an8: y is the top of each row
            y = 26 * k
            for r, hgt, gap in spec:
                out[r] = y
                y += hgt + gap
            return out, 8
        y = self.H - 26 * k           # \an2: y is the bottom of each row
        for i in range(len(spec) - 1, -1, -1):
            r, hgt, _ = spec[i]
            out[r] = y
            above_gap = spec[i - 1][2] if i > 0 else 0
            y -= hgt + above_gap
        return out, 2

    def _columns(self, words):
        cols = []
        for w in words:
            meas = {"ml": lambda s: self.ml.width(s, self.fs_ml), "mg": lambda s: self.latb.width(s, self.fs_mg),
                    "en": lambda s: self.lat.width(s, self.fs_en)}
            cw = max(meas[r](w[r]) for r in self.rows) * 1.06
            cols.append(cw)
        return cols

    def _pages(self, words, cols):
        pages, cur, cur_w = [], [], 0.0
        for i, cw in enumerate(cols):
            add = cw + (self.gap if cur else 0)
            if cur and cur_w + add > self.max_w:
                pages.append(cur)
                cur, cur_w = [], 0.0
                add = cw
            cur.append(i)
            cur_w += add
        if cur:
            pages.append(cur)
        return pages

    def _ev(self, t0, t1, text, layer=1):
        if t1 - t0 >= 0.01:
            self.events.append([t0, t1, layer, text])

    # ---------------------------------------------------------------- public
    def add_line(self, words, start, end, speaker=None, speaker_color=None, sentence=None, speech_end=None):
        """words: [{ml, mg, en, start, end}] with absolute times (seconds).

        start/end: when the block is on screen; speech_end: when the voice actually stops.
        A line only goes to the top of the screen if two voices really overlap; if just the previous
        line's lingering display overlaps, that display is cut short instead.
        """
        if not words:
            return
        top = start < self.busy_bottom_until - 0.05
        first_new = len(self.events)
        if not top:
            self.busy_bottom_until = speech_end if speech_end is not None else end
            for i in self.bottom_events:
                ev = self.events[i]
                if ev[1] > start:
                    ev[1] = max(ev[0], start)
        ys, an = self._rows(top)
        cols = self._columns(words)
        pages = self._pages(words, cols)
        k = self.k
        for pi, idx in enumerate(pages):
            p0 = start if pi == 0 else words[idx[0]]["start"]
            p1 = end if pi == len(pages) - 1 else words[pages[pi + 1][0]]["start"]
            total = sum(cols[i] for i in idx) + self.gap * (len(idx) - 1)
            x = (self.W - total) / 2
            # dark see-through panel behind the block so it reads on bright scenes
            sent_w = self.lat.width(sentence or "", self.fs_sent)
            bw = max(total, sent_w) + 50 * k
            if top:
                by0, by1 = ys["name"] - 8 * k, ys["sent"] + self.fs_sent + 8 * k
            else:
                by0, by1 = ys["name"] - self.fs_name - 8 * k, ys["sent"] + 8 * k
            bx0 = (self.W - bw) / 2
            self._ev(p0, p1, f"{{\\an7\\pos({bx0:.0f},{by0:.0f})\\p1\\bord0\\shad0\\c&H000000&\\1a&H78&}}"
                             f"m 0 0 l {bw:.0f} 0 {bw:.0f} {by1 - by0:.0f} 0 {by1 - by0:.0f}{{\\p0}}", layer=0)
            if speaker:
                self._ev(p0, p1, f"{{\\an{an - 1 if an == 2 else 7}\\pos({x:.0f},{ys['name']:.0f})\\fn{LATIN_FONT_NAME}\\b1"
                                 f"\\fs{self.fs_name:.1f}\\c{speaker_color or WHITE}\\3c{OUTLINE}\\bord{2.5 * k:.1f}"
                                 f"\\shad0}}{esc(speaker)}")
            if sentence:
                self._ev(p0, p1, f"{{\\an{an}\\pos({self.W / 2:.0f},{ys['sent']:.0f})\\fn{LATIN_FONT_NAME}\\i1"
                                 f"\\fs{self.fs_sent:.1f}\\c{SENTENCE}\\3c{OUTLINE}\\bord{2 * k:.1f}\\shad0}}"
                                 f"{esc(sentence)}")
            for j, i in enumerate(idx):
                cx = x + cols[i] / 2
                x += cols[i] + self.gap
                w = words[i]
                # highlight runs from this word's start until the next word starts
                h0 = max(p0, w["start"])
                nxt = words[i + 1]["start"] if i + 1 < len(words) else w["end"] + 0.25
                h1 = min(p1, max(w["end"], nxt))
                styles = {"ml": (ML_FONT_NAME, self.fs_ml, WHITE, 0),
                          "mg": (LATIN_FONT_NAME, self.fs_mg, SOFT if "ml" in self.rows else WHITE, 1),
                          "en": (LATIN_FONT_NAME, self.fs_en, GLOSS, 0)}
                for row in self.rows:
                    font, fs, base, bold = styles[row]
                    txt = esc(w[row])
                    if not txt:
                        continue
                    pre = (f"{{\\an{an}\\pos({cx:.0f},{ys[row]:.0f})\\fn{font}\\fs{fs:.1f}\\b{bold}"
                           f"\\3c{OUTLINE}\\bord{2.6 * k:.1f}\\shad{1 * k:.1f}")
                    self._ev(p0, h0, f"{pre}\\c{base}}}{txt}")
                    self._ev(h0, h1, f"{pre}\\c{HIGHLIGHT}\\bord{3.4 * k:.1f}}}{txt}", layer=2)
                    self._ev(h1, p1, f"{pre}\\c{base}}}{txt}")
        if not top:
            self.bottom_events = list(range(first_new, len(self.events)))

    def write(self, path):
        head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {self.W}
PlayResY: {self.H}
WrapStyle: 2
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{LATIN_FONT_NAME},{self.fs_mg:.0f},&H00FFFFFF,&H000000FF,&H00101010,&H80000000,0,0,0,0,100,100,0,0,1,2,1,2,10,10,10,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
        rows = [f"Dialogue: {layer},{ass_time(a)},{ass_time(b)},Default,,0,0,0,,{text}"
                for a, b, layer, text in sorted(self.events, key=lambda e: (e[0], e[2])) if b - a >= 0.01]
        with open(path, "w", encoding="utf-8") as f:
            f.write(head + "\n".join(rows) + "\n")
