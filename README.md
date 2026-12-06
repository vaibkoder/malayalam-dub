# Malayalam Dub

A local pipeline that turns an anime episode and its English subtitles into a **Malayalam dub** with
**word-by-word karaoke subtitles**. It's built for learning spoken Malayalam: every word lights up as it is
spoken, with its Manglish spelling and an English gloss underneath.

![Karaoke subtitles: Malayalam script, Manglish and a word-by-word English gloss, with the spoken word highlighted](docs/karaoke.png)

*Frames from the synthetic test episode (test-pattern video, synthetic voices).*

Everything except the translation runs on an Apple Silicon Mac. The translation step writes prompts for an LLM
(Gemini, in copy-paste mode), then parses and checks the replies.

## What it does

```mermaid
flowchart LR
    V[Video + English subs] --> P[prep<br/>separate voices · read subs<br/>time · pitch · loudness<br/>cluster speakers]
    P --> N[name<br/>label voices<br/>→ voice library]
    N --> G[gemini<br/>prompts with cast,<br/>timing & syllable budgets]
    G --> I[ingest<br/>parse + validate replies]
    I --> T[tts<br/>Mozhi voices<br/>+ emotion tags]
    T --> C[crop<br/>carrier-phrase trim]
    C --> F[finish<br/>fit · prosody transfer<br/>align words · karaoke · mix]
    F --> O[MKV: Malayalam + Japanese audio,<br/>karaoke + original subs]
```

| Stage | What happens | Main tools |
|---|---|---|
| `prep` | Pulls out the Japanese audio and splits voices from music and effects. Reads the subtitles, measures when each line's speech actually starts and ends, how loud it is and how high it is, then groups lines by speaker. | BS-RoFormer (mlx-audio-separator), librosa pYIN, WeSpeaker embeddings (pyannote), SciPy hierarchical clustering |
| `name` | You name the speaker clusters. Their voice prints go into a per-show library, so later episodes recognise those characters automatically. | NumPy |
| `gemini` | Builds translation prompts with the character sheet, the full episode script, each line's speaking time and a **syllable budget**, so the Malayalam fits its time slot. | — |
| `ingest` | Parses the replies and checks the script and the ML/Manglish/English word counts. Writes a fix-up prompt for anything missing or malformed. | regex |
| `tts` | Speaks each line with the character's voice, pace and emotion, and retries faster when a line runs long. Lines whose text hasn't changed are skipped (cached by hash). | Mozhi-TTS (Kokoro / StyleTTS2) |
| `crop` | Trims the lead-in phrase off short lines (see below) at the quietest point of the comma pause. | CTC forced alignment (MMS) |
| `finish` | Fits each line to its slot, transfers the original actor's prosody, aligns every word, lays out the karaoke subtitles, mixes over the original music and effects, and packages the episode. | rubberband, Praat PSOLA (parselmouth), HarfBuzz, libass, ffmpeg |

## Interesting problems

**Speaker identification without labels.** Anime voices change a lot between calm and shouting, so lines are
clustered with average-linkage cosine distance on WeSpeaker embeddings, using only lines over 1 s long. Short
lines then join the nearest cluster if they're similar enough. Clusters are matched against a per-show voice
library that grows with each episode you name.

**Fitting Malayalam into Japanese timing.** Each line's window comes from the detected speech start, not the
subtitle timestamp, and it can run on a little but never into the next line. The prompt gives the LLM a
syllable budget for each window, based on a rough count of Malayalam aksharas. Anything still too long is first
re-synthesised faster, then time-stretched up to 1.2× without pitch change. Lines that still don't fit go into a
`--shorten` prompt.

**Short lines sound stilted (carrier phrases).** Mozhi picks its style vector by input length, so 1–2 word lines
get the weakest style. Short lines are spoken after a lead-in phrase in the same sentence
(`<lead-in>, <line>`). Forced alignment then finds the boundary, and the cut goes in the quietest 5 ms frame of
the comma pause, with a short fade-in.

**Prosody transfer across languages.** The TTS can't hear the Japanese performance. The words differ, so the
melody can't be copied directly. Instead, each Japanese line is measured *relative to that character's usual
voice*: pitch level, pitch range, coarse 5-segment contour, and where it gets loud. The Malayalam line is reshaped
the same way through Praat's pitch-tier manipulation and a gentle gain envelope. A shout in the original becomes
higher, wider and louder in the dub.

**Column-aligned three-row karaoke.** Every word cell is measured with HarfBuzz using the same fonts and size
maths as libass, so the Malayalam, Manglish and English rows stay in columns. Long lines turn into pages as the
speech moves on. When two voices really overlap, the second line moves to the top of the screen.

**Two Python environments.** Mozhi pins older `torch`/`numpy` than pyannote and the aligner need. The `dub`
launcher runs each stage in the right environment. `pipeline/common.py` uses only the standard library, so both
environments can import it.

## Setup

Requires an Apple Silicon Mac (MLX separation, VideoToolbox encoding), [Homebrew](https://brew.sh) and
[uv](https://docs.astral.sh/uv/).

```bash
./setup.sh
```

This installs `ffmpeg-full` (with libass), `rubberband` and Noto Sans Malayalam, then creates `envs/audio` and
`envs/tts`. The separation and alignment models download on first use.

The Mozhi voice model is gated on Hugging Face. Accept its terms once at
[huggingface.co/nuhmanpk/mozhi-tts-v1](https://huggingface.co/nuhmanpk/mozhi-tts-v1), then run `hf auth login`
(or set `HF_TOKEN`). To use a model folder you already have, set `MOZHI_MODEL=/path/to/folder`.

You can also override tool and font paths with `FFMPEG`, `FFPROBE`, `DUB_FONT_ML`, `DUB_FONT_LATIN` and
`DUB_FONT_LATIN_BOLD`.

## Try it on the synthetic episode

```bash
envs/tts/bin/python -m tools.make_fake_episode        # 30 s, two voices, music, English .srt
./dub prep examples/fake/fake_episode.mkv examples/fake/fake.srt --show example --name fake
./dub name fake SPK_01=Arjun SPK_02=Meenu
./dub gemini fake          # → episodes/fake/gemini/01_prompt.txt
#   paste into an LLM, save the answer as episodes/fake/gemini/01_reply.txt
./dub ingest fake
./dub render fake --range=0:00-0:29 --rows=ml,mg,en
```

[`docs/example/`](docs/example) has the prompt this generates and a reply, so you can see the format without
running anything.

## Your own episode

```bash
./dub prep VIDEO.mkv SUBS.en.srt --show myshow --keep 0:00-1:30,22:10-23:40   # keep OP/ED untouched
./dub name EP SPK_01=Alice SPK_02=Bob SPK_05=Extra
./dub gemini EP && ./dub ingest EP
./dub render EP --range=3:00-5:00     # quick preview with subtitles burned in
./dub render EP                       # full episode → episodes/EP/out/EP.ml.mkv
./dub gemini EP --shorten             # if some lines were too long for their slot
```

Describe the cast in `shows/<show>/show.json` (see [`shows/example`](shows/example/show.json)). Each character
gets a short description and speaking style for the translator, plus a Mozhi voice, pitch shift, pace, subtitle
colour and prosody strength.

## Layout

```
dub                     launcher: runs each stage in the right environment
pipeline/
  prep.py  name.py  gemini.py  ingest.py  tts.py  crop.py  finish.py
  prosody.py            pitch/contour/stress transfer (Praat)
  karaoke.py            three-row ASS karaoke layout (HarfBuzz)
  common.py             shared paths, timing windows, Malayalam syllable count
tools/                  synthetic test episode, voice/alignment probes, prosody A/B page
shows/example/          example cast file
docs/                   screenshot and example prompt/reply
```

## Credits

- [Mozhi-TTS](https://huggingface.co/nuhmanpk/mozhi-tts) by Nuhman PK: Malayalam voices (see its model card for licence terms)
- [BS-RoFormer](https://github.com/lucidrains/BS-RoFormer) via [mlx-audio-separator](https://pypi.org/project/mlx-audio-separator/): vocal separation
- [pyannote.audio](https://github.com/pyannote/pyannote-audio) / WeSpeaker: speaker embeddings
- [ctc-forced-aligner](https://github.com/MahmoudAshraf97/ctc-forced-aligner) (MMS): word timing
- [Parselmouth](https://github.com/YannickJadoul/Parselmouth) (Praat), [Rubber Band](https://breakfastquay.com/rubberband/), [HarfBuzz](https://harfbuzz.github.io/), [libass](https://github.com/libass/libass), [FFmpeg](https://ffmpeg.org/)

## Note

This is a personal language-learning project. No video, subtitles, audio or voice prints are included. Use it
only with media you have the rights to. Generated voices are synthetic.

## License

[MIT](LICENSE) for the code in this repository. The models and libraries above keep their own licences.
