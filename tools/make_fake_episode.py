"""Builds a 30 s fake 'episode' (two voices + music + English subs) to test the pipeline end to end.

  envs/tts/bin/python -m tools.make_fake_episode      → examples/fake/fake_episode.mkv + fake.srt
"""
import os
import subprocess
import numpy as np, soundfile as sf, mozhi_tts
from pipeline.common import FFMPEG, ROOT
OUT = ROOT / "examples" / "fake"
OUT.mkdir(parents=True, exist_ok=True)
tts = mozhi_tts.load(model=os.environ.get("MOZHI_MODEL", "full"), threads=6)
SR = 24000
script = [  # start, voice, stand-in "original" speech, English subtitle
 (1.0, "Arjun", "ഹേയ്! നീ ഇവിടെ എന്ത് ചെയ്യുന്നു?", "Hey! What are you doing here?"),
 (4.2, "Veena", "അതേ ചോദ്യം എനിക്കും ചോദിക്കാമല്ലോ.", "I could ask you the same thing."),
 (7.6, "Arjun", "ഈ കാട് അപകടമാണ്. വീട്ടിൽ പോ.", "This forest is dangerous. Go home."),
 (11.0, "Veena", "എനിക്ക് ഒന്നിനെയും പേടിയില്ല!", "I'm not scared of anything!"),
 (14.2, "Arjun", "നീ ഒരു വിചിത്ര കുട്ടി തന്നെ.", "You're a strange kid, you know that?"),
 (17.8, "Veena", "എന്റെ പേര് മീനു. നിന്റെ പേരോ?", "My name is Meenu. What's yours?"),
 (21.4, "Arjun", "അർജുൻ. വാ, നമുക്ക് പോകാം.", "Arjun. Come on, let's go."),
 (24.8, "Veena", "എന്നെ കാത്തു നിൽക്ക്!", "Wait for me!"),
]
total = 29.0
voice = np.zeros(int(total*SR), np.float32)
srt = []
def ts(t):
    ms=int(round(t*1000)); h,ms=divmod(ms,3600000); m,ms=divmod(ms,60000); s,ms=divmod(ms,1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
for i,(t0,v,ml,en) in enumerate(script,1):
    a,_ = tts(ml, voice=v); a=np.asarray(a,np.float32)
    s=int(t0*SR); voice[s:s+len(a)] += a[:len(voice)-s]
    srt.append(f"{i}\n{ts(t0)} --> {ts(t0+len(a)/SR+0.2)}\n{en}\n")
t = np.arange(len(voice))/SR
music = 0.06*(np.sin(2*np.pi*220*t)+0.6*np.sin(2*np.pi*277*t)+0.5*np.sin(2*np.pi*330*t))*(0.6+0.4*np.sin(2*np.pi*0.25*t))
for k in range(0,int(total),3):   # a 'sound effect' thump every 3 s
    s=int((k+0.5)*SR); n=int(0.15*SR); music[s:s+n]+=0.3*np.random.randn(n)*np.exp(-np.linspace(0,8,n))
mix = np.stack([voice*0.8+music, voice*0.8+music],1)
sf.write(OUT / "audio.wav", mix, SR)
(OUT / "fake.srt").write_text("\n".join(srt), encoding="utf-8")
subprocess.run([FFMPEG,"-y","-v","error","-f","lavfi","-i",f"testsrc2=size=1920x1080:rate=24:duration={total}",
  "-i",str(OUT / "audio.wav"),"-map","0:v","-map","1:a","-c:v","h264_videotoolbox","-b:v","3M","-c:a","aac","-metadata:s:a:0","language=jpn",
  str(OUT / "fake_episode.mkv")],check=True)
print("ok →", OUT)
