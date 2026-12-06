"""Speak one test sentence with every Mozhi voice (timing + samples in examples/voices/).

  envs/tts/bin/python -m tools.voice_probe
"""
import os, time, mozhi_tts, inspect
from pipeline.common import ROOT
OUT = ROOT / "examples" / "voices"; OUT.mkdir(parents=True, exist_ok=True)
t=time.time(); tts = mozhi_tts.load(model=os.environ.get("MOZHI_MODEL", "full"), threads=4); print("load", round(time.time()-t,1))
print(inspect.signature(tts.__call__))
line = "നീ എന്താ ഇവിടെ ചെയ്യുന്നേ? വേഗം വാ, നമുക്ക് പോകാം!"
for v in ["Thara","Nila","Vani","Veena","Kili","Arjun","Vishnu","Sooraj","Kannan","Manu"]:
    t=time.time(); a,sr = tts(line, voice=v); dt=time.time()-t
    mozhi_tts.save(a,sr,str(OUT / f"{v}.wav")); print(v, round(len(a)/sr,2),"s audio", round(dt,2),"s compute")
