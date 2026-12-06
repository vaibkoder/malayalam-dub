"""Check Malayalam forced alignment on a voice sample (run tools.voice_probe first).

  envs/audio/bin/python -m tools.align_probe
"""
import torch, time
from pipeline.common import ROOT
from ctc_forced_aligner import (load_audio, load_alignment_model, generate_emissions,
    preprocess_text, get_alignments, get_spans, postprocess_results)
dev = "cpu"
t=time.time()
model, tok = load_alignment_model(dev, dtype=torch.float32)
print("load", round(time.time()-t,1))
text = "നീ എന്താ ഇവിടെ ചെയ്യുന്നേ? വേഗം വാ, നമുക്ക് പോകാം!"
wav = load_audio(str(ROOT / "examples/voices/Thara.wav"), model.dtype, model.device)
t=time.time()
em, stride = generate_emissions(model, wav, batch_size=4)
tokens_starred, text_starred = preprocess_text(text, romanize=True, language="mal")
segs, scores, blank = get_alignments(em, tokens_starred, tok)
spans = get_spans(tokens_starred, segs, blank)
words = postprocess_results(text_starred, spans, stride, scores)
print("align", round(time.time()-t,2))
for w in words: print(w)
