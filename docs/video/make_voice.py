"""Offline voice-over: one WAV clip per narration sentence, with the Piper neural voice.

    python docs/video/make_voice.py <lines.tsv> <clips_dir> <voice.onnx> [length_scale]

`lines.tsv` is the output of `visual-explainer-video deck.html --lines` (id <TAB> text).
Nothing is sent to an online service. Existing clips are kept, so only edited lines are redone.
"""

import sys
import wave
from pathlib import Path

from piper import PiperVoice, SynthesisConfig

lines, out, model = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
scale = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
out.mkdir(parents=True, exist_ok=True)
voice = PiperVoice.load(model)
cfg = SynthesisConfig(length_scale=scale)
SAY = {"kWh": "kilowatt hours", "A I Act": "A.I. Act"}
n = total = 0
for row in lines.read_text(encoding="utf-8").splitlines():
    if "\t" not in row:
        continue
    cid, text = row.split("\t", 1)
    dst = out / f"{cid}.wav"
    if not dst.exists():
        for a, b in SAY.items():
            text = text.replace(a, b)
        tmp = dst.with_suffix(".tmp")
        with wave.open(str(tmp), "wb") as w:
            voice.synthesize_wav(text, w, syn_config=cfg)
        tmp.rename(dst)
        n += 1
    with wave.open(str(dst), "rb") as w:
        total += w.getnframes() / w.getframerate()
print(f"{n} new clips, speech {total / 60:.2f} min in {out}")
