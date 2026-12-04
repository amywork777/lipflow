"""Write the 38 benchmark sentences for the Swift end-to-end check, plus the Python app's answers.

Usage (repo root, the app's own env):
    uv run python native/export/dump_bench.py OUTDIR [--beam 4] [--device cpu]

Writes:
    OUTDIR/NN.u8      the sentence's mouth crops, raw uint8, T x 96 x 96, row-major (frame, y, x)
    OUTDIR/bench.json a list, one entry per sentence:
        {"file": "NN.u8", "frames": T, "text": reference transcript (UPPERCASE),
         "nbest": LipReader.beam_search(enc, nbest=5) with beam 4, personal=False (list of str),
         "video": the source video, relative to the repo root (e.g. samples/2016-03-12.mov),
         "start": s, "end": s (the clip's span in the video, as lipflow/bench.py cut it)}

`check_coreml.py` and LipflowKit's `lipflow-bench` read the same folder (their "nbest" is the PyTorch
reference they compare against); `lipflow-video-bench` also re-reads each clip from "video" between
"start" and "end" to compare Vision landmarks with MediaPipe's.
The encoder runs on the CPU by default so the n-best does not depend on the machine's GPU.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outdir")
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--device", default="cpu", help="encoder device (default cpu, for reproducible n-best)")
    args = ap.parse_args()

    from lipflow.bench import SAMPLES, build
    from lipflow.vsr import LipReader

    os.makedirs(args.outdir, exist_ok=True)
    items = build()
    reader = LipReader(device=args.device, beam_size=args.beam, personal=False)
    out = []
    t0 = time.time()
    for i, it in enumerate(items):
        rois = np.ascontiguousarray(it["rois"], dtype=np.uint8)
        assert rois.ndim == 3 and rois.shape[1:] == (96, 96), rois.shape
        name = f"{i:02d}.u8"
        rois.tofile(os.path.join(args.outdir, name))
        nbest = reader.beam_search(reader.encode(rois), nbest=5)
        out.append({"file": name, "frames": int(rois.shape[0]), "text": str(it["text"]), "nbest": nbest,
                    "video": os.path.relpath(os.path.join(SAMPLES, f"{it['video']}.mov"), ROOT),
                    "start": float(it["start"]), "end": float(it["end"])})
        print(f"[{i + 1}/{len(items)}] {nbest[0]}", flush=True)
    with open(os.path.join(args.outdir, "bench.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"{len(out)} sentences -> {args.outdir} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
