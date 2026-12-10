"""Mouth-crop fixtures: `lipflow.face.mouth_rois` (and `LipReader.resample`) on synthetic frames.

Run from the repo root with the app's env:
    .venv/bin/python native/LipflowKit/Tests/LipflowKitTests/Fixtures/gen_crops.py

Writes crops.json (cases: frames as procedural-texture parameters, anchors, optional timestamps)
and crops_<case>.u8 (the expected T x 96 x 96 uint8 crops). The frames are a smooth integer
texture (`texture` below, reimplemented in the Swift test) so they need not be stored, and a
1/32-pixel sampling difference changes a pixel by at most ~0.5 grey level.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))
sys.path.insert(0, ROOT)

from lipflow.face import STABLE_REFERENCE, mouth_rois  # noqa: E402
from lipflow.vsr import LipReader  # noqa: E402


def texture(w, h, seed):
    """Two triangle waves (slopes <= ~17 grey levels per pixel), averaged. Integer arithmetic only."""
    y, x = np.mgrid[0:h, 0:w].astype(np.int64)
    t1 = x + 2 * y + 3 * seed
    t2 = 3 * x - y + 5 * seed
    a = np.abs(np.mod(t1, 64) - 32) * 510 // 64
    b = np.abs(np.mod(t2, 90) - 45) * 510 // 90
    return ((a + b) // 2).astype(np.uint8)


def make_case(rng, n, missing, outlier_frames, offset, size):
    frames, anchors = [], []
    w, h = size
    centre = np.array([offset[0] + w / 2, offset[1] + h / 2])
    ang0, s0 = rng.uniform(-0.25, 0.25), rng.uniform(0.6, 1.3)
    for i in range(n):
        ang = ang0 + 0.02 * np.sin(i)
        s = s0 * (1 + 0.01 * np.cos(i))
        R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]]) * s
        pts = (STABLE_REFERENCE - STABLE_REFERENCE.mean(0)) @ R.T + centre + rng.normal(0, 1.5, 2)
        pts = pts + rng.normal(0, 0.7, (4, 2))
        if i in outlier_frames:
            pts[rng.integers(4)] += rng.normal(0, 25, 2)
        frames.append({"width": w, "height": h, "originX": offset[0], "originY": offset[1], "seed": i})
        anchors.append(None if i in missing else pts.astype(np.float32))
    return frames, anchors


def main():
    rng = np.random.default_rng(20261203)
    cases = []
    # start/stop: only those frames' patches are stored (computed from every frame's anchors)
    specs = [
        dict(name="window", n=16, missing={2, 6, 7, 11}, outliers={5, 9}, offset=(310, 140), size=(230, 250),
             times=False, start=4, stop=8),
        dict(name="edges", n=5, missing={0, 4}, outliers={2}, offset=(41, 77), size=(260, 240), times=False),
        dict(name="resampled", n=6, missing={5}, outliers={3}, offset=(0, 0), size=(300, 280), times=True),
        dict(name="small_face", n=2, missing=set(), outliers=set(), offset=(500, 60), size=(120, 130), times=False),
    ]
    for spec in specs:
        frames, anchors = make_case(rng, spec["n"], spec["missing"], spec["outliers"], spec["offset"], spec["size"])
        if spec["name"] == "small_face":  # a small face: upscaled into the reference frame
            anchors = [None if a is None else ((a - a.mean(0)) * 0.45 + a.mean(0)).astype(np.float32) for a in anchors]
        imgs = [(texture(f["width"], f["height"], f["seed"]), (f["originX"], f["originY"])) for f in frames]
        case = {"name": spec["name"], "frames": frames,
                "anchors": [None if a is None else [[float(v) for v in p] for p in a] for a in anchors]}
        if spec["times"]:
            ts = np.cumsum(rng.uniform(0.025, 0.045, spec["n"])) + 12.3
            ts = [float(t) for t in ts]
            idx = LipReader.resample(ts, len(ts))
            case["times"] = ts
            case["indices"] = [int(i) for i in idx]
            rois = mouth_rois([imgs[i] for i in idx], [anchors[i] for i in idx])
        else:
            start, stop = spec.get("start", 0), spec.get("stop", len(imgs))
            case["start"], case["stop"] = start, stop
            rois = mouth_rois(imgs, anchors, start=start, stop=stop)
        name = f"crops_{spec['name']}.u8"
        np.ascontiguousarray(rois, dtype=np.uint8).tofile(os.path.join(HERE, name))
        case["crops"] = name
        case["count"] = int(rois.shape[0])
        cases.append(case)
    with open(os.path.join(HERE, "crops.json"), "w") as f:
        json.dump({"cases": cases}, f, indent=1)
    print("wrote", [(c["name"], c["count"]) for c in cases])


if __name__ == "__main__":
    main()
