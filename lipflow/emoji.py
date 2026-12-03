"""Emoji from a smile or frown held while dictating."""
from __future__ import annotations

import re

import numpy as np

# MediaPipe face_blendshapes output order
BLENDSHAPES = [
    "_neutral", "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight", "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft",
    "eyeLookDownRight", "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight", "eyeLookUpLeft",
    "eyeLookUpRight", "eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight", "jawForward", "jawLeft",
    "jawOpen", "jawRight", "mouthClose", "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft", "mouthFrownRight",
    "mouthFunnel", "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight", "mouthPressLeft", "mouthPressRight",
    "mouthPucker", "mouthRight", "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
    "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight", "mouthUpperUpLeft",
    "mouthUpperUpRight", "noseSneerLeft", "noseSneerRight",
]
_I = {n: i for i, n in enumerate(BLENDSHAPES)}

HOLD_SECONDS = 0.4
GAP_SECONDS = 0.15  # blinks, tracking hiccups
# corner_drop measured on one face: ~0.01 at rest, ~0.06 frowning, while
# browDown and mouthFrown stayed at 0.
FROWN_DROP = 0.035


def label(b: "np.ndarray | None", drop: "float | None" = None) -> "str | None":
    if b is None:
        return None
    g = lambda n: float(b[_I[n]])
    both = lambda n: (g(n + "Left") + g(n + "Right")) / 2
    smile, jaw = both("mouthSmile"), g("jawOpen")
    if smile > 0.5 and jaw > 0.25:
        return "😄"
    if smile > 0.45:
        return "😊"
    turned_down = drop is not None and drop > FROWN_DROP and jaw < 0.3
    if smile < 0.2 and (turned_down or both("browDown") > 0.45 or both("mouthFrown") > 0.25):
        return "🙁"
    return None


def held_faces(ts: list[float], blend: list, drop: "list | None" = None) -> list[str]:
    n = min(len(ts), len(blend), len(drop) if drop else len(blend))
    drop = drop or [None] * n
    faces, cur, start, last = [], None, 0.0, 0.0
    for t, b, d in zip(ts[:n], blend[:n], drop[:n]):
        lab = label(b, d)
        if lab is not None and lab == cur and t - last <= GAP_SECONDS:
            last = t
            continue
        if lab is None and cur is not None and t - last <= GAP_SECONDS:
            continue
        if cur is not None and last - start >= HOLD_SECONDS:
            faces.append(cur)
        cur, start, last = lab, t, t
    if cur is not None and last - start >= HOLD_SECONDS:
        faces.append(cur)
    out = []
    for f in faces:  # a smile widening into a grin is one 😄
        if out and (f == out[-1] or {f, out[-1]} == {"😊", "😄"}):
            out[-1] = "😄" if "😄" in (f, out[-1]) else f
        else:
            out.append(f)
    return out


def add_emoji(text: str, faces: list[str]) -> str:
    if not faces:
        return text
    text = re.sub(r"\.$", "", text.strip())
    return f"{text} {''.join(faces)}".strip()


def faces_of(rec) -> list[str]:
    blend = getattr(rec, "blend", None)
    if not blend:
        return []
    try:
        return held_faces(rec.ts, blend, getattr(rec, "corner_drop", None))
    except Exception as e:  # never lose a dictation over an emoji
        print(f"[lipflow] emoji failed: {e}")
        return []
