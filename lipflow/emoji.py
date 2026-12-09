"""Emoji from a smile or frown held while dictating."""
from __future__ import annotations

import re
from typing import NamedTuple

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

SMILE, GRIN, FROWN = "😊", "😄", "🙁"
HOLD_SECONDS = 0.4
GAP_SECONDS = 0.15  # blinks, tracking hiccups
# corner_drop measured on one face: ~0.01 at rest, ~0.06 frowning, while
# browDown and mouthFrown stayed at 0.
FROWN_DROP = 0.035
# Speech is where mouth_open varies this much over SPEECH_WINDOW, the same bar clip_problem uses.
SPEECH_STD = 0.012
SPEECH_WINDOW = 0.3
# A face that ends this close to the end of the speech goes at the end of the text.
END_SLACK = 0.85


class Face(NamedTuple):
    emoji: str
    start: float
    end: float


def label(b: "np.ndarray | None", drop: "float | None" = None) -> "str | None":
    if b is None:
        return None

    def both(name):
        return (b[_I[name + "Left"]] + b[_I[name + "Right"]]) / 2

    smile, jaw = both("mouthSmile"), b[_I["jawOpen"]]
    if smile > 0.5 and jaw > 0.25:
        return GRIN
    if smile > 0.45:
        return SMILE
    turned_down = drop is not None and drop > FROWN_DROP and jaw < 0.3
    if smile < 0.2 and (turned_down or both("browDown") > 0.45 or both("mouthFrown") > 0.25):
        return FROWN
    return None


def held_faces(ts: list[float], blend: list, drop: "list | None" = None) -> list[Face]:
    """Faces held at least HOLD_SECONDS, in order, bridging gaps up to GAP_SECONDS."""
    drop = drop or [None] * len(ts)
    held, cur, start, last = [], None, 0.0, 0.0

    def close():
        if cur is not None and last - start >= HOLD_SECONDS:
            held.append(Face(cur, start, last))

    for t, b, d in zip(ts, blend, drop):
        lab = label(b, d)
        if cur is not None and t - last <= GAP_SECONDS and lab in (cur, None):
            if lab == cur:
                last = t
            continue
        close()
        cur, start, last = lab, t, t
    close()

    out: list[Face] = []
    for f in held:  # a smile widening straight into a grin is one 😄
        prev = out[-1] if out else None
        if prev and f.start - prev.end <= 2 * GAP_SECONDS and {f.emoji, prev.emoji} <= {SMILE, GRIN}:
            out[-1] = Face(GRIN if GRIN in (f.emoji, prev.emoji) else SMILE, prev.start, f.end)
        else:
            out.append(f)
    return out


def speech_span(ts: list[float], mouth_open: list[float]) -> "tuple[float, float] | None":
    """First and last moment the lips were moving."""
    m = np.asarray(mouth_open, dtype=np.float32)
    t = np.asarray(ts, dtype=np.float64)
    if len(m) < 2:
        return None
    moving = [i for i in range(len(m))
              if np.std(m[(t >= t[i] - SPEECH_WINDOW / 2) & (t <= t[i] + SPEECH_WINDOW / 2)]) >= SPEECH_STD]
    return (float(t[moving[0]]), float(t[moving[-1]])) if moving else None


def place(faces: list[Face], span: "tuple[float, float] | None") -> list[tuple[str, "float | None"]]:
    """Each face as (emoji, fraction of the speech said by then), or None for the end of the text."""
    out = []
    for f in faces:
        at = None
        if span and span[1] > span[0]:
            frac = (f.end - span[0]) / (span[1] - span[0])
            at = frac if 0 < frac < END_SLACK else None  # a face before or after speaking ends the text
        out.append((f.emoji, at))
    return out


def add_emoji(text: str, faces: list[tuple[str, "float | None"]]) -> str:
    """Put each emoji after the word that was being said when the face ended."""
    if not faces:
        return text
    words = list(re.finditer(r"\S+", text))
    if not words:
        return "".join(e for e, _ in faces)
    # Words take roughly as long to say as they are long.
    ends = np.array([w.end() for w in words], dtype=np.float64) / words[-1].end()
    after: dict[int, str] = {}
    for e, at in faces:
        i = len(words) - 1 if at is None else int(np.argmin(np.abs(ends - at)))
        after[i] = after.get(i, "") + e
    for i in sorted(after, reverse=True):
        w = words[i]
        word = re.sub(r"\.$", "", w.group())
        text = text[:w.start()] + word + " " + after[i] + text[w.end():]
    return text.rstrip()


def faces_of(rec) -> list[tuple[str, "float | None"]]:
    if not rec.blend:
        return []
    try:
        n = min(len(rec.ts), len(rec.blend), len(rec.corner_drop), len(rec.mouth_open))
        faces = held_faces(rec.ts[:n], rec.blend[:n], rec.corner_drop[:n])
        return place(faces, speech_span(rec.ts[:n], rec.mouth_open[:n]) if faces else None)
    except Exception as e:  # never lose a dictation over an emoji
        print(f"[lipflow] emoji failed: {e}")
        return []
