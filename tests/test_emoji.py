import numpy as np

from lipflow.emoji import BLENDSHAPES, add_emoji, held_faces, label


def face(**scores):
    b = np.zeros(len(BLENDSHAPES), np.float32)
    for k, v in scores.items():
        b[BLENDSHAPES.index(k)] = v
    return b


SMILE = face(mouthSmileLeft=0.7, mouthSmileRight=0.7)
GRIN = face(mouthSmileLeft=0.8, mouthSmileRight=0.8, jawOpen=0.5)
SCOWL = face(browDownLeft=0.6, browDownRight=0.6)
TALK = face(jawOpen=0.3)


def test_labels():
    assert label(None) is None
    assert label(face()) is None
    assert label(TALK) is None
    assert label(SMILE) == "😊"
    assert label(GRIN) == "😄"
    assert label(SCOWL) == "🙁"
    assert label(face(mouthFrownLeft=0.4, mouthFrownRight=0.4)) == "🙁"
    assert label(face(), drop=0.06) == "🙁"
    assert label(face(), drop=0.01) is None
    assert label(TALK, drop=-0.05) is None
    assert label(face(jawOpen=0.5), drop=0.06) is None
    assert label(SMILE, drop=0.06) == "😊"
    assert label(face(mouthPucker=0.9)) is None
    assert label(face(eyeBlinkLeft=0.9)) is None
    assert label(face(jawOpen=0.7, browInnerUp=0.7)) is None


def clip(*parts, fps=25):
    """parts: (seconds, blendshapes) segments, played back to back."""
    ts, blend, t = [], [], 0.0
    for secs, b in parts:
        for _ in range(int(secs * fps)):
            ts.append(t)
            blend.append(b)
            t += 1 / fps
    return ts, blend


def test_held_faces_need_a_hold():
    assert held_faces(*clip((1.0, TALK), (0.2, SMILE), (1.0, TALK))) == []
    assert held_faces(*clip((1.0, TALK), (0.8, SMILE))) == ["😊"]
    assert held_faces(*clip((0.6, SMILE), (0.5, TALK), (0.6, SCOWL))) == ["😊", "🙁"]
    assert held_faces(*clip((0.3, SMILE), (0.08, None), (0.3, SMILE))) == ["😊"]
    ts, blend = clip((1.0, TALK), (0.8, face()))
    drop = [-0.03] * 25 + [0.06] * 20
    assert held_faces(ts, blend, drop) == ["🙁"]
    assert held_faces(*clip((0.6, SMILE), (0.6, GRIN))) == ["😄"]


def test_add_emoji():
    assert add_emoji("See you tomorrow.", ["😊"]) == "See you tomorrow 😊"
    assert add_emoji("Really?", ["🙁"]) == "Really? 🙁"
    assert add_emoji("Hello there.", []) == "Hello there."
    assert add_emoji("Great.", ["😊", "🙁"]) == "Great 😊🙁"
