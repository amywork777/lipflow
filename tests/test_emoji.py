import numpy as np

from types import SimpleNamespace

from lipflow.emoji import BLENDSHAPES, add_emoji, faces_of, held_faces, label, place, speech_span


def face(**scores):
    b = np.zeros(len(BLENDSHAPES), np.float32)
    for k, v in scores.items():
        b[BLENDSHAPES.index(k)] = v
    return b


SMILE = face(mouthSmileLeft=0.7, mouthSmileRight=0.7)
GRIN = face(mouthSmileLeft=0.8, mouthSmileRight=0.8, jawOpen=0.5)
SCOWL = face(mouthFrownLeft=0.4, mouthFrownRight=0.4)
TALK = face(jawOpen=0.3)


def test_labels():
    assert label(None) is None
    assert label(face()) is None
    assert label(TALK) is None
    assert label(SMILE) == "😊"
    assert label(GRIN) == "😄"
    assert label(SCOWL) == "🙁"
    assert label(face(browDownLeft=0.65, browDownRight=0.58, jawOpen=0.14), drop=0.017) is None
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


def emojis(faces):
    return [f.emoji for f in faces]


def test_held_faces_need_a_hold():
    assert held_faces(*clip((1.0, TALK), (0.2, SMILE), (1.0, TALK))) == []
    assert emojis(held_faces(*clip((1.0, TALK), (0.8, SMILE)))) == ["😊"]
    assert emojis(held_faces(*clip((0.6, SMILE), (0.5, TALK), (0.6, SCOWL)))) == ["😊", "🙁"]
    assert emojis(held_faces(*clip((0.3, SMILE), (0.08, None), (0.3, SMILE)))) == ["😊"]
    ts, blend = clip((1.0, TALK), (0.8, face()))
    drop = [-0.03] * 25 + [0.06] * 20
    assert emojis(held_faces(ts, blend, drop)) == ["🙁"]
    assert emojis(held_faces(*clip((0.6, SMILE), (0.6, GRIN)))) == ["😄"]
    assert emojis(held_faces(*clip((0.6, SMILE), (1.0, TALK), (0.6, SMILE)))) == ["😊", "😊"]


def test_held_face_times():
    [f] = held_faces(*clip((1.0, TALK), (0.8, SMILE), (1.0, TALK)))
    assert abs(f.start - 1.0) < 0.05 and abs(f.end - 1.76) < 0.05


def talking(secs, fps=25):
    return [0.1 + 0.1 * (i % 4 < 2) for i in range(int(secs * fps))]


def test_speech_span():
    ts, _ = clip((0.5, None), (2.0, None), (0.5, None))
    mouth = [0.05] * 12 + talking(2.0)
    mouth += [0.05] * (len(ts) - len(mouth))
    start, end = speech_span(ts, mouth)
    assert 0.3 < start < 0.6 and 2.4 < end < 2.7
    assert speech_span(ts, [0.05] * len(ts)) is None


def test_place():
    faces = held_faces(*clip((1.0, TALK), (0.6, SMILE), (2.0, TALK)))
    [(e, at)] = place(faces, (0.0, 3.6))
    assert e == "😊" and 0.4 < at < 0.5
    assert place(faces, None) == [("😊", None)]
    assert place(faces, (2.0, 3.6)) == [("😊", None)]
    assert place(faces, (0.0, 1.6)) == [("😊", None)]


def test_add_emoji_at_the_end():
    assert add_emoji("See you tomorrow.", [("😊", None)]) == "See you tomorrow 😊"
    assert add_emoji("Really?", [("🙁", None)]) == "Really? 🙁"
    assert add_emoji("Hello there.", []) == "Hello there."
    assert add_emoji("Great.", [("😊", None), ("🙁", None)]) == "Great 😊🙁"
    assert add_emoji("", [("😊", None)]) == "😊"


def test_add_emoji_in_the_middle():
    text = "I got the job. Starting on Monday."
    assert add_emoji(text, [("😄", 0.4)]) == "I got the job 😄 Starting on Monday."
    assert add_emoji(text, [("😄", 0.4), ("🙁", None)]) == "I got the job 😄 Starting on Monday 🙁"
    assert add_emoji("Sure, why not", [("😊", 0.3)]) == "Sure, 😊 why not"
    assert add_emoji("Hi.\nSee you soon.", [("😊", 0.2)]) == "Hi 😊\nSee you soon."


def test_faces_of():
    ts, blend = clip((1.0, TALK), (0.6, SMILE), (2.0, TALK))
    mouth = talking(len(ts) / 25)
    rec = SimpleNamespace(ts=ts, blend=blend, corner_drop=[None] * len(ts), mouth_open=mouth)
    assert add_emoji("I got the job. Starting on Monday.", faces_of(rec)) == "I got the job 😊 Starting on Monday."
    assert faces_of(SimpleNamespace(ts=[], blend=[], corner_drop=[], mouth_open=[])) == []


def test_continuous_smile_through_jaw_changes():
    # Neither half clears the hold threshold alone.
    assert emojis(held_faces(*clip((0.28, SMILE), (0.28, GRIN)))) == ["😄"]
    assert emojis(held_faces(*clip((0.28, SMILE), (0.28, SCOWL)))) == []
    assert emojis(held_faces(*clip((0.6, SMILE), (0.2, TALK), (0.6, SMILE)))) == ["😊", "😊"]


def test_corner_drop_across_face_sizes_and_camera_angles():
    from lipflow.face import FaceObs
    for width, angle in [(60, -0.4), (150, 0), (300, 0.6)]:
        c, s = np.cos(angle), np.sin(angle)
        pts = np.zeros((478, 2))
        pts[[33, 263, 61, 291, 13, 14]] = [
            (-0.5, 0), (0.5, 0), (-0.2, 0.54), (0.2, 0.54), (0, 0.49), (0, 0.51)]
        obs = FaceObs(width * pts @ [[c, s], [-s, c]] + [320, 240])
        assert label(face(), obs.corner_drop) == "🙁"
        obs.pts[[61, 291]] = obs.pts[[13, 14]]
        assert label(face(), obs.corner_drop) is None
