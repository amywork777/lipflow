"""A recording encoded bit by bit while it grows (live previews) must read the same as encoding the
finished clip in one go."""
import os

import numpy as np
import pytest
import torch

from lipflow.face import STABLE_REFERENCE, final_rois, mouth_rois
from lipflow.vsr import FRONTEND_CONTEXT, ClipEncoder, LipReader

SAMPLE = os.path.join(os.path.dirname(__file__), "..", "samples", "2016-03-12.mov")
MODEL = os.path.join(os.path.dirname(__file__), "..", "models", "vsr", "model.pth")


class FrameLocalReader:
    """Stands in for LipReader: a front end that, like the 3D conv, mixes FRONTEND_CONTEXT frames
    either side (zero-padded at the clip edges), and a backend that sees the whole clip."""

    def frontend(self, rois):
        x = torch.from_numpy(rois.astype(np.float64)).mean(dim=(1, 2))  # (T,)
        k = 2 * FRONTEND_CONTEXT + 1
        w = torch.arange(1, k + 1, dtype=torch.float64)
        y = torch.nn.functional.conv1d(x.view(1, 1, -1), w.view(1, 1, -1), padding=FRONTEND_CONTEXT)
        return y.view(-1, 1)

    def backend(self, feats):
        return feats * 2 + feats.mean()


def _recording(n, missing=()):
    rng = np.random.default_rng(1)
    ts = [i / 30 for i in range(n)]
    grays = [(rng.integers(0, 255, (300, 300), dtype=np.uint8), (5, 7)) for _ in range(n)]
    anchors = [None if i in missing else
               STABLE_REFERENCE * 1.2 + (10 + 4 * np.sin(i / 4), 3 * np.cos(i / 6)) for i in range(n)]
    return ts, grays, anchors


def _one_shot(reader, ts, grays, anchors):
    idx = LipReader.resample(ts, len(ts))
    rois = mouth_rois([grays[i] for i in idx], [anchors[i] for i in idx])
    return rois, reader.backend(reader.frontend(rois))


@pytest.mark.parametrize("missing", [(), set(range(40, 55)), set(range(80, 120))])
def test_growing_clip_matches_one_shot(missing):
    ts, grays, anchors = _recording(120, missing)
    reader = FrameLocalReader()
    clip = ClipEncoder(reader)
    for k in list(range(15, 120, 7)) + [120]:  # previews as frames arrive, then the final read
        rois, enc = clip.update(ts[:k], grays[:k], anchors[:k])
        want_rois, want_enc = _one_shot(reader, ts[:k], grays[:k], anchors[:k])
        assert np.array_equal(rois, want_rois)
        assert torch.equal(enc, want_enc)
    assert 0 < len(clip.feats) < len(rois)  # it really did keep work between updates


def test_no_face_yet():
    ts, grays, anchors = _recording(30, missing=set(range(30)))
    assert ClipEncoder(FrameLocalReader()).update(ts, grays, anchors) == (None, None)


def test_final_rois_counts_only_settled_frames():
    a = [np.zeros((4, 2))] * 20
    assert final_rois(20, a) == 14            # the last 6 crops still change as frames arrive
    assert final_rois(20, a[:10] + [None] * 10) == 4  # nothing after the last face is settled
    assert final_rois(20, [None] * 20) == 0


@pytest.mark.skipif(not (os.path.exists(SAMPLE) and os.path.exists(MODEL)), reason="run ./setup.sh --samples")
def test_real_model_streaming_matches_one_shot():
    from lipflow.face import FaceTracker
    from lipflow.offline import load_clip
    tr = FaceTracker()
    ts, grays, anchors = load_clip(SAMPLE, tr, 20.4, 28.1)
    tr.close()
    reader = LipReader(beam_size=4, personal=False)
    clip = ClipEncoder(reader)
    for k in range(15, len(ts), 13):
        clip.update(ts[:k], grays[:k], anchors[:k])
    rois, enc = clip.update(ts, grays, anchors)
    want_rois, want_enc = _one_shot(reader, ts, grays, anchors)
    assert np.array_equal(rois, want_rois)
    assert (enc - want_enc).abs().max() < 1e-3
    assert reader.beam_search(enc, nbest=5) == reader.beam_search(want_enc, nbest=5)
