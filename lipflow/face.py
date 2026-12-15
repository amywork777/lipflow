"""Face tracking and mouth-ROI extraction.

The VSR model was trained on 96x96 grayscale mouth crops taken from faces that were
first aligned to a mean face (eyes, nose base, mouth centre). We reproduce that exact
preprocessing, but compute the four anchor points live with MediaPipe FaceLandmarker
so a recording is ready for inference the moment you stop talking.
"""
from __future__ import annotations

import os

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

HERE = os.path.dirname(__file__)
DEFAULT_MODEL = os.path.join(HERE, "..", "models", "face_landmarker.task")

# Subject's right eye is on the image left in an unmirrored camera frame, matching
# dlib points 36-41 of the reference face.
_RIGHT_EYE = [7, 33, 133, 144, 145, 153, 154, 155, 157, 158, 159, 160, 161, 163, 173, 246]
_LEFT_EYE = [249, 263, 362, 373, 374, 380, 381, 382, 384, 385, 386, 387, 388, 390, 398, 466]
_NOSE_BASE = [97, 98, 2, 326, 327]  # ~ dlib 31-35
_LIPS = [0, 13, 14, 17, 37, 39, 40, 61, 78, 80, 81, 82, 84, 87, 88, 91, 95, 146, 178, 181,
         185, 191, 267, 269, 270, 291, 308, 310, 311, 312, 314, 317, 318, 321, 324, 375, 402,
         405, 409, 415]
_OUTER_LIPS = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84,
               181, 91, 146]
_INNER_LIPS = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
_UPPER_INNER, _LOWER_INNER = 13, 14


def _stable_reference(size=256):
    ref = np.load(os.path.join(HERE, "mean_face.npy"))
    pts = np.vstack([ref[36:42].mean(0), ref[42:48].mean(0), ref[31:36].mean(0), ref[48:68].mean(0)])
    return pts - (256 - size) / 2.0


STABLE_REFERENCE = _stable_reference()


class FaceTracker:
    """Per-frame landmarks. Use VIDEO mode so MediaPipe tracks between frames."""

    def __init__(self, model_path: str = DEFAULT_MODEL):
        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=os.path.abspath(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=True,
        )
        self._lm = vision.FaceLandmarker.create_from_options(opts)
        self._last_ts = -1

    def detect(self, frame_bgr: np.ndarray, ts_ms: int) -> "FaceObs | None":
        ts_ms = max(int(ts_ms), self._last_ts + 1)  # MediaPipe needs strictly increasing time
        self._last_ts = ts_ms
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = self._lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms)
        if not res.face_landmarks:
            return None
        h, w = frame_bgr.shape[:2]
        pts = np.array([(p.x * w, p.y * h) for p in res.face_landmarks[0]], dtype=np.float32)
        blend = None
        if res.face_blendshapes:
            blend = np.array([c.score for c in res.face_blendshapes[0]], dtype=np.float32)
        return FaceObs(pts, blend)

    def close(self):
        self._lm.close()


class FaceObs:
    __slots__ = ("pts", "blend")

    def __init__(self, pts: np.ndarray, blend: "np.ndarray | None" = None):
        self.pts = pts
        self.blend = blend

    @property
    def anchors(self) -> np.ndarray:
        """4x2: right eye, left eye, nose base, mouth centre (image coords)."""
        p = self.pts
        return np.vstack([p[_RIGHT_EYE].mean(0), p[_LEFT_EYE].mean(0), p[_NOSE_BASE].mean(0), p[_LIPS].mean(0)])

    @property
    def mouth_open(self) -> float:
        """Inner-lip gap normalised by mouth width — a cheap 'is the mouth moving' signal."""
        p = self.pts
        width = np.linalg.norm(p[61] - p[291]) + 1e-6
        return float(np.linalg.norm(p[_UPPER_INNER] - p[_LOWER_INNER]) / width)

    @property
    def corner_drop(self) -> float:
        """Mouth corners below the middle of the lips, over the eye distance. Rises in a frown."""
        p = self.pts
        # Project onto the face's vertical axis so head tilt doesn't hide a frown.
        dx, dy = p[263] - p[33]
        x, y = (p[61] + p[291] - p[_UPPER_INNER] - p[_LOWER_INNER]) / 2
        return float((dx * y - dy * x) / (dx * dx + dy * dy + 1e-6))

    @property
    def outer_lips(self) -> np.ndarray:
        return self.pts[_OUTER_LIPS]

    @property
    def inner_lips(self) -> np.ndarray:
        return self.pts[_INNER_LIPS]

    @property
    def lip_points(self) -> np.ndarray:
        return self.pts[_LIPS]


def _interpolate(anchors: list["np.ndarray | None"]) -> "list[np.ndarray] | None":
    valid = [i for i, a in enumerate(anchors) if a is not None]
    if not valid:
        return None
    out = list(anchors)
    for a, b in zip(valid, valid[1:]):
        for k in range(1, b - a):
            out[a + k] = out[a] + (out[b] - out[a]) * (k / (b - a))
    for i in range(valid[0]):
        out[i] = out[valid[0]]
    for i in range(valid[-1] + 1, len(out)):
        out[i] = out[valid[-1]]
    return out


WINDOW_MARGIN = 12  # landmarks are smoothed over ±WINDOW_MARGIN // 2 frames
_REFERENCE32 = STABLE_REFERENCE.astype(np.float32)


def _mouth_patch(frame, lms: list[np.ndarray], i: int, crop: int, window_margin: int) -> np.ndarray:
    """The aligned crop x crop mouth patch of frame i, given every frame's (interpolated) anchors."""
    n = len(lms)
    half = crop // 2
    offset = None
    if isinstance(frame, tuple):  # (face crop, (x0, y0)): the capture keeps only the face region
        frame, offset = frame
    m = min(window_margin // 2, i, n - 1 - i)
    smoothed = np.mean(lms[i - m:i + m + 1], axis=0)
    smoothed += lms[i].mean(axis=0) - smoothed.mean(axis=0)
    tf, _ = cv2.estimateAffinePartial2D(smoothed.astype(np.float32), _REFERENCE32, method=cv2.LMEDS)
    if tf is None:
        tf = cv2.estimateAffinePartial2D(lms[i].astype(np.float32), _REFERENCE32)[0]
    mouth = smoothed[3] @ tf[:, :2].T + tf[:, 2]  # landmarks are in full-frame coordinates
    if offset is not None:  # the image is a crop: shift the translation to crop pixels
        tf = tf.copy()
        tf[:, 2] += tf[:, :2] @ np.asarray(offset, dtype=tf.dtype)
    warped = cv2.warpAffine(frame, tf, (256, 256), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    cx = int(round(np.clip(mouth[0], half, 256 - half)))
    cy = int(round(np.clip(mouth[1], half, 256 - half)))
    return warped[cy - half:cy + half, cx - half:cx + half]


def final_rois(n: int, anchors: list["np.ndarray | None"], window_margin: int = WINDOW_MARGIN) -> int:
    """How many leading frames of a recording still growing at the end already have their final
    mouth patch: a patch depends on the anchors ±window_margin // 2 frames around it (fewer near
    the end of the clip), and an anchor after the last detected face is only a placeholder."""
    seen = [i for i, a in enumerate(anchors[:n]) if a is not None]
    if not seen:
        return 0
    return max(0, min(n - 1, seen[-1]) - window_margin // 2 + 1)


def mouth_rois(gray_frames: list[np.ndarray], anchors: list["np.ndarray | None"],
               crop: int = 96, window_margin: int = WINDOW_MARGIN, start: int = 0,
               stop: "int | None" = None) -> "np.ndarray | None":
    """Align each frame to the mean face and cut a crop x crop patch around the mouth.

    Mirrors Auto-AVSR's VideoProcess: temporally smoothed landmarks -> similarity
    transform onto the reference -> fixed-size patch centred on the mouth.
    start/stop return the patches of only those frames (exactly as the full call would).
    """
    lms = _interpolate(anchors)
    if lms is None:
        return None
    stop = len(gray_frames) if stop is None else stop
    patches = [_mouth_patch(gray_frames[i], lms, i, crop, window_margin) for i in range(start, stop)]
    return np.stack(patches) if patches else np.zeros((0, crop, crop), np.uint8)
