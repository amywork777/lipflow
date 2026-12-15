"""Webcam capture with live face tracking.

A background thread reads frames. While a recording is active every frame is run
through FaceTracker and kept (grayscale + timestamp + mouth anchors), so when you stop
talking the clip is already aligned and only needs the model.

The camera is opened lazily and released after `idle_close` seconds without a
recording, so the green light isn't on all day.
"""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from .face import FaceObs, FaceTracker
from .paths import HOME, LINUX, WHO, WINDOWS


@dataclass
class Recording:
    started: float
    ts: list[float] = field(default_factory=list)
    grays: list[np.ndarray] = field(default_factory=list)
    anchors: list["np.ndarray | None"] = field(default_factory=list)
    mouth_open: list[float] = field(default_factory=list)
    blend: list["np.ndarray | None"] = field(default_factory=list)
    corner_drop: list["float | None"] = field(default_factory=list)

    def snapshot(self):
        # The capture thread appends to these one after another; take a length all three have.
        n = min(len(self.ts), len(self.grays), len(self.anchors))
        return self.ts[:n], self.grays[:n], self.anchors[:n]

    @property
    def face_ratio(self) -> float:
        return sum(a is not None for a in self.anchors) / max(len(self.anchors), 1)

    @property
    def duration(self) -> float:
        return self.ts[-1] - self.ts[0] if len(self.ts) > 1 else 0.0


def _is_v4l2_capture_device(idx: int) -> bool:
    dev = f"/dev/video{idx}"
    if not os.path.exists(dev):
        return True
    try:
        import fcntl, struct
        fd = os.open(dev, os.O_RDWR | os.O_NONBLOCK)
        try:
            buf = bytearray(104)
            fcntl.ioctl(fd, 0x80685600, buf)  # VIDIOC_QUERYCAP
            _, _, _, _, caps, device_caps = struct.unpack("16s32s32sIII", buf[:92])
            actual = device_caps if (caps & 0x80000000) else caps
            return bool(actual & 0x00001001)  # V4L2_CAP_VIDEO_CAPTURE | V4L2_CAP_VIDEO_CAPTURE_MPLANE
        finally:
            os.close(fd)
    except Exception:
        return True


def _list_linux_cameras(sysfs_dir: str = "/sys/class/video4linux") -> list[dict]:
    import glob
    if not os.path.isdir(sysfs_dir):
        return []
    cams = []
    for p in sorted(glob.glob(os.path.join(sysfs_dir, "video*")),
                    key=lambda x: int(os.path.basename(x).replace("video", ""))
                    if os.path.basename(x).replace("video", "").isdigit() else 999):
        try:
            base = os.path.basename(p).replace("video", "")
            if not base.isdigit():
                continue
            idx = int(base)
            name_file = os.path.join(p, "name")
            if os.path.exists(name_file):
                with open(name_file, encoding="utf-8", errors="replace") as f:
                    name = f.read().strip()
            else:
                name = f"Camera {idx}"
            if "metadata" in name.lower():
                continue
            if not _is_v4l2_capture_device(idx):
                continue
            builtin = any(k in name.lower() for k in ("integrated", "built-in", "internal"))
            cams.append({"index": idx, "name": name, "id": str(idx), "builtin": builtin})
        except Exception:
            continue
    return cams


def list_cameras() -> list[dict]:
    """Cameras in OpenCV's index order. OpenCV's AVFoundation backend sorts devices by uniqueID,
    which is *not* macOS's order, so a Continuity Camera iPhone often lands at index 0.
    On Windows OpenCV can't name cameras, so this is empty and cameras are picked by number.
    On Linux, inspect /sys/class/video4linux."""
    if WINDOWS:
        return []
    if LINUX:
        return _list_linux_cameras()
    try:
        from AVFoundation import AVCaptureDevice, AVMediaTypeMuxed, AVMediaTypeVideo
        devs = list(AVCaptureDevice.devicesWithMediaType_(AVMediaTypeVideo)) + \
            list(AVCaptureDevice.devicesWithMediaType_(AVMediaTypeMuxed))
        devs.sort(key=lambda d: d.uniqueID())
        return [{"index": i, "name": str(d.localizedName()), "id": str(d.uniqueID()),
                 "builtin": "BuiltIn" in str(d.deviceType())} for i, d in enumerate(devs)]
    except Exception:
        return []


def resolve_camera(pref) -> "int | str":
    """'auto' → the Mac's own camera (never an iPhone); a name or id → that camera; an int or a
    video file path passes through."""
    if isinstance(pref, int) or (isinstance(pref, str) and os.path.exists(pref)):
        return pref
    cams = list_cameras()
    if not cams:
        return 0
    if pref and pref != "auto":
        for c in cams:
            if pref == c["id"] or pref.lower() in c["name"].lower():
                return c["index"]
    for c in cams:
        if c["builtin"]:
            return c["index"]
    non_phone = [c for c in cams if "iphone" not in c["name"].lower()]
    return (non_phone or cams)[0]["index"]


# -- opening a camera ------------------------------------------------------------------------------
# Windows has two capture backends and neither works with every camera: DirectShow opens fast and
# keeps Windows' camera order, but some drivers hand it nothing but black frames; Media Foundation
# works with those but can take seconds to open. So try them in turn, keep the first that shows a
# picture, and remember it per camera index. LIPFLOW_CAMERA_BACKEND=dshow|msmf|any forces one.

WIN_BACKENDS = ("dshow", "msmf", "any")
BACKEND_FILE = os.path.join(HOME, "camera_backend.json")
PROBE_SECONDS = 1.5  # long enough for exposure to settle on the first frames


def _cv_backend(name: str) -> int:
    return {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF, "any": cv2.CAP_ANY}[name]


def has_picture(frame) -> bool:
    """False for the all-black (or missing) frames a broken backend returns. A dark room still has
    some pixels well above zero; a backend that can't decode the stream gives exact zeros."""
    return frame is not None and frame.size > 0 and int(frame.max()) > 16


def probe(cap, seconds: "float | None" = None) -> str:
    """Read frames for up to `seconds`: 'picture' as soon as one shows something, else 'black' if
    frames came but were all dark, else 'none'."""
    deadline = time.time() + (PROBE_SECONDS if seconds is None else seconds)
    got = False
    while time.time() < deadline:
        ok, frame = cap.read()
        if ok and frame is not None:
            got = True
            if has_picture(frame):
                return "picture"
        else:
            time.sleep(0.02)
    return "black" if got else "none"


def _load_known() -> dict:
    try:
        with open(BACKEND_FILE, encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def _remember(idx, name: str):
    d = _load_known()
    if d.get(str(idx)) == name:
        return
    d[str(idx)] = name
    try:
        os.makedirs(HOME, exist_ok=True)
        with open(BACKEND_FILE, "w", encoding="utf-8") as f:
            json.dump(d, f)
    except OSError:
        pass


def _configure(cap, width: int, height: int):
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, 30)


def windows_open(idx: int, width: int = 1280, height: int = 720):
    """(cap, backend, status) for the first backend that shows a picture. status is 'picture',
    'black' (only dark frames from every backend: lens covered, or a broken driver) or 'none'.
    The cap is always returned; it isn't opened when status is 'none'."""
    forced = os.environ.get("LIPFLOW_CAMERA_BACKEND", "").strip().lower()
    known = _load_known().get(str(idx))
    if forced in WIN_BACKENDS:
        order = [forced]
    elif known in WIN_BACKENDS:
        order = [known] + [b for b in WIN_BACKENDS if b != known]
    else:
        order = list(WIN_BACKENDS)
    black = None  # first (backend, configure) that sent frames, even if only dark ones
    for name in order:
        # Some drivers stop sending frames once a resolution is forced; retry at the camera's default.
        for configure in (True, False):
            cap = cv2.VideoCapture(idx, _cv_backend(name))
            if configure:
                _configure(cap, width, height)
            if not cap.isOpened():
                cap.release()
                break  # opening without a resolution won't help
            status = probe(cap)
            if status == "picture":
                if name != "dshow" or not configure:
                    print(f"[camera] camera {idx}: using {name.upper()}"
                          + ("" if configure else " at its default resolution"))
                _remember(idx, name)
                return cap, name, status
            if status == "black" and (name == known or len(order) == 1):
                # This backend has shown a picture before (or was asked for): a dark room or a
                # covered lens shouldn't send us hunting through the others every time.
                return cap, name, status
            cap.release()
            if status == "black" and black is None:
                black = (name, configure)
    if black is not None:  # nothing but darkness anywhere: use the first that sent frames, but don't remember it
        name, configure = black
        cap = cv2.VideoCapture(idx, _cv_backend(name))
        if configure:
            _configure(cap, width, height)
        if cap.isOpened():
            return cap, name, "black"
        cap.release()
    return cv2.VideoCapture(), order[0], "none"


def open_capture(idx: int, width: int = 1280, height: int = 720):
    """An OpenCV capture for camera `idx` at the requested size; check isOpened()."""
    if WINDOWS:
        return windows_open(idx, width, height)[0]
    cap = cv2.VideoCapture(idx) if LINUX else cv2.VideoCapture(idx, cv2.CAP_AVFOUNDATION)
    _configure(cap, width, height)
    return cap


class Camera:
    def __init__(self, index: "int | str" = "auto", width: int = 1280, height: int = 720, idle_close: float = 45.0,
                 on_frame=None):
        self.index, self.width, self.height = index, width, height
        self.idle_close = idle_close
        self.on_frame = on_frame  # (bgr, FaceObs | None, recording: bool) -> None
        self._cap = None
        self._thread = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._rec: Recording | None = None
        self._last_used = time.time()
        self._tracker: FaceTracker | None = None
        self.error: str | None = None
        self.ready = threading.Event()
        self.track_always = False  # onboarding shows the mouth preview even when not recording

    # -- lifecycle -----------------------------------------------------------------
    def ensure_open(self):
        self._last_used = time.time()
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self.ready.clear()
        self._thread = threading.Thread(target=self._run, name="lipflow-camera", daemon=True)
        self._thread.start()

    def close(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    @property
    def is_open(self) -> bool:
        return bool(self._thread and self._thread.is_alive())

    # -- recording -----------------------------------------------------------------
    def start_recording(self) -> Recording:
        self.ensure_open()
        with self._lock:
            self._rec = Recording(started=time.time())
            return self._rec

    def stop_recording(self) -> "Recording | None":
        with self._lock:
            rec, self._rec = self._rec, None
        self._last_used = time.time()
        return rec

    @property
    def recording(self) -> "Recording | None":
        return self._rec

    # -- thread --------------------------------------------------------------------
    def set_source(self, pref):
        """Switch camera; takes effect on the next recording."""
        self.index = pref
        self.close()

    def _open(self):
        if isinstance(self.index, str) and os.path.exists(self.index):  # a video file standing in for the webcam (testing / demos)
            cap = cv2.VideoCapture(self.index)
            self._file_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            if not cap.isOpened():
                raise RuntimeError(f"Could not open {self.index}")
            return cap
        self._file_fps = None
        idx = resolve_camera(self.index)
        cap = open_capture(idx, self.width, self.height)
        if not cap.isOpened():
            if WINDOWS:
                raise RuntimeError("Could not open the camera. Turn on Settings → Privacy & security → Camera → "
                                   "Let desktop apps access your camera, and close other apps using it")
            if LINUX:
                raise RuntimeError("Could not open the camera. Check PipeWire/v4l2 and close other apps using it")
            raise RuntimeError(f"Could not open the camera. Allow {WHO} in "
                               "Settings → Privacy & Security → Camera")
        return cap

    def _run(self):
        try:
            self._cap = self._open()
            if self._tracker is None:
                self._tracker = FaceTracker()
            self.error = None
        except Exception as e:
            self.error = str(e)
            print(f"[camera] {e}")
            return
        t0 = time.time()
        warm = n_read = 0
        try:
            while not self._stop.is_set():
                ok, frame = self._cap.read()
                if self._file_fps:  # play the file back in real time
                    n_read += 1
                    time.sleep(max(0.0, t0 + n_read / self._file_fps - time.time()))
                now = time.time()
                if not ok:
                    time.sleep(0.01)
                    continue
                warm += 1
                if warm == 3:  # first frames are often black while exposure settles
                    self.ready.set()
                rec = self._rec
                obs: FaceObs | None = None
                if rec is not None or self.track_always:
                    obs = self._tracker.detect(frame, int((now - t0) * 1000))
                if rec is not None and warm >= 3:
                    with self._lock:
                        if self._rec is rec:
                            rec.ts.append(now)
                            rec.grays.append(face_crop(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), obs, rec))
                            rec.anchors.append(obs.anchors if obs else None)
                            rec.mouth_open.append(obs.mouth_open if obs else 0.0)
                            rec.blend.append(obs.blend if obs else None)
                            rec.corner_drop.append(obs.corner_drop if obs else None)
                if self.on_frame is not None:
                    try:
                        self.on_frame(frame, obs, rec is not None)
                    except Exception as e:  # UI errors must not kill capture
                        print(f"[camera] on_frame: {e}")
                if rec is None and not self.track_always and now - self._last_used > self.idle_close:
                    break
        finally:
            self._cap.release()
            self._cap = None
            self.ready.clear()


def face_crop(gray: np.ndarray, obs: "FaceObs | None", rec: "Recording") -> tuple:
    """Keep only the face (with margin) at full resolution, plus its offset: 720p detail without
    ~1 GB per minute of full frames. Frames without a face reuse the last box."""
    h, w = gray.shape
    if obs is not None:
        x0, y0 = obs.pts.min(0)
        x1, y1 = obs.pts.max(0)
        cx, cy, side = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0) * 1.5
        rec._box = (int(max(cx - side / 2, 0)), int(max(cy - side / 2, 0)),
                    int(min(cx + side / 2, w)), int(min(cy + side / 2, h)))
    box = getattr(rec, "_box", None) or (0, 0, w, h)
    bx0, by0, bx1, by1 = box
    return np.ascontiguousarray(gray[by0:by1, bx0:bx1]), (bx0, by0)


def mouth_thumbnail(frame_bgr: np.ndarray, obs: "FaceObs | None", size: int = 112) -> "np.ndarray | None":
    """A square, mirrored, colour crop around the lips for the HUD."""
    if obs is None:
        return None
    lips = obs.outer_lips
    cx, cy = lips.mean(0)
    half = max(np.ptp(lips[:, 0]), 1) * 0.95
    h, w = frame_bgr.shape[:2]
    x0, x1 = int(max(cx - half, 0)), int(min(cx + half, w))
    y0, y1 = int(max(cy - half, 0)), int(min(cy + half, h))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    crop = cv2.resize(frame_bgr[y0:y1, x0:x1], (size, size), interpolation=cv2.INTER_AREA)
    return cv2.flip(crop, 1)


PINK = (115, 92, 250)      # BGR
PINK_SOFT = (170, 150, 255)


def mouth_view(frame_bgr: np.ndarray, obs: "FaceObs | None", w: int = 240, h: int = 150) -> np.ndarray:
    """Mirrored close-up of the lips with the tracked contour and points drawn on, for the HUD.

    Without a face it shows the whole (dimmed) frame so you can see how to line yourself up.
    """
    fh, fw = frame_bgr.shape[:2]
    if obs is None:
        view = cv2.resize(frame_bgr, (w, h), interpolation=cv2.INTER_AREA)
        view = cv2.flip((view * 0.45).astype(np.uint8), 1)
        cv2.putText(view, "looking for your face...", (14, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (235, 235, 235), 1, cv2.LINE_AA)
        return view
    lips = obs.outer_lips
    cx, cy = lips.mean(0)
    half_w = max(np.ptp(lips[:, 0]), 10) * 0.9
    half_h = half_w * h / w
    x0, y0 = cx - half_w, cy - half_h
    scale = w / (2 * half_w)
    M = np.float32([[scale, 0, -x0 * scale], [0, scale, -y0 * scale]])
    view = cv2.warpAffine(frame_bgr, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    view = cv2.flip(view, 1)

    def to_view(pts):
        p = (pts - (x0, y0)) * scale
        p[:, 0] = w - 1 - p[:, 0]
        return p

    overlay = view.copy()
    for contour in (obs.outer_lips, obs.inner_lips):
        cv2.polylines(overlay, [np.round(to_view(contour) * 4).astype(np.int32)], True, PINK_SOFT, 1,
                      cv2.LINE_AA, shift=2)
    view = cv2.addWeighted(overlay, 0.7, view, 0.3, 0)
    for x, y in to_view(obs.lip_points):
        cv2.circle(view, (int(round(x * 4)), int(round(y * 4))), 8, PINK, -1, cv2.LINE_AA, shift=2)
    return view
