#!/usr/bin/env python3
"""
OpenFace - Real-time Face, Hand, Eye & Lip Tracking with Gesture-Controlled Black Box
Version: 0.1.0

Features:
- Camera up to 1080p (uses the highest resolution the camera really supports)
- Fast capture backend (MSMF on Windows, automatically picks the fastest one)
- 468-point face mesh: lips (inner/outer), eyes, iris and gaze direction
- 21-point hand tracking for up to two hands with pinch detection
- Gesture-controlled FULL BLACK box:
    * pinch thumb + index on BOTH hands and pull apart -> box preview
    * release -> confirm
    * pinch a corner to resize, pinch inside the box to move it
- Live FPS / camera info overlay
- Window can be closed with the X button, q, Esc or Ctrl+C
- Optional auto-commit + push to GitHub (background thread, no FPS impact)
"""

import os

# Keep MediaPipe / LiteRT quiet (must be set before importing mediapipe)
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import cv2
import numpy as np
import math
import time
import subprocess
import sys
import signal
import atexit
import threading
from dataclasses import dataclass, field
from typing import Optional, Tuple, List
from pathlib import Path

# MediaPipe Tasks API (v1.x)
from mediapipe.tasks.python.vision import (
    FaceLandmarker, FaceLandmarkerOptions,
    HandLandmarker, HandLandmarkerOptions,
    RunningMode,
)
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision.core.image import Image, ImageFormat

# ============================================================================
# CONFIGURATION
# ============================================================================

VERSION = "0.1.0"
WINDOW_NAME = "OpenFace"
REPO_PATH = Path(__file__).resolve().parent
GITHUB_REMOTE = "origin"
COMMIT_INTERVAL = 30.0

MAX_WIDTH = 1920
MAX_HEIGHT = 1080

# Inference runs on a downscaled copy; landmarks are normalized so they are
# mapped directly onto the full-resolution display frame.
DETECT_WIDTH = 640

FACE_EVERY = 2              # run face landmarker every 2nd frame while hands are visible
PINCH_ON_RATIO = 0.45       # thumb-index distance / palm size -> pinch starts
PINCH_OFF_RATIO = 0.65      # ... and ends (hysteresis)
MIN_BOX_SIZE = 24           # smallest box side in pixels
RELEASE_CONFIRM_FRAMES = 2  # frames both hands must be open to confirm a box


class FaceLandmarks:
    LIPS_OUTER = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291]
    LIPS_INNER = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
    LEFT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
    LEFT_IRIS = [474, 475, 476, 477]
    RIGHT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
    RIGHT_IRIS = [469, 470, 471, 472]


class HandLandmarks:
    THUMB_TIP = 4
    INDEX_TIP = 8
    MIDDLE_TIP = 12
    RING_TIP = 16
    PINKY_TIP = 20
    WRIST = 0
    MIDDLE_MCP = 9


COLORS = {
    'lips_outer': (0, 255, 255),
    'lips_inner': (255, 0, 255),
    'left_eye': (255, 255, 0),
    'right_eye': (0, 255, 255),
    'iris': (255, 0, 0),
    'gaze': (0, 165, 255),
    'hand': (255, 255, 255),
    'hand_connections': (180, 180, 180),
    'pinch_active': (0, 255, 0),
    'pinch_inactive': (0, 0, 255),
    'box_fill': (0, 0, 0),
    'box_border': (255, 255, 255),
    'box_corner': (0, 255, 255),
    'box_corner_active': (0, 165, 255),
    'text': (255, 255, 255),
    'text_dim': (200, 200, 200),
    'text_bg': (0, 0, 0),
    'fps': (0, 255, 0),
}

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

# ============================================================================
# DATA CLASSES
# ============================================================================

@dataclass
class Point2D:
    x: float
    y: float

    def to_tuple(self) -> Tuple[int, int]:
        return (int(self.x), int(self.y))

    def distance_to(self, other: 'Point2D') -> float:
        return math.hypot(self.x - other.x, self.y - other.y)

    def lerp(self, other: 'Point2D', t: float) -> 'Point2D':
        return Point2D(self.x + (other.x - self.x) * t, self.y + (other.y - self.y) * t)


@dataclass
class HandInfo:
    points: List[Point2D]              # 21 landmarks in display pixels
    side: str                          # 'L' or 'R' (mirror-view side)
    pinch_point: Point2D               # midpoint between thumb and index tip
    pinch_ratio: float                 # tip distance / palm size
    pinching: bool


@dataclass
class Box:
    """Solid black box with 4 draggable corner handles."""
    top_left: Point2D
    bottom_right: Point2D
    border_thickness: int = 2
    corner_radius: int = 12
    drag_corner: Optional[int] = None      # 0=TL, 1=TR, 2=BR, 3=BL
    drag_side: Optional[str] = None        # which hand controls the drag
    is_moving: bool = False
    move_side: Optional[str] = None
    move_anchor: Optional[Point2D] = None
    move_start_tl: Optional[Point2D] = None
    move_start_br: Optional[Point2D] = None

    @property
    def top_right(self) -> Point2D:
        return Point2D(self.bottom_right.x, self.top_left.y)

    @property
    def bottom_left(self) -> Point2D:
        return Point2D(self.top_left.x, self.bottom_right.y)

    @property
    def width(self) -> float:
        return abs(self.bottom_right.x - self.top_left.x)

    @property
    def height(self) -> float:
        return abs(self.bottom_right.y - self.top_left.y)

    @property
    def corners(self) -> List[Point2D]:
        return [self.top_left, self.top_right, self.bottom_right, self.bottom_left]

    def contains(self, point: Point2D) -> bool:
        return (self.top_left.x <= point.x <= self.bottom_right.x and
                self.top_left.y <= point.y <= self.bottom_right.y)

    def get_corner_index(self, point: Point2D, radius: float) -> Optional[int]:
        best_idx, best_dist = None, radius
        for i, corner in enumerate(self.corners):
            d = corner.distance_to(point)
            if d < best_dist:
                best_idx, best_dist = i, d
        return best_idx

    def clamp(self, w: int, h: int):
        self.top_left.x = max(0.0, min(float(self.top_left.x), w - MIN_BOX_SIZE))
        self.top_left.y = max(0.0, min(float(self.top_left.y), h - MIN_BOX_SIZE))
        self.bottom_right.x = max(self.top_left.x + MIN_BOX_SIZE, min(float(self.bottom_right.x), float(w)))
        self.bottom_right.y = max(self.top_left.y + MIN_BOX_SIZE, min(float(self.bottom_right.y), float(h)))

    def set_corner(self, index: int, point: Point2D, w: int, h: int):
        x = max(0.0, min(point.x, float(w)))
        y = max(0.0, min(point.y, float(h)))
        m = MIN_BOX_SIZE
        if index == 0:      # Top-left
            self.top_left.x = min(x, self.bottom_right.x - m)
            self.top_left.y = min(y, self.bottom_right.y - m)
        elif index == 1:    # Top-right
            self.bottom_right.x = max(x, self.top_left.x + m)
            self.top_left.y = min(y, self.bottom_right.y - m)
        elif index == 2:    # Bottom-right
            self.bottom_right.x = max(x, self.top_left.x + m)
            self.bottom_right.y = max(y, self.top_left.y + m)
        elif index == 3:    # Bottom-left
            self.top_left.x = min(x, self.bottom_right.x - m)
            self.bottom_right.y = max(y, self.top_left.y + m)
        self.clamp(w, h)

    def move_to(self, dx: float, dy: float, w: int, h: int):
        if self.move_start_tl is None or self.move_start_br is None:
            return
        bw = self.move_start_br.x - self.move_start_tl.x
        bh = self.move_start_br.y - self.move_start_tl.y
        nx = max(0.0, min(self.move_start_tl.x + dx, w - bw))
        ny = max(0.0, min(self.move_start_tl.y + dy, h - bh))
        self.top_left = Point2D(nx, ny)
        self.bottom_right = Point2D(nx + bw, ny + bh)

    def draw(self, frame: np.ndarray, active_corner: Optional[int] = None,
             preview: bool = False, show_handles: bool = True):
        """Draw a completely opaque black box (solid black fill)."""
        fh, fw = frame.shape[:2]
        x1 = int(max(0, min(round(self.top_left.x), fw - 1)))
        y1 = int(max(0, min(round(self.top_left.y), fh - 1)))
        x2 = int(max(0, min(round(self.bottom_right.x), fw - 1)))
        y2 = int(max(0, min(round(self.bottom_right.y), fh - 1)))
        if x2 <= x1 or y2 <= y1:
            return

        # FULL black fill: 100% opaque, nothing of the video shows through.
        cv2.rectangle(frame, (x1, y1), (x2, y2), COLORS['box_fill'], -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), COLORS['box_border'], 1 if preview else self.border_thickness)

        if preview or not show_handles:
            return

        # Corner handles (scaled down for very small boxes)
        bw, bh = x2 - x1, y2 - y1
        radius = int(max(4, min(self.corner_radius, min(bw, bh) // 5)))
        for i, corner in enumerate(self.corners):
            cx = int(max(0, min(round(corner.x), fw - 1)))
            cy = int(max(0, min(round(corner.y), fh - 1)))
            color = COLORS['box_corner_active'] if i == active_corner else COLORS['box_corner']
            cv2.circle(frame, (cx, cy), radius + 2, (0, 0, 0), -1)
            cv2.circle(frame, (cx, cy), radius, color, -1)
            cv2.circle(frame, (cx, cy), max(1, radius // 3), (0, 0, 0), -1)


@dataclass
class TrackingState:
    face_raw: Optional[list] = None
    face_points: Optional[List[Point2D]] = None
    hands: List[HandInfo] = field(default_factory=list)
    left_eye_gaze: Optional[Point2D] = None
    right_eye_gaze: Optional[Point2D] = None
    lip_openness: float = 0.0
    both_hands_pinch: bool = False
    box: Optional[Box] = None
    box_creating: bool = False
    creation_start: Optional[Tuple[Point2D, Point2D]] = None
    creation_last: Optional[Tuple[Point2D, Point2D]] = None
    release_frames: int = 0


# ============================================================================
# HELPERS
# ============================================================================

def landmark_to_point(lm, w: int, h: int) -> Point2D:
    return Point2D(lm.x * w, lm.y * h)


def points_from_indices(raw, indices, w: int, h: int) -> List[Point2D]:
    n = len(raw)
    return [landmark_to_point(raw[i], w, h) for i in indices if i < n]


def center_of(points: List[Point2D]) -> Point2D:
    return Point2D(sum(p.x for p in points) / len(points),
                   sum(p.y for p in points) / len(points))


def calculate_lip_openness(points: List[Point2D]) -> float:
    if len(points) < 20:
        return 0.0
    lip_height = points[13].distance_to(points[14])
    lip_width = points[0].distance_to(points[10])
    return lip_height / lip_width if lip_width > 0 else 0.0


def calculate_eye_gaze(eye: List[Point2D], iris: List[Point2D]) -> Point2D:
    if not eye or not iris:
        return Point2D(0, 0)
    ec, ic = center_of(eye), center_of(iris)
    return Point2D((ic.x - ec.x) * 10.0, (ic.y - ec.y) * 10.0)


def draw_points(frame, points: List[Point2D], color, radius: int = 2):
    for p in points:
        cv2.circle(frame, p.to_tuple(), radius, color, -1)


def draw_connections(frame, points: List[Point2D], connections, color, thickness: int = 1):
    n = len(points)
    for a, b in connections:
        if a < n and b < n:
            cv2.line(frame, points[a].to_tuple(), points[b].to_tuple(), color, thickness, cv2.LINE_AA)


def draw_text(frame, text: str, position: Tuple[int, int], scale: float = 0.6,
              color=COLORS['text'], bg=COLORS['text_bg'], thickness: int = 1):
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    x, y = position
    cv2.rectangle(frame, (x - 4, y - th - 4), (x + tw + 4, y + baseline + 4), bg, -1)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def make_box_from_points(points: List[Point2D]) -> Box:
    xs = [p.x for p in points]
    ys = [p.y for p in points]
    return Box(Point2D(min(xs), min(ys)), Point2D(max(xs), max(ys)))


# ============================================================================
# TRACKER
# ============================================================================

class OpenFaceTracker:
    def __init__(self, camera_index: int = 0, max_width: int = MAX_WIDTH, max_height: int = MAX_HEIGHT):
        self.camera_index = camera_index
        self.max_width = max_width
        self.max_height = max_height

        self.width = 1280
        self.height = 720
        self.cam_fps = 30.0
        self.backend_name = "?"
        self.cap: Optional[cv2.VideoCapture] = None

        self.state = TrackingState()
        self.running = False
        self._shutdown = False
        self._stopped = False
        self._stop_event = threading.Event()

        # FPS / scheduling
        self.fps = 0.0
        self._fps_frames = 0
        self._fps_t0 = time.perf_counter()
        self.frame_idx = 0
        self._last_ts = 0
        self._read_fails = 0
        self._hand_present = False
        self._prev_pinch = {'L': False, 'R': False}
        self._hands_raw: List[list] = []

        # Detection counters (for benchmark / status)
        self.hand_detects = 0
        self.face_detects = 0

        # Auto-commit
        self.auto_commit = True
        self._commit_thread: Optional[threading.Thread] = None
        self._commit_lock = threading.Lock()

        self._init_landmarkers()

    # ------------------------------------------------------------------ models
    def _init_landmarkers(self):
        model_dir = REPO_PATH / "models"
        face_model = model_dir / "face_landmarker.task"
        hand_model = model_dir / "hand_landmarker.task"
        for p in (face_model, hand_model):
            if not p.exists():
                raise FileNotFoundError(
                    f"Missing model: {p}\nRun: python download_models.py")

        self.face_landmarker = FaceLandmarker.create_from_options(FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(face_model)),
            running_mode=RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.4,
            min_face_presence_confidence=0.4,
            min_tracking_confidence=0.4,
        ))
        self.hand_landmarker = HandLandmarker.create_from_options(HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(hand_model)),
            running_mode=RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.4,
            min_hand_presence_confidence=0.4,
            min_tracking_confidence=0.4,
        ))

    # ------------------------------------------------------------------ camera
    def _probe_max_resolution(self) -> Tuple[int, int, float]:
        """Ask DirectShow which resolution/fps the camera really delivers.

        DirectShow never hangs when asked for 1080p on a 720p camera (it just
        falls back), while MSMF can stall on unsupported modes. So we probe
        with DSHOW and then capture with the fast backend at the real mode.
        """
        cap = None
        try:
            cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
            if not cap.isOpened():
                return 1280, 720, 30.0
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.max_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.max_height)
            cap.set(cv2.CAP_PROP_FPS, 30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            ok = False
            for _ in range(6):
                ret, f = cap.read()
                if ret and f is not None:
                    ok = True
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            if not ok or w <= 0 or h <= 0:
                return 1280, 720, 30.0
            # Respect the 1080p cap even if the camera reports more
            if w > MAX_WIDTH or h > MAX_HEIGHT:
                scale = min(MAX_WIDTH / w, MAX_HEIGHT / h)
                w, h = int(w * scale), int(h * scale)
            if fps <= 0:
                fps = 30.0
            return w, h, fps
        except Exception:
            return 1280, 720, 30.0
        finally:
            if cap is not None:
                cap.release()
            time.sleep(0.25)

    def _measure_capture(self, cap: cv2.VideoCapture, warmup: int = 3, n: int = 10) -> Tuple[int, float]:
        ok = 0
        for _ in range(warmup):
            cap.read()
        t0 = time.perf_counter()
        for _ in range(n):
            ret, f = cap.read()
            if ret and f is not None:
                ok += 1
        dt = time.perf_counter() - t0
        return ok, (ok / dt if dt > 0 else 0.0)

    def start_camera(self):
        target_w, target_h, probed_fps = self._probe_max_resolution()
        target_fps = 60 if probed_fps >= 55 else 30
        print(f"Camera probe: {target_w}x{target_h} @ {probed_fps:.0f}fps -> requesting {target_fps}fps "
              f"(first start can take ~25s on MSMF)", flush=True)

        best = None  # (rate, cap, name, w, h)
        candidates = [("MSMF", cv2.CAP_MSMF), ("ANY", cv2.CAP_ANY), ("DSHOW", cv2.CAP_DSHOW)]

        for name, backend in candidates:
            for attempt in range(2):
                cap = cv2.VideoCapture(self.camera_index, backend)
                if not cap.isOpened():
                    cap.release()
                    time.sleep(0.2)
                    continue
                if backend == cv2.CAP_DSHOW:
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, target_w)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, target_h)
                cap.set(cv2.CAP_PROP_FPS, target_fps)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

                ok, rate = self._measure_capture(cap)
                aw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                ah = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                print(f"  {name}: {aw}x{ah}, read {rate:.1f} fps" + ("" if ok >= 8 else " (unstable)"), flush=True)
                if ok < 8:
                    cap.release()
                    break
                if best is None or rate > best[0]:
                    if best is not None:
                        best[1].release()
                    best = (rate, cap, name, aw, ah)
                else:
                    cap.release()
                break

            if best is not None and best[0] >= 24.0:
                break

        if best is None:
            raise RuntimeError(f"Could not open camera {self.camera_index}")

        rate, cap, name, w, h = best
        self.cap = cap
        self.backend_name = name
        self.width, self.height = w, h
        # Report the rate the camera actually delivers (measured above),
        # not the requested value.
        self.cam_fps = rate
        self.capture_rate = rate
        print(f"Camera started: {w}x{h} @ {rate:.1f} fps (backend {name})", flush=True)

    # ------------------------------------------------------------------ shutdown
    def stop_camera(self):
        """Idempotent, clean shutdown (window, camera, models, commit thread)."""
        if self._stopped:
            return
        self._stopped = True
        self._shutdown = True
        self.running = False
        self._stop_event.set()

        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        try:
            cv2.waitKey(1)
        except Exception:
            pass

        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None

        for obj in (getattr(self, "face_landmarker", None), getattr(self, "hand_landmarker", None)):
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass

    # ------------------------------------------------------------------ detection
    def _next_ts(self) -> int:
        t = int(time.perf_counter() * 1000)
        if t <= self._last_ts:
            t = self._last_ts + 1
        self._last_ts = t
        return t

    def _detect(self, frame: np.ndarray):
        """Run MediaPipe on a downscaled copy of the frame."""
        h, w = frame.shape[:2]
        if w > DETECT_WIDTH:
            scale = DETECT_WIDTH / float(w)
            small = cv2.resize(frame, (DETECT_WIDTH, max(2, int(round(h * scale)))),
                               interpolation=cv2.INTER_AREA)
        else:
            small = frame
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        mp_image = Image(image_format=ImageFormat.SRGB, data=rgb)

        self.frame_idx += 1
        if self._hand_present:
            # Hands visible: track them every frame, face every 2nd frame
            do_hand = True
            do_face = (self.frame_idx % FACE_EVERY == 0)
        else:
            # No hands: alternate hand search and face detection so the
            # expensive palm detector does not run on every single frame.
            do_hand = (self.frame_idx % 2 == 0)
            do_face = not do_hand

        if do_face:
            result = self.face_landmarker.detect_for_video(mp_image, self._next_ts())
            self.state.face_raw = result.face_landmarks[0] if result.face_landmarks else None
            self.face_detects += 1

        if do_hand:
            result = self.hand_landmarker.detect_for_video(mp_image, self._next_ts())
            self._hands_raw = list(result.hand_landmarks) if result.hand_landmarks else []
            self._hand_present = len(self._hands_raw) > 0
            self.hand_detects += 1

    def _analyze_hands(self, w: int, h: int) -> List[HandInfo]:
        infos: List[HandInfo] = []
        for raw in self._hands_raw:
            if len(raw) < 21:
                continue
            pts = [landmark_to_point(lm, w, h) for lm in raw]
            thumb, index = pts[HandLandmarks.THUMB_TIP], pts[HandLandmarks.INDEX_TIP]
            wrist, middle_mcp = pts[HandLandmarks.WRIST], pts[HandLandmarks.MIDDLE_MCP]
            palm = wrist.distance_to(middle_mcp)
            tip_dist = thumb.distance_to(index)
            ratio = tip_dist / palm if palm > 1.0 else 1.0
            infos.append(HandInfo(
                points=pts,
                side='L' if wrist.x < w / 2 else 'R',
                pinch_point=thumb.lerp(index, 0.5),
                pinch_ratio=ratio,
                pinching=False,
            ))

        # With two hands, left/right is simply sorted by x position.
        infos.sort(key=lambda hi: hi.points[HandLandmarks.WRIST].x)
        if len(infos) >= 2:
            infos[0].side = 'L'
            infos[1].side = 'R'
            infos = infos[:2]

        # Hysteresis so a pinch does not flicker on the threshold
        for hi in infos:
            prev = self._prev_pinch.get(hi.side, False)
            hi.pinching = hi.pinch_ratio < (PINCH_OFF_RATIO if prev else PINCH_ON_RATIO)
            self._prev_pinch[hi.side] = hi.pinching
        return infos

    # ------------------------------------------------------------------ gestures
    def _update_gestures(self, frame: np.ndarray, w: int, h: int):
        st = self.state
        left = next((hi for hi in st.hands if hi.side == 'L'), None)
        right = next((hi for hi in st.hands if hi.side == 'R'), None)
        both = bool(left and right and left.pinching and right.pinching)
        st.both_hands_pinch = both
        grab_radius = max(30.0, 0.045 * max(w, h))

        if both:
            st.release_frames = 0
            lc, rc = left.pinch_point, right.pinch_point
            cv2.line(frame, lc.to_tuple(), rc.to_tuple(), COLORS['pinch_active'], 2, cv2.LINE_AA)

            if st.box is None:
                # ---- CREATE: preview box from start pinch points to current ones
                if not st.box_creating:
                    st.box_creating = True
                    st.creation_start = (Point2D(lc.x, lc.y), Point2D(rc.x, rc.y))
                st.creation_last = (Point2D(lc.x, lc.y), Point2D(rc.x, rc.y))
                preview = make_box_from_points([*st.creation_start, lc, rc])
                if preview.width >= MIN_BOX_SIZE and preview.height >= MIN_BOX_SIZE:
                    preview.draw(frame, preview=True, show_handles=False)
                    draw_text(frame, "RELEASE TO CONFIRM", (w // 2 - 110, h // 2), 0.7,
                              COLORS['pinch_active'])
                else:
                    draw_text(frame, "PULL HANDS APART...", (w // 2 - 110, h // 2), 0.7,
                              COLORS['pinch_active'])
                return

            # ---- MANIPULATE existing box
            box = st.box
            if box.drag_corner is None and not box.is_moving:
                for hi, hp in ((left, lc), (right, rc)):
                    idx = box.get_corner_index(hp, grab_radius)
                    if idx is not None:
                        box.drag_corner = idx
                        box.drag_side = hi.side
                        break
                else:
                    for hi, hp in ((left, lc), (right, rc)):
                        if box.contains(hp):
                            box.is_moving = True
                            box.move_side = hi.side
                            box.move_anchor = Point2D(hp.x, hp.y)
                            box.move_start_tl = Point2D(box.top_left.x, box.top_left.y)
                            box.move_start_br = Point2D(box.bottom_right.x, box.bottom_right.y)
                            break

            if box.drag_corner is not None:
                active = lc if box.drag_side == 'L' else rc
                box.set_corner(box.drag_corner, active, w, h)
            elif box.is_moving and box.move_anchor is not None:
                active = lc if box.move_side == 'L' else rc
                box.move_to(active.x - box.move_anchor.x, active.y - box.move_anchor.y, w, h)
        else:
            # ---- Hands no longer both pinching
            if st.box_creating:
                st.release_frames += 1
                if st.release_frames >= RELEASE_CONFIRM_FRAMES:
                    if st.creation_start is not None and st.creation_last is not None:
                        box = make_box_from_points([*st.creation_start, *st.creation_last])
                        box.clamp(w, h)
                        if box.width >= MIN_BOX_SIZE and box.height >= MIN_BOX_SIZE:
                            st.box = box
                            print(f"Box created: {box.top_left.to_tuple()} -> {box.bottom_right.to_tuple()}", flush=True)
                    st.box_creating = False
                    st.creation_start = None
                    st.creation_last = None
                    st.release_frames = 0
            if st.box is not None:
                if st.box.drag_corner is not None or st.box.is_moving:
                    st.release_frames += 1
                    if st.release_frames >= 1:
                        st.box.drag_corner = None
                        st.box.drag_side = None
                        st.box.is_moving = False
                        st.box.move_side = None
                        st.box.move_anchor = None
                        st.release_frames = 0

    # ------------------------------------------------------------------ render
    def _render(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        st = self.state
        annotated = frame  # draw in place - fastest

        # ---- HANDS
        for hi in st.hands:
            pts = hi.points
            draw_connections(annotated, pts, HAND_CONNECTIONS, COLORS['hand_connections'], 2)
            draw_points(annotated, pts, COLORS['hand'], 3)
            thumb, index = pts[HandLandmarks.THUMB_TIP], pts[HandLandmarks.INDEX_TIP]
            pinch_color = COLORS['pinch_active'] if hi.pinching else COLORS['pinch_inactive']
            cv2.line(annotated, thumb.to_tuple(), index.to_tuple(), pinch_color, 2, cv2.LINE_AA)
            cv2.circle(annotated, thumb.to_tuple(), 7, pinch_color, -1)
            cv2.circle(annotated, index.to_tuple(), 7, pinch_color, -1)
            cv2.circle(annotated, hi.pinch_point.to_tuple(), 4, (255, 255, 255), -1)

        # ---- FACE
        st.face_points = None
        raw = st.face_raw
        if raw:
            st.face_points = [landmark_to_point(lm, w, h) for lm in raw]
            lips_outer = points_from_indices(raw, FaceLandmarks.LIPS_OUTER, w, h)
            lips_inner = points_from_indices(raw, FaceLandmarks.LIPS_INNER, w, h)
            draw_points(annotated, lips_outer, COLORS['lips_outer'], 2)
            draw_points(annotated, lips_inner, COLORS['lips_inner'], 2)
            st.lip_openness = calculate_lip_openness(lips_inner)

            left_eye = points_from_indices(raw, FaceLandmarks.LEFT_EYE, w, h)
            right_eye = points_from_indices(raw, FaceLandmarks.RIGHT_EYE, w, h)
            left_iris = points_from_indices(raw, FaceLandmarks.LEFT_IRIS, w, h)
            right_iris = points_from_indices(raw, FaceLandmarks.RIGHT_IRIS, w, h)
            draw_points(annotated, left_eye, COLORS['left_eye'], 1)
            draw_points(annotated, right_eye, COLORS['right_eye'], 1)
            draw_points(annotated, left_iris, COLORS['iris'], 3)
            draw_points(annotated, right_iris, COLORS['iris'], 3)

            if left_eye and left_iris and right_eye and right_iris:
                lg = calculate_eye_gaze(left_eye, left_iris)
                rg = calculate_eye_gaze(right_eye, right_iris)
                st.left_eye_gaze, st.right_eye_gaze = lg, rg
                lc, rc = center_of(left_eye), center_of(right_eye)
                cv2.arrowedLine(annotated, lc.to_tuple(),
                                (int(lc.x + lg.x * 50), int(lc.y + lg.y * 50)),
                                COLORS['gaze'], 2, tipLength=0.3)
                cv2.arrowedLine(annotated, rc.to_tuple(),
                                (int(rc.x + rg.x * 50), int(rc.y + rg.y * 50)),
                                COLORS['gaze'], 2, tipLength=0.3)

        # ---- GESTURES (preview / manipulation)
        self._update_gestures(annotated, w, h)

        # ---- CONFIRMED BOX (drawn last so it covers the video + landmarks)
        if st.box is not None:
            st.box.draw(annotated, active_corner=st.box.drag_corner)

        # ---- UI
        self._draw_ui(annotated, w, h)
        return annotated

    def _draw_ui(self, frame: np.ndarray, w: int, h: int):
        st = self.state
        draw_text(frame, f"OpenFace v{VERSION}", (12, 34), 0.7)
        draw_text(frame, f"FPS: {self.fps:.0f}", (w - 130, 34), 0.7, COLORS['fps'])
        draw_text(frame, f"CAM {self.width}x{self.height} @ {self.cam_fps:.0f} ({self.backend_name})",
                  (w - 290, 64), 0.5, COLORS['text_dim'])

        y = 70
        if st.face_points is not None:
            draw_text(frame, "FACE: TRACKING", (12, y), 0.55, COLORS['pinch_active'])
        else:
            draw_text(frame, "FACE: LOST", (12, y), 0.55, COLORS['pinch_inactive'])
        y += 28

        if st.both_hands_pinch:
            draw_text(frame, "BOTH HANDS PINCH", (12, y), 0.55, COLORS['pinch_active'])
        else:
            l = next((hi for hi in st.hands if hi.side == 'L'), None)
            r = next((hi for hi in st.hands if hi.side == 'R'), None)
            ltxt = f"L {l.pinch_ratio:.2f}" if l else "L --"
            rtxt = f"R {r.pinch_ratio:.2f}" if r else "R --"
            draw_text(frame, f"HANDS: {ltxt}  {rtxt} (pinch < {PINCH_ON_RATIO:.2f})",
                      (12, y), 0.5, COLORS['text_dim'])
        y += 28

        draw_text(frame, f"LIPS OPEN: {st.lip_openness:.3f}", (12, y), 0.5, COLORS['text_dim'])
        y += 28

        if st.box is not None:
            state = " DRAG" if st.box.drag_corner is not None else (" MOVE" if st.box.is_moving else "")
            draw_text(frame, f"BOX: {st.box.width:.0f}x{st.box.height:.0f}{state}", (12, y), 0.55,
                      COLORS['box_corner_active'] if state else COLORS['text'])
        elif st.box_creating:
            draw_text(frame, "BOX: PREVIEW", (12, y), 0.55, COLORS['pinch_active'])
        else:
            draw_text(frame, "BOX: none", (12, y), 0.55, COLORS['text_dim'])

        # Bottom help
        lines = [
            "GESTURES: pinch BOTH hands (thumb+index) and pull apart -> release = confirm",
            "RESIZE: pinch a corner and drag  |  MOVE: pinch inside the box and drag",
            "KEYS: q/ESC = quit   r = reset box   s = screenshot   c = auto-commit on/off",
        ]
        for i, t in enumerate(lines):
            draw_text(frame, t, (12, h - 62 + i * 22), 0.45, COLORS['text_dim'])

    def _tick_fps(self):
        self._fps_frames += 1
        now = time.perf_counter()
        dt = now - self._fps_t0
        if dt >= 0.5:
            self.fps = self._fps_frames / dt
            self._fps_frames = 0
            self._fps_t0 = now

    # ------------------------------------------------------------------ auto-commit
    def _start_commit_thread(self):
        if not (REPO_PATH / ".git").exists():
            return
        self._commit_thread = threading.Thread(target=self._commit_loop, name="auto-commit", daemon=True)
        self._commit_thread.start()

    def _run_git(self, args: List[str]) -> subprocess.CompletedProcess:
        return subprocess.run(["git", *args], cwd=str(REPO_PATH), capture_output=True, text=True, timeout=25)

    def _commit_now(self) -> bool:
        with self._commit_lock:
            try:
                status = self._run_git(["status", "--porcelain"])
                if not status.stdout.strip():
                    return False
                self._run_git(["add", "-A"])
                msg = f"Auto-commit: OpenFace v{VERSION} - {time.strftime('%Y-%m-%d %H:%M:%S')}"
                commit = self._run_git(["commit", "-m", msg])
                if commit.returncode != 0:
                    return False
                # -u origin HEAD also works when the branch has no upstream yet
                push = self._run_git(["push", "-u", GITHUB_REMOTE, "HEAD"])
                if push.returncode != 0:
                    print(f"Auto-commit push failed: {push.stderr.strip()}", flush=True)
                    return False
                print(f"Auto-committed: {msg}", flush=True)
                return True
            except Exception as e:
                print(f"Auto-commit error: {e}", flush=True)
                return False

    def _commit_loop(self):
        while not self._stop_event.wait(COMMIT_INTERVAL):
            if self.auto_commit and not self._shutdown:
                self._commit_now()

    # ------------------------------------------------------------------ main loop
    def _show_splash(self):
        """Show the window immediately while the camera initializes."""
        try:
            splash = np.full((720, 1280, 3), 24, np.uint8)
            cv2.putText(splash, f"OpenFace v{VERSION}", (420, 320),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(splash, "Starting camera...", (500, 390),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(splash, "MSMF camera init can take up to ~30 seconds", (370, 440),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WINDOW_NAME, 1280, 720)
            cv2.imshow(WINDOW_NAME, splash)
            cv2.waitKey(1)
        except cv2.error:
            pass

    def run(self, benchmark_seconds: float = 0.0):
        benchmark = benchmark_seconds > 0
        if not benchmark:
            self._show_splash()
        self.start_camera()
        print(f"\n=== OpenFace v{VERSION} ===", flush=True)
        print("  q / ESC : quit (or just close the window)", flush=True)
        print("  r       : reset box", flush=True)
        print("  s       : save screenshot", flush=True)
        print("  c       : toggle auto-commit", flush=True)
        print("  Gesture : pinch BOTH hands (thumb+index) + pull apart -> release = box", flush=True)
        print("=====================================\n", flush=True)

        if not benchmark:
            # If the splash window was already closed while the camera was
            # initializing, do not resurrect it - just exit.
            try:
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    return
            except cv2.error:
                return
            self._start_commit_thread()
            try:
                cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(WINDOW_NAME, self.width, self.height)
            except cv2.error:
                pass

        self.running = True
        self._fps_t0 = time.perf_counter()
        bench_t0 = time.perf_counter()
        bench_frames = 0

        try:
            while self.running and not self._shutdown:
                ret, frame = self.cap.read()
                if not ret or frame is None:
                    self._read_fails += 1
                    if self._read_fails > 30:
                        print("Camera read failed repeatedly - stopping.", flush=True)
                        break
                    time.sleep(0.005)
                    continue
                self._read_fails = 0

                frame = cv2.flip(frame, 1)
                self._detect(frame)
                self.state.hands = self._analyze_hands(self.width, self.height)
                annotated = self._render(frame)
                self._tick_fps()

                if benchmark:
                    bench_frames += 1
                    if time.perf_counter() - bench_t0 >= benchmark_seconds:
                        break
                    continue

                cv2.imshow(WINDOW_NAME, annotated)
                key = cv2.waitKey(1) & 0xFF

                # Window closed with the X button? getWindowProperty drops to 0
                # (or raises) once the window is gone -> leave the loop cleanly.
                try:
                    visible = cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE)
                except cv2.error:
                    break
                if visible < 1:
                    break

                if key in (ord('q'), 27):  # q or ESC
                    break
                elif key == ord('r'):
                    self.state.box = None
                    self.state.box_creating = False
                    self.state.creation_start = None
                    self.state.creation_last = None
                    self.state.release_frames = 0
                    print("Box reset", flush=True)
                elif key == ord('s'):
                    ts = time.strftime("%Y%m%d_%H%M%S")
                    path = REPO_PATH / f"openface_{ts}.png"
                    cv2.imwrite(str(path), annotated)
                    print(f"Saved: {path.name}", flush=True)
                elif key == ord('c'):
                    self.auto_commit = not self.auto_commit
                    print(f"Auto-commit: {'ON' if self.auto_commit else 'OFF'}", flush=True)
        finally:
            if benchmark:
                dt = max(1e-6, time.perf_counter() - bench_t0)
                print(f"BENCHMARK: {bench_frames} frames in {dt:.2f}s = {bench_frames / dt:.1f} fps "
                      f"(hand detects {self.hand_detects}, face detects {self.face_detects}, "
                      f"camera read {self.capture_rate:.1f} fps, {self.width}x{self.height} {self.backend_name})",
                      flush=True)
            self.stop_camera()


# ============================================================================
# ENTRY POINT
# ============================================================================

def main():
    import argparse

    parser = argparse.ArgumentParser(description="OpenFace v0.1.0 - Face/Hand/Eye/Lip Tracking")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=MAX_WIDTH)
    parser.add_argument("--height", type=int, default=MAX_HEIGHT)
    parser.add_argument("--benchmark", type=float, default=0.0,
                        help="Run headless for N seconds and print measured FPS")
    parser.add_argument("--version", action="version", version=f"OpenFace {VERSION}")
    args = parser.parse_args()

    try:
        import mediapipe, cv2 as _cv2, numpy  # noqa: F401
    except ImportError as e:
        print(f"Missing dependency: {e}")
        print("pip install -r requirements.txt")
        sys.exit(1)

    try:
        tracker = OpenFaceTracker(args.camera, args.width, args.height)
    except Exception as e:
        print(f"Startup error: {e}")
        sys.exit(1)

    def signal_handler(sig, frame):
        tracker._shutdown = True
        tracker.running = False

    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, signal_handler)
            except (ValueError, OSError):
                pass

    atexit.register(tracker.stop_camera)

    try:
        tracker.run(benchmark_seconds=args.benchmark)
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        tracker.stop_camera()


if __name__ == "__main__":
    main()
