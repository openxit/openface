#!/usr/bin/env python3
"""
OpenFace - Advanced Face, Hand, Eye & Lip Tracking with Gesture-Controlled Box
Version: 0.1.0

Features:
- Real-time camera feed with face tracking (468 landmarks)
- Precise lip tracking (inner/outer lip landmarks)
- Eye tracking (iris, pupil, gaze direction)
- Hand tracking (21 landmarks per hand)
- Gesture: Pinch with both hands (thumbs + index fingers) to create/resize a draggable box
- Box manipulation: drag corners, move, resize
- Auto-commit to GitHub via gh CLI
- High FPS optimized
"""

import cv2
import numpy as np
import math
import time
import subprocess
import sys
import os
import signal
import atexit
from dataclasses import dataclass, field
from typing import Optional, Tuple, List
from pathlib import Path

# MediaPipe Tasks API (v1.x)
from mediapipe.tasks.python.vision import (
    FaceLandmarker, FaceLandmarkerOptions,
    HandLandmarker, HandLandmarkerOptions,
    RunningMode
)
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision.core.image import Image, ImageFormat

# ============================================================================
# CONFIGURATION & CONSTANTS
# ============================================================================

VERSION = "0.1.0"
REPO_PATH = Path(__file__).parent
GITHUB_REMOTE = "origin"

# MediaPipe landmark indices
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
    THUMB_MCP = 2
    INDEX_MCP = 5
    MIDDLE_MCP = 9
    RING_MCP = 13
    PINKY_MCP = 17
    WRIST = 0

# Gesture thresholds
PINCH_THRESHOLD = 0.045  # Normalized distance for pinch detection
MIN_BOX_SIZE = 40  # Minimum box size in pixels
CORNER_GRAB_RADIUS = 25  # Radius to grab corners

# Colors (BGR)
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
    'box': (0, 0, 0),
    'box_corner': (0, 255, 255),
    'box_corner_active': (0, 165, 255),
    'text': (255, 255, 255),
    'text_bg': (0, 0, 0),
    'fps': (0, 255, 0),
    'box_border': (0, 0, 0),
}

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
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
class Box:
    """Draggable, resizable box with 4 corners - fully black with visible border"""
    top_left: Point2D
    bottom_right: Point2D
    border_thickness: int = 4
    corner_radius: int = 12
    is_dragging: bool = False
    drag_corner: Optional[int] = None  # 0=TL, 1=TR, 2=BR, 3=BL
    alpha: float = 0.85  # Box opacity (0.85 = very dark)
    
    @property
    def top_right(self) -> Point2D:
        return Point2D(self.bottom_right.x, self.top_left.y)
    
    @property
    def bottom_left(self) -> Point2D:
        return Point2D(self.top_left.x, self.bottom_right.y)
    
    @property
    def center(self) -> Point2D:
        return Point2D(
            (self.top_left.x + self.bottom_right.x) / 2,
            (self.top_left.y + self.bottom_right.y) / 2
        )
    
    @property
    def width(self) -> float:
        return abs(self.bottom_right.x - self.top_left.x)
    
    @property
    def height(self) -> float:
        return abs(self.bottom_right.y - self.top_left.y)
    
    @property
    def corners(self) -> List[Point2D]:
        return [self.top_left, self.top_right, self.bottom_right, self.bottom_left]
    
    def get_corner_index(self, point: Point2D) -> Optional[int]:
        for i, corner in enumerate(self.corners):
            if corner.distance_to(point) < CORNER_GRAB_RADIUS:
                return i
        return None
    
    def set_corner(self, index: int, point: Point2D):
        min_size = MIN_BOX_SIZE
        if index == 0:  # Top-left
            self.top_left.x = min(point.x, self.bottom_right.x - min_size)
            self.top_left.y = min(point.y, self.bottom_right.y - min_size)
        elif index == 1:  # Top-right
            self.bottom_right.x = max(point.x, self.top_left.x + min_size)
            self.top_left.y = min(point.y, self.bottom_right.y - min_size)
        elif index == 2:  # Bottom-right
            self.bottom_right.x = max(point.x, self.top_left.x + min_size)
            self.bottom_right.y = max(point.y, self.top_left.y + min_size)
        elif index == 3:  # Bottom-left
            self.top_left.x = min(point.x, self.bottom_right.x - min_size)
            self.bottom_right.y = max(point.y, self.top_left.y + min_size)
    
    def draw(self, frame: np.ndarray, active_corner: Optional[int] = None):
        """Draw fully black box with border and corner handles"""
        tl = self.top_left.to_tuple()
        br = self.bottom_right.to_tuple()
        
        # Draw FILLED black box with high opacity
        overlay = frame.copy()
        cv2.rectangle(overlay, tl, br, COLORS['box'], -1)
        cv2.addWeighted(overlay, self.alpha, frame, 1 - self.alpha, 0, frame)
        
        # Draw thick border
        cv2.rectangle(frame, tl, br, COLORS['box_border'], self.border_thickness)
        
        # Draw inner highlight border for contrast
        inner_tl = (tl[0] + 2, tl[1] + 2)
        inner_br = (br[0] - 2, br[1] - 2)
        cv2.rectangle(frame, inner_tl, inner_br, (40, 40, 40), 1)
        
        # Draw corner handles
        for i, corner in enumerate(self.corners):
            c = corner.to_tuple()
            color = COLORS['box_corner_active'] if i == active_corner else COLORS['box_corner']
            # Outer circle
            cv2.circle(frame, c, self.corner_radius + 2, (0, 0, 0), -1)
            # Main handle
            cv2.circle(frame, c, self.corner_radius, color, -1)
            # Inner dot
            cv2.circle(frame, c, 4, (0, 0, 0), -1)

@dataclass
class TrackingState:
    face_landmarks: Optional[List[Point2D]] = None
    left_hand_landmarks: Optional[List[Point2D]] = None
    right_hand_landmarks: Optional[List[Point2D]] = None
    left_eye_gaze: Optional[Point2D] = None
    right_eye_gaze: Optional[Point2D] = None
    lip_openness: float = 0.0
    left_pinch_distance: float = 0.0
    right_pinch_distance: float = 0.0
    both_hands_pinch: bool = False
    box: Optional[Box] = None
    box_creating: bool = False
    creation_start_points: Tuple[Optional[Point2D], Optional[Point2D]] = (None, None)

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def landmark_to_point(landmark, width: int, height: int) -> Point2D:
    return Point2D(landmark.x * width, landmark.y * height)

def get_landmark_points(landmarks_list: List, indices: List[int], width: int, height: int) -> List[Point2D]:
    return [landmark_to_point(landmarks_list[i], width, height) for i in indices if i < len(landmarks_list)]

def calculate_pinch_distance(landmarks: List[Point2D]) -> float:
    if len(landmarks) > max(HandLandmarks.THUMB_TIP, HandLandmarks.INDEX_TIP):
        return landmarks[HandLandmarks.THUMB_TIP].distance_to(landmarks[HandLandmarks.INDEX_TIP])
    return float('inf')

def calculate_lip_openness(landmarks: List[Point2D]) -> float:
    if len(landmarks) < 20:
        return 0.0
    top_lip = landmarks[13]
    bottom_lip = landmarks[14]
    left_corner = landmarks[0]
    right_corner = landmarks[10]
    lip_height = top_lip.distance_to(bottom_lip)
    lip_width = left_corner.distance_to(right_corner)
    return lip_height / lip_width if lip_width > 0 else 0.0

def calculate_eye_gaze(eye_landmarks: List[Point2D], iris_landmarks: List[Point2D]) -> Point2D:
    if not eye_landmarks or not iris_landmarks:
        return Point2D(0, 0)
    eye_center_x = sum(p.x for p in eye_landmarks) / len(eye_landmarks)
    eye_center_y = sum(p.y for p in eye_landmarks) / len(eye_landmarks)
    iris_center_x = sum(p.x for p in iris_landmarks) / len(iris_landmarks)
    iris_center_y = sum(p.y for p in iris_landmarks) / len(iris_landmarks)
    gaze_x = (iris_center_x - eye_center_x) * 10
    gaze_y = (iris_center_y - eye_center_y) * 10
    return Point2D(gaze_x, gaze_y)

def draw_landmarks(frame: np.ndarray, points: List[Point2D], color: Tuple[int, int, int], radius: int = 2, thickness: int = -1):
    for point in points:
        cv2.circle(frame, point.to_tuple(), radius, color, thickness)

def draw_connections(frame: np.ndarray, points: List[Point2D], connections: List[Tuple[int, int]], color: Tuple[int, int, int], thickness: int = 1):
    for start_idx, end_idx in connections:
        if start_idx < len(points) and end_idx < len(points):
            cv2.line(frame, points[start_idx].to_tuple(), points[end_idx].to_tuple(), color, thickness)

def draw_text_with_bg(frame: np.ndarray, text: str, position: Tuple[int, int],
                      font_scale: float = 0.6, color: Tuple[int, int, int] = COLORS['text'],
                      bg_color: Tuple[int, int, int] = COLORS['text_bg'], thickness: int = 1):
    (text_w, text_h), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    x, y = position
    cv2.rectangle(frame, (x - 3, y - text_h - 3), (x + text_w + 3, y + baseline + 3), bg_color, -1)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness, cv2.LINE_AA)

# ============================================================================
# MAIN TRACKER CLASS
# ============================================================================

class OpenFaceTracker:
    def __init__(self, camera_index: int = 0, width: int = 1920, height: int = 1080):
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.running = False
        self.state = TrackingState()
        
        # Initialize MediaPipe Tasks API
        self._init_landmarkers()
        
        # Camera
        self.cap = None
        
        # FPS tracking
        self.fps = 0
        self.frame_count = 0
        self.last_fps_time = time.time()
        self.frame_timestamp_ms = 0
        
        # GitHub auto-commit
        self.last_commit_time = 0
        self.commit_interval = 30
        
        # Shutdown flag to prevent restart
        self._shutdown = False
        
    def _init_landmarkers(self):
        """Initialize MediaPipe landmarkers with optimized settings"""
        model_dir = REPO_PATH / 'models'
        
        # Face landmarker
        base_options = BaseOptions(model_asset_path=str(model_dir / 'face_landmarker.task'))
        options = FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.face_landmarker = FaceLandmarker.create_from_options(options)
        
        # Hand landmarker
        base_options = BaseOptions(model_asset_path=str(model_dir / 'hand_landmarker.task'))
        options = HandLandmarkerOptions(
            base_options=base_options,
            running_mode=RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.hand_landmarker = HandLandmarker.create_from_options(options)
    
    def start_camera(self):
        """Initialize camera with best backend and resolution"""
        # Try backends in order of preference on Windows
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
        # Try 1080p first, then 720p
        resolutions = [(1920, 1080), (1280, 720), (640, 480)]
        
        for backend in backends:
            for w, h in resolutions:
                print(f"Trying backend {backend} at {w}x{h}...")
                self.cap = cv2.VideoCapture(self.camera_index, backend)
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
                self.cap.set(cv2.CAP_PROP_FPS, 60)  # Request high FPS
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M','J','P','G'))
                
                if self.cap.isOpened():
                    # Test read
                    ret, test_frame = self.cap.read()
                    if ret and test_frame is not None:
                        actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                        actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                        actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
                        self.width = actual_width
                        self.height = actual_height
                        print(f"Camera started: {actual_width}x{actual_height} @ {actual_fps:.0f}fps (backend: {backend})")
                        return
                    self.cap.release()
        
        raise RuntimeError(f"Could not open camera {self.camera_index}")
        
    def stop_camera(self):
        """Release camera and landmarkers"""
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        if hasattr(self, 'face_landmarker'):
            self.face_landmarker.close()
        if hasattr(self, 'hand_landmarker'):
            self.hand_landmarker.close()
    
    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """Process a single frame - optimized for speed"""
        h, w = frame.shape[:2]
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = Image(image_format=ImageFormat.SRGB, data=rgb_frame)
        
        # Process face and hands in parallel (MediaPipe handles internally)
        face_result = self.face_landmarker.detect_for_video(mp_image, self.frame_timestamp_ms)
        hand_result = self.hand_landmarker.detect_for_video(mp_image, self.frame_timestamp_ms)
        
        annotated = frame  # Draw directly on frame for speed
        
        # ---- FACE TRACKING ----
        if face_result.face_landmarks:
            face_lms = face_result.face_landmarks[0]
            all_face = [landmark_to_point(lm, w, h) for lm in face_lms]
            self.state.face_landmarks = all_face
            
            # Lips
            lips_outer = get_landmark_points(face_lms, FaceLandmarks.LIPS_OUTER, w, h)
            lips_inner = get_landmark_points(face_lms, FaceLandmarks.LIPS_INNER, w, h)
            draw_landmarks(annotated, lips_outer, COLORS['lips_outer'], 2)
            draw_landmarks(annotated, lips_inner, COLORS['lips_inner'], 2)
            self.state.lip_openness = calculate_lip_openness(lips_inner)
            
            # Eyes
            left_eye = get_landmark_points(face_lms, FaceLandmarks.LEFT_EYE, w, h)
            right_eye = get_landmark_points(face_lms, FaceLandmarks.RIGHT_EYE, w, h)
            left_iris = get_landmark_points(face_lms, FaceLandmarks.LEFT_IRIS, w, h)
            right_iris = get_landmark_points(face_lms, FaceLandmarks.RIGHT_IRIS, w, h)
            
            draw_landmarks(annotated, left_eye, COLORS['left_eye'], 1)
            draw_landmarks(annotated, right_eye, COLORS['right_eye'], 1)
            draw_landmarks(annotated, left_iris, COLORS['iris'], 3)
            draw_landmarks(annotated, right_iris, COLORS['iris'], 3)
            
            # Gaze
            left_gaze = calculate_eye_gaze(left_eye, left_iris)
            right_gaze = calculate_eye_gaze(right_eye, right_iris)
            self.state.left_eye_gaze = left_gaze
            self.state.right_eye_gaze = right_gaze
            
            left_eye_c = Point2D(sum(p.x for p in left_eye)/len(left_eye), sum(p.y for p in left_eye)/len(left_eye))
            right_eye_c = Point2D(sum(p.x for p in right_eye)/len(right_eye), sum(p.y for p in right_eye)/len(right_eye))
            cv2.arrowedLine(annotated, left_eye_c.to_tuple(),
                          (int(left_eye_c.x + left_gaze.x * 50), int(left_eye_c.y + left_gaze.y * 50)),
                          COLORS['gaze'], 2, tipLength=0.3)
            cv2.arrowedLine(annotated, right_eye_c.to_tuple(),
                          (int(right_eye_c.x + right_gaze.x * 50), int(right_eye_c.y + right_gaze.y * 50)),
                          COLORS['gaze'], 2, tipLength=0.3)
        
        # ---- HAND TRACKING ----
        left_hand = None
        right_hand = None
        
        if hand_result.hand_landmarks:
            for i, hand_lms in enumerate(hand_result.hand_landmarks):
                handedness = "Right"
                if hand_result.handedness and i < len(hand_result.handedness):
                    handedness = hand_result.handedness[i][0].category_name
                
                points = [landmark_to_point(lm, w, h) for lm in hand_lms]
                draw_connections(annotated, points, HAND_CONNECTIONS, COLORS['hand_connections'], 2)
                draw_landmarks(annotated, points, COLORS['hand'], 3)
                
                # Thumb & index tips
                thumb = points[HandLandmarks.THUMB_TIP]
                index = points[HandLandmarks.INDEX_TIP]
                cv2.circle(annotated, thumb.to_tuple(), 7, COLORS['pinch_active'], -1)
                cv2.circle(annotated, index.to_tuple(), 7, COLORS['pinch_active'], -1)
                cv2.line(annotated, thumb.to_tuple(), index.to_tuple(), COLORS['pinch_active'], 2)
                
                pinch_dist = thumb.distance_to(index)
                
                if handedness == "Left":
                    left_hand = points
                    self.state.left_pinch_distance = pinch_dist
                else:
                    right_hand = points
                    self.state.right_pinch_distance = pinch_dist
        
        self.state.left_hand_landmarks = left_hand
        self.state.right_hand_landmarks = right_hand
        
        # ---- GESTURE DETECTION ----
        self._process_gestures(annotated, w, h)
        
        # ---- DRAW BOX ----
        if self.state.box:
            active_corner = self.state.box.drag_corner if self.state.box.is_dragging else None
            self.state.box.draw(annotated, active_corner)
        
        # ---- UI ----
        self._draw_ui(annotated, w, h)
        
        return annotated
    
    def _process_gestures(self, frame: np.ndarray, w: int, h: int):
        max_dim = max(w, h)
        left_pinch = (self.state.left_hand_landmarks and 
                      self.state.left_pinch_distance < PINCH_THRESHOLD * max_dim)
        right_pinch = (self.state.right_hand_landmarks and 
                       self.state.right_pinch_distance < PINCH_THRESHOLD * max_dim)
        
        self.state.both_hands_pinch = left_pinch and right_pinch
        
        # Pinch status
        status = "BOTH PINCH" if self.state.both_hands_pinch else f"L:{'Y' if left_pinch else 'N'} R:{'Y' if right_pinch else 'N'}"
        draw_text_with_bg(frame, status, (10, 60), 0.7, 
                         COLORS['pinch_active'] if self.state.both_hands_pinch else COLORS['pinch_inactive'])
        
        if self.state.both_hands_pinch and self.state.left_hand_landmarks and self.state.right_hand_landmarks:
            left_thumb = self.state.left_hand_landmarks[HandLandmarks.THUMB_TIP]
            left_index = self.state.left_hand_landmarks[HandLandmarks.INDEX_TIP]
            right_thumb = self.state.right_hand_landmarks[HandLandmarks.THUMB_TIP]
            right_index = self.state.right_hand_landmarks[HandLandmarks.INDEX_TIP]
            
            left_c = left_thumb.lerp(left_index, 0.5)
            right_c = right_thumb.lerp(right_index, 0.5)
            
            cv2.line(frame, left_c.to_tuple(), right_c.to_tuple(), COLORS['pinch_active'], 3)
            
            if not self.state.box and not self.state.box_creating:
                self.state.box_creating = True
                self.state.creation_start_points = (left_c, right_c)
                draw_text_with_bg(frame, "CREATING BOX...", (w//2 - 100, h//2), 1.0, COLORS['pinch_active'])
            
            elif self.state.box_creating and not self.state.box:
                self.state.creation_start_points = (left_c, right_c)
                tl = Point2D(min(left_c.x, right_c.x), min(left_c.y, right_c.y))
                br = Point2D(max(left_c.x, right_c.x), max(left_c.y, right_c.y))
                if br.x - tl.x > MIN_BOX_SIZE and br.y - tl.y > MIN_BOX_SIZE:
                    Box(tl, br).draw(frame)
                    draw_text_with_bg(frame, "RELEASE TO CONFIRM", (w//2 - 120, h//2 + 40), 0.7, COLORS['pinch_active'])
            
            elif self.state.box:
                if not self.state.box.is_dragging:
                    for hand_c in [left_c, right_c]:
                        corner_idx = self.state.box.get_corner_index(hand_c)
                        if corner_idx is not None:
                            self.state.box.is_dragging = True
                            self.state.box.drag_corner = corner_idx
                            break
                
                if self.state.box.is_dragging and self.state.box.drag_corner is not None:
                    active = left_c if left_pinch else right_c
                    self.state.box.set_corner(self.state.box.drag_corner, active)
        
        else:
            if self.state.box_creating and not self.state.box:
                left_c, right_c = self.state.creation_start_points
                if left_c and right_c:
                    tl = Point2D(min(left_c.x, right_c.x), min(left_c.y, right_c.y))
                    br = Point2D(max(left_c.x, right_c.x), max(left_c.y, right_c.y))
                    if br.x - tl.x > MIN_BOX_SIZE and br.y - tl.y > MIN_BOX_SIZE:
                        self.state.box = Box(tl, br)
                        print(f"Box created: {tl.to_tuple()} -> {br.to_tuple()}")
            
            if self.state.box and self.state.box.is_dragging:
                self.state.box.is_dragging = False
                self.state.box.drag_corner = None
            
            self.state.box_creating = False
            self.state.creation_start_points = (None, None)
    
    def _draw_ui(self, frame: np.ndarray, w: int, h: int):
        self.frame_count += 1
        now = time.time()
        if now - self.last_fps_time >= 1.0:
            self.fps = self.frame_count / (now - self.last_fps_time)
            self.frame_count = 0
            self.last_fps_time = now
        
        draw_text_with_bg(frame, f"FPS: {self.fps:.1f}", (w - 130, 35), 0.7, COLORS['fps'])
        draw_text_with_bg(frame, f"OpenFace v{VERSION}", (10, 35), 0.7)
        
        y = 95
        if self.state.face_landmarks:
            draw_text_with_bg(frame, "FACE: TRACKING", (10, y), 0.55, COLORS['pinch_active'])
        else:
            draw_text_with_bg(frame, "FACE: LOST", (10, y), 0.55, COLORS['pinch_inactive'])
        
        y += 28
        if self.state.left_hand_landmarks:
            draw_text_with_bg(frame, f"LEFT HAND: {self.state.left_pinch_distance:.0f}px", (10, y), 0.5)
        else:
            draw_text_with_bg(frame, "LEFT HAND: LOST", (10, y), 0.5, COLORS['pinch_inactive'])
        
        y += 28
        if self.state.right_hand_landmarks:
            draw_text_with_bg(frame, f"RIGHT HAND: {self.state.right_pinch_distance:.0f}px", (10, y), 0.5)
        else:
            draw_text_with_bg(frame, "RIGHT HAND: LOST", (10, y), 0.5, COLORS['pinch_inactive'])
        
        y += 28
        draw_text_with_bg(frame, f"LIP OPEN: {self.state.lip_openness:.3f}", (10, y), 0.5)
        
        y += 28
        if self.state.box:
            drag_str = " DRAGGING" if self.state.box.is_dragging else ""
            draw_text_with_bg(frame, f"BOX: {self.state.box.width:.0f}x{self.state.box.height:.0f}{drag_str}", 
                            (10, y), 0.55, COLORS['box_corner_active'] if self.state.box.is_dragging else COLORS['text'])
        
        # Instructions
        inst = [
            "GESTURES:",
            "- Pinch both hands (thumb+index) pull apart -> CREATE box",
            "- Release to confirm",
            "- Pinch corner to RESIZE/MOVE",
            "- Keys: q=quit r=reset s=shot c=auto-commit"
        ]
        for i, t in enumerate(inst):
            draw_text_with_bg(frame, t, (10, h - 150 + i * 22), 0.45, (200, 200, 200))
    
    def auto_commit(self):
        now = time.time()
        if now - self.last_commit_time < self.commit_interval:
            return
        try:
            result = subprocess.run(['git', 'status', '--porcelain'], cwd=REPO_PATH, capture_output=True, text=True)
            if result.stdout.strip():
                subprocess.run(['git', 'add', '-A'], cwd=REPO_PATH, check=True)
                msg = f"Auto-commit: OpenFace v{VERSION} - {time.strftime('%Y-%m-%d %H:%M:%S')}"
                subprocess.run(['git', 'commit', '-m', msg], cwd=REPO_PATH, check=True)
                subprocess.run(['git', 'push', GITHUB_REMOTE], cwd=REPO_PATH, check=True)
                print(f"Auto-committed: {msg}")
                self.last_commit_time = now
        except Exception:
            pass  # Silent fail
    
    def run(self):
        """Main loop - high FPS, clean shutdown"""
        print("Starting camera...")
        self.start_camera()
        self.running = True
        
        print(f"\n=== OpenFace v{VERSION} ===")
        print("Controls: q=quit r=reset s=screenshot c=auto-commit")
        print("Gesture: Pinch both hands -> pull apart -> box -> release")
        print("=====================================\n")
        
        auto_commit = True
        
        while self.running and not self._shutdown:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            self.frame_timestamp_ms = int(time.time() * 1000)
            annotated = self.process_frame(frame)
            cv2.imshow('OpenFace', annotated)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                self.state.box = None
                self.state.box_creating = False
                print("Box reset")
            elif key == ord('s'):
                ts = time.strftime('%Y%m%d_%H%M%S')
                cv2.imwrite(str(REPO_PATH / f"openface_{ts}.png"), annotated)
                print(f"Saved: openface_{ts}.png")
            elif key == ord('c'):
                auto_commit = not auto_commit
                print(f"Auto-commit: {'ON' if auto_commit else 'OFF'}")
            
            if auto_commit:
                self.auto_commit()
        
        self.stop_camera()
        print("Stopped cleanly")

# ============================================================================
# ENTRY POINT - with proper signal handling
# ============================================================================

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='OpenFace v0.1.0 - Face/Hand/Eye/Lip Tracking')
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--width', type=int, default=1920)
    parser.add_argument('--height', type=int, default=1080)
    parser.add_argument('--version', action='version', version=f'OpenFace {VERSION}')
    args = parser.parse_args()
    
    # Check deps
    try:
        import mediapipe, cv2, numpy
    except ImportError as e:
        print(f"Missing: {e}")
        print("pip install mediapipe opencv-python numpy")
        sys.exit(1)
    
    # Git init if needed
    if not (REPO_PATH / '.git').exists():
        subprocess.run(['git', 'init'], cwd=REPO_PATH)
        subprocess.run(['git', 'config', 'user.name', 'OpenFace Bot'], cwd=REPO_PATH)
        subprocess.run(['git', 'config', 'user.email', 'openface@local'], cwd=REPO_PATH)
        subprocess.run(['git', 'add', '-A'], cwd=REPO_PATH)
        subprocess.run(['git', 'commit', '-m', f'Initial: OpenFace v{VERSION}'], cwd=REPO_PATH)
        print("Git init done. Add remote: git remote add origin <url>")
    
    # Tracker
    tracker = OpenFaceTracker(args.camera, args.width, args.height)
    
    # Signal handlers for clean exit
    def signal_handler(sig, frame):
        print("\nShutdown signal received...")
        tracker._shutdown = True
        tracker.running = False
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    atexit.register(lambda: tracker.stop_camera())
    
    try:
        tracker.run()
    except KeyboardInterrupt:
        print("\nInterrupted")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        tracker.stop_camera()

if __name__ == '__main__':
    main()