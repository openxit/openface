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
"""

import cv2
import numpy as np
import math
import time
import subprocess
import sys
import os
from dataclasses import dataclass, field
from typing import Optional, Tuple, List
from enum import Enum
from pathlib import Path

# MediaPipe Tasks API (v1.x)
from mediapipe.tasks.python.vision import (
    FaceLandmarker, FaceLandmarkerOptions,
    HandLandmarker, HandLandmarkerOptions,
    RunningMode
)
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision.core.image import Image, ImageFormat
from mediapipe.tasks.python.vision.core.image_processing_options import ImageProcessingOptions

# ============================================================================
# CONFIGURATION & CONSTANTS
# ============================================================================

VERSION = "0.1.0"
REPO_PATH = Path(__file__).parent
GITHUB_REMOTE = "origin"

# MediaPipe landmark indices (Face Mesh 468 points)
class FaceLandmarks:
    # Lips outer contour
    LIPS_OUTER = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291]
    # Lips inner contour
    LIPS_INNER = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
    # Left eye
    LEFT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
    LEFT_IRIS = [474, 475, 476, 477]
    # Right eye
    RIGHT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
    RIGHT_IRIS = [469, 470, 471, 472]
    # Face oval
    FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]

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
PINCH_THRESHOLD = 0.04  # Normalized distance
MIN_BOX_SIZE = 50  # pixels
CORNER_GRAB_RADIUS = 20  # pixels

# Colors (BGR)
COLORS = {
    'lips_outer': (0, 255, 255),
    'lips_inner': (255, 0, 255),
    'left_eye': (255, 255, 0),
    'right_eye': (0, 255, 255),
    'iris': (255, 0, 0),
    'gaze': (0, 165, 255),
    'hand': (255, 255, 255),
    'hand_connections': (200, 200, 200),
    'pinch_active': (0, 255, 0),
    'pinch_inactive': (0, 0, 255),
    'box': (0, 0, 0),
    'box_corner': (0, 255, 255),
    'box_corner_active': (0, 165, 255),
    'text': (255, 255, 255),
    'text_bg': (0, 0, 0),
    'fps': (0, 255, 0),
}

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),  # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),  # Index
    (5, 9), (9, 10), (10, 11), (11, 12),  # Middle
    (9, 13), (13, 14), (14, 15), (15, 16),  # Ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # Pinky
    (0, 17)  # Palm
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
    """Draggable, resizable box with 4 corners"""
    top_left: Point2D
    bottom_right: Point2D
    color: Tuple[int, int, int] = (0, 0, 0)
    border_thickness: int = 3
    corner_radius: int = 10
    is_dragging: bool = False
    drag_corner: Optional[int] = None  # 0=TL, 1=TR, 2=BR, 3=BL
    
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
    
    def contains_point(self, point: Point2D) -> bool:
        return (self.top_left.x <= point.x <= self.bottom_right.x and
                self.top_left.y <= point.y <= self.bottom_right.y)
    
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
    
    def move(self, dx: float, dy: float):
        self.top_left.x += dx
        self.top_left.y += dy
        self.bottom_right.x += dx
        self.bottom_right.y += dy
    
    def draw(self, frame: np.ndarray, active_corner: Optional[int] = None):
        tl = self.top_left.to_tuple()
        br = self.bottom_right.to_tuple()
        
        # Filled rectangle (semi-transparent)
        overlay = frame.copy()
        cv2.rectangle(overlay, tl, br, self.color, -1)
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
        
        # Border
        cv2.rectangle(frame, tl, br, self.color, self.border_thickness)
        
        # Corners
        for i, corner in enumerate(self.corners):
            c = corner.to_tuple()
            color = COLORS['box_corner_active'] if i == active_corner else COLORS['box_corner']
            cv2.circle(frame, c, self.corner_radius, color, -1)
            cv2.circle(frame, c, self.corner_radius, COLORS['box'], 2)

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
    """Convert MediaPipe normalized landmark to pixel coordinates"""
    return Point2D(landmark.x * width, landmark.y * height)

def get_landmark_points(landmarks_list: List, indices: List[int], width: int, height: int) -> List[Point2D]:
    """Extract specific landmark points from landmark list"""
    return [landmark_to_point(landmarks_list[i], width, height) for i in indices if i < len(landmarks_list)]

def calculate_pinch_distance(landmarks: List[Point2D]) -> float:
    """Calculate distance between thumb tip and index tip"""
    if len(landmarks) > max(HandLandmarks.THUMB_TIP, HandLandmarks.INDEX_TIP):
        return landmarks[HandLandmarks.THUMB_TIP].distance_to(landmarks[HandLandmarks.INDEX_TIP])
    return float('inf')

def calculate_lip_openness(landmarks: List[Point2D]) -> float:
    """Calculate mouth openness ratio"""
    if len(landmarks) < 20:
        return 0.0
    top_lip = landmarks[13]  # Upper lip center (inner)
    bottom_lip = landmarks[14]  # Lower lip center (inner)
    left_corner = landmarks[0]
    right_corner = landmarks[10]
    
    lip_height = top_lip.distance_to(bottom_lip)
    lip_width = left_corner.distance_to(right_corner)
    
    return lip_height / lip_width if lip_width > 0 else 0.0

def calculate_eye_gaze(eye_landmarks: List[Point2D], iris_landmarks: List[Point2D]) -> Point2D:
    """Calculate gaze direction from eye and iris landmarks"""
    if not eye_landmarks or not iris_landmarks:
        return Point2D(0, 0)
    
    eye_center_x = sum(p.x for p in eye_landmarks) / len(eye_landmarks)
    eye_center_y = sum(p.y for p in eye_landmarks) / len(eye_landmarks)
    iris_center_x = sum(p.x for p in iris_landmarks) / len(iris_landmarks)
    iris_center_y = sum(p.y for p in iris_landmarks) / len(iris_landmarks)
    
    gaze_x = (iris_center_x - eye_center_x) * 10
    gaze_y = (iris_center_y - eye_center_y) * 10
    
    return Point2D(gaze_x, gaze_y)

def draw_landmarks(frame: np.ndarray, points: List[Point2D], color: Tuple[int, int, int], 
                   radius: int = 2, thickness: int = -1):
    for point in points:
        cv2.circle(frame, point.to_tuple(), radius, color, thickness)

def draw_connections(frame: np.ndarray, points: List[Point2D], connections: List[Tuple[int, int]],
                     color: Tuple[int, int, int], thickness: int = 1):
    for start_idx, end_idx in connections:
        if start_idx < len(points) and end_idx < len(points):
            cv2.line(frame, points[start_idx].to_tuple(), points[end_idx].to_tuple(), color, thickness)

def draw_text_with_bg(frame: np.ndarray, text: str, position: Tuple[int, int],
                      font_scale: float = 0.6, color: Tuple[int, int, int] = COLORS['text'],
                      bg_color: Tuple[int, int, int] = COLORS['text_bg'], thickness: int = 1):
    (text_w, text_h), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    x, y = position
    cv2.rectangle(frame, (x - 2, y - text_h - 2), (x + text_w + 2, y + baseline + 2), bg_color, -1)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)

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
        self._init_face_landmarker()
        self._init_hand_landmarker()
        
        # Camera
        self.cap = None
        
        # FPS tracking
        self.fps = 0
        self.frame_count = 0
        self.last_fps_time = time.time()
        self.frame_timestamp_ms = 0
        
        # GitHub auto-commit
        self.last_commit_time = 0
        self.commit_interval = 30  # seconds
        
    def _init_face_landmarker(self):
        """Initialize MediaPipe Face Landmarker"""
        base_options = BaseOptions(model_asset_path=self._get_model_path('face_landmarker.task'))
        options = FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False
        )
        self.face_landmarker = FaceLandmarker.create_from_options(options)
    
    def _init_hand_landmarker(self):
        """Initialize MediaPipe Hand Landmarker"""
        base_options = BaseOptions(model_asset_path=self._get_model_path('hand_landmarker.task'))
        options = HandLandmarkerOptions(
            base_options=base_options,
            running_mode=RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5
        )
        self.hand_landmarker = HandLandmarker.create_from_options(options)
    
    def _get_model_path(self, model_name: str) -> str:
        """Get model path - use local downloaded models"""
        model_dir = REPO_PATH / 'models'
        model_path = model_dir / model_name
        if model_path.exists():
            return str(model_path)
        # Fallback - MediaPipe will auto-download if needed
        return ""
    
    def start_camera(self):
        """Initialize camera with fallback resolutions and backends"""
        # Try different backends on Windows
        backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
        resolutions = [
            (self.width, self.height),
            (1920, 1080),
            (1280, 720),
            (640, 480),
        ]
        
        for backend in backends:
            for w, h in resolutions:
                print(f"Trying backend {backend} at {w}x{h}...")
                self.cap = cv2.VideoCapture(self.camera_index, backend)
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
                self.cap.set(cv2.CAP_PROP_FPS, 30)
                self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce latency
                
                if self.cap.isOpened():
                    # Test read a frame
                    ret, test_frame = self.cap.read()
                    if ret and test_frame is not None:
                        actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                        actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                        self.width = actual_width
                        self.height = actual_height
                        print(f"Camera started: {actual_width}x{actual_height} (backend: {backend})")
                        return
                    else:
                        print(f"  Backend {backend} opened but failed to read frame")
                    self.cap.release()
                else:
                    print(f"  Backend {backend} failed to open")
        
        raise RuntimeError(f"Could not open camera {self.camera_index} at any supported resolution/backend")
        
    def stop_camera(self):
        """Release camera"""
        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        
        # Close MediaPipe landmarkers
        if hasattr(self, 'face_landmarker'):
            self.face_landmarker.close()
        if hasattr(self, 'hand_landmarker'):
            self.hand_landmarker.close()
    
    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """Process a single frame and return annotated frame"""
        print("  process_frame: start", flush=True)
        h, w = frame.shape[:2]
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        print("  process_frame: converted to RGB", flush=True)
        
        # Create MediaPipe Image
        mp_image = Image(image_format=ImageFormat.SRGB, data=rgb_frame)
        print("  process_frame: MediaPipe image created", flush=True)
        
        # Process face (VIDEO mode needs timestamp)
        face_result = self.face_landmarker.detect_for_video(mp_image, self.frame_timestamp_ms)
        
        # Process hands
        hand_result = self.hand_landmarker.detect_for_video(mp_image, self.frame_timestamp_ms)
        
        annotated_frame = frame.copy()
        
        # ---- FACE TRACKING ----
        if face_result.face_landmarks:
            face_landmarks = face_result.face_landmarks[0]  # List of NormalizedLandmark
            
            # All face landmarks
            all_face_points = [landmark_to_point(lm, w, h) for lm in face_landmarks]
            self.state.face_landmarks = all_face_points
            
            # ---- LIPS TRACKING ----
            lips_outer = get_landmark_points(face_landmarks, FaceLandmarks.LIPS_OUTER, w, h)
            lips_inner = get_landmark_points(face_landmarks, FaceLandmarks.LIPS_INNER, w, h)
            
            draw_landmarks(annotated_frame, lips_outer, COLORS['lips_outer'], 2)
            draw_landmarks(annotated_frame, lips_inner, COLORS['lips_inner'], 2)
            
            self.state.lip_openness = calculate_lip_openness(lips_inner)
            
            # ---- EYE TRACKING ----
            left_eye = get_landmark_points(face_landmarks, FaceLandmarks.LEFT_EYE, w, h)
            right_eye = get_landmark_points(face_landmarks, FaceLandmarks.RIGHT_EYE, w, h)
            left_iris = get_landmark_points(face_landmarks, FaceLandmarks.LEFT_IRIS, w, h)
            right_iris = get_landmark_points(face_landmarks, FaceLandmarks.RIGHT_IRIS, w, h)
            
            draw_landmarks(annotated_frame, left_eye, COLORS['left_eye'], 1)
            draw_landmarks(annotated_frame, right_eye, COLORS['right_eye'], 1)
            draw_landmarks(annotated_frame, left_iris, COLORS['iris'], 3)
            draw_landmarks(annotated_frame, right_iris, COLORS['iris'], 3)
            
            # Gaze direction
            left_gaze = calculate_eye_gaze(left_eye, left_iris)
            right_gaze = calculate_eye_gaze(right_eye, right_iris)
            self.state.left_eye_gaze = left_gaze
            self.state.right_eye_gaze = right_gaze
            
            # Draw gaze lines
            left_eye_center = Point2D(
                sum(p.x for p in left_eye) / len(left_eye),
                sum(p.y for p in left_eye) / len(left_eye)
            )
            right_eye_center = Point2D(
                sum(p.x for p in right_eye) / len(right_eye),
                sum(p.y for p in right_eye) / len(right_eye)
            )
            
            cv2.arrowedLine(annotated_frame, left_eye_center.to_tuple(),
                          (int(left_eye_center.x + left_gaze.x * 50), int(left_eye_center.y + left_gaze.y * 50)),
                          COLORS['gaze'], 2, tipLength=0.3)
            cv2.arrowedLine(annotated_frame, right_eye_center.to_tuple(),
                          (int(right_eye_center.x + right_gaze.x * 50), int(right_eye_center.y + right_gaze.y * 50)),
                          COLORS['gaze'], 2, tipLength=0.3)
        
        # ---- HAND TRACKING ----
        left_hand_points = None
        right_hand_points = None
        
        if hand_result.hand_landmarks:
            for i, hand_landmarks in enumerate(hand_result.hand_landmarks):
                handedness = "Right"  # Default
                if hand_result.handedness and i < len(hand_result.handedness):
                    handedness = hand_result.handedness[i][0].category_name
                
                points = [landmark_to_point(lm, w, h) for lm in hand_landmarks]
                
                # Draw hand skeleton
                draw_connections(annotated_frame, points, HAND_CONNECTIONS, COLORS['hand_connections'], 2)
                draw_landmarks(annotated_frame, points, COLORS['hand'], 4)
                
                # Highlight thumb and index tips
                thumb_tip = points[HandLandmarks.THUMB_TIP]
                index_tip = points[HandLandmarks.INDEX_TIP]
                cv2.circle(annotated_frame, thumb_tip.to_tuple(), 8, COLORS['pinch_active'], -1)
                cv2.circle(annotated_frame, index_tip.to_tuple(), 8, COLORS['pinch_active'], -1)
                cv2.line(annotated_frame, thumb_tip.to_tuple(), index_tip.to_tuple(), COLORS['pinch_active'], 2)
                
                pinch_dist = thumb_tip.distance_to(index_tip)
                
                if handedness == "Left":
                    left_hand_points = points
                    self.state.left_pinch_distance = pinch_dist
                else:
                    right_hand_points = points
                    self.state.right_pinch_distance = pinch_dist
        
        self.state.left_hand_landmarks = left_hand_points
        self.state.right_hand_landmarks = right_hand_points
        
        # ---- GESTURE DETECTION ----
        self._process_gestures(annotated_frame, w, h)
        
        # ---- DRAW BOX ----
        if self.state.box:
            active_corner = self.state.box.drag_corner if self.state.box.is_dragging else None
            self.state.box.draw(annotated_frame, active_corner)
        
        # ---- UI OVERLAY ----
        self._draw_ui(annotated_frame, w, h)
        
        return annotated_frame
    
    def _process_gestures(self, frame: np.ndarray, w: int, h: int):
        """Process pinch gestures for box creation and manipulation"""
        max_dim = max(w, h)
        left_pinch = (self.state.left_hand_landmarks is not None and 
                      self.state.left_pinch_distance < PINCH_THRESHOLD * max_dim)
        right_pinch = (self.state.right_hand_landmarks is not None and 
                       self.state.right_pinch_distance < PINCH_THRESHOLD * max_dim)
        
        self.state.both_hands_pinch = left_pinch and right_pinch
        
        # Visual feedback
        status_text = "BOTH PINCH" if self.state.both_hands_pinch else f"L:{'Y' if left_pinch else 'N'} R:{'Y' if right_pinch else 'N'}"
        draw_text_with_bg(frame, status_text, (10, 60), 0.7, 
                         COLORS['pinch_active'] if self.state.both_hands_pinch else COLORS['pinch_inactive'])
        
        if self.state.both_hands_pinch and self.state.left_hand_landmarks and self.state.right_hand_landmarks:
            # Get pinch centers
            left_thumb = self.state.left_hand_landmarks[HandLandmarks.THUMB_TIP]
            left_index = self.state.left_hand_landmarks[HandLandmarks.INDEX_TIP]
            right_thumb = self.state.right_hand_landmarks[HandLandmarks.THUMB_TIP]
            right_index = self.state.right_hand_landmarks[HandLandmarks.INDEX_TIP]
            
            left_center = left_thumb.lerp(left_index, 0.5)
            right_center = right_thumb.lerp(right_index, 0.5)
            
            # Draw line between pinch centers
            cv2.line(frame, left_center.to_tuple(), right_center.to_tuple(), COLORS['pinch_active'], 3)
            
            distance = left_center.distance_to(right_center)
            
            if not self.state.box and not self.state.box_creating:
                # Start box creation
                self.state.box_creating = True
                self.state.creation_start_points = (left_center, right_center)
                draw_text_with_bg(frame, "CREATING BOX...", (w//2 - 100, h//2), 1.0, COLORS['pinch_active'])
            
            elif self.state.box_creating and not self.state.box:
                # Show preview box
                self.state.creation_start_points = (left_center, right_center)
                preview_tl = Point2D(min(left_center.x, right_center.x), min(left_center.y, right_center.y))
                preview_br = Point2D(max(left_center.x, right_center.x), max(left_center.y, right_center.y))
                
                if preview_br.x - preview_tl.x > MIN_BOX_SIZE and preview_br.y - preview_tl.y > MIN_BOX_SIZE:
                    preview_box = Box(preview_tl, preview_br)
                    preview_box.draw(frame)
                    draw_text_with_bg(frame, "RELEASE TO CONFIRM", (w//2 - 120, h//2 + 40), 0.7, COLORS['pinch_active'])
            
            elif self.state.box:
                # Box exists - check if grabbing a corner
                if not self.state.box.is_dragging:
                    for hand_center, hand_name in [(left_center, 'L'), (right_center, 'R')]:
                        corner_idx = self.state.box.get_corner_index(hand_center)
                        if corner_idx is not None:
                            self.state.box.is_dragging = True
                            self.state.box.drag_corner = corner_idx
                            break
                
                if self.state.box.is_dragging and self.state.box.drag_corner is not None:
                    active_hand = left_center if left_pinch else right_center
                    self.state.box.set_corner(self.state.box.drag_corner, active_hand)
        
        else:
            # Pinch released
            if self.state.box_creating and not self.state.box:
                left_center, right_center = self.state.creation_start_points
                if left_center and right_center:
                    tl = Point2D(min(left_center.x, right_center.x), min(left_center.y, right_center.y))
                    br = Point2D(max(left_center.x, right_center.x), max(left_center.y, right_center.y))
                    
                    if br.x - tl.x > MIN_BOX_SIZE and br.y - tl.y > MIN_BOX_SIZE:
                        self.state.box = Box(tl, br)
                        print(f"Box created: {tl.to_tuple()} -> {br.to_tuple()}")
            
            if self.state.box and self.state.box.is_dragging:
                self.state.box.is_dragging = False
                self.state.box.drag_corner = None
            
            self.state.box_creating = False
            self.state.creation_start_points = (None, None)
    
    def _draw_ui(self, frame: np.ndarray, w: int, h: int):
        """Draw UI overlay with stats"""
        self.frame_count += 1
        current_time = time.time()
        if current_time - self.last_fps_time >= 1.0:
            self.fps = self.frame_count / (current_time - self.last_fps_time)
            self.frame_count = 0
            self.last_fps_time = current_time
        
        draw_text_with_bg(frame, f"FPS: {self.fps:.1f}", (w - 120, 30), 0.6, COLORS['fps'])
        draw_text_with_bg(frame, f"OpenFace v{VERSION}", (10, 30), 0.6)
        
        status_y = 90
        if self.state.face_landmarks:
            draw_text_with_bg(frame, "FACE: TRACKING", (10, status_y), 0.5, COLORS['pinch_active'])
        else:
            draw_text_with_bg(frame, "FACE: LOST", (10, status_y), 0.5, COLORS['pinch_inactive'])
        
        status_y += 25
        if self.state.left_hand_landmarks:
            draw_text_with_bg(frame, f"LEFT HAND: TRACKING (pinch: {self.state.left_pinch_distance:.1f})", (10, status_y), 0.5)
        else:
            draw_text_with_bg(frame, "LEFT HAND: LOST", (10, status_y), 0.5, COLORS['pinch_inactive'])
        
        status_y += 25
        if self.state.right_hand_landmarks:
            draw_text_with_bg(frame, f"RIGHT HAND: TRACKING (pinch: {self.state.right_pinch_distance:.1f})", (10, status_y), 0.5)
        else:
            draw_text_with_bg(frame, "RIGHT HAND: LOST", (10, status_y), 0.5, COLORS['pinch_inactive'])
        
        status_y += 25
        draw_text_with_bg(frame, f"LIP OPENNESS: {self.state.lip_openness:.3f}", (10, status_y), 0.5)
        
        status_y += 25
        if self.state.box:
            draw_text_with_bg(frame, f"BOX: {self.state.box.width:.0f}x{self.state.box.height:.0f} "
                             f"{'DRAGGING' if self.state.box.is_dragging else 'IDLE'}", (10, status_y), 0.5, 
                             COLORS['box_corner_active'] if self.state.box.is_dragging else COLORS['text'])
        
        instructions = [
            "GESTURES:",
            "- Pinch both hands (thumb+index) and pull apart to CREATE box",
            "- Release to confirm box",
            "- Pinch near corner to RESIZE/MOVE box",
            "- Press 'q' to quit, 'r' to reset box, 's' to save screenshot"
        ]
        for i, inst in enumerate(instructions):
            draw_text_with_bg(frame, inst, (10, h - 140 + i * 22), 0.45, (200, 200, 200))
    
    def auto_commit(self):
        """Auto-commit changes to GitHub"""
        current_time = time.time()
        if current_time - self.last_commit_time < self.commit_interval:
            return
        
        try:
            result = subprocess.run(['git', 'status', '--porcelain'], 
                                  cwd=REPO_PATH, capture_output=True, text=True)
            if result.stdout.strip():
                subprocess.run(['git', 'add', '-A'], cwd=REPO_PATH, check=True)
                commit_msg = f"Auto-commit: OpenFace v{VERSION} - {time.strftime('%Y-%m-%d %H:%M:%S')}"
                subprocess.run(['git', 'commit', '-m', commit_msg], cwd=REPO_PATH, check=True)
                subprocess.run(['git', 'push', GITHUB_REMOTE], cwd=REPO_PATH, check=True)
                print(f"Auto-committed and pushed: {commit_msg}")
                self.last_commit_time = current_time
        except subprocess.CalledProcessError as e:
            print(f"Git auto-commit failed: {e}")
        except Exception as e:
            print(f"Git error: {e}")
    
    def run(self):
        """Main loop"""
        print("Starting camera...", flush=True)
        self.start_camera()
        print("Camera started successfully", flush=True)
        self.running = True
        
        print(f"\n=== OpenFace v{VERSION} Started ===", flush=True)
        print("Controls:", flush=True)
        print("  q - Quit", flush=True)
        print("  r - Reset box", flush=True)
        print("  s - Save screenshot", flush=True)
        print("  c - Toggle auto-commit", flush=True)
        print("=====================================\n", flush=True)
        
        auto_commit_enabled = True
        frame_count = 0
        
        while self.running:
            print(f"Frame {frame_count}: reading...", flush=True)
            ret, frame = self.cap.read()
            print(f"Frame {frame_count}: ret={ret}", flush=True)
            if not ret:
                print("Failed to read frame")
                break
            
            # Mirror for natural interaction
            frame = cv2.flip(frame, 1)
            
            # Update timestamp for VIDEO mode
            self.frame_timestamp_ms = int(time.time() * 1000)
            print(f"Frame {frame_count}: processing...", flush=True)
            
            # Process
            annotated = self.process_frame(frame)
            print(f"Frame {frame_count}: showing...", flush=True)
            
            # Show
            cv2.imshow('OpenFace - Face/Hand/Eye/Lip Tracking', annotated)
            
            # Handle keys
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                self.state.box = None
                self.state.box_creating = False
                print("Box reset")
            elif key == ord('s'):
                timestamp = time.strftime('%Y%m%d_%H%M%S')
                filename = f"openface_{timestamp}.png"
                cv2.imwrite(str(REPO_PATH / filename), annotated)
                print(f"Screenshot saved: {filename}")
            elif key == ord('c'):
                auto_commit_enabled = not auto_commit_enabled
                print(f"Auto-commit: {'ON' if auto_commit_enabled else 'OFF'}")
            
            if auto_commit_enabled:
                self.auto_commit()
            
            frame_count += 1
        
        self.stop_camera()
        print("OpenFace stopped")
        
        auto_commit_enabled = True
        
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                print("Failed to read frame")
                break
            
            # Mirror for natural interaction
            frame = cv2.flip(frame, 1)
            
            # Update timestamp for VIDEO mode
            self.frame_timestamp_ms = int(time.time() * 1000)
            
            # Process
            annotated = self.process_frame(frame)
            
            # Show
            cv2.imshow('OpenFace - Face/Hand/Eye/Lip Tracking', annotated)
            
            # Handle keys
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                self.state.box = None
                self.state.box_creating = False
                print("Box reset")
            elif key == ord('s'):
                timestamp = time.strftime('%Y%m%d_%H%M%S')
                filename = f"openface_{timestamp}.png"
                cv2.imwrite(str(REPO_PATH / filename), annotated)
                print(f"Screenshot saved: {filename}")
            elif key == ord('c'):
                auto_commit_enabled = not auto_commit_enabled
                print(f"Auto-commit: {'ON' if auto_commit_enabled else 'OFF'}")
            
            if auto_commit_enabled:
                self.auto_commit()
        
        self.stop_camera()
        print("OpenFace stopped")


# ============================================================================
# ENTRY POINT
# ============================================================================

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='OpenFace - Advanced Tracking with Gesture Control')
    parser.add_argument('--camera', type=int, default=0, help='Camera index (default: 0)')
    parser.add_argument('--width', type=int, default=1920, help='Camera width (default: 1920)')
    parser.add_argument('--height', type=int, default=1080, help='Camera height (default: 1080)')
    parser.add_argument('--version', action='version', version=f'OpenFace {VERSION}')
    
    args = parser.parse_args()
    
    # Check dependencies
    try:
        import mediapipe
        import cv2
        import numpy
    except ImportError as e:
        print(f"Missing dependency: {e}")
        print("Install with: pip install mediapipe opencv-python numpy")
        sys.exit(1)
    
    # Initialize git if needed
    if not (REPO_PATH / '.git').exists():
        print("Initializing git repository...")
        subprocess.run(['git', 'init'], cwd=REPO_PATH)
        subprocess.run(['git', 'config', 'user.name', 'OpenFace Bot'], cwd=REPO_PATH)
        subprocess.run(['git', 'config', 'user.email', 'openface@local'], cwd=REPO_PATH)
        subprocess.run(['git', 'add', '-A'], cwd=REPO_PATH)
        subprocess.run(['git', 'commit', '-m', f'Initial commit: OpenFace v{VERSION}'], cwd=REPO_PATH)
        print("Git repository initialized. Add remote with: git remote add origin <url>")
    
    # Run tracker
    tracker = OpenFaceTracker(camera_index=args.camera, width=args.width, height=args.height)
    try:
        tracker.run()
    except KeyboardInterrupt:
        print("\nInterrupted by user")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    main()