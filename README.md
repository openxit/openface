# OpenFace v0.1.0

Real-time face, hand, eye, lip and gaze tracking with a gesture-controlled **solid black box**.

## Features

- **Camera up to 1080p** – uses the highest resolution the camera really supports (capped at 1920x1080).
- **Smooth capture** – automatically picks the fastest backend (MSMF on Windows, ~30 fps at 1280x720; DSHOW fallback).
- **Face tracking** – MediaPipe face mesh: lips (inner/outer), eyes, iris and gaze direction arrows.
- **Hand tracking** – 21 landmarks per hand, up to 2 hands, pinch detection with hysteresis.
- **Full black box** – 100 % opaque black fill with white border and 4 corner handles.
- **Live overlay** – FPS, camera resolution, face/hand status, lip openness and box size.
- **Clean shutdown** – close the window with the X button, press `q`/`ESC`, or Ctrl+C.
- **Auto-commit** – a background thread commits and pushes changes to GitHub every 30 s (no FPS impact).

## Installation

```bash
pip install -r requirements.txt
python download_models.py     # only needed if models/ is missing
```

## Usage

```bash
python main.py
```

The first camera start can take up to ~30 seconds while Windows MSMF initializes
the 720p/1080p stream. A splash window appears immediately.

> Note: requesting 1080p on a camera that only supports 720p is detected safely
> and the camera's real maximum resolution is used.

### Gestures

1. **Create box**: pinch thumb + index on **both** hands and pull them apart.
   A black preview box follows your hands.
2. **Confirm**: release both pinches – the box becomes permanent.
3. **Resize**: pinch near one of the four corner handles and drag.
4. **Move**: pinch inside the box and drag.
5. Boxes can be made very small (minimum 24×24 px).

### Controls

| Key | Action |
|-----|--------|
| `q` / `ESC` | Quit |
| `r` | Reset / delete box |
| `s` | Save screenshot (`openface_YYYYmmdd_HHMMSS.png`) |
| `c` | Toggle auto-commit on/off |
| X button | Quit (window close is detected reliably) |

### Command line

```bash
python main.py --camera 0 --width 1920 --height 1080
python main.py --benchmark 5      # headless FPS test, prints measured FPS
python main.py --version
```

## Performance

- MediaPipe inference runs on a downscaled 640px-wide copy of the frame; landmarks are
  normalized and mapped directly onto the full-resolution display frame.
- Hands are tracked every frame while visible; when no hands are visible the
  expensive palm detector and the face landmarker alternate frames.
- Hand landmarker: 2 hands, face landmarker: 1 face.
- At 1280x720 the loop runs at the camera frame rate (~30 fps on a 30 fps camera).
- The box is filled with a single opaque `cv2.rectangle`, no per-frame full-frame copy.

## Auto-Commit

The program starts a background thread that runs every 30 seconds. If the git
working tree has changes it runs `git add -A`, commits and pushes to `origin`.
Requires an existing git repository with an `origin` remote.

## Requirements

- Python 3.9+
- Webcam
- `mediapipe>=0.10.0`
- `opencv-python>=4.8.0`
- `numpy>=1.24.0`
- Models in `models/face_landmarker.task` and `models/hand_landmarker.task`

## Version History

- **v0.1.0** – Face/hand/eye/lip/gaze tracking, gesture black box, 30 fps capture, clean shutdown, auto-commit
