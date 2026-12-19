# OpenFace v0.1.0

Advanced real-time face, hand, eye, and lip tracking with gesture-controlled box manipulation.

## Features

- 🎥 **Real-time camera feed** with mirror view
- 👤 **Face tracking** - 468 MediaPipe face mesh landmarks
- 👄 **Precise lip tracking** - Inner and outer lip contours with openness detection
- 👁️ **Eye tracking** - Iris/pupil detection with gaze direction visualization
- ✋ **Hand tracking** - 21 landmarks per hand (supports 2 hands)
- 📦 **Gesture-controlled box**:
  - Pinch both hands (thumb + index finger) and pull apart to create a box
  - Release to confirm box creation
  - Pinch near corners to resize/move the box
  - Box can be made very small or large

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

### Controls

| Key | Action |
|-----|--------|
| `q` | Quit |
| `r` | Reset box |
| `s` | Save screenshot |
| `c` | Toggle auto-commit to GitHub |

### Gestures

1. **Create Box**: Pinch both hands (thumb + index touching), pull apart → black box appears → release to confirm
2. **Resize/Move Box**: Pinch near any corner of the box and drag
3. **Release**: Let go of pinch to stop dragging

## Auto-Commit

The program automatically commits changes to GitHub every 30 seconds (when enabled with `c` key). Requires:
- `gh` CLI installed and authenticated
- Git remote `origin` configured

## Requirements

- Python 3.8+
- Webcam
- MediaPipe 0.10+
- OpenCV 4.8+
- NumPy 1.24+

## Version History

- **v0.1.0** - Initial release with face/hand/eye/lip tracking and gesture box control

## License

MIT