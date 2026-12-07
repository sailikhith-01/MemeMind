# MemeMind

A local desktop app that watches your desk through the webcam and plays a short `.mp4` meme
(with synced audio) when it detects a distraction.

- **Phone distraction**: a phone inside your desk zone for 2 seconds triggers a clip from `assets/phone/`.
- **Intruder alert**: a second person inside your desk zone for 1.5 seconds triggers a clip from `assets/intruder/`.
- People walking past **outside** the Desk ROI are ignored.
- Every triggered event is appended to `logs/distractions.csv`.

## Tech Stack

| Area | Technology |
|---|---|
| Language | Python 3.9+ |
| Computer vision | OpenCV |
| Object detection | Ultralytics YOLO (`yolo26s.pt` with `yolov8s.pt` fallback) |
| Numerical processing | NumPy |
| Media playback | ffpyplayer for synced audio/video; OpenCV and the system `ffplay` executable are fallbacks |
| Event storage | CSV logging with Python's standard library |
| User interface | OpenCV desktop windows and keyboard controls |

## Project layout

```text
MemeMind/
├── requirements.txt
├── config.py        # all tunable settings
├── player.py        # synced video + audio meme popup
├── logger.py        # CSV event logger
├── main.py          # detection, state machine, preview UI
├── README.md
├── assets/
│   ├── phone/       # put .mp4 memes for phone distractions here
│   └── intruder/    # put .mp4 memes for intruder alerts here
└── logs/
    └── distractions.csv   # created automatically
```

## Setup

1. Python 3.9 or newer is recommended.
2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

   The first run downloads the model weights automatically. `yolo26s.pt` needs a recent
   Ultralytics release (`pip install -U ultralytics`). On older versions the app falls back to
   `yolov8s.pt` on its own.
3. Add a few short `.mp4` clips (a few seconds each works best) to `assets/phone/` and
   `assets/intruder/`. The folders are created on first launch if they do not exist.
4. Run:

   ```bash
   python main.py
   ```

## Controls

Click the **Study Guard - Monitor** window first so it has keyboard focus.

| Key | Action                                          |
|-----|-------------------------------------------------|
| `q` | Quit                                            |
| `p` | Pause / resume monitoring (for breaks)          |
| `b` | Recalibrate the solo-student baseline            |
| `t` | Test a random phone meme                        |
| `i` | Test a random intruder meme                     |

## How it works

- **State machine**: `FOCUSED`, `PHONE_DISTRACTION`, `INTRUDER_ALERT`. A condition must be held
  continuously (`PHONE_TRIGGER_SEC`, `INTRUDER_TRIGGER_SEC`) before it fires. An intruder takes
  priority over a phone. Detections may drop for up to `LOSS_GRACE_SEC` without resetting the timer.
- **Intruder baseline**: the app samples solo-person boxes during its first two focused seconds.
  More than one person in the ROI, or a single box reaching the top edge / expanding beyond
  `INTRUDER_AREA_RATIO`, counts as an intruder. Press `b` to recalibrate while focused.
- **Other objects**: detected COCO classes besides `person` and `cell phone` are shown as neutral
  `THING` boxes and do not trigger distraction alerts.
- **Cooldown and lock**: after a meme ends, nothing can fire for `COOLDOWN_SEC`. While a meme plays,
  detection is locked (`is_playing`), so clips never overlap or spam.
- **Playback sync**: ffpyplayer decodes video and audio and reports how long to wait before each
  frame is due on the **audio clock**, so video follows the audio instead of drifting. If ffpyplayer
  is missing or a clip fails to open, the app plays the clip silently with OpenCV, pacing frames by
  the clip FPS and dropping late frames. If a folder is empty, a short text card is shown instead.
- **Meme window**: a separate `cv2.WINDOW_NORMAL` window with `WND_PROP_TOPMOST` set. Only this
  window is destroyed when the clip ends, so the webcam monitor keeps running.

## Calibrating the Desk ROI

In `config.py`:

```python
DESK_ROI = (0.0, 0.0, 1.0, 1.0)   # (x1, y1, x2, y2), fractions of the frame
```

The default ROI covers the full camera frame. The yellow rectangle in the preview shows the ROI;
grey boxes labelled "outside ROI" are ignored. Adjust the normalized coordinates to narrow the
active area, then restart. `ROI_MIN_OVERLAP` controls how much of a detection box must be inside
the ROI to count.

## Key settings (`config.py`)

| Setting | Default | Meaning |
|---|---|---|
| `CAMERA_WIDTH` / `CAMERA_HEIGHT` | `1920` / `1080` | Requested camera capture resolution |
| `DISPLAY_MAX_WIDTH` | `1280` | Maximum preview-window width; its height follows the camera aspect ratio |
| `DESK_ROI` | `(0.0, 0.0, 1.0, 1.0)` | Active detection area as normalized frame coordinates |
| `NMS_IOU_THRESHOLD` | `0.65` | YOLO non-maximum-suppression IoU threshold |
| `FRAME_SKIP` | `2` | Run YOLO on every Nth frame (raise it for slower CPUs) |
| `INFER_IMGSZ` | `480` | Inference size; lower is faster |
| `CONF_THRESHOLD` | `0.30` | Minimum detection confidence |
| `PHONE_TRIGGER_SEC` | `2.0` | Seconds a phone must be visible before firing |
| `INTRUDER_TRIGGER_SEC` | `1.5` | Seconds an extra person must be present before firing |
| `INTRUDER_AREA_RATIO` | `1.45` | Lone-person box expansion ratio for merged-intruder detection |
| `BASELINE_CALIBRATION_SEC` | `2.0` | Solo-person calibration duration |
| `COOLDOWN_SEC` | `4.0` | Minimum gap after a meme ends |
| `INTRUDER_MIN_PERSONS` | `2` | People inside the ROI that count as an intruder |
| `PHONE_REQUIRES_PERSON` | `True` | Ignore phones lying on an empty desk |
| `MEME_MAX_WIDTH` | `720` | Meme clips are downscaled to this width |
| `MEME_VOLUME` | `1.0` | Playback volume (0.0 to 1.0) |
| `LOG_MANUAL_TESTS` | `False` | Also log `t` / `i` test plays |

## Log format

`logs/distractions.csv`:

```csv
timestamp,state,meme_filename,duration_sec
2026-12-06T14:31:07,PHONE_DISTRACTION,doom.mp4,4.12
```

## Troubleshooting

- **No camera / black image**: change `CAMERA_INDEX` (try 1). On Windows, DirectShow is used
  for camera capture. Check the console for the actual negotiated resolution; the camera may
  not support the requested `CAMERA_WIDTH` and `CAMERA_HEIGHT`.
  On macOS, allow camera access for your terminal or IDE.
- **No sound**: check that `pip install ffpyplayer` succeeded and the clip has an audio track.
  The console prints a warning when the app falls back to silent playback.
- **Meme window not on top**: `WND_PROP_TOPMOST` requires OpenCV 4.5 or newer and a window
  backend that supports it (Windows works best; some Linux and macOS setups ignore it).
  Upgrade with `pip install -U opencv-python`.
- **Low FPS**: increase `FRAME_SKIP` (3 or 4), lower `INFER_IMGSZ` (320 or 416), or set
  `CAMERA_WIDTH` and `CAMERA_HEIGHT` lower in `config.py`.
- **False phone detections**: raise `CONF_THRESHOLD` or `PHONE_TRIGGER_SEC`.
- Use only `opencv-python` (not `opencv-python-headless`), since the app needs GUI windows.