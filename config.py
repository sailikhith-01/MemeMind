"""Central configuration for Study Guard. Edit values here to tune behaviour."""

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
PHONE_DIR = ASSETS_DIR / "phone"
INTRUDER_DIR = ASSETS_DIR / "intruder"
PHONE_MEME_FILES = (
    "phone_meme_1.mp4",
    "phone_meme_2.mp4",
    "phone_meme_3.mp4",
    "phone_meme_4.mp4",
)
INTRUDER_MEME_FILES = (
    "intruder_meme_1.mp4",
    "intruder_meme_2.mp4",
    "intruder_meme_3.mp4",
)
LOG_DIR = BASE_DIR / "logs"
LOG_FILE = LOG_DIR / "distractions.csv"

# --------------------------------------------------------------------------- #
# States
# --------------------------------------------------------------------------- #
STATE_FOCUSED = "FOCUSED"
STATE_PHONE = "PHONE_DISTRACTION"
STATE_INTRUDER = "INTRUDER_ALERT"

# --------------------------------------------------------------------------- #
# Detection model
# --------------------------------------------------------------------------- #
MODEL_PRIMARY = "yolo26s.pt"      # needs a recent ultralytics release
MODEL_FALLBACK = "yolov8s.pt"     # used automatically if the primary fails to load
DEVICE = None                     # None = auto, or "cpu" / "cuda:0" / "mps"
INFER_IMGSZ = 480                 # smaller = faster on CPU (320 / 416 / 480 / 640)
CONF_THRESHOLD = 0.30
NMS_IOU_THRESHOLD = 0.65
LABEL_PERSON = "person"
LABEL_PHONE = "cell phone"
LABEL_THINGS = "THING"

# --------------------------------------------------------------------------- #
# Camera / performance
# --------------------------------------------------------------------------- #
CAMERA_INDEX = 0
CAMERA_WIDTH = 1920
CAMERA_HEIGHT = 1080
DISPLAY_MAX_WIDTH = 1280
MIRROR_PREVIEW = True             # flip horizontally so the preview behaves like a mirror
FRAME_SKIP = 2                    # run YOLO on every Nth frame (1 = every frame)

# --------------------------------------------------------------------------- #
# Desk ROI (normalized 0.0 - 1.0): (x1, y1, x2, y2), origin top-left
# Only people / phones inside this box count towards alerts.
# --------------------------------------------------------------------------- #
DESK_ROI = (0.0, 0.0, 1.0, 1.0)
ROI_MIN_OVERLAP = 0.50            # fraction of a detection's box that must lie inside the ROI

# --------------------------------------------------------------------------- #
# Trigger logic
# --------------------------------------------------------------------------- #
PHONE_TRIGGER_SEC = 2.0           # phone must be visible this long before a meme fires
INTRUDER_TRIGGER_SEC = 1.5        # extra person must be present this long before a meme fires
INTRUDER_AREA_RATIO = 1.45        # lone person box expansion that may indicate a merged intruder
BASELINE_CALIBRATION_SEC = 2.0    # sample solo-person boxes for this long
COOLDOWN_SEC = 8.0                # minimum gap between the end of one meme and the next trigger
LOSS_GRACE_SEC = 0.5              # tolerate brief missed detections without resetting timers
INTRUDER_MIN_PERSONS = 2          # persons inside the ROI needed for an intruder alert
PHONE_REQUIRES_PERSON = True      # a phone only counts if a person is also inside the ROI
INTRUDER_LOOP_GAP_SEC = 1.0       # pause between repeats of intruder_meme_2
INTRUDER_DEPART_GRACE_SEC = 1.25  # wait this long after the last intruder detection
PHONE_SEQUENCE_GAP_SEC = 3.0      # pause between consecutive phone memes

# --------------------------------------------------------------------------- #
# Meme player
# --------------------------------------------------------------------------- #
MEME_WINDOW_NAME = "Study Guard - MEME"
MEME_WINDOW_POS = (60, 60)        # top-left screen position of the meme window
MEME_MAX_WIDTH = 720              # clips wider than this are downscaled
MEME_VOLUME = 1.0                 # 0.0 - 1.0
MEME_MAX_SEC = 45.0               # hard safety cap on clip length
MEME_OPEN_TIMEOUT_SEC = 5.0       # give up on ffpyplayer if no frame arrives in this time
CARD_SEC = 3.0                    # how long the text-card fallback stays up
CARD_TEXT = {
    STATE_PHONE: "PUT THE PHONE DOWN",
    STATE_INTRUDER: "SOMEONE IS AT YOUR DESK",
}

# --------------------------------------------------------------------------- #
# Logging / UI
# --------------------------------------------------------------------------- #
LOG_MANUAL_TESTS = False          # also log events started with the 't' / 'i' keys
MAIN_WINDOW = "Study Guard - Monitor"


def ensure_dirs() -> None:
    """Create asset and log folders if they do not exist yet."""
    for folder in (PHONE_DIR, INTRUDER_DIR, LOG_DIR):
        folder.mkdir(parents=True, exist_ok=True)