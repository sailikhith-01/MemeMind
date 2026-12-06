"""Study Guard - detects phone / intruder distractions and pops up meme clips.

Keys (focus the 'Study Guard - Monitor' window):
    q  quit
    p  pause / resume monitoring (breaks)
    t  manually test a random PHONE meme
    i  manually test a random INTRUDER meme
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2 
import numpy as np 

import config
from logger import DistractionLogger
from player import MemePlayer, pick_meme

Box = Tuple[int, int, int, int]

COLOR_FOCUSED = (0, 200, 0)
COLOR_PHONE = (0, 165, 255)
COLOR_INTRUDER = (0, 0, 255)
COLOR_ROI = (0, 255, 255)
COLOR_IGNORED = (150, 150, 150)
STATE_COLORS = {
    config.STATE_FOCUSED: COLOR_FOCUSED,
    config.STATE_PHONE: COLOR_PHONE,
    config.STATE_INTRUDER: COLOR_INTRUDER,
}


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #
def roi_to_pixels(width: int, height: int) -> Box:
    """Convert the normalized DESK_ROI into a valid pixel rectangle."""
    x1, y1, x2, y2 = config.DESK_ROI
    x1, x2 = sorted((min(max(x1, 0.0), 1.0), min(max(x2, 0.0), 1.0)))
    y1, y2 = sorted((min(max(y1, 0.0), 1.0), min(max(y2, 0.0), 1.0)))
    px = (int(x1 * width), int(y1 * height), int(x2 * width), int(y2 * height))
    if px[2] - px[0] < 2 or px[3] - px[1] < 2:
        return (0, 0, width, height)
    return px


def overlap_fraction(box: Box, roi: Box) -> float:
    """Fraction of `box` area that lies inside `roi`."""
    bx1, by1, bx2, by2 = box
    rx1, ry1, rx2, ry2 = roi
    iw = max(0, min(bx2, rx2) - max(bx1, rx1))
    ih = max(0, min(by2, ry2) - max(by1, ry1))
    area = max(1, (bx2 - bx1) * (by2 - by1))
    return (iw * ih) / float(area)


# --------------------------------------------------------------------------- #
# Detection
# --------------------------------------------------------------------------- #
@dataclass
class Detection:
    label: str
    conf: float
    box: Box
    in_roi: bool


class Detector:
    """Wraps the YOLO model (primary with automatic fallback)."""

    def __init__(self) -> None:
        self.model = self._load_model()
        names: Dict[int, str] = dict(self.model.names)
        wanted = {config.LABEL_PERSON, config.LABEL_PHONE}
        self.label_by_id = {idx: name for idx, name in names.items() if name in wanted}
        if len(self.label_by_id) < len(wanted):
            raise RuntimeError(
                f"Model does not provide the required classes {sorted(wanted)}."
            )
        self.class_ids = list(self.label_by_id.keys())

    @staticmethod
    def _load_model():
        from ultralytics import YOLO

        last_err: Optional[Exception] = None
        tried: List[str] = []
        for name in (config.MODEL_PRIMARY, config.MODEL_FALLBACK):
            if name in tried:
                continue
            tried.append(name)
            try:
                print(f"[model] loading {name}")
                model = YOLO(name)
                dummy = np.zeros((config.INFER_IMGSZ, config.INFER_IMGSZ, 3), dtype=np.uint8)
                model.predict(dummy, imgsz=config.INFER_IMGSZ, device=config.DEVICE, verbose=False)
                print(f"[model] ready: {name}")
                return model
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                print(f"[model] could not use {name}: {exc}")
        raise RuntimeError(f"No detection model could be loaded: {last_err}")

    def detect(self, frame: np.ndarray, roi_px: Box) -> List[Detection]:
        results = self.model.predict(
            frame,
            imgsz=config.INFER_IMGSZ,
            conf=config.CONF_THRESHOLD,
            classes=self.class_ids,
            device=config.DEVICE,
            verbose=False,
        )
        dets: List[Detection] = []
        boxes = results[0].boxes if results else None
        if boxes is None:
            return dets
        for b in boxes:
            label = self.label_by_id.get(int(b.cls[0]))
            if label is None:
                continue
            x1, y1, x2, y2 = (int(v) for v in b.xyxy[0].tolist())
            box = (x1, y1, x2, y2)
            dets.append(
                Detection(
                    label=label,
                    conf=float(b.conf[0]),
                    box=box,
                    in_roi=overlap_fraction(box, roi_px) >= config.ROI_MIN_OVERLAP,
                )
            )
        return dets


def analyse(dets: List[Detection]) -> Tuple[bool, bool]:
    """Return (phone_seen, intruder_seen) using only detections inside the desk ROI."""
    persons = [d for d in dets if d.label == config.LABEL_PERSON and d.in_roi]
    phones = [d for d in dets if d.label == config.LABEL_PHONE and d.in_roi]
    intruder_seen = len(persons) >= config.INTRUDER_MIN_PERSONS
    phone_seen = len(phones) > 0 and (not config.PHONE_REQUIRES_PERSON or len(persons) >= 1)
    return phone_seen, intruder_seen


# --------------------------------------------------------------------------- #
# State machine
# --------------------------------------------------------------------------- #
class StateMachine:
    """FOCUSED -> PHONE_DISTRACTION / INTRUDER_ALERT with hold timers and cooldown.

    `candidate` is what is currently being observed; `state` is the confirmed state
    (the candidate becomes the state once it has been held for its trigger time).
    An intruder takes priority over a phone.
    """

    def __init__(self) -> None:
        self._needed = {
            config.STATE_PHONE: config.PHONE_TRIGGER_SEC,
            config.STATE_INTRUDER: config.INTRUDER_TRIGGER_SEC,
        }
        self.reset()

    def reset(self) -> None:
        self.state = config.STATE_FOCUSED
        self.candidate = config.STATE_FOCUSED
        self._since: Optional[float] = None
        self._phone_last = float("-inf")
        self._intruder_last = float("-inf")
        self._last_finish = float("-inf")

    def mark_finished(self, now: float) -> None:
        """Call when a meme ends: starts the cooldown and restarts the hold timers."""
        self._last_finish = now
        self.state = config.STATE_FOCUSED
        self.candidate = config.STATE_FOCUSED
        self._since = None
        self._phone_last = float("-inf")
        self._intruder_last = float("-inf")

    def update(self, now: float, phone_seen: bool, intruder_seen: bool,
               locked: bool = False) -> Optional[str]:
        """Feed one observation. Returns a state name when a meme should fire."""
        if phone_seen:
            self._phone_last = now
        if intruder_seen:
            self._intruder_last = now
        intruder_on = now - self._intruder_last <= config.LOSS_GRACE_SEC
        phone_on = now - self._phone_last <= config.LOSS_GRACE_SEC

        if intruder_on:
            candidate = config.STATE_INTRUDER
        elif phone_on:
            candidate = config.STATE_PHONE
        else:
            candidate = config.STATE_FOCUSED

        if candidate != self.candidate:
            self.candidate = candidate
            self._since = now if candidate != config.STATE_FOCUSED else None
            self.state = config.STATE_FOCUSED

        if candidate == config.STATE_FOCUSED or self._since is None:
            return None

        if now - self._since < self._needed[candidate]:
            return None

        self.state = candidate
        if locked or now - self._last_finish < config.COOLDOWN_SEC:
            return None
        return candidate

    def countdown(self, now: float) -> Optional[str]:
        """Human-readable countdown text for the overlay, or None when focused."""
        if self.candidate == config.STATE_FOCUSED or self._since is None:
            return None
        left_trigger = max(0.0, self._needed[self.candidate] - (now - self._since))
        left_cooldown = max(0.0, config.COOLDOWN_SEC - (now - self._last_finish))
        left = max(left_trigger, left_cooldown)
        if left <= 0.0:
            return "triggering"
        reason = "cooldown" if left_cooldown > left_trigger else "meme in"
        return f"{reason} {left:.1f}s"


# --------------------------------------------------------------------------- #
# Drawing
# --------------------------------------------------------------------------- #
def draw_overlay(frame: np.ndarray, roi_px: Box, dets: List[Detection], sm: StateMachine,
                 now: float, paused: bool, playing: bool, fps: float) -> None:
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Desk ROI
    cv2.rectangle(frame, roi_px[:2], roi_px[2:], COLOR_ROI, 2)
    cv2.putText(frame, "DESK ROI", (roi_px[0] + 6, roi_px[1] + 18), font, 0.5, COLOR_ROI, 1, cv2.LINE_AA)

    # Detection boxes
    for d in dets:
        x1, y1, x2, y2 = d.box
        if not d.in_roi:
            color, tag = COLOR_IGNORED, " (outside ROI)"
        elif d.label == config.LABEL_PHONE:
            color, tag = COLOR_PHONE, ""
        elif sm.candidate == config.STATE_INTRUDER:
            color, tag = COLOR_INTRUDER, ""
        else:
            color, tag = COLOR_FOCUSED, ""
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"{d.label} {d.conf:.2f}{tag}", (x1, max(14, y1 - 6)),
                    font, 0.5, color, 1, cv2.LINE_AA)

    # Header banner
    cv2.rectangle(frame, (0, 0), (w, 62), (0, 0, 0), -1)
    state_color = STATE_COLORS.get(sm.state, COLOR_FOCUSED)
    cv2.putText(frame, f"STATE: {sm.state}", (10, 24), font, 0.7, state_color, 2, cv2.LINE_AA)

    if paused:
        sub, sub_color = "PAUSED - monitoring off (press p to resume)", (0, 255, 255)
    elif playing:
        sub, sub_color = "MEME PLAYING - detection locked", (255, 255, 255)
    else:
        cd = sm.countdown(now)
        sub = f"Timer: {cd}" if cd else "Timer: idle"
        sub_color = (255, 255, 255)
    cv2.putText(frame, sub, (10, 50), font, 0.55, sub_color, 1, cv2.LINE_AA)
    cv2.putText(frame, f"{fps:4.1f} FPS", (w - 100, 24), font, 0.55, (200, 200, 200), 1, cv2.LINE_AA)

    # Footer help
    cv2.putText(frame, "q quit | p pause | t phone test | i intruder test",
                (10, h - 10), font, 0.5, (220, 220, 220), 1, cv2.LINE_AA)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def open_camera() -> cv2.VideoCapture:
    cap = cv2.VideoCapture(config.CAMERA_INDEX)
    if not cap.isOpened():
        print(f"[camera] Could not open camera index {config.CAMERA_INDEX}.")
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
    return cap


def start_meme(player: MemePlayer, state: str, manual: bool = False) -> bool:
    path = pick_meme(state)
    if not player.play(state, path, manual=manual):
        return False
    kind = "manual test" if manual else "triggered"
    print(f"[meme] {state} {kind}: {path.name if path else 'text card (no clips found)'}")
    return True


# --------------------------------------------------------------------------- #
# Main loop
# --------------------------------------------------------------------------- #
def main() -> int:
    config.ensure_dirs()
    detector = Detector()
    logger = DistractionLogger(config.LOG_FILE)
    player = MemePlayer()
    sm = StateMachine()
    cap = open_camera()

    cv2.namedWindow(config.MAIN_WINDOW, cv2.WINDOW_NORMAL)
    frame_skip = max(1, int(config.FRAME_SKIP))

    paused = False
    frame_idx = 0
    dets: List[Detection] = []
    fps = 0.0
    prev_t = time.monotonic()
    read_failures = 0

    print("[study-guard] running. q quit | p pause | t phone test | i intruder test")
    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                read_failures += 1
                if read_failures > 30:
                    print("[camera] lost the camera feed, exiting.")
                    break
                cv2.waitKey(10)
                continue
            read_failures = 0

            if config.MIRROR_PREVIEW:
                frame = cv2.flip(frame, 1)

            now = time.monotonic()
            dt = now - prev_t
            prev_t = now
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps else 1.0 / dt

            h, w = frame.shape[:2]
            roi_px = roi_to_pixels(w, h)

            # Meme window upkeep + log finished clips
            event = player.pump()
            if event is not None:
                if not event["manual"] or config.LOG_MANUAL_TESTS:
                    logger.log(str(event["state"]), str(event["meme_filename"]),
                               float(event["duration_sec"]))  # type: ignore[arg-type]
                sm.mark_finished(time.monotonic())
                print(f"[meme] finished {event['meme_filename']} "
                      f"({float(event['duration_sec']):.1f}s)")  # type: ignore[arg-type]

            playing = player.is_playing

            if paused or playing:
                dets = []  # no detection while paused or while a meme is playing
            elif frame_idx % frame_skip == 0:
                dets = detector.detect(frame, roi_px)
                phone_seen, intruder_seen = analyse(dets)
                trigger = sm.update(now, phone_seen, intruder_seen, locked=player.is_playing)
                if trigger is not None:
                    start_meme(player, trigger, manual=False)
            frame_idx += 1

            draw_overlay(frame, roi_px, dets, sm, now, paused, player.is_playing, fps)
            cv2.imshow(config.MAIN_WINDOW, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("p"):
                paused = not paused
                sm.reset()
                dets = []
                print(f"[study-guard] {'paused' if paused else 'resumed'}")
            elif key == ord("t") and not player.is_playing:
                start_meme(player, config.STATE_PHONE, manual=True)
            elif key == ord("i") and not player.is_playing:
                start_meme(player, config.STATE_INTRUDER, manual=True)
    except KeyboardInterrupt:
        pass
    finally:
        player.stop()
        cap.release()
        cv2.destroyAllWindows()
        print("[study-guard] stopped.")
    return 0


if __name__ == "__main__":
    sys.exit(main())