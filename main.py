"""Study Guard - detects phone / intruder distractions and pops up meme clips.

Keys (focus the 'Study Guard - Monitor' window):
    q  quit
    p  pause / resume monitoring (breaks)
    t  manually test a random PHONE meme
    i  manually test a random INTRUDER meme
"""

from __future__ import annotations

import faulthandler
import traceback

faulthandler.enable()

from collections import Counter
from statistics import median
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2 
import numpy as np 

import config
from logger import DistractionLogger
from player import MemePlayer, pick_meme, pick_priority_meme

Box = Tuple[int, int, int, int]

COLOR_FOCUSED = (0, 200, 0)
COLOR_PHONE = (0, 165, 255)
COLOR_INTRUDER = (0, 0, 255)
COLOR_ROI = (0, 255, 255)
COLOR_IGNORED = (150, 150, 150)
COLOR_THING = (180, 180, 180)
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


@dataclass(frozen=True)
class PersonBaseline:
    box: Box
    width: int
    height: int
    area: int
    frame_width: int
    frame_height: int


def box_area(box: Box) -> int:
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def scale_baseline(baseline: PersonBaseline, frame_width: int,
                   frame_height: int) -> Tuple[Box, float, float, float]:
    scale_x = frame_width / baseline.frame_width
    scale_y = frame_height / baseline.frame_height
    x1, y1, x2, y2 = baseline.box
    scaled_box = (
        round(x1 * scale_x),
        round(y1 * scale_y),
        round(x2 * scale_x),
        round(y2 * scale_y),
    )
    return (
        scaled_box,
        baseline.width * scale_x,
        baseline.height * scale_y,
        baseline.area * scale_x * scale_y,
    )


class StudentBaselineCalibrator:
    def __init__(self, started_at: float) -> None:
        self.baseline: Optional[PersonBaseline] = None
        self._started_at: Optional[float] = started_at
        self._samples: List[Tuple[float, float, float, float]] = []

    @property
    def status(self) -> str:
        if self._started_at is not None:
            return "calibrating"
        return "ready" if self.baseline is not None else "unavailable (press b)"

    def request(self, now: float) -> None:
        self._started_at = now
        self._samples = []

    def update(self, now: float, dets: Optional[List[Detection]],
               frame_width: int, frame_height: int, focused: bool) -> Optional[bool]:
        if self._started_at is None:
            return None

        elapsed = now - self._started_at
        if (elapsed < config.BASELINE_CALIBRATION_SEC and focused
                and dets is not None and frame_width > 0 and frame_height > 0):
            persons = [d for d in dets if d.label == config.LABEL_PERSON]
            if len(persons) == 1 and persons[0].in_roi:
                x1, y1, x2, y2 = persons[0].box
                self._samples.append((
                    x1 / frame_width,
                    y1 / frame_height,
                    x2 / frame_width,
                    y2 / frame_height,
                ))

        if elapsed < config.BASELINE_CALIBRATION_SEC:
            return None

        self._started_at = None
        if not self._samples:
            return False

        x1, y1, x2, y2 = (
            int(round(median(sample[index] for sample in self._samples) * dimension))
            for index, dimension in enumerate(
                (frame_width, frame_height, frame_width, frame_height)
            )
        )
        box = (x1, y1, x2, y2)
        width = max(0, x2 - x1)
        height = max(0, y2 - y1)
        if width == 0 or height == 0:
            return False
        self.baseline = PersonBaseline(
            box=box,
            width=width,
            height=height,
            area=width * height,
            frame_width=frame_width,
            frame_height=frame_height,
        )
        return True


class Detector:
    """Wraps the YOLO model (primary with automatic fallback)."""

    def __init__(self) -> None:
        self.model = self._load_model()
        names: Dict[int, str] = dict(self.model.names)
        wanted = {config.LABEL_PERSON, config.LABEL_PHONE}
        if not wanted.issubset(names.values()):
            raise RuntimeError(
                f"Model does not provide the required classes {sorted(wanted)}."
            )
        self.label_by_id = {
            idx: name if name in wanted else config.LABEL_THINGS
            for idx, name in names.items()
        }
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
            iou=config.NMS_IOU_THRESHOLD,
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


def analyse(dets: List[Detection], frame_width: int, frame_height: int,
            baseline: Optional[PersonBaseline]) -> Tuple[bool, bool]:
    """Return (phone_seen, intruder_seen) using only detections inside the desk ROI."""
    persons = [d for d in dets if d.label == config.LABEL_PERSON and d.in_roi]
    phones = [d for d in dets if d.label == config.LABEL_PHONE and d.in_roi]
    intruder_seen = len(persons) >= config.INTRUDER_MIN_PERSONS
    if len(persons) == 1 and baseline is not None and frame_height > 0:
        box = persons[0].box
        baseline_box, baseline_width, _, baseline_area = scale_baseline(
            baseline, frame_width, frame_height
        )
        current_width = max(0, box[2] - box[0])
        current_area = box_area(box)
        reaches_top = (
            baseline_box[1] > 0.05 * frame_height
            and box[1] <= 0.05 * frame_height
        )
        expanded = (
            baseline_area > 0
            and baseline_width > 0
            and (
                current_area / baseline_area > config.INTRUDER_AREA_RATIO
                or current_width / baseline_width > config.INTRUDER_AREA_RATIO
            )
        )
        intruder_seen = intruder_seen or reaches_top or expanded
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
                 now: float, paused: bool, playing: bool, fps: float,
                 baseline: Optional[PersonBaseline], baseline_status: str) -> None:
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Desk ROI
    cv2.rectangle(frame, roi_px[:2], roi_px[2:], COLOR_ROI, 2)
    cv2.putText(frame, "DESK ROI", (roi_px[0] + 6, roi_px[1] + 18), font, 0.5, COLOR_ROI, 1, cv2.LINE_AA)

    # Detection boxes
    for d in dets:
        x1, y1, x2, y2 = d.box
        if d.label == config.LABEL_THINGS:
            color = COLOR_THING
            tag = "" if d.in_roi else " (outside ROI)"
        elif not d.in_roi:
            color, tag = COLOR_IGNORED, " (outside ROI)"
        elif d.label == config.LABEL_PHONE:
            color, tag = COLOR_PHONE, ""
        elif d.label == config.LABEL_PERSON and sm.candidate == config.STATE_INTRUDER:
            color, tag = COLOR_INTRUDER, ""
        elif sm.candidate == config.STATE_INTRUDER:
            color, tag = COLOR_FOCUSED, ""
        else:
            color, tag = COLOR_FOCUSED, ""
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"{d.label} {d.conf:.2f}{tag}", (x1, max(14, y1 - 6)),
                    font, 0.5, color, 1, cv2.LINE_AA)

    raw_persons = [d for d in dets if d.label == config.LABEL_PERSON]
    roi_persons = [d for d in raw_persons if d.in_roi]
    current_area = max((box_area(d.box) for d in roi_persons), default=0)
    if baseline is not None:
        _, _, _, baseline_area = scale_baseline(baseline, w, h)
        ratio = current_area / baseline_area if baseline_area > 0 and current_area else None
        area_text = (
            f"current/base: {current_area}/{baseline_area:.0f} ({ratio:.2f}x)"
            if ratio is not None else f"current/base: {current_area}/n/a"
        )
    else:
        area_text = f"current/base: {current_area}/n/a"

    label_counts = Counter(d.label for d in dets)
    label_items = [f"{label} x{label_counts[label]}" for label in sorted(label_counts)]
    label_lines = ["Labels:"] if not label_items else []
    for item in label_items:
        candidate = f"{label_lines[-1]}, {item}" if label_lines else f"Labels: {item}"
        if cv2.getTextSize(candidate, font, 0.45, 1)[0][0] <= w - 20:
            if label_lines:
                label_lines[-1] = candidate
            else:
                label_lines.append(candidate)
        else:
            label_lines.append(f"  {item}")

    debug_lines = [
        f"Baseline: {baseline_status} | raw persons: {len(raw_persons)}",
        f"Person area {area_text}",
    ] + label_lines
    cv2.rectangle(frame, (0, 0), (w, 62 + 20 * len(debug_lines)), (0, 0, 0), -1)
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
    debug_y = 76
    for line in debug_lines:
        cv2.putText(frame, line, (10, debug_y), font, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
        debug_y += 20

    # Footer help
    cv2.putText(frame, "q quit | p pause | b recalibrate | t phone test | i intruder test",
                (10, h - 10), font, 0.5, (220, 220, 220), 1, cv2.LINE_AA)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def open_camera() -> cv2.VideoCapture:
    if sys.platform == "win32":
        cap = cv2.VideoCapture(config.CAMERA_INDEX, cv2.CAP_DSHOW)
    else:
        cap = cv2.VideoCapture(config.CAMERA_INDEX)
    if not cap.isOpened():
        print(f"[camera] Could not open camera index {config.CAMERA_INDEX}.")
        sys.exit(1)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    print(f"[camera] negotiated resolution: {width:.0f}x{height:.0f}")
    return cap


def start_meme(player: MemePlayer, state: str, manual: bool = False) -> bool:
    try:
        path = pick_meme(state)
        if not player.play(state, path, manual=manual):
            return False
    except Exception:
        traceback.print_exc()
        return False
    kind = "manual test" if manual else "triggered"
    print(f"[meme] {state} {kind}: {path.name if path else 'text card (no clips found)'}")
    return True


def start_sequence_meme(player: MemePlayer, state: str, priority: int) -> bool:
    try:
        path = pick_priority_meme(state, priority)
        if not player.play(state, path):
            return False
    except Exception:
        traceback.print_exc()
        return False
    print(
        f"[meme] {state} sequence {priority}: "
        f"{path.name if path else 'text card (priority clip not found)'}"
    )
    return True


# --------------------------------------------------------------------------- #
# Main loop
# --------------------------------------------------------------------------- #
def _run_main() -> int:
    config.ensure_dirs()
    detector = Detector()
    logger = DistractionLogger(config.LOG_FILE)
    player = MemePlayer()
    sm = StateMachine()
    cap = open_camera()
    baseline_calibrator = StudentBaselineCalibrator(time.monotonic())

    cv2.namedWindow(config.MAIN_WINDOW, cv2.WINDOW_NORMAL)
    preview_size: Optional[Tuple[int, int]] = None
    frame_skip = max(1, int(config.FRAME_SKIP))

    paused = False
    frame_idx = 0
    dets: List[Detection] = []
    fps = 0.0
    prev_t = time.monotonic()
    read_failures = 0
    sequence_state: Optional[str] = None
    sequence_phase: Optional[str] = None
    sequence_index = 0
    sequence_next_at = 0.0
    last_phone_seen_at = float("-inf")
    last_intruder_seen_at = float("-inf")

    print("[study-guard] running. q quit | p pause | b recalibrate | t phone test | i intruder test")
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
            display_width = min(w, config.DISPLAY_MAX_WIDTH)
            display_height = max(1, round(h * display_width / w))
            if preview_size != (display_width, display_height):
                cv2.resizeWindow(config.MAIN_WINDOW, display_width, display_height)
                preview_size = (display_width, display_height)

            # Meme window upkeep + log finished clips
            completed_sequence_state = sequence_state
            completed_sequence_phase = sequence_phase
            event = player.pump()
            if event is not None:
                if not event["manual"] or config.LOG_MANUAL_TESTS:
                    logger.log(str(event["state"]), str(event["meme_filename"]),
                               float(event["duration_sec"]))  # type: ignore[arg-type]
                print(f"[meme] finished {event['meme_filename']} "
                      f"({float(event['duration_sec']):.1f}s)")  # type: ignore[arg-type]
                if sequence_state is None:
                    sm.mark_finished(now)

            fresh_dets: Optional[List[Detection]] = None
            if paused:
                dets = []
            elif frame_idx % frame_skip == 0:
                dets = detector.detect(frame, roi_px)
                fresh_dets = dets

            calibration_result = baseline_calibrator.update(
                now,
                fresh_dets,
                w,
                h,
                focused=sm.state == config.STATE_FOCUSED,
            )
            if calibration_result is True:
                print("[baseline] calibrated from solo-person detections.")
            elif calibration_result is False:
                print("[baseline] no solo-person detections; previous baseline retained.")

            if fresh_dets is not None:
                phone_seen, intruder_seen = analyse(
                    dets, w, h, baseline_calibrator.baseline
                )
                if phone_seen:
                    last_phone_seen_at = now
                if intruder_seen:
                    last_intruder_seen_at = now
                locked = (
                    sequence_state == config.STATE_INTRUDER
                    or (sequence_state is None and player.is_playing)
                )
                trigger = sm.update(now, phone_seen, intruder_seen, locked=locked)
                if sequence_state == config.STATE_PHONE and trigger == config.STATE_INTRUDER:
                    player.stop()
                    sequence_state = config.STATE_INTRUDER
                    sequence_phase = "opening"
                    sequence_index = 1
                    start_sequence_meme(player, sequence_state, sequence_index)
                elif sequence_state is None and trigger is not None:
                    sequence_state = trigger
                    sequence_index = 1
                    if trigger == config.STATE_INTRUDER:
                        sequence_phase = "opening"
                    else:
                        sequence_phase = "phone_play"
                    start_sequence_meme(player, trigger, sequence_index)

            phone_present = now - last_phone_seen_at <= config.LOSS_GRACE_SEC
            intruder_present = now - last_intruder_seen_at <= config.LOSS_GRACE_SEC

            if (
                event is not None
                and completed_sequence_state is not None
                and completed_sequence_state == sequence_state
                and completed_sequence_phase == sequence_phase
                and event["state"] == sequence_state
            ):
                if sequence_state == config.STATE_INTRUDER:
                    if sequence_phase == "opening":
                        if now - last_intruder_seen_at >= config.INTRUDER_DEPART_GRACE_SEC:
                            sequence_phase = "exit"
                            sequence_index = 3
                            start_sequence_meme(player, sequence_state, sequence_index)
                        else:
                            sequence_phase = "loop" if intruder_present else "depart_wait"
                            if sequence_phase == "loop":
                                sequence_index = 2
                                start_sequence_meme(player, sequence_state, sequence_index)
                    elif sequence_phase == "loop":
                        if not bool(event.get("playback_ok", True)):
                            sequence_phase = "loop_failed"
                        elif now - last_intruder_seen_at >= config.INTRUDER_DEPART_GRACE_SEC:
                            sequence_phase = "exit"
                            sequence_index = 3
                            start_sequence_meme(player, sequence_state, sequence_index)
                        elif intruder_present:
                            sequence_phase = "loop_wait"
                            sequence_next_at = now + config.INTRUDER_LOOP_GAP_SEC
                        else:
                            sequence_phase = "depart_wait"
                    elif sequence_phase == "exit":
                        sequence_state = None
                        sequence_phase = None
                        sequence_index = 0
                        sm.mark_finished(now)
                elif sequence_state == config.STATE_PHONE and sequence_phase == "phone_play":
                    if phone_present:
                        sequence_index = sequence_index % len(config.PHONE_MEME_FILES) + 1
                        sequence_phase = "phone_wait"
                        sequence_next_at = now + config.PHONE_SEQUENCE_GAP_SEC
                    else:
                        sequence_state = None
                        sequence_phase = None
                        sequence_index = 0
                        sm.mark_finished(now)

            if sequence_state == config.STATE_PHONE and not phone_present:
                if player.is_playing:
                    player.stop()
                sequence_state = None
                sequence_phase = None
                sequence_index = 0
                sm.mark_finished(now)
            elif sequence_state == config.STATE_PHONE and sequence_phase == "phone_wait":
                if now >= sequence_next_at:
                    sequence_phase = "phone_play"
                    start_sequence_meme(player, sequence_state, sequence_index)

            if sequence_state == config.STATE_INTRUDER:
                departed = (
                    now - last_intruder_seen_at >= config.INTRUDER_DEPART_GRACE_SEC
                )
                if departed and sequence_phase in (
                    "loop", "loop_wait", "depart_wait", "loop_failed"
                ):
                    if player.is_playing:
                        player.stop()
                    sequence_phase = "exit"
                    sequence_index = 3
                    start_sequence_meme(player, sequence_state, sequence_index)
                elif sequence_phase == "depart_wait" and intruder_present:
                    sequence_phase = "loop"
                    sequence_index = 2
                    start_sequence_meme(player, sequence_state, sequence_index)
                elif (
                    sequence_phase == "loop_wait"
                    and intruder_present
                    and now >= sequence_next_at
                ):
                    sequence_phase = "loop"
                    sequence_index = 2
                    start_sequence_meme(player, sequence_state, sequence_index)

            frame_idx += 1

            draw_overlay(
                frame, roi_px, dets, sm, now, paused, player.is_playing, fps,
                baseline_calibrator.baseline, baseline_calibrator.status,
            )
            cv2.imshow(config.MAIN_WINDOW, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("p"):
                paused = not paused
                sm.reset()
                dets = []
                print(f"[study-guard] {'paused' if paused else 'resumed'}")
            elif key == ord("b"):
                baseline_calibrator.request(time.monotonic())
                print("[baseline] recalibration started; remain alone in the ROI for 2 seconds.")
            elif key == ord("t") and not player.is_playing and sequence_state is None:
                start_meme(player, config.STATE_PHONE, manual=True)
            elif key == ord("i") and not player.is_playing and sequence_state is None:
                start_meme(player, config.STATE_INTRUDER, manual=True)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            player.stop()
        except Exception:
            traceback.print_exc()
        try:
            cap.release()
        except Exception:
            traceback.print_exc()
        try:
            cv2.destroyAllWindows()
        except Exception:
            traceback.print_exc()
        print("[study-guard] stopped.")
    return 0


def main() -> int:
    try:
        return _run_main()
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())