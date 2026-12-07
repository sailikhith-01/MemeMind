"""Meme player: synced video + audio in a dedicated, topmost OpenCV window.

Design notes
------------
* Decoding and clock-sync run in a worker thread; it only publishes the newest
  BGR frame into a shared slot.
* All OpenCV GUI calls (imshow / namedWindow / destroyWindow) happen on the MAIN
  thread through `MemePlayer.pump()`, which is safe on Windows, Linux and macOS
  and keeps the webcam monitor window alive while a clip plays.
* Playback chain: ffpyplayer (audio-clock sync) -> OpenCV video-only (wall-clock
  sync) -> text card. The chain is used if a clip fails or a folder is empty.
"""

from __future__ import annotations

import random
import importlib
import math
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

import cv2  
import numpy as np 

import config

try:
    MediaPlayer = importlib.import_module("ffpyplayer.player").MediaPlayer

    try:
        importlib.import_module("ffpyplayer.tools").set_loglevel("quiet")
    except Exception:  # noqa: BLE001 - log level is cosmetic only
        pass
    HAS_FFPYPLAYER = True
except Exception as _exc:  # noqa: BLE001
    MediaPlayer = None  # type: ignore[assignment]
    HAS_FFPYPLAYER = False
    print(f"[player] ffpyplayer unavailable ({_exc}); clips will play WITHOUT audio.")

_last_pick: Dict[str, str] = {}


def pick_meme(state: str) -> Optional[Path]:
    """Return a random .mp4 for the given state (avoids immediate repeats), or None."""
    folder = {
        config.STATE_PHONE: config.PHONE_DIR,
        config.STATE_INTRUDER: config.INTRUDER_DIR,
    }.get(state)
    if folder is None or not folder.is_dir():
        return None
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".mp4")
    if not files:
        return None
    choices = files
    last = _last_pick.get(state)
    if len(files) > 1 and last:
        choices = [p for p in files if p.name != last] or files
    chosen = random.choice(choices)
    _last_pick[state] = chosen.name
    return chosen


def pick_priority_meme(state: str, priority: int) -> Optional[Path]:
    """Return a numbered sequence clip, matching filename case-insensitively."""
    folder, filenames = {
        config.STATE_PHONE: (config.PHONE_DIR, config.PHONE_MEME_FILES),
        config.STATE_INTRUDER: (config.INTRUDER_DIR, config.INTRUDER_MEME_FILES),
    }.get(state, (None, ()))
    if folder is None or priority < 1 or priority > len(filenames):
        return None

    expected_stem = Path(filenames[priority - 1]).stem.casefold()
    if not folder.is_dir():
        return None
    return next(
        (
            path
            for path in sorted(folder.iterdir())
            if path.is_file()
            and path.suffix.casefold() == ".mp4"
            and path.stem.casefold() == expected_stem
        ),
        None,
    )


class MemePlayer:
    """Non-blocking meme player. Call `play()` to start and `pump()` every main-loop tick."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._resource_lock = threading.Lock()
        self._audio_player: Optional[Any] = None
        self._video_cap: Optional[cv2.VideoCapture] = None
        self._frame: Optional[np.ndarray] = None
        self._done = False
        self._active = False          # touched only from the main thread
        self._window_open = False
        self._tick = 0
        self._started = 0.0
        self._meta: Dict[str, object] = {}
        self._warned_silent = False

    # ------------------------------------------------------------------ #
    # Public API (main thread)
    # ------------------------------------------------------------------ #
    @property
    def is_playing(self) -> bool:
        with self._lock:
            return self._active and not self._done

    def play(self, state: str, path: Optional[Path], manual: bool = False) -> bool:
        """Start a clip. Returns False (and does nothing) if one is already playing."""
        if self._active:
            return False
        self._stop = threading.Event()
        with self._lock:
            self._frame = None
            self._done = False
        self._tick = 0
        self._started = time.monotonic()
        self._meta = {
            "state": state,
            "meme_filename": path.name if path else "<text-card>",
            "manual": manual,
        }
        self._active = True
        self._thread = threading.Thread(
            target=self._worker, args=(state, path, self._stop), daemon=True
        )
        self._thread.start()
        return True

    def pump(self) -> Optional[Dict[str, object]]:
        """Show the newest frame; when the clip is over, close the meme window.

        Returns an event dict (state, meme_filename, duration_sec, manual) exactly once
        when a clip finishes, otherwise None.
        """
        if not self._active:
            return None
        with self._lock:
            frame = self._frame
            self._frame = None
            done = self._done
        if done:
            return self._finish()
        if frame is not None:
            self._show(frame)
            return None
        return None

    def stop(self) -> None:
        """Abort playback and release both media resources and the popup window."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._close_resources()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=0.5)
        self._close_resources()
        self._close_window()
        self._active = False

    # ------------------------------------------------------------------ #
    # Main-thread GUI helpers
    # ------------------------------------------------------------------ #
    def _show(self, frame: np.ndarray) -> None:
        first = False
        if not self._window_open:
            cv2.namedWindow(config.MEME_WINDOW_NAME, cv2.WINDOW_NORMAL)
            h, w = frame.shape[:2]
            cv2.resizeWindow(config.MEME_WINDOW_NAME, w, h)
            cv2.moveWindow(config.MEME_WINDOW_NAME, *config.MEME_WINDOW_POS)
            self._window_open = True
            first = True
        cv2.imshow(config.MEME_WINDOW_NAME, frame)
        self._tick += 1
        if first or self._tick % 60 == 0:
            try:
                prop = getattr(cv2, "WND_PROP_TOPMOST", 5)
                cv2.setWindowProperty(config.MEME_WINDOW_NAME, prop, 1)
            except cv2.error:
                pass  # backend without topmost support

    def _close_window(self) -> None:
        try:
            cv2.destroyWindow(config.MEME_WINDOW_NAME)
        except cv2.error:
            pass
        try:
            cv2.waitKey(1)
        except cv2.error:
            pass
        self._window_open = False

    def _close_resources(self) -> None:
        with self._resource_lock:
            player = self._audio_player
            cap = self._video_cap
            self._audio_player = None
            self._video_cap = None
        if player is not None:
            try:
                player.close_player()
            except Exception as exc:  # noqa: BLE001
                print(f"[player] audio cleanup error: {exc}")
        if cap is not None:
            try:
                cap.release()
            except cv2.error as exc:
                print(f"[player] video cleanup error: {exc}")

    def _finish(self) -> Dict[str, object]:
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._close_resources()
        self._close_window()
        self._active = False
        return {
            "state": self._meta.get("state", ""),
            "meme_filename": self._meta.get("meme_filename", ""),
            "duration_sec": time.monotonic() - self._started,
            "manual": bool(self._meta.get("manual", False)),
        }

    # ------------------------------------------------------------------ #
    # Worker thread (no GUI calls in here)
    # ------------------------------------------------------------------ #
    def _worker(self, state: str, path: Optional[Path], stop: threading.Event) -> None:
        try:
            played = False
            if path is not None:
                if HAS_FFPYPLAYER:
                    played = self._run_ffpyplayer(path, stop)
                if not played and not stop.is_set():
                    if not self._warned_silent:
                        print("[player] falling back to silent OpenCV playback.")
                        self._warned_silent = True
                    played = self._run_opencv(path, stop)
            if not played and not stop.is_set():
                self._run_card(state, stop)
        except Exception as exc:  # noqa: BLE001
            print(f"[player] playback error: {exc}")
        finally:
            with self._lock:
                self._done = True

    def _publish(self, frame_bgr: np.ndarray) -> None:
        h, w = frame_bgr.shape[:2]
        if w > config.MEME_MAX_WIDTH:
            scale = config.MEME_MAX_WIDTH / float(w)
            frame_bgr = cv2.resize(
                frame_bgr, (config.MEME_MAX_WIDTH, max(1, int(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
        with self._lock:
            self._frame = frame_bgr

    def _run_ffpyplayer(self, path: Path, stop: threading.Event) -> bool:
        """Audio-clock-synced playback. ffpyplayer reports how long to wait before each
        frame is due relative to the audio clock, so video cannot drift from audio."""
        try:
            player = MediaPlayer(str(path), ff_opts={"sync": "audio", "framedrop": True})
        except Exception:  # noqa: BLE001 - retry without options
            try:
                player = MediaPlayer(str(path))
            except Exception as exc:  # noqa: BLE001
                print(f"[player] ffpyplayer could not open {path.name}: {exc}")
                return False

        with self._resource_lock:
            self._audio_player = player
        try:
            player.set_volume(float(config.MEME_VOLUME))
        except Exception:  # noqa: BLE001
            pass

        shown = 0
        t0 = time.monotonic()
        duration_sec = 0.0
        try:
            metadata = player.get_metadata()
            if isinstance(metadata, dict):
                duration_sec = float(metadata.get("duration", 0.0) or 0.0)
        except Exception:  # noqa: BLE001 - duration metadata is optional
            pass
        if not math.isfinite(duration_sec) or duration_sec <= 0.0:
            try:
                cap = cv2.VideoCapture(str(path))
                try:
                    fps = cap.get(cv2.CAP_PROP_FPS)
                    frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
                    if (
                        cap.isOpened()
                        and math.isfinite(fps)
                        and fps > 0.0
                        and math.isfinite(frame_count)
                        and frame_count > 0.0
                    ):
                        duration_sec = frame_count / fps
                finally:
                    cap.release()
            except cv2.error as exc:
                print(f"[player] duration metadata unavailable for {path.name}: {exc}")
        try:
            while not stop.is_set():
                elapsed = time.monotonic() - t0
                if elapsed >= config.MEME_MAX_SEC:
                    break
                if duration_sec > 0.0 and elapsed >= duration_sec:
                    break
                frame, val = player.get_frame()
                if val == "eof":
                    break
                if frame is None:
                    if shown == 0 and elapsed > config.MEME_OPEN_TIMEOUT_SEC:
                        break
                    time.sleep(0.01)
                    continue
                img, _pts = frame
                # val = seconds until this frame is due on the audio clock
                if isinstance(val, (int, float)) and val > 0:
                    remaining = config.MEME_MAX_SEC - (time.monotonic() - t0)
                    if duration_sec > 0.0:
                        remaining = min(
                            remaining, duration_sec - (time.monotonic() - t0)
                        )
                    stop.wait(max(0.0, min(float(val), 1.0, remaining)))
                if stop.is_set() or (
                    duration_sec > 0.0 and time.monotonic() - t0 >= duration_sec
                ):
                    break
                w, h = (int(v) for v in img.get_size())
                buf = np.frombuffer(img.to_bytearray()[0], dtype=np.uint8)
                if buf.size != w * h * 3:
                    continue
                self._publish(cv2.cvtColor(buf.reshape(h, w, 3), cv2.COLOR_RGB2BGR))
                shown += 1
        finally:
            self._close_resources()
        return shown > 0

    def _run_opencv(self, path: Path, stop: threading.Event) -> bool:
        """Video-only fallback, paced against the wall clock using the clip's FPS.
        Late frames are dropped so playback duration stays correct."""
        cap = cv2.VideoCapture(str(path))
        with self._resource_lock:
            self._video_cap = cap
        if not cap.isOpened():
            self._close_resources()
            return False
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps != fps or fps < 1.0:
            fps = 30.0
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        duration_sec = frame_count / fps if frame_count > 0 else 0.0
        frame_dur = 1.0 / fps
        t0 = time.perf_counter()
        idx = 0
        shown = 0
        try:
            while not stop.is_set():
                elapsed = time.perf_counter() - t0
                if elapsed >= config.MEME_MAX_SEC:
                    break
                if duration_sec > 0.0 and elapsed >= duration_sec:
                    break
                ok, frame = cap.read()
                if not ok:
                    break
                due = idx * frame_dur
                idx += 1
                now = time.perf_counter() - t0
                if now - due > frame_dur:
                    continue  # running late: drop this frame
                if due > now:
                    stop.wait(due - now)
                if stop.is_set() or (
                    duration_sec > 0.0 and time.perf_counter() - t0 >= duration_sec
                ):
                    break
                self._publish(frame)
                shown += 1
                if frame_count > 0 and idx - 1 >= frame_count - 1:
                    break
        finally:
            self._close_resources()
        return shown > 0

    def _run_card(self, state: str, stop: threading.Event) -> None:
        """Last-resort fallback: a plain text card (used when no clip is available)."""
        text = config.CARD_TEXT.get(state, "BACK TO WORK")
        card = np.full((360, 640, 3), (30, 30, 200), dtype=np.uint8)
        font = cv2.FONT_HERSHEY_DUPLEX
        scale, thick = 1.1, 2
        (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
        while tw > 600 and scale > 0.4:
            scale -= 0.1
            (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
        x = (640 - tw) // 2
        y = (360 + th) // 2
        cv2.putText(card, text, (x, y), font, scale, (255, 255, 255), thick, cv2.LINE_AA)
        self._publish(card)
        stop.wait(config.CARD_SEC)