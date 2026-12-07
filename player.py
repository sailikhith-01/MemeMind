"""Meme player: synced video + audio in a dedicated, topmost OpenCV window.

Design notes
------------
* Decoding and clock-sync run in a worker thread; it only publishes the newest
  BGR frame into a shared slot.
* All OpenCV GUI calls (imshow / namedWindow / destroyWindow) happen on the MAIN
  thread through `MemePlayer.pump()`, which is safe on Windows, Linux and macOS
  and keeps the webcam monitor window alive while a clip plays.
* Audio runs in an isolated ffpyplayer process with an optional ffplay fallback;
  OpenCV owns video display and remains independent of media backend failures.
"""

from __future__ import annotations

import importlib.util
import random
import shutil
import struct
import subprocess
import sys
import threading
import time
import traceback
from queue import Empty, Queue
from pathlib import Path
from typing import Dict, Optional

import cv2  
import numpy as np 

import config


def _find_ffplay() -> Optional[str]:
    candidates = (
        shutil.which("ffplay"),
        shutil.which("ffplay.exe"),
        str(Path(sys.prefix) / "Library" / "bin" / "ffplay.exe"),
    )
    return next(
        (
            candidate
            for candidate in candidates
            if candidate and Path(candidate).is_file()
        ),
        None,
    )


FFPLAY_EXECUTABLE = _find_ffplay()
try:
    FFPYPLAYER_AVAILABLE = importlib.util.find_spec("ffpyplayer") is not None
except (ImportError, ValueError):
    FFPYPLAYER_AVAILABLE = False

_FFPYPLAYER_AUDIO_SCRIPT = r"""
import sys
import time
import traceback
from threading import Event
from ffpyplayer.player import MediaPlayer

audio_error = Event()

def on_event(selector, value):
    if selector in ("audio:error", "read:error"):
        print(f"ffpyplayer {selector}: {value}", file=sys.stderr, flush=True)
        print("AUDIO_ERROR", flush=True)
        audio_error.set()

media = None
try:
    media = MediaPlayer(
        sys.argv[1],
        callback=on_event,
        ff_opts={"paused": True, "sync": "audio", "framedrop": True, "autoexit": True},
    )
    media.set_volume(float(sys.argv[2]))
    print("FFPY_READY", flush=True)
    if sys.stdin.readline().strip() != "PLAY":
        sys.exit(0)
    media.set_pause(False)
    while not audio_error.is_set():
        frame, delay = media.get_frame()
        if delay == "eof":
            break
        if frame is None:
            time.sleep(0.01)
        elif isinstance(delay, (int, float)) and delay > 0:
            time.sleep(min(float(delay), 0.05))
    if audio_error.is_set():
        sys.exit(2)
except Exception:
    traceback.print_exc()
    print("PLAYER_ERROR", flush=True)
    sys.exit(1)
finally:
    if media is not None:
        media.close_player()
"""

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


def has_mp4_audio_stream(path: Path) -> Optional[bool]:
    """Inspect MP4 track handlers; None means the container could not be inspected."""
    try:
        with path.open("rb") as media_file:
            media_file.seek(0, 2)
            file_size = media_file.tell()
            containers = {b"moov", b"trak", b"mdia"}

            def contains_audio(start: int, end: int) -> bool:
                position = start
                while position + 8 <= end:
                    media_file.seek(position)
                    header = media_file.read(8)
                    if len(header) != 8:
                        return False
                    box_size, box_type = struct.unpack(">I4s", header)
                    header_size = 8
                    if box_size == 1:
                        extended_size = media_file.read(8)
                        if len(extended_size) != 8:
                            return False
                        box_size = struct.unpack(">Q", extended_size)[0]
                        header_size = 16
                    elif box_size == 0:
                        box_size = end - position

                    box_end = position + box_size
                    if box_size < header_size or box_end > end:
                        return False
                    payload_start = position + header_size

                    if box_type == b"hdlr":
                        media_file.seek(payload_start)
                        handler = media_file.read(12)
                        if len(handler) == 12 and handler[8:12] == b"soun":
                            return True
                    elif box_type in containers and contains_audio(
                        payload_start, box_end
                    ):
                        return True
                    position = box_end
                return False

            return contains_audio(0, file_size)
    except OSError:
        return None


class MemePlayer:
    """Non-blocking meme player. Call `play()` to start and `pump()` every main-loop tick."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._resource_lock = threading.Lock()
        self._audio_process: Optional[subprocess.Popen] = None
        self._audio_status: Optional[Queue] = None
        self._audio_backend: Optional[str] = None
        self._video_cap: Optional[cv2.VideoCapture] = None
        self._frame: Optional[np.ndarray] = None
        self._done = False
        self._playback_ok = False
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
            self._playback_ok = False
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
        try:
            self._thread.start()
        except Exception:
            traceback.print_exc()
            with self._lock:
                self._done = True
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
        if self._thread is not None and self._thread.ident is not None:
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
        self._close_audio_process()
        with self._resource_lock:
            cap = self._video_cap
            self._video_cap = None
        if cap is not None:
            try:
                cap.release()
            except Exception:
                traceback.print_exc()

    def _close_audio_process(self) -> None:
        with self._resource_lock:
            process = self._audio_process
            self._audio_process = None
            self._audio_status = None
            self._audio_backend = None
        if process is None:
            return
        try:
            if process.poll() is None:
                process.terminate()
            process.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            try:
                process.kill()
                process.wait(timeout=1.0)
            except Exception:
                traceback.print_exc()
        except Exception:
            traceback.print_exc()
        if process.stdin is not None:
            try:
                process.stdin.close()
            except Exception:
                traceback.print_exc()
        if process.stdout is not None:
            try:
                process.stdout.close()
            except Exception:
                traceback.print_exc()

    def _finish(self) -> Dict[str, object]:
        if self._thread is not None and self._thread.ident is not None:
            self._thread.join(timeout=2.0)
        self._close_resources()
        self._close_window()
        self._active = False
        return {
            "state": self._meta.get("state", ""),
            "meme_filename": self._meta.get("meme_filename", ""),
            "duration_sec": time.monotonic() - self._started,
            "manual": bool(self._meta.get("manual", False)),
            "playback_ok": self._playback_ok,
        }

    # ------------------------------------------------------------------ #
    # Worker thread (no GUI calls in here)
    # ------------------------------------------------------------------ #
    def _worker(self, state: str, path: Optional[Path], stop: threading.Event) -> None:
        playback_ok = False
        try:
            if path is not None:
                try:
                    played = self._run_opencv(path, stop)
                except Exception:
                    traceback.print_exc()
                    self._close_resources()
                    played = False
                if not played and not stop.is_set():
                    print(f"[player] skipping unreadable clip: {path.name}")
                playback_ok = played
            elif not stop.is_set():
                try:
                    self._run_card(state, stop)
                    playback_ok = True
                except Exception:
                    traceback.print_exc()
        except Exception:
            traceback.print_exc()
        finally:
            self._close_resources()
            with self._lock:
                self._playback_ok = playback_ok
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

    @staticmethod
    def _read_audio_status(stream, statuses: Queue) -> None:
        try:
            for line in stream:
                statuses.put(line.strip())
        except Exception:
            if not getattr(stream, "closed", False):
                traceback.print_exc()

    def _start_ffpyplayer(self, path: Path, stop: threading.Event) -> bool:
        if not FFPYPLAYER_AVAILABLE or stop.is_set():
            return False
        process = subprocess.Popen(
            [
                sys.executable,
                "-u",
                "-c",
                _FFPYPLAYER_AUDIO_SCRIPT,
                str(path),
                str(float(config.MEME_VOLUME)),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            bufsize=1,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        statuses: Queue = Queue()
        with self._resource_lock:
            self._audio_process = process
            self._audio_status = statuses
            self._audio_backend = "ffpyplayer"
        if process.stdout is not None:
            threading.Thread(
                target=self._read_audio_status,
                args=(process.stdout, statuses),
                daemon=True,
            ).start()

        try:
            status = statuses.get(timeout=2.0)
        except Empty:
            print(f"[player] ffpyplayer did not initialize audio for {path.name}.")
            self._close_audio_process()
            return False
        if status != "FFPY_READY":
            print(f"[player] ffpyplayer audio failed for {path.name}: {status}")
            self._close_audio_process()
            return False
        if process.stdin is None:
            print(f"[player] ffpyplayer audio control unavailable for {path.name}.")
            self._close_audio_process()
            return False
        process.stdin.write("PLAY\n")
        process.stdin.flush()
        print(f"[player] ffpyplayer audio started: {path.name}")
        return True

    def _start_ffplay(
        self, path: Path, stop: threading.Event, seek_sec: float = 0.0
    ) -> bool:
        """Start fallback audio playback in an isolated ffplay process."""
        if FFPLAY_EXECUTABLE is None or stop.is_set():
            return False
        command = [
            FFPLAY_EXECUTABLE,
            "-nodisp",
            "-vn",
            "-autoexit",
            "-loglevel",
            "error",
            "-volume",
            str(max(0, min(100, round(float(config.MEME_VOLUME) * 100)))),
        ]
        if seek_sec > 0.0:
            command.extend(("-ss", f"{seek_sec:.3f}"))
        command.append(str(path))
        process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        with self._resource_lock:
            self._audio_process = process
            self._audio_status = None
            self._audio_backend = "ffplay"
        print(f"[player] ffplay fallback audio started: {path.name}")
        return True

    def _start_audio(self, path: Path, stop: threading.Event) -> None:
        if FFPYPLAYER_AVAILABLE:
            try:
                if self._start_ffpyplayer(path, stop):
                    return
            except Exception:
                traceback.print_exc()
                self._close_audio_process()
            print(f"[player] ffpyplayer audio unavailable for {path.name}.")
        if FFPLAY_EXECUTABLE is not None:
            try:
                if self._start_ffplay(path, stop):
                    return
            except Exception:
                traceback.print_exc()
                self._close_audio_process()
        if not self._warned_silent:
            print(f"[player] no working audio backend for {path.name}; video is silent.")
            self._warned_silent = True

    def _check_audio(
        self, path: Path, stop: threading.Event, elapsed: float, duration_sec: float
    ) -> None:
        with self._resource_lock:
            process = self._audio_process
            backend = self._audio_backend
            statuses = self._audio_status
        if process is None or backend is None:
            return

        failure = None
        if statuses is not None:
            while True:
                try:
                    status = statuses.get_nowait()
                except Empty:
                    break
                if status in ("AUDIO_ERROR", "PLAYER_ERROR"):
                    failure = status
                    break

        return_code = process.poll()
        if failure is None and return_code is not None and return_code != 0:
            failure = f"process exited with code {return_code}"
        if (
            failure is None
            and backend == "ffpyplayer"
            and return_code == 0
            and duration_sec > 0.0
            and elapsed < duration_sec - max(0.5, duration_sec * 0.05)
        ):
            failure = "audio process ended before the video"
        if failure is None:
            if return_code is not None:
                self._close_audio_process()
            return

        print(f"[player] {backend} audio failed for {path.name}: {failure}")
        self._close_audio_process()
        if backend == "ffpyplayer" and FFPLAY_EXECUTABLE is not None:
            try:
                self._start_ffplay(path, stop, seek_sec=elapsed)
                return
            except Exception:
                traceback.print_exc()
                self._close_audio_process()
        if not self._warned_silent:
            print(
                f"[player] audio fallback unavailable for {path.name}; "
                "video continues silently."
            )
            self._warned_silent = True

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
        audio_stream = has_mp4_audio_stream(path)
        if audio_stream is False:
            print(f"[player] no audio stream in {path.name}; playing video only.")
        elif float(config.MEME_VOLUME) <= 0.0:
            print(f"[player] MEME_VOLUME is zero; audio is muted for {path.name}.")
        else:
            if audio_stream is None:
                print(
                    f"[player] could not verify audio stream in {path.name}; "
                    "checking audio backends."
                )
            self._start_audio(path, stop)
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
                self._check_audio(path, stop, elapsed, duration_sec)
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