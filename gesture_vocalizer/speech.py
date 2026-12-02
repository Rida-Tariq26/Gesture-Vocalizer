"""Letter stability tracking and non-blocking pyttsx3 speech synthesis."""

from __future__ import annotations

import logging
import queue
import threading
from typing import Optional

from .config import DEFAULT_STABILITY_WINDOWS

logger = logging.getLogger("gesture_vocalizer.speech")


class StabilityTracker:
    """Triggers speech only when the predicted letter changes and holds steady."""

    def __init__(self, stability_windows: int = DEFAULT_STABILITY_WINDOWS) -> None:
        if stability_windows < 1:
            raise ValueError("stability_windows must be >= 1.")
        self.stability_windows = stability_windows
        self.candidate_letter: Optional[str] = None
        self.candidate_count: int = 0
        self.last_spoken_letter: Optional[str] = None

    def update(self, predicted_letter: str) -> tuple[bool, int]:
        """Update stability state with a new window prediction.

        Returns (should_speak, current_stability_count).
        """
        if predicted_letter == self.candidate_letter:
            self.candidate_count += 1
        else:
            self.candidate_letter = predicted_letter
            self.candidate_count = 1

        if (
            self.candidate_count >= self.stability_windows
            and self.candidate_letter != self.last_spoken_letter
        ):
            self.last_spoken_letter = self.candidate_letter
            return True, self.candidate_count

        return False, self.candidate_count

    def reset(self) -> None:
        """Reset candidate tracking (for example after a long signal drop)."""
        self.candidate_letter = None
        self.candidate_count = 0


class SpeechEngine:
    """Background worker wrapping pyttsx3 so speech does not stall serial reading."""

    def __init__(self, rate: Optional[int] = None, enabled: bool = True) -> None:
        self.enabled = enabled
        self.rate = rate
        self._queue: queue.Queue[Optional[str]] = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self._ready_event = threading.Event()
        self._available = False

        if self.enabled:
            self._thread = threading.Thread(
                target=self._worker_loop, name="pyttsx3-speaker", daemon=True
            )
            self._thread.start()
            self._ready_event.wait(timeout=10.0)

    @property
    def available(self) -> bool:
        return self._available

    def _worker_loop(self) -> None:
        coinit_done = False
        try:
            import pythoncom  # type: ignore

            pythoncom.CoInitialize()
            coinit_done = True
        except Exception:
            pass

        engine = None
        try:
            import pyttsx3

            engine = pyttsx3.init()
            if self.rate is not None:
                engine.setProperty("rate", self.rate)
            self._available = True
        except Exception as exc:
            logger.warning("Failed to initialize pyttsx3 speech engine: %s", exc)
            self._available = False
        finally:
            self._ready_event.set()

        if not self._available or engine is None:
            if coinit_done:
                try:
                    import pythoncom  # type: ignore

                    pythoncom.CoUninitialize()
                except Exception:
                    pass
            return

        try:
            while True:
                text = self._queue.get()
                if text is None:
                    break
                try:
                    engine.say(text)
                    engine.runAndWait()
                except Exception as exc:
                    logger.warning("pyttsx3 speak failed for %r: %s", text, exc)
        finally:
            try:
                engine.stop()
            except Exception:
                pass
            if coinit_done:
                try:
                    import pythoncom  # type: ignore

                    pythoncom.CoUninitialize()
                except Exception:
                    pass

    def speak(self, text: str) -> None:
        """Queue text to be spoken asynchronously."""
        if self.enabled and self._available:
            self._queue.put(text)

    def close(self) -> None:
        """Shut down the speech worker cleanly."""
        if self._thread is not None and self._thread.is_alive():
            self._queue.put(None)
            self._thread.join(timeout=2.0)
