from __future__ import annotations

import logging
import sys
import threading
from typing import Any, TextIO

_FRAMES = ("|", "/", "-", "\\")
_INTERVAL_SECONDS = 0.1
_CONSOLE_LOGGER_NAMES = ("CALM", "MDAnalysis")


class _ErasingStream:
    """Text stream wrapper that erases the spinner line before each write to the wrapped stream."""

    def __init__(self, spinner: Spinner, stream: TextIO) -> None:
        self._spinner = spinner
        self._stream = stream

    def write(self, text: str) -> int:
        return self._spinner.write_through(self._stream, text)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


class Spinner:
    """Shows `message` followed by a rotating | / - \\ character on stderr between `start` and `stop`.

    On a terminal a background thread turns the character in place every
    0.1 s. Output to stdout, stderr and the CALM/MDAnalysis console log
    handlers erases the spinner line first, and the spinner redraws on the
    next line. When stderr is not a terminal (the GUI's pipe, a redirected
    log), `start` writes `message` once as a plain line.
    """

    def __init__(self, message: str) -> None:
        self.message = message
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._stderr: TextIO = sys.stderr
        self._stdout: TextIO = sys.stdout
        self._handler_streams: list[tuple[logging.StreamHandler, TextIO]] = []
        self._drawn = False
        self._mid_line = False

    def start(self) -> None:
        """Start spinning on a terminal, or write `message` once elsewhere."""
        if self._thread is not None:
            return
        self._stderr = sys.stderr
        self._stdout = sys.stdout
        if not self._stderr.isatty():
            self._stderr.write(f"{self.message}\n")
            self._stderr.flush()
            return

        for name in _CONSOLE_LOGGER_NAMES:
            for handler in logging.getLogger(name).handlers:
                if isinstance(handler, logging.StreamHandler) and handler.stream in (self._stderr, self._stdout):
                    self._handler_streams.append((handler, handler.stream))
                    handler.setStream(_ErasingStream(self, handler.stream))
        sys.stderr = _ErasingStream(self, self._stderr)
        sys.stdout = _ErasingStream(self, self._stdout)

        self._stop_event.clear()
        self._thread = threading.Thread(target=self._spin, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop spinning, erase the spinner line and give the console streams back to their owners."""
        if self._thread is None:
            return
        self._stop_event.set()
        self._thread.join()
        self._thread = None
        with self._lock:
            self._erase()
            self._mid_line = False
        sys.stderr = self._stderr
        sys.stdout = self._stdout
        for handler, stream in self._handler_streams:
            handler.setStream(stream)
        self._handler_streams = []

    def write_through(self, stream: TextIO, text: str) -> int:
        """Erase the spinner line, then write `text` to `stream`."""
        with self._lock:
            self._erase()
            written = stream.write(text)
            if text:
                self._mid_line = not text.endswith("\n")
            return written

    def _spin(self) -> None:
        """Redraw the spinner line every `_INTERVAL_SECONDS` with the next character until stopped."""
        index = 0
        while not self._stop_event.is_set():
            with self._lock:
                if not self._mid_line:
                    self._stderr.write(f"\r{self.message} {_FRAMES[index % len(_FRAMES)]}")
                    self._stderr.flush()
                    self._drawn = True
            index += 1
            self._stop_event.wait(_INTERVAL_SECONDS)

    def _erase(self) -> None:
        """Overwrite the spinner line with spaces and return the cursor to the line start."""
        if self._drawn:
            self._stderr.write("\r" + " " * (len(self.message) + 2) + "\r")
            self._stderr.flush()
            self._drawn = False


# Started by each analyze entry point and stopped right before its worker
# pool forks or its first progress bar appears.
preparation_spinner = Spinner("preparation steps running")


if __name__ == "__main__":
    pass
