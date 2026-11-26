"""Tests for core/spinner.py: the rotating 'preparation steps running' console spinner."""

from __future__ import annotations

import io
import logging
import sys
import time

import pytest

from CALM.core.spinner import _FRAMES, Spinner

MESSAGE = "preparation steps running"
ERASE = "\r" + " " * (len(MESSAGE) + 2) + "\r"


class _FakeTerminal(io.StringIO):
    """In-memory text stream that reports itself as a terminal."""

    def isatty(self) -> bool:
        return True


def _render(output: str) -> list[str]:
    """Lines a terminal shows for `output`: '\\r' returns to column 0, later characters overwrite earlier ones."""
    lines: list[list[str]] = [[]]
    column = 0
    for char in output:
        if char == "\n":
            lines.append([])
            column = 0
        elif char == "\r":
            column = 0
        else:
            line = lines[-1]
            if column < len(line):
                line[column] = char
            else:
                line.append(char)
            column += 1
    return ["".join(line).rstrip() for line in lines]


def _wait_for_frames(stream: io.StringIO, count: int) -> None:
    """Wait up to 5 s until `stream` holds `count` spinner frames."""
    deadline = time.monotonic() + 5.0
    while stream.getvalue().count(f"\r{MESSAGE} ") < count and time.monotonic() < deadline:
        time.sleep(0.02)


def test_non_terminal_writes_message_once(monkeypatch: pytest.MonkeyPatch) -> None:
    stderr = io.StringIO()
    monkeypatch.setattr(sys, "stderr", stderr)
    spinner = Spinner(MESSAGE)
    spinner.start()
    time.sleep(0.25)
    spinner.stop()
    assert stderr.getvalue() == f"{MESSAGE}\n"
    assert sys.stderr is stderr


def test_terminal_cycles_frames_in_place(monkeypatch: pytest.MonkeyPatch) -> None:
    stderr = _FakeTerminal()
    monkeypatch.setattr(sys, "stderr", stderr)
    spinner = Spinner(MESSAGE)
    spinner.start()
    _wait_for_frames(stderr, len(_FRAMES) + 1)
    spinner.stop()

    output = stderr.getvalue()
    drawn = [part for part in output.split("\r") if part.startswith(MESSAGE)]
    assert len(drawn) >= len(_FRAMES) + 1
    assert [part[-1] for part in drawn] == [_FRAMES[i % len(_FRAMES)] for i in range(len(drawn))]
    assert output.endswith(ERASE)
    assert _render(output) == [""]


def test_terminal_output_erases_spinner_line_first(monkeypatch: pytest.MonkeyPatch) -> None:
    stderr = _FakeTerminal()
    monkeypatch.setattr(sys, "stderr", stderr)
    monkeypatch.setattr(sys, "stdout", stderr)
    logger = logging.getLogger("CALM")
    handler = logging.StreamHandler(stderr)
    handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    logger.addHandler(handler)
    spinner = Spinner(MESSAGE)
    try:
        spinner.start()
        _wait_for_frames(stderr, 1)
        logger.warning("log record")
        _wait_for_frames(stderr, 2)
        print("printed line")
        sys.stderr.write("stderr line\n")
        spinner.stop()

        assert handler.stream is stderr
        assert sys.stderr is stderr
        assert sys.stdout is stderr
    finally:
        spinner.stop()
        logger.removeHandler(handler)

    assert _render(stderr.getvalue()) == ["WARNING: log record", "printed line", "stderr line", ""]


def test_stop_without_start_does_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    stderr = _FakeTerminal()
    monkeypatch.setattr(sys, "stderr", stderr)
    Spinner(MESSAGE).stop()
    assert stderr.getvalue() == ""
