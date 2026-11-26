"""Tests for core/progress_log.py: per-step timing lines and worker-to-main-process log forwarding."""

from __future__ import annotations

import logging
import os
from concurrent.futures import ProcessPoolExecutor

import pytest

from CALM.core.progress_log import StageTimer, WorkerLogForwarding, forward_logs_to_queue


class _RecordList(logging.Handler):
    """Keeps every record it handles."""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def _log_from_worker(index: int) -> int:
    """Log one INFO record on a CALM and an MDAnalysis child logger; return this worker's pid."""
    logging.getLogger("CALM.test_progress_log").info(f"calm record {index} from {os.getpid()}")
    logging.getLogger("MDAnalysis.test_progress_log").info(f"mda record {index} from {os.getpid()}")
    return os.getpid()


def _run_two_workers(level: int) -> tuple[list[logging.LogRecord], list[logging.LogRecord], list[int]]:
    """Run `_log_from_worker` on 2 workers with the main CALM/MDAnalysis loggers at `level`.

    Returns the records the main process's CALM and MDAnalysis loggers handled, and the worker pids.
    """
    calm, mda = logging.getLogger("CALM"), logging.getLogger("MDAnalysis")
    saved = [(lg, lg.level, list(lg.handlers), lg.propagate) for lg in (calm, mda)]
    calm_records, mda_records = _RecordList(), _RecordList()
    try:
        for lg, records in ((calm, calm_records), (mda, mda_records)):
            lg.handlers = [records]
            lg.setLevel(level)
            lg.propagate = False
        with WorkerLogForwarding() as forwarding, ProcessPoolExecutor(
            max_workers=2, initializer=forward_logs_to_queue, initargs=(forwarding.queue, forwarding.levels),
        ) as ex:
            futures = [ex.submit(_log_from_worker, i) for i in range(4)]
            forwarding.start()
            pids = [future.result() for future in futures]
    finally:
        for lg, lg_level, handlers, propagate in saved:
            lg.setLevel(lg_level)
            lg.handlers = handlers
            lg.propagate = propagate
    return calm_records.records, mda_records.records, pids


def test_stage_timer_logs_each_step_and_the_total(caplog: pytest.LogCaptureFixture) -> None:
    logger = logging.getLogger("CALM_test_stage_timer")
    with caplog.at_level(logging.INFO, logger=logger.name):
        timer = StageTimer(logger, "frame 7")
        timer.step("leaflets split")
        timer.finish("written")
    messages = [record.getMessage() for record in caplog.records]
    assert len(messages) == 2
    assert messages[0].startswith("frame 7: leaflets split in ")
    assert messages[0].endswith(" s")
    assert messages[1].startswith("frame 7: written in ")
    assert messages[1].endswith(" s in total")
    assert all(record.levelno == logging.INFO for record in caplog.records)


def test_worker_records_reach_the_main_process_handlers() -> None:
    calm_records, mda_records, pids = _run_two_workers(logging.INFO)

    assert os.getpid() not in pids
    expected_calm = {f"calm record {i} from {pid}" for i, pid in enumerate(pids)}
    expected_mda = {f"mda record {i} from {pid}" for i, pid in enumerate(pids)}
    assert {record.getMessage() for record in calm_records} == expected_calm
    assert {record.getMessage() for record in mda_records} == expected_mda
    assert {record.process for record in calm_records} == set(pids)
    assert {record.name for record in calm_records} == {"CALM.test_progress_log"}


def test_worker_records_below_the_main_process_level_are_dropped() -> None:
    calm_records, mda_records, _ = _run_two_workers(logging.WARNING)
    assert calm_records == []
    assert mda_records == []
