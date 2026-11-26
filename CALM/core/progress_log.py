from __future__ import annotations

import logging
import multiprocessing
import time
from logging.handlers import QueueHandler, QueueListener
from multiprocessing.queues import Queue
from typing import Any

# Loggers whose records worker processes send to the main process.
FORWARDED_LOGGER_NAMES = ("CALM", "MDAnalysis")


class StageTimer:
    """Logs each finished step of one unit of work at INFO level, with the time the step took."""

    def __init__(self, logger: logging.Logger, label: str) -> None:
        self.logger = logger
        self.label = label
        self.start = time.perf_counter()
        self.last = self.start

    def step(self, message: str) -> None:
        """Log '<label>: <message> in <seconds since the previous step> s'."""
        now = time.perf_counter()
        self.logger.info(f"{self.label}: {message} in {now - self.last:.1f} s")
        self.last = now

    def finish(self, message: str) -> None:
        """Log `step`'s line followed by the seconds since this timer was created."""
        now = time.perf_counter()
        self.logger.info(
            f"{self.label}: {message} in {now - self.last:.1f} s, {now - self.start:.1f} s in total"
        )
        self.last = now


class _DispatchHandler(logging.Handler):
    """Hands each record to this process's logger of the record's own name."""

    def emit(self, record: logging.LogRecord) -> None:
        logging.getLogger(record.name).handle(record)


class WorkerLogForwarding:
    """Main-process end of the worker log queue: hands worker records to this process's handlers.

    `queue` and `levels` go to each worker's initializer, which passes them
    to `forward_logs_to_queue`. `start` runs the listener thread and is
    called once the pool has started its workers, so no worker is forked
    while the thread runs. Leaving the `with` block handles every record
    still queued and stops the thread; it comes after the pool's own `with`
    block, which waits for the workers to exit.
    """

    def __init__(self) -> None:
        self.queue: Queue[logging.LogRecord] = multiprocessing.Queue()
        self.levels = {name: logging.getLogger(name).getEffectiveLevel() for name in FORWARDED_LOGGER_NAMES}
        self._listener = QueueListener(self.queue, _DispatchHandler())

    def __enter__(self) -> WorkerLogForwarding:
        return self

    def start(self) -> None:
        """Start handling queued worker records."""
        self._listener.start()

    def __exit__(self, *exc_info: Any) -> None:
        self._listener.stop()
        self.queue.close()
        self.queue.join_thread()


def forward_logs_to_queue(queue: Queue[logging.LogRecord], levels: dict[str, int]) -> None:
    """Worker side: send this process's records on each logger in `levels` to `queue`, at that level."""
    handler = QueueHandler(queue)
    for name, level in levels.items():
        target = logging.getLogger(name)
        target.handlers = [handler]
        target.setLevel(level)
        target.propagate = False


if __name__ == "__main__":
    pass
