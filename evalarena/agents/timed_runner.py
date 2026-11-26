"""Bounded thread execution for local, cooperative Python tool functions."""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
import math
from threading import BoundedSemaphore
from typing import TypeVar

Result = TypeVar("Result")


class CapacityExceeded(RuntimeError):
    pass


class OperationTimeout(TimeoutError):
    def __init__(self, started: bool):
        self.started = started
        super().__init__("Tool deadline elapsed. Running work may continue." if started
                         else "Tool deadline elapsed before execution.")


class TimedRunner:
    """Cap in-flight operations and submissions. Running threads retain their slots."""

    def __init__(self, workers: int = 4):
        if type(workers) is not int or not 1 <= workers <= 32:
            raise ValueError("workers must be an integer between 1 and 32.")
        self._slots = BoundedSemaphore(workers)
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="evalarena-tool")

    def run(self, call: Callable[[], Result], timeout: float) -> Result:
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be positive and finite.")
        if not self._slots.acquire(blocking=False):
            raise CapacityExceeded("Timed tool capacity is exhausted.")
        try:
            future = self._pool.submit(call)
        except BaseException:
            self._slots.release()
            raise
        future.add_done_callback(lambda _: self._slots.release())
        try:
            return future.result(timeout)
        except TimeoutError:
            if future.done():
                return future.result()
            raise OperationTimeout(started=not future.cancel()) from None

    def close(self, *, wait: bool = True) -> None:
        self._pool.shutdown(wait=wait, cancel_futures=True)
