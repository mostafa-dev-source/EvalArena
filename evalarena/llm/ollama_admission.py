from contextlib import contextmanager
from threading import BoundedSemaphore

_OLLAMA_SLOT = BoundedSemaphore(1)


class OllamaCapacityError(RuntimeError):
    pass


@contextmanager
def ollama_generation_slot(timeout: float = 10.0):
    if not _OLLAMA_SLOT.acquire(timeout=timeout):
        raise OllamaCapacityError("Local model capacity is currently in use.")
    try:
        yield
    finally:
        _OLLAMA_SLOT.release()
