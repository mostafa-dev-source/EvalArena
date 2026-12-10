# Runs durable job publishing and stale-attempt recovery.

import logging
import signal
from threading import Event

from evalarena.jobs.dispatch import serve


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    stop = Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    serve(stop)
