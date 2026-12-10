
import math
import time

from collections import OrderedDict
from threading import RLock


class ResponseCache:

    def __init__(self, max_size=100, ttl=300):

        if (
            type(max_size) is not int
            or max_size <= 0
        ):
            raise ValueError("Invalid cache size.")

        if not math.isfinite(ttl) or ttl <= 0:
            raise ValueError("Invalid TTL.")

        self.max_size = max_size
        self.ttl = ttl

        self.cache = OrderedDict()
        self.lock = RLock()

        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.expirations = 0

    def _remove_expired(self):

        now = time.monotonic()

        expired_keys = [
            key
            for key, (_, created_at)
            in self.cache.items()
            if now - created_at >= self.ttl
        ]

        for key in expired_keys:
            del self.cache[key]
            self.expirations += 1

    def get(self, key):

        with self.lock:

            self._remove_expired()

            if key not in self.cache:

                self.misses += 1

                return None

            value, created_at = self.cache[key]

            self.cache.move_to_end(key)

            self.hits += 1

            return value

    def set(self, key, value):

        if value is None:
            raise ValueError("Cannot cache None.")

        with self.lock:

            self._remove_expired()

            self.cache[key] = (
                value,
                time.monotonic(),
            )

            self.cache.move_to_end(key)

            while len(self.cache) > self.max_size:

                self.cache.popitem(last=False)

                self.evictions += 1

    def clear(self):

        with self.lock:

            self.cache.clear()

            self.hits = 0
            self.misses = 0
            self.evictions = 0
            self.expirations = 0

    def get_stats(self):

        with self.lock:

            self._remove_expired()

            total_requests = self.hits + self.misses

            hit_rate = (
                self.hits / total_requests
                if total_requests
                else 0.0
            )

            return {
                "size": len(self.cache),
                "max_size": self.max_size,
                "hits": self.hits,
                "misses": self.misses,
                "evictions": self.evictions,
                "expirations": self.expirations,
                "total_requests": total_requests,
                "hit_rate": hit_rate,
            }
