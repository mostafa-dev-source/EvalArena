
import pytest

from evalarena.optimization.response_cache import (
    ResponseCache,
)


def test_cache_set_and_get():

    cache = ResponseCache()

    cache.set("question", "answer")

    assert cache.get("question") == "answer"


def test_cache_miss():

    cache = ResponseCache()

    assert cache.get("missing") is None

    assert cache.get_stats()["misses"] == 1


def test_cache_hit():

    cache = ResponseCache()

    cache.set("a", "response")

    cache.get("a")

    assert cache.get_stats()["hits"] == 1


def test_cache_hit_rate():

    cache = ResponseCache()

    cache.set("a", "answer")

    cache.get("a")
    cache.get("b")

    assert cache.get_stats()["hit_rate"] == 0.5


def test_lru_eviction():

    cache = ResponseCache(max_size=2)

    cache.set("a", "A")
    cache.set("b", "B")
    cache.set("c", "C")

    assert cache.get("a") is None
    assert cache.get("b") == "B"
    assert cache.get("c") == "C"


def test_recent_access_prevents_eviction():

    cache = ResponseCache(max_size=2)

    cache.set("a", "A")
    cache.set("b", "B")

    cache.get("a")

    cache.set("c", "C")

    assert cache.get("a") == "A"
    assert cache.get("b") is None


def test_cache_expiration(monkeypatch):

    clock = [100.0]

    monkeypatch.setattr(
        "evalarena.optimization.response_cache.time.monotonic",
        lambda: clock[0],
    )

    cache = ResponseCache(ttl=10)

    cache.set("a", "answer")

    clock[0] = 111.0

    assert cache.get("a") is None

    assert cache.get_stats()["expirations"] == 1


def test_cache_update():

    cache = ResponseCache()

    cache.set("a", "old")
    cache.set("a", "new")

    assert cache.get("a") == "new"
    assert cache.get_stats()["size"] == 1


def test_cache_clear():

    cache = ResponseCache()

    cache.set("a", "answer")

    cache.get("a")

    cache.clear()

    stats = cache.get_stats()

    assert stats["size"] == 0
    assert stats["hits"] == 0
    assert stats["misses"] == 0


def test_eviction_count():

    cache = ResponseCache(max_size=1)

    cache.set("a", "A")
    cache.set("b", "B")

    assert cache.get_stats()["evictions"] == 1


def test_empty_response():

    cache = ResponseCache()

    cache.set("a", "")

    assert cache.get("a") == ""


def test_none_response():

    cache = ResponseCache()

    with pytest.raises(ValueError):
        cache.set("a", None)


@pytest.mark.parametrize("size", [0, -1, 1.5, True])
def test_invalid_cache_size(size):

    with pytest.raises(ValueError):
        ResponseCache(max_size=size)


@pytest.mark.parametrize(
    "ttl",
    [0, -1, float("inf"), float("nan")],
)
def test_invalid_ttl(ttl):

    with pytest.raises(ValueError):
        ResponseCache(ttl=ttl)
