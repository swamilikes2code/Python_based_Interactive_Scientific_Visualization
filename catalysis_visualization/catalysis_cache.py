"""Results shared by every Bokeh session of the catalysis module.

Bokeh runs the app script again for each browser session, so a cache
defined in the script (a dict or functools.lru_cache) starts empty for every
user. A module imported by the script is loaded once per server process, so
anything stored here is computed once and then reused by every session.
"""
from threading import Lock

_MAX_ENTRIES = 256
_results = {}
_key_locks = {}
_guard = Lock()


def cached(key, compute):
    """Return compute() for this key, computing it at most once per process."""
    with _guard:
        if key in _results:
            return _results[key]
        key_lock = _key_locks.setdefault(key, Lock())
    # Sessions asking for the same result at once wait for one computation.
    with key_lock:
        with _guard:
            if key in _results:
                return _results[key]
        value = compute()
        with _guard:
            if len(_results) >= _MAX_ENTRIES:
                _results.pop(next(iter(_results)))
            _results[key] = value
            _key_locks.pop(key, None)
        return value
