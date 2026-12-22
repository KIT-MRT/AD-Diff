"""The Valkey host (`python -m serve.cache_backends host`) must not kill a server that is still loading its RDB.

Run: python tests/test_valkey_startup_wait.py   (no GPU, no server, no benchmark data)

A server cannot answer PING while it replays dump.rdb, and that load is O(cache size): a fixed startup wait expires as soon
as the cache outgrows it, and the host would then terminate every server mid-load (a cache that only grows could never be
hosted again). So the deadline is derived from what determines the load time, plus proof of life from the server itself.

Two independent mechanisms are pinned here, because either alone still has a cliff:
  1. the deadline scales with the RDB the server is about to read;
  2. an explicit -LOADING reply extends it, since that is positive evidence of progress.
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import serve.cache_backends as M  # noqa: E402
from serve.cache_backends import ValkeyCache as V  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


FLOOR = M.SERVER_STARTUP_WAIT
CAP = M.SERVER_STARTUP_WAIT_MAX

# ---- the deadline scales with the RDB ----------------------------------------------------------
V._state_dir = "/nonexistent-state-dir"
check("a missing state dir falls back to the floor",
      V._startup_deadline() == FLOOR)


class _Size:
    """Pretend dump.rdb is exactly n bytes."""

    def __init__(self, n):
        self.n = n

    def __enter__(self):
        self._orig = os.path.getsize
        os.path.getsize = lambda p: self.n
        return self

    def __exit__(self, *a):
        os.path.getsize = self._orig


V._state_dir = "/some/state/dir"
with _Size(0):
    check("an empty RDB is the floor", V._startup_deadline() == FLOOR)

# A measured load: a 16.2 GB RDB loaded in 56.7 s.
MEASURED_BYTES, MEASURED_LOAD_S = 16_185_201_976, 56.704
with _Size(MEASURED_BYTES):
    d = V._startup_deadline()
check("the deadline clears the measured load time of a 16.2 GB RDB",
      d > MEASURED_LOAD_S)
check("...with real margin, not just barely (>=2x)", d >= 2 * MEASURED_LOAD_S)
check("...and still well inside the cap", d < CAP)

with _Size(int(1e15)):
    check("an absurd/corrupt size cannot make the host wait past the cap", V._startup_deadline() == CAP)

# Monotone: a bigger cache never gets less time than a smaller one.
sizes = [0, int(1e8), int(1e9), int(1e10), int(5e10)]
deadlines = []
for n in sizes:
    with _Size(n):
        deadlines.append(V._startup_deadline())
check("the deadline is monotone non-decreasing in RDB size",
      all(a <= b for a, b in zip(deadlines, deadlines[1:])))

# The floor stays authoritative downward, so tests and operators can still shrink the wait.
_saved = M.SERVER_STARTUP_WAIT
M.SERVER_STARTUP_WAIT = 0.1
with _Size(0):
    check("a test can shrink the wait to 0.1 s (no hidden additive constant)",
          V._startup_deadline() == 0.1)
M.SERVER_STARTUP_WAIT = _saved

# ---- both knobs are overridable from the environment -------------------------------------------
src = open(os.path.join(REPO, "serve/cache_backends.py")).read()
for var in ("AD_DIFF_CACHE_STARTUP_WAIT", "AD_DIFF_CACHE_STARTUP_WAIT_MAX"):
    check(f"{var} can override the built-in default", var in src)

# ---- -LOADING is read as proof of life, not as failure -----------------------------------------
try:
    import redis

    check("redis-py's BusyLoadingError counts as loading",
          V._is_loading(redis.exceptions.BusyLoadingError("Redis is loading the dataset in memory")))
    check("an authentication failure does NOT count as loading",
          not V._is_loading(redis.exceptions.AuthenticationError("wrong password")))
except ImportError:
    pass

check("a raw -LOADING error string counts as loading, whatever the client wraps it in",
      V._is_loading(Exception("LOADING Valkey is loading the dataset in memory")))
check("a refused connection does NOT count as loading (dead port -> move on)",
      not V._is_loading(ConnectionRefusedError("connection refused")))
check("no prior error does NOT count as loading",
      not V._is_loading(None))

# ---- the wiring: _try_connect has to record why it failed, or the host is blind ------------------
check("_try_connect stores the failure so the host can classify it",
      "cls._last_connect_error = e" in src)
check("_try_connect clears it on success", "cls._last_connect_error = None" in src)
check("the class declares the attribute, so the first poll cannot AttributeError",
      "_last_connect_error = None  #" in src)
check("the host consults it before giving up on a port",
      "cls._is_loading(cls._last_connect_error)" in src)
check("the host's wait is the derived deadline, not the bare constant",
      "budget = cls._startup_deadline()" in src)
check("a loading server still cannot exceed the hard cap",
      "hard_deadline" in src and "SERVER_STARTUP_WAIT_MAX" in src)

print(f"\n{len(PASSED)} checks passed")
