"""A VLM cache miss is claimed once across workers; the others wait for the claimant's answer (the SigLIP 2 cache's pattern,
on the VLM role). Arms that share a proposer configuration send identical proposer requests concurrently; without the claim
each would call the server and sample its own answer.
Run: python tests/test_vlm_inflight_claim.py   (CPU only, no server, no data, a throwaway LMDB delta)
"""
import json
import os
import sys
import tempfile
import threading
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.pop("AD_DIFF_CACHE_ROOT", None)
os.environ.pop("AD_DIFF_CACHE_BACKEND", None)
_TMP = tempfile.mkdtemp(prefix="vlm_claim_test_")
os.environ["AD_DIFF_CACHE_DELTA"] = os.path.join(_TMP, "delta")   # before the first cache open

import serve.utils_vlm as M  # noqa: E402
from PIL import Image  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


IMG = os.path.join(_TMP, "x.jpg")
Image.new("RGB", (32, 32), (10, 20, 30)).save(IMG, format="JPEG")
MODEL = "Qwen/Qwen3-VL-30B-A3B-Instruct"
cache = M.vlm_cache                       # the LMDB delta utils_vlm opened at import (one environment per process)
M.get_server_version = lambda *a, **k: "test"
M.get_server_fingerprint = lambda *a, **k: "test"
M.image_stats_match = lambda stats, paths: True
VALUE = {"reasoning": "", "finish_reason": "stop", "image_stats": {}, "vllm_version": "test", "server_fingerprint": "test"}


class _Msg:
    def __init__(self, content):
        self.content, self.reasoning_content = content, ""


class _Choice:
    def __init__(self, content, finish):
        self.message, self.finish_reason = _Msg(content), finish


class _Completion:
    def __init__(self, content, finish):
        self.choices = [_Choice(content, finish)]


class _Client:
    """Counts its calls; fails the first `fail` of them with ConnectionError; then answers `content` with `finish`."""

    def __init__(self, content="answer", finish="stop", fail=0):
        self.calls = 0
        outer = self

        class _Chat:
            class _Completions:
                @staticmethod
                def create(**kw):
                    outer.calls += 1
                    if outer.calls <= fail:
                        raise ConnectionError("dropped")
                    return _Completion(content, finish)
            completions = _Completions()
        self.chat = _Chat()


def call(prompt, client, **kw):
    M.get_openai_client = lambda *a, **k: client
    return M.get_vlm_output([IMG], prompt, MODEL, "localhost", **kw)


def key_of(prompt):
    return M.vlm_cache_key([IMG], prompt, MODEL)


def later(delay, fn):
    t = threading.Thread(target=lambda: (time.sleep(delay), fn()))
    t.start()
    return t


# ---- helpers ------------------------------------------------------------------------------------------------------------------
m = M._pending_marker()
check("a marker is pending; a value, a non-JSON string and None are not",
      M._is_pending(m) and not M._is_pending(json.dumps({"content": "x", **VALUE})) and not M._is_pending("__pending__ garbage") and not M._is_pending(None))
cache.put("pk", m)
check("_get_cached_vlm_output on a marker returns _PENDING and leaves the marker in place (a reader never deletes it)",
      M._get_cached_vlm_output("pk", [], "test", "test") is M._PENDING and cache.get("pk") == m)
cache.put("hk", json.dumps({"content": "hit", **VALUE}))
check("a healthy entry still hits", M._get_cached_vlm_output("hk", [], "test", "test") == ("hit", ""))

# ---- 1. a cold miss: claim, call once, store; the next identical call hits -------------------------------------------------------
c = _Client("answer one")
out = call("p1", c)
raw = cache.get(key_of("p1"))
check("cold miss: the server is called once and the answer is stored under the request key, no marker left",
      out == "answer one" and c.calls == 1 and raw is not None and not M._is_pending(raw) and json.loads(raw)["content"] == "answer one")
c2 = _Client("never")
check("...and the next identical call is a hit (no request)", call("p1", c2) == "answer one" and c2.calls == 0)

# ---- 2. a pending marker: wait for the claimant's answer, never call -------------------------------------------------------------
k = key_of("p2")
cache.put(k, M._pending_marker())
later(0.4, lambda: cache.put(k, json.dumps({"content": "from B", **VALUE})))
c = _Client("from A")
t0 = time.time()
out = call("p2", c)
check("a pending marker: the call waits for the claimant's answer and never calls the server",
      out == "from B" and c.calls == 0 and time.time() - t0 >= 0.3)
check("...and get_reasoning=True on the now-stored answer returns the pair", call("p2", c, get_reasoning=True) == ("from B", "") and c.calls == 0)

# ---- 3. a released marker (the claimant stored nothing): claim it and call ------------------------------------------------------
k = key_of("p3")
cache.put(k, M._pending_marker())
later(0.4, lambda: cache.delete(k))
c = _Client("after release")
out = call("p3", c)
check("a released marker: the waiter claims the key, calls the server once and stores the answer",
      out == "after release" and c.calls == 1 and json.loads(cache.get(k))["content"] == "after release")

# ---- 4. every exit without a stored value releases the claim -------------------------------------------------------------------
c = _Client(fail=3)
k = key_of("p4")
try:
    call("p4", c)
    check("three transport failures propagate", False)
except ConnectionError:
    check("three transport failures propagate and the claim is released (no marker stays under the key)", c.calls == 3 and cache.get(k) is None)
c = _Client("cut off mid-", "length")
k = key_of("p5")
try:
    call("p5", c)
    check("a truncated answer raises", False)
except M.TruncatedVLMOutputError:
    check("a truncated answer (raise) releases the claim and stores nothing", c.calls == 1 and cache.get(k) is None)
c = _Client("cut off mid-", "length")
k = key_of("p6")
check('a dropped truncation (on_truncation="drop") returns "" and releases the claim', call("p6", c, on_truncation="drop") == "" and cache.get(k) is None)
c = _Client("cut off mid-", "length")
k = key_of("p6b")
check('a partial truncation returns the text and releases the claim', call("p6b", c, on_truncation="partial") == "cut off mid-" and cache.get(k) is None)

# ---- 5. a stale marker (its claimant died): outwaited twice, then taken over ---------------------------------------------------
M.VLM_CLAIM_WAIT_S = 0.3
k = key_of("p7")
cache.put(k, M._pending_marker())
c = _Client("took over")
t0 = time.time()
out = call("p7", c)
check("a stale marker is outwaited twice, then the server is called here and the answer replaces the marker",
      out == "took over" and c.calls == 1 and time.time() - t0 >= 0.5 and json.loads(cache.get(k))["content"] == "took over")
M.VLM_CLAIM_WAIT_S = 1800.0

# ---- 6. two concurrent identical calls: one request, both get the same answer ---------------------------------------------------
results = {}
shared = _Client("shared answer")


def worker(name):
    results[name] = call("p8", shared)


ts = [threading.Thread(target=worker, args=(n,)) for n in ("A", "B", "C")]
for t in ts:
    t.start()
    time.sleep(0.05)
for t in ts:
    t.join()
check("three concurrent identical calls: the server answers ONCE and all three return that answer",
      shared.calls == 1 and set(results.values()) == {"shared answer"} and len(results) == 3)

# ---- 7. the cache-off path and a cache without claim are unchanged --------------------------------------------------------------
M.USE_CACHE = False
c = _Client("no cache")
check("USE_CACHE=False: no claim, no store, one request", call("p9", c) == "no cache" and c.calls == 1 and cache.get(key_of("p9")) is None)
M.USE_CACHE = True


class _NoClaim:
    """A cache object without claim (the tests' fakes): the unclaimed path."""

    def __init__(self):
        self.d = {}

    def get(self, k):
        return self.d.get(k)

    def put_if_absent(self, k, v):
        self.d.setdefault(k, v)

    def delete(self, k):
        self.d.pop(k, None)


real = M.vlm_cache
M.vlm_cache = _NoClaim()
c = _Client("plain")
check("a cache without claim(): called once, stored first-write-wins, nothing else", call("p10", c) == "plain" and c.calls == 1 and json.loads(M.vlm_cache.d[key_of("p10")])["content"] == "plain")
M.vlm_cache = real

print(f"{len(PASSED)} checks passed")
