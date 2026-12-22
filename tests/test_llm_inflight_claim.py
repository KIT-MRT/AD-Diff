"""An LLM cache miss is claimed once across workers; the others wait for the claimant's answer (the pattern of
serve/utils_vlm.py, on the llm role). Arms that share their proposals send IDENTICAL judge requests at the same moment;
without the claim each would draw its own sampled verdict while first-write-wins kept only one of them, so a logged
verdict would not always be the cached one.
Run: python tests/test_llm_inflight_claim.py   (CPU only, no server, no data, a throwaway LMDB delta)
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
_TMP = tempfile.mkdtemp(prefix="llm_claim_test_")
os.environ["AD_DIFF_CACHE_DELTA"] = os.path.join(_TMP, "delta")   # before the first cache open

import serve.utils_llm as M  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


JUDGE = "openai/gpt-oss-120b"          # the judge's shape: think mode, the server's sampling defaults, a from_choices verdict
CHOICES = ["0", "1", "2"]
cache = M.llm_cache                     # the LMDB delta utils_llm opened at import (one environment per process)
M.get_server_version = lambda *a, **k: "test"
M.get_server_fingerprint = lambda *a, **k: "test"
VALUE = {"reasoning": "", "finish_reason": "stop", "vllm_version": "test", "server_fingerprint": "test"}


class _Msg:
    def __init__(self, content):
        self.content, self.reasoning_content = content, "because"


class _Choice:
    def __init__(self, content, finish):
        self.message, self.finish_reason = _Msg(content), finish


class _Completion:
    def __init__(self, content, finish):
        self.choices = [_Choice(content, finish)]


class _Client:
    """Counts its calls and keeps the last payload; fails the first `fail` of them with ConnectionError; answers after `slow` s."""

    def __init__(self, content="1", finish="stop", fail=0, slow=0.0):
        self.calls, self.last_kwargs = 0, None
        outer = self

        class _Chat:
            class _Completions:
                @staticmethod
                def create(**kw):
                    outer.calls += 1
                    outer.last_kwargs = kw
                    if outer.calls <= fail:
                        raise ConnectionError("dropped")
                    if slow:
                        time.sleep(slow)
                    return _Completion(content, finish)
            completions = _Completions()
        self.chat = _Chat()


def call(prompt, client, **kw):
    M.get_openai_client = lambda *a, **k: client
    kw.setdefault("think", True)
    kw.setdefault("from_choices", CHOICES)
    return M.get_llm_output(prompt, JUDGE, "localhost", **kw)


def key_of(prompt, **kw):
    """The request payload, i.e. the cache key: obtained with the cache off (the payload is the same either way; nothing is stored)."""
    c = _Client()
    M.USE_CACHE = False
    try:
        call(prompt, c, **kw)
    finally:
        M.USE_CACHE = True
    return json.dumps(c.last_kwargs, sort_keys=True)


def later(delay, fn):
    t = threading.Thread(target=lambda: (time.sleep(delay), fn()))
    t.start()
    return t


# ---- helpers ------------------------------------------------------------------------------------------------------------------
m = M._pending_marker()
check("a marker is pending; a value, a non-JSON string and None are not",
      M._is_pending(m) and not M._is_pending(json.dumps({"content": "x", **VALUE})) and not M._is_pending("__pending__ garbage") and not M._is_pending(None))
cache.put("pk", m)
check("_get_cached_llm_output on a marker returns _PENDING and leaves the marker in place (a reader never deletes it)",
      M._get_cached_llm_output("pk", "test", "test") is M._PENDING and cache.get("pk") == m)
cache.put("hk", json.dumps({"content": "hit", **VALUE}))
check("a healthy entry still hits", M._get_cached_llm_output("hk", "test", "test") == ("hit", ""))
check("the waiter's poll cap is 1 s (the VLM's is 5 s)", M.LLM_CLAIM_POLL_CAP_S == 1.0)

# ---- 1. a cold miss: claim, call once, store; the next identical call hits -------------------------------------------------------
c = _Client("2")
out = call("p1", c)
raw = cache.get(key_of("p1"))
check("cold miss: the server is called once and the verdict is stored under the request key, no marker left",
      out == ("2", "because") and c.calls == 1 and raw is not None and not M._is_pending(raw) and json.loads(raw)["content"] == "2")
c2 = _Client("never")
check("...and the next identical call is a hit (no request)", call("p1", c2) == ("2", "because") and c2.calls == 0)

# ---- 2. a pending marker: wait for the claimant's verdict, never call ------------------------------------------------------------
k = key_of("p2")
cache.put(k, M._pending_marker())
later(0.4, lambda: cache.put(k, json.dumps({"content": "from B", **VALUE})))
c = _Client("from A")
t0 = time.time()
out = call("p2", c)
dt = time.time() - t0
check("a pending marker: the call waits for the claimant's verdict and never calls the server",
      out == ("from B", "") and c.calls == 0 and dt >= 0.3)
check("...and sees it within one poll of the store (0.2 s x 1.5 backoff, 1 s cap)", dt < 0.4 + 1.0 + 0.3)

# ---- 3. a released marker (the claimant stored nothing): claim it and call ------------------------------------------------------
k = key_of("p3")
cache.put(k, M._pending_marker())
later(0.4, lambda: cache.delete(k))
c = _Client("0")                      # a verdict IN the choices: anything else is refused caching by the from_choices guard
out = call("p3", c)
check("a released marker: the waiter claims the key, calls the server once and stores the verdict",
      out == ("0", "because") and c.calls == 1 and json.loads(cache.get(k))["content"] == "0")

# ---- 4. every exit without a stored value releases the claim -------------------------------------------------------------------
c = _Client(fail=3)
k = key_of("p4")
try:
    call("p4", c)
    check("three transport failures propagate", False)
except ConnectionError:
    check("three transport failures propagate and the claim is released (no marker stays under the key)", c.calls == 3 and cache.get(k) is None)

M.LLM_CLAIM_WAIT_S = 0.5
c = _Client("1", fail=1)
k = key_of("p4b")
t0 = time.time()
out = call("p4b", c)
check("a retry after a transport fault keeps the claim and never waits for its OWN marker: two requests, stored, fast",
      out == ("1", "because") and c.calls == 2 and time.time() - t0 < 0.4 and json.loads(cache.get(k))["content"] == "1")
M.LLM_CLAIM_WAIT_S = 1800.0

c = _Client("cut off mid-", "length")
k = key_of("p5")
try:
    call("p5", c)
    check("a truncated answer raises", False)
except M.TruncatedLLMOutputError:
    check("a truncated answer (raise) releases the claim and stores nothing", c.calls == 1 and cache.get(k) is None)
c = _Client("cut off mid-", "length")
k = key_of("p6", on_truncation="partial")
check('a partial truncation returns the text and releases the claim',
      call("p6", c, on_truncation="partial") == ("cut off mid-", "because") and cache.get(k) is None)
c = _Client("<|start|>assistant<|channel|>analysis<|message|>hmm<|end|>")
k = key_of("p7")
out = call("p7", c)
check("leaked harmony markup that cannot be unwrapped is returned, not stored, and the claim is released",
      M._looks_like_harmony_markup(out[0]) and c.calls == 1 and cache.get(k) is None)
c = _Client("I would say partially")
k = key_of("p8")
out = call("p8", c)
check("an answer outside from_choices is returned, not stored, and the claim is released",
      out[0] == "I would say partially" and c.calls == 1 and cache.get(k) is None)

# ---- 5. a stale marker (its claimant died): outwaited twice, then taken over ---------------------------------------------------
M.LLM_CLAIM_WAIT_S = 0.3
k = key_of("p9")
cache.put(k, M._pending_marker())
c = _Client("2")
t0 = time.time()
out = call("p9", c)
check("a stale marker is outwaited twice, then the server is called here and the verdict replaces the marker",
      out == ("2", "because") and c.calls == 1 and time.time() - t0 >= 0.5 and json.loads(cache.get(k))["content"] == "2")
M.LLM_CLAIM_WAIT_S = 1800.0

# ---- 6. five arms, one judge request: identical calls in flight get ONE verdict -------------------------------------------------
results = {}
shared = _Client("1", slow=0.6)          # slow enough that the four others find the marker and wait


def worker(name):
    results[name] = call("p10", shared)


ts = [threading.Thread(target=worker, args=(n,)) for n in ("rN", "rC", "rR", "rK", "rCR")]
for t in ts:
    t.start()
    time.sleep(0.05)
for t in ts:
    t.join()
check("five concurrent identical judge calls: the server answers ONCE and all five arms get that verdict",
      shared.calls == 1 and set(results.values()) == {("1", "because")} and len(results) == 5)
c = _Client("0")
for i in range(5):
    call(f"hypothesis {i}", c)
check("a config's five hypotheses are five keys: five requests, nothing waits on anything", c.calls == 5)

# ---- 7. the cache-off path and a cache without claim are unchanged --------------------------------------------------------------
k = key_of("p11")
M.USE_CACHE = False
c = _Client("0")
check("USE_CACHE=False: no claim, no store, one request", call("p11", c) == ("0", "because") and c.calls == 1 and cache.get(k) is None)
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


real = M.llm_cache
M.llm_cache = _NoClaim()
c = _Client("2")
check("a cache without claim(): called once, stored first-write-wins, nothing else",
      call("p12", c) == ("2", "because") and c.calls == 1 and json.loads(M.llm_cache.d[key_of("p12")])["content"] == "2")
M.llm_cache = real

print(f"{len(PASSED)} checks passed")
