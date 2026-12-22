"""CPU-only tests for serve/utils_llm.py's truncation guard.

Run: python tests/test_llm_truncation.py   (plain asserts, no server, no network)

The guard is the text path's copy of get_vlm_output's: a generation whose finish_reason is not "stop"
hit max_tokens, i.e. a runaway (every list this path is asked for fits in a few hundred tokens against
budgets of 2048 and up). It is raised as TruncatedLLMOutputError by default, returned under
on_truncation="partial", never cached under either, and not retried: otherwise a cut hypothesis list
would be used, scored and cached as a healthy answer.
"""
import json
import os
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

_SCRATCH = tempfile.mkdtemp(prefix="adiff-llm-trunc-test-")
os.environ["AD_DIFF_CACHE_ROOT"] = _SCRATCH
os.makedirs(os.path.join(_SCRATCH, "base"), exist_ok=True)

import serve.utils_llm as U  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


def raises(fn, exc=Exception):
    try:
        fn()
    except exc:
        return True
    return False


# ---- a fake OpenAI client: scripted (content, finish_reason) per call -------------------------------
class _Msg:
    def __init__(self, content):
        self.content, self.reasoning_content = content, "why"


class _Choice:
    def __init__(self, content, finish_reason):
        self.message, self.finish_reason = _Msg(content), finish_reason


class _Completion:
    def __init__(self, content, finish_reason):
        self.choices = [_Choice(content, finish_reason)]


class _Completions:
    def __init__(self):
        self.script, self.calls = [], []

    def create(self, **kw):
        self.calls.append(kw)
        content, finish_reason = self.script.pop(0)
        return _Completion(content, finish_reason)


class _Chat:
    def __init__(self):
        self.completions = _Completions()


class _Client:
    def __init__(self):
        self.chat = _Chat()


CLIENT = _Client()
COMPLETIONS = CLIENT.chat.completions
U.get_openai_client = lambda key, base_url: CLIENT
U.get_server_version = lambda host, port: "0.11.0"
U.get_server_fingerprint = lambda *a, **k: "fp"
MODEL = "Qwen/Qwen3-VL-30B-A3B-Instruct"


def call(prompt, script, **kw):
    COMPLETIONS.script = list(script)
    n0 = len(COMPLETIONS.calls)
    out = U.get_llm_output(prompt, MODEL, "localhost", greedy=True, **kw)
    return out, len(COMPLETIONS.calls) - n0


def cached_for_last_call():
    key = json.dumps(COMPLETIONS.calls[-1], sort_keys=True)
    raw = U.get_from_cache(key, U.llm_cache)
    return None if raw is None else json.loads(raw)


check("the error is a RuntimeError, so existing handlers behave as before",
      issubclass(U.TruncatedLLMOutputError, RuntimeError))

# ---- a finished generation: unchanged behaviour, cached, and the cache now records finish_reason ---
(out, n) = call("p-stop", [("* a\n* b", "stop")])
check("finish_reason='stop': content and reasoning returned", out == ("* a\n* b", "why") and n == 1)
ent = cached_for_last_call()
check("...and cached, with finish_reason recorded", ent is not None and ent["content"] == "* a\n* b" and ent["finish_reason"] == "stop")
(out2, n2) = call("p-stop", [("SHOULD NOT BE CALLED", "stop")])
check("...and the second call is a cache hit (no request)", out2 == out and n2 == 0)

# ---- a truncated generation: raised, not cached, not retried ----------------------------------------
check("finish_reason='length' raises TruncatedLLMOutputError by default",
      raises(lambda: call("p-length", [("* a\n* b\n* c cut mi", "length")] * 3), U.TruncatedLLMOutputError))
check("...after exactly ONE request: a runaway is not retried", len(COMPLETIONS.script) == 2)
check("...and nothing was cached for it", cached_for_last_call() is None)
try:
    call("p-length-msg", [("* a\n* b\n* c cut mi", "length")])
except U.TruncatedLLMOutputError as e:
    msg = str(e)
check("the message carries finish_reason, max_tokens, HEAD and TAIL",
      "finish_reason='length'" in msg and "max_tokens=2048" in msg and "HEAD: " in msg and "TAIL: " in msg and "c cut mi" in msg)
check("the message says it was not cached and not retried", "NOT cached" in msg and "Not retried" in msg)

# ---- on_truncation="partial": the text that arrived is returned, still not cached -------------------
(out, n) = call("p-partial", [("* a\n* b\n* c cut mi", "length")], on_truncation="partial")
check("partial: the partial text is returned", out == ("* a\n* b\n* c cut mi", "why") and n == 1)
check("partial: NOT cached, so a rerun re-queries", cached_for_last_call() is None)
(out, n) = call("p-partial", [("* fresh", "stop")], on_truncation="partial")
check("...which it does: the next call hits the server again", out == ("* fresh", "why") and n == 1)
check("partial with an EMPTY truncated response still raises (nothing to be partial about)",
      raises(lambda: call("p-partial-empty", [("", "length")], on_truncation="partial"), U.TruncatedLLMOutputError))
check("an unknown mode is refused before any request",
      raises(lambda: call("p-mode", [("x", "stop")], on_truncation="drop"), ValueError) and COMPLETIONS.script == [("x", "stop")])

# ---- a server that reports no finish_reason is not a truncation ------------------------------------
(out, n) = call("p-none", [("* a", None)])
check("finish_reason=None: accepted and cached (absence is not truncation)",
      out == ("* a", "why") and cached_for_last_call() is not None and cached_for_last_call()["finish_reason"] is None)

# ---- the read path: an entry that records a truncation reads as a miss and is deleted -------------
KEY = "test-key-truncated-entry"
U.save_to_cache(KEY, json.dumps({"content": "* a\n* b cut", "reasoning": "", "finish_reason": "length",
                                 "vllm_version": "0.11.0", "server_fingerprint": "fp"}), U.llm_cache)
check("a cached truncated entry reads as a MISS", U._get_cached_llm_output(KEY, "0.11.0", "fp") is None)
check("...and is deleted, so a re-query can repopulate it", U.get_from_cache(KEY, U.llm_cache) is None)
U.save_to_cache(KEY, json.dumps({"content": "* a\n* b", "reasoning": "", "vllm_version": "0.11.0", "server_fingerprint": "fp"}), U.llm_cache)
check("an entry from before the guard (no finish_reason) reads back as before",
      U._get_cached_llm_output(KEY, "0.11.0", "fp") == ("* a\n* b", ""))

# ---- the retry loop still retries transport faults ----------------------------------------------------
class _Flaky(_Completions):
    def create(self, **kw):
        self.calls.append(kw)
        if len(self.script) > 1:
            self.script.pop(0)
            raise ConnectionError("stub: dropped request")
        return _Completion(*self.script.pop(0))


FLAKY = _Flaky()
CLIENT.chat.completions = FLAKY
FLAKY.script = [("boom", "stop"), ("* after retry", "stop")]
out = U.get_llm_output("p-flaky", MODEL, "localhost", greedy=True)
check("a transport fault is still retried and the second attempt's answer returned", out == ("* after retry", "why") and len(FLAKY.calls) == 2)

print(f"\nAll {len(PASSED)} checks passed.")
