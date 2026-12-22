"""A cache entry is never deleted because its server cannot be identified: with no server reachable, GET /version fails,
and comparing 'version-endpoint-unavailable' with an entry's stored version must not count as a version change (which would
delete every valid entry the run reads).

Run: python tests/test_cache_server_unavailable.py   (CPU only; no server: the probes, the cache and the client are fakes)
What must hold:
  * VLM / LLM / CLIP: with the current server's version unavailable, or its fingerprint computed from a probe that failed on the
    network, a matching entry raises ServerIdentityUnavailableError and stays in the cache; no request is sent;
  * an identified, unchanged server is a hit; an identified server with another version still invalidates (deletes) the entry.
"""
import json
import os
import shutil
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)
import serve.utils_general as UG  # noqa: E402
import serve.utils_vlm as UV  # noqa: E402
import serve.utils_llm as UL  # noqa: E402
import serve.utils_clip as UCL  # noqa: E402
import components.proposer as P  # noqa: E402
from PIL import Image  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


def raises(fn, exc):
    try:
        fn()
    except exc:
        return True
    return False


class FakeCache(dict):
    def put_if_absent(self, k, v):
        self.setdefault(k, v)

    def delete(self, k):
        self.pop(k, None)


def no_client(*a, **k):
    raise AssertionError("a request was sent")


TMP = tempfile.mkdtemp(prefix="cache-unavail-test-")
try:
    img = os.path.join(TMP, "a.jpg")
    Image.new("RGB", (64, 48), (5, 6, 7)).save(img, "JPEG")
    plan = P.caption_plan({"model": "Qwen/Qwen3.8-27B", "prompt": "CAPTIONING_PROMPT"}, "centered", True)
    req = P.caption_request({"path": img}, plan)
    key = UV.vlm_request_key(**req)
    entry = json.dumps({"content": "a car", "reasoning": "", "finish_reason": "stop", "vllm_version": "0.28.0",
                        "server_fingerprint": "FP", "image_stats": UG.get_image_stats([os.path.realpath(img)])})
    cache = FakeCache({key: entry})
    UV.vlm_cache = cache
    UV.get_openai_client = no_client
    state = {"version": UG.VERSION_UNAVAILABLE, "fp": "FP-degraded"}
    UV.get_server_version = lambda h, p: state["version"]
    UV.get_server_fingerprint = lambda *a, **k: state["fp"]

    def call(**kw):
        r = dict(req)
        return UV.get_vlm_output(r.pop("images"), r.pop("prompt"), r.pop("model"), "localhost", **r, **kw)

    check("server unreachable (version unavailable) -> ServerIdentityUnavailableError, the caption is NOT deleted",
          raises(call, UG.ServerIdentityUnavailableError) and cache.get(key) == entry)
    state.update(version="0.28.0", fp="FPX")
    UG._DEGRADED_FINGERPRINTS.add("FPX")
    check("version answered but /v1/models or render failed on the network (degraded fingerprint) -> raised, kept",
          raises(call, UG.ServerIdentityUnavailableError) and key in cache)
    state.update(fp="FP")
    check("the identified, unchanged server: a hit", call() == "a car" and key in cache)
    check("an identified server with another version invalidates (deletes) the entry",
          UV._validate_vlm_entry(key, entry, [os.path.realpath(img)], "0.29.0", "FP") is None and key not in cache)

    lc = FakeCache({"k": json.dumps({"content": "x", "reasoning": "", "vllm_version": "0.10.2", "server_fingerprint": "F"})})
    UL.llm_cache = lc
    check("LLM: version unavailable -> raised, entry kept",
          raises(lambda: UL._validate_llm_entry("k", lc["k"], UG.VERSION_UNAVAILABLE, "F2"), UG.ServerIdentityUnavailableError) and "k" in lc)
    check("LLM: an identified other version still invalidates", UL._validate_llm_entry("k", lc["k"], "0.11.0", "F") is None and "k" not in lc)
    cc = FakeCache({"t": json.dumps({"embedding": [0.5, 0.5], "vllm_version": "0.13.0", "server_fingerprint": "S"})})
    check("CLIP: version unavailable -> raised, entry kept",
          raises(lambda: UCL._validate_entry("txt", cc["t"], "t", "text", UG.VERSION_UNAVAILABLE, "S2", cc), UG.ServerIdentityUnavailableError)
          and "t" in cc)
    check("CLIP: the identified, unchanged server: the embedding", list(UCL._validate_entry("txt", cc["t"], "t", "text", "0.13.0", "S", cc)) == [0.5, 0.5])
finally:
    shutil.rmtree(TMP, ignore_errors=True)
print(f"{len(PASSED)} checks passed")
