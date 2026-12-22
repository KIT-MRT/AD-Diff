"""A truncated VLM generation must never be cached, and existing poison must self-heal.

Run: python tests/test_vlm_truncation.py   (no GPU, no server, no benchmark data)

With --reasoning-parser qwen3, a thinking generation that exhausts max_tokens before closing
</think> returns finish_reason='length', content=None, and everything in reasoning_content.
save_to_cache is first-write-wins under a deterministic request key, so such an entry, once cached,
could never be overwritten in place: the request would become permanently unanswerable and every
rerun would replay the same failure looking like a fresh one.

Both downstream shapes are bad and only one is loud:
    content=None  -> AttributeError in `output.splitlines()`, i.e. a crash with no useful message
    content=""    -> zero hypotheses, acc@1 scores NaN, and the run records as HEALTHY

The second is the one that matters -- a wrong number quietly treated as correct. Hence: raise on
both at the write path, and treat an already-cached empty entry as a miss + delete on the read path.
"""
import json
import os
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

_TMP = tempfile.mkdtemp(prefix="vlm_trunc_test_")
os.environ["AD_DIFF_CACHE_DELTA"] = os.path.join(_TMP, "delta")   # before the first cache open

import serve.utils_vlm as M  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


# ---- the write path refuses to cache a truncated generation -------------------------------------
class _Msg:
    def __init__(self, content, reasoning=""):
        self.content, self.reasoning_content = content, reasoning


class _Choice:
    def __init__(self, content, finish_reason, reasoning=""):
        self.message, self.finish_reason = _Msg(content, reasoning), finish_reason


class _Completion:
    def __init__(self, content, finish_reason, reasoning=""):
        self.choices = [_Choice(content, finish_reason, reasoning)]


class _Client:
    """Stands in for the OpenAI client; returns whatever the test queued."""

    def __init__(self, completion):
        self._completion = completion
        outer = self

        class _Chat:
            class _Completions:
                @staticmethod
                def create(**kw):
                    outer.last_kwargs = kw
                    return outer._completion
            completions = _Completions()
        self.chat = _Chat()


def call_with(completion, **kw):
    """Run get_vlm_output against a stubbed server, with caching and probes disabled."""
    M.get_openai_client = lambda *a, **k: _Client(completion)
    M.get_server_version = lambda *a, **k: "test"
    M.get_server_fingerprint = lambda *a, **k: "test"
    img = os.path.join(_TMP, "x.jpg")
    if not os.path.exists(img):
        from PIL import Image
        Image.new("RGB", (32, 32), (10, 20, 30)).save(img, format="JPEG")
    return M.get_vlm_output([img], "prompt", "Qwen/Qwen3-VL-30B-A3B-Thinking", "localhost", **kw)


# The write-path sections record what get_vlm_output would store instead of storing it: save_to_cache is replaced by a
# recorder, and the cache is an empty stand-in WITHOUT claim(), so no in-flight claim (whose claimant stores through
# store_claimed, not save_to_cache) is taken and every call is a fresh miss.
_saved = []
M.save_to_cache = lambda key, value, cache: _saved.append((key, value))
_REAL_CACHE = M.vlm_cache


class _EmptyCache:
    def get(self, key):
        return None

    def put_if_absent(self, key, value):
        pass

    def delete(self, key):
        pass


M.vlm_cache = _EmptyCache()

for label, content, reason in (("None (parser put everything in reasoning)", None, "length"),
                               ("empty string", "", "length"),
                               ("empty string with finish_reason=stop", "", "stop")):
    _saved.clear()
    try:
        call_with(_Completion(content, reason, reasoning="thinking " * 100))
        check(f"truncated content raises -- {label}", False)
    except RuntimeError as e:
        msg = str(e)
        check(f"truncated content raises -- {label}", True)
        check(f"...and the message names finish_reason -- {label}", repr(reason) in msg)
        check(f"...and says which shape it was -- {label}",
              ("None" in msg) if content is None else ("chars" in msg))
        check(f"...and carries a HEAD/TAIL excerpt for diagnosis -- {label}",
              "HEAD:" in msg and "TAIL:" in msg)
    check(f"...and NOTHING was cached -- {label}", _saved == [])

# PARTIAL truncation -- non-empty content with finish_reason='length'. A guard that checked only
# `if not response` would let a hypothesis list cut off mid-item pass through AND be cached as
# healthy: the same silent failure one step further along.
_saved.clear()
try:
    call_with(_Completion("Concept 1: cars\nConcept 2: va", "length"))
    check("PARTIAL truncation raises (non-empty content, finish_reason='length')", False)
except RuntimeError as e:
    check("PARTIAL truncation raises (non-empty content, finish_reason='length')", True)
    check("...and reports the content length rather than calling it empty", "29 chars" in str(e))
    check("...and shows the truncated text so a reader can tell long-output from a decode loop",
          "Concept 1: cars" in str(e))
check("...and the partial output was NOT cached", _saved == [])

# A server that does not report finish_reason at all must NOT be treated as truncated.
_saved.clear()
out_nofr = call_with(_Completion("Concept 1: cars", None))
check("absent finish_reason is not truncation", out_nofr == "Concept 1: cars")
check("...and such a response is still cached", len(_saved) == 1)

# The message has to be actionable: it should name max_tokens as the knob.
try:
    call_with(_Completion(None, "length"), max_tokens=40960)
except RuntimeError as e:
    check("the error names max_tokens and its value", "max_tokens" in str(e) and "40960" in str(e))
    check("the error says it was not cached, so a rerun re-queries", "NOT cached" in str(e))

# A healthy generation is unaffected: still returned, still cached, now with finish_reason stored.
_saved.clear()
out = call_with(_Completion("a real hypothesis", "stop"))
check("a healthy generation is returned unchanged", out == "a real hypothesis")
check("a healthy generation is still cached", len(_saved) == 1)
check("and the entry now records finish_reason", json.loads(_saved[0][1]).get("finish_reason") == "stop")

# ---- the read path heals poisoned entries ------------------------------------------------------
# Reuse the handle utils_vlm opened at import: LMDB refuses to open one environment twice in a
# process, and AD_DIFF_CACHE_DELTA (set at the top of this file) already points it at the throwaway
# directory, so nothing here touches the repo's real store.
cache = M.vlm_cache = _REAL_CACHE
M.image_stats_match = lambda stats, paths: True

STATS = {"vllm_version": "test", "server_fingerprint": "test", "image_stats": {}}


def seed(key, content, **extra):
    cache.delete(key)
    cache.put_if_absent(key, json.dumps({"content": content, "reasoning": "r", **STATS, **extra}))


for label, poison in (("null content", None), ("empty-string content", "")):
    k = f"poison::{label}"
    seed(k, poison, finish_reason="length")
    got = M._get_cached_vlm_output(k, [], "test", "test")
    check(f"a cached {label} entry is treated as a MISS", got is None)
    check(f"...and is DELETED, so first-write-wins cannot keep it forever -- {label}",
          cache.get(k) is None)

# Healthy entries still hit, and entries written before finish_reason existed still parse.
seed("healthy", "some content", finish_reason="stop")
check("a healthy entry is still a hit", M._get_cached_vlm_output("healthy", [], "test", "test")
      == ("some content", "r"))
seed("old_shape", "content from before this change")     # no finish_reason key at all
check("an entry predating the finish_reason field still parses (no KeyError)",
      M._get_cached_vlm_output("old_shape", [], "test", "test")[0] == "content from before this change")


M.vlm_cache = _EmptyCache()      # back to recording writes


# ---- the retry loop retries TRANSPORT faults but not TRUNCATION ---------------------------------
# The path has its own `for _ in range(3)` (the client runs with max_retries=0), so a dropped request
# does not abort a sweep. Truncation is excluded on purpose: finish_reason='length' is a property of
# the request, not the connection, so under greedy decoding three attempts reproduce it exactly and
# cost 3x the time to reach the same failure.
class _FlakyClient:
    """Fails `nfail` times with `exc`, then returns `completion`."""

    def __init__(self, nfail, exc, completion):
        self.calls = 0
        outer = self

        class _Chat:
            class _Completions:
                @staticmethod
                def create(**kw):
                    outer.calls += 1
                    if outer.calls <= nfail:
                        raise exc
                    return completion
            completions = _Completions()
        self.chat = _Chat()


def call_flaky(nfail, exc, completion, **kw):
    client = _FlakyClient(nfail, exc, completion)
    M.get_openai_client = lambda *a, **k: client
    M.get_server_version = lambda *a, **k: "test"
    M.get_server_fingerprint = lambda *a, **k: "test"
    img = os.path.join(_TMP, "x.jpg")
    try:
        return M.get_vlm_output([img], "prompt", "Qwen/Qwen3-VL-30B-A3B-Instruct", "localhost", **kw), client
    except Exception as e:
        return e, client


_saved.clear()
out, cli = call_flaky(2, ConnectionError("dropped"), _Completion("recovered", "stop"))
check("a transport fault is retried and the third attempt succeeds", out == "recovered")
check("...and it took exactly 3 attempts", cli.calls == 3)

out, cli = call_flaky(3, ConnectionError("dropped"), _Completion("never reached", "stop"))
check("after 3 failed attempts the last exception propagates", isinstance(out, ConnectionError))
check("...and it did not attempt a 4th time", cli.calls == 3)

_saved.clear()
out, cli = call_flaky(0, ConnectionError("unused"), _Completion("cut off mid-", "length"))
check("a TRUNCATED generation raises TruncatedVLMOutputError", isinstance(out, M.TruncatedVLMOutputError))
check("...and is NOT retried -- exactly one attempt", cli.calls == 1)
check("...and says so in the message", "Not retried" in str(out))
check("...and nothing was cached", _saved == [])
check("TruncatedVLMOutputError is a RuntimeError, so existing handlers are unaffected",
      issubclass(M.TruncatedVLMOutputError, RuntimeError))


# ---- on_truncation: an explicit mode, not a boolean ---------------------------------------------
# "Tolerate a truncation" is not one behaviour. "Use the partial text" is right for a hypothesis
# list a ranker re-sorts, and wrong for a caption: captions are embedded locally in padded batches,
# so one runaway caption at the embedder's token ceiling makes the whole batch allocate gigabytes.
_saved.clear()
out = call_with(_Completion("a runaway caption cut off mid-", "length"), on_truncation="drop")
check('on_truncation="drop" returns "" instead of the partial text', out == "")
check("...and does NOT cache it (first-write-wins would make it permanent)", _saved == [])

_saved.clear()
out = call_with(_Completion("a partial hypothesis list cut off mid-", "length"),
                on_truncation="partial")
check('on_truncation="partial" returns the PARTIAL text',
      out == "a partial hypothesis list cut off mid-")
check("...and does NOT cache it either", _saved == [])

_saved.clear()
try:
    call_with(_Completion("a partial hypothesis list", "length"))
    check('tolerance is OPT-IN: the "raise" default still raises', False)
except M.TruncatedVLMOutputError:
    check('tolerance is OPT-IN: the "raise" default still raises', True)

# "drop" governs the TRUNCATION case only, and drops whatever arrived: the outcome is "" either
# way, and the consumer's missing-caption accounting is what makes the count visible.
for bad in (None, ""):
    _saved.clear()
    check(f'"drop" drops a truncated empty response too ({bad!r})',
          call_with(_Completion(bad, "length"), on_truncation="drop") == "")

# ...but says nothing about a response that is empty WITHOUT being truncated. That is a different
# failure -- the server returned nothing while claiming it finished -- and it must still raise, or
# a broken endpoint would read as a run full of legitimately captionless images.
for mode in ("drop", "partial"):
    try:
        call_with(_Completion("", "stop"), on_truncation=mode)
        check(f'"{mode}" still raises on an empty NON-truncated response', False)
    except M.TruncatedVLMOutputError:
        check(f'"{mode}" still raises on an empty NON-truncated response', True)

# "partial" with nothing to be partial about falls through to the raise.
for bad in (None, ""):
    try:
        call_with(_Completion(bad, "length"), on_truncation="partial")
        check(f'"partial" raises when there is no partial text to use ({bad!r})', False)
    except M.TruncatedVLMOutputError:
        check(f'"partial" raises when there is no partial text to use ({bad!r})', True)

# A typo must not silently pick a behaviour. Reading an unknown mode as "raise" would abort sweeps
# that meant to tolerate; as anything else it would tolerate silently. Neither shows up in a log.
try:
    call_with(_Completion("x", "stop"), on_truncation="tolerate")
    check("an unknown mode raises ValueError rather than falling back to a default", False)
except ValueError as e:
    check("an unknown mode raises ValueError rather than falling back to a default",
          "on_truncation" in str(e) and "tolerate" in str(e))


# ---- the drop contract: "" is what every caption consumer already recognises --------------------
# The drop is only safe because each consumer has a missing-caption path keyed on exactly this
# value. HypotheSAEs' _invalid_caption_indices documents itself as mirroring the upstream filter,
# so the filter is the contract to pin.
sys.path.insert(0, os.path.join(REPO, "external/HypotheSAEs"))
from hypothesaes.utils import filter_invalid_texts  # noqa: E402

check('the embedder\'s filter drops "" (so the row is zero-filled, not embedded)',
      filter_invalid_texts(["a real caption", "", "another"]) == ["a real caption", "another"])
_adapter = open(os.path.join(REPO, "external/HypotheSAEs/hypothesaes/adiff_proposer.py")).read()
check("the adapter counts that position as an invalid caption",
      "def _invalid_caption_indices" in _adapter
      and "t is None or not str(t).strip()" in _adapter)
check("...and gates it on allow_invalid_captions rather than tolerating silently",
      "allow_invalid_captions" in _adapter)

src_p = open(os.path.join(REPO, "components/proposer.py")).read()
# Count CODE lines, not comment lines -- the call site is documented right above itself.
_drop_sites = [ln for ln in src_p.splitlines()
               if 'on_truncation="drop"' in ln and not ln.lstrip().startswith("#")]
check('the captioner drops, and does so unconditionally -- caption_dataset exists to give every '
      'caption-based arm byte-identical captions, so a per-arm policy would confound the comparison',
      len([ln for ln in _drop_sites if "caption_max_tokens" in ln]) == 1
      # the one other drop site is the feature decoder's (a cut 1-3 word decode is dropped and counted, never kept)
      and len(_drop_sites) == 2 and any("truncation_sink=sink" in ln and "self.max_tokens" in ln for ln in _drop_sites))
check("no call site keeps a truncated caption as partial text",
      'allow_truncated=True' not in src_p)

_uv = open(os.path.join(REPO, "serve/utils_vlm.py")).read()
check("the two tolerated outcomes are logged under their own markers",
      "TOLERATED TRUNCATED VLM OUTPUT" in _uv and "DROPPED TRUNCATED VLM OUTPUT" in _uv)


# ---- the NullRanker guard ------------------------------------------------------------------------
# Tolerating a truncated PROPOSER output is safe only when something downstream re-sorts the
# candidates. CLIPRanker does (AUROC over the full image sets); NullRanker does not -- it preserves
# the model's order, so that order IS the ranking and a cut list is wrong, not merely shorter.
import yaml as _y  # noqa: E402
_base = _y.safe_load(open(os.path.join(REPO, "configs/base.yaml")))
_default_ranker = (_base.get("ranker") or {}).get("method")
_offenders, _tolerating = [], []
for _f in sorted(os.listdir(os.path.join(REPO, "configs/arms"))):
    if not _f.endswith(".yaml"): continue
    _a = _y.safe_load(open(os.path.join(REPO, "configs/arms", _f))) or {}
    _at = (_a.get("proposer") or {}).get("allow_truncated", False)
    _rk = (_a.get("ranker") or {}).get("method") or _default_ranker
    if _at:
        _tolerating.append(_f)
        if _rk == "NullRanker": _offenders.append(_f)
check("no shipped arm combines allow_truncated with NullRanker", not _offenders)
check("no shipped arm sets allow_truncated: the CLIPRanker arms keep the first 10 of a runaway instead",
      _tolerating == [])
_ib_arm = (_y.safe_load(open(os.path.join(REPO, "configs/arms/two_stage_image_based.yaml"))) or {})["proposer"]
check("two_stage_image_based: truncated_list_keep_first is 10 (the prompt asks for ten) and allow_truncated is unset",
      _ib_arm.get("truncated_list_keep_first") == 10 and "allow_truncated" not in _ib_arm)
_main = open(os.path.join(REPO, "main.py")).read()
check("main.py refuses the combination at runtime, not just by convention",
      'allow_truncated") and ranker_args["method"] == "NullRanker"' in _main
      and "raise ValueError" in _main)
# The proposer MAPS the arm's settings to a mode rather than hardcoding tolerance. Checked by CALLING
# the proposer, which pins the meaning rather than the spelling of the expression.
import components.proposer as _P  # noqa: E402
from numpy import random as _npr  # noqa: E402
_modes = []


def _stub_vlm(*a, **kw):
    _modes.append(kw.get("on_truncation", "raise"))
    return "* a\n* b"


_P.get_vlm_output = _stub_vlm
_ib = {k: v for k, v in _ib_arm.items() if k not in ("allow_truncated", "truncated_list_keep_first")}   # the arm minus its policy
_items = [{"path": "/nonexistent/x.jpg"}]
for _extra, _want in (({"allow_truncated": False}, "raise"), ({"allow_truncated": True}, "partial"),
                      ({"allow_truncated": False, "truncated_list_keep_first": 5}, "partial")):
    _args = {**_ib, "context_mode": "no_context", **_extra}
    _P.VLMMultipleImageProposer(_args, _npr.default_rng(0)).get_hypotheses(_items, _items)
    check(f"the proposer MAPS the arm's settings to a mode: {_extra} -> {_want}", _modes[-1] == _want)
_P.VLMMultipleImageProposer({**_ib, "context_mode": "no_context"}, _npr.default_rng(0)).get_hypotheses(_items, _items)
check("...and an arm that sets neither key gets the fail-fast default", _modes[-1] == "raise")

# The shipped arm on a runaway: the first 10 complete hypotheses, the line the cap cut through dropped.
_cut = "\n".join(f"* h{i}" for i in range(1, 13)) + "\n* h13 cut mid"


def _stub_runaway(*a, **kw):
    _modes.append(kw.get("on_truncation", "raise"))
    snk = kw.get("truncation_sink")
    if snk is not None:
        snk.append({"mode": "partial", "finish_reason": "length", "chars": len(_cut)})
    return _cut


_P.get_vlm_output = _stub_runaway
_hyps, _logs = _P.VLMMultipleImageProposer({**_ib_arm, "context_mode": "no_context"}, _npr.default_rng(0)).get_hypotheses(_items, _items)
check("the shipped two-stage image-based arm on a runaway keeps the first 10 complete hypotheses",
      _hyps == [f"h{i}" for i in range(1, 11)] and _logs["truncated"] is True and _modes[-1] == "partial")
_P.get_vlm_output = _stub_vlm

src = open(os.path.join(REPO, "serve/utils_vlm.py")).read()
check("the read path uses .get for finish_reason, so old entries cannot KeyError",
      "cached.get('finish_reason')" in src)
check("finish_reason is not in the required-keys unpack",
      'cached["content"], cached["reasoning"]' in src and 'cached["finish_reason"]' not in src)

import shutil  # noqa: E402
shutil.rmtree(_TMP, ignore_errors=True)
print(f"\n{len(PASSED)} checks passed")
