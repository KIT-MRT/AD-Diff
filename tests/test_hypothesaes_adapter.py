"""The HypotheSAEs adapter's caption tier: invalid captions, SAE sizing, and the caption-embedding cache.

Run: python tests/test_hypothesaes_adapter.py   (CPU only, no server, no model download)

Upstream's get_local_embeddings() filters None and whitespace-only texts out of its input, so a
degenerate VLM caption never appears in the returned dict; a plain np.stack([text2embedding[t] ...])
would raise KeyError after the entire captioning pass. Rare at 2,000 captions, likely at the 272,000
an uncapped low-concentration pair produces.

Length is load-bearing: the arrays index positionally into dataset1/dataset2 all the way out to
scores1/scores2, so a bad row must be zero-filled, never dropped.
"""
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "external/HypotheSAEs"))

# BEFORE the first _embed call, not next to the cache section further down: _embed routes through
# the shared "emb" role by default, so an unset delta root sends the fake vectors below into the
# repo's own cache/cache_emb -- under the REAL default embedder name, at the wrong dimensionality.
_TMP = tempfile.mkdtemp(prefix="hsae_emb_test_")
os.environ["AD_DIFF_CACHE_DELTA"] = os.path.join(_TMP, "delta")

import hypothesaes.adiff_proposer as M  # noqa: E402
from hypothesaes.adiff_proposer import HypotheSAEsProposer, size_sae_for_dataset  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


# ---- which captions count as invalid -----------------------------------------------------------
for texts, want in ((["a", "b"], []), (["a", "", "c"], [1]),
                    (["a", None, "  ", "d"], [1, 2]), ([" ", "\n\t"], [0, 1])):
    check(f"_invalid_caption_indices{texts}",
          HypotheSAEsProposer._invalid_caption_indices(texts) == want)


# ---- _embed zero-fills rather than raising, and preserves length --------------------------------
class _Stub(HypotheSAEsProposer):
    def __init__(self, args=None):
        self.args = args or {}


_EMB = {"a": np.ones(4, np.float32), "c": 2 * np.ones(4, np.float32)}
M.get_local_embeddings = lambda texts, **kw: _EMB

out = _Stub()._embed(["a", "", "c", None])
check("_embed returns one row per input, including the invalid ones", out.shape == (4, 4))
check("_embed zero-fills the invalid rows", bool(np.all(out[1] == 0) and np.all(out[3] == 0)))
check("_embed leaves the valid rows untouched", bool(np.all(out[0] == 1) and np.all(out[2] == 2)))
check("_embed does not raise KeyError on a caption the embedder dropped", True)


# ---- the default is to refuse, and the opt-in names the condition -------------------------------
def _propose_with(captions_a, captions_b, args):
    prop = _Stub(args)
    d1 = [{"path": f"/fake/a{i}.jpg", "caption": c} for i, c in enumerate(captions_a)]
    d2 = [{"path": f"/fake/b{i}.jpg", "caption": c} for i, c in enumerate(captions_b)]
    texts = [i["caption"] for i in d1] + [i["caption"] for i in d2]
    invalid = prop._invalid_caption_indices(texts)
    if invalid and not args.get("allow_invalid_captions", False):
        raise ValueError("refused")
    return len(invalid)


try:
    _propose_with(["ok", ""], ["ok", "ok"], {})
    check("an empty caption is refused by default", False)
except ValueError:
    check("an empty caption is refused by default", True)

check("allow_invalid_captions tolerates it and counts it",
      _propose_with(["ok", ""], ["ok", None], {"allow_invalid_captions": True}) == 2)
check("clean captions need no opt-in", _propose_with(["ok"], ["ok"], {}) == 0)

# The real error message has to be actionable: count, percentage, offending paths, and the flag.
src = open(os.path.join(ROOT, "external/HypotheSAEs/hypothesaes/adiff_proposer.py")).read()
for token in ("captions are empty or None", "First offenders", "allow_invalid_captions: true"):
    check(f"the refusal message mentions {token!r}", token in src)
check("the count reaches the logs as n_invalid_captions", '"n_invalid_captions": n_invalid_captions' in src)


# ---- SAE sizing must keep adapting above 10K captions -------------------------------------------
# Upstream's README anchors: (64, 4) at ~1K captions, (256, 8) at ~10K, (1024, 8) at ~100K -- a
# factor of 4 in M per decade; a table that stopped at (256, 8) would be four times under-sized at upstream's 100K anchor.
for _n, _m in ((1_000, 64), (20_000, 256), (100_000, 1024)):
    check(f"upstream anchor honoured at {_n:,} captions -> M={_m}", size_sae_for_dataset(_n, 10)[0] == _m)

check("M keeps growing past 256 instead of saturating",
      size_sae_for_dataset(272_000, 10)[0] > 256)
check("an uncapped low-concentration pair (272k captions) gets M=1024",
      size_sae_for_dataset(272_000, 10)[0] == 1024)
check("the progression continues one decade further (>= 1M -> 4096)",
      size_sae_for_dataset(2_000_000, 10)[0] == 4096)
check("M is monotone non-decreasing in N",
      all(size_sae_for_dataset(a, 10)[0] <= size_sae_for_dataset(b, 10)[0]
          for a, b in zip([30, 150, 1_000, 5_000, 20_000, 50_000, 200_000, 2_000_000][:-1],
                          [30, 150, 1_000, 5_000, 20_000, 50_000, 200_000, 2_000_000][1:])))
check("K stays at 8 above 10K, as upstream's anchors do",
      all(size_sae_for_dataset(n, 10)[1] == 8 for n in (20_000, 100_000, 2_000_000)))
check("the small-N tiers are unchanged",
      [size_sae_for_dataset(n, 10)[:2] for n in (30, 150, 1_000, 5_000)] == [(16, 2), (32, 4), (64, 4), (128, 8)])
check("n_select still caps at num_hypotheses, not at M//4",
      size_sae_for_dataset(2_000_000, 10)[2] == 10)


# ---- the caption embedder routes through the shared, concurrency-safe cache seam ----------------
# Upstream's chunk_NNN.npy cache has no locking: _get_next_chunk_index() is called once per run and
# returns max(index)+1, so two jobs pick the same index, and _save_embedding_chunk() does a bare
# np.save. Concurrent sweep runs would lose entries silently or read a torn pickle at start.
_calls = {"n": 0, "texts": []}
_VEC = {t: np.full(6, float(i), dtype=np.float32) for i, t in enumerate(["cap one", "cap two", "cap three"])}


def _fake_local_embeddings(texts, **kw):
    _calls["n"] += 1
    _calls["texts"].append(sorted(texts))
    return {t: _VEC[t] for t in texts if t in _VEC}


M.get_local_embeddings = _fake_local_embeddings
_prop = _Stub({"embedder_model": "fake/model"})
_texts = ["cap one", "cap two", "cap one", "cap three"]

_out1 = _prop._embed(_texts)
check("shared cache: cold run embeds each distinct caption once",
      _calls["n"] == 1 and _calls["texts"][0] == ["cap one", "cap three", "cap two"])
check("shared cache: rows come back in input order, duplicates repeated",
      _out1.shape == (4, 6) and np.array_equal(_out1[0], _out1[2]))

_before = _calls["n"]
_out2 = _prop._embed(_texts)
check("shared cache: a warm run does not call the embedder at all", _calls["n"] == _before)
check("shared cache: warm rows are identical to the cold ones", np.array_equal(_out1, _out2))

check("the model is in the key, so two embedder models cannot collide",
      HypotheSAEsProposer._shared_cache_key("model/a", "x") != HypotheSAEsProposer._shared_cache_key("model/b", "x"))
check("and the tag keeps these disjoint from other roles' entries in the same store",
      "hypothesaes-embedding" in HypotheSAEsProposer._shared_cache_key("m", "x"))

_src = open(os.path.join(ROOT, "external/HypotheSAEs/hypothesaes/adiff_proposer.py")).read()
check("upstream's unlocked chunk cache is only reachable by naming embedding_cache_name",
      "if not cache_name:" in _src and "embedding_cache_name is set" in _src)

# ---- a damaged cached entry is a miss, not a wrong-length row ----------------------------------
# The store writes `dim` alongside the bytes; the read path has to check it. A truncated but
# 4-byte-aligned value decodes to a SHORT float32 vector without raising, and would surface much
# later as an np.stack shape error naming neither the cache nor the model.
import base64 as _b64  # noqa: E402
import json as _json  # noqa: E402


def _put_raw(key, value):
    # Scoped so the handle is released before _embed opens the same env: LMDB refuses to open one
    # environment twice in a process.
    from serve.cache_backends import open_cache
    c = open_cache("emb", "cache/cache_emb")
    c.delete(key)
    c.put_if_absent(key, value)


# The entries are BINARY under the f32 key; base64 JSON under the older key is read only as a fallback.
_key = HypotheSAEsProposer._shared_cache_key_f32("fake/model", "cap one")
_truncated = M.encode_f32_entry(np.zeros(6, np.float32))[:-12]      # a binary entry cut short (4-byte aligned)
_put_raw(_key, _truncated)
_before = _calls["n"]
_out3 = _prop._embed(["cap one", "cap two"])
check("a truncated binary entry is dropped and recomputed rather than returning a short row",
      _calls["n"] == _before + 1 and _out3.shape == (2, 6))
check("and the recomputed row is the right one", np.array_equal(_out3[0], _VEC["cap one"]))
_before = _calls["n"]
_out4 = _prop._embed(["cap one", "cap two"])
check("the replacement entry lands, so the next run hits (the damaged one was deleted first)",
      _calls["n"] == _before and np.array_equal(_out3, _out4))

_put_raw(HypotheSAEsProposer._shared_cache_key_f32("fake/model", "cap two"), b"\xff\xfe not a header")
_before = _calls["n"]
_out5 = _prop._embed(["cap two"])
check("a binary value without a header is also just a miss",
      _calls["n"] == _before + 1 and np.array_equal(_out5[0], _VEC["cap two"]))

# the fallback: an older base64 entry (and only that) is read, a damaged one dropped
from serve.cache_backends import open_cache as _oc  # noqa: E402
_c = _oc("emb", "cache/cache_emb")
_c.delete(HypotheSAEsProposer._shared_cache_key_f32("fake/model", "cap three"))
_c.put_if_absent(HypotheSAEsProposer._shared_cache_key("fake/model", "cap three"),
                 _json.dumps({"dim": 6, "b64": _b64.b64encode(_VEC["cap three"].tobytes()).decode()}))
del _c
_before = _calls["n"]
_out6 = _prop._embed(["cap three"])
check("an older entry (base64 JSON under the older key) is still a hit, through the fallback read",
      _calls["n"] == _before and np.array_equal(_out6[0], _VEC["cap three"]))
_put_raw(HypotheSAEsProposer._shared_cache_key("fake/model", "cap three"),
         _json.dumps({"dim": 6, "b64": _b64.b64encode(np.zeros(3, np.float32).tobytes()).decode()}))
_before = _calls["n"]
_out7 = _prop._embed(["cap three"])
check("a damaged old entry is dropped and recomputed; the recomputed one lands under the f32 key",
      _calls["n"] == _before + 1 and np.array_equal(_out7[0], _VEC["cap three"]))


# ---- what allow_invalid_captions must NOT rescue ------------------------------------------------
# The flag tolerates a few degenerate captions among many. A captioning pass that produced no usable
# text at all is a different failure, and zero-filling it would hand the SAE an (N, 0) matrix.
check("an empty text list is still legal and returns an empty matrix",
      HypotheSAEsProposer._stack_embeddings([], {}, "m").shape == (0, 0))
try:
    HypotheSAEsProposer._stack_embeddings(["a", "b"], {}, "m")
    check("nothing embedded is refused even under allow_invalid_captions", False)
except ValueError as e:
    check("nothing embedded is refused even under allow_invalid_captions",
          "nothing to train an SAE on" in str(e) and "allow_invalid_captions" in str(e))
try:
    HypotheSAEsProposer._stack_embeddings(
        ["a", "b"], {"a": np.ones(4, np.float32), "b": np.ones(8, np.float32)}, "m")
    check("mixed embedding sizes are refused with a message naming the cache", False)
except ValueError as e:
    check("mixed embedding sizes are refused with a message naming the cache",
          "[4, 8]" in str(e) and "emb" in str(e))

try:
    _Stub({"embedder_model": "fake/model"})._embed(["", None, "   "])
    check("all-invalid captions raise instead of returning an (N, 0) matrix", False)
except ValueError:
    check("all-invalid captions raise instead of returning an (N, 0) matrix", True)

check("one stacking helper serves both the shared-cache and the upstream-chunk branch",
      _src.count("return self._stack_embeddings(texts, text2embedding, ") == 2)

import shutil  # noqa: E402
check("the suite wrote nothing into the repo's own cache/cache_emb "
      "(AD_DIFF_CACHE_DELTA is set before the first cached call, not after it)",
      not os.path.isdir(os.path.join(ROOT, "cache/cache_emb")))

shutil.rmtree(_TMP, ignore_errors=True)

print(f"\nOK {len(PASSED)} checks passed")
