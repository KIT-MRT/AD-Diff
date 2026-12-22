"""Bulk cache I/O of the three per-key cache paths -- the per-image embeddings (emb_img, components/embedding_cache.py),
ProtoSim's activations (proto_act) and HypotheSAEs' caption embeddings (emb): they read in bulk (get_many: one MGET per 500
keys on Valkey, one transaction on LMDB), stat on a thread pool, and write their misses in bulk (put_many_if_absent: one
SET NX pipeline per 500, one write transaction on LMDB). Semantics per entry are unchanged: first-write-wins, stale images
detected, damaged entries dropped.
Run: python tests/test_cache_bulk_io.py   (CPU only, no server, throwaway LMDBs)
"""
import collections
import os
import sys
import tempfile
import time
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from tests.optional_protosim import AVAILABLE as PROTOSIM_AVAILABLE, skipped as protosim_skipped  # noqa: E402
# this repository's submodule, not an installed copy
sys.path.insert(0, os.path.join(REPO, "external", "HypotheSAEs"))
os.environ.pop("AD_DIFF_CACHE_ROOT", None)
os.environ.pop("AD_DIFF_CACHE_BACKEND", None)
_TMP = tempfile.mkdtemp(prefix="bulk_io_test_")
os.environ["AD_DIFF_CACHE_DELTA"] = os.path.join(_TMP, "delta")   # before the first cache open

import numpy as np  # noqa: E402

from serve.cache_backends import LmdbOverlayCache, ValkeyCache, bulk_get, bulk_put_if_absent, hash_key  # noqa: E402
from serve.utils_general import get_image_stats, get_image_stats_parallel  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


# ---- 1. LMDB put_many_if_absent: one transaction, first-write-wins per key ------------------------------------------------------
lc = LmdbOverlayCache("t", os.path.join(_TMP, "lmdb_t"))
check("LMDB put_many_if_absent stores new keys and reports the count", lc.put_many_if_absent([("a", "1"), ("b", "2")]) == 2)
check("...an existing key is left as it is (first-write-wins), only the new one counts", lc.put_many_if_absent([("a", "X"), ("c", "3")]) == 1)
check("...and get_many sees the result in order", lc.get_many(["a", "b", "c", "zz"]) == ["1", "2", "3", None])
check("...an empty batch is a no-op", lc.put_many_if_absent([]) == 0)


# ---- 2. Valkey put_many_if_absent: SET NX pipelines of 500, namespaced, degraded and failing paths ---------------------------------
class _Pipe:
    def __init__(self, store, fail=False):
        self.store, self.ops, self.fail = store, [], fail

    def set(self, name, value, nx=False):
        self.ops.append((name, value, nx))

    def execute(self):
        if self.fail:
            raise ConnectionError("pipe broke")
        out = []
        for name, value, nx in self.ops:
            if nx and name in self.store:
                out.append(None)                 # redis answers None when NX is not satisfied
            else:
                self.store[name] = value
                out.append(True)
        return out


class _FakeValkey:
    def __init__(self, store, fail=False):
        self.store, self.pipes, self.fail = store, [], fail

    def pipeline(self, transaction=False):
        p = _Pipe(self.store, self.fail)
        self.pipes.append(p)
        return p


store, marks = {}, []
fv = _FakeValkey(store)
ns = types.SimpleNamespace(role="emb", PIPELINE_CHUNK=ValkeyCache.PIPELINE_CHUNK, _healthy_client=lambda: fv, _mark_degraded=lambda e: marks.append(e))
items = [(f"k{i}", f"v{i}") for i in range(1201)]
n = ValkeyCache.put_many_if_absent(ns, items)
check("Valkey put_many_if_absent: 1201 items go out as pipelines of 500/500/201, SET NX under role:sha256, all stored",
      n == 1201 and [len(p.ops) for p in fv.pipes] == [500, 500, 201] and all(nx for p in fv.pipes for _, _, nx in p.ops)
      and store[f"emb:{hash_key('k7')}"] == b"v7" and len(store) == 1201)
n2 = ValkeyCache.put_many_if_absent(ns, [("k7", "NEW"), ("fresh", "f")])
check("...an existing key is not overwritten and not counted", n2 == 1 and store[f"emb:{hash_key('k7')}"] == b"v7" and f"emb:{hash_key('fresh')}" in store)
ns_degraded = types.SimpleNamespace(role="emb", PIPELINE_CHUNK=500, _healthy_client=lambda: None, _mark_degraded=lambda e: marks.append(e))
check("...degraded: nothing written, no exception, 0", ValkeyCache.put_many_if_absent(ns_degraded, items[:3]) == 0)
ns_fail = types.SimpleNamespace(role="emb", PIPELINE_CHUNK=500, _healthy_client=lambda: _FakeValkey({}, fail=True), _mark_degraded=lambda e: marks.append(e))
check("...a failing pipeline marks degraded and returns what landed before it (0)", ValkeyCache.put_many_if_absent(ns_fail, items[:3]) == 0 and len(marks) == 1)


# ---- 3. the helpers fall back for a cache without the bulk methods ----------------------------------------------------------------
class _Plain:
    def __init__(self):
        self.d, self.gets, self.puts = {}, 0, 0

    def get(self, k):
        self.gets += 1
        return self.d.get(k)

    def put_if_absent(self, k, v):
        self.puts += 1
        self.d.setdefault(k, v)


pl = _Plain()
check("bulk_put_if_absent on a cache without put_many: one put_if_absent per item, returns len",
      bulk_put_if_absent(pl, [("a", "1"), ("b", "2")]) == 2 and pl.puts == 2 and pl.d == {"a": "1", "b": "2"})
check("bulk_get on a cache without get_many: one get per key, order kept", bulk_get(pl, ["b", "zz", "a"]) == ["2", None, "1"] and pl.gets == 3)
check("bulk_get / bulk_put_if_absent on LMDB use the bulk methods",
      bulk_put_if_absent(lc, [("d", "4")]) == 1 and bulk_get(lc, ["d", "a"]) == ["4", "1"])




class _Both(_Plain):
    """A cache with the bulk methods AND counters on the per-key ones: shows which path the helpers took."""

    def __init__(self):
        super().__init__()
        self.many = 0

    def get_many(self, keys):
        self.many += 1
        return [self.d.get(k) for k in keys]

    def put_many_if_absent(self, items):
        self.many += 1
        n = 0
        for k, v in items:
            if k not in self.d:
                self.d[k] = v
                n += 1
        return n


bb = _Both()
check("the helpers prefer the bulk methods when a cache has them: one bulk call each, no per-key call",
      bulk_put_if_absent(bb, [("a", "1"), ("b", "2")]) == 2 and bulk_get(bb, ["a", "b"]) == ["1", "2"]
      and bb.many == 2 and bb.puts == 0 and bb.gets == 0)

# ---- 4. parallel stats equal sequential stats ---------------------------------------------------------------------------------------
IMG = os.path.join(_TMP, "img")
os.makedirs(IMG)
paths = []
for i in range(70):
    p = os.path.join(IMG, f"im{i:03d}.jpg")
    with open(p, "wb") as f:
        f.write(b"x" * (i + 1))
    paths.append(p)
check("get_image_stats_parallel == get_image_stats on 70 paths (pooled) and on 10 (sequential branch)",
      get_image_stats_parallel(paths) == get_image_stats(paths) and get_image_stats_parallel(paths[:10]) == get_image_stats(paths[:10]))


# ---- 5. a counting proxy over a real LMDB: what each call site does on the backend -----------------------------------------------
class Counting:
    def __init__(self, inner):
        self.inner, self.n = inner, collections.Counter()

    def get(self, k):
        self.n["get"] += 1
        return self.inner.get(k)

    def get_many(self, keys):
        keys = list(keys)
        self.n["get_many"] += 1
        self.n["get_many_keys"] += len(keys)
        return self.inner.get_many(keys)

    def put_if_absent(self, k, v):
        self.n["put"] += 1
        return self.inner.put_if_absent(k, v)

    def put_many_if_absent(self, items):
        items = list(items)
        self.n["put_many"] += 1
        self.n["put_many_items"] += len(items)
        return self.inner.put_many_if_absent(items)

    def delete(self, k):
        self.n["delete"] += 1
        return self.inner.delete(k)

    def claim(self, *a):
        return self.inner.claim(*a)


# 5a. per-image embeddings
import components.embedding_cache as KC  # noqa: E402

KC._cache_singleton = Counting(LmdbOverlayCache("emb_img", os.path.join(_TMP, "emb_img")))
kc = KC._cache_singleton


def vec(p, d=8):
    return (np.frombuffer(hash_key(p)[:32].encode(), dtype=np.uint8)[:d].astype(np.float32) / 255.0)


class Emb:
    name, cache_id, dim = "fake", {"method": "fake", "model": "fake/emb"}, 8
    calls = 0

    def embed_batches(self, ps):
        Emb.calls += 1
        for s in range(0, len(ps), 32):
            sl = slice(s, min(s + 32, len(ps)))
            yield sl, np.stack([vec(p) for p in ps[sl]])


ec = KC.EmbeddingCache(enabled=True)
r1 = ec.get_or_compute(paths, Emb())
check("per-image embeddings cold: ONE bulk read of 70 keys, no single get, 3 bulk writes (32+32+6 rows), no single put",
      r1.n_computed == 70 and kc.n["get_many"] == 1 and kc.n["get_many_keys"] == 70 and kc.n["get"] == 0
      and kc.n["put_many"] == 3 and kc.n["put_many_items"] == 70 and kc.n["put"] == 0)
r2 = ec.get_or_compute(paths, Emb())
check("per-image embeddings warm: 70 hits from one bulk read, nothing written, vectors identical",
      r2.n_cache_hits == 70 and kc.n["get_many"] == 2 and kc.n["put_many"] == 3 and np.array_equal(r1.vectors, r2.vectors))
time.sleep(1.1)
with open(paths[5], "wb") as f:
    f.write(b"y" * 500)                  # replaced in place: another size and second
r3 = ec.get_or_compute(paths, Emb())
check("per-image embeddings stale: the replaced image is detected through the pooled stats, deleted and re-embedded in one bulk write of 1",
      r3.n_stale_recomputed == 1 and r3.n_computed == 1 and r3.n_cache_hits == 69 and kc.n["delete"] == 1
      and kc.n["put_many"] == 4 and kc.n["put_many_items"] == 71)
r4 = ec.get_or_compute([paths[3], paths[0], paths[3]], Emb())
check("per-image embeddings duplicates: 2 unique keys read once, rows repeated", r4.n_cache_hits == 2 and r4.vectors.shape == (3, 8) and np.array_equal(r4.vectors[0], r4.vectors[2]))

# 5b. ProtoSim activations
if PROTOSIM_AVAILABLE:
    import external.ProtoSim.addiff_activation_cache as C  # noqa: E402

    C._cache_singleton = Counting(LmdbOverlayCache("proto_act", os.path.join(_TMP, "proto_act")))
    pc = C._cache_singleton
    T, K = 6, 16
    ncomp = {"n": 0, "paths": 0}


    def compute(ps):
        ncomp["n"] += 1
        ncomp["paths"] += len(ps)
        a = np.stack([(np.frombuffer(hash_key(p)[:T].encode(), dtype=np.uint8) % K).astype(np.int32) for p in ps])
        return a, np.array([1.0 + i for i in range(len(ps))], dtype=np.float64)


    ac = C.ActivationCache(enabled=True)
    a1, s1 = ac.get_or_compute(paths, "bank-x", compute)
    check("ProtoSim cold: ONE bulk read of 70 keys, no single get, ONE bulk write of 70, no single put, one forward pass",
          ac.misses == 70 and pc.n["get_many"] == 1 and pc.n["get_many_keys"] == 70 and pc.n["get"] == 0
          and pc.n["put_many"] == 1 and pc.n["put_many_items"] == 70 and pc.n["put"] == 0 and ncomp["n"] == 1)
    ac2 = C.ActivationCache(enabled=True)
    a2, s2 = ac2.get_or_compute(paths, "bank-x", compute)
    check("ProtoSim warm: 70 hits from one bulk read, no forward pass, bit-identical",
          ac2.hits == 70 and pc.n["get_many"] == 2 and ncomp["n"] == 1 and np.array_equal(a1, a2) and np.array_equal(s1, s2))
    time.sleep(1.1)
    with open(paths[9], "wb") as f:
        f.write(b"z" * 700)
    ac3 = C.ActivationCache(enabled=True)
    ac3.get_or_compute(paths, "bank-x", compute)
    check("ProtoSim stale: the replaced image is recomputed alone and rewritten in one bulk write",
          ac3.stale == 1 and ac3.misses == 1 and ncomp["paths"] == 71 and pc.n["put_many"] == 2 and pc.n["put_many_items"] == 71)
else:
    protosim_skipped("ProtoSim activations (proto_act)")

# 5c. HypotheSAEs caption embeddings
import serve.cache_backends as CB  # noqa: E402
import hypothesaes.adiff_proposer as AP  # noqa: E402

calls = collections.Counter()
_bg, _bp = CB.bulk_get, CB.bulk_put_if_absent


def counting_bulk_get(cache, keys, raw=False):
    keys = list(keys)
    calls["bulk_get"] += 1
    calls["bulk_get_keys"] += len(keys)
    calls["bulk_get_raw"] += bool(raw)
    return _bg(cache, keys, raw=raw)


def counting_bulk_put(cache, items):
    items = list(items)
    calls["bulk_put"] += 1
    calls["bulk_put_items"] += len(items)
    return _bp(cache, items)


CB.bulk_get, CB.bulk_put_if_absent = counting_bulk_get, counting_bulk_put
VEC = {}
nembed = {"n": 0, "texts": 0}


def fake_local_embeddings(texts, model, batch_size, cache_name, show_progress, model_kwargs, processor_kwargs, max_tokens_per_batch=None):
    nembed["n"] += 1
    nembed["texts"] += len(texts)
    out = {}
    for t in texts:
        VEC.setdefault(t, np.frombuffer(hash_key(t)[:6].encode(), dtype=np.uint8).astype(np.float32))
        out[t] = VEC[t]
    return out


AP.get_local_embeddings = fake_local_embeddings


class _Stub(AP.HypotheSAEsProposer):
    def __init__(self, args):
        self.args = args


stub = _Stub({"embedder_model": "fake/model"})
caps = [f"caption number {i}" for i in range(90)]
m1 = stub._embed_via_shared_cache(caps, "fake/model")          # -> {text: vector}; _embed stacks it in text order
# a cold run reads the binary keys (raw) and then the older base64 keys of the rest -- two bulk reads -- and writes binary
check("HypotheSAEs cold: TWO bulk reads of 90 caption keys (the binary keys raw, then the older base64 keys), one embedding "
      "call, ONE bulk write of 90",
      len(m1) == 90 and calls["bulk_get"] == 2 and calls["bulk_get_keys"] == 180 and calls["bulk_get_raw"] == 1
      and nembed["n"] == 1 and nembed["texts"] == 90 and calls["bulk_put"] == 1 and calls["bulk_put_items"] == 90)
m2 = stub._embed_via_shared_cache(caps + ["caption number 3"], "fake/model")
check("HypotheSAEs warm: every caption from ONE bulk read of the 90 UNIQUE binary keys (no fallback read), no embedding call, "
      "no write, same rows",
      calls["bulk_get"] == 3 and calls["bulk_get_keys"] == 270 and calls["bulk_get_raw"] == 2 and nembed["n"] == 1
      and calls["bulk_put"] == 1 and len(m2) == 90 and all(np.array_equal(m1[t], m2[t]) for t in caps))
m3 = stub._embed_via_shared_cache(caps[:5] + ["a new one", "another new one"], "fake/model")
check("HypotheSAEs partial: 5 hits + 2 misses -> the fallback read of the 2, one embedding call for the 2, one bulk write of 2",
      calls["bulk_get"] == 5 and calls["bulk_get_keys"] == 279 and nembed["n"] == 2 and nembed["texts"] == 92
      and calls["bulk_put"] == 2 and calls["bulk_put_items"] == 92 and len(m3) == 7)
CB.bulk_get, CB.bulk_put_if_absent = _bg, _bp

print(f"{len(PASSED)} checks passed")
