"""HypotheSAEs' caption embeddings stored as binary float32 instead of base64 JSON, through a bytes path in the cache seam.
Run: python tests/test_emb_f32.py   (CPU, no server; LMDB in a temp dir, Valkey through a fake client)

What must hold:
  * the codec is lossless (bit-identical float32), carries fmt / dim, and refuses damaged values;
  * a 4096-d entry is ~25 % smaller than the base64 JSON form;
  * both backends store bytes as given and return them with raw=True; text values are unchanged; a binary value read through
    the TEXT API is a miss for that key -- no exception, and on Valkey no degraded client;
  * bulk_get(raw=True) works on the bulk path and on a cache without get_many / without the raw argument;
  * readers of the base64 form never see a binary value: the binary entries live under their own key
    (hypothesaes-embedding-f32), the base64 key of a freshly embedded text stays empty; base64 entries are still read.
"""
import base64
import json
import os
import sys
import tempfile
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "external", "HypotheSAEs"))
_TMP = tempfile.mkdtemp(prefix="adiff-emb-f32-")
for v in ("AD_DIFF_CACHE_ROOT", "AD_DIFF_CACHE_BACKEND"):
    os.environ.pop(v, None)
os.environ["AD_DIFF_CACHE_DELTA"] = os.path.join(_TMP, "delta")

import numpy as np  # noqa: E402

import serve.cache_backends as CB  # noqa: E402
import hypothesaes.adiff_proposer as AP  # noqa: E402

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


check("the adapter under test is this repository's", os.path.realpath(AP.__file__).startswith(os.path.realpath(REPO)))

# ---- 1. the codec ------------------------------------------------------------------------------------------------------
rng = np.random.default_rng(0)
v = rng.standard_normal(4096).astype(np.float32)
blob = AP.encode_f32_entry(v)
head = json.loads(blob[:blob.index(b"\n")])
check("codec: lossless (bit-identical float32), header exactly {fmt: f32, dim}", np.array_equal(AP.decode_f32_entry(blob), v)
      and AP.decode_f32_entry(blob).dtype == np.float32 and head == {"fmt": "f32", "dim": 4096})
check("codec: refuses a truncated body, an unknown fmt, a value without a header line",
      raises(lambda: AP.decode_f32_entry(blob[:-4]), ValueError) and raises(lambda: AP.decode_f32_entry(b'{"fmt":"f16","dim":1}\n\0\0\0\0'), ValueError)
      and raises(lambda: AP.decode_f32_entry(b"\0" * 64), ValueError))
old = json.dumps({"dim": 4096, "b64": base64.b64encode(v.tobytes()).decode("ascii")}).encode()
check(f"size: {len(blob)} B binary vs {len(old)} B base64 JSON for a 4096-d vector ({len(blob) / len(old):.1%}) -- ~25 % smaller",
      len(blob) < 0.77 * len(old) and len(blob) < 4 * 4096 + 300)

# ---- 2. LMDB: the bytes path ---------------------------------------------------------------------------------------------
c = CB.open_cache("emb", "cache/cache_emb")
check("the test runs on the LMDB overlay", isinstance(c, CB.LmdbOverlayCache))
CB.bulk_put_if_absent(c, [("bin", blob), ("txt", '{"a": 1}')])
check("LMDB: bytes stored as given and returned by raw reads (get, get_many, bulk_get raw)",
      c.get("bin", raw=True) == blob and c.get_many(["bin", "nope"], raw=True) == [blob, None] and CB.bulk_get(c, ["bin"], raw=True) == [blob])
check("LMDB: text values unchanged (str in, str out); raw reads give their UTF-8 bytes",
      c.get("txt") == '{"a": 1}' and c.get("txt", raw=True) == b'{"a": 1}')
check("LMDB: a binary value through the text API is a miss for that key, no exception",
      c.get("bin") is None and c.get_many(["bin", "txt"]) == [None, '{"a": 1}'])
c.put_if_absent("bin", b"other")
check("LMDB: first-write-wins holds for bytes", c.get("bin", raw=True) == blob)
check("bulk_get(raw=True) on LMDB: bytes and text as UTF-8, in order", CB.bulk_get(c, ["bin", "txt"], raw=True) == [blob, b'{"a": 1}'])


class _TextOnly:
    """A test double without the raw argument (as older doubles are)."""
    def __init__(self):
        self.d = {"k": "text"}

    def get(self, k):
        return self.d.get(k)


check("bulk_get(raw=True) on a cache without get_many / without raw: its text as UTF-8", CB.bulk_get(_TextOnly(), ["k", "x"], raw=True) == [b"text", None])
del c

# ---- 3. Valkey through a fake client -------------------------------------------------------------------------------------
class _Pipe:
    def __init__(self, store):
        self.store, self.ops = store, []

    def set(self, name, value, nx=False):
        self.ops.append((name, value, nx))

    def execute(self):
        out = []
        for name, value, nx in self.ops:
            if nx and name in self.store:
                out.append(None)
            else:
                self.store[name] = value
                out.append(True)
        return out


class _Client:
    def __init__(self):
        self.store = {}

    def get(self, name):
        return self.store.get(name)

    def mget(self, names):
        return [self.store.get(n) for n in names]

    def set(self, name, value, nx=False, ex=None):
        if nx and name in self.store:
            return None
        self.store[name] = value
        return True

    def pipeline(self, transaction=False):
        return _Pipe(self.store)


cl, marks = _Client(), []
ns = types.SimpleNamespace(role="emb", MGET_CHUNK=500, PIPELINE_CHUNK=500, _healthy_client=lambda: cl, _mark_degraded=lambda e: marks.append(e))
CB.ValkeyCache.put_many_if_absent(ns, [("bin", blob), ("txt", "hello")])
check("Valkey: bytes stored as given (SET NX), text as UTF-8", cl.store[f"emb:{CB.hash_key('bin')}"] == blob
      and cl.store[f"emb:{CB.hash_key('txt')}"] == b"hello")
check("Valkey: raw get / get_many return the bytes", CB.ValkeyCache.get(ns, "bin", raw=True) == blob
      and CB.ValkeyCache.get_many(ns, ["bin", "txt", "x"], raw=True) == [blob, b"hello", None])
check("Valkey: a binary value through the text API is a miss for that key and does NOT degrade the client",
      CB.ValkeyCache.get(ns, "bin") is None and CB.ValkeyCache.get_many(ns, ["bin", "txt"]) == [None, "hello"] and marks == [])

# ---- 4. the adapter: binary key, base64 fallback, base64 readers ----------------------------------------------------------------------
VEC = {f"caption {i}": rng.standard_normal(8).astype(np.float32) for i in range(4)}
emb_calls = []
AP.get_local_embeddings = lambda texts, **kw: (emb_calls.append(sorted(texts)), {t: VEC[t] for t in texts})[1]
fake = types.SimpleNamespace(args={}, _shared_cache_key=AP.HypotheSAEsProposer._shared_cache_key,
                             _shared_cache_key_f32=AP.HypotheSAEsProposer._shared_cache_key_f32)
fake._embedder_kwargs = types.MethodType(AP.HypotheSAEsProposer._embedder_kwargs, fake)
fake._embedder_variant = types.MethodType(AP.HypotheSAEsProposer._embedder_variant, fake)
c = CB.open_cache("emb", "cache/cache_emb")
c.put_if_absent(AP.HypotheSAEsProposer._shared_cache_key("m", "caption 0"),
                json.dumps({"dim": 8, "b64": base64.b64encode(VEC["caption 0"].tobytes()).decode()}))   # a base64 entry
del c
t2e = AP.HypotheSAEsProposer._embed_via_shared_cache(fake, ["caption 0", "caption 1", "caption 2"], "m")
c = CB.open_cache("emb", "cache/cache_emb")
k_new = lambda t: AP.HypotheSAEsProposer._shared_cache_key_f32("m", t)  # noqa: E731
k_old = lambda t: AP.HypotheSAEsProposer._shared_cache_key("m", t)  # noqa: E731
check("cold: the base64 entry is read through the fallback (not embedded), the others embedded once, all bit-identical",
      emb_calls == [["caption 1", "caption 2"]] and all(np.array_equal(t2e[t], VEC[t]) for t in t2e))
check("...the new entries are BINARY under the f32 key; their base64 key stays EMPTY (a base64 reader misses, never sees bytes)",
      all(AP.decode_f32_entry(c.get(k_new(t), raw=True)).tolist() == VEC[t].tolist() and c.get(k_old(t)) is None
          for t in ("caption 1", "caption 2")))
check("...and the base64 entry is neither rewritten nor duplicated", c.get(k_new("caption 0"), raw=True) is None
      and json.loads(c.get(k_old("caption 0")))["dim"] == 8)
del c
emb_calls.clear()
t2e2 = AP.HypotheSAEsProposer._embed_via_shared_cache(fake, ["caption 0", "caption 1", "caption 2"], "m")
check("warm: no embedding call, the same vectors bit for bit", emb_calls == [] and all(np.array_equal(t2e2[t], t2e[t]) for t in t2e))

print(f"\n{len(PASSED)} checks passed.")
