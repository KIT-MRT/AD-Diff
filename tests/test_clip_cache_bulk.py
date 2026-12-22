"""CPU-only tests for the SigLIP 2 (CLIP) cache's bulk lookup, float32 value encoding, in-flight claims, endpoint routing
and in-process LRU (serve/utils_clip.py).

Run: python tests/test_clip_cache_bulk.py   (plain asserts, no server)

Pinned: get_vllm_embeddings looks every unique input up in ONE bulk read, requests only the misses, keeps input
order, writes new entries as float32 bytes (JSON list only for values that are not float32-exact), reads entries of
both forms, still detects a replaced image, and both backends' get_many keep order and chunking.
"""
import base64
import json
import os
import sys
import tempfile
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

_SCRATCH = tempfile.mkdtemp(prefix="adiff-clip-bulk-")
os.environ["AD_DIFF_CACHE_ROOT"] = _SCRATCH
os.makedirs(os.path.join(_SCRATCH, "base"), exist_ok=True)

import lmdb  # noqa: E402
import numpy as np  # noqa: E402

import serve.utils_clip as C  # noqa: E402
from serve.cache_backends import LmdbOverlayCache, ValkeyCache, hash_key  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


# ---- fake pooling server: a float32-exact vector per input --------------------------------------------------------
POSTS = []
D = 16


def vec(inp):
    rng = np.random.default_rng(abs(hash(inp)) % (2**31))
    return rng.random(D).astype(np.float32).astype(np.float64).tolist()     # float32-exact python floats


class _Answer:
    def __init__(self, emb):
        self.data = [types.SimpleNamespace(embedding=emb)]


class _Client:
    override = {}

    def post(self, path, cast_to=None, body=None):
        content = body["messages"][0]["content"][0]
        inp = content["text"] if content["type"] == "text" else content["image_url"]["url"][len("file://"):]
        POSTS.append(inp)
        return _Answer(self.override.get(inp, vec(inp)))


C.get_openai_client = lambda key, base_url: _Client()
C.get_server_version = lambda host, port: "0.11.0"
C.get_server_fingerprint = lambda *a, **k: "fp"
cache = C._cache_for_role("clip")
C._lru.set_budget_mb(0)     # sections 1-12 pin the BACKEND path (bulk reads, requests); section 13 turns the in-process LRU on


def key_for(inp, modality="text", model="m"):
    content = {"type": "text", "text": inp} if modality == "text" else {"type": "image_url", "image_url": {"url": f"file://{C._resolve(inp)}"}}
    return json.dumps({"model": model, "encoding_format": "float", "messages": [{"role": "user", "content": [content]}], "mm_processor_kwargs": {}}, sort_keys=True)


def embed(inputs, modality="text", max_workers=3):
    return C.get_vllm_embeddings(inputs, "m", modality, "localhost", "8001", cache_role="clip", max_workers=max_workers)


# ---- 1. misses are written as float32, read back exactly, served without a request afterwards ------------------------
out = embed(["t0", "t1", "t2"])
check("three misses: three requests, rows in input order", POSTS == ["t0", "t1", "t2"] and out.shape == (3, D) and np.array_equal(out[1], vec("t1")))
raw = json.loads(cache.get(key_for("t1")))
check("a new entry stores float32 bytes and the dim, not a JSON float list",
      "embedding_f32" in raw and raw["dim"] == D and "embedding" not in raw and raw["vllm_version"] == "0.11.0" and raw["server_fingerprint"] == "fp")
check("...which decodes to exactly the floats the server returned", np.array_equal(np.frombuffer(base64.b64decode(raw["embedding_f32"]), dtype=np.float32).astype(np.float64), vec("t1")))
POSTS.clear()
again = embed(["t2", "t0"])
check("hits: no request, same values, input order", POSTS == [] and np.array_equal(again[0], vec("t2")) and np.array_equal(again[1], vec("t0")))

# ---- 2. an entry in the older JSON-float-list form is read back as it is ---------------------------------------------
old_vec = [0.1, 0.2, 0.3] + [0.0] * (D - 3)
cache.put_if_absent(key_for("old"), json.dumps({"embedding": old_vec, "vllm_version": "0.11.0", "server_fingerprint": "fp"}))
POSTS.clear()
o = embed(["old"])
check("old-format entry: no request, exact values", POSTS == [] and o.tolist() == [old_vec])

# ---- 3. a mixed call: one bulk read, only the miss requested, duplicates once, order kept ----------------------------------
calls = []
orig_get_many = cache.get_many
cache.get_many = lambda keys: (calls.append(len(keys)), orig_get_many(keys))[1]
POSTS.clear()
m = embed(["old", "new1", "t0", "new1", "t2"])
cache.get_many = orig_get_many
check("mixed call: ONE bulk read over the 4 unique inputs, one request for the miss", calls == [4] and POSTS == ["new1"])
check("...rows in input order, the duplicate twice", m.shape == (5, D) and m.tolist()[0] == old_vec and np.array_equal(m[1], vec("new1")) and np.array_equal(m[3], vec("new1")) and np.array_equal(m[4], vec("t2")))

# ---- 4. values that are not float32-exact fall back to the JSON list (lossless) --------------------------------------------
_Client.override["odd"] = [0.1, 0.2] + [0.0] * (D - 2)
POSTS.clear()
odd = embed(["odd"])
raw_odd = json.loads(cache.get(key_for("odd")))
check("non-float32-exact values are stored as the JSON list and returned exactly", "embedding" in raw_odd and "embedding_f32" not in raw_odd and odd.tolist() == [[0.1, 0.2] + [0.0] * (D - 2)])

# ---- 5. images: stats taken once per input; a replaced image is still detected and re-embedded ------------------------------
imgdir = tempfile.mkdtemp(prefix="imgs-", dir=_SCRATCH)
p1, p2 = os.path.join(imgdir, "a.jpg"), os.path.join(imgdir, "b.jpg")
open(p1, "wb").write(b"x" * 100); open(p2, "wb").write(b"y" * 100)
POSTS.clear()
im = embed([p1, p2], modality="image")
raw_img = json.loads(cache.get(key_for(p1, "image")))
check("images: two misses requested, entries carry image_stats and the f32 vector",
      sorted(POSTS) == sorted([C._resolve(p1), C._resolve(p2)]) and "image_stats" in raw_img and list(raw_img["image_stats"]) == [p1] and "embedding_f32" in raw_img)
POSTS.clear()
embed([p1, p2], modality="image")
check("images unchanged: no request", POSTS == [])
open(p2, "ab").write(b"zz")        # replaced in place: size changes
POSTS.clear()
im2 = embed([p1, p2], modality="image")
check("a replaced image is detected on the bulk path: only it is re-embedded, the other stays a hit",
      POSTS == [C._resolve(p2)] and np.array_equal(im2[0], im[0]))
check("...and its entry now records the new stats", json.loads(cache.get(key_for(p2, "image")))["image_stats"][p2][1] == 102)

# ---- 6. a corrupt entry is dropped and re-embedded ----------------------------------------------------------------------
cache.put_if_absent(key_for("corrupt"), "{not json")
POSTS.clear()
embed(["corrupt"])
check("corrupt entry: deleted, re-requested, rewritten", POSTS == ["corrupt"] and "embedding_f32" in json.loads(cache.get(key_for("corrupt"))))

# ---- 7. LmdbOverlayCache.get_many: delta first, then base, order kept, None for misses -------------------------------------
base_dir = os.path.join(_SCRATCH, "lmdb-base"); delta_dir = os.path.join(_SCRATCH, "lmdb-delta")
os.makedirs(base_dir)
env = lmdb.open(base_dir, map_size=int(1e8))
with env.begin(write=True) as txn:
    txn.put(hash_key("A").encode(), b"a-base"); txn.put(hash_key("B").encode(), b"b-base")
env.close()
lc = LmdbOverlayCache("t", delta_dir, base_dir)
lc.put_if_absent("B", "b-delta"); lc.put_if_absent("C", "c-delta")
check("LMDB get_many: delta shadows base, base fills the rest, misses are None, order kept",
      lc.get_many(["C", "A", "zz", "B"]) == ["c-delta", "a-base", None, "b-delta"])
check("LMDB get_many agrees with get", [lc.get(k) for k in ("C", "A", "zz", "B")] == lc.get_many(["C", "A", "zz", "B"]))

# ---- 8. ValkeyCache.get_many: MGET in chunks of 500, namespaced keys, degraded -> all None -----------------------------------
mgets = []


class _FakeValkey:
    def mget(self, names):
        mgets.append(len(names))
        return [name.encode() if not name.endswith(hash_key("miss")) else None for name in names]


marks = []
ns = types.SimpleNamespace(role="clip", MGET_CHUNK=ValkeyCache.MGET_CHUNK, _healthy_client=lambda: _FakeValkey(), _mark_degraded=lambda e: marks.append(e))
keys = [f"k{i}" for i in range(1200)] + ["miss"]
vals = ValkeyCache.get_many(ns, keys)
check("Valkey get_many: 1201 keys go out as MGET chunks of 500/500/201, namespaced role:sha256, misses None, order kept",
      mgets == [500, 500, 201] and vals[0] == f"clip:{hash_key('k0')}" and vals[1199] == f"clip:{hash_key('k1199')}" and vals[-1] is None)
ns_degraded = types.SimpleNamespace(role="clip", MGET_CHUNK=500, _healthy_client=lambda: None, _mark_degraded=lambda e: marks.append(e))
check("Valkey get_many while degraded: all misses, no exception", ValkeyCache.get_many(ns_degraded, ["a", "b"]) == [None, None])


class _Failing:
    def mget(self, names):
        raise ConnectionError("stub")


ns_fail = types.SimpleNamespace(role="clip", MGET_CHUNK=500, _healthy_client=lambda: _Failing(), _mark_degraded=lambda e: marks.append(e))
check("Valkey get_many on a failing client: marks degraded and returns misses", ValkeyCache.get_many(ns_fail, ["a"]) == [None] and len(marks) == 1)

# ---- 9. a server-side failure is retried on another replica, bounded; a non-finite vector fails the config -----------------
import logging  # noqa: E402

import httpx  # noqa: E402
import openai  # noqa: E402

LOGS = []


class _Capture(logging.Handler):
    def emit(self, record):
        LOGS.append(record.getMessage())


logging.getLogger().addHandler(_Capture())


def _server_error():
    return openai.InternalServerError("Internal Server Error", response=httpx.Response(500, request=httpx.Request("POST", "http://x/v1/embeddings")), body=None)


class _Flaky(_Client):
    fails = {}

    def post(self, path, cast_to=None, body=None):
        content = body["messages"][0]["content"][0]
        inp = content["text"]
        if self.fails.get(inp, 0) > 0:
            self.fails[inp] -= 1
            POSTS.append(inp + "!500")
            raise _server_error()
        return super().post(path, cast_to, body)


C.get_openai_client = lambda key, base_url: _Flaky()
_Flaky.fails = {"flaky": 2}
POSTS.clear(); LOGS.clear()
out = C.get_vllm_embeddings(["flaky", "fine"], "m", "text", "localhost,otherhost", "8001", cache_role=None, max_workers=1)
check("a 500 is retried on another replica and succeeds within 3 attempts; the other input is unaffected",
      POSTS.count("flaky!500") == 2 and POSTS.count("flaky") == 1 and POSTS.count("fine") == 1 and out.shape == (2, D))
check("...each retry is logged with the input and the replica it moves to",
      sum(1 for m in LOGS if "CLIP server error" in m and "'flaky'" in m and "retrying on" in m) == 2)
_Flaky.fails = {"dead": 5}
try:
    C.get_vllm_embeddings(["dead"], "m", "text", "localhost", "8001", cache_role=None, max_workers=1)
    check("a persistent 5xx fails after 3 attempts, naming the input", False)
except RuntimeError as e:
    check("a persistent 5xx fails after 3 attempts, naming the input", "after 3 attempt(s)" in str(e) and "'dead'" in str(e))


class _NaN(_Client):
    def post(self, path, cast_to=None, body=None):
        return _Answer([float("nan"), 1.0])


C.get_openai_client = lambda key, base_url: _NaN()
try:
    C.get_vllm_embeddings(["nanvec"], "m", "text", "localhost", "8001", cache_role=None, max_workers=1)
    check("a non-finite vector from the server fails the config", False)
except RuntimeError as e:
    check("a non-finite vector from the server fails the config", "non-finite" in str(e) and "'nanvec'" in str(e))

# ---- 10. a miss is claimed once across workers; others wait for the value; a stale marker is outwaited ----------------
import threading  # noqa: E402
import time  # noqa: E402


class _Slow(_Client):
    delay = 0.4

    def post(self, path, cast_to=None, body=None):
        time.sleep(self.delay)
        return super().post(path, cast_to, body)


C.get_openai_client = lambda key, base_url: _Slow()
POSTS.clear()
results = {}


def worker(name):
    results[name] = C.get_vllm_embeddings(["shared", f"own-{name}"], "m", "text", "localhost", "8001", cache_role="clip", max_workers=2)


ts = [threading.Thread(target=worker, args=(n,)) for n in ("A", "B", "C")]
for t in ts:
    t.start(); time.sleep(0.05)      # A claims "shared" first; B and C find the marker and wait
for t in ts:
    t.join()
check("three concurrent callers of one new input: ONE request for it, every caller gets the vector",
      POSTS.count("shared") == 1 and all(np.array_equal(results[n][0], vec("shared")) for n in "ABC") and sorted(p for p in POSTS if p.startswith("own-")) == ["own-A", "own-B", "own-C"])
raw_shared = json.loads(cache.get(key_for("shared")))
check("...and the marker was replaced by the value", "embedding_f32" in raw_shared and C.PENDING_KEY not in raw_shared)
check("a pending marker reads as a miss without being deleted",
      C._validate_entry("x", C._pending_marker(), key_for("x"), "text", "0.11.0", "fp", cache) is None)
# a stale marker (its claimant died): outwaited, then embedded here and replaced
cache.put(key_for("stale"), C._pending_marker())
C.CLAIM_WAIT_S = 0.3
POSTS.clear()
t0 = time.time()
out = C.get_vllm_embeddings(["stale"], "m", "text", "localhost", "8001", cache_role="clip", max_workers=1)
check("a stale marker is outwaited (CLAIM_WAIT_S), the input embedded here and the marker replaced",
      POSTS == ["stale"] and 0.3 <= time.time() - t0 < 3 and "embedding_f32" in json.loads(cache.get(key_for("stale"))) and np.array_equal(out[0], vec("stale")))
C.CLAIM_WAIT_S = 120.0
# the backends' claim / put
check("LMDB claim: first claimant wins, the second does not; put replaces the marker",
      lc.claim("newkey", "marker") is True and lc.claim("newkey", "marker2") is False and lc.get("newkey") == "marker"
      and (lc.put("newkey", "value") or lc.get("newkey") == "value"))
claims = []


class _NxValkey:
    def set(self, name, value, nx=False, ex=None):
        claims.append((name, nx, ex)); return True if len(claims) == 1 else None


ns_c = types.SimpleNamespace(role="clip", _healthy_client=lambda: _NxValkey(), _mark_degraded=lambda e: None)
check("Valkey claim: SET NX with expiry, namespaced; True then False; degraded claims (nobody can coordinate)",
      ValkeyCache.claim(ns_c, "k", "m", 300) is True and ValkeyCache.claim(ns_c, "k", "m", 300) is False
      and claims[0] == (f"clip:{hash_key('k')}", True, 300) and ValkeyCache.claim(ns_degraded, "k", "m", 300) is True)

# ---- 11. the key's canonical path is fast_realpath (identical to Path.resolve), and slow calls log a breakdown ------
import pathlib  # noqa: E402

linkdir = os.path.join(_SCRATCH, "linkdir"); os.symlink(imgdir, linkdir)
for pth in (p1, os.path.join(linkdir, "a.jpg"), os.path.relpath(p1), os.path.join(imgdir, "missing.jpg")):
    check(f"_resolve == Path.resolve for {os.path.basename(pth)} ({'via symlink' if 'linkdir' in pth else 'plain/relative/missing'})",
          C._resolve(pth) == str(pathlib.Path(pth).resolve()))
C.get_openai_client = lambda key, base_url: _Client()
C.CLIP_SLOW_CALL_S = 0.0
logging.getLogger().setLevel(logging.INFO)     # the breakdown is an INFO line (the worker runs at INFO via main's basicConfig)
LOGS.clear(); POSTS.clear()
C.get_vllm_embeddings(["t0", "brandnew", "t0"], "m", "text", "localhost", "8001", cache_role="clip", max_workers=2)
st = dict(C.LAST_CALL_STATS)
check("LAST_CALL_STATS: counts and timings of the call", st["n"] == 3 and st["unique"] == 2 and st["hits"] == 1 and st["misses"] == 1
      and st["claimed"] == 1 and st["requests"] == 1 and st["waited"] == 0 and st["lookup_s"] >= 0 and st["wall_s"] > 0 and st["request_total_s"] > 0)
check("a call over the threshold logs one breakdown line naming hits, misses, claims, requests and the server",
      sum(1 for m in LOGS if m.startswith("CLIP embeddings (text): 3 inputs (2 unique)") and "hits 1, misses 1 (claimed 1" in m and "1 requests" in m and "localhost:8001" in m) == 1)
C.CLIP_SLOW_CALL_S = 30.0
LOGS.clear()
C.get_vllm_embeddings(["t0"], "m", "text", "localhost", "8001", cache_role="clip", max_workers=2)
check("a fast call logs nothing", not any(m.startswith("CLIP embeddings") for m in LOGS))

# ---- 12. text requests go to the text replica(s), serial per worker; retries rotate over every replica, with backoff ---
BASES = []


class _Where(_Client):
    def __init__(self, base_url):
        self.base_url = base_url

    def post(self, path, cast_to=None, body=None):
        BASES.append(self.base_url)
        return super().post(path, cast_to, body)


C.get_openai_client = lambda key, base_url: _Where(base_url)
os.environ[C.TEXT_ENDPOINTS_ENV] = "texthost:9001"
os.environ[C.ALL_ENDPOINTS_ENV] = "localhost:8001,second:8001,third:8001"
BASES.clear()
C.get_vllm_embeddings(["tx1", "tx2", "tx3"], "m", "text", "localhost", "8001", cache_role=None, max_workers=4)
check("text requests go to the text replica and are serial per worker (max_workers capped to 1)",
      BASES == ["http://texthost:9001/v1"] * 3 and C.LAST_CALL_STATS["max_workers"] == 1)
os.environ[C.TEXT_INFLIGHT_ENV] = "3"
C.get_vllm_embeddings(["tx4"], "m", "text", "localhost", "8001", cache_role=None, max_workers=4)
check("AD_DIFF_CLIP_TEXT_INFLIGHT raises the per-worker text cap", C.LAST_CALL_STATS["max_workers"] == 3)
del os.environ[C.TEXT_INFLIGHT_ENV]
BASES.clear()
C.get_vllm_embeddings([p1], "m", "image", "localhost", "8001", cache_role=None, max_workers=2)
check("image requests still go to the worker's own replica", BASES == ["http://localhost:8001/v1"])
del os.environ[C.TEXT_ENDPOINTS_ENV]


class _FlakyWhere(_Where):
    fails = {"rot": 2}

    def post(self, path, cast_to=None, body=None):
        content = body["messages"][0]["content"][0]
        inp = content["text"] if content["type"] == "text" else os.path.basename(content["image_url"]["url"])
        if self.fails.get(inp, 0) > 0:
            self.fails[inp] -= 1
            BASES.append(self.base_url + "!500")
            raise _server_error()
        return super().post(path, cast_to, body)


C.get_openai_client = lambda key, base_url: _FlakyWhere(base_url)
C.RETRY_BACKOFF_S = (0.01, 0.01)
BASES.clear(); LOGS.clear()
C.get_vllm_embeddings(["rot"], "m", "image", "localhost", "8001", cache_role=None, max_workers=1)
check("a retry leaves the failing replica even though the worker's own spec names one host (AD_DIFF_CLIP_ENDPOINTS_ALL)",
      BASES[0] == "http://localhost:8001/v1!500" and len(BASES) == 3 and BASES[-1].startswith("http://") and "localhost" not in BASES[1] and "localhost" not in BASES[2])
C.RETRY_BACKOFF_S = (0.5, 2.0)
# a driver job (AD_DIFF_CLIP_ENDPOINTS_ALL set) without a text replica refuses text requests: texts batched with other
# workers' image requests come back wrong
TEXT_HINT = "--clip-text-endpoints"
C.get_openai_client = lambda key, base_url: _Where(base_url)
try:
    C.get_vllm_embeddings(["unsafe"], "m", "text", "localhost", "8001", cache_role=None, max_workers=1)
    check("a driver job without a text replica refuses a text request", False)
except RuntimeError as e:
    check("a driver job without a text replica refuses a text request", "without a text replica" in str(e) and TEXT_HINT in str(e))
BASES.clear()
C.get_vllm_embeddings([p1], "m", "image", "localhost", "8001", cache_role=None, max_workers=1)
check("...image requests are unaffected by the guard", BASES == ["http://localhost:8001/v1"])
os.environ[C.TEXT_UNSAFE_ENV] = "1"
BASES.clear()
C.get_vllm_embeddings(["unsafe-ok"], "m", "text", "localhost", "8001", cache_role=None, max_workers=1)
check("...AD_DIFF_CLIP_TEXT_UNSAFE=1 accepts it knowingly", BASES == ["http://localhost:8001/v1"])
del os.environ[C.TEXT_UNSAFE_ENV]
del os.environ[C.ALL_ENDPOINTS_ENV]
BASES.clear()
C.get_vllm_embeddings(["plain"], "m", "text", "localhost", "8001", cache_role=None, max_workers=1)
check("...outside a driver job (no AD_DIFF_CLIP_ENDPOINTS_ALL) texts go to the given host as before", BASES == ["http://localhost:8001/v1"])

# ---- 13. an in-process LRU of decoded vectors in front of the bulk read ------------------------------------------------
C._lru.clear(); C._lru.set_budget_mb(64)
calls = []
_orig_get_many = C._get_many
C._get_many = lambda cache_, keys: (calls.append(len(keys)), _orig_get_many(cache_, keys))[1]
POSTS.clear(); calls.clear()
a1 = embed(["l0", "l1", "l2"])
check("LRU: a first read goes to the backend (3 keys) and embeds the misses", calls == [3] and POSTS == ["l0", "l1", "l2"])
calls.clear(); POSTS.clear()
a2 = embed(["l0", "l1", "l2"])
check("LRU: the second read is a backend read too (a fresh embedding enters the LRU on its first validated read), no request, identical",
      calls == [3] and POSTS == [] and np.array_equal(a1, a2))
calls.clear()
a3 = embed(["l2", "l0", "l1", "l0"])
check("LRU: the third read is served from memory -- no backend read, identical float64 rows, duplicates once, order kept",
      calls == [] and np.array_equal(a3, a1[[2, 0, 1, 0]]) and C._lru.hits >= 3 and a3.dtype == np.float64)
imgdir2 = tempfile.mkdtemp(prefix="imgs2-", dir=_SCRATCH)
q1 = os.path.join(imgdir2, "q.jpg"); open(q1, "wb").write(b"q" * 100)
embed([q1], modality="image"); embed([q1], modality="image")          # miss + embed, then the read that fills the LRU
calls.clear(); POSTS.clear()
v_before = embed([q1], modality="image")
check("LRU image hit: no backend read, no request", calls == [] and POSTS == [])
open(q1, "ab").write(b"zz")                                          # replaced in place: size changes
_Client.override[C._resolve(q1)] = vec("q-replaced")
calls.clear(); POSTS.clear()
v_after = embed([q1], modality="image")
check("LRU: a replaced image is NOT served from memory -- backend read, re-embedded, the new vector",
      calls == [1] and POSTS == [C._resolve(q1)] and np.array_equal(v_after[0], vec("q-replaced")) and not np.array_equal(v_after[0], v_before[0]))
calls.clear(); POSTS.clear()
embed([q1], modality="image"); calls.clear()
v_again = embed([q1], modality="image")
check("LRU: ...and the replaced image's new vector is what the LRU serves afterwards", calls == [] and np.array_equal(v_again[0], vec("q-replaced")))
C._lru.set_budget_mb(0.0001)
embed(["l0", "l1", "l2"]); calls.clear()
embed(["l0", "l1", "l2"])
check("LRU: a budget too small for the vectors falls back to backend reads", calls == [3])
C._lru.set_budget_mb(0); C._lru.clear()
embed(["l0"]); calls.clear(); embed(["l0"])
check("LRU: budget 0 disables it (every read goes to the backend)", calls == [1])
C._lru.set_budget_mb(64)
C._get_many = _orig_get_many

print(f"\nAll {len(PASSED)} checks passed.")
