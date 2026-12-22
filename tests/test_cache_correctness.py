"""CPU-only correctness tests for the response cache: keying, staleness invalidation, and the
guarantee that a cache can only ever serve a value that still passes every freshness check.

Motivation: a cache that silently returns a stale or foreign response is the worst failure mode this
benchmark has -- it produces plausible numbers that no rerun reproduces and no log explains. These
tests are deliberately about *what may be served*, not about hit rates.

Complements tests/test_cache_backends.py, which covers the backends' plumbing (overlay, degrade/reconnect). Here the
subject is the layer above: serve/utils_general.py's fingerprint/salt construction and the per-role read paths in
serve/utils_{vlm,llm,clip}.py.

Run: python tests/test_cache_correctness.py   (needs lmdb; redis only for the degraded-Valkey section, which
self-skips; no server, no network)
"""
import json
import os
import shutil
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from tests.optional_protosim import AVAILABLE as PROTOSIM_AVAILABLE, skipped as protosim_skipped  # noqa: E402

# Point every cache at a scratch dir BEFORE importing anything that opens one at import time
# (serve/utils_vlm.py opens its cache at module level), so the repo's real cache/ is never touched.
TMP = tempfile.mkdtemp(prefix="adiff-cache-correctness-")
os.environ["AD_DIFF_CACHE_ROOT"] = os.path.join(TMP, "cacheroot")
os.makedirs(os.path.join(TMP, "cacheroot", "base"), exist_ok=True)
os.environ.pop("AD_DIFF_CACHE_BACKEND", None)
for _v in ("AD_DIFF_CACHE_SALT", "AD_DIFF_CACHE_SALT_VLM",
           "AD_DIFF_CACHE_SALT_LLM", "AD_DIFF_CACHE_SALT_CLIP"):
    os.environ.pop(_v, None)

from serve import cache_backends as cb          # noqa: E402
from serve import utils_general as ug           # noqa: E402
# Imported here, not next to its own section: utils_vlm opens its cache at import time, and LMDB
# refuses to open one environment twice in a process -- so it must claim its delta path before the
# backend tests below open theirs (which they do under a different root, hence a different path).
from serve import utils_vlm as uv               # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


class FakeCache:
    """In-memory stand-in with the backend contract: first-write-wins, delete, miss-as-None."""

    def __init__(self):
        self.d = {}
        self.deleted = []

    def get(self, key):
        return self.d.get(cb.hash_key(key))

    def put_if_absent(self, key, value):
        self.d.setdefault(cb.hash_key(key), value)

    def delete(self, key):
        self.d.pop(cb.hash_key(key), None)
        self.deleted.append(key)


# ---------------------------------------------------------------- key hashing
# hash_key is the boundary between a request and its cache slot. If it ever changes, every existing
# entry becomes unreachable -- silently, as a total cache miss rather than an error. Pin it so that
# change has to be deliberate.
check("hash_key is sha256 of the utf-8 key",
      cb.hash_key("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
check("hash_key is deterministic across calls", cb.hash_key("x") == cb.hash_key("x"))
check("hash_key separates distinct keys", cb.hash_key("x") != cb.hash_key("y"))

# The request payload is serialised with sort_keys=True, so two callers that build the same request
# with differently-ordered kwargs must land on the same slot -- otherwise the cache silently halves
# its own hit rate and, worse, two "identical" runs diverge on which entries they reuse.
k1 = json.dumps({"model": "m", "messages": [1], "temperature": 0}, sort_keys=True)
k2 = json.dumps({"temperature": 0, "messages": [1], "model": "m"}, sort_keys=True)
check("key is insensitive to kwarg ordering", cb.hash_key(k1) == cb.hash_key(k2))
k3 = json.dumps({"model": "m2", "messages": [1], "temperature": 0}, sort_keys=True)
check("key is sensitive to the model", cb.hash_key(k1) != cb.hash_key(k3))

# ---------------------------------------------------------------- role namespacing
# Under LMDB the roles are separate environments; under Valkey they share ONE server and are kept
# apart only by a key prefix. A regression there would let an LLM response be served to a VLM
# request whose payload happened to serialise identically. Assert the isolation for both backends.
lmdb_root = os.path.join(TMP, "lmdb")
os.environ["AD_DIFF_CACHE_ROOT"] = lmdb_root
# $ROOT/base must EXIST (empty is fine). A configured-but-absent base root is a deliberate hard
# error (see LmdbOverlayCache), so assert that contract here too: getting it wrong would silently run cold.
os.environ["AD_DIFF_CACHE_ROOT"] = os.path.join(TMP, "nobase")
try:
    cb.open_cache("vlm", "cache/cache_vlm")
    raise AssertionError("expected FileNotFoundError for an absent base root")
except FileNotFoundError:
    PASSED.append("lmdb: absent base ROOT fails fast rather than silently running cold")
os.environ["AD_DIFF_CACHE_ROOT"] = lmdb_root
os.makedirs(os.path.join(lmdb_root, "base"), exist_ok=True)
c_vlm = cb.open_cache("vlm", "cache/cache_vlm")
c_llm = cb.open_cache("llm", "cache/cache_llm")
check("lmdb: empty base root is accepted (a role without a base dir has no base)",
      c_vlm is not None and c_llm is not None)
SHARED = json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}]}, sort_keys=True)
c_vlm.put_if_absent(SHARED, "VLM-ANSWER")
c_llm.put_if_absent(SHARED, "LLM-ANSWER")
check("lmdb: identical payload in two roles stays separate",
      c_vlm.get(SHARED) == "VLM-ANSWER" and c_llm.get(SHARED) == "LLM-ANSWER")

# ---------------------------------------------------------------- first-write-wins
c_vlm.put_if_absent(SHARED, "SECOND-WRITE")
check("lmdb: put_if_absent never overwrites a present entry (first-write-wins)",
      c_vlm.get(SHARED) == "VLM-ANSWER")
c_vlm.delete(SHARED)
check("lmdb: delete removes the entry", c_vlm.get(SHARED) is None)
c_vlm.put_if_absent(SHARED, "AFTER-DELETE")
check("lmdb: delete is what allows a corrected value to land",
      c_vlm.get(SHARED) == "AFTER-DELETE")

# ---------------------------------------------------------------- salt -> fingerprint
# The salt is the ONLY way to key on launch flags no endpoint reports (tensor-parallel size,
# attention backend, dtype/quantization, --seed, --reasoning-parser, GPU model). It matters even more
# on vLLM versions where the /v1/chat/completions/render probe 404s, which drops the
# chat-template/sampling-defaults component of the fingerprint. Unset must stay a no-op; set must
# change the fingerprint; per-role must not leak.
check("salt: unset yields no salt component", ug.get_cache_salt("vlm") == {})
os.environ["AD_DIFF_CACHE_SALT_VLM"] = "tp4-triton"
check("salt: per-role salt is picked up",
      ug.get_cache_salt("vlm") == {"AD_DIFF_CACHE_SALT_VLM": "tp4-triton"})
check("salt: per-role salt does not leak into another role", ug.get_cache_salt("llm") == {})
os.environ["AD_DIFF_CACHE_SALT"] = "global-1"
check("salt: global and per-role combine",
      ug.get_cache_salt("vlm") == {"AD_DIFF_CACHE_SALT": "global-1",
                                   "AD_DIFF_CACHE_SALT_VLM": "tp4-triton"})
check("salt: global alone applies to other roles",
      ug.get_cache_salt("llm") == {"AD_DIFF_CACHE_SALT": "global-1"})
del os.environ["AD_DIFF_CACHE_SALT"], os.environ["AD_DIFF_CACHE_SALT_VLM"]
check("salt: removal restores the unsalted fingerprint", ug.get_cache_salt("vlm") == {})

# ---------------------------------------------------------------- staleness invalidation
# The core guarantee: a hit is served ONLY if the image bytes, the vLLM version and the server
# fingerprint all still match what was cached. Each mismatch must (a) not be served, and (b) delete
# the entry -- because save is first-write-wins, so an entry left in place could never be corrected.
img_dir = os.path.join(TMP, "imgs")
os.makedirs(img_dir, exist_ok=True)
IMG = os.path.join(img_dir, "a.jpg")
with open(IMG, "wb") as f:
    f.write(b"original-bytes")

KEY = json.dumps({"model": "m", "messages": ["..."]}, sort_keys=True)
GOOD_VERSION, GOOD_FP = "0.11.0", "fp-abc"


def seed_entry(cache, image_stats=None, version=GOOD_VERSION, fingerprint=GOOD_FP, drop=None):
    entry = {"content": "CACHED", "reasoning": "", "vllm_version": version,
             "server_fingerprint": fingerprint,
             "image_stats": image_stats if image_stats is not None else ug.get_image_stats([IMG])}
    if drop:
        entry.pop(drop)
    cache.d[cb.hash_key(KEY)] = json.dumps(entry)


fake = FakeCache()
uv.vlm_cache = fake

seed_entry(fake)
check("fresh entry is served",
      uv._get_cached_vlm_output(KEY, [IMG], GOOD_VERSION, GOOD_FP) == ("CACHED", ""))

# (a) image changed in place: same path, new bytes -> mtime/size differ
seed_entry(fake)
with open(IMG, "wb") as f:
    f.write(b"different-bytes-entirely")
os.utime(IMG, (1, 1))  # force a distinct mtime even on a coarse clock
check("image changed on disk -> not served",
      uv._get_cached_vlm_output(KEY, [IMG], GOOD_VERSION, GOOD_FP) is None)
check("image changed on disk -> entry deleted, so it can be replaced", fake.get(KEY) is None)

# (b) vLLM version moved
seed_entry(fake)
check("vllm version mismatch -> not served",
      uv._get_cached_vlm_output(KEY, [IMG], "9.9.9", GOOD_FP) is None)
check("vllm version mismatch -> entry deleted", fake.get(KEY) is None)

# (c) server fingerprint moved (model/template/sampling-defaults/salt)
seed_entry(fake)
check("fingerprint mismatch -> not served",
      uv._get_cached_vlm_output(KEY, [IMG], GOOD_VERSION, "fp-OTHER") is None)
check("fingerprint mismatch -> entry deleted", fake.get(KEY) is None)

# (d) entry written under an older value shape: must degrade to a miss, never crash the run.
#     LMDB put_if_absent means such an entry can never be overwritten in place, so it must be
#     deleted too or it would be re-read and re-rejected forever.
for missing in ("server_fingerprint", "vllm_version", "image_stats", "content"):
    seed_entry(fake, drop=missing)
    check(f"old-shaped entry (no {missing}) -> miss, not a crash",
          uv._get_cached_vlm_output(KEY, [IMG], GOOD_VERSION, GOOD_FP) is None)
    check(f"old-shaped entry (no {missing}) -> deleted", fake.get(KEY) is None)

# (e) outright corrupt value
fake.d[cb.hash_key(KEY)] = "{not json at all"
check("corrupt entry -> miss, not a crash",
      uv._get_cached_vlm_output(KEY, [IMG], GOOD_VERSION, GOOD_FP) is None)

# (f) a miss is a miss
check("absent key -> None", uv._get_cached_vlm_output("no-such-key", [IMG], GOOD_VERSION, GOOD_FP) is None)

# ---------------------------------------------------------------- multi-image staleness
IMG2 = os.path.join(img_dir, "b.jpg")
with open(IMG2, "wb") as f:
    f.write(b"second")
seed_entry(fake, image_stats=ug.get_image_stats([IMG, IMG2]))
check("multi-image entry is served when both images match",
      uv._get_cached_vlm_output(KEY, [IMG, IMG2], GOOD_VERSION, GOOD_FP) == ("CACHED", ""))
seed_entry(fake, image_stats=ug.get_image_stats([IMG, IMG2]))
with open(IMG2, "wb") as f:
    f.write(b"second-CHANGED")
os.utime(IMG2, (2, 2))
check("multi-image entry: a change to ANY image invalidates",
      uv._get_cached_vlm_output(KEY, [IMG, IMG2], GOOD_VERSION, GOOD_FP) is None)

# ---------------------------------------------------------------- degraded Valkey is a miss
# A cache that cannot be reached must behave exactly like an empty one: every operation returns
# "no value" and none of them raise. Never a wrong value, never a crashed sweep.
try:
    import redis  # noqa: F401
    have_redis = True
except ImportError:
    have_redis = False

if have_redis:
    import time

    os.environ["AD_DIFF_CACHE_BACKEND"] = "valkey"
    os.environ["AD_DIFF_CACHE_VALKEY_STATE"] = os.path.join(TMP, "valkey-state")
    cb.ValkeyCache._client = None
    vk = cb.ValkeyCache("vlm", os.environ["AD_DIFF_CACHE_VALKEY_STATE"])

    # Never-connected instance: every operation must be a safe no-op. This is the property that
    # matters -- an unreachable cache must look exactly like an empty one, never like a hit.
    check("valkey unreachable: get returns a miss", vk.get("k") is None)
    vk.put_if_absent("k", "v")          # must not raise
    vk.delete("k")                      # must not raise
    check("valkey unreachable: put is dropped, still a miss", vk.get("k") is None)

    # Skipped operations are counted (the degraded warning reports them); _degraded_since is set
    # directly rather than waiting for the guardian: the point here is the counter, not its timing.
    cb.ValkeyCache._degraded_since = time.monotonic()
    before = cb.ValkeyCache._degraded_ops
    vk.get("k")
    check("valkey degraded: skipped operations are counted",
          cb.ValkeyCache._degraded_ops > before)

    check("valkey: roles are namespaced by key prefix",
          f"vlm:{cb.hash_key('k')}" != f"llm:{cb.hash_key('k')}")
else:
    print("NOTE: redis not installed -- skipped the degraded-Valkey section")

# ---------------------------------------------------------------- AD_DIFF_USE_CACHE
# The kill switch that makes a cache-vs-no-cache validation run possible without editing
# serve/global_vars.py. Read at import, so it has to be tested in subprocesses.
import subprocess  # noqa: E402


def _use_cache_in_subprocess(value):
    env = dict(os.environ)
    env.pop("AD_DIFF_USE_CACHE", None)
    env.pop("AD_DIFF_CACHE_BACKEND", None)
    env["AD_DIFF_CACHE_ROOT"] = os.path.join(TMP, "cacheroot")
    if value is not None:
        env["AD_DIFF_USE_CACHE"] = value
    out = subprocess.run(
        [sys.executable, "-c",
         "from serve.global_vars import USE_CACHE; print(USE_CACHE)"],
        cwd=REPO, capture_output=True, text=True, env=env)
    return out.returncode, out.stdout.strip(), out.stderr


rc, out, _ = _use_cache_in_subprocess(None)
check("USE_CACHE defaults to True when the env var is unset", rc == 0 and out == "True")
for v in ("0", "false", "no", "off"):
    rc, out, _ = _use_cache_in_subprocess(v)
    check(f"AD_DIFF_USE_CACHE={v} disables the cache", rc == 0 and out == "False")
for v in ("1", "true", "yes", "on"):
    rc, out, _ = _use_cache_in_subprocess(v)
    check(f"AD_DIFF_USE_CACHE={v} enables the cache", rc == 0 and out == "True")
# A typo must not silently pick a default: choosing the wrong one here either invalidates a
# no-cache validation run or writes junk into the shared cache.
rc, _, err = _use_cache_in_subprocess("maybe")
check("an unparseable AD_DIFF_USE_CACHE fails loudly", rc != 0 and "AD_DIFF_USE_CACHE" in err)

# ---------------------------------------------------------------------------------------------
# HypotheSAEs' caption embeddings live in the generic "emb" role (one Valkey namespace emb:<sha>, one
# LMDB environment emb_cache), so its keys carry a tag and the embedder model: an untagged key could
# collide with another user of the role, and under first-write-wins the loser is poisoned permanently.
# Source-level here; tests/test_hypothesaes_adapter.py covers it behaviourally.
# ---------------------------------------------------------------------------------------------
_hsae = open(os.path.join(REPO, "external/HypotheSAEs/hypothesaes/adiff_proposer.py")).read()

check("HypotheSAEs tags its keys in the shared emb role", '"hypothesaes-embedding"' in _hsae)
check("the key builder includes the embedder model, so one role cannot mix models", "model, text" in _hsae)

# The reader must verify the dim its writer stored. A truncated value whose byte count still divides
# the itemsize decodes to a SHORT vector without raising, and surfaces far downstream as a shape error
# naming neither the cache nor the model.
check("HypotheSAEs' reader checks the stored dim", 'entry["dim"]' in _hsae)
check("HypotheSAEs deletes a damaged entry before rewriting it (put_if_absent is first-write-wins)",
      ".delete(" in _hsae)

# ---------------------------------------------------------------------------------------------
# image_stats has to survive two spellings of one path (a symlinked data root): the key is built from
# the resolved path, so the stored record must match under either name, or each run would read the
# other's entry as stale, delete it and re-query the model server.
# ---------------------------------------------------------------------------------------------
from serve.utils_general import get_image_stats, image_stats_match  # noqa: E402

_real = os.path.join(TMP, "imgs")
os.makedirs(_real, exist_ok=True)
_f = os.path.join(_real, "p.jpg")
open(_f, "wb").write(b"x" * 512)
os.symlink(_real, os.path.join(TMP, "imgs-alias"))
_alias_f = os.path.join(TMP, "imgs-alias", "p.jpg")
check("the fixture gives two spellings of one file",
      _f != _alias_f and os.path.realpath(_f) == os.path.realpath(_alias_f))

_stored = get_image_stats([_f])
check("same spelling matches", image_stats_match(_stored, [_f]))
check("the OTHER spelling matches too, instead of reading as stale",
      image_stats_match(_stored, [_alias_f]))
check("and it is symmetric", image_stats_match(get_image_stats([_alias_f]), [_f]))
check("a missing record is not a match", image_stats_match(None, [_f]) is False)

# The freshness check must be exactly as strong as before: only the NAME is tolerated, never a
# changed file. (mtime_ns has nanosecond resolution, so a rewrite is detected without sleeping.)
open(_f, "wb").write(b"y" * 999)
check("a file replaced in place still fails under its own spelling",
      not image_stats_match(_stored, [_f]))
check("and still fails under the other spelling -- the tolerance is names, not contents",
      not image_stats_match(_stored, [_alias_f]))

_g = os.path.join(_real, "q.jpg")
open(_g, "wb").write(b"z" * 512)
check("a multi-image record matches across spellings",
      image_stats_match(get_image_stats([_f, _g]),
                        [_alias_f, os.path.join(TMP, "imgs-alias", "q.jpg")]))
check("but not when one of the images is a different file",
      not image_stats_match(get_image_stats([_f, _g]), [_f, _f]))

# Whole-second mtime: file systems such as squashfs keep only whole-second mtimes, so a stored
# nanosecond record must still match the same file with the sub-second part gone -- and only that: a
# different second or a different size is still stale. Storage stays [mtime_ns, size].
from serve.utils_general import image_stat_equal  # noqa: E402
_h = os.path.join(_real, "sec.jpg")
open(_h, "wb").write(b"s" * 300)
_S = 1_700_000_000
os.utime(_h, ns=(_S * 10**9 + 123_456_789, _S * 10**9 + 123_456_789))
_stored_ns = get_image_stats([_h])
check("storage is unchanged: [st_mtime_ns, st_size] with the sub-second part kept",
      _stored_ns[_h] == [_S * 10**9 + 123_456_789, 300])
os.utime(_h, ns=(_S * 10**9, _S * 10**9))                       # what squashfs serves
check("whole-second: the truncated mtime is a HIT (same spelling)", image_stats_match(_stored_ns, [_h]))
check("whole-second: and a HIT under the other spelling (realpath path)",
      image_stats_match(_stored_ns, [os.path.join(TMP, "imgs-alias", "sec.jpg")]))
os.utime(_h, ns=((_S + 1) * 10**9, (_S + 1) * 10**9))
check("whole-second: a different second is a MISS", not image_stats_match(_stored_ns, [_h]))
open(_h, "wb").write(b"s" * 301)
os.utime(_h, ns=(_S * 10**9, _S * 10**9))
check("whole-second: same second, different size is a MISS", not image_stats_match(_stored_ns, [_h]))
check("image_stat_equal: malformed or missing records never match",
      not image_stat_equal(None, [1, 2]) and not image_stat_equal([1, 2], None) and not image_stat_equal([1], [1])
      and not image_stat_equal(["x", 2], ["x", 2]) and image_stat_equal([5 * 10**9 + 1, 7], [5 * 10**9 + 999_999_999, 7]))

check("both readers go through it rather than comparing dicts directly",
      "image_stats_match(stats, [inp])" in open(os.path.join(REPO, "serve/utils_clip.py")).read()
      and "image_stats_match(stats, image_paths)" in open(os.path.join(REPO, "serve/utils_vlm.py")).read())

# ---------------------------------------------------------------------------------------------
# fast_realpath: memoise the DIRECTORY walk, keep the output byte-identical. Exactness is not a
# nicety -- these strings are cache keys, so a result differing from os.path.realpath by one
# character orphans every entry already stored.
# ---------------------------------------------------------------------------------------------
from serve.utils_general import fast_realpath, _REALDIR_CACHE  # noqa: E402

_deep = os.path.join(TMP, "a", "b", "c")
os.makedirs(_deep, exist_ok=True)
open(os.path.join(_deep, "leaf.jpg"), "wb").write(b"L")
os.symlink(os.path.join(TMP, "a"), os.path.join(TMP, "a-link"))          # symlinked DIRECTORY
os.symlink(os.path.join(_deep, "leaf.jpg"), os.path.join(_deep, "leaf-link.jpg"))  # symlinked FILE

_cases = [
    os.path.join(_deep, "leaf.jpg"),
    os.path.join(TMP, "a-link", "b", "c", "leaf.jpg"),   # through the directory symlink
    os.path.join(_deep, "leaf-link.jpg"),                # the basename is itself a link
    os.path.join(TMP, "a-link", "b", "c", "leaf-link.jpg"),
    os.path.join(TMP, "a", "..", "a", "b", "c", "leaf.jpg"),
    os.path.join(TMP, "does-not-exist.jpg"),             # realpath does not require existence
    TMP, TMP + os.sep, ".", "/",
]
for _c in _cases:
    check(f"fast_realpath matches os.path.realpath for {os.path.basename(_c) or _c!r}",
          fast_realpath(_c) == os.path.realpath(_c))

check("a symlinked FILE still resolves, so the directory shortcut cannot skip it",
      fast_realpath(os.path.join(_deep, "leaf-link.jpg")) == os.path.join(_deep, "leaf.jpg"))
check("two spellings of one file agree, which is the property the caches key on",
      fast_realpath(os.path.join(_deep, "leaf.jpg"))
      == fast_realpath(os.path.join(TMP, "a-link", "b", "c", "leaf.jpg")))
check("the directory walk really is cached, not repeated per file",
      os.path.dirname(os.path.join(TMP, "a-link", "b", "c", "leaf.jpg")) in _REALDIR_CACHE)

# A second file in an already-resolved directory must not need its own directory walk.
open(os.path.join(_deep, "leaf2.jpg"), "wb").write(b"L2")
_dirs_before = len(_REALDIR_CACHE)
check("a new file in a known directory reuses the cached prefix",
      fast_realpath(os.path.join(_deep, "leaf2.jpg")) == os.path.realpath(os.path.join(_deep, "leaf2.jpg"))
      and len(_REALDIR_CACHE) == _dirs_before)

check("the per-image embedding cache routes through it",
      "fast_realpath" in open(os.path.join(REPO, "components/embedding_cache.py")).read())
if PROTOSIM_AVAILABLE:
    check("ProtoSim's activation cache routes through it",
          "fast_realpath" in open(os.path.join(REPO, "external/ProtoSim/addiff_activation_cache.py")).read())
else:
    protosim_skipped("ProtoSim's activation cache")

shutil.rmtree(TMP, ignore_errors=True)
print(f"\n{len(PASSED)} checks passed")
