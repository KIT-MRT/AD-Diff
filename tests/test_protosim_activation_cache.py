"""ProtoSim's per-image activation cache (external/ProtoSim/addiff_activation_cache.py, role `proto_act`).

Run: python tests/test_protosim_activation_cache.py   (CPU only, no server: the forward pass is stubbed)

Without it every set pair re-runs the backbone over both of its groups. The annotation-filtered split draws from about
1.35M distinct patches shared across pairs, so a c = 0.001 sweep would repeat roughly 10.6M forward passes -- about 8x
redundant.
"""
import os
import shutil
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from tests.optional_protosim import skip_without_protosim  # noqa: E402
skip_without_protosim()   # the adapter is not part of this release: nothing to test without external/ProtoSim
sys.path.insert(0, os.path.join(ROOT, "external/ProtoSim"))

_TMP = tempfile.mkdtemp(prefix="proto_act_test_")
os.environ["AD_DIFF_CACHE_DELTA"] = os.path.join(_TMP, "delta")   # never touch the repo's cache/

import addiff_activation_cache as C  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


K, T = 64, 196
rng = np.random.default_rng(0)


def _make_images(n):
    paths = []
    for i in range(n):
        p = os.path.join(_TMP, f"img{i}.jpg")
        with open(p, "wb") as f:
            f.write(b"x" * (100 + i))
        paths.append(p)
    return paths


# ---- counts are derived, not stored: assert against compute_activations' own construction -------
_assign = rng.integers(0, K, size=(20, T))
_ref = np.zeros((20, K), dtype=np.int32)
for _i in range(20):                       # exactly compute_activations' loop
    _proto, _cnt = np.unique(_assign[_i], return_counts=True)
    _ref[_i, _proto] = _cnt
check("counts_from_assignments reproduces compute_activations' own bincount",
      np.array_equal(C.counts_from_assignments(_assign, K), _ref))
check("every row still sums to the token count", bool((C.counts_from_assignments(_assign, K).sum(1) == T).all()))


# ---- round trip: a hit returns exactly what the miss computed ----------------------------------
paths = _make_images(12)
truth = {p: rng.integers(0, K, size=T).astype(np.int32) for p in paths}
aspect = {p: 1.0 + 0.01 * i for i, p in enumerate(paths)}
calls = {"n": 0, "paths": []}


def fake_compute(missing):
    calls["n"] += 1
    calls["paths"].append(list(missing))
    return (np.stack([truth[p] for p in missing]),
            np.array([aspect[p] for p in missing], dtype=np.float64))


_BANK_FILE = os.path.join(_TMP, "bank.pth")
open(_BANK_FILE, "wb").write(b"b" * 64)          # bank_id stats it; a missing bank is now an error
bank = C.bank_id(_BANK_FILE, "cosine", K)

try:
    C.bank_id(os.path.join(_TMP, "no-such-bank.pth"), "cosine", K)
    check("a checkpoint that cannot be stat'ed raises instead of keying without a stamp", False)
except OSError as _e:
    check("a checkpoint that cannot be stat'ed raises instead of keying without a stamp",
          "fork the cache" in str(_e))

cache1 = C.ActivationCache()
a1, s1 = cache1.get_or_compute(paths, bank, fake_compute)
check("cold: everything is a miss", cache1.misses == len(paths) and cache1.hits == 0)
check("cold: assignments come back in input order",
      all(np.array_equal(a1[i], truth[p]) for i, p in enumerate(paths)))
check("cold: aspects come back in input order",
      np.allclose(s1, [aspect[p] for p in paths]))

C._cache_singleton = None            # force a fresh handle, as a second process would have
cache2 = C.ActivationCache()
before = calls["n"]
a2, s2 = cache2.get_or_compute(paths, bank, fake_compute)
check("warm: every path hits", cache2.hits == len(paths) and cache2.misses == 0)
check("warm: the forward pass is not called at all", calls["n"] == before)
check("warm: assignments are bit-identical to the cold run", np.array_equal(a1, a2))
check("warm: aspects are bit-identical to the cold run", np.array_equal(s1, s2))


# ---- a duplicated path is computed once and repeated on the way out ----------------------------
dup = [paths[0], paths[1], paths[0], paths[1], paths[0]]
cache3 = C.ActivationCache()
a3, _ = cache3.get_or_compute(dup, bank, fake_compute)
check("duplicate paths are deduplicated before the forward pass", cache3.hits == 2)
check("duplicates are expanded back to the input length", a3.shape[0] == len(dup))
check("and carry the same row", np.array_equal(a3[0], a3[2]) and np.array_equal(a3[0], a3[4]))


# ---- a different bank must not be served the first bank's rows ---------------------------------
other_bank = C.bank_id(_BANK_FILE, "dot", K)     # readout differs
check("readout is part of the bank identity", other_bank != bank)
cache4 = C.ActivationCache()
before = calls["n"]
cache4.get_or_compute(paths[:3], other_bank, fake_compute)
check("a different readout recomputes rather than reusing", cache4.misses == 3 and calls["n"] == before + 1)


# ---- an image replaced in place is detected and recomputed -------------------------------------
import time  # noqa: E402
time.sleep(0.01)
with open(paths[0], "wb") as f:
    f.write(b"y" * 999)                       # same path, new content -> new mtime and size
C._cache_singleton = None
cache5 = C.ActivationCache()
before = calls["n"]
cache5.get_or_compute(paths[:3], bank, fake_compute)
check("a patch replaced in place is treated as stale, not served from the old entry",
      cache5.stale == 1 and cache5.misses == 1 and cache5.hits == 2)
check("and the stale entry is deleted so the rewrite can land (put_if_absent is first-write-wins)",
      calls["n"] == before + 1)
C._cache_singleton = None
cache6 = C.ActivationCache()
cache6.get_or_compute(paths[:3], bank, fake_compute)
check("the rewritten entry is then served on the next run", cache6.hits == 3 and cache6.stale == 0)


# ---- an entry written under an older shape is a miss, never a crash ----------------------------
# LMDB put_if_absent is first-write-wins, so an entry that survives a schema change can never be
# overwritten in place; the read path has to drop it. This is the branch a future field addition
# will actually take, and the image_stats staleness test above does not reach it.
import json as _json  # noqa: E402

# (No _cache_singleton reset here: LMDB refuses to open one environment twice in a process, so a
# reset is only safe while no handle is still referenced -- as above, where none is kept.)
for _label, _payload in (("an older schema tag", _json.dumps({"schema": "protosim-assign-v0", "b64": "AAAA"})),
                         ("a value that is not JSON at all", "{not json")):
    _k = C._key(bank, paths[5])
    C._open_role_cache().delete(_k)
    C._open_role_cache().put_if_absent(_k, _payload)
    _c = C.ActivationCache()
    _a, _ = _c.get_or_compute([paths[5]], bank, fake_compute)
    check(f"{_label} is treated as a miss, not a crash", _c.stale == 1 and _c.misses == 1)
    check(f"{_label}: the row is recomputed correctly", np.array_equal(_a[0], truth[paths[5]]))
    _c2 = C.ActivationCache()
    _a2, _ = _c2.get_or_compute([paths[5]], bank, fake_compute)
    check(f"{_label}: the replacement entry is served afterwards (the delete let it land)",
          _c2.hits == 1 and _c2.stale == 0 and np.array_equal(_a2[0], truth[paths[5]]))


# ---- the rest of the bank identity, beyond the readout tested above ----------------------------
check("num_prototypes is part of the bank identity",
      C.bank_id(_BANK_FILE, "cosine", K) != C.bank_id(_BANK_FILE, "cosine", K * 2))
_other_ckpt = os.path.join(_TMP, "bank2.pth")
open(_other_ckpt, "wb").write(b"z" * 10)
check("a different checkpoint file is a different bank",
      C.bank_id(_other_ckpt, "cosine", K) != C.bank_id(_BANK_FILE, "cosine", K))
_before_id = C.bank_id(_other_ckpt, "cosine", K)
time.sleep(0.01)
open(_other_ckpt, "wb").write(b"zz" * 40)          # retrained bank, same filename
check("a bank retrained into the same filename is a different bank (mtime+size are in the key)",
      C.bank_id(_other_ckpt, "cosine", K) != _before_id)
check("the checkpoint is resolved, so two symlinked views of one bank share entries",
      C.bank_id(_other_ckpt, "cosine", K) == C.bank_id(os.path.join(_TMP, ".", "bank2.pth"), "cosine", K))


# ---- the salt is honoured, so a launch-flag change can invalidate the role ---------------------
_no_salt = C._key(bank, paths[0])
os.environ["AD_DIFF_CACHE_SALT_PROTO_ACT"] = "dtype=fp16"
check("AD_DIFF_CACHE_SALT_PROTO_ACT changes the key", C._key(bank, paths[0]) != _no_salt)
del os.environ["AD_DIFF_CACHE_SALT_PROTO_ACT"]
check("and unsetting it restores the original key", C._key(bank, paths[0]) == _no_salt)


# ---- two spellings of one file are one entry, not mutual invalidation --------------------------
# The key is realpath-normalised, and so must be the image_stats record beside it: otherwise two spellings of one file
# (a symlinked mount, or absolute paths built from a manifest vs the dataset dicts' paths) share a key whose staleness
# record never matches, and each run deletes and rewrites the other's entry -- correct answers, a cache that never
# pays off.
_real_dir = os.path.join(_TMP, "real")
os.makedirs(_real_dir, exist_ok=True)
_img = os.path.join(_real_dir, "shared.jpg")
open(_img, "wb").write(b"s" * 321)
os.symlink(_real_dir, os.path.join(_TMP, "alias"))
_spell_a = os.path.join(_TMP, "real", "shared.jpg")
_spell_b = os.path.join(_TMP, "alias", "shared.jpg")
check("the two spellings really are different strings for one file",
      _spell_a != _spell_b and os.path.realpath(_spell_a) == os.path.realpath(_spell_b))

_row = rng.integers(0, K, size=T).astype(np.int32)
_n_compute = {"n": 0}


def spell_compute(missing):
    _n_compute["n"] += 1
    return np.stack([_row] * len(missing)), np.ones(len(missing), dtype=np.float64)


_c_a = C.ActivationCache()
_a_out, _ = _c_a.get_or_compute([_spell_a], bank, spell_compute)
check("first spelling computes once", _c_a.misses == 1 and _n_compute["n"] == 1)

_c_b = C.ActivationCache()
_b_out, _ = _c_b.get_or_compute([_spell_b], bank, spell_compute)
check("the OTHER spelling hits the same entry instead of invalidating it",
      _c_b.hits == 1 and _c_b.misses == 0 and _c_b.stale == 0)
check("and no second forward pass was run", _n_compute["n"] == 1)
check("the row it returns is the one the first spelling computed", np.array_equal(_a_out[0], _b_out[0]))

_c_a2 = C.ActivationCache()
_c_a2.get_or_compute([_spell_a], bank, spell_compute)
check("going back to the first spelling still hits (no ping-pong delete)",
      _c_a2.hits == 1 and _c_a2.stale == 0 and _n_compute["n"] == 1)

_mixed = C.ActivationCache()
_m_out, _ = _mixed.get_or_compute([_spell_b, _spell_a, _spell_b], bank, spell_compute)
check("both spellings in one call collapse to a single unique image", _mixed.hits == 1)
check("and the result is still one row per input, in input order", _m_out.shape[0] == 3)


# ---- an entry written before canonicalisation is a hit, not one wasted recompute ----------------
# LMDB is first-write-wins, so an old-shaped entry cannot be corrected in place; the read path has
# to tolerate it. image_stats always holds exactly one image, so a single stored record whose VALUE
# matches is the same evidence under a different name.
from serve.utils_general import get_image_stats  # noqa: E402

_old_shaped = os.path.join(_real_dir, "oldshape.jpg")
open(_old_shaped, "wb").write(b"o" * 654)
_canon = C.canonical_path(_old_shaped)
_stats = get_image_stats([_canon])[_canon]
_old_key = C._key(bank, _canon)
C._open_role_cache().delete(_old_key)
C._open_role_cache().put_if_absent(_old_key, C.encode(_row, 1.0, {"/some/other/spelling.jpg": _stats}))
_c_old = C.ActivationCache()
_before = _n_compute["n"]
_o_out, _ = _c_old.get_or_compute([_old_shaped], bank, spell_compute)
check("an image_stats keyed by an older spelling is accepted on the value, not recomputed",
      _c_old.hits == 1 and _c_old.stale == 0 and _n_compute["n"] == _before)
check("and it decodes to the row that was stored", np.array_equal(_o_out[0], _row))


# ---- whole-second mtime: squashfs keeps whole-second mtimes ---------------------------------------
_sq = os.path.join(_real_dir, "sq.jpg")
open(_sq, "wb").write(b"q" * 222)
_S = 1_700_000_000
os.utime(_sq, ns=(_S * 10**9 + 555_000_001, _S * 10**9 + 555_000_001))
_q0 = C.ActivationCache(); _q0.get_or_compute([_sq], bank, spell_compute)
os.utime(_sq, ns=(_S * 10**9, _S * 10**9))
_q1 = C.ActivationCache(); _before = _n_compute["n"]; _q1.get_or_compute([_sq], bank, spell_compute)
check("whole-second: sub-second part truncated -> HIT",
      _q0.misses == 1 and _q1.hits == 1 and _q1.stale == 0 and _n_compute["n"] == _before)
os.utime(_sq, ns=((_S + 1) * 10**9, (_S + 1) * 10**9))
_q2 = C.ActivationCache(); _q2.get_or_compute([_sq], bank, spell_compute)
check("whole-second: a different second -> MISS (stale, recomputed)", _q2.stale == 1 and _q2.misses == 1)
open(_sq, "wb").write(b"q" * 223)
os.utime(_sq, ns=((_S + 1) * 10**9 + 7, (_S + 1) * 10**9 + 7))
_q3 = C.ActivationCache(); _q3.get_or_compute([_sq], bank, spell_compute)
check("whole-second: same second, different size -> MISS (stale, recomputed)", _q3.stale == 1 and _q3.misses == 1)
check("the old-spelling fallback compares whole seconds too",
      C._stats_match({"/other/spelling.jpg": [_S * 10**9 + 3, 9]}, "/x.jpg", [_S * 10**9, 9])
      and not C._stats_match({"/other/spelling.jpg": [_S * 10**9, 9]}, "/x.jpg", [_S * 10**9, 10]))


# ---- disabling it bypasses the store entirely --------------------------------------------------
cache7 = C.ActivationCache(enabled=False)
before = calls["n"]
a7, _ = cache7.get_or_compute(paths[:4], bank, fake_compute)
check("cache_activations: false always computes", cache7.misses == 4 and calls["n"] == before + 1)
check("and still returns correct rows", all(np.array_equal(a7[i], truth[p]) for i, p in enumerate(paths[:4])))

# ---- the call site: compute_activations_cached, and how the proposer drives it ------------------
# The checks above drive ActivationCache directly. These cover the seam the pipeline actually uses,
# where the bank has to be assembled from the proposer's own fields -- a cache that works but is
# handed the wrong bank identity is exactly as wrong as a broken cache. (Imports torch, so last.)
import inspect  # noqa: E402

import addiff_analysis as A  # noqa: E402

_ca_calls = []


def fake_compute_activations(model, paths_, readout=None, batch_size=64, device="cuda",
                             num_workers=4, transform=None, return_aspects=False):
    _ca_calls.append({"paths": tuple(paths_), "readout": readout, "batch_size": batch_size})
    assign = np.stack([truth[p] for p in paths_])
    counts = C.counts_from_assignments(assign, K)
    aspects = np.array([aspect[p] for p in paths_], dtype=np.float64)
    return (counts, assign, aspects) if return_aspects else (counts, assign)


A.compute_activations = fake_compute_activations
_ckpt = os.path.join(_TMP, "callsite.pth")
open(_ckpt, "wb").write(b"c" * 32)
shared = C.ActivationCache()

cnt_a, asg_a, asp_a = A.compute_activations_cached(
    None, paths[:6], checkpoint=_ckpt, readout="cosine", num_prototypes=K, batch_size=8, cache=shared)
check("call site: counts are derived from the assignments, never stored",
      np.array_equal(cnt_a, C.counts_from_assignments(asg_a, K)))
check("call site: aspects come back from the same pass", np.allclose(asp_a, [aspect[p] for p in paths[:6]]))
check("call site: batch_size and readout are forwarded to the forward pass",
      _ca_calls[-1]["batch_size"] == 8 and _ca_calls[-1]["readout"] == "cosine")

_n_before = len(_ca_calls)
cnt_b, asg_b, asp_b = A.compute_activations_cached(
    None, paths[:6], checkpoint=_ckpt, readout="cosine", num_prototypes=K, batch_size=8, cache=shared)
check("call site: the second group hits, as it does when the proposer shares one cache across A and B",
      len(_ca_calls) == _n_before and shared.hits == 6)
check("call site: warm counts are identical", np.array_equal(cnt_a, cnt_b) and np.array_equal(asg_a, asg_b))

_n_before = len(_ca_calls)
A.compute_activations_cached(None, paths[:2], checkpoint=_ckpt, readout="dot",
                             num_prototypes=K, cache=C.ActivationCache())
check("call site: the readout reaches bank_id, so it does not reuse the cosine rows",
      len(_ca_calls) == _n_before + 1)
_n_before = len(_ca_calls)
A.compute_activations_cached(None, paths[:2], checkpoint=_ckpt, readout="cosine",
                             num_prototypes=K * 2, cache=C.ActivationCache())
check("call site: num_prototypes reaches bank_id too", len(_ca_calls) == _n_before + 1)

check("compute_activations_cached takes no transform, so a custom one cannot silently bypass the key",
      "transform" not in inspect.signature(A.compute_activations_cached).parameters)

_src = open(os.path.join(ROOT, "external/ProtoSim/addiff_proposer.py")).read()
check("the proposer honours cache_activations",
      'ActivationCache(enabled=self.args.get("cache_activations", True))' in _src)
check("and passes ONE cache object to both groups, so B reuses whatever A just computed",
      _src.count("cache=act_cache") == 2)

check("the suite wrote nothing into the repo's own cache/cache_proto_act "
      "(AD_DIFF_CACHE_DELTA is set before the first cached call, not after it)",
      not os.path.isdir(os.path.join(ROOT, "cache/cache_proto_act")))

shutil.rmtree(_TMP, ignore_errors=True)
print(f"\nOK {len(PASSED)} checks passed")
