"""The trained HypotheSAEs SAE is cached under (training inputs, torch seed, every trainer argument), with the cache's
in-flight claim, so same-seed arms that differ only after the SAE share one dictionary (hypothesaes/adiff_sae_cache.py).
Run: python tests/test_hypothesaes_sae_cache.py   (CPU only, no server, no data, a throwaway LMDB delta; real tiny
trainings: M=8, K=2, 48 rows, 3 epochs)
"""
import importlib.util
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
_TMP = tempfile.mkdtemp(prefix="sae_cache_test_")
os.environ["AD_DIFF_CACHE_DELTA"] = os.path.join(_TMP, "delta")   # before the first cache open

import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(1)

import hypothesaes.adiff_sae_cache as SC  # noqa: E402
from hypothesaes.quickstart import train_sae as real_train_sae  # noqa: E402
from hypothesaes.sae import SparseAutoencoder  # noqa: E402
from serve.cache_backends import open_cache  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


cache = open_cache("sae", os.path.join(_TMP, "legacy"))
rng = np.random.default_rng(0)
X = rng.standard_normal((48, 16)).astype(np.float32)
X /= np.linalg.norm(X, axis=1, keepdims=True)
KW = dict(checkpoint_dir=None, n_epochs=3, batch_size=16, dead_neuron_threshold_steps=256, show_progress=False)
CALLS = []


def counted(**kw):
    CALLS.append(kw)
    return real_train_sae(**kw)


def fit(seed, trainer=counted, c=cache, X_=X, M=8, K=2, **over):
    torch.manual_seed(seed)                      # as the adapter does right before training
    return SC.cached_train_sae(trainer, c, embeddings=X_, M=M, K=K, seed=seed, **{**KW, **over})


def same_model(a, b):
    sa, sb = a.state_dict(), b.state_dict()
    return set(sa) == set(sb) and all(torch.equal(sa[k].cpu(), sb[k].cpu()) for k in sa)


def later(delay, fn):
    t = threading.Thread(target=lambda: (time.sleep(delay), fn()))
    t.start()
    return t


# ---- 1. the key ---------------------------------------------------------------------------------------------------------------
k1 = SC.sae_cache_key(X, 8, 2, 7, KW)
kd = json.loads(k1)
check("the key carries the inputs' sha256 and shape, the seed, M, K, the resolved trainer params and the trainer's sha",
      kd["kind"] == SC.SAE_CACHE_KIND and kd["inputs"]["shape"] == [48, 16] and len(kd["inputs"]["sha256"]) == 64
      and kd["seed"] == 7 and kd["M"] == 8 and kd["K"] == 2 and kd["val_inputs"] is None and len(kd["trainer"]) == 64)
check("...with quickstart.train_sae's defaults resolved into the params (a changed default changes the key)",
      kd["params"]["learning_rate"] == 5e-4 and kd["params"]["aux_coef"] == 1 / 32 and kd["params"]["patience"] == 3
      and kd["params"]["n_epochs"] == 3 and kd["params"]["batch_size"] == 16 and "show_progress" not in kd["params"]
      and "checkpoint_dir" not in kd["params"] and "embeddings" not in kd["params"])
check("the same inputs as float64 hash the same (the trainer casts to float32)", SC.sae_cache_key(X.astype(np.float64), 8, 2, 7, KW) == k1)
X2 = X.copy(); X2[3, 5] += 1e-3
check("one changed value, another seed, another M, another n_epochs or a validation set each change the key",
      len({k1, SC.sae_cache_key(X2, 8, 2, 7, KW), SC.sae_cache_key(X, 8, 2, 8, KW), SC.sae_cache_key(X, 16, 2, 7, KW),
           SC.sae_cache_key(X, 8, 2, 7, {**KW, "n_epochs": 4}), SC.sae_cache_key(X[:40], 8, 2, 7, {**KW, "val_embeddings": X[40:]})}) == 6)
check("the row ORDER is part of the inputs (A rows first, then B, as the adapter stacks them)",
      SC.sae_cache_key(X[::-1], 8, 2, 7, KW) != k1)

# ---- 2. cold miss, then a hit that is the same model bit for bit ----------------------------------------------------------------
sae1, i1 = fit(7)
check("cold miss: trained here, stored, no marker left under the key",
      i1["enabled"] and not i1["hit"] and i1["trained_here"] and i1["stored"] and len(CALLS) == 1
      and isinstance(sae1, SparseAutoencoder) and i1["n_bytes"] > 1000 and not SC._is_pending(cache.get(k1)))
sae2, i2 = fit(7)
check("the same inputs + seed + params hit: no training, the same provenance", i2["hit"] and len(CALLS) == 1 and i2["trained_by"] == i1["trained_by"])
check("...the cached SAE has the same weights, biases, threshold and dead-neuron counters bit for bit", same_model(sae1, sae2))
check("...and gives bitwise identical activations, so selection and naming see the same dictionary",
      np.array_equal(sae1.get_activations(X, show_progress=False), sae2.get_activations(X, show_progress=False)))
check("...because the claimant goes on with the DECODED model: every parameter has a hit's memory layout (a trained encoder "
      "keeps the transposed strides of initialize_weights_, which moved activations by ~1e-7 between cold and warm runs)",
      all(p1.stride() == p2.stride() and p1.is_contiguous() for p1, p2 in zip(sae1.parameters(), sae2.parameters())))
check("...its config matches", sae2.m_total_neurons == 8 and sae2.k_active_neurons == 2 and sae2.input_dim == 16)
check("...and the fit history came back with it (3 epochs), so the training record of a hit reports what the claimant ran",
      len(sae2.fit_history["train_loss"]) == 3 and sae2.fit_history["train_loss"] == [float(v) for v in sae1.fit_history["train_loss"]])
sae3, i3 = fit(8)
check("another seed is another dictionary: trained, stored, different weights", not i3["hit"] and len(CALLS) == 2 and not same_model(sae1, sae3))
sae4, i4 = fit(8)
check("...and hits in turn", i4["hit"] and len(CALLS) == 2 and same_model(sae3, sae4))
_, i5 = fit(7, X_=X2)
check("changed inputs under the old seed miss", not i5["hit"] and len(CALLS) == 3)

# ---- 3. bypasses: cache off, upstream's own checkpoint_dir ----------------------------------------------------------------------
n = len(CALLS)
_, ib = fit(7, c=None)
check("cache None: trained, info says cache off, nothing keyed", ib["bypass"] == "cache off" and not ib["enabled"] and len(CALLS) == n + 1 and ib["key_sha8"] is None)
ck = os.path.join(_TMP, "ckpt")
_, ic = fit(7, checkpoint_dir=ck)
check("an explicit checkpoint_dir bypasses the cache (upstream's by-architecture checkpoints are not combined with it)",
      ic["bypass"] == "sae_checkpoint_dir" and len(CALLS) == n + 2 and CALLS[-1]["checkpoint_dir"] == ck)

# ---- 4. a test double is never stored --------------------------------------------------------------------------------------------
class FakeSAE:
    def get_activations(self, X_, show_progress=False):
        return np.zeros((len(X_), 4), dtype=np.float32)


kf = SC.sae_cache_key(X, 8, 2, 99, KW)
out, ifk = fit(99, trainer=lambda **kw: FakeSAE())
check("a trainer returning something that is not a SparseAutoencoder: returned as is, nothing stored, no marker left",
      isinstance(out, FakeSAE) and ifk["trained_here"] and not ifk["stored"] and cache.get(kf) is None)

# ---- 5. in flight: a pending marker is waited out, a released one re-claimed, a failed training releases -------------------------
kp = SC.sae_cache_key(X, 8, 2, 11, KW)
cache.put(kp, SC._pending_marker())
later(0.8, lambda: cache.put(kp, SC.encode_sae(sae1, sae1.fit_history, {"by": "worker-B", "at": "t"})))
n = len(CALLS)
t0 = time.time()
saew, iw = fit(11)
check("a pending marker: the call waits for the other worker's SAE and never trains",
      iw["hit"] and iw["trained_by"] == "worker-B" and len(CALLS) == n and time.time() - t0 >= 0.7 and same_model(saew, sae1))
kr = SC.sae_cache_key(X, 8, 2, 12, KW)
cache.put(kr, SC._pending_marker())
later(0.6, lambda: cache.delete(kr))
_, ir = fit(12)
check("a released marker (the claimant stored nothing): the waiter claims, trains once and stores",
      ir["trained_here"] and ir["stored"] and len(CALLS) == n + 1 and not SC._is_pending(cache.get(kr)))
ke = SC.sae_cache_key(X, 8, 2, 13, KW)


def boom(**kw):
    raise RuntimeError("cuda fell over")


try:
    fit(13, trainer=boom)
    check("a failed training propagates", False)
except RuntimeError:
    check("a failed training propagates and the claim is released (no marker under the key)", cache.get(ke) is None)

# ---- 6. a stale marker (dead claimant) is outwaited twice, then taken over ------------------------------------------------------
SC.CLAIM_WAIT_S = 0.4
ks = SC.sae_cache_key(X, 8, 2, 14, KW)
cache.put(ks, SC._pending_marker())
t0 = time.time()
_, ist = fit(14)
check("a stale marker: outwaited twice, trained here, the SAE replaces the marker",
      ist["trained_here"] and ist["stored"] and time.time() - t0 >= 0.7 and not SC._is_pending(cache.get(ks)))
SC.CLAIM_WAIT_S = 7200.0

# ---- 7. an unreadable entry is a miss, deleted and retrained ---------------------------------------------------------------------
kc = SC.sae_cache_key(X, 8, 2, 15, KW)
cache.put(kc, json.dumps({"kind": "something-else"}))
_, icr = fit(15)
check("an entry of another kind reads as a miss and is replaced by a fresh training", icr["trained_here"] and icr["stored"] and SC.decode_sae(cache.get(kc)) is not None)

# ---- 8. two same-seed arms side by side: one training, both get the same dictionary -------------------------------------------
results = {}


def slow(**kw):
    time.sleep(0.8)
    return counted(**kw)


def arm(name):
    results[name] = fit(21, trainer=slow)


n = len(CALLS)
ts = [threading.Thread(target=arm, args=(a,)) for a in ("headline", "tier3", "faithful")]
for t in ts:
    t.start()
    time.sleep(0.05)
for t in ts:
    t.join()
check("three same-seed arms at once: ONE training, the other two waited and got the same dictionary",
      len(CALLS) == n + 1 and sum(1 for _, i in results.values() if i["trained_here"]) == 1
      and sum(1 for _, i in results.values() if i["hit"]) == 2
      and all(same_model(results["headline"][0], r[0]) for r in results.values()))

# ---- 9. through the adapter: the flag, the same arguments, the log record --------------------------------------------------------
cache._delta.close()
cache = None         # py-lmdb allows one open environment per path and process; from here the adapter opens its own per call
spec = importlib.util.spec_from_file_location("img_harness", os.path.join(REPO, "tests/test_hypothesaes_image_input.py"))
H = importlib.util.module_from_spec(spec)
spec.loader.exec_module(H)                        # installs the fakes on hypothesaes.adiff_proposer and runs its own checks
import hypothesaes.adiff_proposer as AP  # noqa: E402

RECORDED = []


def recording(embeddings, M, K, **kw):
    RECORDED.append({"n": int(embeddings.shape[0]), "M": M, "K": K, "kw": dict(kw)})
    return real_train_sae(embeddings, M, K, **kw)


AP.train_sae = recording
p = H.make(input_modality="images", embedding=H.EMB)
c9 = p._sae_cache()
check("sae_cache defaults to on and the proposer opens the `sae` role", p.sae_cache_enabled is True and c9 is not None and c9.role == "sae")
del c9               # closed again, so the training calls below can open the environment
check("sae_cache: false opens nothing", H.make(input_modality="images", embedding=H.EMB, sae_cache=False)._sae_cache() is None)
check("sae_cache must be a bool", H.raises(lambda: H.make(input_modality="images", embedding=H.EMB, sae_cache="yes"), "bool"))
sa, ia = p._train_sae_cached(31, embeddings=X, M=8, K=2, **KW)
check("_train_sae_cached passes exactly the adapter's arguments to the module's train_sae (a test double sees the old call)",
      RECORDED[-1] == {"n": 48, "M": 8, "K": 2, "kw": dict(KW)} and ia["trained_here"])
sb, ib2 = p._train_sae_cached(31, embeddings=X, M=8, K=2, **KW)
check("...and the second same-seed call is a hit with the same model", ib2["hit"] and len(RECORDED) == 1 and same_model(sa, sb))
sc, ic2 = H.make(input_modality="images", embedding=H.EMB, sae_cache=False)._train_sae_cached(31, embeddings=X, M=8, K=2, **KW)
check("sae_cache: false trains every time", ic2["bypass"] == "cache off" and len(RECORDED) == 2)

# the whole propose() twice with a real SAE: the second run reports the hit and gives the same hypotheses
r2 = np.random.default_rng(1)
for i, d in enumerate(H.A):
    v = r2.standard_normal(H.D).astype(np.float32) * 0.1; v[0] += 3.0; H.RAW[d["path"]] = v
for i, d in enumerate(H.B):
    v = r2.standard_normal(H.D).astype(np.float32) * 0.1; v[1] += 3.0; H.RAW[d["path"]] = v
hyps_a, logs_a, _ = H.make(input_modality="images", embedding=H.EMB).propose(list(H.A), list(H.B))
hyps_b, logs_b, _ = H.make(input_modality="images", embedding=H.EMB).propose(list(H.A), list(H.B))
ca, cb = logs_a[0]["sae_training"]["cache"], logs_b[0]["sae_training"]["cache"]
check("propose(): the first run trains and stores, the second same-seed run hits -- same key, same hypotheses, same epochs recorded",
      ca["trained_here"] and ca["stored"] and cb["hit"] and ca["key_sha8"] == cb["key_sha8"]
      and [h["hypothesis"] for h in hyps_a] == [h["hypothesis"] for h in hyps_b] and len(hyps_a) >= 1
      and logs_a[0]["sae_training"]["epochs_trained"] == logs_b[0]["sae_training"]["epochs_trained"] == 200)
hyps_c, logs_c, _ = H.make(input_modality="images", embedding=H.EMB, sae_cache=False).propose(list(H.A), list(H.B))
check("...and sae_cache: false trains again (bypass recorded), with the same result on this deterministic CPU trainer",
      logs_c[0]["sae_training"]["cache"]["bypass"] == "cache off" and [h["hypothesis"] for h in hyps_c] == [h["hypothesis"] for h in hyps_a])

print(f"OK {len(PASSED)} checks passed")
