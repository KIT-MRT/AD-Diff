"""CPU-only tests for serve/cache_backends.py: the LMDB overlay (base + delta) and the Valkey client.

Run: python tests/test_cache_backends.py   (needs lmdb; the Valkey section needs the `redis` package and self-skips
without it). No Valkey binary and no network beyond 127.0.0.1: the server is tests/resp_stub.py, run in a thread.
"""
import json
import os
import socket
import sys
import tempfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from serve import cache_backends as cb  # noqa: E402
import resp_stub  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


def clear_env():
    for var in list(os.environ):
        if var.startswith("AD_DIFF_CACHE") or var == "AD_DIFF_VALKEY_BIN":
            del os.environ[var]


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


tmp = tempfile.mkdtemp(prefix="adiff-cache-test-")

# ---------------- LMDB overlay: legacy mode ----------------
clear_env()
legacy = os.path.join(tmp, "legacy", "cache_llm")
cache = cb.open_cache("llm", legacy)
check("legacy mode: miss returns None", cache.get("k1") is None)
cache.put_if_absent("k1", "v1")
cache.put_if_absent("k1", "v2-should-lose")
check("legacy mode: first-write-wins", cache.get("k1") == "v1")
cache.delete("k1")
cache.put_if_absent("k1", "v2")
check("legacy mode: delete then re-put", cache.get("k1") == "v2")
check("legacy mode: created at the legacy path", os.path.isdir(legacy))

# ---------------- LMDB overlay: base + delta ----------------
clear_env()
root = os.path.join(tmp, "root1")
base_llm = os.path.join(root, "base", "llm_cache")
os.makedirs(base_llm)
import lmdb  # noqa: E402
env = lmdb.open(base_llm, map_size=int(1e9))
with env.begin(write=True) as txn:
    txn.put(cb.hash_key("base-key").encode(), b"base-value")
    txn.put(cb.hash_key("stale-key").encode(), b"stale-value")
env.close()
os.environ["AD_DIFF_CACHE_ROOT"] = root
cache = cb.open_cache("llm", legacy)
check("overlay: base entry readable through overlay", cache.get("base-key") == "base-value")
check("overlay: new key misses", cache.get("new-key") is None)
cache.put_if_absent("new-key", "new-value")
check("overlay: new key lands in delta and reads back", cache.get("new-key") == "new-value")
# the staleness flow: delete (no-op on the read-only base) then save fresh -> delta shadows base
cache.delete("stale-key")
check("overlay: base survives delta delete (re-detected by staleness checks on next hit)",
      cache.get("stale-key") == "stale-value")
cache.put_if_absent("stale-key", "fresh-value")
check("overlay: delta shadows stale base entry (delta-first reads)",
      cache.get("stale-key") == "fresh-value")
delta_dir = os.path.join(root, "deltas", f"delta-{socket.gethostname()}", "llm_cache")
check("overlay: delta path derived from ROOT + host name", os.path.isdir(delta_dir))
# base entries must never be modified (checked through the overlay's own read-only handle;
# LMDB forbids a second open of the same env path within one process)
with cache._base.begin() as txn:
    check("overlay: base bytes untouched",
          txn.get(cb.hash_key("stale-key").encode()) == b"stale-value"
          and txn.get(cb.hash_key("new-key").encode()) is None)
# a base root that exists but lacks a role dir => no base for that role (new roles are fine)
check("overlay: missing role dir inside existing base tolerated",
      cb.open_cache("emb", os.path.join(tmp, "legacy2")).get("x") is None)
# an entirely missing base root fails fast (fresh delta paths: LMDB forbids re-opening
# an env already open in this process)
os.environ["AD_DIFF_CACHE_BASE"] = os.path.join(tmp, "does-not-exist")
os.environ["AD_DIFF_CACHE_DELTA"] = os.path.join(tmp, "fresh-delta")
try:
    cb.open_cache("llm", os.path.join(tmp, "legacy3"))
    check("overlay: missing base root fails fast", False)
except FileNotFoundError:
    check("overlay: missing base root fails fast", True)
clear_env()

# ---------------- "never connected" is degraded, not normal (no server needed) ----------------
# A process that never had a connection skips its operations exactly like one that lost it, so it must be counted and
# warned about as degraded as well: in both cases the operation is not being cached.
_saved = (cb.ValkeyCache._client, cb.ValkeyCache._degraded_since, cb.ValkeyCache._degraded_ops)
cb.ValkeyCache._client, cb.ValkeyCache._degraded_since, cb.ValkeyCache._degraded_ops = None, None, 0
_got = cb.ValkeyCache._healthy_client()
check("a never-connected client reports no client", _got is None)
check("and enters degraded state rather than passing for normal",
      cb.ValkeyCache._degraded_since is not None)
check("and counts the operation it skipped", cb.ValkeyCache._degraded_ops == 1)
cb.ValkeyCache._healthy_client()
check("subsequent skipped operations keep counting", cb.ValkeyCache._degraded_ops == 2)
cb.ValkeyCache._client, cb.ValkeyCache._degraded_since, cb.ValkeyCache._degraded_ops = _saved

# ---------------- Valkey backend end-to-end (needs the redis client package) ----------------
try:
    import redis  # noqa: F401
    HAVE_REDIS = True
except ImportError:
    HAVE_REDIS = False
    print("NOTE: 'redis' package unavailable -- Valkey end-to-end section SKIPPED.")

if HAVE_REDIS:
    clear_env()
    state = os.path.join(tmp, "valkey-state")
    os.makedirs(state, exist_ok=True)
    with open(os.path.join(state, "auth"), "w") as f:
        f.write("test-password")
    # shrink guardian timings before the guardian thread starts
    cb.GUARDIAN_PERIOD = 0.25
    cb.WARN_PERIOD = 0.1
    os.environ["AD_DIFF_CACHE_VALKEY_STATE"] = state
    os.environ["AD_DIFF_CACHE_BACKEND"] = "valkey"

    # Phase 1: server already announced in server.json (in-thread stub) -> connect + ops
    port1 = free_port()
    stub = resp_stub.serve_in_thread("127.0.0.1", port1, "test-password")
    with open(os.path.join(state, "server.json"), "w") as f:
        json.dump({"host": "127.0.0.1", "port": port1, "ts": time.time()}, f)
    vcache = cb.open_cache("llm", os.path.join(tmp, "unused"))
    # The startup window: open_cache() must return with a live client, not merely with a guardian thread that will
    # connect a second later -- until then every get() would miss and every put_if_absent() would drop its write, which
    # a process that touches its cache right away (ProtoSim's activations) would never notice.
    check("valkey: connected synchronously by the time open_cache returns, not eventually",
          cb.ValkeyCache._client is not None)
    vcache.put_if_absent("startup-window", "written-immediately")
    check("valkey: a write issued at once is stored, not dropped",
          vcache.get("startup-window") == "written-immediately")
    deadline = time.time() + 15
    while time.time() < deadline and cb.ValkeyCache._client is None:
        time.sleep(0.1)
    check("valkey: guardian connects to announced server", cb.ValkeyCache._client is not None)
    check("valkey: miss returns None", vcache.get("k") is None)
    vcache.put_if_absent("k", "v1")
    vcache.put_if_absent("k", "v2-should-lose")
    check("valkey: first-write-wins via SET NX", vcache.get("k") == "v1")
    vcache.delete("k")
    check("valkey: delete works", vcache.get("k") is None)
    vcache2 = cb.open_cache("vlm", os.path.join(tmp, "unused2"))
    vcache.put_if_absent("same", "llm-side")
    check("valkey: roles namespaced", vcache2.get("same") is None)

    # Phase 2: server dies -> loud degrade, ops keep working uncached
    stub.kill()
    vcache.put_if_absent("degraded-write", "x")   # first op detects the outage
    check("valkey: op after server death does not raise and reads as miss",
          vcache.get("degraded-write") is None)

    # Phase 3: a new server is announced in server.json -> the guardian reconnects to it
    port2 = free_port()
    stub2 = resp_stub.serve_in_thread("127.0.0.1", port2, "test-password")
    with open(os.path.join(state, "server.json"), "w") as f:
        json.dump({"host": "127.0.0.1", "port": port2, "ts": time.time()}, f)
    deadline = time.time() + 30
    while time.time() < deadline and cb.ValkeyCache._client is None:
        time.sleep(0.2)
    check("valkey: guardian reconnects to the newly announced server", cb.ValkeyCache._client is not None)
    check("valkey: degraded bookkeeping reset on restore",
          cb.ValkeyCache._degraded_since is None and cb.ValkeyCache._degraded_ops == 0)
    vcache.put_if_absent("after-restore", "works")
    check("valkey: caching restored after reconnect", vcache.get("after-restore") == "works")
    cb.GUARDIAN_PERIOD = 3600.0
    stub2.kill()

print(f"\n{len(PASSED)} checks passed" + ("" if HAVE_REDIS else " (valkey section skipped)"))
