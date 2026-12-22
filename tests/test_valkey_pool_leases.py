"""The Valkey client's BLOCKING connection pool and the LEASED claims, against a real valkey-server.

redis-py's default pool is non-blocking: with more threads than connections the next concurrent command raises "Too many
connections", which would degrade the cache and skip a claimant's store/release, leaving the waiters on its marker to sleep
out the claim's maximum hold. The pool therefore blocks, and a claim is a short lease renewed while its claimant works.

Run: python tests/test_valkey_pool_leases.py   (needs valkey-server: $AD_DIFF_VALKEY_BIN or on PATH, else SKIPPED; one
short-lived server on a free port of 127.0.0.1, killed by PID at the end; ~40 s; CPU only)
What must hold:
 the pool
  1. the shared client sits on a BlockingConnectionPool(max = AD_DIFF_VALKEY_POOL_MAX, timeout = ..._WAIT_S) whose
     connection settings equal what redis.Redis(...) builds for the same arguments;
  2. the trigger reproduces: a plain non-blocking pool of the same size raises "Too many connections" under 12 concurrent
     blocking commands (so the next check could fail);
  3. through the shared client the same load WAITS instead: no error, the cache never degrades, the commands take >= 3
     pool rounds, and concurrent cache writes/reads round-trip;
  4. a wait longer than the pool timeout still fails into the degraded path (a miss, never a hang), and the guardian
     reconnects;
 the leases
  5. claim_leased sets a marker with a CLAIM_LEASE_S expiry (not the max hold); a second claimant loses;
  6. a held claim is renewed past several leases;
  7. after end_claim with nothing stored (the skipped-write orphan) the marker lapses within one lease;
  8. a value stored over the marker never gets an expiry from the renewer, and the renewer drops that lease;
  9. another worker's marker under the key is never renewed by us;
 10. a claim past its max hold stops being renewed and lapses;
 11. utils_vlm's waiter on an orphaned marker returns within about one lease (not the max hold);
 12. on a cache without leases (LMDB, test doubles) claim_leased is the plain claim(key, marker, max_hold) and end_claim a
     no-op; the claimant replaces its marker atomically (replace_if_equal) on Valkey and LMDB;
 13. every claim site (VLM, LLM, SigLIP 2, the SAE cache) claims through the lease and ends it in its finally.
"""
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)
    print(f"ok   {name}", flush=True)


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


LEASE, POOL, POOL_WAIT = 3, 4, 10.0
for k in [k for k in os.environ if k.startswith("AD_DIFF_CACHE_")]:
    del os.environ[k]
os.environ.update(AD_DIFF_CLAIM_LEASE_S=str(LEASE), AD_DIFF_VALKEY_POOL_MAX=str(POOL), AD_DIFF_VALKEY_POOL_WAIT_S=str(POOL_WAIT))
binary = os.environ.get("AD_DIFF_VALKEY_BIN") or shutil.which("valkey-server")
if not binary or not os.path.exists(binary):
    print("SKIPPED: no valkey-server (set AD_DIFF_VALKEY_BIN or put valkey-server on PATH)")
    print("OK 0 checks passed")
    sys.exit(0)
tmp = tempfile.mkdtemp(prefix="adiff-pool-leases-")
state = os.path.join(tmp, "valkey")
os.makedirs(state)
with open(os.path.join(state, "auth"), "w") as f:
    f.write("test-password")
port = free_port()
server = subprocess.Popen([binary, "--port", str(port), "--bind", "127.0.0.1", "--protected-mode", "no",
                           "--requirepass", "test-password", "--dir", tmp, "--save", "", "--appendonly", "no",
                           "--daemonize", "no"], stdout=open(os.path.join(tmp, "server.log"), "wb"), stderr=subprocess.STDOUT)
try:
    import redis
    plain = redis.Redis(host="127.0.0.1", port=port, password="test-password", socket_timeout=3, socket_connect_timeout=3,
                        protocol=2)
    for _ in range(100):
        try:
            plain.ping()
            break
        except Exception:
            time.sleep(0.1)
    with open(os.path.join(state, "server.json"), "w") as f:
        json.dump({"host": "127.0.0.1", "port": port, "ts": time.time()}, f)
    os.environ.update(AD_DIFF_CACHE_BACKEND="valkey", AD_DIFF_CACHE_VALKEY_STATE=state)
    import serve.cache_backends as cb
    cb.GUARDIAN_PERIOD = 0.25
    cb.WARN_PERIOD = 0.1
    check("the knobs are read: lease, pool size and wait", (cb.CLAIM_LEASE_S, cb.VALKEY_POOL_MAX, cb.VALKEY_POOL_WAIT_S)
          == (LEASE, POOL, POOL_WAIT))
    c = cb.open_cache("vlm", os.path.join(tmp, "unused"))
    shared = cb.ValkeyCache._client
    check("the cache is Valkey and connected", isinstance(c, cb.ValkeyCache) and shared is not None)

    # ---- the pool -----------------------------------------------------------------------------------------------------
    pool = shared.connection_pool
    pk, wk = pool.connection_kwargs, plain.connection_pool.connection_kwargs
    # himport_registry: a per-client object of redis-py 8 that compares by identity -- same type, not the same instance
    same = set(pk) == set(wk) and all(pk[k] == wk[k] for k in wk if k != "himport_registry") \
        and type(pk.get("himport_registry")) is type(wk.get("himport_registry"))
    check("1. the shared client's pool is a BlockingConnectionPool(max POOL, timeout POOL_WAIT) with the plain client's "
          "connection settings", isinstance(pool, redis.BlockingConnectionPool) and pool.max_connections == POOL
          and pool.timeout == POOL_WAIT and same and pool.connection_class is plain.connection_pool.connection_class)

    def hammer(client, n=12, hold=0.5):
        errs, t0 = [], time.monotonic()

        def one(i):
            try:
                client.blpop([f"pool-none-{i}"], timeout=hold)   # holds its connection for `hold` s
            except Exception as e:
                errs.append(e)
        ts = [threading.Thread(target=one, args=(i,)) for i in range(n)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        return errs, time.monotonic() - t0

    old = redis.Redis(host="127.0.0.1", port=port, password="test-password", socket_timeout=3, protocol=2,
                      max_connections=POOL)
    errs, _ = hammer(old)
    check("2. the trigger reproduces: a NON-blocking pool of the same size raises 'Too many connections' under 12 concurrent "
          "commands", any("Too many connections" in str(e) for e in errs))
    old.close()
    rw = {}

    def writer(i):
        c.put_if_absent(f"pool-k{i}", f"v{i}")
        rw[i] = c.get(f"pool-k{i}")
    ws = [threading.Thread(target=writer, args=(i,)) for i in range(16)]
    errs, wall = [], 0.0
    t_h = threading.Thread(target=lambda: rw.setdefault("h", hammer(shared)))
    t_h.start()
    time.sleep(0.05)
    [w.start() for w in ws]
    [w.join() for w in ws]
    t_h.join()
    errs, wall = rw.pop("h")
    check("3. through the shared client the same load WAITS: no error, never degraded, >= 3 pool rounds, and 16 concurrent "
          "writes/reads round-trip", errs == [] and cb.ValkeyCache._client is shared and cb.ValkeyCache._degraded_since is None
          and wall >= 1.4 and all(rw[i] == f"v{i}" for i in range(16)))
    print(f"     (12 x 0.5 s blocking commands on a pool of {POOL}: {wall:.2f} s)")

    import logging

    class _Grab(logging.Handler):
        def emit(self, record):
            global lost
            m = record.getMessage()
            if "valkey cache connection lost" in m and lost is None:
                lost = m
    lost = None
    logging.getLogger().addHandler(_Grab())
    pool.timeout = 0.3
    holders = [threading.Thread(target=lambda i=i: shared.blpop([f"pool-hold-{i}"], timeout=2)) for i in range(POOL)]
    [h.start() for h in holders]
    time.sleep(0.2)
    t0 = time.monotonic()
    got = c.get("pool-k1")
    took = time.monotonic() - t0
    [h.join() for h in holders]
    print(f"     (pool-timeout get: {got!r} after {took:.2f} s; degrade logged: {lost!r})")
    check("4a. a wait longer than the pool timeout fails into the degraded path: a miss after ~the timeout (logged as a "
          "lost connection), not a hang", got is None and 0.2 <= took < 2.0 and lost is not None
          and "No connection available" in lost)
    deadline = time.time() + 15
    while time.time() < deadline and cb.ValkeyCache._client is None:
        time.sleep(0.1)
    check("4b. ...and the guardian reconnects with a fresh blocking pool", cb.ValkeyCache._client is not None
          and isinstance(cb.ValkeyCache._client.connection_pool, redis.BlockingConnectionPool)
          and cb.ValkeyCache._client.connection_pool.timeout == POOL_WAIT and c.get("pool-k1") == "v1")
    raw = cb.ValkeyCache._client

    # ---- the leases ---------------------------------------------------------------------------------------------------
    def name(key):
        return f"vlm:{cb.hash_key(key)}"

    def ttl(key):
        return raw.ttl(name(key))

    ok_a = cb.claim_leased(c, "L1", "marker-A", 1800)
    ok_b = cb.claim_leased(c, "L1", "marker-B", 1800)
    check("5. claim_leased: the first claimant wins with a CLAIM_LEASE_S expiry (not the 1800 s max hold); the second loses",
          ok_a and not ok_b and 0 < ttl("L1") <= LEASE and raw.get(name("L1")) == b"marker-A")
    time.sleep(2.5 * LEASE)
    check("6. a held claim is renewed past 2.5 leases", raw.get(name("L1")) == b"marker-A" and ttl("L1") > 0)
    cb.end_claim(c, "L1", "marker-A")
    t_end = time.monotonic()
    still = raw.get(name("L1")) == b"marker-A"
    while raw.get(name("L1")) is not None and time.monotonic() - t_end < 3 * LEASE:
        time.sleep(0.1)
    lapsed = time.monotonic() - t_end
    check("7. after end_claim with nothing stored (the skipped-write orphan) the marker lapses within one lease",
          still and raw.get(name("L1")) is None and lapsed <= LEASE + 0.5)
    print(f"     (orphan lapsed {lapsed:.1f} s after end_claim; lease {LEASE} s)")

    cb.claim_leased(c, "L2", "marker-C", 1800)
    c.put("L2", "THE VALUE")     # the claimant replaces its own marker
    time.sleep(2.0 * LEASE / 3 + 0.5)
    check("8. a value stored over the marker gets no expiry from the renewer, and the renewer drops that lease",
          raw.get(name("L2")) == b"THE VALUE" and ttl("L2") == -1
          and (name("L2"), b"marker-C") not in cb.ValkeyCache._leases)
    cb.end_claim(c, "L2", "marker-C")

    cb.claim_leased(c, "L3", "marker-D", 1800)
    raw.set(name("L3"), b"someone-else", ex=2)     # our marker lapsed and another worker claimed the key
    t0 = time.monotonic()
    time.sleep(1.5 * LEASE / 3)
    t_mid = ttl("L3")
    while raw.get(name("L3")) is not None and time.monotonic() - t0 < 3 * LEASE:
        time.sleep(0.1)
    check("9. another worker's marker under the key is never renewed by us (it expires on its own 2 s)",
          t_mid <= 2 and raw.get(name("L3")) is None and time.monotonic() - t0 <= 2.6)

    cb.end_claim(c, "L3", "marker-D")

    t0 = time.monotonic()
    cb.claim_leased(c, "L4", "marker-E", 2.0)       # max hold 2 s, lease 3 s
    time.sleep(3.6)
    renewed_once = raw.get(name("L4")) == b"marker-E"   # without a renewal it would have expired at 3.0 s
    while raw.get(name("L4")) is not None and time.monotonic() - t0 < 12:
        time.sleep(0.1)
    gone_at = time.monotonic() - t0
    check("10. a claim is renewed until its max hold, then no longer: it lapses (exists at 3.6 s, gone by max hold + lease + 1)",
          renewed_once and raw.get(name("L4")) is None and gone_at <= 2.0 + LEASE + 1.5)
    cb.end_claim(c, "L4", "marker-E")

    import serve.utils_vlm as V
    check("utils_vlm's cache is the Valkey cache of this process", isinstance(V.vlm_cache, cb.ValkeyCache))
    mk = V._pending_marker()
    cb.claim_leased(V.vlm_cache, "W1", mk, V.VLM_CLAIM_TTL_S)
    cb.end_claim(V.vlm_cache, "W1", mk)      # the claimant's finally after a store that was skipped
    t0 = time.monotonic()
    got = V._wait_for_claimant("W1", [], "v", "fp")
    waited = time.monotonic() - t0
    check("11. utils_vlm's waiter on an orphaned marker returns (None: call the server) within about one lease, not the "
          "1800 s max hold", got is None and waited <= LEASE + 6)
    print(f"     (waiter returned after {waited:.1f} s)")

    # ---- the claimant replaces its marker atomically (the key never goes empty) -------------------------------
    cb.claim_leased(c, "R1", "marker-R", 1800)
    ok1 = c.replace_if_equal("R1", "marker-R", "VALUE-R")
    ok2 = c.replace_if_equal("R1", "marker-R", "OTHER")
    check("replace_if_equal swaps exactly its own marker for the value (no expiry left) and refuses anything else",
          ok1 and not ok2 and raw.get(name("R1")) == b"VALUE-R" and ttl("R1") == -1)
    cb.end_claim(c, "R1", "marker-R")

    class Spy:
        def __init__(self, inner):
            self.inner, self.ops = inner, []

        def __getattr__(self, a):
            f = getattr(self.inner, a)
            if callable(f):
                def g(*x, **k):
                    self.ops.append(a)
                    return f(*x, **k)
                return g
            return f
    spy = Spy(V.vlm_cache)
    real_cache, V.vlm_cache = V.vlm_cache, spy
    mk2 = V._pending_marker()
    cb.claim_leased(real_cache, "R2", mk2, V.VLM_CLAIM_TTL_S)
    V._store_vlm_output("R2", "THE CAPTION", True, False, mk2)
    V.vlm_cache = real_cache
    cb.end_claim(real_cache, "R2", mk2)
    check("utils_vlm's claimant store issues NO delete (atomic replace) and leaves the value",
          "delete" not in spy.ops and "replace_if_equal" in spy.ops and raw.get(name("R2")) == b"THE CAPTION")

    # ---- 12. caches without leases ---------------------------------------------------------------------------------
    class OldStyle:
        def __init__(self):
            self.calls = []

        def claim(self, key, marker, ttl=None):
            self.calls.append((key, marker, ttl))
            return True
    o = OldStyle()
    r = cb.claim_leased(o, "k", "m", 1800)
    cb.end_claim(o, "k", "m")
    lm = cb.LmdbOverlayCache("vlm", os.path.join(tmp, "lmdb-delta"))
    check("12. without leases: claim_leased = claim(key, marker, max_hold), end_claim a no-op; LMDB claims first-wins",
          r is True and o.calls == [("k", "m", 1800)] and cb.claim_leased(lm, "x", "m1", 300)
          and not cb.claim_leased(lm, "x", "m2", 300))
    cb.end_claim(lm, "x", "m1")
    check("LMDB: replace_if_equal swaps the delta's own marker, refuses anything else",
          lm.replace_if_equal("x", "m1", "val") and not lm.replace_if_equal("x", "m1", "v2") and lm.get("x") == "val")

    # ---- 13. the call sites --------------------------------------------------------------------------------------------
    def src(rel):
        with open(os.path.join(REPO, rel), encoding="utf-8") as f:
            return f.read()
    sites = {"serve/utils_vlm.py": ("claim_leased(vlm_cache, key, marker, VLM_CLAIM_TTL_S)", "end_claim(vlm_cache, key, marker)"),
             "serve/utils_llm.py": ("claim_leased(llm_cache, key, marker, LLM_CLAIM_TTL_S)", "end_claim(llm_cache, key, marker)"),
             "serve/utils_clip.py": ("claim_leased(cache, key, marker, CLAIM_TTL_S)", "end_claim(cache, k, m)"),
             "external/HypotheSAEs/hypothesaes/adiff_sae_cache.py": ("_claim(cache, key, marker)", "_end_claim(cache, key, marker)")}
    bad = []
    for rel, (cl, en) in sites.items():
        t = src(rel)
        # a direct claim outside the SAE module's own _claim helper (whose fallback without AD-Diff is the plain claim)
        direct = re.sub(r"def _claim\(.*?\n\n\n", "", t, flags=re.S)
        if cl not in t or en not in t or re.search(r"\.claim\(key, (marker|_pending_marker\(\))", direct):
            bad.append(rel)
        fin = t[t.index(en) - 400:t.index(en)] if en in t else ""
        if "finally:" not in fin:
            bad.append(rel + " (end not in a finally)")
    print(f"     (call-site findings: {bad})")
    check("13. every claim site claims through the lease and ends it in its finally (VLM, LLM, SigLIP 2, SAE cache)", bad == [])
finally:
    server.send_signal(signal.SIGKILL)
    server.wait(timeout=10)

print(f"{len(PASSED)} checks passed")
