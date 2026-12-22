"""Cache backends behind the repository's cache seam, `open_cache(role, legacy_path)`.

Every cached call -- LLM, VLM and SigLIP 2 responses, caption and image embeddings, ProtoSim prototype activations and
HypotheSAEs' trained SAEs -- goes through `open_cache` and uses the same operations, with the same semantics on every
backend:

    get(key) / get_many(keys)        the stored value, or None on a miss
    put_if_absent(key, value)        FIRST-WRITE-WINS: a present entry is never overwritten
    put_many_if_absent(items)        the same for many entries in one round trip / transaction
    delete(key)                      the only way to invalidate an entry (used by the callers' staleness checks)
    claim / claim_lease / end_claim / put / replace_if_equal
                                     the in-flight claim of a miss, used through claim_leased / end_claim / store_claimed

`bulk_get` / `bulk_put_if_absent` use the bulk operations where a cache has them. Keys are hashed with sha256 before
storage. Values are JSON text that carries its own staleness information (server version and fingerprint, image stats),
checked by the callers (serve/utils_{llm,vlm,clip}.py); a role may also store raw bytes (read with raw=True). Each
process prints the backend it got on its first cached call (`[cache] backend=...`).

Backends (AD_DIFF_CACHE_BACKEND):

"lmdb" (default) -- one writable LMDB environment per role. With no variable set it lives at the role's legacy path
  (serve/global_vars.py: cache/cache_<role> under the working directory). Optionally a read-only base is overlaid:
  reads check the writable delta first, then the base; writes and deletes touch only the delta, so an entry rewritten
  after a failed staleness check shadows the stale base entry. The base is opened without locking and must not change
  while it is in use. LMDB's locking is not safe across machines on a network file system, so every machine needs its
  own delta (the AD_DIFF_CACHE_ROOT layout below gives one per host name).

"valkey" -- one Valkey (or Redis) server shared live by every process, on one machine or across nodes. Writes are SET
  NX, so first-write-wins is enforced by the server; all roles share the server, namespaced by the key prefix
  "<role>:". The server persists by RDB snapshot into <state>/data. A client finds the server through
  <state>/server.json ({"host": ..., "port": ...}) and authenticates with the password in <state>/auth (created with a
  random password on first use). Start a server with

      AD_DIFF_CACHE_BACKEND=valkey AD_DIFF_CACHE_VALKEY_STATE=<state> AD_DIFF_VALKEY_BIN=$(which valkey-server) \\
          python -m serve.cache_backends host

  which launches valkey-server, writes server.json, serves until SIGTERM / SIGINT and then saves the RDB and stops
  (see host_main). A server started by hand works as well: give it --requirepass "$(cat <state>/auth)" and write
  <state>/server.json with the host name the clients reach it by and its port. The clients need the same
  AD_DIFF_CACHE_BACKEND and state directory (a shared file system) and the `redis` Python package.

  The cache is an optimisation, so a Valkey failure never stops a run (a deliberate exception to the repository's
  fail-fast policy): without a reachable server a client computes uncached and drops its writes, with rate-limited
  warnings, and a background thread reconnects as soon as server.json names a server that answers.

Environment variables:
  AD_DIFF_CACHE_BACKEND        "lmdb" (default) | "valkey"
  AD_DIFF_CACHE_ROOT           convenience root: LMDB base $ROOT/base/<role>_cache, LMDB delta
                               $ROOT/deltas/delta-<host name>/<role>_cache, Valkey state $ROOT/valkey
  AD_DIFF_CACHE_BASE           LMDB: read-only base root (<base>/<role>_cache; overrides the ROOT-derived one)
  AD_DIFF_CACHE_DELTA          LMDB: writable root (<delta>/<role>_cache; overrides the ROOT-derived one)
  AD_DIFF_CACHE_VALKEY_STATE   Valkey: the state directory (overrides the ROOT-derived one)
  AD_DIFF_VALKEY_POOL_MAX      Valkey client: connections per process (default 64); a thread that finds them all busy
                               waits for one instead of failing
  AD_DIFF_VALKEY_POOL_WAIT_S   Valkey client: how long it waits before the operation fails and degrades (default 30)
  AD_DIFF_CLAIM_LEASE_S        Valkey client: lifetime of a claim marker, renewed every lease/3 while its claimant works
                               (default 60), so a marker whose claimant died expires within one lease
  AD_DIFF_VALKEY_BIN           host: the valkey-server (or redis-server) binary
  AD_DIFF_CACHE_VALKEY_PORT    host: first port to try (default 6820; the next 19 are tried when it is taken)
  AD_DIFF_CACHE_VALKEY_ADVERTISE_HOST  host: the name written to server.json, i.e. the name the other machines connect
                               by (default socket.gethostname(); set it where that name does not route between nodes)
  AD_DIFF_CACHE_SNAPSHOT_PERIOD  host: seconds between periodic RDB saves (default 1800)
  AD_DIFF_VALKEY_RDBCOMPRESSION  host: "no" (default) | "yes" -- LZF compression of the RDB saves
  AD_DIFF_CACHE_STARTUP_WAIT / AD_DIFF_CACHE_STARTUP_WAIT_MAX  host: floor / cap in seconds of the wait for a starting
                               server to load its RDB (default 20 / 1800; the wait in between scales with the RDB size)
"""

import hashlib
from typing import Optional
import json
import logging
import os
import socket
import subprocess
import threading
import time

import lmdb

BACKENDS = ("lmdb", "valkey")


def advertised_host() -> str:
    """The name written to server.json for a server this process launches -- the name every other process, on this
    machine and on others, connects by: AD_DIFF_CACHE_VALKEY_ADVERTISE_HOST when set, else socket.gethostname(). On a
    cluster whose default host name does not route between nodes, set it to one that does (e.g. the high-speed
    interconnect's name); the server binds 0.0.0.0, and the host pings it through this name before announcing it."""
    return os.environ.get("AD_DIFF_CACHE_VALKEY_ADVERTISE_HOST") or socket.gethostname()


GUARDIAN_PERIOD = 5.0              # guardian loop period (seconds)
PING_FAILURES_TO_DEGRADE = 3       # consecutive failed liveness PINGs (socket timeout 3 s, one per period) before a
                                   # connected client treats the server as gone
WARN_PERIOD = 30.0                 # rate limit for degraded-mode warnings
SERVER_STARTUP_WAIT = float(os.environ.get("AD_DIFF_CACHE_STARTUP_WAIT", "20.0"))
                                   # FLOOR of how long the host waits for a starting server to answer PING. The real
                                   # deadline scales with the RDB size (_startup_deadline): a server cannot answer while
                                   # it loads its RDB, and the load time grows with the cache.
SERVER_STARTUP_WAIT_MAX = float(os.environ.get("AD_DIFF_CACHE_STARTUP_WAIT_MAX", "1800.0"))
                                   # hard cap, so a corrupt RDB cannot hang the host. Nothing bounds the cache's size
                                   # (SET NX without expiry, no maxmemory), so a very large cache needs a larger cap.
RDB_LOAD_BYTES_PER_SEC = 1.0e8     # a deliberately pessimistic RDB load rate for _startup_deadline

# RDB snapshot interval. A save rewrites the WHOLE dataset, so its cost grows with the cache, not with the changes, and
# with many writers any change-count threshold is crossed within seconds: the interval is what sets the I/O rate (hence
# "<period> 1"). A longer interval loses more recent writes when a server dies without its final save; a lost entry is
# only a re-query.
SNAPSHOT_PERIOD = float(os.environ.get("AD_DIFF_CACHE_SNAPSHOT_PERIOD", 1800.0))


def _env_number(name, default, cast, minimum):
    """An env knob read once at import; garbage or a value below `minimum` fails loudly (fail fast, never a silent default)."""
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        value = cast(raw)
    except ValueError:
        raise ValueError(f"{name}={raw!r} is not a {cast.__name__}") from None
    if value < minimum:
        raise ValueError(f"{name}={raw!r} must be >= {minimum}")
    return value


def _env_choice(name, default, choices):
    """A string env knob read once at import; anything outside `choices` fails loudly (fail fast, never a silent default)."""
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    if raw not in choices:
        raise ValueError(f"{name}={raw!r} must be one of {list(choices)}")
    return raw


# A server launched by host_main saves its RDB WITHOUT LZF compression by default: a save is single-threaded and
# CPU-bound on LZF (about 4x slower), while the cached values barely compress (base64 float vectors +0.7 % uncompressed,
# caption text +36 %). An RDB of either kind loads under either setting.
VALKEY_RDBCOMPRESSION = _env_choice("AD_DIFF_VALKEY_RDBCOMPRESSION", "no", ("yes", "no"))

# The shared client's connection pool BLOCKS when full: a thread waits for a free connection (commands take about a
# millisecond) instead of failing with "Too many connections", which would degrade the whole process to uncached
# computation and skip the store or release of claims it holds. Only a wait longer than VALKEY_POOL_WAIT_S fails.
VALKEY_POOL_MAX = _env_number("AD_DIFF_VALKEY_POOL_MAX", 64, int, 1)
VALKEY_POOL_WAIT_S = _env_number("AD_DIFF_VALKEY_POOL_WAIT_S", 30.0, float, 0.1)
# A claim (the pending marker of an in-flight miss) is a SHORT lease that the claimant's process renews while it works.
# A marker whose claimant stopped renewing -- its store or release was skipped, its process was killed -- expires within
# one lease, so a waiter loses at most CLAIM_LEASE_S.
CLAIM_LEASE_S = _env_number("AD_DIFF_CLAIM_LEASE_S", 60, int, 2)


def hash_key(key) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def _atomic_write(path: str, data: str):
    tmp = f"{path}.tmp.{os.getpid()}.{threading.get_ident()}"
    with open(tmp, "w") as f:
        f.write(data)
    os.replace(tmp, path)  # atomic within a directory on POSIX


# --------------------------------------------------------------------------------------
# LMDB overlay backend
# --------------------------------------------------------------------------------------

def _as_bytes(value) -> bytes:
    """A value as stored: bytes pass through as given (binary formats, e.g. HypotheSAEs' float32 caption embeddings);
    text is UTF-8."""
    return bytes(value) if isinstance(value, (bytes, bytearray, memoryview)) else value.encode()


_UNDECODABLE_WARNED: set = set()


def _text_or_miss(value, role: str):
    """A stored value for the TEXT API (get / get_many without raw). A binary value read through it is a MISS for that
    one key -- never an exception and never a degraded Valkey client, so a reader that does not know a binary format is
    not taken down by it. Binary values live under their own keys, so this is a guard, not a code path any caller uses."""
    if value is None:
        return None
    try:
        return value.decode()
    except UnicodeDecodeError:
        if role not in _UNDECODABLE_WARNED:
            _UNDECODABLE_WARNED.add(role)
            logging.warning("cache role %s: a binary value read through the text API counts as a miss (read it with "
                            "raw=True)", role)
        return None


class LmdbOverlayCache:
    """Immutable read-only base (optional) + writable delta. See module docstring."""

    def __init__(self, role: str, delta_path: str, base_path: str = None):
        self.role = role
        os.makedirs(delta_path, exist_ok=True)
        self._delta = lmdb.open(delta_path, map_size=int(1e11))
        self._base = None
        if base_path:
            if not os.path.isdir(base_path):
                # Fail fast: a configured-but-missing base is a setup mistake, and silently
                # running cold would waste exactly the compute the base exists to save.
                raise FileNotFoundError(
                    f"cache base for role {role!r} configured but not found: {base_path}"
                )
            # lock=False: the base is immutable while it is in use (nothing writes it), so LMDB's
            # locking -- the part that is genuinely unsafe on networked filesystems -- is not
            # needed; reading an immutable file via mmap is safe anywhere.
            self._base = lmdb.open(base_path, readonly=True, lock=False)

    def get(self, key: str, raw: bool = False):
        """The value (text; raw=True: the stored bytes) or None."""
        hashed = hash_key(key).encode()
        with self._delta.begin() as txn:
            value = txn.get(hashed)
        if value is None and self._base is not None:
            with self._base.begin() as txn:
                value = txn.get(hashed)
        if raw:
            return bytes(value) if value is not None else None
        return _text_or_miss(value, self.role)

    def get_many(self, keys, raw: bool = False):
        """Values for `keys` in order (None = miss), one read transaction per environment; raw=True: bytes."""
        hashed = [hash_key(k).encode() for k in keys]
        with self._delta.begin() as txn:
            values = [txn.get(h) for h in hashed]
        if self._base is not None and any(v is None for v in values):
            with self._base.begin() as txn:
                values = [v if v is not None else txn.get(h) for v, h in zip(values, hashed)]
        if raw:
            return [bytes(v) if v is not None else None for v in values]
        return [_text_or_miss(v, self.role) for v in values]

    def claim(self, key: str, marker: str, ttl: Optional[int] = None) -> bool:
        """Write `marker` under `key` only if the delta has nothing there: True = this process does the work, False =
        another one already claimed it. LMDB has no expiry; a stale marker is outwaited by the reader."""
        with self._delta.begin(write=True) as txn:
            return bool(txn.put(hash_key(key).encode(), _as_bytes(marker), overwrite=False))

    def put(self, key: str, value: str):
        """Unconditional write (the claimant replacing its own marker by the value)."""
        with self._delta.begin(write=True) as txn:
            txn.put(hash_key(key).encode(), _as_bytes(value), overwrite=True)

    def replace_if_equal(self, key: str, expected, value) -> bool:
        """Write `value` only if the delta holds exactly `expected` (the claimant's own marker), in ONE transaction."""
        h = hash_key(key).encode()
        with self._delta.begin(write=True) as txn:
            if txn.get(h) != _as_bytes(expected):
                return False
            txn.put(h, _as_bytes(value), overwrite=True)
            return True

    def put_if_absent(self, key: str, value: str):
        # First-write-wins within the delta. A key present only in the base is deliberately
        # NOT checked here: normal saves only happen after a miss (base hit => no save), and a
        # save after a staleness invalidation MUST land even though the base still holds the
        # stale bytes -- the delta entry then shadows it (delta-first reads).
        with self._delta.begin(write=True) as txn:
            txn.put(hash_key(key).encode(), _as_bytes(value), overwrite=False)

    def put_many_if_absent(self, items) -> int:
        """put_if_absent for every (key, value) in `items` in ONE write transaction (one commit, one fsync, instead of one
        per key). First-write-wins per key; returns how many landed."""
        n = 0
        with self._delta.begin(write=True) as txn:
            for key, value in items:
                if txn.put(hash_key(key).encode(), _as_bytes(value), overwrite=False):
                    n += 1
        return n

    def delete(self, key: str):
        with self._delta.begin(write=True) as txn:
            txn.delete(hash_key(key).encode())


# --------------------------------------------------------------------------------------
# Valkey backend
# --------------------------------------------------------------------------------------

class ValkeyCache:
    """Valkey/Redis-backed cache that degrades loudly instead of failing (module docstring).

    One connection pool, one guardian thread and one lease renewer are shared by all role instances of a process (the
    roles share one server, namespaced by key prefix)."""

    _lock = threading.RLock()
    _client = None            # shared redis client (None while degraded/unconnected)
    _ping_failures = 0        # consecutive failed liveness PINGs of the guardian
    _guardian = None          # the background thread
    _state_dir = None         # SET ONCE PER PROCESS, with no reset path: it names the process's ONE server (server.json,
                              # auth, the RDB and the logs hang off it), and the role-prefix namespacing assumes one
                              # keyspace. A second, different state dir in one process raises in _init_state.
    _degraded_since = None    # timestamp of first failure of the current outage, or None
    _last_warn = 0.0
    _degraded_ops = 0
    _last_connect_error = None  # why the last _try_connect failed: tells "still loading its RDB" from "dead port"
    _leases = {}              # (key name, marker bytes) -> monotonic time after which it is no longer renewed
    _lease_lock = threading.Lock()
    _renewer = None           # the lease-renewing thread of THIS process (None until the first leased claim)
    _renewer_pid = None       # the pid that started it; a forked child starts its own and drops inherited leases

    def __init__(self, role: str, state_dir: str):
        self.role = role
        cls = ValkeyCache
        with cls._lock:
            cls._init_state(state_dir)
            if cls._guardian is None:
                cls._guardian = threading.Thread(
                    target=cls._guardian_loop, name="valkey-cache-guardian", daemon=True)
                cls._guardian.start()
            # Connect NOW, not when the guardian next wakes: until then get() would return a miss and put_if_absent()
            # would drop the write, which a short-lived process (one that touches its cache right away) would never
            # notice. If this fails, the guardian carries on as usual.
            if cls._client is None:
                info = cls._read_server_json()
                if info is not None:
                    cls._try_connect(info)
                if cls._client is None and cls._degraded_since is None:
                    # Enter degraded state explicitly, so the very first skipped operation is
                    # counted and warned about rather than passing for normal.
                    cls._degraded_since = time.monotonic()
                    logging.warning(
                        "valkey cache: no server reachable at startup (%s) -- operations are computed uncached and "
                        "NOT stored until the guardian connects.",
                        "no server.json" if info is None else
                        f"{info.get('host')}:{info.get('port')} did not answer")

    @classmethod
    def _init_state(cls, state_dir: str):
        with cls._lock:
            if cls._state_dir is None:
                cls._state_dir = state_dir
                os.makedirs(os.path.join(state_dir, "data"), exist_ok=True)
                os.makedirs(os.path.join(state_dir, "logs"), exist_ok=True)
            elif cls._state_dir != state_dir:
                raise ValueError(
                    f"conflicting valkey state dirs in one process: {cls._state_dir} vs {state_dir}"
                )

    # ---- the cache operations (never raise, never block beyond one failed call) ----

    def get(self, key: str, raw: bool = False):
        client = self._healthy_client()
        if client is None:
            return None  # degraded: behave as a miss
        try:
            value = client.get(f"{self.role}:{hash_key(key)}")
        except Exception as e:
            self._mark_degraded(e)
            return None
        if raw:
            return bytes(value) if value is not None else None      # the stored bytes
        return _text_or_miss(value, self.role)                      # outside the try: a binary value is a miss, not a fault

    MGET_CHUNK = 500   # keys per MGET: one round trip per chunk instead of one per key

    def get_many(self, keys, raw: bool = False):
        """Values for `keys` in order (None = miss) via MGET in chunks; degraded or failing -> all misses, as get(). raw=True:
        bytes."""
        client = self._healthy_client()
        if client is None:
            return [None] * len(keys)
        names = [f"{self.role}:{hash_key(k)}" for k in keys]
        values = []
        try:
            for start in range(0, len(names), self.MGET_CHUNK):
                values.extend(client.mget(names[start:start + self.MGET_CHUNK]))
        except Exception as e:
            self._mark_degraded(e)
            return [None] * len(keys)
        if raw:
            return [bytes(v) if v is not None else None for v in values]
        return [_text_or_miss(v, self.role) for v in values]

    def claim(self, key: str, marker: str, ttl: Optional[int] = None) -> bool:
        """SET NX (with expiry) of a pending marker: True = this process does the work. Degraded: True, since nobody can
        coordinate and the work has to happen anyway."""
        client = self._healthy_client()
        if client is None:
            return True
        try:
            return bool(client.set(f"{self.role}:{hash_key(key)}", _as_bytes(marker), nx=True, ex=ttl))
        except Exception as e:
            self._mark_degraded(e)
            return True

    # ---- leased claims ----
    # Renew only while the key still holds OUR marker: one atomic GET + compare + EXPIRE on the server. A stored value (no
    # TTL) or another worker's marker under the key is never touched, so a renewal can never put an expiry on a cache entry.
    _RENEW_LUA = ("if redis.call('GET', KEYS[1]) == ARGV[1] then "
                  "return redis.call('EXPIRE', KEYS[1], ARGV[2]) else return 0 end")

    def claim_lease(self, key: str, marker: str, max_hold_s: float) -> bool:
        """SET NX of `marker` with a CLAIM_LEASE_S expiry, renewed by this process until end_claim() or for at most
        max_hold_s. True = this process does the work. Degraded: True and no lease, as claim()."""
        client = self._healthy_client()
        if client is None:
            return True
        name, m = f"{self.role}:{hash_key(key)}", _as_bytes(marker)
        try:
            ok = bool(client.set(name, m, nx=True, ex=CLAIM_LEASE_S))
        except Exception as e:
            self._mark_degraded(e)
            return True
        if ok:
            ValkeyCache._lease_add(name, m, max_hold_s)
        return ok

    def end_claim(self, key: str, marker: str) -> None:
        """Stop renewing this claim. Called by the claimant on EVERY exit, stored or not: a marker its store or release
        left behind (a skipped write while degraded) then expires within one lease."""
        with ValkeyCache._lease_lock:
            ValkeyCache._leases.pop((f"{self.role}:{hash_key(key)}", _as_bytes(marker)), None)

    @classmethod
    def _lease_add(cls, name, marker, max_hold_s):
        with cls._lease_lock:
            if cls._renewer_pid != os.getpid():
                cls._leases = {}      # a forked child: the parent's claims are the parent's to renew
                cls._renewer = None
            cls._leases[(name, marker)] = time.monotonic() + float(max_hold_s)
            if cls._renewer is None or not cls._renewer.is_alive():
                cls._renewer = threading.Thread(target=cls._renew_loop, name="valkey-claim-renewer", daemon=True)
                cls._renewer_pid = os.getpid()
                cls._renewer.start()

    @classmethod
    def _renew_loop(cls):
        while True:
            time.sleep(CLAIM_LEASE_S / 3.0)
            try:
                cls._renew_once()
            except Exception as e:      # never let the renewer die: a dead renewer would let every live claim lapse
                logging.warning(f"valkey claim renewer: {type(e).__name__}: {e}")

    @classmethod
    def _renew_once(cls, now=None) -> int:
        """One renewal pass over this process's live claims (one pipeline per PIPELINE_CHUNK). Drops a claim past its max
        hold (it then lapses within a lease) and a claim whose key no longer holds its marker (stored, released, lapsed or
        re-claimed). -> how many were renewed."""
        now = time.monotonic() if now is None else now
        with cls._lease_lock:
            items = list(cls._leases.items())
        live = []
        for k, deadline in items:
            if now >= deadline:
                with cls._lease_lock:
                    cls._leases.pop(k, None)
                logging.warning(f"valkey claim {k[0]} held past its max hold; no longer renewed, it lapses within "
                                f"{CLAIM_LEASE_S} s")
            else:
                live.append(k)
        if not live:
            return 0
        with cls._lock:
            client = cls._client      # read directly: a renewal pass is not a cache operation to count as skipped
        if client is None:
            return 0                  # degraded: the markers lapse unless the connection returns within the lease
        renewed = 0
        try:
            for start in range(0, len(live), cls.PIPELINE_CHUNK):
                chunk = live[start:start + cls.PIPELINE_CHUNK]
                pipe = client.pipeline(transaction=False)
                for name, marker in chunk:
                    pipe.eval(cls._RENEW_LUA, 1, name, marker, CLAIM_LEASE_S)
                for k, r in zip(chunk, pipe.execute()):
                    if r:
                        renewed += 1
                    else:
                        with cls._lease_lock:
                            cls._leases.pop(k, None)
        except Exception as e:
            cls._mark_degraded(e)
        return renewed

    def put(self, key: str, value: str):
        """Unconditional write (the claimant replacing its own marker by the value)."""
        client = self._healthy_client()
        if client is None:
            return
        try:
            client.set(f"{self.role}:{hash_key(key)}", _as_bytes(value))
        except Exception as e:
            self._mark_degraded(e)

    _REPLACE_LUA = ("if redis.call('GET', KEYS[1]) == ARGV[1] then redis.call('SET', KEYS[1], ARGV[2]) return 1 "
                    "else return 0 end")

    def replace_if_equal(self, key: str, expected, value) -> bool:
        """SET `value` (no expiry) only if the key holds exactly `expected`, atomically on the server, so a waiter polling
        the key never finds it empty between the claimant's marker and its value. Degraded or failing: False (the caller
        falls back to delete + put_if_absent)."""
        client = self._healthy_client()
        if client is None:
            return False
        try:
            return bool(client.eval(self._REPLACE_LUA, 1, f"{self.role}:{hash_key(key)}", _as_bytes(expected), _as_bytes(value)))
        except Exception as e:
            self._mark_degraded(e)
            return False

    def put_if_absent(self, key: str, value: str):
        client = self._healthy_client()
        if client is None:
            return  # degraded: drop the write (recomputable)
        try:
            client.set(f"{self.role}:{hash_key(key)}", _as_bytes(value), nx=True)
        except Exception as e:
            self._mark_degraded(e)

    PIPELINE_CHUNK = 500   # SET NX per pipeline: one round trip per chunk instead of one per key, as MGET_CHUNK for reads

    def put_many_if_absent(self, items) -> int:
        """SET NX for every (key, value) through pipelines of PIPELINE_CHUNK. Degraded or failing -> the remaining writes
        are dropped (recomputable), as put_if_absent. Returns how many landed (an existing key answers None)."""
        client = self._healthy_client()
        if client is None:
            return 0
        items = list(items)
        n = 0
        try:
            for start in range(0, len(items), self.PIPELINE_CHUNK):
                pipe = client.pipeline(transaction=False)
                for key, value in items[start:start + self.PIPELINE_CHUNK]:
                    pipe.set(f"{self.role}:{hash_key(key)}", _as_bytes(value), nx=True)
                n += sum(1 for r in pipe.execute() if r)
        except Exception as e:
            self._mark_degraded(e)
        return n

    def delete(self, key: str):
        client = self._healthy_client()
        if client is None:
            return
        try:
            client.delete(f"{self.role}:{hash_key(key)}")
        except Exception as e:
            self._mark_degraded(e)

    # ---- degradation bookkeeping ----

    @classmethod
    def _healthy_client(cls):
        with cls._lock:
            if cls._client is None:
                # "Never connected" counts as degraded as well as "lost the connection": in both, this operation is not
                # being cached, and both are counted and warned about.
                if cls._degraded_since is None:
                    cls._degraded_since = time.monotonic()
                cls._degraded_ops += 1
                now = time.monotonic()
                if now - cls._last_warn > WARN_PERIOD:
                    cls._last_warn = now
                    logging.warning(
                        f"valkey cache DEGRADED for {now - cls._degraded_since:.0f}s -- computing "
                        f"uncached ({cls._degraded_ops} operations skipped so far); the guardian "
                        f"reconnects as soon as server.json names a server that answers."
                    )
            return cls._client

    @classmethod
    def _mark_degraded(cls, exc):
        with cls._lock:
            if cls._client is not None:
                logging.warning(f"valkey cache connection lost ({exc}) -- degrading to uncached "
                                f"computation; the guardian will reconnect.")
                cls._client = None
            if cls._degraded_since is None:
                cls._degraded_since = time.monotonic()

    # ---- state files ----

    @classmethod
    def _server_json_path(cls):
        return os.path.join(cls._state_dir, "server.json")

    @classmethod
    def _read_server_json(cls):
        try:
            with open(cls._server_json_path()) as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            return None

    @classmethod
    def _password(cls):
        path = os.path.join(cls._state_dir, "auth")
        try:
            with open(path) as f:
                return f.read().strip()
        except FileNotFoundError:
            password = hashlib.sha256(os.urandom(32)).hexdigest()
            tmp = f"{path}.tmp.{os.getpid()}"
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w") as f:
                f.write(password)
            try:
                os.link(tmp, path)  # first creator wins; losers reread
            except FileExistsError:
                pass
            finally:
                os.unlink(tmp)
            with open(path) as f:
                return f.read().strip()

    # ---- guardian: liveness and reconnection ----

    @classmethod
    def _guardian_loop(cls):
        while True:
            try:
                cls._guardian_step()
            except Exception as e:  # the guardian must survive anything
                logging.warning(f"valkey guardian: cycle failed ({type(e).__name__}: {e})")
            time.sleep(GUARDIAN_PERIOD)

    @classmethod
    def _probe_liveness(cls) -> None:
        """PING a connected client once per guardian period and degrade after PING_FAILURES_TO_DEGRADE consecutive
        failures, so a process that performs no cache operation for a while still notices a server that went away. A
        single failure is tolerated: a slow server is not a lost one."""
        with cls._lock:
            client = cls._client
        if client is None:
            cls._ping_failures = 0
            return
        try:
            client.ping()
            cls._ping_failures = 0
        except Exception as e:
            cls._ping_failures += 1
            if cls._ping_failures >= PING_FAILURES_TO_DEGRADE:
                cls._ping_failures = 0
                cls._mark_degraded(f"{type(e).__name__}: {e} ({PING_FAILURES_TO_DEGRADE} liveness pings failed)")
            else:
                logging.warning(f"valkey guardian: liveness ping failed ({type(e).__name__}: {e}), "
                                f"{cls._ping_failures} of {PING_FAILURES_TO_DEGRADE} before the server counts as gone.")

    @classmethod
    def _guardian_step(cls):
        cls._probe_liveness()
        with cls._lock:
            healthy = cls._client is not None
        if healthy:
            return
        info = cls._read_server_json()
        if info is not None:
            cls._try_connect(info)

    @classmethod
    def _try_connect(cls, info):
        try:
            import redis  # valkey is protocol-compatible; the redis client drives both
        except ImportError:
            logging.warning("valkey backend selected but the 'redis' python package is not "
                            "installed -- cache stays degraded.")
            return False
        # Probe once WITHOUT retries first: redis-py retries a refused connect with backoff (seconds), and a guardian
        # cycle usually probes the address of a server that is gone. The client that serves the cache operations below
        # keeps the library's retry policy.
        probe = None
        try:
            probe = cls._probe(info["host"], info["port"])
            probe.ping()
        except Exception as e:
            cls._last_connect_error = e
            return False
        finally:
            if probe is not None:
                try:
                    probe.close()
                except Exception:
                    pass
        try:
            client = cls._pooled_client(redis, info["host"], info["port"])
            client.ping()
        except Exception as e:
            # Remembered rather than raised: the host polls this in a loop and needs to know
            # whether the server is still loading (keep waiting) or unreachable (move on).
            cls._last_connect_error = e
            return False
        cls._last_connect_error = None
        with cls._lock:
            cls._client = client
            if cls._degraded_since is not None:
                logging.warning(
                    f"valkey cache RESTORED ({info['host']}:{info['port']}) after "
                    f"{time.monotonic() - cls._degraded_since:.0f}s degraded; "
                    f"{cls._degraded_ops} operations ran uncached.")
            cls._degraded_since = None
            cls._degraded_ops = 0
        return True

    @classmethod
    def _pooled_client(cls, redis, host, port):
        """The client for the cache operations, on a BLOCKING pool of VALKEY_POOL_MAX connections (wait
        VALKEY_POOL_WAIT_S). The connection settings are exactly those redis.Redis(...) builds for these arguments --
        read from a plain client, which opens no connection -- so the library's retry policy and everything else stay as
        they are; only the pool differs. protocol=2: RESP2 works on every Valkey/Redis version."""
        plain = redis.Redis(host=host, port=int(port), password=cls._password(), socket_timeout=3,
                            socket_connect_timeout=3, protocol=2)
        pool = redis.BlockingConnectionPool(connection_class=plain.connection_pool.connection_class,
                                            max_connections=VALKEY_POOL_MAX, timeout=VALKEY_POOL_WAIT_S,
                                            **plain.connection_pool.connection_kwargs)
        return redis.Redis(connection_pool=pool)

    @classmethod
    def _probe(cls, host, port, socket_timeout: float = 3):
        """A one-shot client for probes and SHUTDOWN: NO retries (redis-py's default retries a refused or dropped
        connection with backoff, which would make a probe of a dead address block for seconds)."""
        import redis
        kw = dict(host=host, port=int(port), password=cls._password(), socket_timeout=socket_timeout,
                  socket_connect_timeout=3, protocol=2)
        try:
            from redis.backoff import NoBackoff
            from redis.retry import Retry
            kw["retry"] = Retry(NoBackoff(), 0)
        except ImportError:
            pass
        return redis.Redis(**kw)

    @classmethod
    def _answers(cls, info) -> bool:
        """Whether the server a server.json entry names answers PING (with this state's password)."""
        c = None
        try:
            c = cls._probe(info["host"], info["port"])
            return bool(c.ping())
        except Exception:
            return False
        finally:
            if c is not None:
                try:
                    c.close()
                except Exception:
                    pass

    # ---- hosting a server (host_main) ----

    @classmethod
    def _startup_deadline(cls):
        """Seconds to wait for a freshly started server, scaled to the RDB it has to load.

        A server cannot answer PING while it replays dump.rdb, and that load is O(cache size), so any constant here
        expires once the cache outgrows it. Derived from the file it is about to read, floored at SERVER_STARTUP_WAIT
        (an empty state dir) and capped at SERVER_STARTUP_WAIT_MAX.
        """
        try:
            size = os.path.getsize(os.path.join(cls._state_dir, "data", "dump.rdb"))
        except OSError:
            size = 0
        want = (size / RDB_LOAD_BYTES_PER_SEC) * 1.5
        return min(max(SERVER_STARTUP_WAIT, want), SERVER_STARTUP_WAIT_MAX)

    @classmethod
    def _is_loading(cls, exc) -> bool:
        """True when the server answered, but only to say it is still loading its dataset: the process is alive and
        making progress, as opposed to a dead port or a wrong password, so the host keeps waiting."""
        try:
            import redis
            if isinstance(exc, redis.exceptions.BusyLoadingError):
                return True
        except ImportError:
            pass
        return "LOADING" in str(exc).upper()

    @classmethod
    def _server_pid(cls):
        """The pid the connected server reports, or None if it cannot be read."""
        client = cls._client
        if client is None:
            return None
        try:
            return int(client.info("server")["process_id"])
        except Exception:
            return None

    @classmethod
    def _launch_server(cls, binary: str):
        """Start `binary` on the first free port from AD_DIFF_CACHE_VALKEY_PORT, wait until it has loaded its RDB and
        answers, then write server.json. -> (Popen, host, port). Raises RuntimeError when no port gives a healthy server."""
        host = advertised_host()
        if host != socket.gethostname():
            try:                                   # an override that resolves nowhere would be advertised to everyone
                socket.getaddrinfo(host, None)
            except OSError as e:
                raise RuntimeError(f"AD_DIFF_CACHE_VALKEY_ADVERTISE_HOST={host!r} does not resolve ({e})") from None
        base_port = int(os.environ.get("AD_DIFF_CACHE_VALKEY_PORT", 6820))
        password = cls._password()
        rdb_dir = os.path.join(cls._state_dir, "data")
        for port in range(base_port, base_port + 20):
            log_path = os.path.join(cls._state_dir, "logs", f"server-{port}.log")
            with open(log_path, "ab") as log_f:
                # start_new_session: a Ctrl-C in the host's terminal reaches the host (which saves and stops the server),
                # not the server itself.
                proc = subprocess.Popen(
                    [binary, "--port", str(port), "--bind", "0.0.0.0",
                     "--protected-mode", "no", "--requirepass", password,
                     "--dir", rdb_dir,
                     "--dbfilename", "dump.rdb",
                     "--save", str(int(SNAPSHOT_PERIOD)), "1",
                     "--rdbcompression", VALKEY_RDBCOMPRESSION,
                     "--appendonly", "no", "--daemonize", "no"],
                    stdout=log_f, stderr=log_f, start_new_session=True,
                )
            budget = cls._startup_deadline()
            deadline = time.monotonic() + budget
            hard_deadline = time.monotonic() + SERVER_STARTUP_WAIT_MAX
            announced_loading = False
            info = {"host": host, "port": port}
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    break  # died (port in use, bad binary, ...) -> try next port
                # A server that answers -LOADING is alive and working; keep waiting while it says so, up to the hard cap.
                if cls._is_loading(cls._last_connect_error) and time.monotonic() < hard_deadline:
                    deadline = min(time.monotonic() + budget, hard_deadline)
                    if not announced_loading:
                        logging.warning(f"valkey host: server at {host}:{port} is still loading its RDB; waiting "
                                        f"(budget {budget:.0f}s, cap {SERVER_STARTUP_WAIT_MAX:.0f}s).")
                        announced_loading = True
                if cls._try_connect(info):
                    # Reaching SOMETHING on host:port is not proof that it is the process just spawned: for the few ms
                    # before a server that failed to bind exits, the port may answer for another one. The Popen'd process
                    # IS the server (no shell, --daemonize no), so its pid is what a healthy server reports back.
                    server_pid = cls._server_pid()
                    if server_pid is not None and server_pid != proc.pid:
                        if proc.poll() is None:
                            proc.terminate()
                        with cls._lock:
                            cls._client = None
                        raise RuntimeError(f"another server with this state's password (pid {server_pid}) answers on "
                                           f"{host}:{port}; stop it first")
                    _atomic_write(cls._server_json_path(),
                                  json.dumps({"host": host, "port": port, "pid": proc.pid, "ts": time.time()}))
                    logging.warning(f"valkey host: server at {host}:{port} (pid {proc.pid}, RDB dir {rdb_dir}, "
                                    f"rdbcompression={VALKEY_RDBCOMPRESSION}) announced in {cls._server_json_path()}.")
                    return proc, host, port
                time.sleep(1.0)
            if proc.poll() is None:
                proc.terminate()  # came up but never answered: don't leak it
        raise RuntimeError(f"could not start a healthy server on ports {base_port}-{base_port + 19} (see the logs in "
                           f"{os.path.join(cls._state_dir, 'logs')})")


# --------------------------------------------------------------------------------------
# Factory and helpers
# --------------------------------------------------------------------------------------

_ANNOUNCED = False


def _announce(description: str):
    """Print, once per process, which backend the environment selected. The backend is an environment decision, not a
    code decision, so every run says in its own log which one it got. print, not logging.info: the root logger is not
    configured at INFO in every entry point."""
    global _ANNOUNCED
    if _ANNOUNCED:
        return
    _ANNOUNCED = True
    print(f"[cache] {description}", flush=True)


def valkey_state_dir() -> str:
    state = os.environ.get("AD_DIFF_CACHE_VALKEY_STATE") or (
        os.path.join(os.environ["AD_DIFF_CACHE_ROOT"], "valkey") if os.environ.get("AD_DIFF_CACHE_ROOT") else None)
    if not state:
        raise ValueError("valkey backend needs AD_DIFF_CACHE_VALKEY_STATE or AD_DIFF_CACHE_ROOT")
    return state


def _get_raw(cache, key):
    """One value as bytes: get(raw=True), or the text of a cache without that argument (a test double) as UTF-8."""
    try:
        return cache.get(key, raw=True)
    except TypeError:
        v = cache.get(key)
        return v.encode() if isinstance(v, str) else v


def claim_leased(cache, key: str, marker: str, max_hold_s: float) -> bool:
    """Claim `key` for this process (the pending marker of an in-flight miss). On Valkey a CLAIM_LEASE_S marker renewed
    until end_claim() (or for max_hold_s); on any other cache -- LMDB, which has no expiry, and test doubles -- the plain
    claim(key, marker, max_hold_s). The claimant MUST call end_claim() on every exit, stored or not."""
    lease = getattr(cache, "claim_lease", None)
    if lease is None:
        return bool(cache.claim(key, marker, max_hold_s))
    return bool(lease(key, marker, max_hold_s))


def end_claim(cache, key: str, marker) -> None:
    """The claimant is done with `key` (no-op without a lease, and for marker None)."""
    end = getattr(cache, "end_claim", None)
    if end is not None and marker is not None:
        end(key, marker)


def store_claimed(cache, key: str, expected, value) -> None:
    """Replace the marker `expected` that this process observed under `key` by `value`. Atomic where the cache can
    (replace_if_equal: Valkey, LMDB), so a waiter never finds the key empty; when it cannot (a test double), or the key no
    longer holds `expected`: delete it if it still holds `expected`, then put-if-absent (first-write-wins)."""
    rep = getattr(cache, "replace_if_equal", None)
    if rep is not None and rep(key, expected, value):
        return
    if cache.get(key) == expected:
        cache.delete(key)
    cache.put_if_absent(key, value)


def bulk_get(cache, keys, raw: bool = False):
    """Values for `keys` in order: get_many when the cache has it (one MGET per 500 keys on Valkey, one read transaction on
    LMDB), else one get per key (a test double without it). raw=True: the stored bytes."""
    keys = list(keys)
    getter = getattr(cache, "get_many", None)
    if getter is None:
        return [_get_raw(cache, k) for k in keys] if raw else [cache.get(k) for k in keys]
    if not raw:
        return list(getter(keys))
    try:
        return list(getter(keys, raw=True))
    except TypeError:
        return [_get_raw(cache, k) for k in keys]


def bulk_put_if_absent(cache, items) -> int:
    """First-write-wins for every (key, value): put_many_if_absent when the cache has it (one SET NX pipeline per 500 on
    Valkey, one write transaction on LMDB), else one put_if_absent per item. Returns how many landed when the backend
    reports it, else len(items)."""
    items = list(items)
    putter = getattr(cache, "put_many_if_absent", None)
    if putter is not None:
        return int(putter(items))
    for key, value in items:
        cache.put_if_absent(key, value)
    return len(items)


def open_cache(role: str, legacy_path: str):
    """Open the cache for a role ("llm" | "vlm" | "clip" | "emb" | "emb_img" | "proto_act" | "sae").

    legacy_path is the role's single-LMDB location (from serve/global_vars.py); with no AD_DIFF_CACHE_* environment
    configured, the cache is a single writable LMDB there, no base, no server.
    """
    backend = os.environ.get("AD_DIFF_CACHE_BACKEND", "lmdb")
    if backend not in BACKENDS:
        raise ValueError(f"AD_DIFF_CACHE_BACKEND must be one of {BACKENDS}, got {backend!r}")
    root = os.environ.get("AD_DIFF_CACHE_ROOT")
    if backend == "valkey":
        state = valkey_state_dir()
        _announce(f"backend=valkey state={state} (one shared server; all roles share it, namespaced by key prefix)")
        return ValkeyCache(role, state)
    base_root = os.environ.get("AD_DIFF_CACHE_BASE") or (
        os.path.join(root, "base") if root else None)
    delta_root = os.environ.get("AD_DIFF_CACHE_DELTA") or (
        os.path.join(root, "deltas", f"delta-{socket.gethostname()}") if root else None)
    dirname = f"{role}_cache"
    base = os.path.join(base_root, dirname) if base_root else None
    if base is not None and not os.path.isdir(base):
        # A base root may predate a newly-added role: treat a missing per-role dir inside an EXISTING base root as
        # "no base for this role" rather than a setup error, but an entirely missing base root still fails fast (see
        # LmdbOverlayCache).
        if os.path.isdir(base_root):
            base = None
        # else: LmdbOverlayCache raises FileNotFoundError with the helpful message
    delta = os.path.join(delta_root, dirname) if delta_root else legacy_path
    if delta_root or base_root:
        _announce(f"backend=lmdb base_root={base_root or '-'} delta_root={delta_root or os.path.dirname(legacy_path)} "
                  f"(read-only base overlaid by a writable delta)")
    else:
        _announce(f"backend=lmdb path={legacy_path} (no AD_DIFF_CACHE_* set: one local LMDB per role)")
    return LmdbOverlayCache(role, delta, base)


# ----------------------------------------------------------------------------------------------------------------
# `python -m serve.cache_backends host`: host the Valkey server in the foreground
# ----------------------------------------------------------------------------------------------------------------

def host_main(argv=None) -> int:
    """Host the Valkey cache server in the foreground: `python -m serve.cache_backends host`.

    Needs AD_DIFF_CACHE_BACKEND=valkey, a state directory (AD_DIFF_CACHE_VALKEY_STATE or AD_DIFF_CACHE_ROOT) and
    AD_DIFF_VALKEY_BIN. Launches the server on the first free port from AD_DIFF_CACHE_VALKEY_PORT (default 6820), bound
    to all interfaces with the password in <state>/auth and its RDB in <state>/data, waits until it has loaded the RDB,
    writes <state>/server.json and prints `VALKEY READY host:port`. Refuses to start (exit 1, `VALKEY ALREADY-RUNNING
    host:port`) while server.json names a server that answers: two servers must never save over one RDB.

    On SIGTERM, SIGUSR1 or SIGINT it stops the server with SHUTDOWN SAVE -- a blocking save that holds every write
    acknowledged before it, after which the server exits -- and prints `VALKEY SAVED host:port`, or `VALKEY SAVE-FAILED
    host:port reason=<r>` (the RDB on disk is then the last periodic snapshot), then `VALKEY STOPPED host:port rc=<rc>`.
    If the server exits on its own, the host prints `VALKEY LOST host:port rc=<rc>` and exits 1. Clients that lose the
    server compute uncached until a server is announced again.
    """
    import argparse
    import signal
    import sys
    ap = argparse.ArgumentParser(prog="python -m serve.cache_backends host", description=host_main.__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--save-timeout", type=float, default=1800.0, help="seconds to wait for the final save")
    ap.add_argument("--poll", type=float, default=1.0, help="state poll period in seconds")
    a = ap.parse_args(argv)
    if os.environ.get("AD_DIFF_CACHE_BACKEND", "lmdb") != "valkey":
        print("host: AD_DIFF_CACHE_BACKEND must be 'valkey'", file=sys.stderr, flush=True)
        return 2
    binary = os.environ.get("AD_DIFF_VALKEY_BIN")
    if not binary or not os.path.exists(binary):
        print("host: AD_DIFF_VALKEY_BIN must name the valkey-server (or redis-server) binary", file=sys.stderr, flush=True)
        return 2
    cls = ValkeyCache
    cls._init_state(valkey_state_dir())
    current = cls._read_server_json()
    if current is not None and cls._answers(current):
        print(f"VALKEY ALREADY-RUNNING {current.get('host')}:{current.get('port')} -- a server of this state directory "
              f"is live; stop it first", flush=True)
        return 1
    stop = []
    for sig in (signal.SIGTERM, signal.SIGUSR1, signal.SIGINT):
        signal.signal(sig, lambda signum, frame: (stop.append(signum), print(f"VALKEY SIGNAL {signum}", flush=True)))
    try:
        proc, host, port = cls._launch_server(binary)
    except RuntimeError as e:
        print(f"VALKEY LAUNCH-FAILED {e}", flush=True)
        return 1
    where = f"{host}:{port}"
    print(f"VALKEY READY {where}", flush=True)
    while not stop:
        if proc.poll() is not None:
            print(f"VALKEY LOST {where} rc={proc.returncode}", flush=True)
            return 1
        time.sleep(a.poll)
    print(f"VALKEY STOPPING signal={stop[0]}", flush=True)
    save_failed = None
    t0 = time.monotonic()
    try:
        # A dropped connection is the success case: the server closes it when it exits after the save (redis-py's
        # shutdown() returns then); an error reply means the save failed and the server keeps running.
        cls._probe(host, port, socket_timeout=a.save_timeout).shutdown(save=True)
    except Exception as e:
        save_failed = f"{type(e).__name__}: {e}"
    if save_failed is None:
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            save_failed = "the server did not exit after SHUTDOWN SAVE"
    if save_failed is None and proc.returncode != 0:
        save_failed = f"server exit code {proc.returncode}"
    if save_failed is None:
        print(f"VALKEY SAVED {where} ({time.monotonic() - t0:.0f}s)", flush=True)
    else:
        print(f"VALKEY SAVE-FAILED {where} reason={save_failed.replace(' ', '_')} -- the RDB on disk is the last "
              f"periodic snapshot", flush=True)
        if proc.poll() is None:
            try:
                cls._probe(host, port).shutdown(nosave=True)
            except Exception:
                pass  # the connection drops as the server exits
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()     # SIGKILL, never TERM: a server saves on SIGTERM
                proc.wait(timeout=30)
    print(f"VALKEY STOPPED {where} rc={proc.returncode}", flush=True)
    return 0 if save_failed is None else 1


if __name__ == "__main__":
    import sys as _sys
    if len(_sys.argv) >= 2 and _sys.argv[1] == "host":
        _sys.exit(host_main(_sys.argv[2:]))
    print("usage: python -m serve.cache_backends host [--save-timeout S] [--poll S]", file=_sys.stderr)
    _sys.exit(2)
