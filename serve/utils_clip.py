# file modified from original Apache-2.0 licensed code from https://github.com/Understanding-Visual-Datasets/VisDiff
# see LICENSE and NOTICE files in the root directory for details

import base64
import json
import logging
import os
import time
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import List
import pathlib

import lmdb
import numpy as np
import openai
from PIL import Image

from serve.global_vars import CLIP_CACHE_FILE, CLIP_PORT, USE_CACHE
from serve.cache_backends import claim_leased, end_claim   # claims are short leases renewed while the claimant works
from serve.endpoints import resolve_endpoint, server_slot
from serve.utils_general import get_from_cache, save_to_cache, delete_from_cache, get_openai_client, get_image_stats, image_stats_match, get_server_version, get_server_fingerprint, open_cache, fast_realpath, check_server_identity

if USE_CACHE:
    clip_cache = open_cache("clip", CLIP_CACHE_FILE)


# ---- stored form of one embedding -------------------------------------------------------------------------------
# Measured on a 1,536-dim SigLIP 2 vector: the JSON float list is 31 KB and costs 0.6 ms to decode (Python, GIL-bound,
# so a worker's eight lookup threads decode one at a time); float32 bytes in base64 are 8 KB and 0.04 ms. A vLLM
# pooling server emits float32 values, so storing them as float32 is lossless; the encoder checks that and falls
# back to the JSON list for anything that is not exactly float32-representable. The READ PATH ACCEPTS BOTH forms
# (older entries are JSON lists and stay valid; keys do not depend on the form); new writes use float32.
_EMB_F32_KEY = "embedding_f32"
EMBED_ATTEMPTS = 3   # requests per input before the config fails (5xx / connection errors; see _one in get_vllm_embeddings)
# The configs of a sweep share their dilution pools, so the rank workers miss on the same images at the same time. A miss
# is therefore CLAIMED first: the worker writes a pending marker under the key (SET NX with expiry on Valkey, put-if-absent
# on LMDB) and embeds only if the claim succeeded; a worker that finds a marker waits for the value instead, polling
# with backoff, and embeds itself after CLAIM_WAIT_S (a dead claimant). The marker is replaced by the value with an
# unconditional write; readers never delete a marker. Keys do not depend on the claim.
PENDING_KEY = "__pending__"
CLAIM_TTL_S = 300        # the longest a claimant holds a marker (its MAX HOLD; the marker is a CLAIM_LEASE_S lease renewed until then)
CLAIM_WAIT_S = 120.0     # how long a waiter outwaits a marker before embedding the input itself
# Every get_vllm_embeddings call measures where its time went; calls longer than CLIP_SLOW_CALL_S log one line with the
# breakdown (stats / lookup / claims / requests / waits).
CLIP_SLOW_CALL_S = 30.0
LAST_CALL_STATS: dict = {}
# An in-process LRU of DECODED vectors in front of the bulk lookup. The dilution pools of a sweep repeat across its configs,
# and an uncapped ranker fetches every image of both groups per config at ~0.4 ms each (MGET, json, decode). An entry is
# served from memory only when the current image stats (mtime_ns, size), the server version and the fingerprint equal those
# it was validated with, so the staleness checks are exactly the disk path's; the vector is kept as float32 when that is
# lossless (the stored form, so a hit returns exactly what the disk path decodes) and as float64 otherwise. Keyed by the
# cache key (model, modality, resolved path or text). AD_DIFF_CLIP_LRU_MB = the budget per process (default 2048; 0 disables).
# A vector enters the LRU when a backend read validated it (not when it was just embedded: the next read fills it).
LRU_MB_ENV = "AD_DIFF_CLIP_LRU_MB"
LRU_MB_DEFAULT = 2048


class _VectorLRU:
    def __init__(self):
        self._d: "OrderedDict[str, tuple]" = OrderedDict()
        self._bytes = 0
        self._budget = None
        self._lock = threading.Lock()
        self.hits = self.misses = 0

    def budget_bytes(self) -> int:
        if self._budget is None:
            self.set_budget_mb(float(os.environ.get(LRU_MB_ENV, LRU_MB_DEFAULT)))
        return self._budget

    def set_budget_mb(self, mb: float) -> None:
        with self._lock:
            self._budget = int(max(0.0, mb) * 1024 * 1024)
            self._evict()

    def _evict(self) -> None:
        while self._d and self._bytes > self._budget:
            _, ent = self._d.popitem(last=False)
            self._bytes -= ent[3].nbytes + 256

    def get(self, key: str, stat, version, fingerprint):
        """The float64 vector validated earlier under exactly these stats / version / fingerprint, else None (a stale entry is dropped)."""
        if self.budget_bytes() == 0:
            return None
        with self._lock:
            ent = self._d.get(key)
            if ent is None:
                self.misses += 1
                return None
            if ent[0] != stat or ent[1] != version or ent[2] != fingerprint:
                self._d.pop(key)
                self._bytes -= ent[3].nbytes + 256
                self.misses += 1
                return None
            self._d.move_to_end(key)
            self.hits += 1
            return ent[3].astype(np.float64)

    def put(self, key: str, stat, version, fingerprint, vec) -> None:
        if self.budget_bytes() == 0:
            return
        v = np.asarray(vec, dtype=np.float64)
        f32 = v.astype(np.float32)
        arr = f32 if np.array_equal(f32.astype(np.float64), v) else v.copy()
        with self._lock:
            old = self._d.pop(key, None)
            if old is not None:
                self._bytes -= old[3].nbytes + 256
            self._d[key] = (stat, version, fingerprint, arr)
            self._bytes += arr.nbytes + 256
            self._evict()

    def clear(self) -> None:
        with self._lock:
            self._d.clear()
            self._bytes = 0


_lru = _VectorLRU()
# Text requests are kept apart from image requests on the SigLIP 2 servers: when vLLM batches text-only pooling requests
# WITH image requests, some text embeddings come back WRONG but finite (in a controlled test, most of 201 texts, with
# cosine to the serial reference down to -0.13, plus NaN 500s), while texts batched with texts, images at 64 in flight and
# a replica started with --max-num-seqs 1 under concurrent texts were all right. AD_DIFF_CLIP_TEXT_ENDPOINTS routes every
# text request to dedicated replica(s) (start them with --max-num-seqs 1, so nothing is ever batched there), and
# AD_DIFF_CLIP_TEXT_INFLIGHT (default 1) caps a process's text requests in flight. AD_DIFF_CLIP_ENDPOINTS_ALL (every clip
# replica, set by the sweep driver) lets the retry below move to ANOTHER replica even though a worker's own spec names one.
TEXT_ENDPOINTS_ENV = "AD_DIFF_CLIP_TEXT_ENDPOINTS"
TEXT_INFLIGHT_ENV = "AD_DIFF_CLIP_TEXT_INFLIGHT"
ALL_ENDPOINTS_ENV = "AD_DIFF_CLIP_ENDPOINTS_ALL"
# A sweep-driver run (several workers streaming images to the same servers, marked by AD_DIFF_CLIP_ENDPOINTS_ALL) must never
# send a text to an image replica: without AD_DIFF_CLIP_TEXT_ENDPOINTS it refuses, unless AD_DIFF_CLIP_TEXT_UNSAFE=1 says
# the caller knows. A sequential main.py run (one process, texts after images) is unaffected.
TEXT_UNSAFE_ENV = "AD_DIFF_CLIP_TEXT_UNSAFE"
RETRY_BACKOFF_S = (0.5, 2.0)     # before attempts 2 and 3: a bad batch is a moment, not a state


def _pending_marker() -> str:
    return json.dumps({PENDING_KEY: True, "by": f"{os.uname().nodename}:{os.getpid()}", "t": time.time()})


def _is_pending(raw: str | None) -> bool:
    if raw is None or PENDING_KEY not in raw:
        return False
    try:
        return bool(json.loads(raw).get(PENDING_KEY))
    except (json.JSONDecodeError, AttributeError):
        return False


def _encode_embedding(embedding) -> dict:
    arr = np.asarray(embedding, dtype=np.float64)
    f32 = np.ascontiguousarray(arr.astype(np.float32))
    if arr.ndim == 1 and np.array_equal(f32.astype(np.float64), arr):
        return {_EMB_F32_KEY: base64.b64encode(f32.tobytes()).decode("ascii"), "dim": int(arr.shape[0])}
    return {"embedding": arr.tolist()}


def _decode_embedding(cached: dict) -> np.ndarray:
    """A float64 vector from either stored form; KeyError/ValueError on neither (the caller treats that as a miss)."""
    if _EMB_F32_KEY in cached:
        v = np.frombuffer(base64.b64decode(cached[_EMB_F32_KEY]), dtype=np.float32)
        if v.shape[0] != int(cached["dim"]):
            raise ValueError("embedding_f32 dim mismatch")
        return v.astype(np.float64)
    return np.asarray(cached["embedding"], dtype=np.float64)


def _validate_entry(inp: str, cached_value: str, key: str, modality: str, vllm_version: str, fingerprint: str, cache,
                    now: dict | None = None) -> np.ndarray | None:
    """The embedding of a cache entry if it is still valid for `inp`, else None after deleting it (first-write-wins
    cannot overwrite in place). `now`: image stats the caller already took (bulk path); None stats here."""
    if _is_pending(cached_value):
        return None            # another worker is embedding it; not deleted, the claimant replaces it
    try:
        cached = json.loads(cached_value)
        embedding = _decode_embedding(cached)
        cached_version = cached["vllm_version"]
        cached_fingerprint = cached["server_fingerprint"]
        stats = cached["image_stats"] if modality == "image" else None
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        # Entry was written under an older value schema (the key format didn't change, only what's
        # stored under it did) -- treat as a miss rather than crashing on a caching-layer
        # implementation detail. Deleted so the re-embed below can actually repopulate it; see
        # delete_from_cache().
        logging.warning(f"CLIP cache entry for {inp!r} uses an outdated/incompatible format -- treating as a miss and re-embedding.")
        delete_from_cache(key, cache)
        return None
    # image_stats guards the path-based key/body against a file changed in place since caching
    # (e.g. a dataset/benchmark split regenerated, an image swapped out) -- see get_image_stats() for
    # why mtime+size rather than a content hash. Not applicable to text inputs, which have no on-disk
    # file to go stale.
    if modality == "image" and not (image_stats_match(stats, [inp], now=now) if now is not None else image_stats_match(stats, [inp])):
        logging.warning(
            f"CLIP cache entry for {inp!r} matched on request content but the on-disk image changed "
            f"since it was cached (mtime/size mismatch) -- treating as a miss and re-embedding."
        )
        delete_from_cache(key, cache)
        return None
    check_server_identity("CLIP", cached_version, vllm_version, cached_fingerprint, fingerprint)   # an unidentified server never invalidates an entry
    if cached_version != vllm_version:
        # A cache hit on identical request content doesn't guarantee an identical embedding if the
        # server itself changed underneath it (e.g. a decoding bug fixed between vLLM versions).
        logging.warning(
            f"CLIP cache entry for {inp!r} was cached under server version {cached_version!r}, but "
            f"the server is now running {vllm_version!r} -- treating as a miss and re-embedding."
        )
        delete_from_cache(key, cache)
        return None
    if cached_fingerprint != fingerprint:
        # Same version, but the server is configured differently -- most consequentially a different
        # max_model_len, which is what truncates text before embedding. See get_server_fingerprint().
        logging.warning(
            f"CLIP cache entry for {inp!r} was cached under a different server fingerprint "
            f"({cached_fingerprint} != {fingerprint}): the served model or its max_model_len (which "
            f"truncates text before embedding), or an explicitly set cache salt, has changed -- "
            f"treating as a miss and re-embedding."
        )
        delete_from_cache(key, cache)
        return None
    return embedding



def _get_cached_embedding(inp: str, key: str, modality: str, vllm_version: str, fingerprint: str, cache=None) -> np.ndarray | None:
    """One entry, one round trip (get_vllm_embeddings uses the bulk lookup below)."""
    cache = clip_cache if cache is None else cache
    cached_value = get_from_cache(key, cache)
    if cached_value is None:
        return None
    return _validate_entry(inp, cached_value, key, modality, vllm_version, fingerprint, cache)


def _get_many(cache, keys: List[str]) -> List[str | None]:
    """Bulk read through the cache seam: one MGET per 500 keys on Valkey, one transaction on LMDB; a backend
    without get_many falls back to one get per key."""
    getter = getattr(cache, "get_many", None)
    return list(getter(keys)) if getter is not None else [cache.get(k) for k in keys]

_role_caches = {}


def _cache_for_role(role: str | None):
    """Cache handle for a cache role: "clip" -> the module-level clip_cache (opened at import); another role ->
    opened lazily (cache/cache_<role>); None -> no caching (the caller caches, e.g. components/embedding_cache.py)."""
    if role is None or not USE_CACHE:
        return None
    if role == "clip":
        return clip_cache
    if role not in _role_caches:
        _role_caches[role] = open_cache(role, f"cache/cache_{role}")
    return _role_caches[role]


# Path resolution is memoized because it is the dominant per-image cost of building a cache key on a
# network file system, and the key is rebuilt for every input on every call. The resolved value is a
# pure function of the path (patches are write-once; a replaced file is caught by the cache's own
# image_stats check, not by this), so memoizing changes no cache key.
def _resolve(path: str) -> str:
    """The canonical path that identifies an image in the CLIP cache key: serve.utils_general.fast_realpath, byte-identical
    to `str(pathlib.Path(path).resolve())` (both resolve non-strictly) and about 10x cheaper per image cold."""
    return fast_realpath(path)


def embedding_request_key(inp: str, model: str, modality: str, mm_processor_kwargs: dict | None) -> str:
    """The cache key of one embedding request: the request body get_vllm_embeddings sends for `inp` (an image by its resolved
    path, a text verbatim), as JSON with sorted keys, so a key derived without a server is the key the ranker looks up."""
    if modality == "image":
        content = {"type": "image_url", "image_url": {"url": f'file://{_resolve(inp)}'}}
    else:
        content = {"type": "text", "text": inp}
    return json.dumps({"model": model, "encoding_format": "float", "messages": [{"role": "user", "content": [content]}],
                       "mm_processor_kwargs": mm_processor_kwargs}, sort_keys=True)


def mm_processor_kwargs_for(model: str) -> dict:
    """get_embeddings' processor kwargs per model family (part of every ranker request, hence of the key)."""
    siglip_mm_processor_kwargs = {"padding": "max_length", "truncation": True, "max_length": 64}
    clip_mm_processor_kwargs = {"padding": True}
    return siglip_mm_processor_kwargs if "siglip" in model.lower() else clip_mm_processor_kwargs


def get_vllm_embeddings(inputs: List[str], model: str, modality: str, hostname: str, port: str, *, cache_role: str | None = "clip",
                        mm_processor_kwargs: dict | None = None, max_workers: int = 1) -> np.ndarray:
    """Embeddings from an OpenAI-compatible vLLM pooling endpoint (`--runner pooling`) at hostname:port.

    Generalisation of get_embeddings(): any host/port/model, an optional cache role (None = uncached here),
    explicit mm_processor_kwargs, and `max_workers` concurrent requests for the misses (the endpoint takes one
    input per request, so concurrency is the only way to make hundreds of thousands of images tractable --
    the same ThreadPoolExecutor pattern as components/proposer.py's caption_dataset). Order of the result rows
    == order of `inputs`.
    """
    mm_processor_kwargs = {} if mm_processor_kwargs is None else mm_processor_kwargs
    spec, default_port = hostname, port
    if modality == "text":
        text_spec = os.environ.get(TEXT_ENDPOINTS_ENV, "").strip()
        if text_spec and text_spec.lower() != "none":
            spec = text_spec                              # texts go to the dedicated replica(s)
        elif os.environ.get(ALL_ENDPOINTS_ENV, "").strip() and os.environ.get(TEXT_UNSAFE_ENV) != "1":
            raise RuntimeError(
                f"text embedding request in a sweep-driver run without a text replica ({TEXT_ENDPOINTS_ENV} unset): texts batched "
                f"with other workers' image requests come back WRONG. Give the driver --clip-text-endpoints (a SigLIP 2 replica "
                f"started with --max-num-seqs 1), or set {TEXT_UNSAFE_ENV}=1 to accept wrong text embeddings knowingly.")
        max_workers = min(int(max_workers), max(1, int(os.environ.get(TEXT_INFLIGHT_ENV, "1"))))
    # retries move to another replica: the call's spec when it names several, else every clip replica the driver knows
    from serve.endpoints import parse_endpoints
    all_spec = os.environ.get(ALL_ENDPOINTS_ENV, "").strip()
    retry_spec = spec if len(parse_endpoints(spec, default_port)) > 1 or modality == "text" or not all_spec else all_spec
    hostname, port = resolve_endpoint(spec, default_port)   # `host[:port][,host[:port]...]`: one replica per call
    if modality == "image":
        # An image request must never reach a text replica (texts batched with images come back wrong): refused here,
        # before any request.
        text_eps = {tuple(e) for e in parse_endpoints(os.environ.get(TEXT_ENDPOINTS_ENV, "").strip() or "none", default_port)}
        if (hostname, port) in text_eps and hostname.lower() != "none":
            raise RuntimeError(
                f"image embedding request routed to the TEXT replica {hostname}:{port} ({TEXT_ENDPOINTS_ENV}): images "
                f"batched with texts corrupt the texts; give the driver image replicas (--clip-endpoints).")
    cache = _cache_for_role(cache_role)

    def _body(inp: str) -> dict:
        if modality == "image":
            content = {"type": "image_url", "image_url": {"url": f'file://{_resolve(inp)}'}}
        else:
            content = {"type": "text", "text": inp}
        return {
            "model": model,
            "encoding_format": "float",
            "messages": [{"role": "user", "content": [content]}],
            "mm_processor_kwargs": mm_processor_kwargs,
        }

    # Cache key is the actual request body -- built here from the same _body() used for the real
    # call below, rather than a hand-picked list of this function's own parameters. A hand-picked key
    # such as [inp, model] would omit modality, so a text input and an image input with the same string
    # value would collide on one entry. Keying on the full body structurally can't miss a parameter
    # like that, since it's the same dict actually sent to the API.
    input_to_key = {inp: embedding_request_key(inp, model, modality, mm_processor_kwargs) for inp in inputs}   # == json.dumps(_body(inp))
    # Skipped entirely when caching is off (USE_CACHE=False, e.g. prompt/feature dev) so that mode
    # doesn't pick up a hard dependency on /version being reachable.
    vllm_version = get_server_version(hostname, port) if cache is not None else None
    # probe_render=False: this is a pooling server with no chat-completions endpoint to render
    # against, so /v1/models plus any cache salt is all there is -- which is also why it matters here,
    # this server's image is pinned old enough that /render will never be available to it.
    fingerprint = get_server_fingerprint(hostname, port, model, cache_role, probe_render=False) if cache is not None else None

    # The lookups are ONE bulk read (an MGET per 500 keys on Valkey, one transaction on LMDB) instead of a round trip per
    # input, the image stats are taken once per input on the thread pool (~1.4 ms cold on a parallel file system, the
    # largest per-image cost after the decode), and only the misses go to the server, `max_workers` at a time.
    # Duplicates in `inputs` are looked up and requested once; rows come back in input order. Semantics are those of
    # the per-entry path: a stale image, another server version or fingerprint, or an unreadable entry is deleted
    # and re-embedded.
    unique_inputs = list(dict.fromkeys(inputs))
    pool = ThreadPoolExecutor(max_workers=int(max_workers), thread_name_prefix="clip") if max_workers > 1 else None
    t_call = time.perf_counter()
    timing = {"n": len(inputs), "unique": len(unique_inputs), "hits": 0, "lru_hits": 0, "misses": 0, "claimed": 0, "waited": 0, "requests": 0,
              "stats_s": 0.0, "lookup_s": 0.0, "request_s": [], "wait_s": [], "server": f"{hostname}:{port}", "max_workers": int(max_workers)}

    def pmap(fn, items):
        return list(pool.map(fn, items)) if pool is not None else [fn(x) for x in items]

    try:
        stats_now: dict = {}
        if modality == "image" and cache is not None:   # uncached callers (components/embedding_cache.py) need no stats
            # Stat right before use so the recorded state matches what is about to be checked or sent.
            t0 = time.perf_counter()
            for inp, st in zip(unique_inputs, pmap(lambda q: get_image_stats([q])[q], unique_inputs)):
                stats_now[inp] = st
            timing["stats_s"] = time.perf_counter() - t0
        hits: dict = {}
        pending: set = set()
        if cache is not None:
            t0 = time.perf_counter()
            # Vectors this process validated before are served from memory when their stats, version and fingerprint still
            # match; only the rest goes to the backend.
            _st = (lambda q: tuple(stats_now[q])) if modality == "image" else (lambda q: None)
            for inp in unique_inputs:
                v = _lru.get(input_to_key[inp], _st(inp), vllm_version, fingerprint)
                if v is not None:
                    hits[inp] = v
            timing["lru_hits"] = len(hits)
            need = [inp for inp in unique_inputs if inp not in hits]
            raws = _get_many(cache, [input_to_key[inp] for inp in need]) if need else []
            timing["lookup_s"] = time.perf_counter() - t0
            for inp, raw in zip(need, raws):
                if raw is None:
                    continue
                if _is_pending(raw):
                    pending.add(inp)
                    continue
                embedding = _validate_entry(inp, raw, input_to_key[inp], modality, vllm_version, fingerprint, cache,
                                            now=stats_now if modality == "image" else None)
                if embedding is not None:
                    logging.debug(f"CLIP Cache Hit")
                    hits[inp] = embedding
                    _lru.put(input_to_key[inp], _st(inp), vllm_version, fingerprint, embedding)
        misses = [inp for inp in unique_inputs if inp not in hits]
        timing["hits"], timing["misses"] = len(hits), len(misses)
        if misses:
            client = get_openai_client(os.getenv("OPENAI_API_KEY", "42"), f"http://{hostname}:{port}/v1")

            def _wait_for(inp):
                """A value written by the worker that claimed the key, or None after CLAIM_WAIT_S / an invalid value."""
                key = input_to_key[inp]
                deadline, delay = time.time() + CLAIM_WAIT_S, 0.05
                while time.time() < deadline:
                    time.sleep(delay)
                    delay = min(delay * 1.5, 0.5)
                    raw = cache.get(key)
                    if raw is None:
                        return None                     # the claimant gave up or its marker expired: embed it ourselves
                    if _is_pending(raw):
                        continue
                    return _validate_entry(inp, raw, key, modality, vllm_version, fingerprint, cache,
                                           now=stats_now if modality == "image" else None)
                logging.warning(f"CLIP cache: waited {CLAIM_WAIT_S:.0f} s for another worker's embedding of {inp!r}; embedding it here")
                return None

            def _one(inp):
                """The request for one input, ending any claim it took on every exit (stored or failed)."""
                lease = []
                try:
                    return _one_work(inp, lease)
                finally:
                    for k, m in lease:
                        end_claim(cache, k, m)

            def _one_work(inp, lease):
                key = input_to_key[inp]
                if cache is not None:
                    marker = _pending_marker()
                    claimed = inp not in pending and claim_leased(cache, key, marker, CLAIM_TTL_S)   # a lease, held at most CLAIM_TTL_S
                    if claimed:
                        lease.append((key, marker))
                        timing["claimed"] += 1
                    else:
                        timing["waited"] += 1
                        t0 = time.perf_counter()
                        embedding = _wait_for(inp)
                        timing["wait_s"].append(time.perf_counter() - t0)
                        if embedding is not None:
                            return inp, embedding
                t_req = time.perf_counter()
                # A server-side failure is retried on another replica, bounded: a replica can answer 500 ("Out of range float
                # values are not JSON compliant: nan") for a request that another replica embeds without trouble, i.e. a
                # per-replica/batch state, not a property of the input. 4xx and a third 5xx fail the config, naming the
                # input; a NaN/inf vector that did come back fails it too.
                host, prt, cli = hostname, port, client
                for attempt in range(1, EMBED_ATTEMPTS + 1):
                    try:
                        with server_slot("clip"):
                            answer = cli.post(
                                "/embeddings",
                                cast_to = openai.types.create_embedding_response.CreateEmbeddingResponse,
                                body=_body(inp),
                            )
                        break
                    except (openai.APIStatusError, openai.APIConnectionError) as e:
                        status = getattr(e, "status_code", None)
                        if (status is not None and status < 500) or attempt == EMBED_ATTEMPTS:
                            raise RuntimeError(f"embedding request failed on {host}:{prt} after {attempt} attempt(s) for {modality} "
                                               f"input {inp!r}: {type(e).__name__}: {e}") from e
                        prev = f"{host}:{prt}"
                        time.sleep(RETRY_BACKOFF_S[min(attempt - 1, len(RETRY_BACKOFF_S) - 1)])
                        host, prt = resolve_endpoint(retry_spec, default_port, exclude=[(host, prt)])   # another replica if any
                        cli = get_openai_client(os.getenv("OPENAI_API_KEY", "42"), f"http://{host}:{prt}/v1")
                        logging.warning(f"CLIP server error on {prev} for {modality} input {inp!r} ({type(e).__name__}: {str(e)[:160]}); "
                                        f"retrying on {host}:{prt} (attempt {attempt + 1} of {EMBED_ATTEMPTS})")
                timing["request_s"].append(time.perf_counter() - t_req)
                timing["requests"] += 1
                embedding = answer.data[0].embedding   # vllm embed api only supports one input at a time
                if not np.all(np.isfinite(np.asarray(embedding, dtype=np.float64))):
                    raise RuntimeError(f"embedding server {host}:{prt} returned a non-finite vector for {modality} input {inp!r}")
                if cache is not None:
                    cache_value = {**_encode_embedding(embedding), "vllm_version": vllm_version, "server_fingerprint": fingerprint}
                    if modality == "image":
                        cache_value["image_stats"] = {inp: stats_now[inp]}
                    # the claimant (or a waiter that gave up) replaces the marker: an unconditional write
                    put = getattr(cache, "put", None)
                    if put is not None:
                        put(key, json.dumps(cache_value))
                    else:
                        save_to_cache(key, json.dumps(cache_value), cache)
                return inp, np.asarray(embedding, dtype=np.float64)

            try:
                for inp, embedding in pmap(_one, misses):
                    hits[inp] = embedding
            except Exception as e:
                logging.error(f"CLIP Error ({hostname}:{port}, model {model}): {e}")
                raise e
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
        wall = time.perf_counter() - t_call
        rs, ws = timing.pop("request_s"), timing.pop("wait_s")
        timing.update(wall_s=wall, request_total_s=sum(rs), request_mean_s=(sum(rs) / len(rs)) if rs else 0.0,
                      request_max_s=max(rs) if rs else 0.0, wait_total_s=sum(ws))
        LAST_CALL_STATS.clear(); LAST_CALL_STATS.update(timing)
        if wall >= CLIP_SLOW_CALL_S:
            logging.info(f"CLIP embeddings ({modality}): {timing['n']} inputs ({timing['unique']} unique) in {wall:.1f} s on {timing['server']}: "
                         f"hits {timing['hits']}, misses {timing['misses']} (claimed {timing['claimed']}, waited for another worker {timing['waited']}, "
                         f"{timing['wait_total_s']:.1f} s); stats {timing['stats_s']:.1f} s, lookup {timing['lookup_s']:.1f} s, "
                         f"{timing['requests']} requests {timing['request_total_s']:.1f} s in {timing['max_workers']} threads "
                         f"(mean {timing['request_mean_s']:.2f} s, max {timing['request_max_s']:.2f} s); {timing['lru_hits']} of the hits from memory")
    return np.array([hits[inp] for inp in inputs])


def get_embeddings(inputs: List[str], model: str, modality: str, clip_hostname: str, max_workers: int = 1) -> np.ndarray:
    """SigLIP 2 / CLIP embeddings from the CLIP ranker endpoint (CLIP_PORT), cached under role "clip".
    Thin wrapper over get_vllm_embeddings(); `max_workers` lookups/requests in flight (default 1: serial; the
    CLIP ranker passes its ranker.max_workers)."""
    return get_vllm_embeddings(inputs, model, modality, clip_hostname, CLIP_PORT, cache_role="clip",
                               mm_processor_kwargs=mm_processor_kwargs_for(model), max_workers=max_workers)
