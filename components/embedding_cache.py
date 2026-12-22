"""Per-image embedding cache (cache role "emb_img" through serve/cache_backends.open_cache).

Why per image: a concentration sweep re-draws its dilution images from a fixed pool with the same
core images, so a cache keyed per (embedder, image) is reused across every concentration value, seed
and arm; one keyed per run/set would be reused by nothing.

Key (sha256'd by the backend) = json.dumps({"kind": "knndiff-emb-v1", "embedder": embedder.cache_id,
"path": <realpath>, "salt": AD_DIFF_CACHE_SALT_EMB_IMG}, sort_keys=True). The `kind` string is a fixed
part of every stored key (it names the module this cache was first written by); changing it would orphan
every cached embedding. Only the PER-ROLE salt is used for local embedders: the global
AD_DIFF_CACHE_SALT describes the vLLM deployment (attention backend, TP size, ...) and has nothing to do
with a locally computed vector -- folding it in would invalidate the embedding cache every time the
servers are relaunched differently.

Value = {"schema": 1, "dtype": "float32"|"float16", "dim": d, "b64": base64(vec.tobytes()),
"image_stats": {realpath: [mtime_ns, size]}, "provenance": {...}} -- the repo's image_stats staleness
check (an image regenerated in place is re-embedded, not served stale). Read path is tolerant of
anything unexpected (bad JSON, other schema, dim mismatch, stats mismatch): the entry is deleted and
treated as a miss (first-write-wins means a stale entry could otherwise never be corrected). Library
versions are recorded in provenance but NOT enforced -- a pip upgrade must not silently throw away the
cache; AD_DIFF_CACHE_SALT_EMB_IMG is the explicit escape hatch.

The cache is opened lazily and memoised (never at import: LMDB refuses to open the same environment
twice per process, and the tests redirect AD_DIFF_CACHE_ROOT before first use).
"""
import base64
import json
import logging
import os
import platform
import sys
import threading
import time
from typing import Dict, Sequence

import numpy as np

from components.embedders import ImageEmbedder
from components.data_types import EmbeddingResult

_SCHEMA = 1
_cache_singleton = None
_STORE_DTYPES = ("float32", "float16")


_cache_singleton_lock = threading.Lock()


def _open_role_cache():
    # Locked: two first calls racing here from concurrent threads would open the LMDB environment twice in one process,
    # which LMDB refuses.
    global _cache_singleton
    if _cache_singleton is None:
        with _cache_singleton_lock:
            if _cache_singleton is None:
                from serve.cache_backends import open_cache
                from serve import global_vars
                legacy = getattr(global_vars, "EMB_IMG_CACHE_FILE", "cache/cache_emb_img")
                _cache_singleton = open_cache("emb_img", legacy)
    return _cache_singleton


def _use_cache_default() -> bool:
    from serve.global_vars import USE_CACHE
    return bool(USE_CACHE)


def canonical_path(p: str) -> str:
    # realpath, like serve/utils_clip.py's Path(...).resolve(): the physical file is the identity, so two
    # symlinked views of the same image share one entry.
    #
    # Via fast_realpath, which memoises the DIRECTORY resolution. Output is byte-identical to
    # os.path.realpath -- it has to be, since these strings are cache keys and a one-character difference
    # orphans everything already stored -- but much cheaper per image on a shared parallel filesystem.
    from serve.utils_general import fast_realpath
    return fast_realpath(p)


def _provenance(embedder: ImageEmbedder) -> dict:
    prov = {"python": sys.version.split()[0], "platform": platform.platform(), "host": platform.node(),
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "embedder": embedder.name}
    for mod in ("torch", "transformers", "numpy"):
        m = sys.modules.get(mod)
        if m is not None:
            prov[mod] = getattr(m, "__version__", "?")
    return prov


class EmbeddingCache:
    def __init__(self, enabled: bool = True, store_dtype: str = "float32"):
        if store_dtype not in _STORE_DTYPES:
            raise ValueError(f"caching.embedding_dtype must be one of {_STORE_DTYPES}, got {store_dtype!r}")
        self.enabled = bool(enabled) and _use_cache_default()
        self.store_dtype = store_dtype

    # ---- key / value ------------------------------------------------------------------------------
    @staticmethod
    def key(embedder: ImageEmbedder, path: str) -> str:
        return EmbeddingCache.key_for_realpath(embedder, canonical_path(path))

    @staticmethod
    def key_for_realpath(embedder: ImageEmbedder, realpath: str) -> str:
        # for callers that already resolved the path (realpath on a network filesystem dominates the cost)
        return json.dumps({"kind": "knndiff-emb-v1", "embedder": embedder.cache_id, "path": realpath,
                           "salt": os.getenv("AD_DIFF_CACHE_SALT_EMB_IMG") or None}, sort_keys=True)

    @staticmethod
    def encode(vec: np.ndarray, dtype: str, image_stats: dict, provenance: dict) -> str:
        v = np.ascontiguousarray(vec, dtype=np.dtype(dtype))
        return json.dumps({"schema": _SCHEMA, "dtype": dtype, "dim": int(v.shape[-1]),
                           "b64": base64.b64encode(v.tobytes()).decode("ascii"),
                           "image_stats": image_stats, "provenance": provenance})

    @staticmethod
    def decode(entry: dict) -> np.ndarray:
        v = np.frombuffer(base64.b64decode(entry["b64"]), dtype=np.dtype(entry["dtype"]))
        if v.shape[0] != int(entry["dim"]):
            raise ValueError("dim mismatch")
        return v.astype(np.float32, copy=True)

    # ---- main entry point -------------------------------------------------------------------------
    def get_or_compute(self, paths: Sequence[str], embedder: ImageEmbedder) -> EmbeddingResult:
        """Embeddings for `paths` in input order (duplicates repeated), computing only cache misses."""
        from serve.utils_general import get_image_stats_parallel, image_stat_equal
        from serve.cache_backends import bulk_get, bulk_put_if_absent
        paths = list(paths)
        canon = [canonical_path(p) for p in paths]
        unique = sorted(set(canon))
        hits: Dict[str, np.ndarray] = {}
        n_stale = 0
        cache = _open_role_cache() if self.enabled else None
        if cache is not None:
            keys = {p: self.key(embedder, p) for p in unique}
            # Stats on a thread pool and ONE bulk read (an MGET per 500 keys on Valkey, one transaction on LMDB) instead
            # of a sequential stat + GET per image. Validation is per entry.
            stats_now = get_image_stats_parallel(unique)
            for p, raw in zip(unique, bulk_get(cache, [keys[p] for p in unique])):
                if raw is None:
                    continue
                try:
                    entry = json.loads(raw)
                    if entry.get("schema") != _SCHEMA:
                        raise ValueError("schema")
                    if not image_stat_equal(entry.get("image_stats", {}).get(p), stats_now[p]):   # whole-second mtime
                        raise ValueError("stale")
                    hits[p] = self.decode(entry)
                except Exception as e:  # noqa: BLE001 -- treat as a miss, delete so the rewrite lands
                    n_stale += 1
                    logging.debug(f"emb_img cache: dropping entry for {p} ({e})")
                    cache.delete(keys[p])
        misses = [p for p in unique if p not in hits]          # sorted -> deterministic compute order
        n_computed = 0
        if misses:
            # The model loads lazily in embed_batches, so with every path cached it is never constructed on the GPU.
            prov = _provenance(embedder)
            for sl, vecs in embedder.embed_batches(misses):
                batch_paths = misses[sl]
                if vecs.shape[0] != len(batch_paths):
                    raise RuntimeError(f"embedder {embedder.name} returned {vecs.shape[0]} vectors for {len(batch_paths)} paths")
                stats_batch = get_image_stats_parallel(batch_paths) if cache is not None else {}
                items = []
                for p, v in zip(batch_paths, vecs):
                    hits[p] = np.asarray(v, dtype=np.float32)
                    if cache is not None:
                        items.append((keys[p], self.encode(v, self.store_dtype, {p: stats_batch[p]}, prov)))
                if items:
                    # One bulk write per embed batch (a SET NX pipeline per 500 on Valkey, one write transaction on LMDB)
                    # instead of a round trip per row; first-write-wins per key. A crash mid-batch loses that batch's
                    # entries only; they are recomputed next time.
                    bulk_put_if_absent(cache, items)
                n_computed += len(batch_paths)
        if n_stale:
            logging.info(f"emb_img cache: {n_stale} stale/invalid entries re-embedded")
        dim = next(iter(hits.values())).shape[0] if hits else (embedder.dim or 0)
        out = np.empty((len(paths), dim), dtype=np.float32)
        for i, p in enumerate(canon):
            out[i] = hits[p]
        return EmbeddingResult(vectors=out, ids=list(paths), embedder_id=dict(embedder.cache_id),
                               n_cache_hits=len(unique) - len(misses), n_computed=n_computed, n_stale_recomputed=n_stale)


def reset_for_tests() -> None:
    """Forget the memoised cache handle (tests that re-point AD_DIFF_CACHE_ROOT mid-process)."""
    global _cache_singleton
    _cache_singleton = None
