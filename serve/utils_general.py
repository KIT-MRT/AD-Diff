# file modified from original Apache-2.0 licensed code from https://github.com/Understanding-Visual-Datasets/VisDiff
# see LICENSE and NOTICE files in the root directory for details

import hashlib
import json
import logging
import os
import sys
import threading
from typing import Dict, List, Optional, Tuple
from serve.global_vars import USE_CACHE
from serve import dir_listing
import components.prompts as prompts


import httpx
import lmdb
import openai
from PIL import Image


# Per-attempt request budget for every OpenAI-compatible client in this repo. Every caller wraps the
# SDK in a retry loop of its own (serve/utils_llm.py's and serve/utils_vlm.py's three attempts,
# HypotheSAEs' get_completion), and nested retry layers MULTIPLY: with the SDK defaults
# (timeout 600 s, max_retries 2) one hung request could block for 3 x 3 x 600 s = 90 minutes.
# max_retries=0 makes the application loop the single owner of the retry budget, so the worst case is
# `app_attempts x timeout` = 1800 s. The 600 s is the SDK's READ timeout (connect is 5 s), so it bounds
# a hung generation, not a dead endpoint. Env-tunable because very long prompts (prefill of ~1M
# tokens plus a long thinking budget) can legitimately need more.
CLIENT_TIMEOUT = float(os.environ.get("AD_DIFF_CLIENT_TIMEOUT", 600.0))
CLIENT_MAX_RETRIES = int(os.environ.get("AD_DIFF_CLIENT_MAX_RETRIES", 0))


# One shared client per (api_key, base_url), reused across calls: a fresh openai.OpenAI(...) per call
# pays connection setup on every request (measured: 4.2x lower throughput at concurrency 128).
_clients: dict[tuple[str, str], "openai.OpenAI"] = {}


_clients_lock = threading.Lock()   # callers are threaded (captioning, CLIP, the judge): one client per endpoint


def get_openai_client(api_key: str, base_url: str) -> "openai.OpenAI":
    key = (api_key, base_url)
    with _clients_lock:
        if key not in _clients:
            _clients[key] = openai.OpenAI(api_key=api_key, base_url=base_url,
                                          timeout=CLIENT_TIMEOUT, max_retries=CLIENT_MAX_RETRIES)
        return _clients[key]


# Cached per (hostname, port) for the lifetime of this process, so the server version is checked once
# per process rather than once per request.
_server_versions: dict[tuple[str, str], str] = {}


VERSION_UNAVAILABLE = "version-endpoint-unavailable"


class ServerIdentityUnavailableError(RuntimeError):
    """A cache entry matched its request, but the server it must be validated against did not answer GET /version (or a
    fingerprint probe failed on the network), so whether the entry is still valid cannot be decided. Raised INSTEAD of
    treating the entry as stale: deleting it would destroy a valid answer because of a network fault."""


# Fingerprints this process computed while a probe of their server failed on the NETWORK (timeout / connection error;
# a 404 render probe is a stable property of the server and does not count): such a fingerprint says nothing about the server.
_NETWORK_DEGRADED: set = set()          # (hostname, port, probe) of the failed probes
_DEGRADED_FINGERPRINTS: set = set()     # the fingerprint hashes computed from at least one of them


def check_server_identity(role: str, cached_version, current_version, cached_fingerprint=None, current_fingerprint=None) -> None:
    """Raise ServerIdentityUnavailableError when the current server could not be identified -- its version is
    VERSION_UNAVAILABLE, or its fingerprint was computed from a probe that failed on the network -- while the entry was written by
    an identified one. Called by every cache validator BEFORE its version / fingerprint comparisons, which delete on a mismatch.
    Entries written without the check (cached VERSION_UNAVAILABLE too) compare as before."""
    if current_version == VERSION_UNAVAILABLE and cached_version != VERSION_UNAVAILABLE:
        raise ServerIdentityUnavailableError(
            f"{role} cache: an entry written under server version {cached_version!r} cannot be validated, the server did not "
            f"answer GET /version. Not deleted and not re-queried: start the server (or fix the route to it) and rerun.")
    if (current_fingerprint is not None and current_fingerprint in _DEGRADED_FINGERPRINTS
            and cached_fingerprint != current_fingerprint):
        raise ServerIdentityUnavailableError(
            f"{role} cache: an entry cannot be validated, a probe of the server (/v1/models or the render probe) failed on the "
            f"network, so its fingerprint is incomplete. Not deleted and not re-queried.")


def get_server_version(hostname: str, port: str) -> str:
    # /version is vLLM's own endpoint, served at the server root rather than under /v1 (GET /version ->
    # {"version": "..."}, GET /v1/version -> 404) -- it isn't part of the OpenAI-compatible surface, so
    # this bypasses get_openai_client() and hits it directly. Used to detect a vLLM upgrade silently
    # changing generation/embedding behavior for an otherwise-identical cached request (e.g. a fixed
    # decoding bug between versions) -- see get_image_stats() for the analogous problem on the data side.
    #
    # A TIMEOUT here is not "the server is broken": a 10 s metadata GET can time out on a busy network
    # while the server is fine, and letting it out would abort a long run from inside get_vlm_output.
    # So a timeout or connection error degrades this ONE component of the cache key, the same way
    # RENDER_UNAVAILABLE below degrades the render probe on a 404 (and check_server_identity then
    # refuses to invalidate entries against it). An HTTP ERROR still raises -- a 500 from /version means
    # something is genuinely wrong with the server, not with the network. Memoised either way, so one
    # probe failure does not re-probe on every subsequent call.
    key = (hostname, port)
    if key not in _server_versions:
        try:
            response = httpx.get(f"http://{hostname}:{port}/version", timeout=10)
            response.raise_for_status()
            _server_versions[key] = response.json()["version"]
        except (httpx.TimeoutException, httpx.ConnectError, httpx.RemoteProtocolError) as e:
            logging.warning(
                f"Server {hostname}:{port} did not answer GET /version ({type(e).__name__}) -- cache "
                f"entries for this server cannot be checked against its vLLM version, so a silent "
                f"upgrade would NOT be detected. Recording {VERSION_UNAVAILABLE!r} so entries written "
                f"without the check never compare equal to entries written with it."
            )
            _server_versions[key] = VERSION_UNAVAILABLE
    return _server_versions[key]


RENDER_UNAVAILABLE = "render-endpoint-unavailable"

# All memoised per process, same lifetime and rationale as _server_versions above.
_model_infos: dict[tuple[str, str, str], dict] = {}
_render_probes: dict[tuple[str, str, str, str], object] = {}
_server_fingerprints: dict[tuple, str] = {}
_logged_salts: set = set()


MODEL_INFO_UNAVAILABLE = {"probe": "model-info-endpoint-unavailable"}


def get_model_info(hostname: str, port: str, model: str) -> dict:
    # /v1/models is the one capability probe available on every vLLM version, which is what makes it
    # worth having alongside the richer /render probe below: older vLLM builds (e.g. the v0.13.0
    # SigLIP 2 server) 404 on /render, so for those servers this is the *only* signal beyond the bare
    # version string. It matters most for the embedding server, whose max_model_len is what truncates
    # hypothesis text before it is embedded -- change --max-model-len between sweeps and every cached
    # hypothesis embedding silently corresponds to a different truncation, which feeds straight into
    # the ranker's AUROC.
    # Allowlisted, not hashed wholesale, and for a very concrete reason: `created` is a *request*
    # timestamp and `permission[0].id` is regenerated per request (measured: both change between two
    # calls 1.2s apart), so hashing the whole response would produce a different fingerprint on every
    # single call and invalidate the entire cache continuously.
    # Looked up by id rather than taking data[0] so that a server which also serves an unrelated
    # model does not shift this one's fingerprint.
    #
    # Like get_server_version above, a TIMEOUT here degrades this component instead of raising, for
    # the same reason: get_server_fingerprint calls all three probes, and any one unguarded 10 s
    # metadata GET would abort a long run. An HTTP error, and a model the server does not serve, both
    # still raise -- those are real faults, not network weather.
    #
    # The sentinel is a DICT, not a string, because callers also read fields off the result (e.g.
    # max_model_len for a context-length check): a dict with no "max_model_len" gives them None rather
    # than an AttributeError, which is why the warning below says so explicitly.
    key = (hostname, port, model)
    if key not in _model_infos:
        try:
            response = httpx.get(f"http://{hostname}:{port}/v1/models", timeout=10)
            response.raise_for_status()
        except (httpx.TimeoutException, httpx.ConnectError, httpx.RemoteProtocolError) as e:
            logging.warning(
                f"Server {hostname}:{port} did not answer GET /v1/models ({type(e).__name__}) -- cache "
                f"entries for this server cannot be checked against its model id or max_model_len, so a "
                f"silent --max-model-len change would NOT be detected. Recording "
                f"{MODEL_INFO_UNAVAILABLE!r} so entries written without the check never compare equal "
                f"to entries written with it. NOTE any caller reading max_model_len off this result "
                f"now gets None instead of the true value."
            )
            _model_infos[key] = dict(MODEL_INFO_UNAVAILABLE)
            _NETWORK_DEGRADED.add((hostname, port, "model_info"))
            return _model_infos[key]
        entries = response.json()["data"]
        matching = [e for e in entries if e.get("id") == model]
        if not matching:
            # Fail fast: a model name the server doesn't serve would fail at the first real request
            # anyway, so surface it here with the list of what *is* served instead.
            raise ValueError(
                f"Server {hostname}:{port} does not serve a model named {model!r}. "
                f"Models served: {[e.get('id') for e in entries]}"
            )
        _model_infos[key] = {k: matching[0].get(k) for k in ("id", "root", "max_model_len")}
    return _model_infos[key]


def get_cache_salt(role: str) -> dict:
    # Escape hatch for everything no endpoint reports. A server's launch flags can change generation
    # without changing anything observable through the API -- tensor/data-parallel size and the
    # attention backend change reduction order and kernels (hence numerics), --dtype/--quantization/
    # --kv-cache-dtype change precision, --seed changes sampling, and --reasoning-parser changes how
    # the response is split into content vs reasoning_content, both of which this repo now caches.
    # None of those are discoverable, so the only honest way to key on them is for whoever launches
    # the servers to say when they changed. Set AD_DIFF_CACHE_SALT (applies to every cache) and/or
    # AD_DIFF_CACHE_SALT_{LLM,VLM,CLIP} (that cache only) from whatever builds the server launch
    # command -- e.g. to the tensor-parallel size and attention backend it passes. Per-role as well as
    # global because these are separate containers with separate flags: changing the evaluator's
    # tensor-parallel size shouldn't invalidate hundreds of GB of cached image embeddings.
    # Unset means unset, i.e. exactly today's behaviour -- this costs nothing if unused.
    salts = {}
    for name in ("AD_DIFF_CACHE_SALT", f"AD_DIFF_CACHE_SALT_{role.upper()}"):
        value = os.getenv(name)
        if value:
            salts[name] = value
            if name not in _logged_salts:
                # Say it once: a salt silently invalidating a cache is exactly as confusing as a
                # cache silently *not* invalidating, which is what this whole mechanism is about.
                logging.info(f"{name}={value!r} is set and is included in the {role} cache fingerprint.")
                _logged_salts.add(name)
    return salts


def _get_render_probe(hostname: str, port: str, model: str, chat_template_kwargs: Optional[dict]) -> object:
    # /v1/chat/completions/render returns the rendered token_ids (covering the chat template and the
    # tokenizer) and the fully-resolved sampling_params (covering the defaults the server fills in
    # from generation_config.json for parameters the request leaves unset) -- without running the
    # model. Both matter here and neither is visible in the request: llm_sampling_params["qwen3-vl"]
    # is deliberately {} (the production proposer VLM) so no temperature/top_p/top_k is sent at all,
    # and "gpt-oss" (the evaluator) sets them to None, which openai-python puts on the wire as an
    # explicit null; measured, both resolve server-side to temperature=0.7, top_p=0.8, top_k=20.
    # Note this also subsumes --max-model-len for servers that have the endpoint, since the resolved
    # max_tokens is max_model_len minus the probe's prompt length (measured: 32759 against 32768).
    # Two fields by allowlist, for the same reason as get_model_info: request_id is the only field
    # measured to vary, and a fingerprint that flaps would spuriously invalidate the whole cache.
    key = (hostname, port, model, json.dumps(chat_template_kwargs, sort_keys=True))
    if key not in _render_probes:
        body = {
            "model": model,
            # Both roles, so a template change touching either is visible to the probe.
            "messages": [
                {"role": "system", "content": "ad-diff cache fingerprint probe"},
                {"role": "user", "content": "ad-diff cache fingerprint probe"},
            ],
        }
        if chat_template_kwargs is not None:
            # Probe the same template branch the real request will take (e.g. enable_thinking).
            body["chat_template_kwargs"] = chat_template_kwargs
        try:
            response = httpx.post(f"http://{hostname}:{port}/v1/chat/completions/render", json=body, timeout=30)
        except (httpx.TimeoutException, httpx.ConnectError, httpx.RemoteProtocolError) as e:
            # Same reasoning as get_server_version above: this is a 30 s metadata probe, and letting
            # its timeout out of here aborts the whole run from inside get_vlm_output. Degrade the
            # component, keep the run.
            logging.warning(
                f"Server {hostname}:{port} did not answer the /v1/chat/completions/render probe "
                f"({type(e).__name__}) -- cache entries cannot be checked against its chat template "
                f"or its sampling defaults."
            )
            _render_probes[key] = RENDER_UNAVAILABLE
            _NETWORK_DEGRADED.add((hostname, port, "render"))
            return _render_probes[key]
        if response.status_code == 404:
            # Endpoint postdates this server's vLLM (e.g. the v0.13.0 SigLIP 2 build 404s on it).
            # Degrade to the other components rather than failing the run, but say so loudly, and
            # record a distinct value so entries written without the check never silently compare
            # equal to entries written with it.
            logging.warning(
                f"Server {hostname}:{port} has no /v1/chat/completions/render endpoint -- cache entries "
                f"cannot be checked against its chat template or the sampling defaults it fills in for "
                f"unset parameters. A --chat-template override or a changed generation_config.json will "
                f"NOT be detected. Upgrading vLLM enables this check."
            )
            _render_probes[key] = RENDER_UNAVAILABLE
        else:
            response.raise_for_status()
            rendered = response.json()
            _render_probes[key] = {
                "token_ids": rendered["token_ids"],
                "sampling_params": rendered["sampling_params"],
            }
    return _render_probes[key]


def fingerprint_of(components: dict) -> str:
    """The fingerprint stored in every cache entry: the hash of the identity components {"model_info", "cache_salt"[, "render"]}."""
    return hash_key(json.dumps(components, sort_keys=True))


def get_server_fingerprint(hostname: str, port: str, model: str, role: str,
                           chat_template_kwargs: Optional[dict] = None, probe_render: bool = True) -> str:
    # Combined "is this still the same server, configured the same way" signal, stored in every cache
    # entry and compared on every hit (see utils_{llm,vlm,clip}.py). The vLLM version alone can't
    # answer that: a server at an unchanged version, answering a byte-identical request, still
    # produces different output if it was launched differently. Each component covers a different
    # slice of that; see the three helpers above for what each one does and does not catch.
    # Hashed rather than stored verbatim to keep entries small.
    # probe_render=False for the embedding server, which has no chat-completions endpoint to render
    # against -- there it would only ever produce the 404 warning, which would be pure noise.
    key = (hostname, port, model, role, json.dumps(chat_template_kwargs, sort_keys=True), probe_render)
    if key not in _server_fingerprints:
        components = {
            "model_info": get_model_info(hostname, port, model),
            "cache_salt": get_cache_salt(role),
        }
        if probe_render:
            components["render"] = _get_render_probe(hostname, port, model, chat_template_kwargs)
        _server_fingerprints[key] = fingerprint_of(components)
        if ((hostname, port, "model_info") in _NETWORK_DEGRADED
                or (probe_render and (hostname, port, "render") in _NETWORK_DEGRADED)):
            _DEGRADED_FINGERPRINTS.add(_server_fingerprints[key])
    return _server_fingerprints[key]


def get_image_stats(paths: List[str]) -> Dict[str, list]:
    # (mtime_ns, size) per path -- a cheap (single stat syscall, no file read) staleness check for
    # the path-based VLM/CLIP image caches: those key on file path rather than content (to avoid
    # paying base64-encoding/read cost on a cache hit), so a file replaced in place after being
    # cached -- e.g. a benchmark split regenerated, or an image swapped out in a future/custom
    # dataset -- would otherwise be served under the old cached response indefinitely. Not a content
    # hash on purpose: hashing means reading the whole file even on a cache hit, which defeats the
    # reason the key uses paths instead of inlined content in the first place. This can't catch every
    # mutation (a same-second overwrite that happens to produce an identical size could slip through),
    # but that's an acceptable residual risk for the scenario this guards against -- a dataset being
    # changed between runs, not a write racing a concurrent read of the same file.
    stats = {}
    for p in paths:
        st = os.stat(p)
        stats[p] = [st.st_mtime_ns, st.st_size]
    return stats


STAT_THREADS = 8   # get_image_stats_parallel's pool; a cold stat on a parallel file system is ~1.4 ms, I/O-bound, GIL released


def get_image_stats_parallel(paths: List[str], max_workers: int = STAT_THREADS) -> Dict[str, list]:
    """get_image_stats over a thread pool: the same {path: [mtime_ns, size]}, the cold stats of a 20k-image config in
    seconds instead of half a minute. Sequential for fewer than 64 paths or max_workers <= 1."""
    paths = list(paths)
    if max_workers <= 1 or len(paths) < 64:
        return get_image_stats(paths)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=int(max_workers), thread_name_prefix="stat") as pool:
        sts = list(pool.map(os.stat, paths))
    return {p: [st.st_mtime_ns, st.st_size] for p, st in zip(paths, sts)}


def image_stat_equal(stored, now) -> bool:
    # One [mtime_ns, size] record vs another, with the mtime compared in WHOLE SECONDS. Storage stays
    # nanoseconds; only the comparison is coarser. Why: some file systems (e.g. squashfs images) keep
    # whole-second mtimes, so an entry written where the same image had a sub-second mtime would never
    # match there -- every hit deleted and recomputed. The second is exactly the residual risk
    # get_image_stats() already accepts (a same-second overwrite with an identical size); nothing
    # beyond it is tolerated, and the size is still compared exactly.
    # Every image_stats freshness check routes through this: image_stats_match (VLM + CLIP),
    # components/embedding_cache.py, external/ProtoSim/addiff_activation_cache.py.
    if not (isinstance(stored, (list, tuple)) and isinstance(now, (list, tuple)) and len(stored) == len(now) == 2):
        return False
    try:
        return int(stored[0]) // 10**9 == int(now[0]) // 10**9 and int(stored[1]) == int(now[1])
    except (TypeError, ValueError):
        return False


_REALDIR_CACHE: Dict[str, str] = {}
_REALPATH_CACHE: Dict[str, str] = {}

# Path aliases: a machine that reaches the benchmark images through symlinks into other storage (e.g. a copy unpacked
# onto a local disk) resolves every image to that storage, so every image-keyed cache entry -- VLM, CLIP (key AND the
# file:// URL), emb_img, ProtoSim, the full-set feature reference -- would miss a cache written where the images sit at
# their canonical paths. AD_DIFF_PATH_ALIASES="<resolved prefix>=<canonical prefix>;..." maps a resolved prefix back to
# the canonical spelling AFTER resolution, so fast_realpath returns byte-identical strings to a machine that has the
# images at those paths. Unset or empty: no effect at all.
PATH_ALIASES_ENV = "AD_DIFF_PATH_ALIASES"
_PATH_ALIASES: Optional[List[Tuple[str, str]]] = None


class PathAliasError(ValueError):
    """A malformed AD_DIFF_PATH_ALIASES entry, or one whose canonical prefix does not resolve to its resolved prefix."""


def parse_path_aliases(spec: str) -> List[Tuple[str, str]]:
    """`<resolved>=<canonical>[;...]` -> [(resolved, canonical)], longest resolved prefix first.

    Refused (PathAliasError): an entry without exactly one '=', a prefix that is not absolute and normalised (no trailing
    slash, no '.' / '..' / '//') or is '/', a pair whose two sides are equal, a resolved prefix given twice, and -- the
    check that makes a typo fail loudly instead of filing every image under a name that does not reach it -- a canonical
    prefix whose os.path.realpath is not exactly its resolved prefix."""
    out: List[Tuple[str, str]] = []
    for entry in [e.strip() for e in (spec or "").split(";") if e.strip()]:
        if entry.count("=") != 1:
            raise PathAliasError(f"{PATH_ALIASES_ENV}: {entry!r} is not '<resolved prefix>=<canonical prefix>'")
        src, dst = (x.strip() for x in entry.split("="))
        for x in (src, dst):
            if not os.path.isabs(x) or os.path.normpath(x) != x or x == os.sep or x.startswith("//"):
                raise PathAliasError(f"{PATH_ALIASES_ENV}: {x!r} (in {entry!r}) is not an absolute, normalised path below /")
        if src == dst:
            raise PathAliasError(f"{PATH_ALIASES_ENV}: {entry!r} maps a prefix to itself")
        if any(s == src for s, _ in out):
            raise PathAliasError(f"{PATH_ALIASES_ENV}: the resolved prefix {src!r} is given twice")
        real = os.path.realpath(dst)
        if real != src:
            raise PathAliasError(f"{PATH_ALIASES_ENV}: {dst!r} resolves to {real!r}, not to {src!r}: the alias would file images "
                                 f"under a name that does not reach them")
        out.append((src, dst))
    return sorted(out, key=lambda sd: (-len(sd[0]), sd[0]))


def path_aliases() -> List[Tuple[str, str]]:
    """The process's aliases, parsed (and checked) once from AD_DIFF_PATH_ALIASES; logged once when there are any."""
    global _PATH_ALIASES
    if _PATH_ALIASES is None:
        aliases = parse_path_aliases(os.environ.get(PATH_ALIASES_ENV, ""))
        if aliases:
            print(f"[paths] {PATH_ALIASES_ENV}: {len(aliases)} alias(es): "
                  + "; ".join(f"{s} -> {d}" for s, d in aliases), file=sys.stderr, flush=True)
        _PATH_ALIASES = aliases
    return _PATH_ALIASES


def apply_path_alias(resolved: str) -> str:
    """`resolved` with its longest aliased prefix (on a path-component boundary) replaced by the canonical one."""
    for src, dst in path_aliases():
        if resolved == src or resolved.startswith(src + os.sep):
            return dst + resolved[len(src):]
    return resolved


_DIR_SYMLINKS_CACHE: Dict[str, Optional[set]] = {}


def _dir_symlinks(abs_dir: str) -> Optional[set]:
    """Names in `abs_dir` that are symlinks, or None if it cannot be read.

    One scandir answers the question for every file in the directory, because the kernel hands back
    the entry type alongside the name. The alternative -- one os.path.islink per path -- is a cold
    metadata round trip each time.
    """
    hit = _DIR_SYMLINKS_CACHE.get(abs_dir, False)
    if hit is not False:
        return hit
    try:
        result: Optional[set] = dir_listing.listing(abs_dir)[1]   # the listing main._dir_contents shares
    except OSError:
        result = None
    _DIR_SYMLINKS_CACHE[abs_dir] = result
    return result


def fast_realpath(path: str) -> str:
    """os.path.realpath(path), memoised by directory. Byte-identical output, much cheaper per image.

    realpath walks and resolves EVERY component, which is a cold metadata round trip per component on a
    network file system (benchmark patch paths may cross several symlink hops). Images arrive in huge
    batches sharing a handful of directories, so resolving the directory once and joining the basename
    does the same work once per directory instead of once per file.

    Exactness is not optional here: these strings ARE cache keys, so a result that differs from
    realpath's by even one character orphans every entry already stored. A basename that is itself a
    symlink -- the only case where resolving the directory alone would differ -- falls back to full
    realpath. Which basenames are symlinks is answered by ONE directory scan (dir_listing), not by one
    lstat per path: cold, an lstat costs about as much as the realpath it would save.

    Cached for the process lifetime. Patches are write-once; a file replaced in place is caught by
    the image_stats check, not by this, exactly as in serve/utils_clip.py's _resolve().

    Path aliases (AD_DIFF_PATH_ALIASES, see parse_path_aliases): the resolved path's aliased prefix is replaced by its
    canonical spelling. Without the variable the output is os.path.realpath's, as above.
    """
    hit = _REALPATH_CACHE.get(path)
    if hit is not None:
        return hit
    head, tail = os.path.split(path)
    if not tail or tail in (os.curdir, os.pardir):
        resolved = os.path.realpath(path)
    else:
        realdir = _REALDIR_CACHE.get(head)
        if realdir is None:
            realdir = os.path.realpath(head)
            _REALDIR_CACHE[head] = realdir
        resolved = os.path.join(realdir, tail)
        links = _dir_symlinks(realdir)
        if links is None:                    # unreadable directory: settle it the expensive way
            try:
                if os.path.islink(resolved):
                    resolved = os.path.realpath(resolved)
            except OSError:
                resolved = os.path.realpath(path)
        elif tail in links:                  # the basename IS a link: only these need resolving
            resolved = os.path.realpath(resolved)
    resolved = apply_path_alias(resolved)    # path aliases: identity when AD_DIFF_PATH_ALIASES is unset
    _REALPATH_CACHE[path] = resolved
    return resolved


def image_stats_match(stored: Optional[dict], paths: List[str], now: Optional[dict] = None) -> bool:
    """Does a stored image_stats record still describe `paths`, whatever spelling it was filed under?

    A plain `get_image_stats(paths) != stored` compares dict KEYS as well as values, so it answers
    "same files, unchanged?" only when both sides spell the paths identically. That is not a safe
    assumption: one location is often reachable under several names (symlinked mount points), and the
    caches are shared across checkouts and machines by design -- so the run that wrote an entry and the
    run that reads it may arrive by different names.

    That mismatch is not merely a missed hit. Where the cache KEY is normalised and the stats record
    is not -- get_vllm_embeddings() keys on _resolve(inp) while storing stats under the raw inp --
    two spellings collide on one key whose record can never match, so each run reads the other's
    entry as stale, DELETES it and re-queries the model server: permanent mutual invalidation.

    Comparing canonical paths keeps the freshness check exactly as strong: identity is pinned by the
    cache key, this only ever answers "unchanged since?", and a file genuinely replaced in place
    still fails on its [mtime_ns, size] value under any name. Values are compared by
    image_stat_equal (whole-second mtime, exact size).
    """
    if stored is None:
        return False
    # `now`: stats the caller already took for these paths (serve/utils_clip.py stats every input once, in a
    # thread pool, before its bulk lookup); a stat here is the default.
    now = get_image_stats(paths) if now is None else {p: now[p] for p in paths}

    def same(a: dict, b: dict) -> bool:
        return a.keys() == b.keys() and all(image_stat_equal(a[k], b[k]) for k in a)

    if same(stored, now):
        return True                      # same spelling: the overwhelmingly common case, no realpath
    return same({os.path.realpath(k): v for k, v in stored.items()},
                {os.path.realpath(k): v for k, v in now.items()})


def resize_image(image: Image.Image, size=(256, 256)) -> Image.Image:
    return image.resize(size)

def get_context_prompt(prompt_name: str, context_mode: str, is_benchmark_patch: bool = True,
                       bbox_coordinates: str | None = None) -> str:
    # Every dict-valued context-mode-dependent prompt (CAPTIONING_PROMPT, VLM_PROMPT,
    # VLM_USER_PROMPT_RESPONSE) is keyed by "full_image" vs. "<context_mode>_patch" rather than by
    # bare context_mode, because context_mode alone can't distinguish a genuine benchmark patch
    # (where a "tight crop"/"centered"/"annotated bbox" claim is actually true of the image) from an
    # arbitrary full image sharing the same context_mode value for lack of a better option (e.g. the
    # web-scraped split, run with context_mode=no_context because none of the patch-specific prompts
    # fit it either -- see main.py's infer_context_mode_from_path). is_benchmark_patch defaults to
    # True, the patch prompts. String-valued prompts (e.g. CLIP_FRIENDLY) ignore both context_mode and
    # is_benchmark_patch.
    # The coordinate registers (components/patch_views.py) carry a {coordinate_format} placeholder,
    # filled here from `bbox_coordinates` (the view's format); the box itself is sent as a text before
    # its image (prompts.IMAGE_BBOX_LABEL / CAPTION_BBOX_LABEL), never inside a prompt. A prompt without
    # an entry for a register (a baseline's own prompt dict, say) is refused with its name rather than
    # a bare KeyError.
    from components.patch_views import CONTEXT_MODES, COORDINATE_CONTEXT_MODES, COORDINATE_FORMAT_DESCRIPTIONS
    assert context_mode in CONTEXT_MODES, f"Invalid context mode: {context_mode}"
    prompt = getattr(prompts, prompt_name)
    if isinstance(prompt, dict):
        key = f"{context_mode}_patch" if is_benchmark_patch else "full_image"
        if key not in prompt:
            raise ValueError(f"prompt {prompt_name} has no entry for context mode {context_mode!r} (key {key!r}); "
                             f"it supports {sorted(prompt)}")
        prompt = prompt[key]
    elif not isinstance(prompt, str):
        raise ValueError("Prompt must be either a string or a dictionary.")
    if "{coordinate_format}" in prompt:
        if context_mode not in COORDINATE_CONTEXT_MODES or bbox_coordinates not in COORDINATE_FORMAT_DESCRIPTIONS:
            raise ValueError(f"prompt {prompt_name} [{context_mode}] needs a bbox coordinate format, got {bbox_coordinates!r}")
        prompt = prompt.replace("{coordinate_format}", COORDINATE_FORMAT_DESCRIPTIONS[bbox_coordinates])
    return prompt

def merge_images_horizontally(images: List[Image.Image], gap: int = 10) -> Image.Image:
    imgs = [resize_image(image) for image in images]
    total_width = sum(img.width for img in imgs) + gap * (len(imgs) - 1)
    height = imgs[0].height

    merged = Image.new("RGB", (total_width, height))

    x_offset = 0
    for img in imgs:
        merged.paste(img, (x_offset, 0))
        x_offset += img.width + gap

    return merged


def merge_images_vertically(images: List[Image.Image], gap: int = 10) -> Image.Image:
    imgs = images
    total_height = sum(img.height for img in imgs) + gap * (len(imgs) - 1)
    width = max(img.width for img in imgs)

    merged = Image.new("RGB", (width, total_height))

    y_offset = 0
    for img in imgs:
        merged.paste(img, (0, y_offset))
        y_offset += img.height + gap

    return merged


def save_data_diff_image(dataset1: List[Dict], dataset2: List[Dict], save_path: str):
    assert len(dataset1) == len(dataset2), "Datasets must be of the same length"
    n_images = len(dataset1)

    # Load images into memory as PIL Image objects
    images_dataset1 = [Image.open(item["path"]) for item in dataset1]
    images_dataset2 = [Image.open(item["path"]) for item in dataset2]

    # Merge images from the same dataset horizontally
    merged_images_dataset1_first = merge_images_horizontally(
        images_dataset1[: n_images // 2]
    )
    merged_images_dataset1_second = merge_images_horizontally(
        images_dataset1[n_images // 2 :]
    )
    merged_images_dataset2_first = merge_images_horizontally(
        images_dataset2[: n_images // 2]
    )
    merged_images_dataset2_second = merge_images_horizontally(
        images_dataset2[n_images // 2 :]
    )

    # Merge the resulting images from different datasets vertically
    final_merged_image = merge_images_vertically(
        [
            merged_images_dataset1_first,
            merged_images_dataset1_second,
            merged_images_dataset2_first,
            merged_images_dataset2_second,
        ]
    )

    # Save the merged image
    final_merged_image.save(save_path)


# Cache access goes through the pluggable backends in serve/cache_backends.py (a local LMDB per role,
# or one Valkey server shared by many processes and machines -- see that module's docstring for the
# semantics and environment variables). `cache` below is whatever open_cache() returned. The
# SEMANTICS are backend-guaranteed:
#   - save is FIRST-WRITE-WINS: concurrent writers racing on one key converge on a single frozen
#     value (arbitrary but stable -- what cross-baseline comparability requires); a later call can
#     never correct a present entry by overwriting.
#   - delete_from_cache is therefore the only way to invalidate, used by the staleness checks in
#     utils_{llm,vlm,clip}.py the moment a present entry must not be served again; repopulation
#     then flows through the normal first-write-wins save, so concurrent refillers still converge.
from serve.cache_backends import hash_key, open_cache  # noqa: F401  (re-exported)


def get_from_cache(key: str, cache) -> Optional[str]:
    assert USE_CACHE
    return cache.get(key)


def save_to_cache(key: str, value: str, cache):
    assert USE_CACHE
    cache.put_if_absent(key, value)


def delete_from_cache(key: str, cache):
    assert USE_CACHE
    cache.delete(key)
