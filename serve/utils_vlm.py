# file modified from original Apache-2.0 licensed code from https://github.com/Understanding-Visual-Datasets/VisDiff
# see LICENSE and NOTICE files in the root directory for details

import json
import logging
import base64
import math
import io
import re
import time

logging.basicConfig(level=logging.INFO)

import os
from typing import Dict, List

import lmdb

from serve.global_vars import VLM_CACHE_FILE, USE_CACHE, VLLM_PORT
from serve.endpoints import resolve_endpoint, server_slot
from serve.utils_general import get_from_cache, save_to_cache, delete_from_cache, get_openai_client, get_image_stats, image_stats_match, get_server_version, get_server_fingerprint, open_cache, fast_realpath, check_server_identity

from serve.llm_sampling_params import llm_sampling_params
from serve.cache_backends import claim_leased, end_claim, store_claimed   # claims are short leases renewed while the claimant works


class TruncatedVLMOutputError(RuntimeError):
    """The server stopped before finishing (finish_reason != "stop"), or returned nothing.

    A RuntimeError subclass, so every `except RuntimeError` and every caller that just lets it
    propagate handles it. It has a name of its own so that the retry loop in get_vlm_output does
    NOT retry it (the request is deterministic, so a retry reproduces it exactly and costs 3x the
    time) and so that logs tell it apart from a transport fault.
    """

if USE_CACHE:
    vlm_cache = open_cache("vlm", VLM_CACHE_FILE)

# A VLM cache MISS IS CLAIMED once across workers and the others wait for the answer (the same mechanism as the CLIP cache,
# serve/utils_clip.py). Arms that share a proposer configuration send IDENTICAL requests (same key) and miss together; without
# in-flight dedupe each would call the server and sample its own answer, and arms compared on the same proposals would not
# rest on the same proposals. A miss writes a pending marker under the key (SET NX with expiry on Valkey, put-if-absent on
# LMDB) and calls the server only if the claim succeeded; a worker that finds the marker polls for the value instead, claims
# again when the marker is gone (the claimant stored nothing and released it: every exit without a stored value releases --
# a transport failure, a truncated answer, any exception) and calls the server itself only after outwaiting a marker twice
# (its claimant died without releasing; the answer then replaces the stale marker). The claimant replaces its own marker by
# the value. Keys and stored values do not depend on the claim; nothing changes with the cache off, with a degraded Valkey
# (claim = True) or with a cache object that has no claim (test doubles).
VLM_PENDING_KEY = "__pending__"
VLM_CLAIM_TTL_S = 1800        # the longest a claimant holds a marker (its MAX HOLD; the marker is a CLAIM_LEASE_S lease renewed until then)
VLM_CLAIM_WAIT_S = 1800.0     # how long a waiter outwaits a marker before calling the server itself (a claimant SIGKILLed mid-request)
_PENDING = object()           # _get_cached_vlm_output: "another worker is answering this very request"


def _pending_marker() -> str:
    return json.dumps({VLM_PENDING_KEY: True, "by": f"{os.uname().nodename}:{os.getpid()}", "t": time.time()})


def _is_pending(raw) -> bool:
    if raw is None or VLM_PENDING_KEY not in raw:
        return False
    try:
        return bool(json.loads(raw).get(VLM_PENDING_KEY))
    except (json.JSONDecodeError, AttributeError):
        return False


def _downscaled_size(size, max_image_edge: int):
    """Target (w, h) preserving aspect ratio, or None if the image is already within budget."""
    w, h = size
    longest = max(w, h)
    if longest <= max_image_edge:
        return None
    scale = max_image_edge / longest
    return max(1, round(w * scale)), max(1, round(h * scale))


def max_image_edge_for(served_context: int, n_images: int, max_tokens: int, text_allowance: int = 4096) -> int:
    """The per-arm image cap -- the longest edge at which `n_images` images in one request cannot
    overflow a context of `served_context` tokens whatever the dataset. One vision token per 32 x 32 px plus two delimiters
    per image, and the worst case is a square image, so the per-image budget b = (L - M - T) / n - 2 caps the edge at
    32 * floor(sqrt(b)). M is the completion budget (the arm's max_tokens), T the text allowance (prompts and labels; a
    coordinate view adds ~32 tokens per image). At M = 512, T = 4096: 200 images -> 768 at 128k / 1120 at 262k, 40 images
    -> 1760 / 2560. Arms carry the number (it is part of the VLM cache key); tests/test_paper_arms.py recomputes it."""
    budget = (served_context - max_tokens - text_allowance) // n_images - 2
    if budget < 1:
        raise ValueError(f"no image fits: context {served_context}, {n_images} images, max_tokens {max_tokens}, text {text_allowance}")
    return 32 * math.isqrt(budget)


def paint_bbox(image, box, color, thickness):
    """Paint `box` = [x0, y0, x1, y1] (pixels of `image`) the way data/extract_image_patches.py paint_bbox() paints the
    benchmark's red boxes: `thickness` one-pixel rectangles growing OUTWARD from the box, in `color`. In place; returns image."""
    from PIL import ImageDraw
    x0, y0, x1, y1 = (int(v) for v in box)
    draw = ImageDraw.Draw(image)
    for t in range(int(thickness)):
        draw.rectangle([x0 - t, y0 - t, x1 + t, y1 + t], outline=tuple(int(c) for c in color))
    return image


def paint_tag(paint: dict) -> str:
    """The cache-key suffix of a paint spec {"bbox": [x0, y0, x1, y1], "color": [r, g, b], "thickness": t}. Painting
    changes the pixels behind an image path without changing the path, so it is keyed explicitly, like `#max_image_edge=N`."""
    if not isinstance(paint, dict) or set(paint) != {"bbox", "color", "thickness"} or len(paint["bbox"]) != 4 or len(paint["color"]) != 3:
        raise ValueError(f"paint spec must be {{bbox: [x0, y0, x1, y1], color: [r, g, b], thickness: t}}, got {paint!r}")
    box, color, th = [int(v) for v in paint["bbox"]], [int(v) for v in paint["color"]], int(paint["thickness"])
    if box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError(f"paint spec: empty box: {paint!r}")
    if th < 1:
        raise ValueError(f"paint spec: no thickness: {paint!r}")
    return f"bbox{'-'.join(map(str, color))}-th{th}@{','.join(map(str, box))}"


def _painted_image_base64(image_path, max_image_edge, paint):
    """Decode at native resolution, paint the box, then (if capped) downscale as get_image_base64 does, and re-encode
    (JPEG quality 90, the capped arms' encoder): a painted image is never the original bytes."""
    from PIL import Image
    paint_tag(paint)   # validates the spec
    with Image.open(image_path) as im:
        img = im.convert("RGB")
    paint_bbox(img, paint["bbox"], paint["color"], paint["thickness"])
    if max_image_edge is not None:
        target = _downscaled_size(img.size, max_image_edge)
        if target is not None:
            img = img.resize(target, Image.LANCZOS)
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=90)
    return base64.b64encode(buffer.getvalue()).decode('utf-8')


def get_image_base64(image_path, max_image_edge: int | None = None, paint: dict | None = None):
    """Base64 of the image, optionally downscaled so its longest edge is <= max_image_edge; `paint` (a painted view)
    paints the object's box into it first, at native resolution (see _painted_image_base64). None = unchanged path below.

    Why the cap exists. Qwen3-VL spends one visual token per 32x32 px (patch_size 16 x
    spatial_merge_size 2), so an image's token cost grows with its AREA, and a prompt built from a
    fixed NUMBER of images has no bounded cost unless their resolution is bounded too. The
    benchmark's patches are not pre-normalised: over the annotation-filtered split, 47% of Waymo
    vehicle patches and 21% of nuImages ones exceed 512 px, up to 1920 px = 2400 tokens for a
    single image against the 256 a 512x512 image costs.

    Capping the longest edge caps tokens/image at (max_image_edge/32)^2 -- 256 at 512 px, 64 at
    256 px -- which is what makes a constant images-per-set budget valid across the whole benchmark
    regardless of what any individual patch happens to measure.

    An image already inside the cap is sent as its ORIGINAL bytes rather than re-encoded, so it is
    byte-identical to what every uncapped arm sends and cannot drift from a re-compression pass.
    """
    if paint is not None:
        return _painted_image_base64(image_path, max_image_edge, paint)
    if max_image_edge is None:
        with open(image_path, 'rb') as file:
            return base64.b64encode(file.read()).decode('utf-8')

    from PIL import Image  # local: only the capped arms need PIL, and it is not in requirements.txt

    with Image.open(image_path) as probe:
        target = _downscaled_size(probe.size, max_image_edge)
        if target is None:
            with open(image_path, 'rb') as file:
                return base64.b64encode(file.read()).decode('utf-8')
        # draft() lets libjpeg do the bulk of the reduction in the DCT domain during decode, which
        # is most of the speedup at 14,400 images per request; it only ever overshoots the target,
        # so the exact resize below still runs.
        probe.draft("RGB", target)
        resized = probe.convert("RGB").resize(target, Image.LANCZOS)

    buffer = io.BytesIO()
    resized.save(buffer, format="JPEG", quality=90)
    return base64.b64encode(buffer.getvalue()).decode('utf-8')


def _get_cached_vlm_output(key: str, image_paths: list[str], vllm_version: str, fingerprint: str):
    """(content, reasoning) of a valid entry; None on a miss (an invalid entry is deleted first); _PENDING while another
    worker holds the key -- a reader never deletes a marker, its claimant replaces or releases it."""
    cached_value = get_from_cache(key, vlm_cache)
    if cached_value is None:
        return None
    if _is_pending(cached_value):
        return _PENDING
    return _validate_vlm_entry(key, cached_value, image_paths, vllm_version, fingerprint)


def _validate_vlm_entry(key: str, cached_value: str, image_paths: list[str], vllm_version: str,
                        fingerprint: str) -> tuple[str, str] | None:
    try:
        cached = json.loads(cached_value)
        content, reasoning, stats, cached_version = cached["content"], cached["reasoning"], cached["image_stats"], cached["vllm_version"]
        cached_fingerprint = cached["server_fingerprint"]
    except (json.JSONDecodeError, KeyError, TypeError):
        # Entry was written under an older value schema (the key format didn't change, only what's
        # stored under it did) -- treat as a miss rather than crashing on a caching-layer
        # implementation detail. Deleted so the re-query below can actually repopulate it; see
        # delete_from_cache().
        logging.warning("VLM cache entry uses an outdated/incompatible format -- treating as a miss and re-querying the VLM.")
        delete_from_cache(key, vlm_cache)
        return None
    # Poison from before the write-path guard below existed: an entry whose content is null or "".
    # Those were written when a truncated generation (finish_reason='length', everything in
    # reasoning_content) was cached unconditionally, and because save_to_cache is first-write-wins
    # they can never be overwritten in place -- so without this the request is permanently
    # unanswerable, and the failure survives every rerun looking like a fresh one. Delete and treat
    # as a miss, exactly like the outdated-schema branch above, so the poison self-heals on contact.
    if not content:
        logging.warning(
            f"VLM cache entry has empty content (finish_reason={cached.get('finish_reason')!r}) -- a "
            f"truncated generation cached before this was guarded. Deleting and re-querying."
        )
        delete_from_cache(key, vlm_cache)
        return None
    # image_stats guards the path-based key above against a file changed in place since caching
    # (e.g. a dataset/benchmark split regenerated or an image swapped out) -- see get_image_stats()
    # for why mtime+size rather than a content hash.
    if not image_stats_match(stats, image_paths):
        logging.warning(
            f"VLM cache entry matched on request content but the on-disk image(s) changed since it "
            f"was cached (mtime/size mismatch) -- treating as a miss and re-querying the VLM. Image "
            f"paths: {image_paths}"
        )
        delete_from_cache(key, vlm_cache)
        return None
    check_server_identity("VLM", cached_version, vllm_version, cached_fingerprint, fingerprint)   # an unidentified server never invalidates an entry
    if cached_version != vllm_version:
        # A cache hit on identical request content doesn't guarantee an identical response if the
        # server itself changed underneath it (e.g. a decoding bug fixed between vLLM versions).
        logging.warning(
            f"VLM cache entry was cached under vLLM version {cached_version!r}, but the server is now "
            f"running {vllm_version!r} -- treating as a miss and re-querying the VLM."
        )
        delete_from_cache(key, vlm_cache)
        return None
    if cached_fingerprint != fingerprint:
        # Same vLLM version, but the server now renders this request differently or resolves
        # different sampling defaults for it -- see get_server_fingerprint().
        logging.warning(
            f"VLM cache entry was cached under a different server fingerprint ({cached_fingerprint} "
            f"!= {fingerprint}): the chat template, tokenizer, or the sampling defaults the server "
            f"fills in for unset parameters have changed -- treating as a miss and re-querying the VLM."
        )
        delete_from_cache(key, vlm_cache)
        return None
    return content, reasoning


# What to do when the VLM stops because it hit max_tokens. An explicit mode, not a boolean:
# "tolerate a truncation" is not one behaviour, and conflating the two cost a round of sweeps.
#
#   "raise"   (default) TruncatedVLMOutputError. The repo's fail-fast policy: a truncated
#             generation is usually wrong, not merely short, and it must never be cached.
#   "partial" return the text that did arrive. Correct only where something downstream re-ranks
#             or re-scores it, so a short result costs candidates rather than correctness -- the
#             hypothesis list under CLIPRanker (main.py refuses it under NullRanker, where the
#             proposer's order IS the ranking).
#   "drop"    return "" and let the consumer's own missing-caption path handle it. Correct where
#             the text is CONSUMED WHOLE by something with a cost that scales in its length.
#
# The distinction "partial" vs "drop" is about where the text lands. A tolerated caption may be
# embedded LOCALLY in batches (sentence_transformers pads every text of a batch to the longest), so
# one runaway caption at the embedder's token ceiling multiplies the activation memory of its whole
# batch (gigabytes instead of megabytes); a hypothesis list goes to a separate server that batches
# on its own terms. Dropping loses nothing worth keeping: these generations are runaways on patches
# the captioner itself describes as very blurry or dark, one caption out of thousands, and
# HypotheSAEs zero-fills that row with the right meaning (an image with no caption fires no neuron).
_TRUNCATION_MODES = ("raise", "partial", "drop")


VLM_MODEL_FAMILIES = ("qwen3-vl", "qwen3.8", "qwen3.5")   # substrings of the served model names this seam knows how to drive


def _wait_for_claimant(key: str, image_paths: list[str], vllm_version: str, fingerprint: str) -> tuple[str, str] | None:
    """The answer another worker is producing for this key, or None when its marker is gone (released: it stored nothing),
    when the value it stored is not valid for us, or after VLM_CLAIM_WAIT_S (a claimant that died without releasing)."""
    t0 = time.time()
    deadline, delay = t0 + VLM_CLAIM_WAIT_S, 0.2
    while time.time() < deadline:
        time.sleep(delay)
        delay = min(delay * 1.5, 5.0)
        raw = get_from_cache(key, vlm_cache)
        if raw is None:
            logging.info(f"VLM cache: the worker answering this request released its claim after {time.time() - t0:.0f} s; calling the server here")
            return None
        if _is_pending(raw):
            continue
        got = _validate_vlm_entry(key, raw, image_paths, vllm_version, fingerprint)
        if got is not None:
            logging.info(f"VLM cache: used another worker's answer after waiting {time.time() - t0:.0f} s")
        return got
    logging.warning(f"VLM cache: waited {VLM_CLAIM_WAIT_S:.0f} s for another worker's answer to this request; calling the server here")
    return None


def _store_vlm_output(key: str, value: str, claimed: bool, takeover: bool, marker) -> None:
    """The answer under the key, first-write-wins. A claimant first removes its OWN marker (checked: on Valkey an
    expired marker may have been re-claimed by another worker, whose marker then stays and whose answer wins); a takeover removes
    whatever pending marker is there (its claimant is dead; on LMDB a marker never expires)."""
    if claimed or takeover:
        raw = get_from_cache(key, vlm_cache)
        if raw is not None and (_is_pending(raw) if takeover else raw == marker):
            store_claimed(vlm_cache, key, raw, value)   # marker -> value atomically, the key never empty
            return
    save_to_cache(key, value, vlm_cache)


def _release_claim(key: str, marker: str) -> None:
    """A claimant that stores nothing (a failed request, a truncated answer, an exception) frees the key for the waiters."""
    try:
        if get_from_cache(key, vlm_cache) == marker:
            delete_from_cache(key, vlm_cache)
    except Exception as e:      # never mask the exception that brought us here
        logging.warning(f"VLM cache: could not release the pending marker: {e}")


def vlm_model_supported(model: str) -> bool:
    return any(f in model.lower() for f in VLM_MODEL_FAMILIES)


def structured_output_regex(spec) -> str | None:
    """The regex vLLM constrains the answer to (`extra_body.structured_outputs.regex`; the older `guided_regex` was removed
    in vLLM 0.12). `spec` is an arm's `proposer.structured_output`: None (no constraint), {"regex": "..."} verbatim, or
    {"bullets": N[, "max_chars": M][, "min_bullets": K][, "alternative": A]} = N lines (K..N with min_bullets) of "* " plus
    1..M characters that are neither a newline, "*" nor a double quote (ASCII or curly; M defaults to 200); `alternative`
    (capital words, e.g. "NO DIFFERENCE") allows exactly that sentence instead of the list. The bullet form is what
    VLM_SYSTEM_PROMPT / VLM_SYSTEM_PROMPT_ZEROSHOT ask for and what the list parser expects; constrained this way an answer
    can hold no preamble ("Based on the visual content ..., here are ..."), which the parser would otherwise take for
    hypothesis #1, no blank line, no epilogue and no runaway. With greedy decoding the result stays deterministic: argmax
    under a mask that bites only where the free answer would have left the format.

    What the servers enforce: vLLM 0.28.0 applies the regex through xgrammar, but xgrammar < 0.2.8 does not mask the
    non-ASCII members of a negated class, so curly quotes can still appear inside an item (rarely). vLLM 0.11.0 with
    --async-scheduling (documented there as not supporting structured outputs) accepts the field and enforces nothing; the
    regex still is part of the request and so of the cache key."""
    if spec is None:
        return None
    if isinstance(spec, dict) and "regex" in spec and len(spec) == 1:
        return str(spec["regex"])
    if isinstance(spec, dict) and "bullets" in spec and set(spec) <= {"bullets", "max_chars", "min_bullets", "alternative"}:
        n, m = int(spec["bullets"]), int(spec.get("max_chars", 200))
        k = int(spec.get("min_bullets", n))   # e.g. the describers allow 1..N lines
        if n < 1 or m < 1 or k < 1 or k > n:
            raise ValueError(f"structured_output: bullets and max_chars must be positive and 1 <= min_bullets <= bullets, got {spec!r}")
        item = r'\* [^\n*"“”]{1,' + str(m) + "}"   # no double quote, ASCII or curly, inside an item
        if k == n:
            lines = (f"({item}\n){{{n - 1}}}" if n > 1 else "") + item      # exactly N lines
        else:
            lines = item + f"(\n{item}){{{k - 1},{n - 1}}}"                 # between k and N lines
        alt = spec.get("alternative")
        if alt is None:
            return lines
        # The null-mode answer -- the list OR exactly this sentence (e.g. "NO DIFFERENCE"). Capitals and single spaces only,
        # written into the regex verbatim (no escaping a server's regex dialect might read differently).
        if not isinstance(alt, str) or not re.fullmatch(r"[A-Z]+( [A-Z]+)*", alt):
            raise ValueError(f"structured_output.alternative must be capital words separated by single spaces, got {alt!r}")
        return f"({alt}|{lines})"
    raise ValueError(f"structured_output must be None, {{'regex': ...}} or {{'bullets': N[, 'max_chars': M][, 'min_bullets': K]"
                     f"[, 'alternative': A]}}, got {spec!r}")


def presence_penalty_override(value) -> float | None:
    """An arm's `proposer.presence_penalty` -- None (the key absent: the model entry's penalty) or a number in vLLM's range
    [-2, 2], sent IN PLACE OF the entry's value on that proposer's calls only (greedy and sampled alike, as the entry's is).
    The captioner never reads it, so caption requests are unaffected."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not -2.0 <= float(value) <= 2.0:
        raise ValueError(f"proposer.presence_penalty must be a number in [-2, 2] (or absent), got {value!r}")
    return float(value)


def vlm_extra_args(model: str, thinking: bool = False, greedy: bool = False, max_tokens: int | None = None, structured_output=None, temperature: float | None = None, sampling_seed: int | None = None, presence_penalty: float | None = None) -> dict:
    """The sampling and completion arguments get_vlm_output sends for `model` -- part of the cache key. One function,
    shared with vlm_cache_key(), so a re-derived key is the request's key by construction."""
    if "qwen3-vl" in model.lower():
        # Not "qwen3" -- that's the text-only Qwen3 entry (max_tokens=256 for non_thinking),
        # a copy-paste slip that silently truncated every VLM caption/hypothesis-list response
        # at 256 tokens instead of using "qwen3-vl"'s own (currently default-params) entry.
        llm_param_set = llm_sampling_params["qwen3-vl"]
    elif "qwen3.8" in model.lower():
        llm_param_set = llm_sampling_params["qwen3.8"]   # Qwen3.8-27B, a dense native VLM
    elif "qwen3.5" in model.lower():
        llm_param_set = llm_sampling_params["qwen3.5"]
    else:
        raise ValueError(f"Model {model} not supported.")
    llm_param_set = llm_param_set["thinking" if thinking else "non_thinking"]
    if llm_param_set == {}:  # default params
        extra_args = dict(
            max_tokens=81920 if thinking else 2048,
            extra_body={
                "chat_template_kwargs": {"enable_thinking": thinking},
            }
        )
    else:
        extra_args = dict(
            max_tokens=llm_param_set["max_tokens"],
            temperature=llm_param_set["temperature"],
            top_p=llm_param_set["top_p"],
            extra_body={
                "top_k": llm_param_set["top_k"],
                "chat_template_kwargs": {"enable_thinking": thinking},
            },
        )
        if llm_param_set.get("presence_penalty") is not None:
            # Sent whenever the entry defines it, GREEDY CALLS INCLUDED (as the LLM path does): without it Qwen3.8's
            # greedy proposer ran away in ~5 % of the two-stage rounds (one-line " / "-separated lists that never stop),
            # the repetition the model card's 1.5 non-thinking penalty exists for. With temperature 0 / top_k 1 the call
            # is still deterministic: argmax over the penalised logits. Entries without a penalty (Qwen3-VL) send none.
            extra_args["presence_penalty"] = llm_param_set["presence_penalty"]
    pp = presence_penalty_override(presence_penalty)
    if pp is not None:
        # The arm's own penalty replaces the entry's (or is added where the entry has none). None leaves the payload, and
        # so the cache key, unchanged.
        extra_args["presence_penalty"] = pp
    if max_tokens is not None:
        # Explicit completion budget, for callers that have to fit prompt AND completion inside a
        # fixed max_model_len (vLLM rejects the whole request when prompt + max_tokens exceeds
        # max_model_len, so this is a hard failure, not a truncation).
        extra_args["max_tokens"] = max_tokens
    if greedy:
        # Opt-in, default False. Mirrors get_llm_output's greedy branch -- sampling only buys anything
        # when a caller selects the best of multiple candidates; a caller generating exactly one output
        # per request (e.g. one caption per image, one caption per prototype) gets pure decoding noise
        # from temperature>0 instead.
        extra_args["temperature"] = 0.
        extra_args["top_p"] = 0.1
        extra_args.setdefault("extra_body", {})["top_k"] = 1
    # An explicit sampling temperature and a per-request seed, for a caller that wants several DISTINCT sampled answers to
    # one prompt through the cache (HypotheSAEs' image tier: n candidate namings per neuron, one seed each). Both are part
    # of the payload, hence of the key; None leaves both untouched.
    if temperature is not None:
        if greedy:
            raise ValueError("get_vlm_output: temperature and greedy=True are exclusive (greedy pins temperature 0)")
        extra_args["temperature"] = float(temperature)
    if sampling_seed is not None:
        extra_args["seed"] = int(sampling_seed)
    regex = structured_output_regex(structured_output)
    if regex is not None:
        # Part of the payload, hence of the cache key -- an arm that constrains its answers is its own population.
        extra_args.setdefault("extra_body", {})["structured_outputs"] = {"regex": regex}
    return extra_args


class ImageEmbeds:
    """An image given to the VLM as precomputed visual tokens -- vLLM's `image_embeds` content part
    (server flag --enable-mm-embeds) -- instead of pixels. May stand anywhere get_vlm_output takes an image path.
      ref           names the tensor's CONTENT for the cache key: the request is keyed with `ref` in place of the tensor, as an
                    image is keyed by its path instead of its bytes. It must determine the tensor (inputs, weights, recipe).
      source_paths  the images the tensor was computed from: their mtime + size are recorded and checked on every hit, as an
                    image's are, so a regenerated source image is a miss. May be EMPTY when `ref` itself pins the sources'
                    stats (the full-set feature arms: thousands of sources, a digest of their (path, mtime, size) in the ref).
      grid_thw      the (t, h, w) patch grid the tokens stand for (tokens = t * h * w / merge**2); vLLM places the M-RoPE
                    positions of the tokens from it, as for a real image of that grid.
      tensor_fn     () -> torch.Tensor (tokens, hidden): called only when the request is actually SENT (a miss), so a cache
                    hit computes nothing and loads no model.
    Wire form (vLLM 0.28 chat_utils.parse_image_embeds / ImageEmbeddingMediaIO): {"type": "image_embeds", "image_embeds":
    {"image_embeds": b64(torch.save(tensor (tokens, hidden))), "image_grid_thw": b64(torch.save(int64 [t, h, w]))}} -- one item per
    part."""

    def __init__(self, ref: str, source_paths, grid_thw, tensor_fn):
        if not isinstance(ref, str) or not ref:
            raise ValueError("ImageEmbeds.ref must be a non-empty string")
        self.ref, self.source_paths = ref, [str(p) for p in source_paths]
        self.grid_thw = tuple(int(x) for x in grid_thw)
        if len(self.grid_thw) != 3 or min(self.grid_thw) < 1:
            raise ValueError(f"ImageEmbeds.grid_thw must be three positive ints, got {grid_thw!r}")
        self.tensor_fn = tensor_fn

    def key_part(self) -> dict:
        return {"type": "image_embeds", "image_embeds": {"ref": self.ref, "image_grid_thw": list(self.grid_thw)}}

    @staticmethod
    def tensor_base64(tensor) -> str:
        import torch
        buf = io.BytesIO()
        torch.save(tensor.detach().cpu().contiguous(), buf)
        return base64.b64encode(buf.getvalue()).decode("ascii")

    def wire_part(self) -> dict:
        import torch
        t = self.tensor_fn()
        if t.ndim != 2:
            raise ValueError(f"ImageEmbeds: the tensor must be (tokens, hidden), got {tuple(t.shape)}")
        return {"type": "image_embeds", "image_embeds": {
            "image_embeds": self.tensor_base64(t),
            # ONE item's grid, shape (3,): vLLM 0.28 stacks every key over the request's items (chat_utils._merge_embeds), so
            # (3,) -> (n_items, 3) and grid.prod(-1) sizes each item; a (1, 3) grid would become (1, 1, 3), which the server
            # refuses ("size_per_item should be a 1-D tensor").
            "image_grid_thw": self.tensor_base64(torch.tensor(list(self.grid_thw), dtype=torch.int64))}}


def _source_paths(items) -> list:
    """The image files behind a request's image items: a path is itself, an ImageEmbeds its source_paths."""
    out = []
    for it in items or []:
        out.extend(it.source_paths if isinstance(it, ImageEmbeds) else [it])
    return out


def vlm_messages(prompt: str | None, images: list, *, images2: list | None = None, prompt2: str | None = None, prompt3: str | None = None,
                 system_prompt: str | None = None, image_texts: list | None = None, image_texts2: list | None = None,
                 image_paints: list | None = None, image_paints2: list | None = None, image_ref=lambda p, paint=None: p,
                 embeds_part=lambda e: e.key_part()) -> list:
    """The chat messages of a get_vlm_output request, with each image rendered by `image_ref(path, paint)` (a cache-key
    reference or the base64 data URL). image_texts / image_texts2 (coordinate views): one text right before its image.
    image_paints / image_paints2 (painted views): one paint spec (or None) per image, see paint_tag.
    An ImageEmbeds item renders as `embeds_part(item)` (its key form by default, its wire form when sent), and `prompt`
    None leaves out the leading text part (the image then comes first, as in the feature decoder's template)."""
    def _one(image, paint):
        if isinstance(image, ImageEmbeds):
            if paint is not None:
                raise ValueError("an ImageEmbeds item cannot be painted")
            return embeds_part(image)
        return {"type": "image_url", "image_url": {"url": image_ref(image, paint)}}

    def _image_parts(imgs, texts, paints):
        paints = paints if paints is not None else [None] * len(imgs)
        if texts is None:
            return [_one(image, paint) for image, paint in zip(imgs, paints)]
        parts = []
        for image, text, paint in zip(imgs, texts, paints):
            parts += [{"type": "text", "text": text}, _one(image, paint)]
        return parts
    system_messages = [{"role": "system", "content": system_prompt}] if system_prompt is not None else []
    return system_messages + [
        {
            "role": "user",
            "content": ([
                {"type": "text", "text": prompt}
            ] if prompt is not None else []) + _image_parts(images, image_texts, image_paints) + ([
                {"type": "text", "text": prompt2}
            ] + _image_parts(images2, image_texts2, image_paints2) if images2 and prompt2 else []) + ([
                {"type": "text", "text": prompt3}] if prompt3 else [])
        }
    ]


LEGACY_KEY_PATH = (lambda p: p)   # the older key spelling: the image path as the caller gave it, unresolved


def vlm_cache_key(images: list | str, prompt: str, model: str, *, images2: list | None = None, prompt2: str | None = None,
                  system_prompt: str | None = None, prompt3: str | None = None, thinking: bool = False, greedy: bool = False,
                  max_image_edge: int | None = None, max_tokens: int | None = None, image_texts: list | None = None,
                  image_texts2: list | None = None, key_path=fast_realpath, structured_output=None,
                  image_paints: list | None = None, image_paints2: list | None = None,
                  temperature: float | None = None, sampling_seed: int | None = None, presence_penalty: float | None = None) -> str:
    """The cache key of a get_vlm_output request: the request payload with every image referenced by `key_path(path)`
    (plus `#max_image_edge=N` when set) instead of its base64 bytes.

    `key_path` defaults to fast_realpath, as the CLIP cache resolves its paths, so a benchmark version that reaches the
    same image files through another data root keeps every entry. LEGACY_KEY_PATH reproduces the older key, which held the
    path as given: get_vlm_output reads it as a fallback and copies the entry forward."""
    images = [images] if isinstance(images, str) else list(images)

    def ref(p, paint=None):
        # `#max_image_edge=N` only when capped, `#paint=...` only when painted.
        r = key_path(p) if max_image_edge is None else f"{key_path(p)}#max_image_edge={max_image_edge}"
        return r if paint is None else f"{r}#paint={paint_tag(paint)}"
    cache_kwargs = dict(model=model, messages=vlm_messages(prompt, images, images2=images2, prompt2=prompt2, prompt3=prompt3,
                                                            system_prompt=system_prompt, image_texts=image_texts,
                                                            image_texts2=image_texts2, image_paints=image_paints,
                                                            image_paints2=image_paints2, image_ref=ref),
                        **vlm_extra_args(model, thinking, greedy, max_tokens, structured_output,
                                         temperature=temperature, sampling_seed=sampling_seed, presence_penalty=presence_penalty))
    return json.dumps(cache_kwargs, sort_keys=True)


# The keyword arguments of get_vlm_output that are part of its cache key, and those that are not (vlm_request_key).
_KEY_ARGS = ("images2", "prompt2", "system_prompt", "prompt3", "thinking", "greedy", "max_image_edge", "max_tokens", "image_texts",
             "image_texts2", "structured_output", "image_paints", "image_paints2", "temperature", "sampling_seed", "presence_penalty")
_NON_KEY_ARGS = ("hostname", "get_reasoning", "on_truncation", "truncation_sink")


def vlm_request_key(images: list | str, prompt: str, model: str, hostname: str | None = None, *, key_path=None, **kwargs) -> str:
    """The cache key of the get_vlm_output request with these arguments -- get_vlm_output's own keyword arguments, so a caller
    that builds a request without sending it (components.proposer.caption_request -> tools/precompute_captions.py, which fills
    the caption cache ahead of the sweeps) asks for the key the sweep's call will look up, and get_vlm_output keys through
    this function itself: the two cannot drift. Arguments that are not part of the key (hostname, get_reasoning,
    on_truncation, truncation_sink) are accepted and ignored; an unknown one raises rather than being silently dropped from
    the key. `key_path` is vlm_cache_key's (None = its default, the resolved path; LEGACY_KEY_PATH = the older spelling)."""
    unknown = set(kwargs) - set(_KEY_ARGS) - set(_NON_KEY_ARGS)
    if unknown:
        raise TypeError(f"vlm_request_key: not get_vlm_output arguments: {sorted(unknown)}")
    key_args = {k: kwargs[k] for k in _KEY_ARGS if k in kwargs}
    if key_path is not None:
        key_args["key_path"] = key_path
    return vlm_cache_key(images, prompt, model, **key_args)


def _copy_forward(legacy_key: str, key: str) -> None:
    """File an entry found under the older key under its resolved-path key as well (image_stats re-keyed by resolved path),
    so the next reader hits on its first lookup. First-write-wins; the legacy entry stays."""
    raw = get_from_cache(legacy_key, vlm_cache)
    if raw is None:
        return
    try:
        entry = json.loads(raw)
        entry["image_stats"] = {fast_realpath(k): v for k, v in (entry.get("image_stats") or {}).items()}
        save_to_cache(key, json.dumps(entry), vlm_cache)
    except Exception as e:  # noqa: BLE001 -- a copy is a convenience; the legacy entry still served this request
        logging.warning(f"VLM cache: could not copy an entry forward from its older key ({type(e).__name__}: {e})")


def get_vlm_output(images: list | str, prompt: str, model: str, hostname: str, get_reasoning: bool = False, images2: list | None = None, prompt2: str | None = None, system_prompt: str | None = None, prompt3: str | None = None, thinking: bool = False, greedy: bool = False, max_image_edge: int | None = None, max_tokens: int | None = None,
                   on_truncation: str = "raise", truncation_sink: list | None = None,
                   image_texts: list | None = None, image_texts2: list | None = None, structured_output=None,
                   image_paints: list | None = None, image_paints2: list | None = None,
                   temperature: float | None = None, sampling_seed: int | None = None, presence_penalty: float | None = None) -> str:
    # presence_penalty: an arm's proposer.presence_penalty in place of the model entry's (presence_penalty_override);
    # None leaves the payload and key unchanged.
    # image_paints / image_paints2 (painted views): one paint spec or None per image -- the object's box the client
    # paints into the image before sending it (get_image_base64), keyed as `#paint=...` on that image's reference.
    # structured_output: an arm's `proposer.structured_output` -- see structured_output_regex.
    # image_texts / image_texts2 (coordinate views): one text per image, placed right BEFORE that image in the
    # user message (e.g. "Group A, image 3: the object of interest is inside the bounding box [..]").
    # truncation_sink: if a list is given, every TOLERATED truncation (mode "partial" or "drop")
    # appends one record to it -- {"mode", "finish_reason", "chars"}. The return value alone cannot
    # say whether the text was cut: a partial list and a complete one are both plain strings. A
    # caller that must treat a cut list differently from a complete one (the single-stage arm keeps
    # only the first complete hypotheses of a cut list) passes a sink; everyone else leaves it None.
    # Raised truncations append nothing -- they never return.
    if on_truncation not in _TRUNCATION_MODES:
        # Fail on the typo rather than falling back to a default. Silently reading an unknown mode
        # as "raise" would abort sweeps that meant to tolerate; as anything else it would tolerate
        # silently. Neither is discoverable from a log.
        raise ValueError(f"on_truncation must be one of {_TRUNCATION_MODES}, got {on_truncation!r}")
    if isinstance(images, str):
        images = [images]
    for texts, imgs, name in ((image_texts, images, "image_texts"), (image_texts2, images2, "image_texts2"),
                              (image_paints, images, "image_paints"), (image_paints2, images2, "image_paints2")):
        if texts is not None and (imgs is None or len(texts) != len(imgs)):
            raise ValueError(f"{name}: {len(texts)} {'texts' if 'texts' in name else 'paint specs'} for {0 if imgs is None else len(imgs)} images")
    if max_image_edge is not None and any(isinstance(x, ImageEmbeds) for x in list(images) + list(images2 or [])):
        raise ValueError("max_image_edge does not apply to an ImageEmbeds item (its tokens are fixed); leave it None")
    hostname, port = resolve_endpoint(hostname, VLLM_PORT)   # `host[:port][,host[:port]...]`: one replica per call
    if vlm_model_supported(model):
        extra_args = vlm_extra_args(model, thinking, greedy, max_tokens, structured_output,   # the sampling and completion
                                    temperature=temperature, sampling_seed=sampling_seed,   # arguments (shared with the key)
                                    presence_penalty=presence_penalty)

        def _build_messages(image_ref):
            return vlm_messages(prompt, images, images2=images2, prompt2=prompt2, prompt3=prompt3, system_prompt=system_prompt,
                                image_texts=image_texts, image_texts2=image_texts2, image_paints=image_paints,
                                image_paints2=image_paints2, image_ref=image_ref,
                                embeds_part=lambda e: e.wire_part())   # only the SENT message carries the tensor

        # Cache key is the actual request payload -- computed here, right before the call, from
        # whatever create_kwargs ends up being, rather than a hand-picked list of this function's own
        # parameters (as in serve/utils_llm.py's get_llm_output).
        # One deliberate divergence from "literally the request": images are referenced by file path
        # here rather than inlined base64, so a cache hit can skip base64-encoding every image
        # entirely. This alone would be unsafe if a file at a given path ever changed after being
        # cached (e.g. a dataset/benchmark split regenerated, an image swapped out) --
        # _get_cached_vlm_output()'s get_image_stats() check closes that gap by verifying mtime+size
        # on every hit, so the path-based key doesn't actually depend on patches being write-once,
        # just on the cache being checked before use (which it always is). get_reasoning is not part
        # of the key: both content and reasoning are always cached together, and the return shape is
        # decided from get_reasoning at return time (a get_reasoning=True and a get_reasoning=False
        # call for the same request share one cache entry).
        # The key references images by path (see the note above). max_image_edge changes the PIXELS
        # behind that path without changing the path, so it has to be keyed explicitly or the 512-
        # and 256-px arms would collide on one entry and silently serve each other's answers -- the
        # same class of bug as an image swapped in place, which image_stats already guards. Appended
        # only when set, so entries written by uncapped arms keep their existing keys and stay valid.
        # The key references images by RESOLVED path (fast_realpath, as the CLIP cache does), so a benchmark version that
        # reaches the same files through another data root keeps every entry; `legacy_key` is the older spelling (the path
        # as given), read as a fallback below and copied forward on a hit. image_paths (the image_stats record) use the
        # resolved spelling too, so a hit matches on the fast path.
        _key_args = dict(images2=images2, prompt2=prompt2, system_prompt=system_prompt, prompt3=prompt3, thinking=thinking, greedy=greedy,
                         max_image_edge=max_image_edge, max_tokens=max_tokens, image_texts=image_texts, image_texts2=image_texts2,
                         structured_output=structured_output, image_paints=image_paints, image_paints2=image_paints2,
                         temperature=temperature, sampling_seed=sampling_seed, presence_penalty=presence_penalty)
        key = vlm_request_key(images, prompt, model, **_key_args)
        legacy_key = vlm_request_key(images, prompt, model, key_path=LEGACY_KEY_PATH, **_key_args)
        image_paths = [fast_realpath(p) for p in _source_paths(images) + _source_paths(images2)]   # an ImageEmbeds' sources
        # Skipped entirely when caching is off (USE_CACHE=False, e.g. prompt/feature dev) so that
        # mode doesn't pick up a hard dependency on /version being reachable.
        _ctk = extra_args.get("extra_body", {}).get("chat_template_kwargs")
        vllm_version = get_server_version(hostname, port) if USE_CACHE else None

        claimed = takeover = False      # this call holds the key's pending marker / replaces a dead claimant's
        marker = None
        if USE_CACHE:
            # Probe the same chat-template branch this request will actually take, so the
            # fingerprint reflects how the server renders *this* call and not just its default.
            fingerprint = get_server_fingerprint(hostname, port, model, "vlm", _ctk)
            cached = _get_cached_vlm_output(key, image_paths, vllm_version, fingerprint)
            if cached is None and legacy_key != key:
                # an entry under the older key, i.e. under this request's own spelling of the paths
                legacy = _get_cached_vlm_output(legacy_key, image_paths, vllm_version, fingerprint)
                if legacy is not None and legacy is not _PENDING:      # markers are written under the resolved key only
                    _copy_forward(legacy_key, key)
                    cached = legacy
            if cached is _PENDING:
                # another worker is answering this very request; use its answer rather than sampling a second one
                cached = _wait_for_claimant(key, image_paths, vllm_version, fingerprint)
            if cached is None and getattr(vlm_cache, "claim", None) is not None:
                # Claim the miss. A worker that loses the claim waits for the claimant's answer; it claims again when the
                # claimant released the key (it stored nothing), and calls the server itself only after outwaiting a marker
                # twice (its claimant died without releasing; the answer then replaces the stale marker).
                marker = _pending_marker()
                for _ in range(2):
                    if claim_leased(vlm_cache, key, marker, VLM_CLAIM_TTL_S):   # a renewed lease, held at most VLM_CLAIM_TTL_S
                        claimed = True
                        break
                    cached = _wait_for_claimant(key, image_paths, vllm_version, fingerprint)
                    if cached is not None:
                        break
                else:
                    takeover = True
                    logging.warning(f"VLM cache: a pending marker outlived two waits of {VLM_CLAIM_WAIT_S:.0f} s (its claimant is gone); "
                                    f"calling the server here and replacing it")
            if cached is not None:
                logging.debug(f"VLM Cache Hit")
                content, reasoning = cached
                if get_reasoning:
                    return content, reasoning
                return content

        stored = False
        try:
            client = get_openai_client(os.getenv("OPENAI_API_KEY", "42"), f"http://{hostname}:{port}/v1")
            # Stat right before use so the recorded state matches what's actually about to be sent (not,
            # say, state from before an earlier stale-cache detection above).
            image_stats = get_image_stats(image_paths)
            messages = _build_messages(
                lambda p, paint=None: f"data:image/jpeg;base64,{get_image_base64(p, max_image_edge, paint)}")

            # Three attempts, matching get_llm_output's `for _ in range(3)` in serve/utils_llm.py. The
            # SDK itself does not retry (serve/utils_general.CLIENT_MAX_RETRIES = 0), so this loop is the
            # ONE retry budget on this path: a dropped request (one that never reached an idle server)
            # costs a retry, not the run; the worst case is 3 x 600 s = 1800 s.
            #
            # Retrying every Exception (rather than only APITimeoutError) is deliberate, to match the
            # LLM loop. It costs two extra attempts on genuinely fatal errors -- a malformed request
            # 400s three times instead of once -- which is cheap next to losing a long run, and keeps
            # one retry policy across both paths.
            #
            # TRUNCATION IS EXCLUDED FROM THE RETRY, deliberately. finish_reason='length' is a
            # deterministic property of the request, not a transport fault: decoding is greedy and the
            # prompt is unchanged, so three attempts produce the identical truncated output and cost 3x
            # the time to reach the same failure. Retry transport, fail fast on configuration -- which is
            # why the guard raises its own type (TruncatedVLMOutputError) rather than a bare RuntimeError.
            last_exception = None
            for _ in range(3):
                try:
                    create_kwargs = dict(
                        model=model,
                        messages=messages,
                        **extra_args
                    )
                    with server_slot("vlm"):
                        completion = client.chat.completions.create(**create_kwargs)
                    choice = completion.choices[0]
                    response = choice.message.content
                    reasoning = choice.message.reasoning_content if hasattr(choice.message, 'reasoning_content') else ""
                    finish_reason = getattr(choice, "finish_reason", None)
                    # A truncated generation must never be cached: save_to_cache is first-write-wins under
                    # a deterministic key, so caching one poisons that request permanently and only cache
                    # surgery cures it. Both downstream shapes are bad and only one is loud -- None crashes
                    # on .splitlines(), while "" and a PARTIAL list both score as a healthy run. The
                    # partial case is the commoner one: a hypothesis list cut off mid-item, cached as
                    # healthy. finish_reason is None on servers that do not report it, so absence is not
                    # truncation.
                    truncated = finish_reason is not None and finish_reason != "stop"
                    # Neither tolerated mode CACHES. save_to_cache is first-write-wins under a
                    # deterministic key, so caching a truncated generation makes it permanent and
                    # unfixable without cache surgery. The cost is re-querying that one image per
                    # rerun: seconds. Both log at WARNING with HEAD and TAIL -- the tail is where a
                    # runaway degenerates, and under "drop" this line is the only record of the text
                    # that ever existed.
                    if truncated and on_truncation != "raise":
                        head = (response or "")[:220].replace("\n", " / ")
                        tail = (response or "")[-220:].replace("\n", " / ")
                        where = (f"finish_reason={finish_reason!r}, "
                                 f"{'None' if response is None else f'{len(response)} chars'}, "
                                 f"max_tokens={extra_args.get('max_tokens')}) for model {model}")
                        if on_truncation == "drop":
                            # Drops whatever arrived, empty or not: the outcome is "" either way, and
                            # the consumer's missing-caption accounting is what makes the count
                            # visible. An empty response that is NOT truncated still raises below --
                            # that is a different failure and this mode says nothing about it.
                            logging.warning(
                                f"DROPPED TRUNCATED VLM OUTPUT (mode=drop, {where}. Returning '' so "
                                f"the consumer's missing-caption path handles it, and NOT caching it. "
                                f"HEAD: {head!r} TAIL: {tail!r}"
                            )
                            if truncation_sink is not None:
                                truncation_sink.append({"mode": "drop", "finish_reason": finish_reason,
                                                        "chars": len(response or "")})
                            if get_reasoning:
                                return "", reasoning
                            return ""
                        if response:
                            logging.warning(
                                f"TOLERATED TRUNCATED VLM OUTPUT (mode=partial, {where}. Using the "
                                f"partial text and NOT caching it. HEAD: {head!r} TAIL: {tail!r}"
                            )
                            if truncation_sink is not None:
                                truncation_sink.append({"mode": "partial", "finish_reason": finish_reason,
                                                        "chars": len(response)})
                            if get_reasoning:
                                return response, reasoning
                            return response
                        # "partial" with nothing to be partial about: fall through and raise.
                    if truncated or not response:
                        head = (response or "")[:220].replace("\n", " / ")
                        tail = (response or "")[-220:].replace("\n", " / ")
                        raise TruncatedVLMOutputError(
                            f"VLM output unusable (finish_reason={finish_reason!r}, "
                            f"content={'None' if response is None else f'{len(response)} chars'}, "
                            f"{len(reasoning or '')} chars of reasoning) for model {model}. "
                            f"HEAD: {head!r} TAIL: {tail!r} "
                            f"finish_reason='length' means the generation hit max_tokens "
                            f"({extra_args.get('max_tokens')}) before finishing -- raise max_tokens, or "
                            f"shorten the prompt. NOT cached, so a rerun re-queries rather than replaying "
                            f"this failure. Not retried: it would be identical."
                        )
                    if USE_CACHE:
                        _store_vlm_output(key, json.dumps({"content": response, "reasoning": reasoning, "finish_reason": finish_reason, "image_stats": image_stats, "vllm_version": vllm_version, "server_fingerprint": fingerprint}),
                                          claimed, takeover, marker)      # the claimant replaces its own marker
                        stored = True
                    if get_reasoning:
                        return response, reasoning
                    return response
                except TruncatedVLMOutputError:
                    raise
                except Exception as e:
                    logging.error(f"VLM Error: {e}")
                    last_exception = e
                    continue
            else:
                raise last_exception
        finally:
            if claimed and not stored:
                _release_claim(key, marker)      # every exit that stored nothing frees the key for the waiters
            if claimed:
                end_claim(vlm_cache, key, marker)   # stop renewing; a marker a skipped write left behind lapses within a lease
    else:
        raise NotImplementedError(f"VLM model {model} not implemented.")
