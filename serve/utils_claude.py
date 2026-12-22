"""The Claude API (Anthropic Messages API) as the model of the single-stage proposers.

The Claude arms run the single-stage image-based (VLMMultipleImageProposer) and caption-based (LLMProposer, with Qwen3.8
captions) proposers with Claude Sonnet 5.5 or Claude Haiku 5.5 instead of Qwen3.8. An arm selects this path by naming a
`claude-*` model and carrying a `proposer.claude` block (claude_options); the proposer's prompts, sampling of images /
captions and answer parsing are those of the Qwen3.8 arm. Check the dataset licences before sending benchmark images to
an external API.

A Claude request is never sent from a sweep: the answers come from the cache (role "llm"), filled through the Message
Batches API, which halves the price. The workflow (tools/claude_batch.py):
  1. plan: run every config of a sweep spec through the sweep worker's own path (main.prepare_run / seed_rngs / load_data /
     propose) with AD_DIFF_CLAUDE_PLAN=<dir>: a cache miss writes the complete request (images base64) to
     <dir>/requests-<pid>.jsonl and answers PLAN_PLACEHOLDER -- nothing sent, nothing cached;
  2. count, submit, fetch: count_tokens on every planned request first (free), a hard spending cap on submit, then the
     batch results (needs the API key, ANTHROPIC_API_KEY);
  3. import: the fetched answers are written under their request keys (first-write-wins);
  4. the sweep: every Claude call is a cache hit; a miss raises ClaudeResponseMissing (fail fast).

The cache key is the request body with each image referenced by its resolved path and the resize spec instead of its bytes
(as the VLM cache keys images by path), and the entry records the images' (mtime, size): a changed image is a stale entry,
raised.
"""
import base64
import hashlib
import io
import json
import os
import threading
from typing import Dict, List, Optional, Sequence, Tuple

from serve.utils_general import fast_realpath, get_image_stats, image_stats_match

MODELS = ("claude-sonnet-5-5", "claude-haiku-5-5")
# How each model turns thinking OFF: Sonnet 5.5 rejects {type: disabled} and takes {type: between_tools}; Haiku 5.5 takes {type:
# disabled}. Both only at effort high or below.
_THINKING_OFF = {"claude-sonnet-5-5": {"type": "between_tools"}, "claude-haiku-5-5": {"type": "disabled"}}
PLAN_ENV = "AD_DIFF_CLAUDE_PLAN"
PLAN_PLACEHOLDER = "* CLAUDE PLAN PLACEHOLDER"
EFFORTS = ("low", "medium", "high", "xhigh", "max")
THINKING = ("off", "adaptive")
_MEDIA = {"JPEG": "image/jpeg", "PNG": "image/png", "WEBP": "image/webp", "GIF": "image/gif"}
_plan_lock = threading.Lock()


class ClaudeResponseMissing(RuntimeError):
    """A Claude request with no cached answer outside plan mode: Claude answers come only from the cache. Plan, count, submit,
    fetch and import its answers first (tools/claude_batch.py)."""


class ClaudeStaleEntry(RuntimeError):
    """A cached Claude answer whose images changed (mtime or size) since it was made."""


def is_claude_model(model) -> bool:
    return isinstance(model, str) and model.startswith("claude-")


def claude_options(block) -> Dict:
    """An arm's `proposer.claude` block, validated:
      max_tokens    the completion budget (int > 0; required)
      thinking      "off" (Sonnet 5.5: {type: between_tools}; Haiku 5.5: {type: disabled}; effort high or below) or "adaptive"
      effort        None (the API default, high on Sonnet 5.5) or one of EFFORTS (output_config.effort)
      image_resize  None, or {short_side: S, long_side: L}: downscale only, the short side to S unless the long side would then
                    exceed L, in which case the long side to L (e.g. {short_side: 200, long_side: 400})"""
    if not isinstance(block, dict):
        raise ValueError(f"proposer.claude must be a mapping, got {block!r}")
    unknown = set(block) - {"max_tokens", "thinking", "effort", "image_resize"}
    if unknown:
        raise ValueError(f"proposer.claude: unknown keys {sorted(unknown)}")
    mt = block.get("max_tokens")
    if isinstance(mt, bool) or not isinstance(mt, int) or mt < 1:
        raise ValueError(f"proposer.claude.max_tokens must be a positive int, got {mt!r}")
    thinking = block.get("thinking")
    if thinking not in THINKING:
        raise ValueError(f"proposer.claude.thinking must be one of {THINKING}, got {thinking!r}")
    effort = block.get("effort")
    if effort is not None and effort not in EFFORTS:
        raise ValueError(f"proposer.claude.effort must be None or one of {EFFORTS}, got {effort!r}")
    if thinking == "off" and effort in ("xhigh", "max"):
        raise ValueError("proposer.claude: thinking off (between_tools) is accepted only at effort high or below")
    rs = block.get("image_resize")
    if rs is not None:
        if not isinstance(rs, dict) or set(rs) != {"short_side", "long_side"} or not all(
                isinstance(rs[k], int) and not isinstance(rs[k], bool) and rs[k] > 0 for k in rs) or rs["short_side"] > rs["long_side"]:
            raise ValueError(f"proposer.claude.image_resize must be {{short_side: S, long_side: L}} with 0 < S <= L, got {rs!r}")
    return {"max_tokens": mt, "thinking": thinking, "effort": effort, "image_resize": dict(rs) if rs else None}


def resized_size(w: int, h: int, resize: Optional[Dict]) -> Optional[Tuple[int, int]]:
    """The target (w, h) of the downscale-only rule, or None when the image already fits (it is then sent as its original bytes)."""
    if not resize:
        return None
    f = min(1.0, resize["short_side"] / min(w, h), resize["long_side"] / max(w, h))
    if f >= 1.0:
        return None
    return max(1, round(w * f)), max(1, round(h * f))


def visual_tokens(w: int, h: int, resize: Optional[Dict]) -> int:
    """The API's image cost, ceil(w / 28) * ceil(h / 28) visual tokens, after the resize (an estimate; count_tokens is the truth)."""
    t = resized_size(w, h, resize) or (w, h)
    return -(-t[0] // 28) * -(-t[1] // 28)


def image_block(path: str, resize: Optional[Dict]) -> Dict:
    """The base64 image content block as sent."""
    from PIL import Image
    with open(path, "rb") as fh:
        raw = fh.read()
    with Image.open(io.BytesIO(raw)) as im:
        fmt = im.format
        target = resized_size(im.size[0], im.size[1], resize)
        if target is None and fmt in _MEDIA:
            data, media = raw, _MEDIA[fmt]
        else:
            im2 = im.convert("RGB") if im.mode not in ("RGB", "L") else im
            if target is not None:
                im2 = im2.resize(target, Image.LANCZOS)
            buf = io.BytesIO()
            im2.save(buf, format="JPEG", quality=90)
            data, media = buf.getvalue(), "image/jpeg"
    return {"type": "image", "source": {"type": "base64", "media_type": media, "data": base64.standard_b64encode(data).decode("ascii")}}


def image_ref(path: str, resize: Optional[Dict]) -> str:
    r = fast_realpath(path)
    return r if not resize else f"{r}#claude_resize={resize['short_side']}x{resize['long_side']}"


def request_params(model: str, system: Optional[str], parts: Sequence[Tuple[str, str]], opts: Dict, render) -> Dict:
    """The Messages API body: one user turn of `parts` (("text", str) | ("image", path)) in order, images rendered by `render`."""
    if model not in MODELS:
        raise ValueError(f"Claude model {model!r} is not one of {MODELS}")
    content = []
    for kind, value in parts:
        if kind == "text":
            content.append({"type": "text", "text": value})
        elif kind == "image":
            content.append(render(value))
        else:
            raise ValueError(f"request part kind must be 'text' or 'image', got {kind!r}")
    params = {"model": model, "max_tokens": opts["max_tokens"], "messages": [{"role": "user", "content": content}],
              "thinking": dict(_THINKING_OFF[model]) if opts["thinking"] == "off" else {"type": "adaptive"}}
    if system:
        params["system"] = system
    if opts["effort"] is not None:
        params["output_config"] = {"effort": opts["effort"]}
    return params


def request_key(model: str, system: Optional[str], parts: Sequence[Tuple[str, str]], opts: Dict) -> str:
    """The cache key: the body with each image as {"type": "image", "source": {"type": "ref", "ref": <resolved path#resize>}}."""
    rs = opts["image_resize"]
    body = request_params(model, system, parts, opts,
                          lambda p: {"type": "image", "source": {"type": "ref", "ref": image_ref(p, rs)}})
    return json.dumps(body, sort_keys=True)


def custom_id(key: str) -> str:
    """The batch custom_id of a request (^[a-zA-Z0-9_-]{1,64}$): a digest of its key, so a result maps back to exactly one key."""
    return "r" + hashlib.sha256(key.encode()).hexdigest()[:48]


def _image_paths(parts) -> List[str]:
    return [fast_realpath(v) for k, v in parts if k == "image"]


def _cache():
    from serve.utils_llm import llm_cache   # the llm role: Claude keys are JSON bodies naming a claude-* model, disjoint from vLLM's
    return llm_cache


def plan_record(model: str, system: Optional[str], parts, opts: Dict, meta: Optional[Dict] = None) -> Dict:
    key = request_key(model, system, parts, opts)
    paths = _image_paths(parts)
    rs = opts["image_resize"]
    return {"custom_id": custom_id(key), "key": key, "image_stats": get_image_stats(paths) if paths else {},
            "params": request_params(model, system, parts, opts, lambda p: image_block(p, rs)), "meta": meta or {}}


def get_claude_output(model: str, system: Optional[str], parts: Sequence[Tuple[str, str]], opts: Dict, meta: Optional[Dict] = None) -> str:
    """The answer text of this request from the cache; in plan mode a miss is recorded and answered with PLAN_PLACEHOLDER."""
    from serve.global_vars import USE_CACHE
    if not USE_CACHE:
        raise ClaudeResponseMissing("Claude answers come only from the cache (USE_CACHE is off)")
    key = request_key(model, system, parts, opts)
    raw = _cache().get(key)
    if raw is not None:
        entry = json.loads(raw)
        if not image_stats_match(entry.get("image_stats") or {}, _image_paths(parts)):
            raise ClaudeStaleEntry(f"cached Claude answer {custom_id(key)}: an image changed since it was made")
        return entry["content"]
    plan_dir = os.environ.get(PLAN_ENV)
    if plan_dir:
        rec = plan_record(model, system, parts, opts, meta)
        line = json.dumps(rec, sort_keys=True) + "\n"
        with _plan_lock:
            with open(os.path.join(plan_dir, f"requests-{os.getpid()}.jsonl"), "a") as fh:
                fh.write(line)
        return PLAN_PLACEHOLDER
    raise ClaudeResponseMissing(f"no cached Claude answer for request {custom_id(key)} ({model}); plan, count, submit, fetch and "
                                f"import it first (tools/claude_batch.py) -- Claude answers come only from the cache")


def validate_answer(text: str, max_items: int, allow_extra_items: bool = False) -> List[str]:
    """The answer as the proposers parse it: every non-empty line a '* ' bullet, 1..max_items of them; raises otherwise (import
    refuses such an answer, so the sweep fails on that config instead of parsing a preamble as a hypothesis).
    allow_extra_items (default off; claude_batch import --allow-extra-items): a list of MORE than max_items bullets passes --
    every line must still be a bullet. Under NullRanker without a sort_key the proposer's order is the ranking and the judge reads
    hypotheses[:n_hypotheses], so such a list is scored exactly as its first max_items bullets would be."""
    lines = [l for l in (text or "").splitlines() if l.strip()]
    if not lines or (len(lines) > max_items and not allow_extra_items) or not all(l.startswith("* ") and l[2:].strip() for l in lines):
        raise ValueError(f"not a list of 1..{max_items} '* ' bullets: {text[:300]!r}")
    return [l[2:] for l in lines]


def cache_entry(record: Dict, message: Dict, batch_id: str) -> str:
    """The cache value for a fetched answer: the text, its stop reason and usage, the request's image stats, provenance."""
    text = "".join(b.get("text", "") for b in message.get("content", []) if b.get("type") == "text")
    return json.dumps({"content": text, "stop_reason": message.get("stop_reason"), "usage": message.get("usage"),
                       "model": message.get("model"), "image_stats": record["image_stats"], "custom_id": record["custom_id"],
                       "batch_id": batch_id}, sort_keys=True)
