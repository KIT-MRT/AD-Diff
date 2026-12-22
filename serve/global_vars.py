import os


def _env_flag(name: str, default: bool) -> bool:
    v = os.getenv(name)
    if v is None:
        return default
    v = v.strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{name} must be one of 1/0/true/false/yes/no/on/off, got {v!r}")


# Set to False to always call the API (suggested for feature/prompt development and debugging).
#
# Overridable from the environment with AD_DIFF_USE_CACHE=0, so an uncached comparison run needs no
# edit of this file (an edit would also change every run already going from the same checkout).
# Unset means unset -- the default below is unchanged.
#
# Caveat when using it: the value is read once at import, and `from serve.global_vars import
# USE_CACHE` binds it by value in each consumer, so it cannot be flipped mid-process. Set it in the
# environment before launching, not from inside Python.
USE_CACHE = _env_flag("AD_DIFF_USE_CACHE", True)

# LLM API
VLLM_PORT = os.environ.get("AD_DIFF_VLLM_PORT", "8000")   # per-process override: the sweep driver points a worker at its VLM replica (serve/endpoints.py)
LLM_CACHE_FILE = "cache/cache_llm"

# VLM API
VLM_CACHE_FILE = "cache/cache_vlm"

# CLIP API
CLIP_PORT = os.environ.get("AD_DIFF_CLIP_PORT", "8090")   # likewise for the SigLIP 2 replica
CLIP_CACHE_FILE = "cache/cache_clip"

# Per-image embedding cache (components/embedding_cache.py); role "emb_img" in
# serve/cache_backends.open_cache(). Opened lazily, not at import.
EMB_IMG_CACHE_FILE = "cache/cache_emb_img"

# Per-image prototype-assignment cache for the ProtoSim baseline; role "proto_act" in
# serve/cache_backends.open_cache(). Opened lazily by external/ProtoSim/addiff_activation_cache.py.
PROTO_ACT_CACHE_FILE = "cache/cache_proto_act"
