"""Image downscaling for the VLM (proposer.max_image_edge), the token budget it enforces, and cache-key separation.

Run: python tests/test_vlm_image_budget.py   (no GPU, no server, no benchmark data)

A VLM spends visual tokens in proportion to image AREA (Qwen3-VL: one token per 32x32 px), and the benchmark's patches are
not pre-normalised (large Waymo patches reach 1920 px), so a fixed image count per request has a bounded cost only if
the resolution is bounded too. Two things therefore have to hold, and neither is visible at the call site if it breaks:
  1. the cap actually bounds the longest edge, so tokens/image <= (edge/32)^2;
  2. max_image_edge is part of the cache key -- it changes the PIXELS behind a path without changing the path, so arms
     with different caps would otherwise share one entry and serve each other's answers.
"""
import base64
import io
import os
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

# Before importing anything that opens a cache: keep this suite out of the repo's real store.
_TMP = tempfile.mkdtemp(prefix="vlm_budget_test_")
os.environ["AD_DIFF_CACHE_DELTA"] = os.path.join(_TMP, "delta")

from PIL import Image  # noqa: E402

from serve.utils_vlm import _downscaled_size, get_image_base64  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


def write_image(path, w, h, colour=(120, 30, 200)):
    Image.new("RGB", (w, h), colour).save(path, format="JPEG", quality=92)
    return path


def decoded(b64):
    return Image.open(io.BytesIO(base64.b64decode(b64)))


def visual_tokens(w, h):
    """Qwen3-VL: patch_size 16 x spatial_merge_size 2 = one token per 32x32 px."""
    return max(1, round(w / 32)) * max(1, round(h / 32))


# ---- the sizing helper itself -------------------------------------------------------------------
check("an image already inside the cap is left alone", _downscaled_size((300, 200), 512) is None)
check("exactly at the cap is inside it", _downscaled_size((512, 512), 512) is None)
check("one pixel over is resized", _downscaled_size((513, 100), 512) is not None)
check("aspect ratio is preserved on the long edge", _downscaled_size((1920, 960), 512) == (512, 256))
check("portrait is capped on height, not width", _downscaled_size((960, 1920), 512) == (256, 512))
check("a very thin image never collapses to zero", _downscaled_size((4000, 3), 256)[1] >= 1)

# ---- end to end on real files -------------------------------------------------------------------
big = write_image(os.path.join(_TMP, "big.jpg"), 1920, 1080)      # a large Waymo patch
small = write_image(os.path.join(_TMP, "small.jpg"), 188, 172)    # a typical AD patch

im = decoded(get_image_base64(big, 512))
check("a 1920px image is capped to 512 on its longest edge", max(im.size) == 512)
check("...and keeps its aspect ratio", abs(im.size[0] / im.size[1] - 1920 / 1080) < 0.02)

im = decoded(get_image_base64(big, 256))
check("the 256px cap is honoured too", max(im.size) == 256)

# The property the whole budget rests on.
for edge, budget in ((512, 256), (256, 64), (768, 576)):
    worst = decoded(get_image_base64(big, edge)).size
    check(f"at max_image_edge={edge}, one image costs at most {budget} visual tokens",
          visual_tokens(*worst) <= budget)

# An image already within budget must be byte-identical to the uncapped path, not re-encoded:
# re-compression would make the same patch differ between arms for no reason.
check("an image inside the cap is sent as its original bytes, not re-encoded",
      get_image_base64(small, 512) == get_image_base64(small))
check("...and the uncapped path sends the file's own bytes",
      base64.b64decode(get_image_base64(small)) == open(small, "rb").read())

# ---- cache-key separation: the failure that would be invisible ----------------------------------
src = open(os.path.join(REPO, "serve/utils_vlm.py")).read()
# Through the real key function (the path in the key is resolved; key_path=identity keeps the spelling here).
from serve.utils_vlm import vlm_cache_key  # noqa: E402
MVL = "Qwen/Qwen3-VL-30B-A3B-Instruct"


check("max_image_edge is woven into the cache key, not just the request",
      vlm_cache_key(["/x/a.jpg"], "p", MVL, greedy=True, max_tokens=2048, max_image_edge=512, key_path=lambda q: q)
      != vlm_cache_key(["/x/a.jpg"], "p", MVL, greedy=True, max_tokens=2048, key_path=lambda q: q)
      and "/x/a.jpg#max_image_edge=512" in vlm_cache_key(["/x/a.jpg"], "p", MVL, greedy=True, max_tokens=2048, max_image_edge=512, key_path=lambda q: q))
check("the key is left untouched when no cap is set, so existing entries stay valid",
      "#max_image_edge" not in vlm_cache_key(["/x/a.jpg"], "p", MVL, greedy=True, max_tokens=2048, key_path=lambda q: q))
# Two different caps must produce two different keys for the same path.
check("a 512 px and a 256 px cap cannot collide on one cache entry",
      vlm_cache_key(["/x/a.jpg"], "p", MVL, greedy=True, max_tokens=2048, max_image_edge=512, key_path=lambda q: q)
      != vlm_cache_key(["/x/a.jpg"], "p", MVL, greedy=True, max_tokens=2048, max_image_edge=256, key_path=lambda q: q))
check("an uncapped arm keeps the bare path it always had",
      '"/x/a.jpg"' in vlm_cache_key(["/x/a.jpg"], "p", MVL, greedy=True, max_tokens=2048, key_path=lambda q: q))

# ---- the proposer has to actually pass all of it through ----------------------------------------
psrc = open(os.path.join(REPO, "components/proposer.py")).read()
for field, default in (("greedy", 'self.args.get("greedy", True)'),
                       ("thinking", 'self.args.get("thinking", False)'),
                       ("max_image_edge", 'self.args.get("max_image_edge")'),
                       ("max_tokens", 'self.args.get("max_tokens")')):
    check(f"VLMMultipleImageProposer forwards {field} from the arm config", default in psrc)
check("greedy defaults to True",
      'self.args.get("greedy", True)' in psrc)
check("max_tokens can override the sampling entry's default budget",
      "extra_args[\"max_tokens\"] = max_tokens" in src)

import shutil  # noqa: E402

s_self = open(os.path.abspath(__file__)).read()

# serve/utils_vlm opens the vlm cache at IMPORT time, so the repo's cache/cache_vlm is touched
# whatever this suite does -- asserting its absence would only assert that the module was never
# imported. What has to hold is that any WRITE lands in the throwaway delta, which is why
# AD_DIFF_CACHE_DELTA is set at the top of this file, above the first import that opens a cache.
check("this suite's cache delta is the throwaway one, not the repo's store",
      os.environ["AD_DIFF_CACHE_DELTA"].startswith(_TMP))
check("...and it was set before the first cache-opening import, not after",
      s_self.index("AD_DIFF_CACHE_DELTA") < s_self.index("from serve.utils_vlm import"))
shutil.rmtree(_TMP, ignore_errors=True)

print(f"\n{len(PASSED)} checks passed")
