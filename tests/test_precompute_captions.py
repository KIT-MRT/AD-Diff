"""tools/precompute_captions.py (fills the caption cache for whole benchmark trees ahead of the sweeps) and the seams it
stands on: caption_plan / caption_request give exactly what caption_dataset sends; vlm_request_key(**request) is the key
get_vlm_output stores under; the tool enumerates a bench tree's sets by register, dedupes and shards, writes the image list
(--write-paths), skips cached images, re-sends stale ones under --revalidate, counts dropped captions and failed chunks,
and prints the summary line.

Run: python tests/test_precompute_captions.py   (CPU only, no server, no data: a throwaway LMDB delta, a fake OpenAI
client, tiny JPEGs)
"""
import importlib.util
import json
import os
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)
os.environ.pop("AD_DIFF_CACHE_ROOT", None)
os.environ.pop("AD_DIFF_CACHE_BACKEND", None)
for v in ("AD_DIFF_CACHE_SALT", "AD_DIFF_CACHE_SALT_VLM"):
    os.environ.pop(v, None)
_TMP = tempfile.mkdtemp(prefix="precaption_test_")
os.environ["AD_DIFF_CACHE_DELTA"] = os.path.join(_TMP, "delta")      # before the first cache open

import yaml  # noqa: E402
from PIL import Image  # noqa: E402

import components.proposer as KP  # noqa: E402
import serve.utils_vlm as V  # noqa: E402
import serve.utils_general as G  # noqa: E402
from components.prompts import CAPTIONING_PROMPT  # noqa: E402
from serve.utils_general import get_from_cache  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


def load_tool(rel):
    spec = importlib.util.spec_from_file_location(os.path.basename(rel)[:-3], os.path.join(REPO, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MODEL = "Qwen/Qwen3.8-27B"
CAP = {"model": MODEL, "prompt": "CAPTIONING_PROMPT"}
IMGS = []
for i in range(6):
    p = os.path.join(_TMP, f"img{i}.jpg")
    Image.new("RGB", (24, 24), (i * 20, 10, 30)).save(p, format="JPEG")
    IMGS.append(p)

# ---- 1. caption_plan / caption_request == what caption_dataset sends ---------------------------------------------------------
plan = KP.caption_plan(CAP, "centered", True)
check("caption_plan: the centered crops' prompt, Qwen3.8's 1024-token budget, no per-item box",
      plan["prompt"] == CAPTIONING_PROMPT["centered_patch"] and plan["caption_max_tokens"] == 1024 and plan["model"] == MODEL and not plan["per_item_bbox"])
check("caption_plan: the web split (not a benchmark patch) captions with the full_image prompt",
      KP.caption_plan(CAP, "no_context", False)["prompt"] == CAPTIONING_PROMPT["full_image"])
try:
    KP.caption_plan({**CAP, "max_tokens": 512}, "centered", True)
    raise AssertionError("FAIL: a per-arm caption budget was accepted")
except ValueError:
    PASSED.append("caption_plan refuses a per-arm budget (the caption budget is per model)")
req = KP.caption_request({"path": IMGS[0]}, plan)
check("caption_request: images / prompt / model + greedy, the budget, on_truncation drop, nothing else",
      req == {"images": IMGS[0], "prompt": plan["prompt"], "model": MODEL, "greedy": True, "max_tokens": 1024, "on_truncation": "drop"})
SENT = []


def _recorder(images, prompt, model, hostname, **kw):
    SENT.append((images, prompt, model, hostname, dict(kw)))
    return "a caption"


_real_get_vlm_output = KP.get_vlm_output
KP.get_vlm_output = _recorder
items = [{"path": p} for p in IMGS[:3]]
KP.caption_dataset(items, CAP, "centered", "h1,h2", True)
want = KP.caption_requests(items, CAP, "centered", True)
check("caption_dataset sends exactly caption_requests(...) (same images, prompt, model, kwargs), to the hostname spec, and fills item['caption']",
      sorted(SENT) == sorted((r["images"], r["prompt"], r["model"], "h1,h2", {k: v for k, v in r.items() if k not in ("images", "prompt", "model")}) for r in want)
      and all(it["caption"] == "a caption" for it in items))
KP.get_vlm_output = _real_get_vlm_output

# ---- 2. vlm_request_key ------------------------------------------------------------------------------------------------------
k = V.vlm_request_key(**req)
check("vlm_request_key(**caption_request) == vlm_cache_key with the caption's key arguments; hostname / on_truncation are ignored",
      k == V.vlm_cache_key([IMGS[0]], plan["prompt"], MODEL, greedy=True, max_tokens=1024)
      and k == V.vlm_request_key(IMGS[0], plan["prompt"], MODEL, "somehost", greedy=True, max_tokens=1024, on_truncation="drop", get_reasoning=True))
try:
    V.vlm_request_key(IMGS[0], "p", MODEL, bogus=1)
    raise AssertionError("FAIL: an unknown argument was dropped from the key silently")
except TypeError:
    PASSED.append("an unknown keyword raises instead of silently leaving the key")
check("the legacy spelling goes through key_path", V.vlm_request_key(IMGS[0], "p", MODEL, key_path=V.LEGACY_KEY_PATH) == V.vlm_cache_key([IMGS[0]], "p", MODEL, key_path=V.LEGACY_KEY_PATH))


# the claim test's harness: a fake client, a real LMDB delta, patched server probes
class _Msg:
    def __init__(self, content):
        self.content, self.reasoning_content = content, ""


class _Choice:
    def __init__(self, content, finish):
        self.message, self.finish_reason = _Msg(content), finish


class _Completion:
    def __init__(self, content, finish):
        self.choices = [_Choice(content, finish)]


class _Client:
    """Answers by image: `answers[path]` = (content, finish_reason); raises for paths in `fail`."""
    def __init__(self, answers, fail=()):
        self.calls, outer = [], self
        self.answers, self.fail = answers, set(fail)

        class _Chat:
            class _Completions:
                @staticmethod
                def create(**kw):
                    dump = json.dumps(kw["messages"])          # the image is base64 in the request: find it by its bytes
                    for p, ans in outer.answers.items():
                        if outer._b64[p] in dump:
                            outer.calls.append(p)
                            if p in outer.fail:
                                raise ConnectionError("dropped")
                            return _Completion(*ans)
                    raise AssertionError("unknown image in request")
            completions = _Completions()
        self.chat = _Chat()
        self._b64 = {p: V.get_image_base64(p) for p in answers}


V.get_server_version = lambda *a, **k: "0.28.0-test"
FP = ["fp-A"]
V.get_server_fingerprint = lambda *a, **k: FP[0]
answers = {p: (f"caption of {os.path.basename(p)}", "stop") for p in IMGS}
answers[IMGS[4]] = ("a runaway cut at the budget", "length")          # dropped: "" and not cached
client = _Client(answers, fail=[IMGS[5]])
V.get_openai_client = lambda *a, **k: client
r0 = dict(req)
out = V.get_vlm_output(r0.pop("images"), r0.pop("prompt"), r0.pop("model"), "localhost", **r0)
check("get_vlm_output stores the caption under vlm_request_key(**caption_request): the tool's key is the sweep's key",
      out == "caption of img0.jpg" and json.loads(get_from_cache(k, V.vlm_cache))["content"] == out)

# ---- 3. the tool: a tiny bench tree -----------------------------------------------------------------------------------------
T = load_tool("tools/precompute_captions.py")
tree = os.path.join(_TMP, "configs", "patches_with_padding", "pad0-5_color0-0-0", "concentration_1_0", "ds")
os.makedirs(tree)


def manifest(name, paths):
    p = os.path.join(_TMP, name)
    with open(p, "w") as f:
        json.dump({"patches": [{"patchpath": x} for x in paths]}, f)
    return p


mA, mB, mD = manifest("A.json", IMGS[0:2]), manifest("B.json", IMGS[2:4]), manifest("D.json", IMGS[1:6])
for name, g1, g2 in (("a.yaml", mA, mB), ("b.yaml", mB, mA)):
    with open(os.path.join(tree, name), "w") as f:
        yaml.safe_dump({"data": {"group1_dir": g1, "group2_dir": g2, "dilution_dataset": mD, "num_images_per_group": 2}}, f)
web = os.path.join(_TMP, "web")
os.makedirs(web)
Image.new("RGB", (24, 24), (1, 2, 3)).save(os.path.join(web, "w.jpg"), format="JPEG")


def ns(**kw):
    base = dict(bench_root=None, set_file=None, patch_variant=None, image_dir=None, glob="**/*.jpg", paths_file=None, context_mode=None,
                web=False, arm=T.DEFAULT_ARM, vlm_hostname="localhost", inflight=128, chunk=2, shard=None, limit=0, data_dir=None,
                check_only=False, revalidate=False, dry_run=False)
    base.update(kw)
    return type("A", (), base)()


groups = T.collect(ns(bench_root=[os.path.join(_TMP, "configs")]))
check("collect: one register (centered, benchmark patch) from the tree's path, the sets' images deduplicated and sorted by resolved path",
      list(groups) == [("centered", True)] and groups[("centered", True)] == sorted(G.fast_realpath(p) for p in IMGS))
s0 = T.collect(ns(bench_root=[os.path.join(_TMP, "configs")], shard="0/2"))[("centered", True)]
s1 = T.collect(ns(bench_root=[os.path.join(_TMP, "configs")], shard="1/2"))[("centered", True)]
check("--shard i/n partitions the sorted list without overlap", sorted(s0 + s1) == groups[("centered", True)] and not set(s0) & set(s1) and len(s0) == 3)
import io  # noqa: E402
import contextlib  # noqa: E402
_paths_out = os.path.join(_TMP, "images.txt")
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    rc = T.main(["--bench-root", os.path.join(_TMP, "configs"), "--write-paths", _paths_out])
check("--write-paths writes the distinct resolved images of every set of every config, sorted, one per line, and exits 0",
      rc == 0 and [ln.strip() for ln in open(_paths_out) if ln.strip()] == groups[("centered", True)] and "wrote 6 paths" in buf.getvalue())
check("--web images group under (no_context, not a benchmark patch) = the full_image prompt",
      list(T.collect(ns(image_dir=[web], web=True))) == [("no_context", False)])
try:
    T.collect(ns(image_dir=[web]))
    raise AssertionError("FAIL: plain images without --context-mode / --web were accepted")
except SystemExit:
    PASSED.append("plain images need --context-mode or --web (the register decides the prompt)")
cap = T.load_captioner(T.DEFAULT_ARM)
check("the default arm's captioner block is Qwen3.8 + CAPTIONING_PROMPT, the block every caption arm carries",
      cap["model"] == MODEL and cap["prompt"] == "CAPTIONING_PROMPT")

LOG = []
res = T.run_group(("centered", True), groups[("centered", True)], cap, ns(check_only=True), log=lambda *a, **k: LOG.append(a[0]))
check("--check-only: the one caption stored above counts as cached, the rest as missing, nothing is sent",
      res["cached_before"] == 1 and res["sent"] == 0 and len(client.calls) == 1)
res = T.run_group(("centered", True), groups[("centered", True)], cap, ns(), log=lambda *a, **k: LOG.append(a[0]))
check("a run: 5 sent (the cached one skipped), 3 captioned, 1 dropped (runaway, returned '' and not cached), 1 chunk failed (counted, run continues)",
      res["cached_before"] == 1 and res["sent"] == 5 and res["captioned"] == 3 and res["dropped"] == 1 and res["errors"] == 1
      and get_from_cache(V.vlm_request_key(**KP.caption_request({"path": IMGS[4]}, plan)), V.vlm_cache) is None)
client.fail.clear()
res = T.run_group(("centered", True), groups[("centered", True)], cap, ns(), log=lambda *a, **k: LOG.append(a[0]))
check("the rerun sends only the misses: the dropped image and the failed chunk's", res["cached_before"] == 4 and res["sent"] == 2 and res["errors"] == 0)
FP[0] = "fp-B"      # the live server now has another fingerprint: every stored entry is stale for it
res = T.run_group(("centered", True), groups[("centered", True)], cap, ns(check_only=True, revalidate=True), log=lambda *a, **k: LOG.append(a[0]))
check("--revalidate against a server with another fingerprint: the stored entries count as stale, not cached",
      res["cached_before"] == 0 and res["stale"] == 5 and res["sent"] == 0)
res = T.run_group(("centered", True), groups[("centered", True)], cap, ns(revalidate=True), log=lambda *a, **k: LOG.append(a[0]))
check("...and a run under --revalidate re-sends them; get_vlm_output deletes and re-queries, the dropped one stays dropped",
      res["sent"] == 6 and res["captioned"] == 5 and res["dropped"] == 1
      and json.loads(get_from_cache(k, V.vlm_cache))["server_fingerprint"] == "fp-B")
check("the tool logs the plan (model, budget, prompt) and progress with img/s",
      any("max_tokens 1024" in ln for ln in LOG) and any("img/s" in ln for ln in LOG))

# main(): summary lines and the exit code
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    rc = T.main(["--bench-root", os.path.join(_TMP, "configs"), "--check-only"])
lines = [ln for ln in buf.getvalue().splitlines() if ln.startswith("=== PRECAPTION SUMMARY")]
check("main prints one PRECAPTION SUMMARY per register plus ALL and exits 0 without errors",
      rc == 0 and len(lines) == 2 and "register=centered images=6 cached_before=5" in lines[0] and "register=ALL" in lines[1])

print(f"{len(PASSED)} checks passed")
