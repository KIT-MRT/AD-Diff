"""The feature-based proposer in Qwen3.8's feature space, served and cached: VLMQwenFeatureEmbedsProposer +
serve.utils_vlm.ImageEmbeds + arm configs/arms/two_stage_feature_based.yaml.

Run: python tests/test_feature_embeds_proposer.py   (CPU only; needs the Qwen/Qwen3.8-27B config and preprocessor json in
the Hugging Face cache, no weights, no server: the vision tower and the OpenAI client are fakes, the VLM cache a
throwaway LMDB delta)

What must hold:
  * the arm: VLMQwenFeatureEmbedsProposer on Qwen3.8, 3 rounds x 20 images x 10 decodes, FEATURE_PROMPT, CLIPRanker;
  * the constructor resolves Qwen3.8's grid (256 px -> 1 x 16 x 16 patches -> 64 tokens of 5120), the checkpoint revision
    and the prompt BY NAME, and refuses a size off the patch grid / below the processor's minimum, unknown preprocessing
    keys and a deepstack checkpoint;
  * a round sends num_hypotheses requests, each [image_embeds, prompt] with the tensor = mean_A - mean_B of the tower's
    features (sorted paths, bf16), grid [[1, 16, 16]], Qwen3.8's sampling and distinct per-request seeds derived from the
    round's images; the tower runs once per round; get_hypotheses draws nothing from the run rng;
  * the cache key holds the reference (paths, revision, recipe), never the tensor; a rerun is served entirely from the cache
    (no feature computed, no request); a changed source image is a miss; empty / truncated decodes are dropped and counted;
  * an image-path request (paths, a string prompt) keeps its message and key; max_image_edge with embeds is refused.
"""
import base64
import io
import json
import os
import sys
import tempfile
import time
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.pop("AD_DIFF_CACHE_ROOT", None)
os.environ.pop("AD_DIFF_CACHE_BACKEND", None)
_TMP = tempfile.mkdtemp(prefix="feature_embeds_test_")
os.environ["AD_DIFF_CACHE_DELTA"] = os.path.join(_TMP, "delta")   # before the first cache open

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402

import serve.utils_vlm as UV  # noqa: E402
import components.proposer as P  # noqa: E402
from components import prompts  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


def raises(fn, needle=None):
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        return needle is None or needle in str(e)
    return False


ARMS = os.path.join(REPO, "configs", "arms")
_arm = lambda s: yaml.safe_load(open(os.path.join(ARMS, f"{s}.yaml")))  # noqa: E731

# ---- 1. the arm ---------------------------------------------------------------------------------------------------------
NEW = _arm("two_stage_feature_based")
pb = NEW["proposer"]
check("the arm's proposer: VLMQwenFeatureEmbedsProposer on Qwen3.8, 3 rounds x 20 images x 10 decodes, FEATURE_PROMPT; "
      "ranker CLIPRanker",
      pb["method"] == "VLMQwenFeatureEmbedsProposer" and pb["model"] == "Qwen/Qwen3.8-27B"
      and (pb["num_rounds"], pb["num_samples"], pb["num_hypotheses"]) == (3, 20, 10)
      and pb["prompt"] == "FEATURE_PROMPT" and NEW["ranker"]["method"] == "CLIPRanker")

# ---- fakes --------------------------------------------------------------------------------------------------------------------
UV.get_server_version = lambda *a, **k: "0.28.0-test"
UV.get_server_fingerprint = lambda *a, **k: "fp-test"
T_TOK, H = 64, 5120


def feat_of(path):
    """A deterministic (64, 5120) grid per image path (the fake tower)."""
    g = torch.Generator().manual_seed(int.from_bytes(path.encode()[-8:], "little") % (2 ** 31))
    return torch.randn(T_TOK, H, generator=g)


class FakeExtractor:
    def __init__(self):
        self.calls = []

    def features(self, paths):
        self.calls.append(list(paths))
        return torch.stack([feat_of(p) for p in paths]).float()


class _Msg:
    def __init__(self, c):
        self.content, self.reasoning_content = c, ""


class _Choice:
    def __init__(self, c, f):
        self.message, self.finish_reason = _Msg(c), f


class FakeClient:
    def __init__(self):
        self.calls, outer = [], self

        class _Completions:
            @staticmethod
            def create(**kw):
                outer.calls.append(kw)
                seed = kw.get("seed")
                if outer.answer is not None:
                    content, finish = outer.answer(seed)
                else:
                    content, finish = f"thing {seed}", "stop"
                return types.SimpleNamespace(choices=[_Choice(content, finish)])

        self.chat = types.SimpleNamespace(completions=_Completions())
        self.answer = None


CLIENT = FakeClient()
UV.get_openai_client = lambda *a, **k: CLIENT

IMGS = []
for i in range(48):
    p = os.path.join(_TMP, f"img{i:02d}.jpg")
    Image.new("RGB", (40 + i, 30 + i), (i, 2 * i, 3 * i)).save(p, format="JPEG")
    IMGS.append(p)
A = [{"path": p} for p in IMGS[:24]]
B = [{"path": p} for p in IMGS[24:]]
BASE = {"method": "VLMQwenFeatureEmbedsProposer", "model": "Qwen/Qwen3.8-27B", "num_rounds": 3, "num_samples": 20,
        "sampling_method": "random", "num_hypotheses": 10, "prompt": "FEATURE_PROMPT", "context_mode": "no_context",
        "feature_preprocessing": {"size": 256, "resize": "center_crop"}, "vision_device": "cpu", "vision_dtype": "bfloat16",
        "max_tokens": 128, "vlm_hostname": "localhost"}


def make(**over):
    p = P.VLMQwenFeatureEmbedsProposer({**BASE, **over}, np.random.default_rng(7))
    fe = FakeExtractor()
    p._extractor = fe          # the tower: a fake, so no weights load (extractor() returns the set one)
    return p, fe


# ---- 2. resolution and refusals ------------------------------------------------------------------------------------------------
p, fe = make()
check("Qwen3.8 at 256 px: grid 1 x 16 x 16, 64 merged tokens of 5120", p.grid_thw == (1, 16, 16) and p.n_tokens == 64 and p.hidden == 5120)
check("the checkpoint revision is the cached snapshot's commit", len(p.revision) == 40 and all(c in "0123456789abcdef" for c in p.revision))
check("the prompt is resolved BY NAME (not sent as the literal 'FEATURE_PROMPT')", p.prompt == prompts.FEATURE_PROMPT != "FEATURE_PROMPT")
check("a size off the 32-px grid is refused", raises(lambda: make(feature_preprocessing={"size": 250}), "multiple of patch x merge"))
check("a size below the processor's minimum (224 px < 65536 pixels) is refused", raises(lambda: make(feature_preprocessing={"size": 224}), "outside the processor"))
check("unknown preprocessing keys and resize values are refused",
      raises(lambda: make(feature_preprocessing={"size": 256, "pad": 1}), "unknown keys") and raises(lambda: make(feature_preprocessing={"resize": "stretch"}), "resize"))
import transformers  # noqa: E402
_orig = transformers.AutoConfig.from_pretrained
transformers.AutoConfig.from_pretrained = lambda *a, **k: types.SimpleNamespace(vision_config=types.SimpleNamespace(
    deepstack_visual_indexes=[8, 16, 24], patch_size=16, spatial_merge_size=2, out_hidden_size=2048))
check("a deepstack checkpoint is refused (vLLM would expect the levels concatenated)", raises(lambda: make(), "deepstack"))
transformers.AutoConfig.from_pretrained = _orig

# ---- 3. propose() end to end ------------------------------------------------------------------------------------------------------
rng_probe = np.random.default_rng(7)
for _ in range(3):                                     # what SamplingProposer draws: the samples, nothing else
    rng_probe.choice(24, 20, replace=False), rng_probe.choice(24, 20, replace=False)
hyps, logs, _ = p.propose(list(A), list(B))
check("get_hypotheses draws nothing from the run rng: its state after propose = after the 3 x 2 sample draws alone",
      p.rng.bit_generator.state == rng_probe.bit_generator.state)
check("3 rounds x 10 decodes = 30 requests, 30 hypotheses; the tower ran once per round over its 20 + 20 images",
      len(CLIENT.calls) == 30 and len(hyps) == 30 and len(fe.calls) == 3 and all(len(c) == 40 for c in fe.calls))
kw = CLIENT.calls[0]
content = kw["messages"][0]["content"]
check("each request is ONE user turn [image_embeds, prompt] -- the [image, text] template of the image proposers",
      len(kw["messages"]) == 1 and [c["type"] for c in content] == ["image_embeds", "text"] and content[1]["text"] == prompts.FEATURE_PROMPT)


def _load(b64):
    return torch.load(io.BytesIO(base64.b64decode(b64)), weights_only=True)


ok, seeds_by_round = True, {}
for kw in CLIENT.calls:
    emb = kw["messages"][0]["content"][0]["image_embeds"]
    t, grid = _load(emb["image_embeds"]), _load(emb["image_grid_thw"])
    seeds_by_round.setdefault(emb["image_embeds"], []).append(kw["seed"])     # keyed by the whole payload (one per round)
    ok &= t.dtype == torch.bfloat16 and tuple(t.shape) == (64, 5120) and grid.tolist() == [1, 16, 16] and grid.dtype == torch.int64
check("the wire tensor is bf16 (64, 5120) and the grid ONE item's int64 [1, 16, 16] (vLLM stacks per-item grids)", ok)
log0 = logs[0]
fa = torch.stack([feat_of(x) for x in fe.calls[0][:20]]).mean(0)
fb = torch.stack([feat_of(x) for x in fe.calls[0][20:]]).mean(0)
sent = {}
for kw in CLIENT.calls:
    e = kw["messages"][0]["content"][0]["image_embeds"]["image_embeds"]
    sent.setdefault(e, kw)
first = [t for t in (_load(e) for e in sent) if torch.equal(t, (fa - fb).to(torch.bfloat16))]
check("...and it is mean_A - mean_B of the tower's features of the round's images (A first, sorted paths)", len(first) == 1)
check("the tower saw each round's paths sorted, A's then B's (the order the key names)",
      all(c[:20] == sorted(c[:20]) and c[20:] == sorted(c[20:]) for c in fe.calls))
check("three distinct tensors, ten requests each", len(sent) == 3 and sorted(len(v) for v in seeds_by_round.values()) == [10, 10, 10])
check("Qwen3.8's non-thinking sampling with a seed per request: 0.7 / 0.8 / top_k 20 / presence 1.5, thinking off, 128 tokens",
      all(k["temperature"] == 0.7 and k["top_p"] == 0.8 and k["extra_body"]["top_k"] == 20 and k["presence_penalty"] == 1.5
          and k["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False} and k["max_tokens"] == 128
          and k["model"] == "Qwen/Qwen3.8-27B" for k in CLIENT.calls))
check("the seeds of a round are consecutive and distinct, and differ between rounds (they come from the round's images)",
      all(sorted(v) == list(range(min(v), min(v) + 10)) for v in seeds_by_round.values())
      and len({min(v) for v in seeds_by_round.values()}) == 3 and log0["sampling_seeds"] == sorted(log0["sampling_seeds"]))
check("logs: outputs, counts, seeds, the reference hash, features computed, feature stats (norms, sha256)",
      log0["output"] == [f"thing {s}" for s in log0["sampling_seeds"]] and log0["n_dropped"] == 0 and log0["features_computed"] is True
      and json.loads(log0["feature_stats"])["tokens"] == 64 and len(log0["embeds_ref_sha256"]) == 16)

# ---- 4. the cache ------------------------------------------------------------------------------------------------------------------
from serve.utils_general import fast_realpath  # noqa: E402
p1 = sorted(fast_realpath(x) for x in fe.calls[0][:20])
p2 = sorted(fast_realpath(x) for x in fe.calls[0][20:])
item = UV.ImageEmbeds(json.dumps(p.descriptor(p1, p2), sort_keys=True), p1 + p2, p.grid_thw, lambda: 1 / 0)
key = UV.vlm_request_key([item], None, p.model, prompt3=p.prompt, sampling_seed=logs[0]["sampling_seeds"][0], max_tokens=128)
check("the cache key holds the reference -- paths, revision, recipe -- and no tensor (building it computes nothing)",
      "image_embeds" in key and p.revision in key and p1[0] in key and len(key) < 20000 and '"ref"' in key)
n_calls, n_feat = len(CLIENT.calls), len(fe.calls)
p_b, fe_b = make()
hyps_b, logs_b, _ = p_b.propose(list(A), list(B))
check("a rerun is served entirely from the cache: no request, no feature computed, the same hypotheses",
      len(CLIENT.calls) == n_calls and len(fe_b.calls) == 0 and hyps_b == hyps and all(l["features_computed"] is False for l in logs_b))
target = fe.calls[0][0]
time.sleep(1.1)
Image.new("RGB", (99, 77), (1, 1, 1)).save(target, format="JPEG")       # a source image regenerated in place
p_c, fe_c = make()
_, logs_c, _ = p_c.propose(list(A), list(B))
check("a changed source image is a miss for every round that used it (its mtime + size are checked on the hit)",
      len(fe_c.calls) >= 1 and all(target in c for c in fe_c.calls) and len(CLIENT.calls) > n_calls)

CLIENT.answer = lambda seed: (("cut mid", "length") if seed % 2 else (f"ok {seed}", "stop"))
p_d, _ = make(num_hypotheses=6)
d1, d2 = [{"path": x} for x in IMGS[:20]], [{"path": x} for x in IMGS[28:48]]
ans, lg = p_d.get_hypotheses(d1, d2)
check("a truncated decode (finish_reason length) is dropped and counted, never cached; the others are kept",
      lg["n_requested"] == 6 and lg["n_truncated"] == 3 and lg["n_dropped"] == 3 and len(ans) == 3 and all(a.startswith("ok ") for a in ans))
CLIENT.answer = lambda seed: ("", "stop")
p_e, _ = make(num_hypotheses=2)
check("an EMPTY untruncated answer fails fast, as for every VLM caller (get_vlm_output's policy)",
      raises(lambda: p_e.get_hypotheses([{"path": x} for x in IMGS[1:21]], [{"path": x} for x in IMGS[27:47]]), "VLM output unusable"))
CLIENT.answer = None

# ---- 5. image-path requests are unchanged -------------------------------------------------------------------------------------------
msgs = UV.vlm_messages("P", ["/x/a.jpg"], images2=["/x/b.jpg"], prompt2="Q", prompt3="R", system_prompt="S")
check("a path request renders the plain message (text first, image_url parts)",
      msgs == [{"role": "system", "content": "S"}, {"role": "user", "content": [
          {"type": "text", "text": "P"}, {"type": "image_url", "image_url": {"url": "/x/a.jpg"}}, {"type": "text", "text": "Q"},
          {"type": "image_url", "image_url": {"url": "/x/b.jpg"}}, {"type": "text", "text": "R"}]}])
k_old = UV.vlm_request_key(["/x/a.jpg"], "P", "Qwen/Qwen3-VL-30B-A3B-Instruct", key_path=UV.LEGACY_KEY_PATH)
check("...and its key (older spelling, unresolved path) is the json of (model, messages, sampling args)",
      json.loads(k_old) == {"model": "Qwen/Qwen3-VL-30B-A3B-Instruct", "messages": [{"role": "user", "content": [
          {"type": "text", "text": "P"}, {"type": "image_url", "image_url": {"url": "/x/a.jpg"}}]}],
          **UV.vlm_extra_args("Qwen/Qwen3-VL-30B-A3B-Instruct")})
check("max_image_edge with an ImageEmbeds item is refused",
      raises(lambda: UV.get_vlm_output([item], None, p.model, "localhost", max_image_edge=512), "max_image_edge"))
check("an ImageEmbeds item cannot be painted", raises(lambda: UV.vlm_messages(None, [item], image_paints=[{"box": [0, 0, 1, 1]}]), "painted"))

print(f"\n{len(PASSED)} checks passed.")
