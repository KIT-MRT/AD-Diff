"""The feature-based approach without subsampling and the single-stage feature-based approach: VLMQwenFeatureFullSetProposer,
VLMQwenFeatureEmbedsProposer's `renormalize` / `greedy` options, and the arms configs/arms/full_set_feature_based.yaml and
configs/arms/single_stage_feature_based.yaml.

Run: python tests/test_feature_fullset_proposer.py   (CPU only; needs the Qwen/Qwen3.8-27B config and preprocessor json in
the Hugging Face cache, no weights, no server: the vision tower and the OpenAI client are fakes, the VLM cache a throwaway
LMDB delta)

What must hold:
  * the arms: full_set_feature_based = the full-set proposer, ONE greedy decode, renormalize to_group_means, no sampling keys,
    data cap null, NullRanker; single_stage_feature_based = the sampled proposer with 1 round x 100 images, one greedy decode,
    renormalize to_group_means, NullRanker, sampled like the image-based single-stage arm;
  * the full-set proposer: ONE tensor = mean over every image of A minus mean over every image of B (float64 sums, streamed
    through feature_sum, never features()); num_hypotheses decodes; no run-rng draw; no image panels; sampling keys and
    empty sets refused; a duplicated image counts twice; the cache key is compact (no image path) whatever the set size;
    a rerun is served from the cache; a changed image is a miss decoded with the SAME seeds;
  * renormalize to_group_means scales the difference to the group means' mean token norm and keeps its direction; the
    reference carries the key, the stats the pre-scale norms; identical sets are refused;
  * greedy: one argmax request without a seed (Qwen3.8's presence penalty kept), over the same tensor and reference as the
    sampled decodes; a decode cut at max_tokens is dropped (no hypothesis);
  * main.py resolves the full-set proposer as a full-dataset proposer (not a SamplingProposer).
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
_TMP = tempfile.mkdtemp(prefix="feature_fullset_test_")
os.environ["AD_DIFF_CACHE_DELTA"] = os.path.join(_TMP, "delta")   # before the first cache open

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402

import serve.utils_vlm as UV  # noqa: E402
import components.proposer as P  # noqa: E402
from serve.utils_general import fast_realpath  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


def raises(fn, needle=None):
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        return needle is None or needle in f"{type(e).__name__}: {e}"
    return False


ARMS = os.path.join(REPO, "configs", "arms")
_arm = lambda s: yaml.safe_load(open(os.path.join(ARMS, f"{s}.yaml")))  # noqa: E731
MODE_KEYS = ("difference_modes", "ranker_modes", "proposer_modes")

# ---- 1. the arms ---------------------------------------------------------------------------------------------------------
TWO, FULL, SS, IMS = (_arm(s) for s in ("two_stage_feature_based", "full_set_feature_based", "single_stage_feature_based",
                                        "single_stage_image_based"))
fp, tp = FULL["proposer"], TWO["proposer"]
check("full_set_feature_based: the full-set proposer, one greedy decode, renormalize to_group_means, no sampling keys, "
      "token grids (token_pooling none)",
      fp["method"] == "VLMQwenFeatureFullSetProposer" and fp["num_hypotheses"] == 1 and fp["greedy"] is True
      and fp["renormalize"] == "to_group_means" and not any(k in fp for k in ("num_rounds", "num_samples", "sampling_method"))
      and fp.get("token_pooling", "none") == "none")
check("...its other proposer keys are the two-stage feature arm's (model, prompt, preprocessing, tower, budget)",
      {k: v for k, v in fp.items() if k not in ("method", "num_hypotheses", "greedy", "renormalize", "token_pooling")}
      == {k: v for k, v in tp.items() if k not in ("method", "num_hypotheses", "num_rounds", "num_samples", "sampling_method")})
check("...every image (data cap null), NullRanker, the paper's judge",
      FULL["data"]["max_full_dataset_samples"] is None and FULL["ranker"] == {"method": "NullRanker", "classify_threshold": 0.0}
      and FULL["evaluator"] == TWO["evaluator"])
sp = SS["proposer"]
check("single_stage_feature_based: VLMQwenFeatureEmbedsProposer, 1 round x 100 images, one greedy decode, renormalize, "
      "FEATURE_PROMPT, no token pooling, NullRanker",
      sp["method"] == "VLMQwenFeatureEmbedsProposer" and (sp["num_rounds"], sp["num_samples"], sp["num_hypotheses"]) == (1, 100, 1)
      and sp["greedy"] is True and sp["renormalize"] == "to_group_means" and sp["prompt"] == "FEATURE_PROMPT"
      and "token_pooling" not in sp and SS["ranker"] == {"method": "NullRanker", "classify_threshold": 0.0})
check("...its other proposer keys are the two-stage feature arm's",
      {k: v for k, v in sp.items() if k not in ("num_rounds", "num_samples", "num_hypotheses", "greedy", "renormalize")}
      == {k: v for k, v in tp.items() if k not in ("num_rounds", "num_samples", "num_hypotheses")})
check("...it samples as the image-based single-stage arm: 1 x 100, sampling_method random, the same data cap",
      (sp["num_rounds"], sp["num_samples"], sp["sampling_method"], SS["data"]["max_full_dataset_samples"])
      == (IMS["proposer"]["num_rounds"], IMS["proposer"]["num_samples"], IMS["proposer"]["sampling_method"],
          IMS["data"]["max_full_dataset_samples"]))

# ---- fakes --------------------------------------------------------------------------------------------------------------------
UV.get_server_version = lambda *a, **k: "0.28.0-test"
UV.get_server_fingerprint = lambda *a, **k: "fp-test"
T_TOK, H = 64, 5120


def feat_of(path):
    """A deterministic (64, 5120) float32 grid per image path (the fake tower), keyed by the resolved path."""
    path = fast_realpath(path)
    g = torch.Generator().manual_seed(int.from_bytes(path.encode()[-8:], "little") % (2 ** 31))
    return torch.randn(T_TOK, H, generator=g) * 3 + 1


class FakeExtractor:
    """features() for the sampled proposer, feature_sum() for the full set."""

    def __init__(self):
        self.features_calls, self.sum_calls = [], []

    def features(self, paths):
        self.features_calls.append(list(paths))
        return torch.stack([feat_of(p) for p in paths]).float()

    def feature_sum(self, paths, token_means=None):
        self.sum_calls.append(list(paths))
        return torch.stack([feat_of(p) for p in paths]).double().sum(0), len(paths)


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
                content, finish = outer.answer(kw) if outer.answer else (f"thing {kw.get('seed')}", "stop")
                return types.SimpleNamespace(choices=[_Choice(content, finish)])

        self.chat = types.SimpleNamespace(completions=_Completions())
        self.answer = None


CLIENT = FakeClient()
UV.get_openai_client = lambda *a, **k: CLIENT

IMGS = []
for i in range(52):
    p = os.path.join(_TMP, f"img{i:02d}.jpg")
    Image.new("RGB", (40 + i, 30 + i), (i, 2 * i, 3 * i)).save(p, format="JPEG")
    IMGS.append(p)
A = [{"path": p} for p in IMGS[:24]]
B = [{"path": p} for p in IMGS[24:48]]
EXTRA = [{"path": p} for p in IMGS[48:52]]
SAMPLED = {"method": "VLMQwenFeatureEmbedsProposer", "model": "Qwen/Qwen3.8-27B", "num_rounds": 3, "num_samples": 20,
           "sampling_method": "random", "num_hypotheses": 10, "prompt": "FEATURE_PROMPT", "context_mode": "no_context",
           "feature_preprocessing": {"size": 256, "resize": "center_crop"}, "vision_device": "cpu", "vision_dtype": "bfloat16",
           "max_tokens": 128, "vlm_hostname": "localhost"}
FULLSET = {k: v for k, v in SAMPLED.items() if k not in ("num_rounds", "num_samples", "sampling_method")} | {
    "method": "VLMQwenFeatureFullSetProposer", "num_hypotheses": 30}


def make(cls, base, **over):
    p = cls({**base, **over}, np.random.default_rng(7))
    fe = FakeExtractor()
    p._extractor = fe                       # the tower: a fake, so no weights load
    return p, fe


def _load(b64):
    return torch.load(io.BytesIO(base64.b64decode(b64)), weights_only=True)


def sent_tensors(calls):
    out = {}
    for kw in calls:
        e = kw["messages"][0]["content"][0]["image_embeds"]
        out.setdefault(e["image_embeds"], []).append(kw)
    return {k: (_load(k), v) for k, v in out.items()}


def grid_mean(paths):
    return torch.stack([feat_of(p) for p in paths]).double().sum(0) / len(paths)   # as the proposer: float64 sum / n


def tok_norm(t):
    return float(t.float().norm(dim=-1).mean())


def cos(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    return float(a @ b / (a.norm() * b.norm()))


# ---- 2. the full set ----------------------------------------------------------------------------------------------------------------
check("the full-set proposer refuses sampling keys (they would be read by nobody)",
      all(raises(lambda k=k, v=v: make(P.VLMQwenFeatureFullSetProposer, FULLSET, **{k: v}), "read by")
          for k, v in (("num_rounds", 3), ("num_samples", 20), ("sampling_method", "random"), ("max_workers", 2))))
check("...and is a full-dataset proposer (not a SamplingProposer): main.py's shared cap applies to it",
      not issubclass(P.VLMQwenFeatureFullSetProposer, P.SamplingProposer) and issubclass(P.VLMQwenFeatureFullSetProposer, P.Proposer))
fs, fe_f = make(P.VLMQwenFeatureFullSetProposer, FULLSET)
state0 = np.random.default_rng(7).bit_generator.state
n2 = len(CLIENT.calls)
hyps_f, logs_f, imgs_f = fs.propose(list(A), list(B))
calls_f = CLIENT.calls[n2:]
st_f = sent_tensors(calls_f)
check("full set: 30 decodes of ONE tensor; no run-rng draw; no image panels; one log row with both set sizes",
      len(calls_f) == 30 and len(st_f) == 1 and fs.rng.bit_generator.state == state0 and imgs_f == []
      and len(logs_f) == 1 and logs_f[0]["n_images"] == [24, 24] and len(hyps_f) == 30)
fa_paths = sorted(fast_realpath(x["path"]) for x in A)
fb_paths = sorted(fast_realpath(x["path"]) for x in B)
(t_f, _), = st_f.values()
check("the tensor is mean over ALL 24 of A minus ALL 24 of B (float64 sums), bf16 (64, 5120)",
      torch.equal(t_f, (grid_mean(fa_paths) - grid_mean(fb_paths)).float().to(torch.bfloat16)) and tuple(t_f.shape) == (64, 5120))
check("the tower streamed: feature_sum once per set over its sorted paths, features() never",
      fe_f.sum_calls == [fa_paths, fb_paths] and fe_f.features_calls == [])
item_ref, ref_sha, seed_sha = fs.references(fa_paths, fb_paths)
big = [fast_realpath(x) for x in IMGS] * 40                         # 2,080 "images": the key must not grow with them
ref_big, _, _ = fs.references(sorted(big), sorted(big))
key = UV.vlm_request_key([UV.ImageEmbeds(ref_big, [], fs.grid_thw, lambda: 1 / 0)], None, fs.model, prompt3=fs.prompt,
                         sampling_seed=1, max_tokens=128)
check("the key is compact -- no image path, under 3 kB -- for 2,080 images; it holds the recipe and the set digests",
      len(key) < 3000 and _TMP not in key and fs.revision in key and "paths_sha256" in key and "sources_sha256" in key)
seeds_f = logs_f[0]["sampling_seeds"]
check("seeds: 30 consecutive, from the reference WITHOUT the stats digest",
      seeds_f == list(range(seeds_f[0], seeds_f[0] + 30)) and seeds_f[0] == int(seed_sha[:8], 16) % (2 ** 31 - 1 - 30))
n3 = len(CLIENT.calls)
fs_b, fe_fb = make(P.VLMQwenFeatureFullSetProposer, FULLSET)
hyps_fb, logs_fb, _ = fs_b.propose(list(A), list(B))
check("a rerun is served from the cache: no request, no tower, the same hypotheses",
      len(CLIENT.calls) == n3 and fe_fb.sum_calls == [] and hyps_fb == hyps_f and logs_fb[0]["features_computed"] is False)
time.sleep(1.1)
Image.new("RGB", (99, 77), (1, 1, 1)).save(IMGS[3], format="JPEG")   # an image of A regenerated in place
fs_c, fe_fc = make(P.VLMQwenFeatureFullSetProposer, FULLSET)
_, logs_fc, _ = fs_c.propose(list(A), list(B))
check("a changed image is a miss (the stats digest in the reference) -- decoded with the SAME seeds",
      len(CLIENT.calls) == n3 + 30 and len(fe_fc.sum_calls) == 2 and logs_fc[0]["sampling_seeds"] == seeds_f
      and logs_fc[0]["embeds_ref_sha256"] != logs_f[0]["embeds_ref_sha256"])
check("an empty set is refused", raises(lambda: fs.propose([], list(B)), "empty set"))
dup = list(A) + [A[0]]
_, logs_dup, _ = make(P.VLMQwenFeatureFullSetProposer, FULLSET)[0].propose(dup, list(B))
check("a duplicated image counts twice (the mean is over the set as given)", logs_dup[0]["n_images"] == [25, 24])

# ---- 3. renormalize to_group_means -------------------------------------------------------------------------------------------------
check("renormalize is validated", raises(lambda: make(P.VLMQwenFeatureEmbedsProposer, SAMPLED, renormalize="unit"), "renormalize"))
r1 = sorted(fast_realpath(x["path"]) for x in A[:20])
r2 = sorted(fast_realpath(x["path"]) for x in B[:20])
p_un, _ = make(P.VLMQwenFeatureEmbedsProposer, SAMPLED)
# sampled grid: d0 = fa - fb (float32 means of the round's grids), scale = mean(token norm of fa, fb) / token norm of d0
sr, _ = make(P.VLMQwenFeatureEmbedsProposer, SAMPLED, renormalize="to_group_means")
t_r, st_r = sr.difference(r1, r2)
ga = torch.stack([feat_of(x) for x in r1]).mean(0)
gb = torch.stack([feat_of(x) for x in r2]).mean(0)
d0 = ga - gb
target = (float(ga.norm(dim=-1).mean()) + float(gb.norm(dim=-1).mean())) / 2
scale = target / float(d0.norm(dim=-1).mean())
check("sampled grid: the sent tensor is (mean_A - mean_B) x one factor, cast to bf16; factor = group means' token norm / the difference's",
      torch.equal(t_r, (d0 * scale).to(torch.bfloat16)) and abs(st_r["renorm_scale"] - scale) < 1e-6 * scale
      and st_r["renormalize"] == "to_group_means")
check("...its mean token norm IS the group means' (bf16 tolerance), its direction the unrenormalized difference's",
      abs(tok_norm(t_r) - target) < 0.01 * target and cos(t_r, p_un.difference(r1, r2)[0]) > 0.999 and scale > 1)
check("...the reference carries renormalize; the unrenormalized reference has no such key",
      sr.descriptor(r1, r2)["renormalize"] == "to_group_means" and "renormalize" not in p_un.descriptor(r1, r2)
      and {k: v for k, v in sr.descriptor(r1, r2).items() if k != "renormalize"} == p_un.descriptor(r1, r2))
check("...stats keep the PRE-scale norms (token_norm_difference) next to the factor",
      abs(st_r["token_norm_difference"] - float(d0.norm(dim=-1).mean())) < 1e-4 and st_r["renorm_target"] > st_r["token_norm_difference"])
check("unrenormalized stats carry no renorm keys", not any(k.startswith("renorm") for k in p_un.difference(r1, r2)[1]))
frn, fe_rn = make(P.VLMQwenFeatureFullSetProposer, FULLSET, renormalize="to_group_means")
n5 = len(CLIENT.calls)
_, logs_rn, _ = frn.propose(list(A), list(B))
(t_fr, _), = sent_tensors(CLIENT.calls[n5:]).values()
FA, FB = grid_mean(fa_paths).float(), grid_mean(fb_paths).float()
target_f = (float(FA.norm(dim=-1).mean()) + float(FB.norm(dim=-1).mean())) / 2
check("full set: 30 decodes of one tensor at the full means' token norm, the direction of the plain full-set difference",
      len(CLIENT.calls) - n5 == 30 and abs(tok_norm(t_fr) - target_f) < 0.01 * target_f and cos(t_fr, t_f) > 0.999
      and logs_rn[0]["renormalize"] == "to_group_means" and json.loads(logs_rn[0]["feature_stats"])["renorm_scale"] > 1)
check("...its reference differs from the plain full set's (its own decode population)",
      frn.references(fa_paths, fb_paths)[0] != fs.references(fa_paths, fb_paths)[0]
      and json.loads(frn.references(fa_paths, fb_paths)[0])["renormalize"] == "to_group_means"
      and "renormalize" not in json.loads(fs.references(fa_paths, fb_paths)[0]))
check("identical sets cannot be renormalized (a zero difference has no direction): refused",
      raises(lambda: frn.difference(fb_paths, fb_paths), "difference is zero"))

# ---- 4. greedy: ONE decode -------------------------------------------------------------------------------------------------------
check("greedy is validated: a non-bool is refused, and greedy with num_hypotheses > 1 is refused (it would repeat itself)",
      raises(lambda: make(P.VLMQwenFeatureFullSetProposer, FULLSET, greedy="yes"), "greedy")
      and raises(lambda: make(P.VLMQwenFeatureFullSetProposer, FULLSET, greedy=True), "num_hypotheses must be 1"))
fa_ext = sorted(fast_realpath(x["path"]) for x in A + EXTRA)
fg, fe_g = make(P.VLMQwenFeatureFullSetProposer, FULLSET, greedy=True, num_hypotheses=1)
n7 = len(CLIENT.calls)
CLIENT.answer = lambda kw: ("a bicycle", "stop")
h_g, logs_g, _ = fg.propose(list(A) + list(EXTRA), list(B))
CLIENT.answer = None
calls_g = CLIENT.calls[n7:]
kw = calls_g[0] if calls_g else {}
check("greedy full set: ONE request, argmax (temperature 0, top_p 0.1, top_k 1), Qwen3.8's presence penalty 1.5 kept, no seed",
      len(calls_g) == 1 and kw["temperature"] == 0.0 and kw["top_p"] == 0.1 and kw["extra_body"]["top_k"] == 1
      and kw["presence_penalty"] == 1.5 and "seed" not in kw and kw["max_tokens"] == 128
      and kw["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False})
check("...one hypothesis; the log says greedy and has no seed", h_g == ["a bicycle"] and logs_g[0]["greedy"] is True
      and logs_g[0]["sampling_seeds"] == [None] and logs_g[0]["n_requested"] == 1)
(t_g, _), = sent_tensors(calls_g).values()
check("...over the SAME tensor and reference as the sampled full-set decodes (only the decoding differs)",
      fg.references(fa_ext, fb_paths)[0] == make(P.VLMQwenFeatureFullSetProposer, FULLSET)[0].references(fa_ext, fb_paths)[0]
      and torch.equal(t_g, (grid_mean(fa_ext) - grid_mean(fb_paths)).float().to(torch.bfloat16)))
CLIENT.answer = lambda kw: ("Thinking Process: 1. **Analyze the", "length")
fg2, _ = make(P.VLMQwenFeatureFullSetProposer, FULLSET, greedy=True, num_hypotheses=1, max_tokens=64)
h_t, logs_t, _ = fg2.propose(list(A), list(B))
CLIENT.answer = None
check("a greedy decode cut at max_tokens is dropped and counted: the config then has NO hypothesis (the EMPTY path)",
      h_t == [] and logs_t[0]["n_truncated"] == 1 and logs_t[0]["n_dropped"] == 1)

# ---- 5. the single-stage feature proposer, functional ----------------------------------------------------------------------------
s1, _ = make(P.VLMQwenFeatureEmbedsProposer, SAMPLED, num_rounds=1, num_samples=len(A), num_hypotheses=1, greedy=True,
             renormalize="to_group_means")
n8 = len(CLIENT.calls)
CLIENT.answer = lambda kw: ("a delivery van", "stop")
h_s, logs_s, _ = s1.propose(list(A), list(B))
CLIENT.answer = None
calls_s = CLIENT.calls[n8:]
kw = calls_s[0] if calls_s else {}
check("single stage: ONE round, ONE request, argmax (temperature 0, top_p 0.1, top_k 1, presence 1.5, no seed), "
      "FEATURE_PROMPT after the tensor, ONE hypothesis",
      len(calls_s) == 1 and kw.get("temperature") == 0.0 and kw.get("top_p") == 0.1 and kw["extra_body"]["top_k"] == 1
      and kw.get("presence_penalty") == 1.5 and "seed" not in kw and h_s == ["a delivery van"]
      and "Describe this image in 1-3 words." in json.dumps(kw["messages"]))
(t_s, _), = sent_tensors(calls_s).values()
_pa, _pb = [x["path"] for x in A], [x["path"] for x in B]
d_s = (grid_mean(_pa) - grid_mean(_pb)).float()
check("...the tensor is the RENORMALIZED difference of the groups' mean grids (bf16 tolerance)",
      abs(tok_norm(t_s.float()) - (tok_norm(grid_mean(_pa).float()) + tok_norm(grid_mean(_pb).float())) / 2) < 0.05 * tok_norm(t_s.float())
      and cos(t_s.float(), d_s) > 0.99)

# ---- 6. wiring ------------------------------------------------------------------------------------------------------------------------
import main as M  # noqa: E402
check("main.py resolves the full-set proposer class", M._resolve_proposer_class("VLMQwenFeatureFullSetProposer") is P.VLMQwenFeatureFullSetProposer)

print(f"\n{len(PASSED)} checks passed.")
