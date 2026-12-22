"""The no-difference test of the single-stage and full-set feature arms: the norm of the token-averaged difference against
label permutations (components.null_statistics.mean_difference_norm_test), run by VLMQwenFeatureEmbedsProposer /
VLMQwenFeatureFullSetProposer when `null_permutations` is set (the arms' proposer_modes.null), its p on every hypothesis as
q_featnorm for tools/null_eval.py.

Run: python tests/test_feature_null_test.py   (CPU only; needs the Qwen/Qwen3.8-27B config and preprocessor json in the
Hugging Face cache, no weights, no server: the tower and the OpenAI client are fakes, the VLM cache a throwaway LMDB delta)

What must hold:
  * the test: observed = ||mean(A) - mean(B)|| of the rows; p = (1 + #{perm >= obs}) / (1 + n_perm); deterministic in the seed;
    about 5 % of true-null configs at p <= 0.05; a clear difference gets the smallest p; a huge common offset (a diluted set's
    means agreeing to many digits) changes neither the norm nor p; malformed input refused;
  * the proposers: with the key in null mode every answer is a dict carrying the config's p as p_featnorm / q_featnorm and the
    log a null_test record; on a decode MISS the token averages come from the difference computation itself (no second tower
    pass), on a decode HIT they are streamed through the tower, with the same p; the statistic is over exactly the images the
    proposer used (the sampled 20 + 20, or every image); without the key the answers are strings; the key is refused
    outside null mode and when not a positive integer;
  * the arms: single_stage_feature_based and full_set_feature_based declare [single, "null"] only (no multi) and set null_permutations 1000 in null
    mode, nothing in single mode;
  * the post-run rules: rows carrying q_featnorm give featnorm/none/0.05 and /0.25 (+ unfiltered); the judge set is the one
    hypothesis.
"""
import json
import os
import sys
import tempfile
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.pop("AD_DIFF_CACHE_ROOT", None)
os.environ.pop("AD_DIFF_CACHE_BACKEND", None)
_TMP = tempfile.mkdtemp(prefix="feature_null_test_")
os.environ["AD_DIFF_CACHE_DELTA"] = os.path.join(_TMP, "delta")   # before the first cache open

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402

import serve.utils_vlm as UV  # noqa: E402
import components.proposer as P  # noqa: E402
from components import difference_modes as DM  # noqa: E402
from components import null_statistics as NS  # noqa: E402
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


# ---- 1. the test itself ---------------------------------------------------------------------------------------------------------
T = NS.mean_difference_norm_test
rng = np.random.default_rng(0)
x = rng.normal(size=(60, 16)).astype(np.float32)
r1, r2 = T(x, 25, 200, seed=5), T(x, 25, 200, seed=5)
direct = float(np.linalg.norm(x[:25].astype(np.float64).mean(0) - x[25:].astype(np.float64).mean(0)))
check("observed = ||mean(A) - mean(B)|| (float64 reference, rel. 1e-5); deterministic in the seed",
      abs(r1["observed_norm"] - direct) <= 1e-5 * direct and r1 == r2 and r1["n_a"] == 25 and r1["n_b"] == 35)
check("p = (1 + #{perm >= obs}) / (1 + n_perm): a multiple of 1/201 in (0, 1]",
      0 < r1["p_value"] <= 1 and abs(r1["p_value"] * 201 - round(r1["p_value"] * 201)) < 1e-9)
y = x.copy()
y[:25] += 3.0
check("a clear difference gets the smallest p, 1 / (1 + n_perm)", T(y, 25, 200, seed=5)["p_value"] == 1 / 201)
off = x.astype(np.float64) + 1e6
r3 = T(off.astype(np.float32), 25, 200, seed=5)
r4 = T(x + np.float32(1e4), 25, 200, seed=5)
check("a large common offset changes neither the norm nor p (rows centred in float64 first: no cancellation)",
      abs(r4["observed_norm"] - r1["observed_norm"]) <= 1e-3 * r1["observed_norm"] and r4["p_value"] == r1["p_value"]
      and r3["p_value"] > 0)
fp = []
for k in range(300):
    z = rng.normal(size=(40, 8)).astype(np.float32)
    fp.append(T(z, 20, 99, seed=k)["p_value"] <= 0.05)
check(f"true nulls: {100 * np.mean(fp):.1f} % at p <= 0.05 (expected ~5 %; accepted 1.5-9.5 % over 300 configs)",
      0.015 <= np.mean(fp) <= 0.095)
check("refused: one group empty, n_perm < 1, a 1-d input",
      raises(lambda: T(x, 0, 10, 1), "both groups") and raises(lambda: T(x, 60, 10, 1), "both groups")
      and raises(lambda: T(x, 10, 0, 1), "n_perm") and raises(lambda: T(x[0], 1, 10, 1), "shape"))

# ---- 2. the proposers on fakes ----------------------------------------------------------------------------------------------------
UV.get_server_version = lambda *a, **k: "0.28.0-test"
UV.get_server_fingerprint = lambda *a, **k: "fp-test"
T_TOK, H = 64, 5120


def feat_of(path):
    path = fast_realpath(path)
    g = torch.Generator().manual_seed(int.from_bytes(path.encode()[-8:], "little") % (2 ** 31))
    return torch.randn(T_TOK, H, generator=g) * 3 + 1


class FakeExtractor:
    def __init__(self):
        self.features_calls, self.sum_calls, self.tm_calls = [], [], []

    def features(self, paths):
        self.features_calls.append(list(paths))
        return torch.stack([feat_of(p) for p in paths]).float()

    def feature_sum(self, paths, token_means=None):
        self.sum_calls.append(list(paths))
        f = torch.stack([feat_of(p) for p in paths]).float()
        if token_means is not None:
            for i in range(0, len(paths), 7):                    # batches, as the real extractor appends them
                token_means.append(f[i:i + 7].mean(dim=1).numpy().astype(np.float32))
        return f.double().sum(0), len(paths)

    def token_means(self, paths):
        self.tm_calls.append(list(paths))
        return torch.stack([feat_of(p) for p in paths]).float().mean(dim=1).numpy().astype(np.float32)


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
                return types.SimpleNamespace(choices=[_Choice("parked cars", "stop")])

        self.chat = types.SimpleNamespace(completions=_Completions())


CLIENT = FakeClient()
UV.get_openai_client = lambda *a, **k: CLIENT
IMGS = []
for i in range(50):
    p = os.path.join(_TMP, f"img{i:02d}.jpg")
    Image.new("RGB", (40 + i, 30 + i), (i, 2 * i, 3 * i)).save(p, format="JPEG")
    IMGS.append(p)
A = [{"path": p} for p in IMGS[:22]]
B = [{"path": p} for p in IMGS[22:48]]
NULL_DS = {"difference_mode": "null"}
SAMPLED = {"method": "VLMQwenFeatureEmbedsProposer", "model": "Qwen/Qwen3.8-27B", "num_rounds": 1, "num_samples": 20,
           "sampling_method": "random", "num_hypotheses": 1, "greedy": True, "renormalize": "to_group_means",
           "prompt": "FEATURE_PROMPT", "context_mode": "no_context", "feature_preprocessing": {"size": 256, "resize": "center_crop"},
           "vision_device": "cpu", "vision_dtype": "bfloat16", "max_tokens": 128, "vlm_hostname": "localhost"}
FULLSET = {k: v for k, v in SAMPLED.items() if k not in ("num_rounds", "num_samples", "sampling_method")} | {
    "method": "VLMQwenFeatureFullSetProposer"}


def make(cls, base, **over):
    p = cls({**base, **over}, np.random.default_rng(7))
    fe = FakeExtractor()
    p._extractor = fe
    return p, fe


def tm_norm(paths1, paths2):
    a = torch.stack([feat_of(p).mean(0) for p in paths1]).double().mean(0)
    b = torch.stack([feat_of(p).mean(0) for p in paths2]).double().mean(0)
    return float((a - b).norm())


# sampled (the 100-image arm's class; 20 + 20 here)
pr, fe = make(P.VLMQwenFeatureEmbedsProposer, SAMPLED, downstream=NULL_DS, null_permutations=200)
hyps, logs, _ = pr.propose(A, B)
lg = logs[0]
tst = json.loads(lg["null_test"])
p1 = sorted(fast_realpath(s["path"]) for s in A)    # the round samples 20 of 22 / 26: read them from the extractor call
used = fe.features_calls[0]
check("sampled, decode MISS: one dict hypothesis carrying p_featnorm = q_featnorm = the test's p; token averages from the "
      "difference computation (no second tower pass)",
      len(hyps) == 1 and isinstance(hyps[0], dict) and hyps[0]["hypothesis"] == "parked cars"
      and hyps[0]["p_featnorm"] == hyps[0]["q_featnorm"] == tst["p_value"] and tst["token_means_from"] == "difference"
      and len(fe.features_calls) == 1 and fe.tm_calls == [] and tst["n_permutations"] == 200)
check("...the statistic is over exactly the sampled 20 + 20 images the decode used",
      tst["n_a"] == 20 and tst["n_b"] == 20 and len(used) == 40
      and abs(tst["observed_norm"] - tm_norm(used[:20], used[20:])) <= 1e-4 * tst["observed_norm"])
pr2, fe2 = make(P.VLMQwenFeatureEmbedsProposer, SAMPLED, downstream=NULL_DS, null_permutations=200)
n_calls = len(CLIENT.calls)
hyps2, logs2, _ = pr2.propose(A, B)
tst2 = json.loads(logs2[0]["null_test"])
check("sampled, decode HIT: no request, no grid; the token averages streamed through the tower; the same p and norm",
      len(CLIENT.calls) == n_calls and fe2.features_calls == [] and len(fe2.tm_calls) == 1 and tst2["token_means_from"] == "tower"
      and tst2["p_value"] == tst["p_value"] and abs(tst2["observed_norm"] - tst["observed_norm"]) <= 1e-6 * tst["observed_norm"])
pr3, _ = make(P.VLMQwenFeatureEmbedsProposer, SAMPLED, downstream=NULL_DS)
h3, l3, _ = pr3.propose(A, B)
check("without the key (null mode too): string answers, no null_test record", h3 == ["parked cars"] and "null_test" not in l3[0])

# full set
pf, ff = make(P.VLMQwenFeatureFullSetProposer, FULLSET, downstream=NULL_DS, null_permutations=200)
hf, lf, imgs = pf.propose(A, B)
tf = json.loads(lf[0]["null_test"])
pa = sorted(fast_realpath(s["path"]) for s in A)
pb = sorted(fast_realpath(s["path"]) for s in B)
check("full set, decode MISS: every image (22 + 26), token averages from the streamed sums (feature_sum), never features()",
      tf["n_a"] == 22 and tf["n_b"] == 26 and tf["token_means_from"] == "difference" and ff.features_calls == []
      and ff.tm_calls == [] and len(ff.sum_calls) == 2 and abs(tf["observed_norm"] - tm_norm(pa, pb)) <= 1e-4 * tf["observed_norm"]
      and hf[0]["q_featnorm"] == tf["p_value"])
pf2, ff2 = make(P.VLMQwenFeatureFullSetProposer, FULLSET, downstream=NULL_DS, null_permutations=200)
hf2, lf2, _ = pf2.propose(A, B)
tf2 = json.loads(lf2[0]["null_test"])
check("full set, decode HIT: token averages through the tower, the same p",
      ff2.sum_calls == [] and len(ff2.tm_calls) == 1 and tf2["token_means_from"] == "tower" and tf2["p_value"] == tf["p_value"])
check("refused: null_permutations outside null mode, 0, a bool",
      raises(lambda: make(P.VLMQwenFeatureFullSetProposer, FULLSET, null_permutations=200), "null-mode key")
      and raises(lambda: make(P.VLMQwenFeatureFullSetProposer, FULLSET, downstream=NULL_DS, null_permutations=0), "positive integer")
      and raises(lambda: make(P.VLMQwenFeatureEmbedsProposer, SAMPLED, downstream=NULL_DS, null_permutations=True), "positive integer"))

# ---- 3. the arms ------------------------------------------------------------------------------------------------------------------
ok = True
for stem in ("single_stage_feature_based", "full_set_feature_based"):
    arm = yaml.safe_load(open(os.path.join(REPO, "configs", "arms", stem + ".yaml")))
    ok &= arm["difference_modes"] == ["single", "null"] and "ranker_modes" not in arm
    nulldata = {"group1": "A", "group2": "A", "group1_dir": "a", "null_difference": True, "null_construction": "split_target"}
    ok &= DM.resolve_difference_mode(dict(arm, data=nulldata, difference_mode="null")) == "null"
    multidata = {"group1": "A", "group2": "B", "group1_dirs": ["a", "b"], "group1_parts": ["x", "y"]}
    ok &= raises(lambda: DM.resolve_difference_mode(dict(arm, data=multidata, difference_mode="multi")), "declares")
    ok &= DM.proposer_mode_overrides(dict(arm, difference_mode="null"), "null") == {"null_permutations": 1000}
    ok &= DM.proposer_mode_overrides(dict(arm, difference_mode="single"), "single") == {}
check("single_stage_feature_based and full_set_feature_based: [single, \"null\"] only (multi refused), null_permutations 1000 in null mode, nothing in single", ok)

# ---- 4. the post-run rules ----------------------------------------------------------------------------------------------------------
rows_sig = [{"hypothesis": "x", "p_featnorm": 0.03, "q_featnorm": 0.03}]
rows_mid = [{"hypothesis": "x", "p_featnorm": 0.1, "q_featnorm": 0.1}]
rows_no = [{"hypothesis": "x", "p_featnorm": 0.6, "q_featnorm": 0.6}]
rl = NS.rule_lists(rows_sig), NS.rule_lists(rows_mid), NS.rule_lists(rows_no)
check("rules over q_featnorm: featnorm/none/0.05 and /0.25 + unfiltered; p 0.03 -> both keep it, 0.1 -> only 0.25, 0.6 -> neither",
      set(rl[0]) == {NS.UNFILTERED, "featnorm/none/0.05", "featnorm/none/0.25"}
      and rl[0]["featnorm/none/0.05"] == [0] and rl[0]["featnorm/none/0.25"] == [0]
      and rl[1]["featnorm/none/0.05"] == [] and rl[1]["featnorm/none/0.25"] == [0]
      and rl[2]["featnorm/none/0.05"] == [] and rl[2]["featnorm/none/0.25"] == [] and rl[2][NS.UNFILTERED] == [0]
      and NS.judge_indices(rows_no, 5) == [0])
print(f"{len(PASSED)} checks passed")
