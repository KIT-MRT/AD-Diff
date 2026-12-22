"""The CLIP ranker on large uncapped sets: image norms once per prepare() with bit-identical scores and metrics, figures from
at most FIGURE_MAX_POINTS quantile points with every metric on all points, the render spec bounded; the Welch and BH
statistics of every scored row.

Run: python tests/test_ranker_uncapped.py   (CPU only, no server: fake embeddings)
"""
import os
import sys
import time

os.environ.setdefault("WANDB_MODE", "offline")
os.environ.setdefault("WANDB_SILENT", "true")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.pop("AD_DIFF_CACHE_ROOT", None)
os.environ.pop("AD_DIFF_CACHE_BACKEND", None)

import numpy as np  # noqa: E402

import components.ranker as R  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


rng = np.random.default_rng(1)
n1, n2, d, H = 30_000, 25_000, 64, 12
F1 = rng.normal(size=(n1, d)).astype(np.float32).astype(np.float64)
F2 = rng.normal(size=(n2, d)).astype(np.float32).astype(np.float64)
T = rng.normal(size=(H, d)).astype(np.float32).astype(np.float64)
texts = [f"h{i}" for i in range(H)]
ds1 = [{"path": f"a{i}"} for i in range(n1)]
ds2 = [{"path": f"b{i}"} for i in range(n2)]
emb_calls = []


def fake_get_embeddings(inputs, model, modality, hostname, max_workers=1):
    emb_calls.append((modality, len(inputs)))
    if modality == "image":
        return np.stack([F1[int(p[1:])] if p[0] == "a" else F2[int(p[1:])] for p in inputs])
    return np.stack([T[int(t[1:])] for t in inputs])


R.get_embeddings = fake_get_embeddings
ARGS = {"method": "CLIPRanker", "model": "m", "max_num_samples": None, "classify_threshold": 0.3, "sort_key": "auroc",
        "sort_descending": True, "defer_plots": "store"}


def ref_scores(F, t):
    """The reference formula, norms recomputed per call."""
    return ((F @ t.T) / (np.linalg.norm(F, axis=1, keepdims=True) * np.linalg.norm(t, axis=1, keepdims=True).T + 1e-10)).squeeze(1).tolist()


# ---- 1. norms once per prepare(); scores bit-identical to the per-call formula --------------------------------------------
ranker = R.CLIPRanker(dict(ARGS), np.random.default_rng(0))
norm_shapes = []
_orig_norm = np.linalg.norm
np.linalg.norm = lambda *a, **k: (norm_shapes.append(np.shape(a[0])), _orig_norm(*a, **k))[1]
t0 = time.perf_counter()
rows = ranker.rerank_hypotheses(list(texts), ds1, ds2)
t_new = time.perf_counter() - t0
np.linalg.norm = _orig_norm
image_norms = [s for s in norm_shapes if s in ((n1, d), (n2, d))]
check("norms: each image matrix is normed exactly once (in prepare), not once per hypothesis call", len(image_norms) == 2)
check("one embedding call per group and one for all texts", emb_calls == [("image", n1), ("image", n2), ("text", H)])
sc = ranker.score_hypothesis("h3", ds1, set1=True)
check("score_hypothesis: bit-identical to the per-call formula (same norm array, same expression)", sc == ref_scores(F1, T[3:4]))
by = {r["hypothesis"]: r for r in rows}
ok = True
for i, t in enumerate(texts):
    s1, s2 = ref_scores(F1, T[i:i + 1]), ref_scores(F2, T[i:i + 1])
    m = by[t]
    tt = R.t_test(s1, s2)
    ok &= (m["auroc"] == R.compute_auroc(s1, s2) and m["score1"] == np.mean(s1) and m["score2"] == np.mean(s2)
           and m["diff"] == np.mean(s1) - np.mean(s2) and (m["t_stat"], m["p_value"]) == tt
           and m["correct_delta"] == R.classify(s1, s2, threshold=0.3))
check("every metric of every hypothesis equals the reference computed on ALL points (AUROC, means, diff, t-test, classify)", ok)
from scipy.stats import ttest_ind as _welch
ok = True
for i, t in enumerate(texts):
    s1, s2 = ref_scores(F1, T[i:i + 1]), ref_scores(F2, T[i:i + 1])
    tw, pw = _welch(s1, s2, equal_var=False)
    m = by[t]
    ok &= (isinstance(m["t_stat"], float) and not isinstance(m["t_stat"], bool) and m["t_stat"] == float(tw)
           and m["p_value"] == float(pw) and (m["t_stat"] > 0) == (m["diff"] > 0))
ok = True
for i, t in enumerate(texts):
    s1, s2 = ref_scores(F1, T[i:i + 1]), ref_scores(F2, T[i:i + 1])
    pg = float(_welch(s1, s2, equal_var=False, alternative="greater").pvalue)
    m = by[t]
    ok &= m["p_value_greater"] == pg and (abs(pg - m["p_value"] / 2) < 1e-12 if m["t_stat"] > 0 else abs(pg - (1 - m["p_value"] / 2)) < 1e-12)
check("p_value_greater is the one-sided Welch p (A > B): half the two-sided p when t > 0, else 1 - half", ok)
ps = np.array([r["p_value_greater"] for r in rows]); qs = np.array([r["q_value_greater"] for r in rows])
o = np.argsort(ps); mbh = len(ps)
ref_q = np.minimum.accumulate((ps[o] * mbh / np.arange(1, mbh + 1))[::-1])[::-1].clip(0, 1)
check("q_value_greater = Benjamini-Hochberg over this config's one-sided p-values (hand-computed step-up)",
      np.allclose(qs[o], ref_q, rtol=0, atol=1e-15) and all((q >= p) for p, q in zip(ps, qs)))
rows_nan = [{"p_value_greater": v} for v in (0.01, float("nan"), 0.04, 0.5)]
R.add_q_values(rows_nan)
qn = [r["q_value_greater"] for r in rows_nan]
check("a NaN p gets a NaN q and does not poison the others (BH over the 3 finite p: 0.03, 0.06, 0.5)",
      np.isnan(qn[1]) and np.allclose([qn[0], qn[2], qn[3]], [0.03, 0.06, 0.5]))
check("t_stat is Welch's t statistic (a float, the sign of score1 - score2), not the p < 0.05 boolean; p_value the two-sided Welch p", ok)
ref_order = sorted(texts, key=lambda t: -R.compute_auroc(ref_scores(F1, T[int(t[1:]):int(t[1:]) + 1]), ref_scores(F2, T[int(t[1:]):int(t[1:]) + 1])))
check("the ranking order is the reference order", [r["hypothesis"] for r in rows] == ref_order)

# ---- 2. the figure points: bounded, deterministic, min/max kept, metrics untouched ------------------------------------------
spec = by["h0"][R.RENDER_SPEC_KEY]
s1 = ref_scores(F1, T[0:1]); s2 = ref_scores(F2, T[0:1])
check("render spec: at most FIGURE_MAX_POINTS float32 points per group, sampled_from = the full sizes",
      spec["scores1"].shape == (R.FIGURE_MAX_POINTS,) and spec["scores2"].shape == (R.FIGURE_MAX_POINTS,) and spec["scores1"].dtype == np.float32
      and spec["sampled_from"] == (n1, n2))
check("render spec: the figure points keep the minimum and the maximum of the full vectors",
      spec["scores1"][0] == np.float32(min(s1)) and spec["scores1"][-1] == np.float32(max(s1)) and np.all(np.diff(spec["scores1"]) >= 0))
fp = R.figure_points(s1)
check("figure_points: deterministic (two calls equal), sorted quantile points", np.array_equal(fp, R.figure_points(s1)) and fp.shape == (R.FIGURE_MAX_POINTS,))
small = list(rng.normal(size=100))
fps = R.figure_points(small)
fps[0] = 1e9
check("figure_points: at most cap points -> a float COPY of all of them (the input is not aliased)", small[0] != 1e9 and np.array_equal(R.figure_points(small), np.asarray(small)))
ranker_small = R.CLIPRanker(dict(ARGS), np.random.default_rng(0))
rows_small = ranker_small.rerank_hypotheses(["h1"], ds1[:300], ds2[:200])
check("a small config: every point drawn, sampled_from None", rows_small[0][R.RENDER_SPEC_KEY]["sampled_from"] is None and rows_small[0][R.RENDER_SPEC_KEY]["scores1"].shape == (300,))
fig = R.plot_distributions(spec["scores1"], spec["scores2"], hypothesis="h0", sampled_from=spec["sampled_from"])
check("the figure's titles say how many points were drawn of how many", "10,000 of 30,000" in fig.axes[0].get_title() and "10,000 of 25,000" in fig.axes[2].get_title())
img = R.render_distribution_image({"scores1": spec["scores1"], "scores2": spec["scores2"], "hypothesis": "h0", "expect_singular": False,
                                   "score_desc": "cosine similarity to", "score_label": "cosine similarity"})
check("render_distribution_image: a spec without sampled_from renders", img is not None)
img2 = R.render_distribution_image(dict(spec))
check("render_distribution_image: a spec with sampled_from renders", img2 is not None)

# ---- 3. timing (printed, not asserted): the per-call norm against the cached one at this size ------------------------------
t0 = time.perf_counter()
for i in range(H):
    ref_scores(F1, T[i:i + 1]); ref_scores(F2, T[i:i + 1])
t_old_scores = time.perf_counter() - t0
print(f"timing at {n1}+{n2} x {d}: rerank (incl. metrics and figure points) {t_new:.2f} s; the {2 * H} per-call-norm score calls alone {t_old_scores:.2f} s")

print(f"{len(PASSED)} checks passed")
