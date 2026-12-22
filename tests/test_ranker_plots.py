"""Distribution figures of the ranker: right titles per ranker, rendered off the critical path.

Run: python tests/test_ranker_plots.py   (CPU only, wandb offline)

  * Every ranker labels the figures with what it scores (score_desc / score_label; NullRanker's scores come from the
    proposer, not from cosine similarities), and a constant score -- NullRanker's one-scalar-per-hypothesis or 0.0-tie
    fallback -- is flagged in the titles.
  * The figures (~0.4 s each, hypotheses + 2 per run) would be most of the rank stage of the NullRanker arms. With
    defer_plots they render in one worker thread: rerank_hypotheses() puts a
    Future into each 'distribution' cell, resolve_distribution_plots() turns them into wandb.Image, and main.rank()
    returns the two scored tables as a DeferredRankTables whose flush() main() calls after the judge.
"""
import os
import sys
import time

os.environ.setdefault("WANDB_MODE", "offline")
os.environ.setdefault("WANDB_SILENT", "true")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from concurrent.futures import Future  # noqa: E402

import numpy as np  # noqa: E402
import wandb  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import components.ranker as R  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


rng = np.random.default_rng(0)
a = rng.normal(0.1, 1, 300); b = rng.normal(0.0, 1, 300)

# ---- 1. titles and axes name what is scored --------------------------------------------------------------------
before = plt.get_fignums()
fig = R.plot_distributions(a, b, "h", expect_singular=True, score_desc="proposer-supplied score for", score_label="proposer score")
titles = [ax.get_title() for ax in fig.axes]
check("NullRanker-style figure: every title says 'proposer-supplied score for', none says cosine",
      all("proposer-supplied score for" in t for t in titles) and not any("osine" in t for t in titles))
check("...its axes are labelled with the score label",
      fig.axes[0].get_xlabel() == "proposer score" and fig.axes[1].get_xlabel() == "proposer score" and fig.axes[2].get_ylabel() == "proposer score")
check("...and the hypothesis is still in every title", all("\nh" in t for t in titles))
fig2 = R.plot_distributions(a, b, "h")
check("default figure (CLIPRanker) still says cosine similarity", all("cosine similarity to" in ax.get_title() for ax in fig2.axes))
fig3 = R.plot_distributions([0.0] * 5, [0.0] * 5, "h", expect_singular=True, score_desc="proposer-supplied score for", score_label="proposer score")
check("a constant score (NullRanker fallback) is flagged in the titles", all("[constant score" in ax.get_title() for ax in fig3.axes))
check("...and a real distribution is not", not any("[constant" in t for t in titles))
check("figures are not registered with pyplot (thread-safe, nothing to close)", plt.get_fignums() == before)

# ---- 2. per-ranker labels --------------------------------------------------------------------------------------
check("NullRanker labels its scores as proposer-supplied",
      R.NullRanker({"method": "NullRanker"}, rng).score_desc == "proposer-supplied score for")
check("CLIPRanker keeps cosine similarity", R.CLIPRanker({"method": "CLIPRanker", "model": "x"}, rng).score_desc == "cosine similarity to")
check("VLM/LLM rankers say verification score",
      "verification" in R.VLMRanker({"method": "VLMRanker"}, rng).score_desc and "verification" in R.LLMRanker({"method": "LLMRanker", "captioner": {"model": "m", "prompt": "CAPTIONING_PROMPT"}}, rng).score_desc)

# ---- 3. deferred rendering -------------------------------------------------------------------------------------
N = 400
d1 = [{"path": f"a{i}.jpg"} for i in range(N)]; d2 = [{"path": f"b{i}.jpg"} for i in range(N)]
hyps = [{"hypothesis": f"h{i}", "scores1": list(rng.normal(0.1 * i, 1, N)), "scores2": list(rng.normal(0, 1, N))} for i in range(8)]
sync = R.NullRanker({"method": "NullRanker", "classify_threshold": 0.0}, rng)
t = time.perf_counter(); rows_sync = sync.rerank_hypotheses([dict(h) for h in hyps], d1, d2); t_sync = time.perf_counter() - t
check("default (defer_plots off): 'distribution' is a wandb.Image", all(isinstance(r["distribution"], wandb.Image) for r in rows_sync))
deferred = R.NullRanker({"method": "NullRanker", "classify_threshold": 0.0, "defer_plots": True}, rng)
t = time.perf_counter(); rows = deferred.rerank_hypotheses([dict(h) for h in hyps], d1, d2); t_defer = time.perf_counter() - t
check("defer_plots: rerank_hypotheses returns Futures in the 'distribution' cells", all(isinstance(r["distribution"], Future) for r in rows))
check("...and returns well before the figures are drawn", t_defer < 0.5 * t_sync)
check("...with every other metric computed synchronously", all(isinstance(r["auroc"], float) and "p_value" in r for r in rows))
out = R.resolve_distribution_plots(rows)
check("resolve_distribution_plots turns every Future into a wandb.Image, in place, order kept",
      out is rows and all(isinstance(r["distribution"], wandb.Image) for r in rows) and [r["hypothesis"] for r in rows] == [h["hypothesis"] for h in hyps])
check("resolve is a no-op on synchronously rendered rows", R.resolve_distribution_plots(rows_sync) is rows_sync and all(isinstance(r["distribution"], wandb.Image) for r in rows_sync))
print(f"  (8 hypotheses: synchronous {t_sync:.2f} s, deferred return {t_defer:.3f} s)")

# ---- 4. fail fast: a figure that cannot be drawn raises at resolve time -----------------------------------------
orig = R.plot_distributions
def boom(*a_, **k):
    if k.get("hypothesis") == "boom":
        raise RuntimeError("cannot draw")
    return orig(*a_, **k)
R.plot_distributions = boom
try:
    rows_b = deferred.rerank_hypotheses([{"hypothesis": "ok", "score": 1.0}, {"hypothesis": "boom", "score": 0.5}], d1, d2)
    try:
        R.resolve_distribution_plots(rows_b); raised = False
    except RuntimeError as e:
        raised = "cannot draw" in str(e)
finally:
    R.plot_distributions = orig
check("a failed figure raises the worker's exception when resolved (fail fast kept)", raised)

# ---- 5. main.rank(): tables deferred, summary fields immediate, flush logs both tables --------------------------
import main as M  # noqa: E402
run = wandb.init(project="test_ranker_plots", mode="offline")
args = {"ranker": {"method": "NullRanker", "classify_threshold": 0.0, "rng": rng}, "hostnames": {}, "wandb": True, "proposer": {}}
t = time.perf_counter(); ranked, dt = M.rank(args, [dict(h) for h in hyps], d1, d2, ["group a", "group b"]); t_rank = time.perf_counter() - t
check("rank() returns the ranked hypotheses and a DeferredRankTables", ranked == [h["hypothesis"] for h in hyps] and isinstance(dt, M.DeferredRankTables) and not dt.flushed)
summ = wandb.run.summary._as_dict()   # the Summary proxy has no `in`; its dict view does
check("top_k summary fields are set immediately", summ["top_1_difference"] == "h0" and "top_5_score" in summ)
check("the scored tables are NOT logged yet", "scored hypotheses" not in summ and "scored groundtruth" not in summ)
check("rank() itself returned before drawing hypotheses + 2 figures", t_rank < 0.5 * t_sync)
dt.flush()
summ = wandb.run.summary._as_dict()
check("flush() logs both tables with image cells and marks itself done",
      dt.flushed and "scored hypotheses" in summ and "scored groundtruth" in summ
      and all(isinstance(r["distribution"], wandb.Image) for r in dt.scored_hypotheses + dt.scored_groundtruth) and len(dt.scored_groundtruth) == 2)
run.finish()

print(f"{len(PASSED)} checks passed")
