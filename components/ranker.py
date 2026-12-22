# file modified from original Apache-2.0 licensed code from https://github.com/Understanding-Visual-Datasets/VisDiff
# see LICENSE and NOTICE files in the root directory for details

from typing import Dict, List, Optional, Tuple
import sys

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure
from concurrent.futures import Future, ThreadPoolExecutor
from scipy.stats import mannwhitneyu, ttest_ind
from sklearn.metrics import roc_auc_score
from tqdm import tqdm
from numpy import random
import math

import wandb
from serve.utils_clip import get_embeddings
from serve.utils_llm import get_llm_output
from serve.utils_vlm import get_vlm_output


def plot_distributions(similarity_A_C, similarity_B_C, hypothesis="", expect_singular=False,
                       score_desc="cosine similarity to", score_label="cosine similarity", sampled_from=None):
    """
    Plots the distributions of the per-image scores of one hypothesis for each group: histogram, KDE, boxplot.

    `score_desc` / `score_label` name what the scores ARE (titles / axes): CLIPRanker's cosine similarity, or a
    NullRanker's proposer-supplied score.
    Returns a matplotlib.figure.Figure that is NOT registered with pyplot (thread-safe, nothing to close).
    """
    # Convert arrays to 1D if they're 2D
    similarity_A_C = np.array(similarity_A_C).ravel()
    similarity_B_C = np.array(similarity_B_C).ravel()

    # Create a combined list of all scores and a list of labels to indicate group membership
    all_scores = list(similarity_A_C) + list(similarity_B_C)
    labels = ["Group A"] * len(similarity_A_C) + ["Group B"] * len(similarity_B_C)

    # Create a DataFrame for seaborn plotting (the column name is the boxplot's axis label)
    df = pd.DataFrame({"Group": labels, score_label: all_scores})
    # One value in both groups = NullRanker's fallback (one scalar per hypothesis, or the 0.0 tie): say so in
    # the titles instead of showing a spike that reads like a measured distribution.
    suffix = "  [constant score: nothing to rank]" if len(np.unique(all_scores)) == 1 else ""
    if sampled_from is not None:
        # drawn from quantile points of the full score vectors (figure_points); the metrics used them all.
        suffix += (f"  [figure: {len(similarity_A_C):,} of {int(sampled_from[0]):,} / "
                   f"{len(similarity_B_C):,} of {int(sampled_from[1]):,} points]")

    # Set up the figure with 3 subplots. matplotlib.figure.Figure, NOT plt.subplots(): the figure is rendered in
    # a background thread (Ranker.compute_metrics with defer_plots) and pyplot's global figure manager is not
    # thread-safe; a Figure built this way is also never registered with pyplot, so nothing leaks per hypothesis.
    fig = Figure(figsize=(20, 5))
    ax = fig.subplots(nrows=1, ncols=3)

    # parse_math=False on every title below: `hypothesis` is model-generated text and matplotlib
    # reads $...$ as mathtext. An unbalanced $ in a proposed hypothesis makes tight_layout() raise
    # ParseException, which would abort the run. None of these titles is ever meant to be math.

    # Histogram
    ax[0].hist(similarity_A_C, bins=30, alpha=0.5, label="Group A", density=True)
    ax[0].hist(similarity_B_C, bins=30, alpha=0.5, label="Group B", density=True)
    ax[0].set_title(f"Histogram of {score_desc}\n{hypothesis}{suffix}", parse_math=False)
    ax[0].set_xlabel(score_label)
    ax[0].set_ylabel("Density")
    ax[0].legend()

    # KDE plot
    sns.kdeplot(similarity_A_C, fill=True, ax=ax[1], label="Group A", warn_singular=not expect_singular)
    sns.kdeplot(similarity_B_C, fill=True, ax=ax[1], label="Group B", warn_singular=not expect_singular)
    ax[1].set_title(
        f"Kernel Density Estimation of {score_desc}\n{hypothesis}{suffix}",
        parse_math=False,
    )
    ax[1].set_xlabel(score_label)
    ax[1].set_ylabel("Density")

    # Boxplot
    sns.boxplot(x="Group", y=score_label, data=df, ax=ax[2])
    ax[2].set_title(f"Boxplot of {score_desc}\n{hypothesis}{suffix}", parse_math=False)

    # Adjust layout
    fig.tight_layout()
    return fig


def classify(similarity_A_C, similarity_B_C, threshold=0.3):
    """
    Given two arrays of cos sim scores, classify each item of each group as containing concept C or not.
    Return P(hyp in A) - P(hyp in B)
    """
    similarity_A_C = np.array(similarity_A_C)
    similarity_B_C = np.array(similarity_B_C)
    # print(
    #     f"avg(cos sim A, cos sim B) = {[np.mean(similarity_A_C), np.mean(similarity_B_C)]} \t Max(cos sim A, cos sim B) = {[np.max(similarity_A_C), np.max(similarity_B_C)]}"
    # )
    percent_correct_a = sum(similarity_A_C > threshold) / len(similarity_A_C)
    percent_correct_b = sum(similarity_B_C > threshold) / len(similarity_B_C)
    # print(f"Percent correct A, B {[percent_correct_a, percent_correct_b]}")
    return percent_correct_a - percent_correct_b


def compute_auroc(similarity_A_C, similarity_B_C):
    similarity_A_C = np.array(similarity_A_C)
    similarity_B_C = np.array(similarity_B_C)

    # Create labels based on the sizes of the input arrays
    labels_A = [1] * similarity_A_C.shape[0]
    labels_B = [0] * similarity_B_C.shape[0]

    # Concatenate scores and labels using numpy's concatenate
    all_scores = np.concatenate([similarity_A_C, similarity_B_C], axis=0).ravel()
    all_labels = labels_A + labels_B

    # Compute AUROC
    auroc = roc_auc_score(all_labels, all_scores)
    return auroc


def t_test(d_A, d_B):
    """Welch's two-sample t-test (unequal variances, two-sided) of group A's per-image scores against group B's ->
    (t statistic, p-value); t > 0 when A's mean is higher."""
    t_stat, p_value = ttest_ind(np.asarray(d_A), np.asarray(d_B), equal_var=False)
    return float(t_stat), float(p_value)


def welch_p_greater(d_A, d_B) -> float:
    """The ONE-sided Welch p for "A's scores are higher than B's" -- the task's own alternative (a
    hypothesis is meant to be more true of A). NaN when the test is undefined (e.g. both groups constant)."""
    return float(ttest_ind(np.asarray(d_A), np.asarray(d_B), equal_var=False, alternative="greater").pvalue)


def mann_whitney_p_greater(d_A, d_B) -> float:
    """The ONE-sided Mann-Whitney U p for "A's scores
    are stochastically higher than B's" -- the test of AUROC = 0.5 against AUROC > 0.5 (U = AUROC * n_A * n_B). scipy's "auto"
    method: the exact distribution for tiny tie-free samples, else the normal approximation with tie and continuity correction,
    which at the benchmark's set sizes (>= 28 images per group) gives the permutation test's p. NaN when undefined (an empty
    group, or every score equal)."""
    a, b = np.asarray(d_A, dtype=float), np.asarray(d_B, dtype=float)
    if a.size == 0 or b.size == 0:
        return float("nan")
    try:
        return float(mannwhitneyu(a, b, alternative="greater", method="auto").pvalue)
    except ValueError:
        return float("nan")


def add_q_values(rows: List[dict], p_key: str = "p_value_greater", q_key: str = "q_value_greater") -> List[dict]:
    """Benjamini-Hochberg q-values over the rows of ONE config (one rerank call: that config's hypotheses), in place.
    Only finite p-values enter BH (m = their count); a row with a NaN p gets a NaN q -- the helper's running minimum would
    otherwise turn one NaN into NaN for every row. components.selection.benjamini_hochberg, the one the selection layer uses."""
    from components.selection import benjamini_hochberg
    p = np.array([r[p_key] for r in rows], dtype=float)
    finite = np.flatnonzero(np.isfinite(p))
    q = np.full(p.size, np.nan)
    if finite.size:
        q[finite] = benjamini_hochberg(p[finite])[1]
    for r, v in zip(rows, q):
        r[q_key] = float(v)
    return rows


def add_null_q_values(rows: List[dict]) -> List[dict]:
    """Every q-value column of null_statistics.CLIP_Q_COLUMNS (per test -- Welch on the mean, Mann-Whitney -- and
    correction -- BH, Storey, Storey+1) over the rows of ONE config, in place (NaN p -> NaN q, as add_q_values).
    q_value_greater is the BH column over the Welch p."""
    from components import null_statistics as NS
    for test, p_key in NS.CLIP_TESTS.items():
        p = [r[p_key] for r in rows]
        for corr in NS.CORRECTIONS:
            for r, v in zip(rows, NS.q_values(p, corr)):
                r[NS.CLIP_Q_COLUMNS[(test, corr)]] = float(v)
    return rows


# The CLIP rankers' multi-difference order (diversity re-ranking). h_0 is the plain top-AUROC hypothesis; every later pick
# maximises (AUROC - 0.5) * prod_j (1 - cos(h_j, h_c)) over the hypotheses h_j already picked, cos = the SigLIP2 TEXT-text cosine
# of the ranker's own text embeddings (raw cosine; SigLIP2's sigmoid probability saturates at p > 0.99 for every hypothesis
# pair). It is set only in an arm's ranker_modes.multi block (components/difference_modes.py) and refused in any other mode
# (main.rank).
MULTI_REDUNDANCY_KEY = "multi_redundancy"
MULTI_REDUNDANCY_METHODS = ("text_cosine",)

# A retired key: an in-run "no difference" cut of the CLIP ranker (an EMPTY ranked list when no one-sided BH q-value reached it).
# The decision is made after the run, for many rules at once (components/null_statistics.py, tools/null_eval.py); main.rank
# refuses the key with that pointer.
NULL_FDR_Q_KEY = "null_fdr_q"


def redundancy_greedy_order(aurocs, text_cos) -> Tuple[List[int], List[float], List[float]]:
    """The greedy multi-difference order over rows given in the plain AUROC order. Returns (order, scores, weights):
    order[r] = the row picked at position r, scores[r] = its (AUROC - 0.5) * w when picked, weights[r] = that w (1 for the
    first pick, so it is the plain top row). Ties go to the earlier row, i.e. to the plain order. A row whose text has no
    embedding (an empty hypothesis) has cosine 0 to every other row (weight factor 1)."""
    a = np.asarray(aurocs, dtype=float)
    C = np.asarray(text_cos, dtype=float)
    n = a.size
    if C.shape != (n, n):
        raise ValueError(f"redundancy_greedy_order: {n} AUROCs but a {C.shape} cosine matrix")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(C))):
        raise ValueError("redundancy_greedy_order: non-finite AUROC or cosine")
    w = np.ones(n)
    left = np.ones(n, dtype=bool)
    order, scores, weights = [], [], []
    for _ in range(n):
        s = np.where(left, (a - 0.5) * w, -np.inf)
        b = int(np.argmax(s))   # the first maximum = the earliest row
        order.append(b)
        scores.append(float(s[b]))
        weights.append(float(w[b]))
        left[b] = False
        w = w * (1.0 - C[b])
    return order, scores, weights


# ---- deferred distribution figures ---------------------------------------------------------------------------
# The per-hypothesis figure costs ~0.4 s whatever the ranker (hypotheses + 2 of them per run: the ground-truth
# names are scored too), which was essentially the whole rank stage of the NullRanker arms. With defer_plots the
# figures render in ONE worker thread -- matplotlib/seaborn must not be driven from several threads at once, and
# one thread already hides them behind the judge stage -- and the 'distribution' cell holds a Future until
# resolve_distribution_plots() is called (main.py's DeferredRankTables.flush(), after the judge).
_PLOT_EXECUTOR: Optional[ThreadPoolExecutor] = None


def _plot_executor() -> ThreadPoolExecutor:
    global _PLOT_EXECUTOR
    if _PLOT_EXECUTOR is None:
        _PLOT_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ranker-plots")
    return _PLOT_EXECUTOR


def _render_distribution(scores1, scores2, hypothesis: str, expect_singular: bool, score_desc: str, score_label: str,
                         sampled_from=None) -> wandb.Image:
    """The 'distribution' cell of a scored row: the figure, rasterised to a wandb.Image (a PNG in memory)."""
    return wandb.Image(plot_distributions(scores1, scores2, hypothesis=hypothesis, expect_singular=expect_singular,
                                          score_desc=score_desc, score_label=score_label, sampled_from=sampled_from))


RENDER_SPEC_KEY = "_render"   # a scored row's figure inputs under defer_plots="store"; stripped before the row is logged

# A distribution figure is drawn from at most FIGURE_MAX_POINTS points per group -- the sorted
# scores at evenly spaced ranks (quantile points: deterministic, minimum and maximum kept, the histogram / KDE / boxplot shape
# preserved). Every metric (AUROC, t-test, means, classify) is computed on ALL scores before this; only the figure and the stored
# render spec (rank_scores.npz) see the reduced vectors, so an uncapped config of ~80k images per group neither spends ~1 s
# per figure nor stores tens of MB of score vectors.
FIGURE_MAX_POINTS = 10_000


def figure_points(scores, cap: int = FIGURE_MAX_POINTS) -> np.ndarray:
    """The points a distribution figure is drawn from: a float copy of `scores` when there are at most `cap` of them, else the
    `cap` quantile points of the sorted scores (ranks evenly spaced from the minimum to the maximum)."""
    a = np.array(scores, dtype=float).ravel()
    if a.shape[0] <= cap:
        return a
    return np.sort(a)[np.linspace(0, a.shape[0] - 1, cap).round().astype(int)]


def render_distribution_image(spec: dict) -> wandb.Image:
    """The figure of a stored render spec (what the driver's render stage draws; same function as the thread mode)."""
    return _render_distribution(np.asarray(spec["scores1"], dtype=float), np.asarray(spec["scores2"], dtype=float), spec["hypothesis"],
                                bool(spec["expect_singular"]), spec["score_desc"], spec["score_label"], spec.get("sampled_from"))


def resolve_distribution_plots(rows: List[dict]) -> List[dict]:
    """Replace deferred 'distribution' figures (Futures) by their wandb.Image, in place. Re-raises the worker's
    exception (fail fast: a run whose figures failed is not logged as complete). No-op on synchronously
    rendered rows, so callers need not know which mode produced them."""
    for row in rows:
        d = row.get("distribution")
        if isinstance(d, Future):
            row["distribution"] = d.result()
    return rows


RANKER_MAX_WORKERS_KEY = "max_workers"   # CLIP lookups/requests in flight per config; default 8, 1 = serial
RANKER_MAX_WORKERS_DEFAULT = 8


class Ranker:
    def __init__(self, args: Dict, rng: random.Generator, expect_singular: bool = False,
                 score_desc: str = "cosine similarity to", score_label: str = "cosine similarity"):
        self.args = args
        self.rng = rng
        self.expect_singular = expect_singular
        # What score_hypothesis() returns, for the distribution figures' titles and axes (NullRanker's scores come from
        # the proposer, not from a cosine similarity).
        self.score_desc = score_desc
        self.score_label = score_label
        # defer_plots: render the figures in the background thread above and put a Future into the 'distribution'
        # cell; the caller resolves it with resolve_distribution_plots() when it builds the wandb tables. main.py's
        # rank() sets this; the default keeps direct callers (tests, tools) on plain wandb.Image values.
        # "store" (the sweep driver's worker): no figure is drawn here at all; the row carries the score vectors
        # under RENDER_SPEC_KEY and the driver's render workers draw the figure later from the persisted vectors.
        dp = args.get("defer_plots", False)
        self.defer_plots = dp if dp == "store" else bool(dp)

    def _hypothesis_str(self, hypothesis: str|dict) -> str:
        return hypothesis if isinstance(hypothesis, str) else hypothesis["hypothesis"]

    def _subsample_precalculated_scores(self, hypotheses: List[str]|List[dict], dataset: List[dict], indices: List[int], scores_key: str) -> List[str]|List[dict]:
        if isinstance(hypotheses[0], dict) and scores_key in hypotheses[0]:
            for h in hypotheses:
                h[scores_key] = [h[scores_key][i] for i in indices]
        return hypotheses

    def prepare(self, dataset1: List[dict], dataset2: List[dict]) -> None:
        """Optional per-rerank hook: precompute whatever depends only on the images.

        Default no-op, so NullRanker/VLMRanker are unaffected. Called by rerank_hypotheses() after
        any max_num_samples subsampling, so the datasets a ranker sees here are exactly the ones
        its score_hypothesis() will be handed.
        """
        return None

    def prepare_hypotheses(self, hypotheses: List[str]|List[dict]) -> None:
        """Optional per-rerank hook: precompute whatever depends only on the hypothesis texts (the CLIP ranker
        embeds them all at once). Default no-op. Called by rerank_hypotheses() after prepare()."""
        return None

    def score_hypothesis(self, hypothesis: str|dict, dataset: List[dict], set1: bool) -> List[float]:
        raise NotImplementedError

    def rerank_hypotheses(
        self, hypotheses: List[str]|List[dict], dataset1: List[dict], dataset2: List[dict]
    ) -> List[dict]:
        # None (YAML null) = no cap, mirroring data.max_full_dataset_samples and _cap_dataset(). A
        # missing key keeps the historical "no cap" default. Without this branch `null` would reach
        # `len(dataset) > None` and raise TypeError, which is a poor way for a config to say "off".
        max_num_samples = self.args.get("max_num_samples", math.inf)
        if max_num_samples is None:
            max_num_samples = math.inf
        if len(dataset1) > max_num_samples:
            indices = self.rng.choice(len(dataset1), max_num_samples, replace=False)
            dataset1 = [dataset1[i] for i in indices]
            hypotheses = self._subsample_precalculated_scores(hypotheses, dataset1, indices, "scores1")
        if len(dataset2) > max_num_samples:
            indices = self.rng.choice(len(dataset2), max_num_samples, replace=False)
            dataset2 = [dataset2[i] for i in indices]
            hypotheses = self._subsample_precalculated_scores(hypotheses, dataset2, indices, "scores2")

        # Once per rerank, after subsampling, so a ranker can precompute anything that depends only
        # on the images and not on the hypothesis. score_hypothesis() is called once per hypothesis
        # per group -- around 60 times for a two-stage arm -- so anything per-image done inside it is
        # paid 60x. That was free at max_num_samples: 1000 and is not once the cap is lifted.
        self.prepare(dataset1, dataset2)
        self.prepare_hypotheses(hypotheses)

        scored_hypotheses = []
        for hypothesis in tqdm(hypotheses):
            scores1 = self.score_hypothesis(hypothesis, dataset1, set1=True)
            scores2 = self.score_hypothesis(hypothesis, dataset2, set1=False)

            metrics = self.compute_metrics(scores1, scores2, self._hypothesis_str(hypothesis))
            if isinstance(hypothesis, dict):
                # Carry proposer-supplied metadata (e.g. a baseline's p-values) into the scored row so it reaches wandb's "scored hypotheses" table. Metric
                # keys computed here win; per-image score vectors and the NullRanker-interpreted "score"
                # are deliberately not copied (they are inputs to the ranking, not row metadata).
                passthrough = {k: v for k, v in hypothesis.items()
                               if k not in ("hypothesis", "scores1", "scores2", "score") and k not in metrics}
                metrics = {**passthrough, **metrics}
            scored_hypotheses.append(metrics)
        add_null_q_values(scored_hypotheses)   # BH and Storey q over this config's one-sided p-values (logged only)
        if self.args.get("sort_key", None):
            scored_hypotheses = sorted(
                scored_hypotheses, key=lambda x: x[self.args["sort_key"]], reverse=self.args["sort_descending"]
            )
        return scored_hypotheses

    def compute_metrics(
        self, scores1: List[float], scores2: List[float], hypothesis: str
    ) -> dict:
        metrics = {}
        metrics["hypothesis"] = hypothesis
        metrics["score1"] = np.mean(scores1)
        metrics["score2"] = np.mean(scores2)
        metrics["diff"] = metrics["score1"] - metrics["score2"]
        metrics["t_stat"], metrics["p_value"] = t_test(scores1, scores2)
        metrics["p_value_greater"] = welch_p_greater(scores1, scores2)   # one-sided, A > B; q_value_greater per config
        metrics["p_value_mw_greater"] = mann_whitney_p_greater(scores1, scores2)   # one-sided Mann-Whitney (the AUROC's test)
        metrics["auroc"] = compute_auroc(scores1, scores2)
        metrics["correct_delta"] = classify(
            scores1, scores2, threshold=self.args.get("classify_threshold", 0.5)
        )
        # Copies: NullRanker hands back the proposer's own score lists, and the figure may be drawn later in the
        # worker thread.
        # The figure (and the stored render spec) is drawn from at most FIGURE_MAX_POINTS quantile points per group; every
        # metric above used all of them. sampled_from = the full sizes when a group was reduced (for the titles), else None.
        f1, f2 = figure_points(scores1), figure_points(scores2)
        sampled_from = (len(scores1), len(scores2)) if (f1.shape[0] < len(scores1) or f2.shape[0] < len(scores2)) else None
        render_args = (f1, f2, hypothesis, self.expect_singular, self.score_desc, self.score_label, sampled_from)
        if self.defer_plots == "store":
            metrics["distribution"] = None
            metrics[RENDER_SPEC_KEY] = {"scores1": f1.astype(np.float32), "scores2": f2.astype(np.float32),
                                        "hypothesis": hypothesis, "expect_singular": self.expect_singular,
                                        "score_desc": self.score_desc, "score_label": self.score_label, "sampled_from": sampled_from}
        else:
            metrics["distribution"] = (_plot_executor().submit(_render_distribution, *render_args) if self.defer_plots
                                       else _render_distribution(*render_args))
        return metrics


class CLIPRanker(Ranker):
    def __init__(self, args: Dict, rng: random.Generator):
        super().__init__(args, rng=rng)
        self.clip_hostname = args.get("clip_hostname", "localhost")
        self._image_features = {}
        self._image_norms: Dict[bool, np.ndarray] = {}   # ||image_features|| per group, computed once in prepare()
        self._text_features: Dict[str, np.ndarray] = {}
        # Lookups and requests to the SigLIP2 server go out `max_workers` at a time -- the image embeddings of both
        # sets in prepare(), every hypothesis text in prepare_hypotheses(). Payloads and cache keys are per input,
        # independent of the concurrency; 1 = one request at a time.
        mw = args.get(RANKER_MAX_WORKERS_KEY, RANKER_MAX_WORKERS_DEFAULT)
        if isinstance(mw, bool) or not isinstance(mw, int) or mw < 1:
            raise ValueError(f"ranker.{RANKER_MAX_WORKERS_KEY} must be a positive int, got {mw!r}")
        self.max_workers = mw
        print(f"Initialized ranker with CLIP hostname: {self.clip_hostname} (CLIP requests in flight per call: {self.max_workers})")

    def prepare(self, dataset1: List[dict], dataset2: List[dict]) -> None:
        # The image embeddings depend only on the images, so they are computed once here instead of
        # once per hypothesis inside score_hypothesis(). Keyed by group and validated on length
        # below rather than trusted, so a direct score_hypothesis() call on some other dataset falls
        # back to embedding it rather than silently scoring against the wrong vectors.
        model = self.args["model"]
        for set1, dataset in ((True, dataset1), (False, dataset2)):
            self._image_features[set1] = get_embeddings(
                [item["path"] for item in dataset], model, "image", self.clip_hostname, max_workers=self.max_workers
            )
            # The image norms once per group, not once per hypothesis call (60 passes over the matrix per two-stage config).
            # The same np.linalg.norm on the same array: bit-identical scores.
            self._image_norms[set1] = np.linalg.norm(self._image_features[set1], axis=1, keepdims=True)

    def prepare_hypotheses(self, hypotheses: List[str]|List[dict]) -> None:
        # Every hypothesis text in one call, `max_workers` in flight. Texts do not depend on the datasets.
        # Empty texts are skipped: score_hypothesis() scores them as uninformative without a request.
        texts = list(dict.fromkeys(t for t in (self._hypothesis_str(h) for h in hypotheses) if t.strip()))
        self._text_features = {}
        if texts:
            feats = get_embeddings(texts, self.args["model"], "text", self.clip_hostname, max_workers=self.max_workers)
            self._text_features = {t: feats[i:i + 1] for i, t in enumerate(texts)}

    def score_hypothesis(self, hypothesis: str|dict, dataset: List[dict], set1: bool) -> List[float]:
        model = self.args["model"]
        image_features = self._image_features.get(set1)
        image_norms = self._image_norms.get(set1)
        if image_features is None or image_features.shape[0] != len(dataset):
            image_features = get_embeddings(
                [item["path"] for item in dataset], model, "image", self.clip_hostname, max_workers=self.max_workers
            )
            image_norms = None
        if image_norms is None or image_norms.shape[0] != image_features.shape[0]:
            image_norms = np.linalg.norm(image_features, axis=1, keepdims=True)
        text = self._hypothesis_str(hypothesis)
        if not text.strip():
            # AN EMPTY HYPOTHESIS IS SCORED, NOT DROPPED (a method's non-answer is a result), and it is
            # scored as UNINFORMATIVE: a constant similarity vector gives roc_auc_score exactly 0.5, the
            # AUROC of a coin flip. It is not sent to the server: vLLM's embedding endpoint refuses ''
            # with 400 "The decoder prompt cannot be empty", which would abort the sweep.
            self._n_empty_hypotheses = getattr(self, "_n_empty_hypotheses", 0) + 1
            print(f"WARNING: CLIPRanker got an EMPTY hypothesis (#{self._n_empty_hypotheses} this "
                  f"instance); scoring it as uninformative (AUROC 0.5) rather than sending '' to "
                  f"the embedding server, which rejects it.", file=sys.stderr)
            return [0.0] * len(dataset)
        text_features = self._text_features.get(text)
        if text_features is None:   # a direct score_hypothesis() call without prepare_hypotheses(): one request
            text_features = get_embeddings([text], model, "text", self.clip_hostname)
        similarity = (image_features @ text_features.T) / (
            image_norms
            * np.linalg.norm(text_features, axis=1, keepdims=True).T
            + 1e-10
        )
        scores = similarity.squeeze(1).tolist()
        return scores

    def redundancy_rerank(self, rows: List[dict]) -> List[dict]:
        """Re-order rerank_hypotheses()'s rows (the plain AUROC order) for multi mode by redundancy_greedy_order, with the
        text-text cosines of the text embeddings prepare_hypotheses() fetched for these rows (no new request). Call it before
        the next rerank_hypotheses() (the ground-truth call replaces the text embeddings). Each row gains plain_rank,
        multi_score and multi_weight; every other field (auroc, p-values, render spec) is the row's own."""
        method = self.args.get(MULTI_REDUNDANCY_KEY)
        if method not in MULTI_REDUNDANCY_METHODS:
            raise ValueError(f"ranker.{MULTI_REDUNDANCY_KEY} must be one of {MULTI_REDUNDANCY_METHODS}, got {method!r}")
        if self.args.get("sort_key") != "auroc" or not self.args.get("sort_descending"):
            raise ValueError(f"ranker.{MULTI_REDUNDANCY_KEY} re-orders an AUROC ranking: it needs sort_key auroc, sort_descending "
                             f"true (got {self.args.get('sort_key')!r}, {self.args.get('sort_descending')!r})")
        aurocs = [float(r["auroc"]) for r in rows]
        if any(x < y for x, y in zip(aurocs, aurocs[1:])):
            raise ValueError("redundancy_rerank: the rows are not in descending AUROC order (pass rerank_hypotheses()'s output)")
        feats = []
        for r in rows:
            text = r["hypothesis"]
            if not text.strip():
                feats.append(None)
                continue
            f = self._text_features.get(text)
            if f is None:
                raise ValueError(f"redundancy_rerank: no text embedding for {text!r} -- the rows do not come from this ranker's "
                                 "last rerank_hypotheses() call")
            f = np.asarray(f, dtype=float).ravel()
            feats.append(f / np.linalg.norm(f))
        n = len(rows)
        C = np.zeros((n, n))
        idx = [i for i, f in enumerate(feats) if f is not None]
        if idx:
            E = np.stack([feats[i] for i in idx])
            C[np.ix_(idx, idx)] = E @ E.T
        order, scores, weights = redundancy_greedy_order(aurocs, C)
        out = []
        for b, sc, w in zip(order, scores, weights):
            out.append({**rows[b], "plain_rank": b, "multi_score": sc, "multi_weight": w})
        kept = len(set(order[:5]) & set(range(min(5, n))))
        print(f"[ranker] multi mode ({MULTI_REDUNDANCY_KEY}={method}): {n} hypotheses re-ordered; {kept} of the plain top 5 "
              "stay in the top 5", flush=True)
        return out


def _ranker_max_workers(args: Dict) -> int:
    mw = args.get(RANKER_MAX_WORKERS_KEY, RANKER_MAX_WORKERS_DEFAULT)
    if isinstance(mw, bool) or not isinstance(mw, int) or mw < 1:
        raise ValueError(f"ranker.{RANKER_MAX_WORKERS_KEY} must be a positive int, got {mw!r}")
    return mw


def _yes_no_scores(outputs: List[str], hypothesis: str, ranker: str) -> List[float]:
    """VisDiff's reading of a yes/no answer: 1 if it contains "yes", else 0 if it contains "no"; any other answer is left
    out, so a group's score list can be shorter than the group. A group without a single yes/no answer is an error."""
    scores = []
    for output in outputs:
        text = (output or "").lower()
        if "yes" in text:
            scores.append(1)
        elif "no" in text:
            scores.append(0)
    n_invalid = len(outputs) - len(scores)
    if outputs and not scores:
        raise ValueError(f"{ranker}: none of the {len(outputs)} answers for {hypothesis[:80]!r} is a yes or a no")
    print(f"{ranker}: {n_invalid}/{len(outputs)} answers neither yes nor no for {hypothesis[:60]!r}")
    return scores


class VLMRanker(Ranker):
    """VisDiff's VLM ranker (not used in the paper): asks the VLM of each image whether it contains the hypothesis and
    scores the answer 1 (yes) or 0 (no), see _yes_no_scores. `ranker.model` is the VLM (e.g. Qwen/Qwen3.8-27B), served
    at the run's VLM endpoint (--vlm-hostname); `ranker.max_workers` requests are in flight at once (default 8)."""
    def __init__(self, args: Dict, rng: random.Generator):
        super().__init__(args, rng=rng, score_desc="VLM verification score for", score_label="VLM verification score")
        self.vlm_hostname = args.get("vlm_hostname", "localhost")
        self.max_workers = _ranker_max_workers(args)
        print(f"Initialized ranker with VLM hostname: {self.vlm_hostname}")

    def score_hypothesis(self, hypothesis: str|dict, dataset: List[dict], set1: bool) -> List[float]:
        hypothesis = self._hypothesis_str(hypothesis)
        prompt = f"Does this image contain {hypothesis.replace('and ', '')}?"
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            outputs = list(tqdm(executor.map(
                lambda item: get_vlm_output(item["path"], prompt, self.args["model"], self.vlm_hostname), dataset),
                total=len(dataset)))
        return _yes_no_scores(outputs, hypothesis, "VLMRanker")

def _llm_ranker_prompt(caption: str, hypothesis: str) -> str:
    """VisDiff's few-shot yes/no prompt of the caption-based ranker."""
    return f"""Given a caption and a concept, respond with yes or no.
Here are 5 examples for the concept "spider and a flower":
INPUT: a spider sitting on top of a purple flower
OUTPUT: yes
INPUT: a yellow and black spider with a web in the background
OUTPUT: no
INPUT: a arachnid with a white flower
OUTPUT: yes
INPUT: a spider is walking on the ground in the grass
OUTPUT: no
INPUT: two yellow and black spiders
OUTPUT: no

Here are 6 examples for the concept "an ipod in the forest":
INPUT: a smartphone in the forest
OUTPUT: yes
INPUT: a white apple ipad sitting on top of a wooden table
OUTPUT: no
INPUT: an ipod near some trees
OUTPUT: yes
INPUT: a smartphone with apps
OUTPUT: no
INPUT: a pink mp3 player sitting on top of a book
OUTPUT: no
INPUT: an ipod sitting on a white surface
OUTPUT: no

Given the caption "{caption}" and the concept "{hypothesis}", respond with either the word yes or no ONLY.
OUTPUT:"""


class LLMRanker(Ranker):
    """VisDiff's caption-based ranker (not used in the paper): captions every image once per rerank and asks the LLM of
    each caption whether it shows the hypothesis, scored 1 (yes) or 0 (no), see _yes_no_scores.

    `ranker.captioner` is a captioner block like an arm's top-level `captioner` (`model`, `prompt` = a prompt name of
    components/prompts.py, optional `max_tokens`): the captions come from components.proposer.caption_dataset, so they
    and their cache entries are those of the caption-based proposers with the same block, the run's context_mode
    included. `ranker.model` is the LLM, served at the approach's LLM endpoint (--proposer-llm-hostname); the captioner
    runs at the VLM endpoint (--vlm-hostname). `ranker.max_workers` LLM requests are in flight at once (default 8)."""
    def __init__(self, args: Dict, rng: random.Generator):
        super().__init__(args, rng=rng, score_desc="LLM verification score for", score_label="LLM verification score")
        captioner = args.get("captioner")
        if not isinstance(captioner, dict) or not captioner.get("model") or not captioner.get("prompt"):
            raise ValueError("LLMRanker needs ranker.captioner with `model` and `prompt` (the VLM and the prompt name that "
                             f"caption the images, e.g. a copy of the arm's captioner block), got {captioner!r}")
        self.vlm_hostname = args.get("vlm_hostname", "localhost")
        self.llm_hostname = args.get("proposer_llm_hostname", "localhost")
        self.max_workers = _ranker_max_workers(args)
        self._captions: Dict[bool, List[str]] = {}
        print(f"Initialized ranker with LLM hostname: {self.llm_hostname} and VLM hostname: {self.vlm_hostname}")

    def _caption(self, dataset: List[dict]) -> List[str]:
        from components.proposer import caption_dataset   # lazy: components.proposer is the heavier import
        items = caption_dataset([dict(item) for item in dataset], self.args["captioner"],
                                self.args.get("context_mode", "no_context"), self.vlm_hostname,
                                self.args.get("context_mode_is_benchmark_patch", True))
        return [(item["caption"] or "").replace("\n", " ").strip() for item in items]

    def prepare(self, dataset1: List[dict], dataset2: List[dict]) -> None:
        # The captions depend only on the images: once per group here, not once per hypothesis in score_hypothesis().
        self._captions = {True: self._caption(dataset1), False: self._caption(dataset2)}

    def score_hypothesis(self, hypothesis: str|dict, dataset: List[dict], set1: bool) -> List[float]:
        captions = self._captions.get(set1)
        if captions is None or len(captions) != len(dataset):   # a direct call without prepare(), or another dataset
            captions = self._caption(dataset)
        hypothesis = self._hypothesis_str(hypothesis)
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            outputs = list(tqdm(executor.map(
                lambda caption: get_llm_output(_llm_ranker_prompt(caption, hypothesis), self.args["model"],
                                               vllm_hostname=self.llm_hostname)[0], captions),
                total=len(captions)))
        return _yes_no_scores(outputs, hypothesis, "LLMRanker")

class NullRanker(Ranker):
    """
    NullRanker does not actually rank hypotheses, it reuses scores precalculated by the proposer if they exist, and if no precalculated scores exist, it returns dummy scores that will lead to a tie between all hypotheses.

    Use NullRanker if hypotheses are already ranked by the proposer, or should be ranked based on scores precalculated by the proposer.
    """
    def __init__(self, args: Dict, rng: random.Generator):
        super().__init__(args, rng=rng, expect_singular=True,
                         score_desc="proposer-supplied score for", score_label="proposer score")

    def score_hypothesis(self, hypothesis: str|dict, dataset: List[dict], set1: bool) -> List[float]:
        # if the hypothesis already has precalculated scores, use those (this is useful for proposers that calculate scores on the subsample and want to reuse those scores for reranking on the full sample)
        # Note the plural "scores1"/"scores2" keys (per-image score lists) are deliberately distinct from
        # the singular "score1"/"score2" keys compute_metrics() writes into its *output* dict (scalar means):
        # rerank_hypotheses()'s max_num_samples subsampling rewrites only "scores1"/"scores2", so the lists
        # stay aligned with the subsampled datasets (checked by the length assert below).
        try:
            # one score per item in the dataset, use for distributional metrics to rank hypotheses
            if set1:
                scores = hypothesis["scores1"]
                assert len(scores) == len(dataset), f"Length of scores1 {len(scores)} does not match length of dataset {len(dataset)}"
            else:
                scores = hypothesis["scores2"]
                assert len(scores) == len(dataset), f"Length of scores2 {len(scores)} does not match length of dataset {len(dataset)}"
        except (KeyError, TypeError):
            try:
                # one score for the whole dataset: proposer already defined final score for the hypothesis
                score = hypothesis["score"]
            except (KeyError, TypeError):
                # no precalculated scores, return dummy scores that will lead to a tie between all hypotheses
                score = 0.0
            scores = [score] * len(dataset)
        return scores
