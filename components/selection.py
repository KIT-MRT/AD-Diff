"""Unified candidate selection and ranking for full-dataset baseline proposers.

Both integrated baselines reduce, at their selection stage, to the same object: a per-candidate,
per-image score matrix plus the binary group label (HypotheSAEs: non-negative SAE activations;
ProtoSim: non-negative prototype token counts). This module implements the selection/direction/
ranking stage ONCE over that abstraction, so that differences in benchmark results are
attributable to the methods' representations and bridges rather than to bespoke statistics layers.

The four concerns are deliberately separated (each its own knob, so e.g. a multivariate
selection can be combined with a marginal direction decision):

  1. screening   -- min_support on the combined presence margin (conditioning statistic of
                    Fisher's test, so screening on it leaves the conditional null intact).
  2. selection   -- which candidates get the (expensive) interpretation slots:
                    "lasso"          L1 regression on standardized features, alpha binary-searched
                                     to the sparsest active set with >= num_hypotheses members
                                     (multivariate: support-sensitive and redundancy-pruning);
                                     lasso_model "linear" (default) or "logistic" (see
                                     lasso_weights);
                    "fisher_bh"      one-sided/two-sided Fisher exact on presence, BH q-values;
                    "permutation_bh" image-level label-permutation test on the (transformed)
                                     magnitudes -- the magnitude-aware nonparametric counterpart
                                     to Fisher; for binary features it reduces to a Monte-Carlo
                                     version of Fisher's exact test.
  3. direction   -- is the candidate A-facing or B-facing: "weight" (sign of the selection
                    model's coefficient, or of caller-supplied native weights -- a multivariate
                    partial-effect reading), "marginal" (sign of rate_A - rate_B, the task's own
                    criterion), or "marginal_test" (marginal, additionally requiring the matching
                    one-sided p < direction_alpha). With invert_negatives=False, B-facing
                    candidates are dropped; with True, they are
                    selected sign-agnostically and flagged "inverted" so the caller can rewrite
                    them into A-facing text (components.proposer.invert_hypothesis_direction) --
                    and, for NullRanker use, negate their native per-image scores.
  4. ranking     -- order of the returned candidates: "p" (selection p ascending), "marginal",
                    or "weight". Only decisive under a NullRanker with sort_key unset; CLIPRanker
                    re-ranks everything.

FDR gating (dropping candidates with q > fdr_q) exists but is OFF by default: the shared
philosophy is ProtoSim's "rank by p, take the top H, report significance" -- q-values, p-values
and n_significant are always computed and returned for logging, never silently used as a filter.

Feature scale: L1 selection is a competition among features under one penalty on |w|, and that
competition is scale-biased (rescaling a feature by c rescales its coefficient by 1/c at
identical predictions, i.e. 1/c of the penalty cost) -- alpha's binary search fixes only how
MANY survive, not WHICH. Features are therefore standardized to unit variance before the L1 fit,
preserving within-feature magnitude structure without cross-feature scale bias. feature_transform
("raw" | "log1p" | "binary") is applied before standardization and also feeds the permutation
test; Fisher always tests presence/absence by construction.

Statistical caveats that unification cannot remove (state them wherever results are compared):
  - The candidates of a method whose candidates are optimized against the labels on the same
    data have post-selection-biased small p-values; ProtoSim's and HypotheSAEs' candidates come
    from unsupervised steps (clean null). Never compare raw p/q across such methods.
  - The number of tested candidates m differs by orders of magnitude across methods, so the BH
    bar -- and n_significant -- is not cross-method comparable either.
"""

import numpy as np
from scipy.special import logsumexp
from scipy.stats import fisher_exact, hypergeom

SELECTION_METHODS = ("lasso", "fisher_bh", "permutation_bh")
FEATURE_TRANSFORMS = ("raw", "log1p", "binary")
DIRECTIONS = ("weight", "marginal", "marginal_test")
RANK_ORDERINGS = ("p", "marginal", "weight")
# The L1 model behind method "lasso". "linear" (the default) = an L1 LINEAR regression of the 0/1 group label, a linear probability model; "logistic" = an L1 LOGISTIC regression, which is
# what the HypotheSAEs paper (Sec. 4.2, footnote 3) and its code (select_neurons_lasso with classification=True) fit for
# a binary target. Applies to method "lasso" only.
LASSO_MODELS = ("linear", "logistic")
# Every key a `selection:` block may hold, for the adapters' unknown-key check (check_selection_keys). The adapters pick
# these keys out by name, so a misspelt key would otherwise be silently ignored and run the default.
SELECTION_KEYS = ("method", "feature_transform", "num_hypotheses", "min_support", "direction", "direction_alpha",
                  "invert_negatives", "gate", "fdr_q", "rank_by", "n_permutations", "lasso_model")


def check_selection_keys(sel, owner, extra=()):
    """Raise on a `selection:` key no adapter reads (fail fast: a typo must not run the default silently)."""
    unknown = sorted(set(sel or {}) - set(SELECTION_KEYS) - set(extra))
    if unknown:
        raise ValueError(f"{owner}: unknown proposer.selection key(s) {unknown} (known: {SELECTION_KEYS + tuple(extra)})")

# Peak bytes the permutation batch may hold at once (see permutation_trio). 2 GB.
PERMUTATION_BYTE_BUDGET = 2_000_000_000


def benjamini_hochberg(pvalues, q=0.05):
    """-> (rejected, qvalues). Standard BH step-up procedure.

    Lifted from external/ProtoSim/addiff_analysis.py, where it was verified against an
    independent textbook implementation on 3000 random cases including forced ties.
    """
    p = np.asarray(pvalues, dtype=float)
    n = p.size
    if n == 0:
        return np.zeros(0, dtype=bool), np.zeros(0)
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    qvals = np.minimum.accumulate(ranked[::-1])[::-1]
    out_q = np.empty(n)
    out_q[order] = np.clip(qvals, 0, 1)
    return out_q <= q, out_q


def _mean0(values):
    """Column means with a float64 accumulator, whatever the array's own dtype.

    numpy accumulates a reduction in the array's dtype unless told otherwise, and at benchmark
    scale that is not good enough in float32: the column sums pass 2**24 = 16,777,216, beyond which
    float32 no longer represents consecutive integers, so every further addition rounds. Measured
    on a ProtoSim-shaped (136k, K) count matrix with a dominant prototype, column sum 23,533,546:
    the float32 sum is off by 408.

    That error would be harmless if it were not immediately differenced. mean_diff subtracts two
    nearly-equal means -- under dilution both groups are dominated by the same pool, so they cancel
    by construction -- and the residue is the signal. Measured on a column whose true mean
    difference is exactly zero at base mean 173: float64 gives 0.0, float32 gives -6.1e-4. Since
    dir_sign = np.sign(marginal) and eligible = dir_sign != 0, that turns a correctly ineligible
    candidate into an eligible B-facing one on rounding noise, wherever
    marginal is mean_diff. Low-count columns are unaffected (~1e-7 against signals of 1e-3).
    """
    return np.asarray(values).mean(0, dtype=np.float64)


def _transform(values, feature_transform):
    if feature_transform == "raw":
        return values
    if feature_transform == "log1p":
        return np.log1p(values)
    if feature_transform == "binary":
        # float32, not the default float64: values are 0/1 and exact either way, and this keeps the
        # transformed copy the same size as the store. _mean0 supplies the wide accumulator.
        return (values > 0).astype(np.float32)
    raise ValueError(f"feature_transform must be one of {FEATURE_TRANSFORMS}, got {feature_transform!r}")


def _log_fisher_trio(fires_a, n_a, fires_b, n_b):
    """Natural logs of the same three Fisher p-values, computed in log space throughout.

    Exists because the linear p-values UNDERFLOW to exactly 0.0 at benchmark scale, and the
    ranking key below is the selection p: once several candidates tie at 0.0 the sort falls
    through to the candidate index, i.e. hypotheses get ordered by neuron/prototype ID. Measured
    onset with n_a = n_b = N and a candidate firing on 5% of B: N = 5,000 for a 50%-of-A
    candidate, N = 10,000 at 30%, N = 68,000 at 15% -- so 25 of the 60 annotation-filtered pairs
    are already in range at concentration 1, and every pair is once the full-dataset cap is off.

    log-p is a strictly monotone transform of p, so this changes NOTHING about the ordering
    wherever the linear p-values were distinct and non-zero; it only resolves the ties that
    underflow manufactured. That is what makes it safe to switch the ranking key unconditionally
    rather than only above some size.

    The one-sided tails are scipy's own hypergeometric log-survival/log-CDF. The two-sided value
    has no log implementation upstream, so it is summed here in log space over exactly the tables
    fisher_exact sums in linear space (those at most (1 + 1e-7) times as probable as the observed
    table), via logsumexp.

    Computing the two-sided p directly, rather than doubling the smaller one-sided tail, is not
    fussiness: the doubling identity holds only for balanced margins -- A=30/100 vs B=5/900 and
    A=90/100 vs B=10/500 both give a ratio of 1.0000, but A=5/50 vs B=40/800 gives 1.5149 -- and
    asymmetric margins are exactly the shape a low-concentration pair has.
    """
    fires_a = np.asarray(fires_a, dtype=np.int64)
    fires_b = np.asarray(fires_b, dtype=np.int64)
    total = int(n_a) + int(n_b)
    log_greater = np.empty(fires_a.size)
    log_less = np.empty(fires_a.size)
    log_two = np.empty(fires_a.size)
    rel_tol = np.log1p(1e-7)
    for j in range(fires_a.size):
        a = int(fires_a[j])
        support_total = a + int(fires_b[j])          # total "successes" in the urn
        rv = hypergeom(total, support_total, int(n_a))
        log_greater[j] = rv.logsf(a - 1)
        log_less[j] = rv.logcdf(a)
        lo = max(0, support_total - int(n_b))
        hi = min(support_total, int(n_a))
        k = np.arange(lo, hi + 1)
        logpmf = rv.logpmf(k)
        log_two[j] = logsumexp(logpmf[logpmf <= rv.logpmf(a) + rel_tol])
    # A probability cannot exceed 1; rounding in the tail sums can push a log fractionally over 0.
    return np.minimum(log_greater, 0.0), np.minimum(log_less, 0.0), np.minimum(log_two, 0.0)


def _fisher_trio(fires_a, n_a, fires_b, n_b):
    """One-sided (greater/less) and two-sided Fisher exact p-values per candidate column."""
    p_greater = np.empty(fires_a.size)
    p_less = np.empty(fires_a.size)
    p_two = np.empty(fires_a.size)
    for j in range(fires_a.size):
        table = [[int(fires_a[j]), n_a - int(fires_a[j])],
                 [int(fires_b[j]), n_b - int(fires_b[j])]]
        p_greater[j] = fisher_exact(table, alternative="greater")[1]
        p_less[j] = fisher_exact(table, alternative="less")[1]
        p_two[j] = fisher_exact(table, alternative="two-sided")[1]
    return p_greater, p_less, p_two


def permutation_trio(x_a, x_b, n_permutations, rng):
    """Image-level label-permutation p-values for the mean-difference statistic, per column.

    -> (p_greater, p_less, p_two), each add-one Monte Carlo estimates with floor
    1/(n_permutations+1). Labels are permuted over IMAGES (rows), never within-image units, so
    no independence assumption is made about a method's sub-image structure (ProtoSim tokens) --
    the same design as ProtoSim's original permutation test, generalized. The caller supplies
    the RNG; derive it from the run's seeded generator so root_seed reaches this test (unlike
    the ProtoSim original's fixed seed=0).
    """
    x_a = np.asarray(x_a, dtype=np.float64)
    x_b = np.asarray(x_b, dtype=np.float64)
    n_a, n_b = x_a.shape[0], x_b.shape[0]
    n = n_a + n_b
    x = np.vstack([x_a, x_b])
    observed = _mean0(x[:n_a]) - _mean0(x[n_a:])
    total = x.sum(0, dtype=np.float64)
    m = x.shape[1]
    ge = np.zeros(m, dtype=np.int64)
    le = np.zeros(m, dtype=np.int64)
    abs_ge = np.zeros(m, dtype=np.int64)
    eps = 1e-12
    # Batch size from an explicit BYTE budget, not from b*n*m. The arrays live simultaneously are
    # the (b, n) ones -- the uniforms, the argsort output and `sel`, ~24 bytes per element -- and the
    # (b, m) ones -- sum_a, stat, abs(stat) and the boolean temporaries, ~32 bytes per element. Peak
    # is therefore ~24*b*n + 32*b*m, a SUM, which is why bounding the product b*n*m was the wrong
    # shape: it shrank the batch as m grew without saving any of the memory it was protecting, and
    # collapsed b to 1 once n*m >= 1e7 (ProtoSim at m=1024 reaches that at 4,883 images/group,
    # HypotheSAEs at m=256 at 19,532, an m=8192 bank at 611). At b = 1 every permutation re-streams
    # the whole matrix through a BLAS-2 matvec instead of sharing one BLAS-3 pass: measured ~4x
    # slower at m=1024, linear in n.
    #
    # A larger b*n*m allowance would blow up the mirror-image corner instead: at m ~ 10 it lets b run
    # to n_permutations and `sel` alone reaches gigabytes.
    #
    # Result-preserving: rng.random((b, n)) fills row-major, so permutation k consumes uniforms
    # [k*n, (k+1)*n) whatever the batching -- verified identical p-values across budgets. The
    # argsort label draw is kept for the same reason; a cheaper shuffle would move the RNG stream
    # and change published numbers.
    chunk = max(1, min(n_permutations, int(PERMUTATION_BYTE_BUDGET // max(24 * n + 32 * m, 1)) or 1))
    done = 0
    while done < n_permutations:
        b = min(chunk, n_permutations - done)
        idx = np.argsort(rng.random((b, n)), axis=1)[:, :n_a]
        sel = np.zeros((b, n), dtype=np.float64)
        np.put_along_axis(sel, idx, 1.0, axis=1)
        sum_a = sel @ x
        stat = sum_a / n_a - (total - sum_a) / n_b
        ge += (stat >= observed - eps).sum(0)
        le += (stat <= observed + eps).sum(0)
        abs_ge += (np.abs(stat) >= np.abs(observed) - eps).sum(0)
        done += b
    denom = n_permutations + 1
    return (1 + ge) / denom, (1 + le) / denom, (1 + abs_ge) / denom


def _l1_fitter(x_a, x_b, model):
    """-> (fit(alpha) -> (weights, n_active), ok mask): the per-penalty L1 fit lasso_weights searches over, A = 1.
    Factored out so a test can compare one fixed-penalty fit with upstream's."""
    if model not in LASSO_MODELS:
        raise ValueError(f"lasso model must be one of {LASSO_MODELS}, got {model!r}")
    from sklearn.linear_model import Lasso, LogisticRegression  # lazy: only the lasso path needs sklearn

    X = np.vstack([np.asarray(x_a, float), np.asarray(x_b, float)])
    y = np.r_[np.ones(x_a.shape[0]), np.zeros(x_b.shape[0])]
    std = X.std(axis=0, dtype=np.float64)
    ok = std > 0
    n = X.shape[0]
    if model == "linear":
        Xs = np.zeros_like(X)
        Xs[:, ok] = X[:, ok] / std[ok]

        def fit(alpha):
            w = Lasso(alpha=alpha, fit_intercept=True, max_iter=10000).fit(Xs, y).coef_
            return w, int(np.sum(np.abs(w) > 1e-10))
    else:
        Xok = (X[:, ok] - X[:, ok].mean(axis=0)) / std[ok]       # = StandardScaler (population std), as upstream

        def fit(alpha):
            w = np.zeros(X.shape[1])
            if Xok.shape[1]:
                w[ok] = LogisticRegression(penalty="l1", solver="liblinear", C=1.0 / (alpha * n), max_iter=1000,
                                           random_state=0).fit(Xok, y).coef_.ravel()
            return w, int(np.sum(np.abs(w) > 1e-10))
    return fit, ok


def lasso_weights(x_a, x_b, target_active, max_search=40, model="linear"):
    """L1-penalized regression of the 0/1 group label (A = 1) on standardized features.

    Returns per-feature weights at the LARGEST alpha whose active set holds at least
    `target_active` features -- i.e. the sparsest fit that still offers enough candidates
    ("at least H when attainable"; if the data cannot support that many, the weights at the
    smallest probed alpha are returned and the active set is simply smaller). Zero-variance
    features are excluded (weight 0). The paper and upstream instead search for EXACTLY H
    nonzero coefficients. The two agree when the range of alphas giving exactly H is wider than
    this search's 5 % stopping tolerance; a narrower window yields H+1 or more here (measured in
    tests/test_lasso_model.py: k=5 -> 6 active, a superset of upstream's 5). This rule is the
    same for both models, so linear vs logistic stays a one-variable comparison.

    `model`:
      "linear" (default) -- sklearn Lasso, an L1 LINEAR regression of the 0/1 label, i.e. an L1 linear probability
        model; features scaled to unit variance (Lasso's fit_intercept centres them). Note that the HypotheSAEs paper
        (Sec. 4.2, footnote 3) fits an L1 linear regression for a CONTINUOUS target and an L1 LOGISTIC regression for a
        BINARY one, and upstream's select_neurons_lasso does the same (Lasso only when classification=False). Set
        membership is binary, so the paper's model is "logistic"; "linear" stays the default so that earlier lasso
        runs stay reproducible.
      "logistic" -- upstream's binary-target fit: features centred and scaled (StandardScaler), then
        LogisticRegression(penalty="l1", solver="liblinear") with liblinear's default intercept handling (upstream's
        settings, max_iter 1000), random_state 0 for determinism. The penalty is parametrized per sample, C = 1/(alpha*n),
        so the same alpha search range serves both models; upstream's C = 1/alpha_upstream is the same family of fits.
    """
    fit, ok = _l1_fitter(x_a, x_b, model)
    target_active = max(1, min(target_active, int(ok.sum())))
    lo = 1e-6                       # least-penalized end (most active features)
    w_lo, n_lo = fit(lo)
    if n_lo < target_active:        # even nearly-unpenalized cannot activate enough features
        return w_lo
    hi = 1.0
    w_hi, n_hi = fit(hi)
    while n_hi >= target_active and hi < 1e6:
        hi *= 4.0
        w_hi, n_hi = fit(hi)
    best_w = w_lo
    for _ in range(max_search):
        mid = np.sqrt(lo * hi)      # log-space bisection
        w_mid, n_mid = fit(mid)
        if n_mid >= target_active:
            best_w, lo = w_mid, mid
        else:
            hi = mid
        if hi / lo < 1.05:
            break
    return best_w


def select_and_rank(
    values_a,
    values_b,
    num_hypotheses,
    method="fisher_bh",
    feature_transform="raw",
    min_support=1,
    direction="marginal",
    direction_alpha=0.05,
    invert_negatives=False,
    gate=False,
    fdr_q=0.05,
    rank_by="p",
    n_permutations=20000,
    rng=None,
    native_weights=None,
    lasso_model="linear",
):
    """Select up to num_hypotheses candidates and rank them. See module docstring.

    values_a/values_b: (n_images, n_candidates) per-image scores (denotations / activations /
    counts). native_weights: optional (n_candidates,) method-native weights, used as the weight
    source for direction/rank_by "weight" when method is not "lasso".

    Returns a dict:
      selected        ordered list of per-candidate stat dicts (see below), length <= num_hypotheses
      all_candidates  stat dicts for every support-screened candidate (audit/logging)
      n_candidates, n_eligible, n_significant, any_significant, min_support, method,
      direction, rank_by, invert_negatives, gate, lasso_model (None unless method is lasso)
    Each stat dict: index, fires_a, fires_b, support, rate_a, rate_b, marginal_diff,
      fisher_p_greater/less/two, perm_p_greater/less/two (None unless method=permutation_bh),
      weight (None unless available), p (the selection p), q, significant, direction (+1/-1),
      inverted (bool).
    """
    if method not in SELECTION_METHODS:
        raise ValueError(f"method must be one of {SELECTION_METHODS}, got {method!r}")
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {DIRECTIONS}, got {direction!r}")
    if rank_by not in RANK_ORDERINGS:
        raise ValueError(f"rank_by must be one of {RANK_ORDERINGS}, got {rank_by!r}")
    if feature_transform not in FEATURE_TRANSFORMS:
        raise ValueError(f"feature_transform must be one of {FEATURE_TRANSFORMS}, got {feature_transform!r}")
    if lasso_model not in LASSO_MODELS:
        raise ValueError(f"lasso_model must be one of {LASSO_MODELS}, got {lasso_model!r}")
    if lasso_model != "linear" and method != "lasso":
        raise ValueError(f"lasso_model {lasso_model!r} applies to method 'lasso' only, got method {method!r}")
    if method == "permutation_bh" and rng is None:
        raise ValueError("method 'permutation_bh' requires rng (derive it from the run's seeded generator)")
    # float32 STORE, float64 ACCUMULATOR (see _mean0 below). Promoting the whole matrix to float64
    # was ~4 GB for ProtoSim's (136k, 1024) counts per group at the uncapped sizes; float32 holds
    # every value here exactly (counts are integers <= 196, activations are already float32) and
    # halves that. It is only the running total that ever needed the width.
    values_a = np.asarray(values_a, dtype=np.float32)
    values_b = np.asarray(values_b, dtype=np.float32)
    if values_a.ndim != 2 or values_b.ndim != 2 or values_a.shape[1] != values_b.shape[1]:
        raise ValueError(f"values_a/values_b must be 2D with equal candidate axes, got {values_a.shape} / {values_b.shape}")
    n_a, n_b, n_all = values_a.shape[0], values_b.shape[0], values_a.shape[1]
    weight_needed = direction == "weight" or rank_by == "weight"
    if weight_needed and method != "lasso" and native_weights is None:
        raise ValueError(
            f"direction/rank_by 'weight' with method {method!r} requires native_weights "
            f"(only method 'lasso' produces its own)"
        )
    if native_weights is not None and len(native_weights) != n_all:
        raise ValueError(f"native_weights has length {len(native_weights)}, expected {n_all}")

    # The family the null decision is made on after the run -- the selection p of every screened
    # candidate (Fisher, or the permutation test under permutation_bh; two-sided when B-facing candidates are in play), with its
    # BH / Storey summaries (components/null_statistics.py). HypotheSAEs and ProtoSim log it; no rule is applied here.
    from components import null_statistics as NS
    null_test = "permutation" if method == "permutation_bh" else "fisher"
    null_alternative = "two-sided" if invert_negatives else "greater"
    empty = {
        "selected": [], "all_candidates": [], "n_candidates": 0, "n_eligible": 0,
        "n_significant": 0, "any_significant": False, "min_support": int(min_support),
        "method": method, "direction": direction, "rank_by": rank_by,
        "invert_negatives": bool(invert_negatives), "gate": bool(gate),
        "lasso_model": lasso_model if method == "lasso" else None,
        "null_statistics": NS.selection_summary([], null_test, null_alternative),
    }

    fires_a_all = (values_a > 0).sum(0)
    fires_b_all = (values_b > 0).sum(0)
    margins = fires_a_all + fires_b_all
    candidates = np.flatnonzero(margins >= max(1, int(min_support)))
    if candidates.size == 0:
        return empty

    fires_a = fires_a_all[candidates].astype(int)
    fires_b = fires_b_all[candidates].astype(int)
    rate_a = fires_a / n_a
    rate_b = fires_b / n_b

    ta = _transform(values_a[:, candidates], feature_transform)
    tb = _transform(values_b[:, candidates], feature_transform)
    mean_diff = _mean0(ta) - _mean0(tb)

    # The "marginal" statistic matches the method's test family: presence-rate difference for
    # Fisher (which tests presence), transformed mean difference for permutation and lasso
    # (which see magnitudes -- a candidate can carry its whole signal in magnitudes at identical
    # presence rates, e.g. a neuron firing equally often but far more strongly in A). The two
    # coincide exactly for binary data. Both are logged.
    rate_diff = rate_a - rate_b
    marginal = rate_diff if method == "fisher_bh" else mean_diff

    fp_greater, fp_less, fp_two = _fisher_trio(fires_a, n_a, fires_b, n_b)
    lfp_greater, lfp_less, lfp_two = _log_fisher_trio(fires_a, n_a, fires_b, n_b)
    if method == "permutation_bh":
        pp_greater, pp_less, pp_two = permutation_trio(ta, tb, n_permutations, rng)
        sel_greater, sel_less, sel_two = pp_greater, pp_less, pp_two
        # A Monte-Carlo p is floored at 1/(n_permutations+1) and so cannot underflow; its log is
        # the plain log. (The Fisher logs above stay available for reporting either way.)
        sel_log_greater, sel_log_two = np.log(pp_greater), np.log(pp_two)
        floor = 1.0 / (n_permutations + 1)
        if floor > fdr_q / candidates.size:
            print(
                f"WARNING: permutation floor 1/(n_permutations+1)={floor:.2e} exceeds the BH "
                f"rank-1 bar q/m={fdr_q / candidates.size:.2e} for m={candidates.size} candidates "
                f"-- no candidate can reach significance; raise n_permutations if q-values matter."
            )
    else:
        pp_greater = pp_less = pp_two = None
        sel_greater, sel_less, sel_two = fp_greater, fp_less, fp_two
        sel_log_greater, sel_log_two = lfp_greater, lfp_two

    if method == "lasso":
        weights = lasso_weights(ta, tb, target_active=num_hypotheses, model=lasso_model)
    elif native_weights is not None:
        weights = np.asarray(native_weights, dtype=float)[candidates]
    else:
        weights = None

    # Selection p: the sign-agnostic (two-sided) p when B-facing candidates are in play,
    # else the A-facing one-sided p. Under method "lasso" the Fisher p serves as the
    # auxiliary p for rank_by="p", the q-values, and the (off-by-default) gate.
    sel_p = sel_two if invert_negatives else sel_greater
    # Same quantity on a log scale, and the actual ranking key -- see _log_fisher_trio. BH keeps
    # using the linear p: its decisions are threshold comparisons (p * m / rank <= q), which an
    # underflowed 0.0 still answers correctly, so nothing there needs changing.
    sel_logp = sel_log_two if invert_negatives else sel_log_greater
    significant, qvals = benjamini_hochberg(sel_p, q=fdr_q)

    # Direction per candidate.
    if direction == "weight":
        dir_sign = np.sign(weights)
    else:
        dir_sign = np.sign(marginal)
        if direction == "marginal_test":
            one_sided = np.where(dir_sign > 0, sel_greater, sel_less)
            dir_sign = np.where(one_sided < direction_alpha, dir_sign, 0.0)

    eligible = dir_sign != 0
    if not invert_negatives:
        eligible &= dir_sign > 0
    if method == "lasso":
        eligible &= np.abs(weights) > 1e-10  # the active set is the selection
    if gate:
        eligible &= significant

    # Ranking key (ascending sort): primary, then the selection log-p, then the candidate index.
    #
    # The log-p is deliberately the TIEBREAK and not the primary key, even under rank_by "p" where
    # it would be the more precise choice. Keeping the linear p first makes this fix inert by
    # construction: no ordering the linear p already resolves can move, whatever the log
    # computation does. That matters because the log is an independent computation
    # (hypergeom.logsf/logcdf/logsumexp) rather than log(fisher_exact(...)), so the two agree only
    # to ~1e-10 relative -- measured zero strict-order contradictions over 640k pairwise
    # comparisons, but "measured zero" is weaker than "cannot happen", and this ranking feeds
    # Acc@1. The tiebreak position is where all the value is anyway: it fires exactly when the
    # linear p-values are equal, which at benchmark scale is the underflow-to-0.0 case the log
    # exists to resolve.
    #
    # sel_p is kept as the key BEFORE sel_logp, not dropped as redundant. Under rank_by "p" it is a
    # second copy of the primary and therefore inert. Under "marginal"/"weight" it is not: the
    # primary can tie on candidates whose p-values differ, and there the same argument that keeps
    # the linear p primary applies again -- let the exact computation decide, and reach for the log
    # only once the linear one has genuinely tied, which is the underflow case.
    if rank_by == "p":
        primary = sel_p
    elif rank_by == "marginal":
        primary = -np.abs(marginal) if invert_negatives else -marginal
    else:  # weight
        primary = -np.abs(weights) if invert_negatives else -weights

    order = sorted(np.flatnonzero(eligible),
                   key=lambda j: (primary[j], sel_p[j], sel_logp[j], int(candidates[j])))
    chosen = order[: int(num_hypotheses)]

    def stat_dict(j):
        return {
            "index": int(candidates[j]),
            "fires_a": int(fires_a[j]), "fires_b": int(fires_b[j]),
            "support": int(fires_a[j] + fires_b[j]),
            "rate_a": float(rate_a[j]), "rate_b": float(rate_b[j]),
            "rate_diff": float(rate_diff[j]),
            "mean_diff": float(mean_diff[j]),
            "marginal_diff": float(marginal[j]),
            "fisher_p_greater": float(fp_greater[j]),
            "fisher_p_less": float(fp_less[j]),
            "fisher_p_two": float(fp_two[j]),
            "perm_p_greater": float(pp_greater[j]) if pp_greater is not None else None,
            "perm_p_less": float(pp_less[j]) if pp_less is not None else None,
            "perm_p_two": float(pp_two[j]) if pp_two is not None else None,
            "weight": float(weights[j]) if weights is not None else None,
            "fisher_log_p_greater": float(lfp_greater[j]), "fisher_log_p_two": float(lfp_two[j]),
            # log_p is the ranking key. Logged because p underflows to 0.0 at benchmark scale, so
            # "p": 0.0 rows are indistinguishable in wandb while log_p still separates them.
            "p": float(sel_p[j]), "log_p": float(sel_logp[j]),
            "q": float(qvals[j]), "significant": bool(significant[j]),
            "direction": int(np.sign(dir_sign[j])) if dir_sign[j] != 0 else 0,
            "eligible": bool(eligible[j]),
            "inverted": bool(invert_negatives and dir_sign[j] < 0),
        }

    return {
        "selected": [stat_dict(j) for j in chosen],
        "all_candidates": [stat_dict(j) for j in range(candidates.size)],
        "n_candidates": int(candidates.size),
        "n_eligible": int(eligible.sum()),
        "n_significant": int(significant.sum()),
        "any_significant": bool(significant.any()),
        "min_support": int(min_support),
        "method": method, "direction": direction, "rank_by": rank_by,
        "invert_negatives": bool(invert_negatives), "gate": bool(gate),
        "lasso_model": lasso_model if method == "lasso" else None,
        "null_statistics": NS.selection_summary(sel_p, null_test, null_alternative),
    }
