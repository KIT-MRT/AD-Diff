"""The null-difference statistics every run logs, and the "no difference" decisions made from them AFTER the run
(tools/null_eval.py).

Every run logs several statistics -- BH and Storey q-values (for the CLIP ranker both from the Welch test on the mean and
from Mann-Whitney), each evaluated at the thresholds 0.05 and 0.25 -- and the null evaluation applies all of them after the
run, so they can be compared per approach on full sweeps. The single-stage approaches keep their own "NO DIFFERENCE" answer
(no statistic); HypotheSAEs and ProtoSim log the selection test of the shared selection layer (Fisher's exact test); Storey's
pi0 is computed at lambda = 0.5 and in its finite-sample variant.

So no approach answers "no difference" DURING a run on the strength of a test: it returns its single-mode list, every
comparison config is judged, a null config never is (components/evaluator.py evaluate_null: any hypothesis on a null config
scores 0 without a judge call), and the post-hoc tool decides per rule which configs count as "no difference".

One config = one family of p-values: the CLIP ranker's hypotheses (one family per test) or the selection layer's screened
candidates. NaN p-values are left out (m = the number of finite ones), as in components.ranker.add_q_values.
  BH q        q_(i) = min_{j >= i} min(1, m p_(j) / j)                      Benjamini & Hochberg 1995
  Storey q    q_(i) = min_{j >= i} min(1, pi0 m p_(j) / j),                 Storey 2002, lambda = 0.5:
              pi0 = min(1, #{p > lambda} / (m (1 - lambda)))
  Storey+1 q  the same with pi0 = min(1, (1 + #{p > lambda}) / (m (1 - lambda)))   Storey, Taylor & Siegmund 2004 (finite-sample)
A rule (test, correction, threshold t) finds a difference in a config iff some finite q <= t; a config with no finite p finds none.
The full p-vectors are logged too, so other corrections or thresholds can be applied later without a rerun.
"""
import math
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

LAMBDA = 0.5
CORRECTIONS = ("bh", "storey", "storey1")
THRESHOLDS = (0.05, 0.25)


def _finite(p: Iterable) -> np.ndarray:
    a = np.asarray([np.nan if v is None else v for v in p], dtype=float)
    if np.any((a[np.isfinite(a)] < 0) | (a[np.isfinite(a)] > 1)):
        raise ValueError("p-values must lie in [0, 1]")
    return a


def pi0(p: Sequence[float], plus_one: bool = False, lam: float = LAMBDA) -> float:
    """Storey's estimate of the share of true nulls over the FINITE p-values (NaN when there are none), capped at 1."""
    a = _finite(p)
    f = a[np.isfinite(a)]
    if f.size == 0:
        return float("nan")
    k = int(np.sum(f > lam)) + (1 if plus_one else 0)
    return float(min(1.0, k / (f.size * (1.0 - lam))))


def q_values(p: Sequence[float], correction: str) -> np.ndarray:
    """q-values in the input order; NaN where the p-value is NaN. correction: bh | storey | storey1 (module docstring)."""
    if correction not in CORRECTIONS:
        raise ValueError(f"correction must be one of {CORRECTIONS}, got {correction!r}")
    a = _finite(p)
    out = np.full(a.size, np.nan)
    idx = np.flatnonzero(np.isfinite(a))
    m = idx.size
    if m == 0:
        return out
    factor = 1.0 if correction == "bh" else pi0(a, plus_one=(correction == "storey1"))
    f = a[idx]
    order = np.argsort(f, kind="mergesort")
    ranked = factor * f[order] * m / np.arange(1, m + 1)
    q = np.minimum(1.0, np.minimum.accumulate(ranked[::-1])[::-1])
    tmp = np.empty(m)
    tmp[order] = q
    out[idx] = tmp
    return out


def family_summary(p: Sequence[float]) -> Dict:
    """What a config's family logs: m, both pi0 estimates and the smallest q under each correction (NaN when m = 0)."""
    a = _finite(p)
    m = int(np.sum(np.isfinite(a)))
    out = {"m": m, "pi0_storey": pi0(a), "pi0_storey1": pi0(a, plus_one=True)}
    for c in CORRECTIONS:
        q = q_values(a, c)
        out[f"min_q_{c}"] = float(np.nanmin(q)) if m else float("nan")
    return out


def finds_difference(summary: Dict, correction: str, threshold: float) -> bool:
    """A rule's answer for one family: True iff its smallest finite q <= threshold."""
    if correction not in CORRECTIONS:
        raise ValueError(f"correction must be one of {CORRECTIONS}, got {correction!r}")
    if not 0 < float(threshold) < 1:
        raise ValueError(f"threshold must lie in (0, 1), got {threshold!r}")
    v = summary.get(f"min_q_{correction}")
    return v is not None and math.isfinite(v) and v <= threshold


def rule_names(tests: Sequence[str], thresholds: Sequence[float] = THRESHOLDS) -> List[str]:
    return [f"{t}/{c}/{th:g}" for t in tests for c in CORRECTIONS for th in thresholds]


def decisions(summaries: Dict[str, Dict], thresholds: Sequence[float] = THRESHOLDS) -> Dict[str, bool]:
    """{test: family_summary} -> {"test/correction/threshold": finds a difference}."""
    return {f"{t}/{c}/{th:g}": finds_difference(s, c, th) for t, s in summaries.items() for c in CORRECTIONS for th in thresholds}


# The CLIP ranker's two one-sided tests per hypothesis (A > B): Welch's t-test on the mean and Mann-Whitney U, i.e. the AUROC.
CLIP_TESTS = {"welch": "p_value_greater", "mw": "p_value_mw_greater"}


def clip_summaries(rows: List[Dict]) -> Optional[Dict[str, Dict]]:
    """The CLIP ranker's per-config summaries {welch: ..., mw: ...} from its scored rows; None for rows without these p-values
    (another ranker)."""
    if not rows or not all(all(k in r for k in CLIP_TESTS.values()) for r in rows):
        return None
    return {t: family_summary([r[k] for r in rows]) for t, k in CLIP_TESTS.items()}


def selection_summary(p: Sequence[float], test: str, alternative: str) -> Dict:
    """The selection layer's logged family (HypotheSAEs / ProtoSim): the summary plus the full p-vector and what was tested."""
    a = _finite(p)
    return {**family_summary(a), "test": test, "alternative": alternative,
            "p_values": [None if not math.isfinite(v) else float(v) for v in a]}


# ---- per-hypothesis q-values and the rules' answer lists -----------------------------------------------------------------------
# Under a rule a config's answer is its ranked list FILTERED to the hypotheses with q <= threshold (in rank order); an empty
# filtered list is the "no difference" answer; acc@1 / acc@5 are read over the filtered list. The judge therefore sees the union
# of every rule's filtered top n plus the unfiltered top n (the single-mode answer, kept as a reference rule).

# The q-value columns of a scored row. CLIP ranker (components/ranker.py add_null_q_values): per test and correction;
# q_value_greater is the Welch / BH column. Selection-based approaches (HypotheSAEs, ProtoSim under NullRanker): main.propose puts
# each hypothesis's q within its config's candidate family on the hypothesis dict, which NullRanker carries into the row.
CLIP_Q_COLUMNS = {("welch", "bh"): "q_value_greater", ("welch", "storey"): "q_storey_greater",
                  ("welch", "storey1"): "q_storey1_greater", ("mw", "bh"): "q_value_mw_greater",
                  ("mw", "storey"): "q_storey_mw_greater", ("mw", "storey1"): "q_storey1_mw_greater"}
SEL_Q_COLUMNS = {("sel", "bh"): "q_sel_bh", ("sel", "storey"): "q_sel_storey", ("sel", "storey1"): "q_sel_storey1"}
# The single-stage feature arms' one test per config (mean_difference_norm_test below). One p-value per config, so there is
# nothing to correct for: the column is the p-value itself ("none"; BH would equal it, plain Storey would degenerate at m = 1).
FEAT_Q_COLUMNS = {("featnorm", "none"): "q_featnorm"}
UNFILTERED = "unfiltered"


def q_columns(rows: List[Dict]) -> Dict:
    """The (test, correction) -> column map of the family that decides these rows ({} for rows without q-values: a
    self-answering approach).

    An approach that attaches its OWN test to its hypotheses -- the selection layer's Fisher family (SEL, HypotheSAEs /
    ProtoSim) or the feature arms' permutation test (FEAT) -- is decided by that test. The CLIP family's columns sit on
    EVERY ranker's rows (Ranker.rank_hypotheses computes Welch / Mann-Whitney and add_null_q_values for any ranker,
    NullRanker included, where they describe its dummy or proposer-supplied scores), so they decide only rows that carry
    no approach family. Two approach families on one row are refused (ambiguous).

    Rows that carry ONLY the CLIP family and whose scores cannot tell the groups apart by construction -- every row has
    score1 == score2 and AUROC 0.5, i.e. NullRanker over a constant score (its dummy 0.0 ties, or one proposer-supplied
    score per hypothesis) -- are a self-answering approach: {} (only "unfiltered"). Their CLIP q-values are 1 or NaN, so
    every CLIP rule would otherwise answer "no difference" on every config."""
    if not rows:
        return {}
    found = []
    for cols in (FEAT_Q_COLUMNS, SEL_Q_COLUMNS, CLIP_Q_COLUMNS):
        have = [all(c in r for r in rows) for c in cols.values()]
        if all(have):
            found.append(cols)
        elif any(have):
            raise ValueError(f"scored rows carry only some of the q-value columns {sorted(cols.values())}")
    approach = [c for c in found if c is not CLIP_Q_COLUMNS]
    if len(approach) > 1:
        raise ValueError(f"scored rows carry two approach test families {[sorted(c.values()) for c in approach]}: ambiguous")
    if approach:
        return dict(approach[0])
    if found and constant_score_rows(rows):
        return {}
    return dict(CLIP_Q_COLUMNS) if found else {}


def constant_score_rows(rows: List[Dict]) -> bool:
    """True if every row's ranker scores are equal on both groups by construction (score1 == score2, AUROC 0.5):
    NullRanker over a constant score. A CLIP ranker's rows never all satisfy this (their group means differ)."""
    return bool(rows) and all("score1" in r and "score2" in r and r["score1"] == r["score2"] and r.get("auroc") == 0.5
                              for r in rows)


def rule_lists(rows: List[Dict], thresholds: Sequence[float] = THRESHOLDS) -> Dict[str, List[int]]:
    """{rule: indices of the rows (rank order) with a finite q <= threshold}, plus UNFILTERED = every row. Empty list = that
    rule's "no difference" answer."""
    out = {UNFILTERED: list(range(len(rows)))}
    for (test, corr), col in q_columns(rows).items():
        for th in thresholds:
            if not 0 < float(th) < 1:
                raise ValueError(f"threshold must lie in (0, 1), got {th!r}")
            out[f"{test}/{corr}/{th:g}"] = [i for i, r in enumerate(rows)
                                             if r[col] is not None and math.isfinite(float(r[col])) and float(r[col]) <= th]
    return out


def judge_indices(rows: List[Dict], n: int, thresholds: Sequence[float] = THRESHOLDS) -> List[int]:
    """The rows the judge must see in null mode: the union of every rule's first n (UNFILTERED included), in rank order."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n!r}")
    return sorted({i for idx in rule_lists(rows, thresholds).values() for i in idx[:n]})


def family_q_of(family_p: Sequence[float], p: Sequence[float]) -> Dict[str, List[float]]:
    """{correction: the q-value of each p within the family} for p-values that ARE members of the family (a selected
    candidate's selection p; exact float match). Fails fast on a p that is not in the family."""
    fam = _finite(family_p)
    out = {}
    for corr in CORRECTIONS:
        q = q_values(fam, corr)
        lookup = {}
        for pv, qv in zip(fam, q):
            if math.isfinite(pv):
                lookup.setdefault(float(pv), float(qv))
        vals = []
        for v in p:
            if v is None or not math.isfinite(float(v)):
                vals.append(float("nan"))
            elif float(v) not in lookup:
                raise ValueError(f"p = {v!r} is not a member of the candidate family ({int(np.sum(np.isfinite(fam)))} p-values)")
            else:
                vals.append(lookup[float(v)])
        out[corr] = vals
    return out


# ---- the single-stage feature arms' null test ------------------------------------------------------------------------------------
# The length of the difference embedding against a permutation null: a config whose difference is not significantly longer than
# under random group labels is a null difference (same thresholds as the other arms, 0.05 and 0.25). Statistic = the norm of the
# TOKEN-AVERAGED difference, exact permutations of the per-image token averages, 1,000 permutations by default in the arms
# (about 44 s at 200,000 images on 2 threads). The arms log p as q_featnorm on their one hypothesis.
FEATNORM_TEST = "token_mean_difference_norm_permutation"


def mean_difference_norm_test(x, n_a: int, n_perm: int, seed: int, chunk: int = 20) -> Dict:
    """Exact label-permutation test of ||mean(A) - mean(B)|| over per-image vectors x (rows 0 .. n_a - 1 are group A, the rest B).

    One-sided (a difference makes the norm LONGER): p = (1 + #{permutations with a norm >= the observed one}) / (1 + n_perm), the
    observed labelling not among the permutations. Each permutation is a uniformly random split of the N rows into n_a and
    N - n_a. The rows are centred on their overall mean first (float64), so mean(A) - mean(B) = sum_A(centred) * (1/n_a + 1/n_b)
    has no cancellation even when the two means agree to many digits (a diluted set); the subset sums are one float32 matrix
    product per chunk of permutations, and the observed statistic goes through the same arithmetic. Deterministic in `seed`."""
    a = np.asarray(x)
    if a.ndim != 2:
        raise ValueError(f"x must be (images, dims), got shape {a.shape}")
    n = a.shape[0]
    n_a, n_perm = int(n_a), int(n_perm)
    n_b = n - n_a
    if n_a < 1 or n_b < 1:
        raise ValueError(f"both groups need an image: n_a = {n_a}, n_b = {n_b}")
    if n_perm < 1:
        raise ValueError(f"n_perm must be >= 1, got {n_perm}")
    xc = (a.astype(np.float64) - a.astype(np.float64).mean(axis=0)).astype(np.float32)
    scale = 1.0 / n_a + 1.0 / n_b
    rng = np.random.default_rng(int(seed))

    def norms(w):
        return np.linalg.norm((w @ xc).astype(np.float64) * scale, axis=1)

    w0 = np.zeros((1, n), dtype=np.float32)
    w0[0, :n_a] = 1.0
    observed = float(norms(w0)[0])
    null = np.empty(n_perm, dtype=np.float64)
    done = 0
    while done < n_perm:
        c = min(int(chunk), n_perm - done)
        idx = np.argsort(rng.random((c, n)), axis=1)[:, :n_a]
        w = np.zeros((c, n), dtype=np.float32)
        np.put_along_axis(w, idx, 1.0, axis=1)
        null[done:done + c] = norms(w)
        done += c
    p = (1.0 + float(np.sum(null >= observed))) / (1.0 + n_perm)
    return {"test": FEATNORM_TEST, "alternative": "greater", "observed_norm": observed, "p_value": p,
            "n_permutations": n_perm, "n_a": n_a, "n_b": n_b, "dim": int(a.shape[1]), "seed": int(seed),
            "null_mean": float(null.mean()), "null_sd": float(null.std(ddof=1)) if n_perm > 1 else float("nan"),
            "null_max": float(null.max())}
