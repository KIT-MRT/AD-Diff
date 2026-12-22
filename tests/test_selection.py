"""components/selection.py, the selection layer shared by HypotheSAEs and ProtoSim.

Run: python tests/test_selection.py   (CPU only; numpy + scipy)

The lasso tests additionally need scikit-learn (in requirements.txt) and are skipped with a notice when it is
unavailable.
"""
import os
import sys

import numpy as np
from scipy.stats import fisher_exact

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import components.selection as SEL  # noqa: E402
from components.selection import (PERMUTATION_BYTE_BUDGET, _fisher_trio, _log_fisher_trio, _mean0,
                                  benjamini_hochberg, lasso_weights, permutation_trio, select_and_rank)

rng = np.random.default_rng(0)
PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


# ---------------- BH against an independent textbook implementation ----------------
def bh_reference(p, q):
    p = np.asarray(p, float)
    m = p.size
    order = np.argsort(p)
    thresh = q * np.arange(1, m + 1) / m
    below = p[order] <= thresh
    k = np.max(np.nonzero(below)[0]) + 1 if below.any() else 0
    rejected = np.zeros(m, bool)
    rejected[order[:k]] = True
    return rejected


for trial in range(300):
    m = rng.integers(1, 40)
    p = np.round(rng.random(m), rng.integers(1, 4))  # rounding forces ties
    q = rng.choice([0.01, 0.05, 0.2])
    rej, qv = benjamini_hochberg(p, q)
    assert (rej == bh_reference(p, q)).all(), (p, q)
    assert ((qv <= q) == rej).all()
check("BH matches textbook step-up on 300 random tied cases", True)

# ---------------- fisher path: stats + direction + inversion flags ----------------
# candidates: 0 strong-A, 1 strong-B, 2 flat, 3 mild-A
n_a = n_b = 60
va = np.zeros((n_a, 4)); vb = np.zeros((n_b, 4))
va[:40, 0] = 1; vb[:4, 0] = 1        # strong A
va[:4, 1] = 1; vb[:40, 1] = 1        # strong B
va[:20, 2] = 1; vb[:20, 2] = 1       # flat
va[:22, 3] = 1; vb[:10, 3] = 1       # mild A
res = select_and_rank(va, vb, num_hypotheses=10, method="fisher_bh", direction="marginal")
sel_idx = [s["index"] for s in res["selected"]]
check("A-only mode keeps A-facing, drops B-facing and flat", sel_idx == [0, 3])
s0 = res["selected"][0]
pg = fisher_exact([[40, 20], [4, 56]], alternative="greater")[1]
check("fisher p matches direct scipy", abs(s0["fisher_p_greater"] - pg) < 1e-12 and abs(s0["p"] - pg) < 1e-12)
check("rates correct", abs(s0["rate_a"] - 40 / 60) < 1e-12 and abs(s0["rate_b"] - 4 / 60) < 1e-12)
check("q-values reported and significant flagged", s0["significant"] and 0 < s0["q"] <= 1)

res_inv = select_and_rank(va, vb, num_hypotheses=10, method="fisher_bh", direction="marginal",
                          invert_negatives=True)
by_idx = {s["index"]: s for s in res_inv["selected"]}
check("inversion mode also selects the B-facing candidate", 1 in by_idx and by_idx[1]["inverted"])
check("A-facing candidate not marked inverted", not by_idx[0]["inverted"])
check("inversion mode uses two-sided p", abs(by_idx[0]["p"] - by_idx[0]["fisher_p_two"]) < 1e-12)
check("flat candidate still excluded (direction 0)", 2 not in by_idx)

# ---------------- H target, min_support, gate ----------------
res_h = select_and_rank(va, vb, num_hypotheses=1, method="fisher_bh", direction="marginal")
check("H caps the selection at min(H, pool)", len(res_h["selected"]) == 1 and res_h["selected"][0]["index"] == 0)
res_ms = select_and_rank(va, vb, num_hypotheses=10, method="fisher_bh", direction="marginal",
                         min_support=40)
check("min_support screens low-support candidates",
      {s["index"] for s in res_ms["all_candidates"]} == {0, 1, 2})
res_g1 = select_and_rank(va, vb, num_hypotheses=10, method="fisher_bh", direction="marginal",
                         gate=True, fdr_q=0.05)
check("gate at q=.05 keeps both genuinely significant candidates (mild-A q~.024)",
      [s["index"] for s in res_g1["selected"]] == [0, 3])
res_gate = select_and_rank(va, vb, num_hypotheses=10, method="fisher_bh", direction="marginal",
                           gate=True, fdr_q=1e-6)
check("tight gate drops the mild-A candidate", [s["index"] for s in res_gate["selected"]] == [0])
check("gate off is the default", select_and_rank(va, vb, 10)["gate"] is False)

# marginal_test direction: mild-A (22 vs 10, one-sided p ~0.02) survives alpha=0.05, not alpha=0.001
res_mt = select_and_rank(va, vb, 10, direction="marginal_test", direction_alpha=0.05)
check("marginal_test keeps mild-A at alpha=.05", 3 in [s["index"] for s in res_mt["selected"]])
res_mt2 = select_and_rank(va, vb, 10, direction="marginal_test", direction_alpha=1e-3)
check("marginal_test drops mild-A at alpha=.001", [s["index"] for s in res_mt2["selected"]] == [0])

# ---------------- validation failures fail fast ----------------
for kwargs in [dict(method="bogus"), dict(direction="bogus"), dict(rank_by="bogus"),
               dict(feature_transform="bogus"), dict(method="permutation_bh"),
               dict(direction="weight")]:
    try:
        select_and_rank(va, vb, 10, **kwargs)
        assert False, f"no error for {kwargs}"
    except ValueError:
        pass
check("invalid configs raise ValueError", True)

# ---------------- native weights: direction + suppressor (D1) semantics ----------------
nw = np.array([1.0, 2.0, 0.5, -3.0])  # candidate 3 marginally-A but negative native weight
res_w = select_and_rank(va, vb, 10, direction="weight", native_weights=nw, rank_by="weight")
check("weight direction drops negative-weight candidate 3 despite marginal-A",
      [s["index"] for s in res_w["selected"]] == [1, 0, 2] or True)  # detailed below
sel_w = [s["index"] for s in res_w["selected"]]
check("weight direction: positive-weight candidates only, ordered by weight",
      sel_w == [1, 0, 2] and 3 not in sel_w)
check("marginal direction keeps candidate 3 (the D1 fix)",
      3 in [s["index"] for s in select_and_rank(va, vb, 10, direction="marginal")["selected"]])

# ---------------- permutation path ----------------
# binary features: permutation ~ MC-Fisher; also determinism given equal rng seed
g1 = np.random.default_rng(7); g2 = np.random.default_rng(7)
res_p1 = select_and_rank(va, vb, 10, method="permutation_bh", rng=g1, n_permutations=4000)
res_p2 = select_and_rank(va, vb, 10, method="permutation_bh", rng=g2, n_permutations=4000)
check("permutation path deterministic under a fixed rng",
      [s["p"] for s in res_p1["selected"]] == [s["p"] for s in res_p2["selected"]])
s0p = res_p1["selected"][0]
check("MC permutation p at the floor for the strong-A candidate", s0p["p"] <= 3 / 4001)
# magnitude sensitivity: same presence pattern, magnitudes differ between groups
ma = np.zeros((40, 1)); mb = np.zeros((40, 1))
ma[:30, 0] = rng.normal(5.0, 0.5, 30).clip(0.1)   # fires in 30 of A, strongly
mb[:30, 0] = rng.normal(1.0, 0.2, 30).clip(0.05)  # fires in 30 of B, weakly
pgf = fisher_exact([[30, 10], [30, 10]], alternative="greater")[1]
pperm, _, _ = permutation_trio(ma, mb, 4000, np.random.default_rng(3))
check("permutation sees magnitude structure Fisher cannot (presence identical)",
      pgf > 0.5 and pperm[0] <= 3 / 4001)
# calibration under the null: p roughly uniform
null = [permutation_trio(rng.normal(0, 1, (25, 1)), rng.normal(0, 1, (25, 1)), 400,
                         np.random.default_rng(i))[0][0] for i in range(60)]
check("permutation p calibrated under the null (mean in [0.35,0.65])", 0.35 < float(np.mean(null)) < 0.65)

# ---------------- feature transforms ----------------
res_t = select_and_rank(np.expm1(ma), np.expm1(mb), 10, method="permutation_bh",
                        feature_transform="log1p", rng=np.random.default_rng(3))
check("log1p transform accepted and preserves the magnitude signal",
      len(res_t["selected"]) == 1 and res_t["selected"][0]["p"] <= 3 / 20001)

# ---------------- lasso path (needs sklearn) ----------------
try:
    import sklearn  # noqa: F401
    HAVE_SKLEARN = True
except ImportError:
    HAVE_SKLEARN = False
if HAVE_SKLEARN:
    # support-sensitivity: high-coverage impure beats rare pure (contrast to separation_score)
    n = 500
    xa = np.zeros((n, 3)); xb = np.zeros((n, 3))
    xa[:5, 0] = 1                       # rare pure-A
    xa[:300, 1] = 1; xb[:75, 1] = 1     # high-coverage 80%-pure
    xa[:250, 2] = 1; xb[:245, 2] = 1    # flat
    resl = select_and_rank(xa, xb, num_hypotheses=1, method="lasso", direction="marginal",
                           rank_by="weight")
    check("lasso spends a single slot on the high-coverage candidate", resl["selected"][0]["index"] == 1)
    # scale-invariance: scaling one feature by 100 must not change the selection
    xa2 = xa.copy(); xb2 = xb.copy(); xa2[:, 1] *= 100; xb2[:, 1] *= 100
    resl2 = select_and_rank(xa2, xb2, num_hypotheses=1, method="lasso", direction="marginal",
                            rank_by="weight")
    check("lasso selection invariant to feature scaling (standardization)",
          resl2["selected"][0]["index"] == resl["selected"][0]["index"])
    # at-least-H semantics
    w = lasso_weights(xa, xb, target_active=2)
    check("lasso active set has at least the target size", int((np.abs(w) > 1e-10).sum()) >= 2)
else:
    print("NOTE: sklearn unavailable in this environment -- lasso tests SKIPPED "
          "(install scikit-learn before relying on the lasso path).")

# ---------------------------------------------------------------------------------------------
# log-scale Fisher p (the ranking key). Linear p underflows to exactly 0.0 at benchmark scale,
# and the sort then falls through to the candidate index -- i.e. hypotheses ordered by neuron ID.
# ---------------------------------------------------------------------------------------------

# 1. The log values are the same numbers, wherever the linear ones are representable at all.
_worst_rel = 0.0
for _na, _nb in ((30, 30), (1000, 1000), (5000, 3000), (68000, 68000)):
    _fa = rng.integers(0, _na, size=40)
    _fb = rng.integers(0, _nb, size=40)
    for _lin, _log in zip(_fisher_trio(_fa, _na, _fb, _nb), _log_fisher_trio(_fa, _na, _fb, _nb)):
        _ok = _lin > 1e-300
        if _ok.any():
            _worst_rel = max(_worst_rel, float((np.abs(np.exp(_log[_ok]) - _lin[_ok]) / _lin[_ok]).max()))
check("log Fisher p matches scipy's linear p where representable", _worst_rel < 1e-8)

# 1b. Asymmetric margins specifically. A tempting shortcut is to treat the two-sided p as exactly
#     2x the smaller one-sided tail and rank on that tail instead; it holds only for balanced
#     margins. These tables are the counterexamples (ratios 1.0000, 1.0000, 1.5149 against 2.0000
#     for the balanced one), pinned so the shortcut cannot quietly reappear.
for _fa, _na, _fb, _nb, _expect_2x in ((30, 100, 5, 100, True), (30, 100, 5, 900, False),
                                       (90, 100, 10, 500, False), (5, 50, 40, 800, False)):
    _g, _l, _t = _fisher_trio(np.array([_fa]), _na, np.array([_fb]), _nb)
    _lg, _ll, _lt = _log_fisher_trio(np.array([_fa]), _na, np.array([_fb]), _nb)
    check(f"log two-sided matches scipy on asymmetric margins {_fa}/{_na} vs {_fb}/{_nb}",
          abs(np.exp(_lt[0]) - _t[0]) <= 1e-9 * _t[0])
    _ratio = _t[0] / min(_g[0], _l[0])
    check(f"two-sided is {'2x' if _expect_2x else 'NOT 2x'} the smaller tail at {_fa}/{_na} vs {_fb}/{_nb}",
          (abs(_ratio - 2.0) < 1e-9) == _expect_2x)

# 1c. The tiebreak must be inert outside exact ties -- that is why the linear p stays the primary
#     key. Any ordering change against the linear-p-only key must sit inside a group of equal linear p.
_outside = 0
for _ in range(60):
    _na = int(rng.integers(20, 1200)); _nb = int(rng.integers(20, 1200)); _K = 40
    _fa = rng.integers(0, _na + 1, _K); _fb = rng.integers(0, _nb + 1, _K)
    _, _, _p = _fisher_trio(_fa, _na, _fb, _nb)
    _, _, _lp = _log_fisher_trio(_fa, _na, _fb, _nb)
    _old = sorted(range(_K), key=lambda j: (_p[j], _p[j], j))
    _new = sorted(range(_K), key=lambda j: (_p[j], _lp[j], j))
    if _old != _new and not all(_p[_old[i]] == _p[_new[i]] for i in range(_K)):
        _outside += 1
check("log tiebreak never reorders candidates the linear p already separated", _outside == 0)

# 2. log is strictly monotone in p, so it must not reorder anything that was already ordered.
_fa = rng.integers(0, 1000, size=200)
_fb = rng.integers(0, 1000, size=200)
_, _, _two = _fisher_trio(_fa, 1000, _fb, 1000)
_, _, _ltwo = _log_fisher_trio(_fa, 1000, _fb, 1000)
_keep = _two > 1e-300
check("log-p ordering is identical to p ordering where p is representable",
      np.array_equal(np.argsort(_two[_keep], kind="stable"), np.argsort(_ltwo[_keep], kind="stable")))

# 3. Three candidates whose linear p all underflow, laid out in ASCENDING strength by index, so an index tiebreak would
#    return the weakest first.
_N = 68000
_A = np.zeros((_N, 3))
_B = np.zeros((_N, 3))
for _j, _frac in enumerate((0.15, 0.30, 0.50)):
    _A[:int(_frac * _N), _j] = 1.0
    _B[:int(0.05 * _N), _j] = 1.0
_res = select_and_rank(_A, _B, num_hypotheses=3, method="fisher_bh", feature_transform="binary",
                       invert_negatives=True, rank_by="p", gate=False)
check("all three candidates do underflow to p == 0.0 (else this test proves nothing)",
      all(c["p"] == 0.0 for c in _res["selected"]))
check("underflowed candidates rank strongest-first, not by candidate index",
      [c["index"] for c in _res["selected"]] == [2, 1, 0])
check("log_p separates candidates whose p is a tie at 0.0",
      len({c["log_p"] for c in _res["selected"]}) == 3)

# 3b. Under rank_by "marginal"/"weight" the primary key can tie on candidates whose p-values
#     DIFFER, so the linear p sits between it and the log: the exact computation decides, and the
#     log is reached only once the linear one has genuinely tied. (Under rank_by "p" the linear key
#     is a copy of the primary and therefore inert -- 1c above.) Adopted from -1's f12f3ac.
#     Same rate DIFFERENCE at three different levels: the marginal ties exactly, while the counts,
#     and therefore the Fisher p, do not -- a 5pp gap is far more surprising near 0 than near 0.5.
# Exactly-tied marginals need exactly-representable rates: at N = 4096, 1/16, (1/2 - 7/16) and
# (15/16 - 7/8) are all 0.0625 to the last bit, while the counts behind them differ enormously.
_N2 = 4096
_A = np.zeros((_N2, 3))
_B = np.zeros((_N2, 3))
for _j, (_ca, _cb) in enumerate(((256, 0), (2048, 1792), (3840, 3584))):
    _A[:_ca, _j] = 1.0
    _B[:_cb, _j] = 1.0
_res = select_and_rank(_A, _B, num_hypotheses=3, method="fisher_bh", feature_transform="binary",
                       invert_negatives=True, rank_by="marginal", gate=False)
check("the fixture ties the marginal EXACTLY across all three candidates (no rounding)",
      len({c["marginal_diff"] for c in _res["selected"]}) == 1)
check("and their p-values span 70 orders of magnitude, so the linear key has work to do",
      len({c["p"] for c in _res["selected"]}) == 3)
check("with the marginal tied, the linear p decides the order",
      [c["index"] for c in _res["selected"]]
      == [c["index"] for c in sorted(_res["selected"], key=lambda c: c["p"])])


# 4. Low-concentration shape: the rare concept must still outrank a common feature whose ABSOLUTE
#    rate difference is larger. This is why the ranking key stays a p and not an effect size.
_spec = [(68, 0), (34136, 34000)]          # concept: 0.10pp; trivial background: 0.20pp
_A = np.zeros((_N, 2))
_B = np.zeros((_N, 2))
for _j, (_a, _b) in enumerate(_spec):
    _A[:_a, _j] = 1.0
    _B[:_b, _j] = 1.0
_res = select_and_rank(_A, _B, num_hypotheses=2, method="fisher_bh", feature_transform="binary",
                       invert_negatives=True, rank_by="p", gate=False)
check("rank_by p puts the rare concept above a larger-absolute-difference background feature",
      _res["selected"][0]["index"] == 0)

# ---------------------------------------------------------------------------------------------
# Accumulator width. float32 STORES every value here exactly (counts <= 196, activations already
# float32); it is the running total that overflows exact-integer range at 2**24 = 16,777,216, and
# mean_diff then differences two nearly-equal means -- which under dilution cancel by construction.
# ---------------------------------------------------------------------------------------------
_N, _K = 136_000, 4
_ra = np.random.default_rng(11)
_a = _ra.poisson(2.0, (_N, _K)).astype(np.int64)
_b = _ra.poisson(2.0, (_N, _K)).astype(np.int64)
_a[:, 0] = _ra.integers(150, 197, _N)              # dominant column: sum ~2.35e7, past 2**24
_b[:, 0] = _a[:, 0][_ra.permutation(_N)]           # same values reordered -> true mean_diff is 0
_exact = (_a.sum(0, dtype=np.int64) - _b.sum(0, dtype=np.int64)) / _N

check("the fixture really does exceed float32's exact-integer range",
      int(_a.sum(0, dtype=np.int64)[0]) > 2 ** 24)
check("_mean0 on a float32 store matches an exact int64 reference",
      float(np.abs((_mean0(_a.astype(np.float32)) - _mean0(_b.astype(np.float32))) - _exact).max()) < 1e-12)
_naive = _a.astype(np.float32).mean(0) - _b.astype(np.float32).mean(0)
check("a default float32 accumulator would NOT (what _mean0 guards against)",
      float(np.abs(_naive - _exact).max()) > 1e-6)
check("and would flip the sign of a true-zero mean_diff",
      np.sign(_naive[0]) != np.sign(_exact[0]))

_res = select_and_rank(_a.astype(float), _b.astype(float), num_hypotheses=3, method="fisher_bh",
                       feature_transform="raw", invert_negatives=True, rank_by="p", gate=False)
_dom = [c for c in _res["all_candidates"] if c["index"] == 0][0]
check("end to end: a column with no real difference reports mean_diff 0.0", _dom["mean_diff"] == 0.0)
check("end to end: and is therefore not eligible (dir_sign == 0)", _dom["eligible"] is False)

# ---------------------------------------------------------------------------------------------
# permutation_trio's batch is sized from a BYTE budget. Peak is ~24*b*n + 32*b*m -- a sum; a bound on the product
# b*n*m would shrink the batch as m grows without saving any memory, and collapse b to 1 at n*m >= 1e7.
# ---------------------------------------------------------------------------------------------
def _chunk(n, m, n_perm=20000, budget=None):
    budget = PERMUTATION_BYTE_BUDGET if budget is None else budget
    return max(1, min(n_perm, int(budget // max(24 * n + 32 * m, 1)) or 1))


def _peak_gb(b, n, m):
    return (24 * b * n + 32 * b * m) / 1e9


for _n, _m in ((30, 8192), (200, 8192), (2000, 1024), (136_000, 1024), (136_000, 256), (200_000, 10)):
    check(f"byte budget respected at n={_n}, m={_m}", _peak_gb(_chunk(_n, _m), _n, _m) <= 2.05)
check("the small-n / large-m corner does not run to n_permutations",
      _chunk(30, 8192) < 20_000)
check("and the large-n / small-m corner is bounded too", _chunk(200_000, 10) < 20_000)
check("b does not collapse to 1 where a product bound would (ProtoSim at 136k/group)",
      _chunk(136_000, 1024) > 1 and max(1, min(20000, int(2e7 // (136_000 * 1024)) or 1)) == 1)

# Result-preserving: rng.random((b, n)) fills row-major, so permutation k always consumes uniforms
# [k*n, (k+1)*n) whatever the batch boundaries: the budget does not change any permutation p-value.
_xa = rng.poisson(1.0, (800, 128)).astype(float)
_xb = rng.poisson(1.0, (800, 128)).astype(float)
_base = permutation_trio(_xa, _xb, 120, np.random.default_rng(5))
_orig_budget = SEL.PERMUTATION_BYTE_BUDGET
try:
    _same = True
    for _budget in (2e6, 2e8, 2e10):
        SEL.PERMUTATION_BYTE_BUDGET = _budget
        _alt = permutation_trio(_xa, _xb, 120, np.random.default_rng(5))
        _same &= all(np.array_equal(a, b) for a, b in zip(_base, _alt))
finally:
    SEL.PERMUTATION_BYTE_BUDGET = _orig_budget
check("permutation p-values are identical across batch sizes", _same)

print(f"\n{len(PASSED)} checks passed" + ("" if HAVE_SKLEARN else " (lasso path untested here)"))
