"""tools/table_markers.py: significance markers vs the column's best approach (paired bootstrap over configs, Holm).

Run: python tests/test_table_markers.py   (stdlib only)
What must hold: Holm reproduces a worked example; the difference CI is boot_ci's on the same differences, and the two-level
bootstrap with one seed per config is the one-level one; p = 1 for identical approaches and 2 / (n + 1) when every bootstrap mean is on one side; p < 0.05 exactly when the CI excludes 0
(away from the boundary); the reference is the best (the first in the row order on a tie, or a named one); daggers follow the
Holm-adjusted p; pairing uses the seeds both approaches have; reordering configs or the other rows changes nothing; it refuses
different configs, a pair without a common seed, an unknown reference and an order that is not the rows.
"""
import importlib.util
import os
import random

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _load(name, path):
    s = importlib.util.spec_from_file_location(name, os.path.join(REPO, path))
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


TM = _load("table_markers", "tools/table_markers.py")
PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


def refuses(fn, needle):
    try:
        fn()
    except TM.MarkerError as e:
        return needle in str(e)
    return False


check("Holm of a worked example", [round(x, 10) for x in TM.holm([0.01, 0.04, 0.03])] == [0.03, 0.06, 0.06])
check("Holm caps at 1 and keeps monotone order", TM.holm([0.5, 0.6]) == [1.0, 1.0] and TM.holm([0.001]) == [0.001])

rng = random.Random(7)
d = [rng.choice([-1, -0.5, 0, 0, 0.5, 1, 1]) for _ in range(120)]
m, lo, hi, p, se = TM.paired_boot(d, 2000)
check("the difference CI is boot_ci's", (m, lo, hi) == TM.boot_ci(d, 2000) and abs(m - sum(d) / len(d)) < 1e-12)
check("boot_ci_two_level with one seed per config draws exactly as boot_ci", TM.boot_ci_two_level([[x] for x in d], 2000) == TM.boot_ci(d, 2000))
check("p = 1 for all-zero differences", TM.paired_boot([0.0] * 50, 500)[3] == 1.0)
check("p = 2 / (n + 1) when every bootstrap mean is positive", abs(TM.paired_boot([1.0, 0.5, 1.0, 0.5] * 10, 999)[3] - 2 / 1000) < 1e-12)
for trial in range(20):
    r2 = random.Random(100 + trial)
    shift = r2.choice([-0.3, -0.15, -0.05, 0, 0.05, 0.15, 0.3])
    dd = [r2.choice([-1, -0.5, 0, 0.5, 1]) + shift for _ in range(80)]
    m, lo, hi, p, _ = TM.paired_boot(dd, 4000)
    if abs(p - 0.05) > 0.005:
        check(f"p < 0.05 iff the CI excludes 0 (trial {trial})", (p < 0.05) == (lo > 0 or hi < 0))


def scores(acc, n=60, seeds=(1, 2, 3), seed=0):
    r = random.Random(seed)
    return {f"c{i:03d}": {s: (1.0 if r.random() < acc else 0.0) for s in seeds} for i in range(n)}


rows = {"A": scores(0.7, seed=1), "B": scores(0.68, seed=2), "C": scores(0.2, seed=3)}
out = TM.column(rows, ["A", "B", "C"], n=2000)
check("the reference is the best approach", out["A"]["marker"] == "best" and out["A"]["reference"] == "A")
check("a close second gets a dagger, a far third none", out["B"]["marker"] == TM.DAGGER and out["C"]["marker"] == "")
check("daggers follow the Holm-adjusted p", all((x["p_holm"] >= 0.05) == (x["marker"] == TM.DAGGER) for k, x in out.items() if k != "A"))
check("the adjusted p are Holm of the raw ones", [out[k]["p_holm"] for k in "BC"] == TM.holm([out[k]["p_raw"] for k in "BC"]))
out2 = TM.column({k: dict(reversed(list(v.items()))) for k, v in rows.items()}, ["C", "A", "B"], n=2000)
check("reordering configs and rows changes nothing", all(out2[k] == out[k] for k in "ABC"))
outn = TM.column(rows, ["A", "B", "C"], reference="C", n=2000)
check("a named reference", outn["C"]["marker"] == "best" and outn["A"]["reference"] == "C" and outn["A"]["diff"] > 0)
tie = {"X": scores(0.5, seed=9), "Y": scores(0.5, seed=9)}
ot = TM.column(tie, ["Y", "X"], n=500)
check("a tie: the first in the row order is the reference, the identical twin p = 1", ot["Y"]["marker"] == "best"
      and ot["X"]["p_raw"] == 1.0 and ot["X"]["marker"] == TM.DAGGER)
one = {"A": rows["A"], "S": {c: {2: v[2]} for c, v in rows["B"].items()}}
o1 = TM.column(one, ["A", "S"], reference="A", n=500)
want = sum(rows["B"][c][2] - rows["A"][c][2] for c in rows["A"]) / 60
check("pairing on the seeds both have (one-seed row: its seed)", abs(o1["S"]["diff"] - want) < 1e-12 and o1["S"]["n_seeds"] == 1)
bad = {"A": rows["A"], "B": {k: v for k, v in list(rows["B"].items())[1:]}}
check("refuses rows with different configs", refuses(lambda: TM.column(bad, ["A", "B"]), "different configs"))
nos = {"A": {c: {1: 1.0} for c in rows["A"]}, "B": {c: {2: 0.0} for c in rows["A"]}}
check("refuses a pair without a common seed", refuses(lambda: TM.column(nos, ["A", "B"], reference="A"), "no seed in common"))
check("refuses an unknown reference", refuses(lambda: TM.column(rows, ["A", "B", "C"], reference="Z"), "not a row"))
check("refuses an order that is not the rows", refuses(lambda: TM.column(rows, ["A", "B"]), "is not the rows"))
print(f"{len(PASSED)} checks passed")
