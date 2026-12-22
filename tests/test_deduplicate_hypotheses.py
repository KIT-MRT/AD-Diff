"""main.py's _deduplicate_hypotheses / _normalize_hypothesis_whitespace.

Run: python tests/test_deduplicate_hypotheses.py   (CPU only, no server, no network)

Deduplication is the one central policy for every method's duplicate candidates, so it is what makes n_candidates and
acc@5 comparable across methods. A deduplication that misses a whitespace variant spends two of the five judged slots on
one hypothesis ("hatchbacks  " and "hatchbacks" ranked and judged separately).
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

# Point the caches at a scratch dir BEFORE importing main, which imports serve/utils_*.py, which
# open their LMDB caches at module level -- otherwise this test would touch the repo's real cache/.
import tempfile

_SCRATCH = tempfile.mkdtemp(prefix="adiff-dedup-test-")
os.environ["AD_DIFF_CACHE_ROOT"] = _SCRATCH
os.makedirs(os.path.join(_SCRATCH, "base"), exist_ok=True)

from main import _deduplicate_hypotheses, _normalize_hypothesis_whitespace

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


# ---------------- normalization ----------------
check("strips trailing whitespace", _normalize_hypothesis_whitespace("hatchbacks  ") == "hatchbacks")
check("strips leading whitespace", _normalize_hypothesis_whitespace("  hatchbacks") == "hatchbacks")
check("collapses internal runs", _normalize_hypothesis_whitespace("compact  cars") == "compact cars")
check("collapses newlines and tabs", _normalize_hypothesis_whitespace("a\tred\nvan") == "a red van")
check("leaves clean text untouched", _normalize_hypothesis_whitespace("a red van") == "a red van")
check("empty stays empty", _normalize_hypothesis_whitespace("   ") == "")

# ---------------- whitespace variants ----------------
# Two whitespace variants of one hypothesis must not both survive into the judged top 5.
out = _deduplicate_hypotheses(["hatchbacks  ", "compact cars", "hatchbacks"])
check("whitespace variants collapse to one candidate", out == ["hatchbacks", "compact cars"])

# ---------------- exact duplicates and order ----------------
check("exact duplicates still collapse",
      _deduplicate_hypotheses(["a", "b", "a"]) == ["a", "b"])
check("distinct hypotheses are all kept",
      _deduplicate_hypotheses(["a", "b", "c"]) == ["a", "b", "c"])
check("first occurrence wins, order preserved",
      _deduplicate_hypotheses(["b", "a", "b", "c"]) == ["b", "a", "c"])
check("empty input is handled", _deduplicate_hypotheses([]) == [])
# Case is meaning-bearing in a way whitespace is not, so it must NOT be normalized away.
check("case differences are kept as distinct candidates",
      _deduplicate_hypotheses(["SUVs", "suvs"]) == ["SUVs", "suvs"])

# ---------------- dict-shaped hypotheses (baselines carrying native scores) ----------------
dicts = [
    {"hypothesis": "hatchbacks  ", "scores1": [1.0, 2.0], "scores2": [0.5]},
    {"hypothesis": "hatchbacks", "scores1": [9.0], "scores2": [9.0]},
    {"hypothesis": "vans", "scores1": [3.0], "scores2": [0.1]},
]
originals = [dict(d) for d in dicts]
out = _deduplicate_hypotheses(dicts)
check("dict duplicates collapse on normalized text", [d["hypothesis"] for d in out] == ["hatchbacks", "vans"])
check("surviving dict keeps its own other fields", out[0]["scores1"] == [1.0, 2.0] and out[0]["scores2"] == [0.5])
check("input dicts are not mutated", dicts == originals)
check("output dicts are copies, not the inputs", all(o is not i for o in out for i in dicts))

# A dict whose text is already clean should still round-trip every field.
single = _deduplicate_hypotheses([{"hypothesis": "vans", "index": 7}])
check("clean dict round-trips unchanged in content", single == [{"hypothesis": "vans", "index": 7}])

print(f"\n{len(PASSED)} checks passed")
