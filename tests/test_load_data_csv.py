#!/usr/bin/env python
"""main._load_data_csv: a side of a csv benchmark is (difference, group_name), never group_name alone.

Ten group names of the web-scraped split's AD-Diff_Bench.csv are reused across 2-4 set-pairs ("Bus", "Car", "Bicycle",
...), so `df[df.group_name == g]` would UNION every occurrence and load an oversized generic side for 26 of the 180
set-pairs.

The selection is gated on the CSV's SCHEMA rather than the config: a CSV without a `difference` column is one
comparison per file (e.g. the `group_name,path` files of the first release), where group_name alone is unique,
and a config that carries a `difference` key anyway must still load it.

Run: python tests/test_load_data_csv.py   (CPU only; the checks on the downloaded web-scraped split run only when
data/pairedimagesets/AD-Diff_Bench.csv exists, see README.md)
"""
import ast
import csv
import os
import shutil
import sys
from typing import Dict, List, Tuple

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
failures, passed = [], []


def load_selector():
    """main.py's REAL _load_data_csv, without importing main.py's dependencies.

    `import main` costs ~74 s because components/ pulls in torch -- absurd for a dataframe
    selection, and slow enough that the test would stop being run. Extracting the function from
    source keeps it fast while still exercising the shipped implementation, so it cannot drift from
    what production calls the way a re-implementation in the test would.
    """
    tree = ast.parse(open(os.path.join(REPO, "main.py")).read())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "_load_data_csv":
            ns = {"pd": pd, "Dict": Dict, "List": List, "Tuple": Tuple}
            exec(compile(ast.Module([node], []), "main.py", "exec"), ns)
            return ns["_load_data_csv"]
    raise AssertionError("_load_data_csv not found in main.py -- was it renamed?")


_load_data_csv = load_selector()
TMP = os.path.join(os.environ.get("TMPDIR", "/tmp"), "adiff-load-data-csv")
shutil.rmtree(TMP, ignore_errors=True)
os.makedirs(TMP, exist_ok=True)


def write_csv(name, header, rows):
    with open(os.path.join(TMP, f"{name}.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


def args(name, g1, g2, **extra):
    return {"root": TMP, "name": name, "group1": g1, "group2": g2, "subset": False, **extra}


def check(label, cond, detail=""):
    print(f"{'ok  ' if cond else 'FAIL'} {label}" + (f"  {detail}" if not cond and detail else ""))
    (passed if cond else failures).append(label)


def expect_raises(label, fn, needle=""):
    try:
        fn()
    except ValueError as exc:
        ok = (not needle) or (needle in str(exc))
        check(label, ok, f"message lacks {needle!r}: {exc}")
        return
    except Exception as exc:                                        # noqa: BLE001
        check(label, False, f"raised {type(exc).__name__}, expected ValueError: {exc}")
        return
    check(label, False, "did not raise")


# ---- 1. the regression: a reused name must not be unioned --------------------------------------
# The fixture MUST reuse a name across two differences; a fixture of unique names passes against the
# broken code and proves nothing. Asserted explicitly at the end of this block.
write_csv("reused", ["group_name", "path", "difference"],
          [("Bus", f"p{i}.jpg", "Advertisement presence (Ads vs No ads)") for i in range(3)]
          + [("Bus with advertisements", f"q{i}.jpg", "Advertisement presence (Ads vs No ads)") for i in range(3)]
          + [("Bus", f"r{i}.jpg", "Door state (Open vs Closed)") for i in range(3)]
          + [("Bus with open doors", f"s{i}.jpg", "Door state (Open vs Closed)") for i in range(3)])

d1, d2, names, _, _ = _load_data_csv(
    args("reused", "Bus with advertisements", "Bus", difference="Advertisement presence (Ads vs No ads)"))
check("reused name: the specific side has its own 3 rows", len(d1) == 3, f"got {len(d1)}")
check("reused name: the REUSED side has 3 rows, not 6", len(d2) == 3, f"got {len(d2)}")
check("reused name: its rows come from THIS pair only",
      {r["path"] for r in d2} == {"p0.jpg", "p1.jpg", "p2.jpg"})
check("reused name: the two sides are equal-sized, so min() truncation is a no-op",
      len(d1) == len(d2))
check("reused name: group_names are echoed in order", names == ["Bus with advertisements", "Bus"])

d1b, d2b, _, _, _ = _load_data_csv(
    args("reused", "Bus with open doors", "Bus", difference="Door state (Open vs Closed)"))
check("reused name: the OTHER pair gets the other 3 rows",
      {r["path"] for r in d2b} == {"r0.jpg", "r1.jpg", "r2.jpg"})

_df = pd.read_csv(os.path.join(TMP, "reused.csv"))
check("reused name: the fixture really does reuse a name across differences -- otherwise this "
      "whole block passes against the broken code",
      _df[_df.group_name == "Bus"].difference.nunique() == 2
      and len(_df[_df.group_name == "Bus"]) == 6)

# ---- 2. a CSV with no difference column: name-only is CORRECT there -----------------------------
write_csv("nopair", ["group_name", "path", "split"],
          [("Night", f"n{i}.jpg", "test") for i in range(4)]
          + [("Day", f"d{i}.jpg", "test") for i in range(5)])
d1, d2, _, _, _ = _load_data_csv(args("nopair", "Night", "Day"))
check("no-difference schema: selects by name alone, which is right -- the file IS one comparison",
      (len(d1), len(d2)) == (4, 5), f"got {(len(d1), len(d2))}")
d1, d2, _, _, _ = _load_data_csv(args("nopair", "Night", "Day", difference="ignored"))
check("no-difference schema: a config that carries a difference anyway does not KeyError (the config "
      "has the key, the CSV lacks the column)",
      (len(d1), len(d2)) == (4, 5))

# ---- 3. fail loud, never fall back --------------------------------------------------------------
expect_raises("a difference-bearing CSV selected WITHOUT a difference raises",
              lambda: _load_data_csv(args("reused", "Bus", "Bus with advertisements")),
              "data.difference is required")
expect_raises("...and the message says regenerate rather than suggesting a fallback",
              lambda: _load_data_csv(args("reused", "Bus", "Bus with advertisements")),
              "regenerate")
expect_raises("a side the CSV does not contain raises rather than returning empty",
              lambda: _load_data_csv(args("reused", "Bus", "No Such Group",
                                          difference="Door state (Open vs Closed)")),
              "does not contain")

# ---- 4. the downloaded web-scraped split -------------------------------------------------------
REAL = os.path.join(REPO, "data", "pairedimagesets", "AD-Diff_Bench.csv")
if not os.path.exists(REAL):
    print("SKIPPED: the checks on the web-scraped split: data/pairedimagesets/AD-Diff_Bench.csv not present")
else:
    real = pd.read_csv(REAL)
    # The guard for the near-miss: two set-pairs share the difference string "Road surface condition (Wet vs Dry)"
    # and the key stays unique only because they chose different group names. If a later pair reuses BOTH, the
    # predicate silently unions again and every other check here still passes. (A re-downloaded split may hold
    # fewer than 100 images per set, see README.md, so only the upper bound is checked.)
    sizes = real.groupby(["difference", "group_name"]).size()
    check(f"KEY UNIQUENESS: 360 (difference, group_name) keys, each one side of at most 100 rows "
          f"({len(sizes)} keys)", len(sizes) == 360 and (sizes <= 100).all(),
          f"{(sizes > 100).sum()} keys have more than 100 rows")
    reused = {n for n, k in real.groupby("group_name")["difference"].nunique().items() if k > 1}
    check(f"the reused-name problem is real in the shipped CSV ({len(reused)} names)",
          len(reused) == 10)
    # and the loader on a genuinely reused name
    name = "Bus"
    diff = real[real.group_name == name].difference.iloc[0]
    partner = [g for g in real[real.difference == diff].group_name.unique() if g != name]
    if partner:
        d1, d2, _, _, _ = _load_data_csv({"root": os.path.dirname(REAL), "name": "AD-Diff_Bench",
                                          "group1": partner[0], "group2": name, "subset": False,
                                          "difference": diff})
        want2 = int(sizes[(diff, name)])
        want1 = int(sizes[(diff, partner[0])])
        check(f"real data: {name!r} under {diff!r} loads its own {want2} rows, not {len(real[real.group_name == name])}",
              len(d2) == want2 < len(real[real.group_name == name]), f"got {len(d2)}")
        check(f"real data: the partner side loads its {want1} rows", len(d1) == want1, f"got {len(d1)}")

shutil.rmtree(TMP, ignore_errors=True)
print()
if failures:
    print(f"FAILED {len(failures)} check(s): {failures}")
    sys.exit(1)
print(f"OK  {len(passed)} checks passed")
