#!/usr/bin/env python
"""csv mode fails fast on a side whose images are not on disk (main._require_csv_images_exist).

Without the check a csv benchmark (e.g. the web-scraped split) hands its paths straight to the proposer, where a
missing file surfaces per image as a read error that a retry-on-transient-I/O path cannot tell from a flaky
filesystem.

THE TEST THAT MATTERS HERE IS THE MATRIX, not the missing-file case. The obvious implementation -- reuse
main._existing_paths -- resolves a relative path through abs_path(), i.e. against data_dir.json's `ad_data_dir`.
AD-Diff_Bench.csv's paths are RELATIVE (`data/pairedimagesets/AD-Diff_Bench/easy/0_1/0.jpg`) and every consumer opens
them as-is, relative to the working directory, so that implementation would abort EVERY web-scraped run with a false
"missing" -- while passing any test written against a csv with absolute paths. Hence one case per path layout.

Functions are extracted from main.py's AST (as tests/test_load_data_csv.py does): `import main` pulls in torch, which
is slow for a directory listing.

Run: python tests/test_csv_images_exist.py   (CPU only; fixtures in a temp dir; the downloaded web-scraped split,
data/pairedimagesets/AD-Diff_Bench.csv, is checked too when it exists)
"""
import ast
import logging
import os
import shutil
import sys
import tempfile
from typing import Dict, List, Optional, Set, Tuple

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
from serve import dir_listing  # noqa: E402  (_dir_contents lists through it; stdlib only)
PASSED = []


def check(name, cond, detail=""):
    assert cond, f"FAIL: {name} {detail}"
    PASSED.append(name)


def load_from_main(*names):
    """The SHIPPED implementations, by name, without importing main.py."""
    tree = ast.parse(open(os.path.join(REPO, "main.py")).read())
    want = set(names)
    body = [n for n in tree.body
            if (isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in want)
            or (isinstance(n, ast.AnnAssign) and getattr(n.target, "id", None) in want)]
    found = {getattr(n, "name", None) or n.target.id for n in body}
    assert found == want, f"not found in main.py (renamed?): {sorted(want - found)}"
    ns = {"pd": pd, "os": os, "logging": logging, "Dict": Dict, "List": List, "Optional": Optional,
          "Set": Set, "Tuple": Tuple, "dir_listing": dir_listing}
    exec(compile(ast.Module(body, []), "main.py", "exec"), ns)
    return ns


NS = load_from_main("_load_data_csv", "_require_csv_images_exist", "_dir_contents",
                    "_DIR_LISTING_CACHE", "MissingImagesError")
_load_data_csv = NS["_load_data_csv"]
_require = NS["_require_csv_images_exist"]
MissingImagesError = NS["MissingImagesError"]

TMP = os.path.realpath(tempfile.mkdtemp(prefix="adiff-csv-images-exist-"))
os.makedirs(os.path.join(TMP, "imgs"))


def fresh_listing_cache():
    """_dir_contents caches per process, which is right for a run and wrong between test cases that
    add or remove files in the same directory."""
    NS["_DIR_LISTING_CACHE"].clear()
    dir_listing._PROCESS.clear()             # the shared listing layer under it


def touch(rel):
    p = os.path.join(TMP, rel)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, "w").close()
    return p


def raises(fn):
    try:
        fn()
    except MissingImagesError as e:
        return str(e)
    return None


# ---- 1. synthetic: the behaviour itself ---------------------------------------------------------
A = [{"group_name": "A", "path": touch(f"imgs/a{i}.jpg")} for i in range(3)]
B = [{"group_name": "B", "path": touch(f"imgs/b{i}.jpg")} for i in range(3)]
ARGS = {"root": "/some/root", "name": "pairX", "group1": "A", "group2": "B"}

fresh_listing_cache()
d1, d2 = _require(A, B, ARGS)
check("every file present: both sides come back UNCHANGED -- same records, same order",
      d1 == A and d2 == B and [r["path"] for r in d1] == [r["path"] for r in A])

os.remove(A[1]["path"])
fresh_listing_cache()
msg = raises(lambda: _require(A, B, ARGS))
check("one missing file on group 1 raises MissingImagesError", msg is not None)
check("... naming the csv, the side, the count and the file",
      all(s in msg for s in ("/some/root/pairX.csv", "data.group1='A'", "1/3", "a1.jpg")), msg)
check("... and how a relative path is resolved, since that is what an operator needs to debug it",
      os.getcwd() in msg)
check("... and the opt-in by its flag name", "--ignore-missing-images" in msg)

fresh_listing_cache()
d1, d2 = _require(A, B, dict(ARGS, ignore_missing_images=True))
check("--ignore-missing-images: the missing record is dropped, order preserved, other side untouched",
      [os.path.basename(r["path"]) for r in d1] == ["a0.jpg", "a2.jpg"] and d2 == B)

gone = [{"group_name": "A", "path": os.path.join(TMP, "no_such_dir", f"x{i}.jpg")} for i in range(2)]
fresh_listing_cache()
msg = raises(lambda: _require(gone, B, ARGS))
check("a side whose DIRECTORY does not exist is all missing (2/2), not a crash",
      msg is not None and "2/2" in msg)

# symlinks: the one place a directory listing and os.path.exists can disagree
os.symlink(B[0]["path"], os.path.join(TMP, "imgs", "good_link.jpg"))
os.symlink(os.path.join(TMP, "imgs", "nowhere.jpg"), os.path.join(TMP, "imgs", "broken_link.jpg"))
L = [{"group_name": "A", "path": os.path.join(TMP, "imgs", n)} for n in ("good_link.jpg", "a0.jpg")]
fresh_listing_cache()
d1, _ = _require(L, B, ARGS)
check("a symlink to an existing file counts as present", d1 == L)
L.append({"group_name": "A", "path": os.path.join(TMP, "imgs", "broken_link.jpg")})
fresh_listing_cache()
msg = raises(lambda: _require(L, B, ARGS))
check("a BROKEN symlink counts as missing -- its name is in the listing, but no consumer could open it",
      msg is not None and "1/3" in msg and "broken_link.jpg" in msg)

# ---- 2. relative paths resolve against the WORKING DIRECTORY, as every consumer opens them --------
rel = [{"group_name": "A", "path": "imgs/a0.jpg"}, {"group_name": "A", "path": "imgs/a2.jpg"}]
cwd0 = os.getcwd()
try:
    os.chdir(TMP)
    fresh_listing_cache()
    d1, _ = _require(rel, B, ARGS)
    check("a RELATIVE path is found when the working directory is the one it is relative to", d1 == rel)
    os.chdir(os.path.join(TMP, "imgs"))
    fresh_listing_cache()
    check("... and is MISSING from any other working directory -- i.e. resolution is cwd-relative, "
          "exactly like Image.open(item['path']), and not abs_path()'s data_dir-relative",
          raises(lambda: _require(rel, B, ARGS)) is not None)
finally:
    os.chdir(cwd0)

# ---- 3. THE MATRIX: one pair per csv path layout must load WITHOUT a false 'missing' ----------
def write_csv(root, name, rows, difference=True):
    os.makedirs(root, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(root, f"{name}.csv"), index=False,
                              columns=["group_name", "path"] + (["difference"] if difference else []))


# (a) the web-scraped split's layout: RELATIVE paths, opened from the repository root (the working directory of
# every run); a `difference` column. Built under a fake repository root in the temp dir.
WEB_CWD = os.path.join(TMP, "repo")
web_rows = []
for side, n in ((1, 100), (2, 97)):
    for j in range(n):
        rel_p = f"data/pairedimagesets/AD-Diff_Bench/easy/0_{side}/{j}.jpg"
        touch(os.path.join("repo", rel_p))
        web_rows.append({"group_name": f"set{side}", "path": rel_p, "difference": "Age group (Children vs Elderly)"})
write_csv(os.path.join(WEB_CWD, "data", "pairedimagesets"), "AD-Diff_Bench", web_rows)
# (b) absolute paths into one large image directory that holds many more files than a side names
BIG = os.path.join(TMP, "big_dir")
os.makedirs(BIG)
for j in range(3000):
    open(os.path.join(BIG, f"{j:06d}.jpg"), "w").close()
abs_rows = ([{"group_name": "boat", "path": os.path.join(BIG, f"{j:06d}.jpg")} for j in range(0, 2710)]
            + [{"group_name": "dog", "path": os.path.join(BIG, f"{j:06d}.jpg")} for j in range(187, 3000)])
write_csv(os.path.join(TMP, "abs_csv"), "boat--dog", abs_rows, difference=False)

MATRIX = [
    ("web-scraped layout (RELATIVE paths -- the case a data_dir-relative check aborts)", WEB_CWD,
     {"root": os.path.join(WEB_CWD, "data", "pairedimagesets"), "name": "AD-Diff_Bench", "group1": "set1",
      "group2": "set2", "difference": "Age group (Children vs Elderly)", "subset": False}, 100, 97),
    ("absolute paths into one 3000-file directory", TMP,
     {"root": os.path.join(TMP, "abs_csv"), "name": "boat--dog", "group1": "boat", "group2": "dog", "subset": False},
     2710, 2813),
]
REAL = os.path.join(REPO, "data", "pairedimagesets", "AD-Diff_Bench.csv")
if os.path.exists(REAL):
    _real = pd.read_csv(REAL)
    _diff = _real.difference.iloc[0]
    _g = list(_real[_real.difference == _diff].group_name.unique())
    _sz = _real.groupby(["difference", "group_name"]).size()
    MATRIX.append(("the downloaded web-scraped split", REPO,
                   {"root": os.path.dirname(REAL), "name": "AD-Diff_Bench", "group1": _g[0], "group2": _g[1],
                    "difference": _diff, "subset": False}, int(_sz[(_diff, _g[0])]), int(_sz[(_diff, _g[1])])))
else:
    print(f"SKIPPED: the matrix row of the downloaded web-scraped split ({REAL} not present)")
for label, cwd, a, n1, n2 in MATRIX:
    os.chdir(cwd)
    s1, s2, _names, _, _ = _load_data_csv(a)
    fresh_listing_cache()
    msg = raises(lambda: _require(s1, s2, a))
    check(f"matrix: {label} loads with NO false 'missing'", msg is None, msg or "")
    fresh_listing_cache()
    d1, d2 = _require(s1, s2, a)
    check(f"matrix: {label} keeps whole sides ({n1}/{n2})", (len(d1), len(d2)) == (n1, n2),
          f"got {len(d1)}/{len(d2)}")
os.chdir(cwd0)
os.remove(os.path.join(WEB_CWD, "data/pairedimagesets/AD-Diff_Bench/easy/0_2/5.jpg"))
os.chdir(WEB_CWD)
fresh_listing_cache()
a = MATRIX[0][2]
s1, s2, _names, _, _ = _load_data_csv(a)
msg = raises(lambda: _require(s1, s2, a))
check("matrix: the web-scraped layout with one image deleted -> raises naming 1/97 and the file",
      msg is not None and "1/97" in msg and "0_2/5.jpg" in msg, msg or "")
os.chdir(cwd0)

# ---- 4. the selector stays PURE ------------------------------------------------------------------
# tests/test_load_data_csv.py runs _load_data_csv with nothing but pandas in scope; the existence
# check must therefore live in load_data(), not inside the selector.
src = open(os.path.join(REPO, "main.py")).read()
sel = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "_load_data_csv")
called = {n.func.id for n in ast.walk(sel) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
check("_load_data_csv does not call the existence check (it stays extractable on its own)",
      "_require_csv_images_exist" not in called)
ld = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "load_data")
called = {n.func.id for n in ast.walk(ld) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
check("load_data() is what calls it", "_require_csv_images_exist" in called)

os.chdir(cwd0)
shutil.rmtree(TMP, ignore_errors=True)
print(f"\nOK  {len(PASSED)} checks passed  ({len(MATRIX)} path layouts in the matrix)")
for n in PASSED:
    print(f"  - {n}")
