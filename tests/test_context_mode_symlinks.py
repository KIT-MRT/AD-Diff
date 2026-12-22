#!/usr/bin/env python
"""A bench-root reached through a symlink must infer the same context_mode as the direct path.

`infer_context_mode_from_path` is a SUBSTRING test, and AD-Diff Bench carries its own compatibility symlinks:

    splits_with_ground_truth/concentration_0_125 -> patches_no_padding/concentration_0_125

so a path through one would hide the convention token and infer None. Two silent consequences:

  * context_mode falls back to the arm's default (e.g. red_bbox) on patches that are actually un-enlarged no_context
    crops;
  * main.py sets `context_mode_is_benchmark_patch = (inference is not None)`, so it goes FALSE and get_context_prompt
    serves the WEB SPLIT's "full_image" prompt register to a run over object-centred crops.

And the same symlinks make a bare-parent bench-root reach each config file TWICE (735 paths for 636 files on an
earlier annotation-filtered tree, i.e. 99 set-pairs run twice), re-weighting them in every mean over that sweep
while each individual run looks fine.

Run: python tests/test_context_mode_symlinks.py   (CPU only; a synthetic tree in a temp dir)
"""
import ast
import glob
import os
import shutil
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


def load_infer():
    """main.py's real infer_context_mode_from_path, without importing main (torch, ~74 s)."""
    tree = ast.parse(open(os.path.join(REPO, "main.py")).read())
    ns = {"os": os}
    for n in tree.body:
        if isinstance(n, ast.FunctionDef) and n.name == "infer_context_mode_from_path":
            exec(compile(ast.Module([n], []), "main.py", "exec"), ns)
            return ns["infer_context_mode_from_path"]
    raise AssertionError("infer_context_mode_from_path not found -- renamed?")


infer = load_infer()
TMP = tempfile.mkdtemp(prefix="adiff-ctxmode-symlink-")

# A miniature of the real layout: the convention dir, plus a sibling symlink that hides the token.
real = os.path.join(TMP, "splits_with_ground_truth", "patches_no_padding", "concentration_0_125")
os.makedirs(real, exist_ok=True)
open(os.path.join(real, "pair.yaml"), "w").write("data: {}\n")
link = os.path.join(TMP, "splits_with_ground_truth", "concentration_0_125")
os.symlink(os.path.join("patches_no_padding", "concentration_0_125"), link)

# ---- 1. the inference agrees through either path ----------------------------------------------
check("the direct path infers no_context", infer(real) == "no_context")
check("the SYMLINKED path infers the same thing -- it inferred None before the realpath",
      infer(link) == "no_context")
check("...so is_benchmark_patch (main.py: inference is not None) stays True through the "
      "symlink, and the prompt register does not silently become the web split's full_image",
      (infer(link) is not None) is True)

# the padded conventions still work, and realpath never INVENTS a token
pad = os.path.join(TMP, "patches_with_padding", "pad0-5_clip_bbox255-0-0_thickness5")
os.makedirs(pad, exist_ok=True)
check("a red_bbox path still infers red_bbox", infer(pad) == "red_bbox")
cen = os.path.join(TMP, "patches_with_padding", "pad0-5_plain")
os.makedirs(cen, exist_ok=True)
check("a centered path still infers centered", infer(cen) == "centered")
other = os.path.join(TMP, "web_like")
os.makedirs(other, exist_ok=True)
check("a path that genuinely does not follow the convention still infers None", infer(other) is None)
check("a NON-EXISTENT path is still handled (realpath is only applied when it exists)",
      infer("/nonexistent/patches_no_padding/x") == "no_context")
check("the empty path is still None", infer("") is None)

# ---- 2. the glob dedups by real path ------------------------------------------------------------
def dedup(bench_root):
    raw = glob.glob(f"{bench_root}/**/*.yaml", recursive=True)
    seen, out = set(), []
    for y in sorted(raw):
        r = os.path.realpath(y)
        if r in seen:
            continue
        seen.add(r)
        out.append(y)
    return len(raw), out


parent = os.path.join(TMP, "splits_with_ground_truth")
raw, out = dedup(parent)
check(f"the bare parent reaches the same file twice through the symlink (raw={raw})", raw == 2)
check("dedup by real path collapses it to one", len(out) == 1)
check("the surviving path is a real one that exists", os.path.exists(out[0]))

src = open(os.path.join(REPO, "sweeps", "sweep_ad_datasets.py")).read()
check("sweep_ad_datasets dedups the glob by realpath", "os.path.realpath(y)" in src)
check("...and reports how many it dropped, rather than silently shrinking the sweep",
      "duplicate path(s) dropped" in src)
check("...and sorts on the path so run ORDER is unchanged when there are no duplicates -- "
      "comparison_count_for_rng is the sweep index, so reordering would change which seed each "
      "config draws", "for y in sorted(yaml_list):" in src)

shutil.rmtree(TMP, ignore_errors=True)
print(f"\nOK  {len(PASSED)} checks passed")
