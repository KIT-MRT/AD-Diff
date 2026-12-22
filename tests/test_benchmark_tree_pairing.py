#!/usr/bin/env python
"""A config from one benchmark tree must not run against another tree's data root (main.check_benchmark_tree_pairing).

check_benchmark_version compares only the version STRING, so two different trees both stamped with the same version
are indistinguishable to it. Worse, for CLIP-filtered configs it cannot fire at all: they declare no
benchmark_version, so the `declared is None and reads_annotation and stamped is not None` branch never reaches them.

Comparing a spec hash cannot fire either: the data root's stamp carries one (sets.yaml + pairs.yaml hashes) but no
config declares one, so there is no second side. What the stamp DOES carry is `config_root` -- the absolute config
tree it was generated with -- and that is comparable against the config actually being run, for CLIP-filtered and
annotation-filtered configs alike.

Run: python tests/test_benchmark_tree_pairing.py   (CPU only; two toy trees in a temp dir)
"""
import ast
import json
import os
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


# load the two functions without importing main (torch)
ns = {"os": os, "json": json, "Dict": dict,
      "BENCHMARK_STAMP_REL": os.path.join("metadata_filtered", "splits_with_ground_truth",
                                          "BENCHMARK.json")}
SRC = open(os.path.join(REPO, "main.py")).read()
for n in ast.parse(SRC).body:
    if isinstance(n, ast.FunctionDef) and n.name in ("stamped_benchmark_root",
                                                     "check_benchmark_tree_pairing"):
        exec(compile(ast.Module([n], []), "main.py", "exec"), ns)
pair = ns["check_benchmark_tree_pairing"]
root_of = ns["stamped_benchmark_root"]

# the call site must pass the variable that EXISTS there (`data_root` is not a local of that function)
check("the call site passes data_dir, the variable that exists there",
      "check_benchmark_tree_pairing(args, data_dir, cfg_path)" in SRC)
check("...and it runs right after the version check, before any work",
      SRC.index("check_benchmark_version(args, data_dir, cfg_path)")
      < SRC.index("check_benchmark_tree_pairing(args, data_dir, cfg_path)"))

# ---- two toy trees: A (the data root's own config tree) and B (another tree of the same version) --------
TMP = os.path.realpath(tempfile.mkdtemp(prefix="adiff-tree-pairing-"))
J = os.path.join
CA, CB = J(TMP, "treeA", "configs"), J(TMP, "treeB", "configs")
DR = J(TMP, "treeA", "ad-datasets")
for root in (CA, CB):
    for sub in ("metadata_filtered", "clip_filtered/patches_no_padding"):
        os.makedirs(J(root, sub))
os.makedirs(J(DR, "metadata_filtered", "splits_with_ground_truth"))
with open(J(DR, ns["BENCHMARK_STAMP_REL"]), "w") as f:
    json.dump({"benchmark_version": "0.8.1", "config_root": CA}, f)
CLONE = J(TMP, "clone", "configs")                    # a repository's configs/ whose split dirs link into tree B
os.makedirs(CLONE)
os.symlink(J(CB, "metadata_filtered"), J(CLONE, "metadata_filtered"))
os.symlink(J(CB, "clip_filtered"), J(CLONE, "clip_filtered"))
LINK_A = J(TMP, "linkA")                               # a symlink INTO the right tree resolves there
os.symlink(CA, LINK_A)

want = root_of(DR)
check("the stamp records a config_root", want == CA)
for label, cfg, ok in (
        ("an annotation-filtered config of the stamped tree", J(CA, "metadata_filtered", "x.yaml"), True),
        ("a CLIP-filtered config of the stamped tree", J(CA, "clip_filtered", "patches_no_padding", "x.yaml"), True),
        ("the config_root itself", CA, True),
        ("a config of the stamped tree reached through a symlink", J(LINK_A, "metadata_filtered", "x.yaml"), True),
        ("a CLIP-filtered config of ANOTHER tree -- the case the version check CANNOT see",
         J(CB, "clip_filtered", "x.yaml"), False),
        ("an annotation-filtered config of another tree", J(CB, "metadata_filtered", "x.yaml"), False),
        ("a sibling directory sharing the config_root's name as a prefix", CA + "_old/metadata_filtered/x.yaml", False)):
    try:
        pair({"data": {"group1_dir": "metadata_filtered/x.json"}}, DR, cfg)
        check(f"{label} is accepted", ok)
    except ValueError as exc:
        check(f"{label} is refused", not ok)
        if not ok:
            check(f"{label}: the message names the tree to use", want in str(exc))

check("an unstamped (v0.1) data root is left alone -- nothing to compare, and refusing it would "
      "break every legitimate older tree",
      pair({"data": {"group1_dir": "metadata_filtered/x.json"}}, "/nonexistent-data-root", "/some/config.yaml") is None)
check("a run with no cfg_path is left alone",
      pair({"data": {"group1_dir": "metadata_filtered/x.json"}}, DR, "") is None)

# ---- ONE CASE PER BENCHMARK LAYOUT ----------------------------------------------------------------
# The guard is scoped the way check_benchmark_version scopes itself: on the CONFIG'S OWN data paths, so it stays silent
# on datasets the AD-Diff Bench stamp does not describe (csv benchmarks, custom datasets with configs elsewhere). An
# unscoped guard, keyed only on the data root's stamp and on cfg_path, would refuse every such run at config 0.
for _label, _args, _cfg, _expect in (
        ("a csv benchmark with its own config tree", {"data": {"mode": "csv", "root": "/data/other_csv", "name": "pair_1"}},
         "/data/other_bench/configs/pair_1/x.yaml", "pass"),
        ("web split", {"data": {"mode": "csv", "name": "AD-Diff_Bench"}}, "", "pass"),
        ("annotation-filtered, correct tree", {"data": {"group1_dir": "metadata_filtered/splits/x.json"}},
         J(CA, "metadata_filtered", "x.yaml"), "pass"),
        ("CLIP-filtered, correct tree", {"data": {"group1_dir": "clip_filtered/patches/x.json"}},
         J(CA, "clip_filtered", "x.yaml"), "pass"),
        ("annotation-filtered through a repository symlink into another tree",
         {"data": {"group1_dir": "metadata_filtered/splits/x.json"}}, J(CLONE, "metadata_filtered", "x.yaml"), "raise"),
        ("CLIP-filtered through a repository symlink into another tree",
         {"data": {"group1_dir": "clip_filtered/patches/x.json"}}, J(CLONE, "clip_filtered", "x.yaml"), "raise")):
    try:
        pair(_args, DR, _cfg)
        _got = "pass"
    except ValueError:
        _got = "raise"
    check(f"BENCHMARK LAYOUT {_label} -> {_expect}", _got == _expect)
check("the guard is scoped on the CONFIG's own data paths, like check_benchmark_version",
      'startswith(("metadata_filtered/", "clip_filtered/"))' in SRC)
check("the error names the moved-tree case -- config_root is an absolute path, and a moved tree keeps the old one",
      "has moved, that stamped config_root is stale" in SRC)

import shutil  # noqa: E402
shutil.rmtree(TMP, ignore_errors=True)
print(f"\nOK  {len(PASSED)} checks passed")
