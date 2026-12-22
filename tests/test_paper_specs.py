"""The paper's sweep specs (sweeps/specs/): every file parses, follows the documented layout, and resolves its paths.

Run: python tests/test_paper_specs.py   (CPU only; no server, no benchmark data: path resolution is checked on a temporary
     benchmark tree)

What must hold:
  * every sweeps/specs/**/*.yaml parses, uses only SweepSpec's keys and has the documented ones; `key` equals the file stem
    and is unique; `run_name` equals `key`; `project_name` is AD-Diff_Bench;
  * `base_config` is one of the arms under configs/arms/ and the file name starts with that arm's name; a declared
    `difference_mode` is one the arm implements;
  * `bench_root` (and `rng_base_bench_root`) are relative paths; ad_datasets roots lie in the benchmark's
    metadata_filtered / clip_filtered / clip_filtered_null trees, pairedimagesets roots under data/pairedimagesets/;
  * `root_seed` is 20261118 / 20261119 / 20261120, matching the file name's -seed1 / -seed2 / -seed3;
  * sweeps.sweep_enum resolves a relative ad_datasets bench_root against data_dir.json's config_dir (null -> <repo>/configs,
    relative -> under the repository, `~` expanded), leaves absolute paths and pairedimagesets roots alone, and the
    enumeration finds the configs of a relative bench_root under that directory.
"""
import glob
import json
import os
import re
import shutil
import sys
import tempfile

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)

from components import difference_modes as DM  # noqa: E402
from sweeps import sweep_enum as E  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


SPEC_DIR = os.path.join(REPO, "sweeps", "specs")
SEEDS = {1: 20261118, 2: 20261119, 3: 20261120}
SECTIONS = ("concentration_purity", "context_ablation", "main_table", "multi_difference", "no_difference",
            "proprietary_models", "selection_ablation")
FIELDS = {f.name for f in E.dataclasses.fields(E.SweepSpec)} - {"spec_path"}
REQUIRED = {"kind", "key", "run_name", "project_name", "bench_root", "base_config", "root_seed", "purity", "expected"}
AD_TREES = ("metadata_filtered/", "clip_filtered/", "clip_filtered_null/")
ARMS = {os.path.relpath(p, REPO) for p in glob.glob(os.path.join(REPO, "configs", "arms", "**", "*.yaml"), recursive=True)}

files = sorted(glob.glob(os.path.join(SPEC_DIR, "**", "*.yaml"), recursive=True))
check("there are specs, in the seven documented directories only",
      len(files) > 100 and {os.path.relpath(f, SPEC_DIR).split(os.sep)[0] for f in files} == set(SECTIONS))
check("no spec lies directly in sweeps/specs/", not glob.glob(os.path.join(SPEC_DIR, "*.yaml")))

specs, problems = {}, []
for f in files:
    rel = os.path.relpath(f, SPEC_DIR)
    try:
        d = yaml.safe_load(open(f))
    except yaml.YAMLError as ex:
        problems.append(f"{rel}: does not parse ({ex})")
        continue
    if not isinstance(d, dict):
        problems.append(f"{rel}: not a mapping")
        continue
    specs[rel] = d
check("every spec parses to a mapping", not problems and len(specs) == len(files))


def bad(pred):
    return sorted(rel for rel, d in specs.items() if not pred(rel, d))


check("every spec uses only SweepSpec's keys", bad(lambda r, d: set(d) <= FIELDS) == [])
check("every spec has the documented keys (kind, key, run_name, project_name, bench_root, base_config, root_seed, purity, "
      "expected), and ad_datasets specs a concentration",
      bad(lambda r, d: REQUIRED <= set(d) and (d["kind"] != "ad_datasets" or "concentration" in d)) == [])
check("kind is ad_datasets or pairedimagesets", bad(lambda r, d: d["kind"] in E.KINDS) == [])
check("key equals the file stem", bad(lambda r, d: d["key"] == os.path.basename(r)[:-5]) == [])
keys = [d["key"] for d in specs.values()]
check("keys are unique across all directories", len(keys) == len(set(keys)))
check("keys use only the store-directory characters", bad(lambda r, d: not E._KEY_BAD.search(d["key"])) == [])
check("run_name equals key", bad(lambda r, d: d["run_name"] == d["key"]) == [])
check("project_name is AD-Diff_Bench", bad(lambda r, d: d["project_name"] == "AD-Diff_Bench") == [])
check("expected is a positive config count", bad(lambda r, d: isinstance(d["expected"], int) and d["expected"] > 0) == [])
check("purity lies in [0.5, 1]", bad(lambda r, d: 0.5 <= float(d["purity"]) <= 1.0) == [])
check("concentration lies in (0, 1]", bad(lambda r, d: "concentration" not in d or 0 < float(d["concentration"]) <= 1.0) == [])

check("base_config is an existing arm under configs/arms/", bad(lambda r, d: d["base_config"] in ARMS) == [])
check("the file name starts with the arm's name", bad(lambda r, d: d["key"].startswith(os.path.basename(d["base_config"])[:-5] + "-")) == [])
arm_modes = {a: (yaml.safe_load(open(a)) or {}).get(DM.ARM_MODES_KEY, ["single"]) for a in ARMS}
check("a declared difference_mode is a mode and one the arm implements",
      bad(lambda r, d: "difference_mode" not in d or (d["difference_mode"] in DM.MODES
                                                      and d["difference_mode"] in arm_modes[d["base_config"]])) == [])
check("the no-difference specs run in null mode, the multiple-differences specs in multi mode",
      bad(lambda r, d: not r.startswith("no_difference/") or d.get("difference_mode") == "null") == []
      and bad(lambda r, d: not r.startswith("multi_difference/") or d.get("difference_mode") == "multi") == [])


def relative(p):
    return isinstance(p, str) and p and not os.path.isabs(p) and not p.startswith("~") and ".." not in p.split("/")


check("bench_root is a relative path (no absolute path, no ~, no ..)", bad(lambda r, d: relative(d["bench_root"])) == [])
check("rng_base_bench_root, where set, is relative and on an ad_datasets spec",
      bad(lambda r, d: "rng_base_bench_root" not in d or (relative(d["rng_base_bench_root"]) and d["kind"] == "ad_datasets")) == [])
check("ad_datasets roots lie in the benchmark's metadata_filtered / clip_filtered / clip_filtered_null trees",
      bad(lambda r, d: d["kind"] != "ad_datasets" or d["bench_root"].startswith(AD_TREES)) == [])
check("pairedimagesets roots lie under data/pairedimagesets/AD-Diff_Bench",
      bad(lambda r, d: d["kind"] != "pairedimagesets" or d["bench_root"].startswith("data/pairedimagesets/AD-Diff_Bench")) == [])
check("no absolute or home-relative path anywhere in a spec",
      bad(lambda r, d: not any(isinstance(v, str) and v.startswith(("/", "~")) for v in d.values())) == [])


def seed_of(rel):
    m = re.search(r"-seed(\d)\.yaml$", rel)
    return int(m.group(1)) if m else None


check("root_seed is 20261118 / 20261119 / 20261120", bad(lambda r, d: d["root_seed"] in SEEDS.values()) == [])
check("the file name ends in -seed1 / -seed2 / -seed3 and matches root_seed", bad(lambda r, d: SEEDS.get(seed_of(r)) == d["root_seed"]) == [])

# Every spec loads through SweepSpec.load (the driver's own validation). check_data=False: the web-scraped split's csv
# is downloaded separately and need not exist for this test.
load_errors = []
for rel in specs:
    try:
        s = E.SweepSpec.load(os.path.join(SPEC_DIR, rel), check_data=False)
    except Exception as ex:  # noqa: BLE001 -- collected and reported below
        load_errors.append(f"{rel}: {type(ex).__name__}: {ex}")
        continue
    if s.kind == "ad_datasets" and not s.bench_root.startswith(os.path.join(E.benchmark_config_dir(), "")):
        load_errors.append(f"{rel}: bench_root {s.bench_root} not under {E.benchmark_config_dir()}")
for line in load_errors[:5]:
    print("  ", line)
check("every spec loads with SweepSpec.load, and its ad_datasets bench_root resolves under the benchmark config directory",
      not load_errors)

# ---- path resolution against data_dir.json's config_dir (a temporary repository root) --------------------------------
TMP = tempfile.mkdtemp(prefix="paper-specs-test-")
real_repo = E.REPO
try:
    fake_repo = os.path.join(TMP, "repo")
    os.makedirs(fake_repo)

    def set_config_dir(value):
        with open(os.path.join(fake_repo, "data_dir.json"), "w") as fh:
            json.dump({"ad_data_dir": None, "config_dir": value, "sweep_validity_warnings_log": None}, fh)

    E.REPO = fake_repo
    rel = "metadata_filtered/splits_with_ground_truth/x/concentration_1_0"
    set_config_dir(None)
    check("config_dir null: a relative ad_datasets root resolves under <repo>/configs",
          E.benchmark_config_dir() == os.path.join(fake_repo, "configs")
          and E.resolve_bench_path("ad_datasets", rel) == os.path.join(fake_repo, "configs", rel))
    set_config_dir("bench/configs")
    check("config_dir relative: resolved under the repository root",
          E.resolve_bench_path("ad_datasets", rel) == os.path.join(fake_repo, "bench", "configs", rel))
    bench_cfg = os.path.join(TMP, "benchmark", "configs")
    set_config_dir(bench_cfg)
    check("config_dir absolute: a relative ad_datasets root resolves under it",
          E.resolve_bench_path("ad_datasets", rel) == os.path.join(bench_cfg, rel))
    check("an absolute bench_root and None are returned unchanged",
          E.resolve_bench_path("ad_datasets", "/data/bench/configs/x") == "/data/bench/configs/x"
          and E.resolve_bench_path("ad_datasets", None) is None)
    check("a pairedimagesets root stays relative to the repository root",
          E.resolve_bench_path("pairedimagesets", "data/pairedimagesets/AD-Diff_Bench") == "data/pairedimagesets/AD-Diff_Bench")
    set_config_dir("~/bench-configs")
    check("config_dir with ~ is expanded", E.benchmark_config_dir() == os.path.expanduser("~/bench-configs"))
    check("normalised: ./ and a trailing / do not change the resolved root",
          E.resolve_bench_path("ad_datasets", "./" + rel + "/") == os.path.join(os.path.expanduser("~/bench-configs"), rel))

    # a tiny benchmark tree under the absolute config_dir, enumerated from a spec with a relative bench_root
    set_config_dir(bench_cfg)
    tree = os.path.join(bench_cfg, rel)
    for parent in ("kitti/car", "nuimages/pedestrian"):
        os.makedirs(os.path.join(tree, parent))
        with open(os.path.join(tree, parent, "pair.yaml"), "w") as fh:
            yaml.safe_dump({"data": {"mode": "jsons", "group1": "a", "group2": "b"}}, fh)
    spec_file = os.path.join(TMP, "spec.yaml")
    with open(spec_file, "w") as fh:
        yaml.safe_dump({"kind": "ad_datasets", "key": "fixture-seed1", "run_name": "fixture-seed1", "project_name": "AD-Diff_Bench",
                        "bench_root": rel, "base_config": "configs/arms/two_stage_image_based.yaml", "purity": 1.0,
                        "concentration": 1.0, "root_seed": 20261118, "expected": 2}, fh)
    s = E.SweepSpec.load(spec_file)
    en = E.enumerate_configs(s)
    check("a spec with a relative bench_root enumerates the configs of the tree under config_dir, in sorted order",
          s.bench_root == tree and [e["cfg_path"] for e in en["entries"]]
          == [os.path.join(tree, "kitti/car/pair.yaml"), os.path.join(tree, "nuimages/pedestrian/pair.yaml")]
          and [e["index"] for e in en["entries"]] == [0, 1])
    shutil.rmtree(os.path.join(bench_cfg, "metadata_filtered"))
    try:
        E.enumerate_configs(E.SweepSpec.load(spec_file))
        check("a relative bench_root that is missing under config_dir is refused, naming the config directory", False)
    except FileNotFoundError as ex:
        check("a relative bench_root that is missing under config_dir is refused, naming the config directory", bench_cfg in str(ex))
finally:
    E.REPO = real_repo
    shutil.rmtree(TMP, ignore_errors=True)

print(f"OK  {len(PASSED)} checks passed")
