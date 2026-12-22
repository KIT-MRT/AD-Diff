"""Integration of the multi-difference and no-difference sub-splits of AD-Diff Bench into
the data plumbing: patch views, caption pre-filling, sweep enumeration and sub-split checks (the judge
and the difference modes are tested elsewhere).

Run: python tests/test_null_multi_integration.py   (CPU only, no server, no benchmark data: toy trees in a temp dir)
What must hold:
  * components.patch_views.config_sets lists every set of a config, a multi-difference config's sub-targets
    (data.group1_dirs) included, and refuses the shapes main._load_data_jsons_multi refuses;
  * config_patch_variant and ViewResolver see the sub-target sets (a loop over group1_dir / group2_dir /
    dilution_dataset alone would skip them silently);
  * tools/precompute_captions.py pre-fills a multi-difference config's sub-target images;
  * sweeps/sweep_enum.py seeds a dilution null with its BASE run's position in rng_base_bench_root's enumeration and writes
    the rng_base marker main.check_null_difference_run requires (docs/sweep_driver.md), with every fail-fast case
    of the spec; trees without dilution nulls are flattened exactly as before;
  * sweeps/sweep_ad_datasets.py refuses a dilution-null tree up front;
  * the web null keys are forwarded into the generated data block, and a line key that is neither forwarded nor known is
    refused (sweep_enum and the web script both call sweeps.sweep_enum.check_line_keys);
  * a sweep covers one sub-split only.
"""
import json
import os
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)

import yaml  # noqa: E402

from components import patch_views as PV  # noqa: E402

PASSED = []
TMP = tempfile.mkdtemp(prefix="null_multi_integration_")
# never touch a real cache: a throwaway LMDB delta, as tests/test_precompute_captions.py does (before main is imported)
os.environ.pop("AD_DIFF_CACHE_ROOT", None)
os.environ.pop("AD_DIFF_CACHE_BACKEND", None)
os.environ["AD_DIFF_CACHE_DELTA"] = os.path.join(TMP, "delta")


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


def raises(fn, exc=Exception, text=None):
    try:
        fn()
    except exc as e:
        return text is None or text in str(e)
    return False


# ---- 1. config_sets ----------------------------------------------------------------------------------------------------
single = {"group1_dir": "a.json", "group2_dir": "b.json", "dilution_dataset": "d.json"}
multi = {"group1_dirs": ["s1.idxset.json", "s2.idxset.json", "s3.idxset.json"], "group2_dir": "b.idxset.json"}
check("config_sets: a single-difference config lists group1_dir, group2_dir, dilution_dataset in that order",
      PV.config_sets(single) == [("group1_dir", "a.json"), ("group2_dir", "b.json"), ("dilution_dataset", "d.json")])
check("config_sets: a multi-difference config lists each sub-target (group1_dirs[i]) first, then group2_dir",
      PV.config_sets(multi) == [("group1_dirs[0]", "s1.idxset.json"), ("group1_dirs[1]", "s2.idxset.json"),
                                ("group1_dirs[2]", "s3.idxset.json"), ("group2_dir", "b.idxset.json")])
check("config_sets: unset fields are left out, as the old loops did", PV.config_sets({"group2_dir": "b.json", "dilution_dataset": None})
      == [("group2_dir", "b.json")])
check("config_sets refuses group1_dir AND group1_dirs, fewer than 2 sub-targets, and a non-string or empty entry",
      raises(lambda: PV.config_sets({**multi, "group1_dir": "a.json"}), ValueError, "not both")
      and raises(lambda: PV.config_sets({"group1_dirs": ["s1.idxset.json"]}), ValueError, "at least 2")
      and raises(lambda: PV.config_sets({"group1_dirs": ["s1.idxset.json", ""]}), ValueError)
      and raises(lambda: PV.config_sets({"group1_dirs": "s1.idxset.json"}), ValueError))

# ---- 2. config_patch_variant and ViewResolver see the sub-targets -----------------------------------------------------------
check("config_patch_variant: a multi-difference config of index sets returns its declared variant",
      PV.config_patch_variant({**multi, "patch_variant": "pad0-5_c0-0-0"}) == "pad0-5_c0-0-0")
check("config_patch_variant: index sets ONLY in group1_dirs without data.patch_variant are refused (the sub-targets are seen)",
      raises(lambda: PV.config_patch_variant({"group1_dirs": ["s1.idxset.json", "s2.idxset.json"], "group2_dir": "b.json"}),
             ValueError, "group1_dirs[0]"))
added = []
orig_add = PV.ViewResolver._add
PV.ViewResolver._add = lambda self, rel: added.append(rel)
try:
    PV.ViewResolver("/nonexistent", {**multi, "group2_dir": "s1.idxset.json", "patch_variant": "pad0-5_c0-0-0"}, "full_image")
finally:
    PV.ViewResolver._add = orig_add
check("ViewResolver adds every sub-target set of a multi-difference config, each once",
      added == ["s1.idxset.json", "s2.idxset.json", "s3.idxset.json"])

# ---- 3. precompute_captions pre-fills the sub-target images ------------------------------------------------------------------
import importlib.util  # noqa: E402
from PIL import Image  # noqa: E402
from serve.utils_general import fast_realpath  # noqa: E402

spec_ = importlib.util.spec_from_file_location("precompute_captions", os.path.join(REPO, "tools", "precompute_captions.py"))
T = importlib.util.module_from_spec(spec_)
spec_.loader.exec_module(T)
imgs = []
for i in range(6):
    p = os.path.join(TMP, "img", f"i{i}.jpg")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    Image.new("RGB", (8, 8), (i, i, i)).save(p, format="JPEG")
    imgs.append(p)


def manifest(name, paths):
    p = os.path.join(TMP, name)
    with open(p, "w") as f:
        json.dump({"patches": [{"patchpath": x} for x in paths]}, f)
    return p


s1, s2, mB = manifest("S1.json", imgs[0:2]), manifest("S2.json", imgs[2:4]), manifest("B.json", imgs[4:6])
tree = os.path.join(TMP, "configs", "patches_with_padding", "pad0-5_color0-0-0", "concentration_1_0", "ds")
os.makedirs(tree)
with open(os.path.join(tree, "m.yaml"), "w") as f:
    yaml.safe_dump({"data": {"group1_dirs": [s1, s2], "group2_dir": mB, "num_images_per_subset": 2, "num_images_per_group": 4}}, f)
ns = type("A", (), dict(bench_root=[os.path.join(TMP, "configs")], set_file=None, patch_variant=None, image_dir=None, glob="**/*.jpg",
                        paths_file=None, context_mode=None, web=False, shard=None, limit=0, data_dir=None))()
got = T.collect(ns)
check("precompute_captions: a multi-difference config's sub-target images are pre-filled with group 2's (all 6)",
      list(got) == [("centered", True)] and got[("centered", True)] == sorted(fast_realpath(p) for p in imgs))

# ---- 4. sweep_enum: a dilution null draws with its base run's seed ------------------------------------------------------------
import main as M  # noqa: E402
from sweeps import sweep_enum as E  # noqa: E402

V = os.path.join(TMP, "v0.8.1", "configs", "metadata_filtered")
BASE = os.path.join(V, "splits_with_ground_truth", "patches_no_padding", "concentration_0_001")
NULL = os.path.join(V, "dilution_null", "single", "patches_no_padding", "concentration_0_001")


def base_data(i):
    return {"mode": "jsons", "group1": f"T{i}", "group2": "Other", "difference": f"T{i} vs. Other", "group1_dir": f"t{i}.idxset.json",
            "group2_dir": "o.idxset.json", "dilution_dataset": "d.idxset.json", "num_images_per_group": 64, "min_concentration": 0.001,
            "patch_variant": "nopad"}


def write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump({"benchmark_version": "0.8.1", "data": data}, f)


for i in range(3):
    write(os.path.join(BASE, "ds", f"p{i}.yaml"), base_data(i))


def null_data(i, **extra):
    d = dict(base_data(i), group1="Other", difference="Other vs. Other (no difference)", null_difference=True,
             null_construction="dilution_replay",
             dilution_null={"base_config": f"metadata_filtered/splits_with_ground_truth/patches_no_padding/concentration_0_001/ds/p{i}.yaml"})
    d.update(extra)
    return d


write(os.path.join(NULL, "ds", "p1.yaml"), null_data(1))
write(os.path.join(NULL, "ds", "p2.yaml"), null_data(2))


def spec(bench_root, name="s", **kw):
    p = os.path.join(TMP, f"spec-{name}.yaml")
    with open(p, "w") as f:
        yaml.safe_dump({"kind": "ad_datasets", "run_name": name, "bench_root": bench_root, "base_config": "configs/base.yaml",
                        "root_seed": 20261118, "concentration": 0.001, **kw}, f)
    return E.SweepSpec.load(p)


sp = spec(NULL, rng_base_bench_root=BASE)
enum = E.enumerate_configs(sp)
ents = enum["entries"]
check("a dilution null gets rng_index = its base config's position in the base sweep's enumeration (p1 -> 1, p2 -> 2)",
      [(e["index"], e["rng_index"]) for e in ents] == [(0, 1), (1, 2)])
flat = [yaml.safe_load(open(E.write_flat_config(sp, "sw", e, enum["info"], root=os.path.join(TMP, "store")))) for e in ents]
check("the flattened config carries comparison_count_for_rng = the base's position and the rng_base marker; its own index names the file",
      [f["comparison_count_for_rng"] for f in flat] == [1, 2]
      and flat[1]["rng_base"] == {"bench_root": BASE, "base_config": null_data(2)["dilution_null"]["base_config"], "index": 2}
      and os.path.basename(E.write_flat_config(sp, "sw", ents[1], enum["info"], root=os.path.join(TMP, "store"))).startswith("0001_p2_"))
check("the flattened dilution null carries difference_mode: null (the sweep's default for a dilution-null tree)",
      flat[1].get("difference_mode") == "null")
args_ok = dict(flat[1])
M.check_null_difference_run(args_ok)
check("main.check_null_difference_run accepts the flattened dilution null in null mode", True)
check("... and refuses it outside null mode, or with a marker that does not match the seed",
      raises(lambda: M.check_null_difference_run(dict(flat[1], difference_mode="single")), M.NullDifferenceRunError, "null mode")
      and raises(lambda: M.check_null_difference_run(dict(args_ok, comparison_count_for_rng=1)), M.NullDifferenceRunError, "seed"))
plain = E.enumerate_configs(spec(BASE, name="base"))
pf = yaml.safe_load(open(E.write_flat_config(spec(BASE, name="base"), "sw", plain["entries"][2], plain["info"], root=os.path.join(TMP, "store2"))))
check("a tree without dilution nulls is unchanged: no rng_index, comparison_count_for_rng = the index, no rng_base",
      all("rng_index" not in e for e in plain["entries"]) and pf["comparison_count_for_rng"] == 2 and "rng_base" not in pf)
check("fail fast: a dilution-null tree without rng_base_bench_root", raises(lambda: E.enumerate_configs(spec(NULL, name="n1")), ValueError, "rng_base_bench_root"))
check("fail fast: rng_base_bench_root on a tree without dilution nulls",
      raises(lambda: E.enumerate_configs(spec(BASE, name="n2", rng_base_bench_root=BASE)), ValueError, "no config"))
check("fail fast: rng_base_bench_root under no configs/ directory",
      raises(lambda: E.enumerate_configs(spec(NULL, name="n3", rng_base_bench_root=os.path.join(TMP, "img"))), ValueError, "configs/"))


def variant_tree(name, files):
    root = os.path.join(V, "dilution_null", name, "patches_no_padding", "concentration_0_001")
    for fn, d in files.items():
        write(os.path.join(root, "ds", fn), d)
    return root


mixed = variant_tree("mixed", {"p1.yaml": null_data(1), "x.yaml": base_data(0)})
check("fail fast: a tree that mixes dilution nulls with other configs (refused as two sub-splits)",
      raises(lambda: E.enumerate_configs(spec(mixed, name="n4", rng_base_bench_root=BASE)), ValueError, "spans 2 AD-Diff-Bench sub-splits"))
missing = variant_tree("missing", {"p9.yaml": dict(null_data(1), dilution_null={"base_config": "metadata_filtered/nope/p9.yaml"})})
check("fail fast: a base config that is not in the base enumeration",
      raises(lambda: E.enumerate_configs(spec(missing, name="n5", rng_base_bench_root=BASE)), ValueError, "not in the enumeration"))
twice = variant_tree("twice", {"a.yaml": null_data(1), "b.yaml": null_data(1)})
check("fail fast: two dilution nulls naming the same base", raises(lambda: E.enumerate_configs(spec(twice, name="n6", rng_base_bench_root=BASE)),
                                                                  ValueError, "same base"))
drift = variant_tree("drift", {"p1.yaml": null_data(1, num_images_per_group=65)})
check("fail fast: a data block that differs from the base's outside the null fields and phrases",
      raises(lambda: E.enumerate_configs(spec(drift, name="n7", rng_base_bench_root=BASE)), ValueError, "num_images_per_group"))
nokey = variant_tree("nokey", {"p1.yaml": null_data(1, dilution_null={"base_config": "p1"})})
check("fail fast: a key that names no .yaml", raises(lambda: E.enumerate_configs(spec(nokey, name="n8", rng_base_bench_root=BASE)), ValueError, ".yaml"))
phr = variant_tree("phrases", {"p1.yaml": null_data(1, group2="Road User", group1="Road User", group1_parts=None)})
check("a dilution null may differ from its base in its phrases (group1 / group2 / group1_parts / difference) and null fields",
      [e["rng_index"] for e in E.enumerate_configs(spec(phr, name="n9", rng_base_bench_root=BASE))["entries"]] == [1])

# The sequential script is checked by calling its guard, not by running it: a script that got past a broken guard would start
# main.py runs, and those may write to the shared sweep validity log.
from sweeps import sweep_ad_datasets as SAD  # noqa: E402

null_yamls = sorted(os.path.join(NULL, "ds", f) for f in os.listdir(os.path.join(NULL, "ds")))
base_yamls = sorted(os.path.join(BASE, "ds", f) for f in os.listdir(os.path.join(BASE, "ds")))
SAD.refuse_dilution_nulls(base_yamls, BASE)
check("sweep_ad_datasets.refuse_dilution_nulls refuses a dilution-null tree and lets an ordinary tree through",
      raises(lambda: SAD.refuse_dilution_nulls(null_yamls, NULL), SystemExit, "dilution nulls"))
sad_src = open(os.path.join(REPO, "sweeps", "sweep_ad_datasets.py")).read()
check("sweep_ad_datasets.main calls the guard right after the enumeration, before the first run",
      sad_src.count("refuse_dilution_nulls(data, bench_root)") == 1
      and sad_src.index("refuse_dilution_nulls(data, bench_root)") < sad_src.index("for i, cfg in enumerate(data[start_index:], start=start_index):"))

# ---- 5. the web null keys ----------------------------------------------------------------------------------------------------
WEB = ["category", "difference", "set1", "set1_images", "set1_images_url", "set1_pages_url", "set2", "set2_images",
       "set2_images_url", "set2_pages_url"]                            # the web-scraped split's jsonl lines
WEB_NULL = WEB + ["null_construction", "null_difference", "null_of"]   # its no-difference / comparison items
E.check_line_keys([("web", dict.fromkeys(WEB, "x")), ("web null", dict.fromkeys(WEB_NULL, "x"))])
check("check_line_keys accepts every key of the web-scraped split and of its no-difference items", True)
check("check_line_keys refuses a key that is neither forwarded nor known, naming the line and the key",
      raises(lambda: E.check_line_keys([("line 3", {"set1": "a", "set2": "a", "null_flavour": 1})]), ValueError, "line 3: ['null_flavour']"))
check("the null keys are forwarded", {"null_difference", "null_construction"} <= set(E.FORWARDED_LINE_KEYS))
web = os.path.join(TMP, "web")
os.makedirs(web)
items = [{"set1": "dogs", "set2": "dogs", "difference": "dogs vs. cats", "category": "c", "null_difference": True,
          "null_construction": "split_target", "null_of": "easy.jsonl:0", "set1_images": [], "set2_images": []}]
for n in ("easy", "medium", "hard"):
    with open(os.path.join(web, f"{n}.jsonl"), "w") as f:
        f.write("".join(json.dumps(i) + "\n" for i in (items if n == "easy" else [])))


def _web_spec_path(rng=False, root=web):
    p = os.path.join(TMP, f"spec-web-{rng}-{os.path.basename(root)}.yaml")
    with open(p, "w") as f:
        yaml.safe_dump({"kind": "pairedimagesets", "run_name": "w", "bench_root": root, "base_config": "configs/base.yaml",
                        "root_seed": 20261118, **({"rng_base_bench_root": BASE} if rng else {})}, f)
    return p


wsp = E.SweepSpec.load(_web_spec_path(), check_data=False)
wenum = E.enumerate_configs(wsp)
wf = yaml.safe_load(open(E.write_flat_config(wsp, "sw", wenum["entries"][0], wenum["info"], root=os.path.join(TMP, "store3"))))
check("a web null item reaches the generated data block with null_difference / null_construction (null_of stays out)",
      wf["data"]["null_difference"] is True and wf["data"]["null_construction"] == "split_target" and "null_of" not in wf["data"]
      and wf["data"]["group1"] == wf["data"]["group2"] == "dogs")
check("rng_base_bench_root is refused on a pairedimagesets spec",
      raises(lambda: E.SweepSpec.load(_web_spec_path(rng=True), check_data=False), ValueError, "rng_base_bench_root"))
bad = os.path.join(TMP, "webbad")
os.makedirs(bad)
for n in ("easy", "medium", "hard"):
    with open(os.path.join(bad, f"{n}.jsonl"), "w") as f:
        f.write(json.dumps({"set1": "a", "set2": "b", "difference": "a vs. b", "null_flavour": 1}) + "\n" if n == "easy" else "")
check("sweep_enum refuses a web bench whose lines carry an unknown key",
      raises(lambda: E.enumerate_configs(E.SweepSpec.load(_web_spec_path(root=bad), check_data=False)), ValueError, "null_flavour"))
src = open(os.path.join(REPO, "sweeps", "sweep_pairedimagesets.py")).read()
check("the web script calls check_line_keys on its lines too (kept in step with sweep_enum)",
      "check_line_keys([(f\"{bench_root} line {idx}\", item) for idx, item in enumerate(data)])" in src)

# ---- 6. one sub-split per sweep (sub-splits are reported separately) --------------------------------------------------------
from components.sub_splits import refuse_mixed_sub_splits, sub_split  # noqa: E402

null_one = {"group1_dir": "a", "null_difference": True, "null_construction": "split_target"}
check("sub_split names every construction and shape",
      [sub_split(d) for d in ({"group1_dir": "a"}, {"group1_dirs": ["a", "b"]}, null_one, dict(null_one, null_difference=False),
                              {"group1_dirs": ["a", "b"], "null_difference": True, "null_construction": "split_target"},
                              null_data(1), dict(null_data(1), group1_dirs=["a", "b"]), {"set1": "x"}, None)]
      == ["single/one", "single/multi", "null/one", "comparison/one", "null/multi", "dilution_null/one", "dilution_null/multi",
          "single/one", "single/one"])
check("sub_split refuses a null field without its partner, an unknown construction, and a dilution null that is not a null",
      raises(lambda: sub_split({"null_difference": True}), ValueError) and raises(lambda: sub_split({"dilution_null": {}}), ValueError)
      and raises(lambda: sub_split({"null_construction": "split_target"}), ValueError)
      and raises(lambda: sub_split({"null_construction": "other", "null_difference": True}), ValueError)
      and raises(lambda: sub_split(dict(null_data(1), null_difference=False)), ValueError))
check("refuse_mixed_sub_splits returns a sweep's one sub-split and refuses two, with counts and an example of each",
      refuse_mixed_sub_splits([("a", null_one), ("b", null_one)], "w") == "null/one" and refuse_mixed_sub_splits([], "w") is None
      and raises(lambda: refuse_mixed_sub_splits([("a", null_one), ("b", {"group1_dir": "x"}), ("c", {"group1_dir": "y"})], "w"),
                 ValueError, "null/one: 1, e.g. a; single/one: 2, e.g. b"))
mix = os.path.join(TMP, "v0.8.1", "configs", "metadata_filtered", "mixroot")
write(os.path.join(mix, "a", "p.yaml"), base_data(0))
write(os.path.join(mix, "b", "p.yaml"), dict(base_data(0), null_difference=True, null_construction="split_target", group2="T0"))
check("sweep_enum refuses a bench_root whose configs span two sub-splits (e.g. a root above null_difference/ and splits_with_ground_truth/)",
      raises(lambda: E.enumerate_configs(spec(mix, name="mix")), ValueError, "spans 2 AD-Diff-Bench sub-splits"))
check("sweep_enum records the sweep's sub-split in its info (ad_datasets and web)",
      enum["info"]["sub_split"] == "dilution_null/one" and plain["info"]["sub_split"] == "single/one" and wenum["info"]["sub_split"] == "null/one")
for name in ("sweep_ad_datasets.py", "sweep_pairedimagesets.py"):
    check(f"sweeps/{name} calls refuse_mixed_sub_splits once (kept in step with sweep_enum)",
          open(os.path.join(REPO, "sweeps", name)).read().count("refuse_mixed_sub_splits(") == 1)

print(f"{len(PASSED)} checks passed")
