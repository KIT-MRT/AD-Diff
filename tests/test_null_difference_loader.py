"""main.load_data for the no-difference sub-splits of AD-Diff Bench.

Run: python tests/test_null_difference_loader.py   (CPU only, no server, no benchmark data; check 8 needs a git clone)

What must hold:
  1. split_target, single-difference: the null's two groups are the two halves of the base's own target draw (the
     first half IS the base's first N // 2 images for that seed); the comparison has the same group 1, order
     included, and N // 2 images of B (minus A when remove_overlaps_B is set),
  2. split_target, balanced: halves per stratum, equal per-stratum counts on both sides (the comparison's B side too),
     group 1 = the first halves of the base's per-stratum draws,
  3. split_target, multi-difference: n // 2 per sub-target on each side of the null; the comparison shares group 1
     (order included) and draws k * (n // 2) from B,
  4. split_target, web (csv mode): set1's rows split 50/50, the comparison's group 2 from set2,
  5. dilution_replay, single- and multi-difference: the base run's final groups for the seed, every dilution image in
     its place, every concept image replaced by a new image of the dilution pool that the base run never drew, the two
     sides' new images disjoint; a pool too small for them fails fast,
  6. fail fast on every combination the spec does not define,
  7. the run guards (prepare_run): a null config needs null mode (the arm's difference_modes); a dilution null needs the
     sweep's rng_base matching its key and seed,
  8. every config without the no-difference keys (single, balanced, multi, csv; c = 1 and c < 1) draws exactly what
     the committed main.py (git HEAD) draws: a guard for edits to main.py, skipped (SKIPPED line) outside a git clone.
"""
import collections
import importlib.util
import json
import logging
import os
import subprocess
import sys
import tempfile

from numpy import random

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
# main.py opens its caches at import: a throwaway lmdb root with an empty base, so nothing is written anywhere else
_CACHE_TMP = tempfile.mkdtemp(prefix="test_null_cache_")
os.makedirs(os.path.join(_CACHE_TMP, "base"))
os.environ.update(AD_DIFF_CACHE_ROOT=_CACHE_TMP, AD_DIFF_CACHE_BACKEND="lmdb")
for _k in ("AD_DIFF_CACHE_BASE", "AD_DIFF_CACHE_DELTA"):
    os.environ.pop(_k, None)

import main as M  # noqa: E402

logging.disable(logging.INFO)
PASSED, FAILED = [], []


def check(name, cond, detail=""):
    (PASSED if cond else FAILED).append(name)
    print(f"  {'ok  ' if cond else 'FAIL'} {name}{'' if cond else '  -- ' + str(detail)[:300]}")


def raises(fn, exc, text):
    try:
        fn()
    except exc as e:
        return text in str(e)
    except Exception:
        return False
    return False


def files(tmp, prefix, n):
    # one new directory per call: main._existing_paths caches each directory's listing for the process
    d = os.path.join(tmp, f"img_{prefix}")
    os.makedirs(d)
    paths = [os.path.join(d, f"{prefix}_{j:05d}.jpg") for j in range(n)]
    for p in paths:
        open(p, "w").close()
    return paths


def manifest(tmp, name, paths, strata=None):
    out = os.path.join(tmp, name)
    with open(out, "w") as f:
        json.dump({"patches": [dict({"patchpath": p}, **({"stratum": strata[i]} if strata else {})) for i, p in enumerate(paths)]}, f)
    return out


def load(data, seed):
    d1, d2, names = M.load_data({"data": dict(data, rng=random.default_rng(seed))})
    return [x["path"] for x in d1], [x["path"] for x in d2], names, d1, d2


FLAGS = {"purity": 1.0, "remove_overlaps_A": False, "remove_overlaps_B": True, "remove_overlaps_dilution_A": True,
         "remove_overlaps_dilution_B": False}


def single_fixture(tmp, n_a=40, n_b=300, overlap=5):
    A = files(tmp, "a", n_a)
    B = files(tmp, "b", n_b) + A[:overlap]           # B holds a few A images: remove_overlaps_B must drop them
    return A, {"mode": "jsons", "group1": "Target", "group2": "Reference", "group1_dir": manifest(tmp, "A.json", A),
               "group2_dir": manifest(tmp, "B.json", B), "concentration": 1.0, **FLAGS}


def split(base, N, null, **kw):
    d = dict(base, null_construction="split_target", null_difference=null, num_images_drawn=N, num_images_per_group=N // 2, **kw)
    if null:
        d["group2"] = d["group1"]
    return d


def test_single(tmp):
    print("1. split_target, single-difference")
    A, base = single_fixture(tmp)
    Aset = {os.path.abspath(p) for p in A}
    for N in (20, 11):          # 11: odd, one drawn image unused (load_data refuses groups under 5)
        h = N // 2
        nul, cmp_ = split(base, N, True), split(base, N, False)
        g1, g2, names, _, _ = load(nul, 3)
        c1, c2, cnames, _, _ = load(cmp_, 3)
        b1, _, _, _, _ = load(dict(base, num_images_per_group=N), 3)
        check(f"N = {N}: null groups of N // 2 = {h}, disjoint, both from A", len(g1) == h == len(g2) and not set(g1) & set(g2)
              and set(g1) | set(g2) <= Aset, (len(g1), len(g2)))
        check(f"N = {N}: null group 1 + group 2 = the base's own draw of N for the seed (first 2h of it)", g1 + g2 == b1[:2 * h])
        check(f"N = {N}: comparison group 1 = null group 1, order included", c1 == g1)
        check(f"N = {N}: comparison group 2 = {h} images of B minus A", len(c2) == h and not set(c2) & Aset and len(set(c2)) == h)
        check(f"N = {N}: phrases: null names its target twice, comparison the base pair", names == ["Target", "Target"] and cnames == ["Target", "Reference"])
    e1, e2, _, _, _ = load(split(base, 20, True), 3)
    f1, _, _, _, _ = load(split(base, 20, True), 4)
    check("same seed -> same null, another seed -> another draw", (e1, e2) == load(split(base, 20, True), 3)[:2] and f1 != e1)
    check("num_images_per_group not the half -> refused",
          raises(lambda: load(dict(split(base, 20, True), num_images_per_group=11), 1), ValueError, "split_target: groups of"))


def test_balanced(tmp):
    print("2. split_target, balanced (data.balance_strata)")
    A = files(tmp, "ba", 37)
    B = files(tmp, "bb", 90)
    sa = ["s1"] * 20 + ["s2"] * 11 + ["s3"] * 6          # s3 only in A
    sb = ["s1"] * 50 + ["s2"] * 30 + ["s4"] * 10          # s4 only in B
    base = {"mode": "jsons", "group1": "Rain", "group2": "Dry", "group1_dir": manifest(tmp, "bA.json", A, sa),
            "group2_dir": manifest(tmp, "bB.json", B, sb), "concentration": 1.0, "balance_strata": True, **FLAGS}
    st = {os.path.abspath(p): s for p, s in zip(A + B, sa + sb)}
    N = 21
    _, _, _, alloc = M._balanced_plan(set(A), set(B), dict(zip(A, sa)), dict(zip(B, sb)), N)
    h = sum(a // 2 for a in alloc.values())
    nul = dict(split(base, N, True), num_images_per_group=h)
    cmp_ = dict(split(base, N, False), num_images_per_group=h)
    g1, g2, _, _, _ = load(nul, 5)
    c1, c2, _, _, _ = load(cmp_, 5)
    b1, _, _, _, _ = load(dict(base, num_images_per_group=N), 5)
    cnt = lambda ps: dict(collections.Counter(st[p] for p in ps))
    want = {s: a // 2 for s, a in alloc.items() if a // 2}
    check(f"null: per-stratum halves {want}, equal on both sides", cnt(g1) == want == cnt(g2) and not set(g1) & set(g2), (cnt(g1), cnt(g2)))
    by = collections.defaultdict(list)
    for p in b1:
        by[st[p]].append(p)
    check("null group 1 = the first halves of the base's per-stratum draws", g1 == [p for s in sorted(by) for p in by[s][:alloc[s] // 2]])
    check("comparison: same group 1; group 2 from B with the same per-stratum counts", c1 == g1 and cnt(c2) == want
          and all(p.split("/")[-1].startswith("bb_") for p in c2), cnt(c2))
    check("group size = sum of floor(a_s / 2), checked against num_images_per_group",
          raises(lambda: load(dict(nul, num_images_per_group=h + 1), 1), ValueError, "split_target: groups of"))


def test_multi(tmp):
    print("3. split_target, multi-difference")
    k, n_sub, n = 3, 10, 6
    subs = [files(tmp, f"m{i}", n_sub) for i in range(k)]
    B = files(tmp, "mb", 100)
    sub_of = {os.path.abspath(p): i for i, s in enumerate(subs) for p in s}
    base = {"mode": "jsons", "group1": "X + Y + Z", "group2": "Other", "group1_dirs": [manifest(tmp, f"m{i}.json", s) for i, s in enumerate(subs)],
            "group2_dir": manifest(tmp, "mB.json", B), "num_images_per_subset": n, "concentration": 1.0, **FLAGS}
    h, N = n // 2, k * (n // 2)
    nul = dict(base, null_construction="split_target", null_difference=True, num_images_per_group=N, group2=base["group1"])
    cmp_ = dict(base, null_construction="split_target", null_difference=False, num_images_per_group=N)
    g1, g2, _, _, _ = load(nul, 2)
    c1, c2, _, _, _ = load(cmp_, 2)
    per = lambda ps: [sum(1 for p in ps if sub_of.get(p) == i) for i in range(k)]
    check(f"null: n // 2 = {h} of every sub-target on each side, disjoint", per(g1) == [h] * k == per(g2) and not set(g1) & set(g2), (per(g1), per(g2)))
    check("null: group 1 interleaved, not in sub-target blocks", [sub_of[p] for p in g1] != sorted(sub_of[p] for p in g1))
    check("comparison: group 1 = the null's, order included; group 2 = k * (n // 2) from B", c1 == g1 and len(c2) == N and not set(c2) & set(sub_of))
    check("num_images_per_group != k * (n // 2) refused", raises(lambda: load(dict(nul, num_images_per_group=k * n), 1), ValueError, "halved per sub-target"))


def test_csv(tmp):
    print("4. split_target, web (csv mode)")
    rows = [(p, "Car", "Car vs Truck") for p in files(tmp, "car", 10)] + [(p, "Truck", "Car vs Truck") for p in files(tmp, "truck", 10)]
    with open(os.path.join(tmp, "Web.csv"), "w") as f:
        f.write("path,group_name,difference\n" + "".join(f"{p},{g},{d}\n" for p, g, d in rows))
    base = {"mode": "csv", "root": tmp, "name": "Web", "subset": False, "group1": "Car", "group2": "Truck", "difference": "Car vs Truck", "purity": 1.0}
    nul = dict(base, null_construction="split_target", null_difference=True, group2="Car")
    cmp_ = dict(base, null_construction="split_target", null_difference=False)
    g1, g2, _, _, _ = load(nul, 1)
    c1, c2, _, _, _ = load(cmp_, 1)
    check("null: set1's 10 rows split 5 / 5, disjoint", len(g1) == 5 == len(g2) and not set(g1) & set(g2) and all("car_" in p for p in g1 + g2))
    check("comparison: same group 1, group 2 = 5 rows of set2", c1 == g1 and len(c2) == 5 and all("truck_" in p for p in c2))
    check("without null_construction: every row of both sides, as before", [len(x) for x in load(base, 1)[:2]] == [10, 10])


def capture_record():
    seen = []
    orig = M._record_for_replay

    def spy(data_args, *a):
        orig(data_args, *a)
        if data_args.get("_replay") is not None:
            seen.append(data_args["_replay"])
    M._record_for_replay = spy
    return seen, orig


def replay_checks(label, base, nul, seed, A):
    b1, b2, _, bd1, bd2 = load(base, seed)
    seen, orig = capture_record()
    try:
        n1, n2, names, nd1, nd2 = load(nul, seed)
    finally:
        M._record_for_replay = orig
    rec = seen[-1]
    keep = all(x["path"] == y["path"] for x, y in zip(bd1 + bd2, nd1 + nd2) if x["group_name"] == "dilution")
    slots = [(x, y) for x, y in zip(bd1 + bd2, nd1 + nd2) if x["group_name"] != "dilution"]
    new = [y["path"] for _, y in slots]
    drawn = {os.path.abspath(p) for p in rec["target"] | rec["reference"] | rec["dilution"]}
    check(f"{label}: same group sizes as the base run", (len(n1), len(n2)) == (len(b1), len(b2)), ((len(n1), len(n2)), (len(b1), len(b2))))
    check(f"{label}: every dilution image of the base run kept in its place", keep and len(slots) > 0)
    check(f"{label}: every concept slot holds a new dilution image (none from A, none the base run drew, none twice)",
          all(y["group_name"] == "dilution" for _, y in slots) and not set(new) & {os.path.abspath(p) for p in A}
          and not set(new) & drawn and len(set(new)) == len(new))
    check(f"{label}: group names = the dilution set's phrase", names == [nul["group1"], nul["group2"]])
    return nd1, nd2


def test_replay(tmp):
    print("5. dilution_replay")
    A = files(tmp, "ra", 30)
    B = files(tmp, "rb", 3000)
    c = 0.1
    base = {"mode": "jsons", "group1": "Target", "group2": "Reference", "group1_dir": manifest(tmp, "rA.json", A),
            "group2_dir": manifest(tmp, "rB.json", B), "dilution_dataset": manifest(tmp, "rB.json", B), "num_images_per_group": 5,
            "concentration": c, "min_concentration": c, **FLAGS}
    nul = dict(base, null_construction="dilution_replay", null_difference=True, group1="Reference", group2="Reference",
               dilution_null={"base_config": "metadata_filtered/splits_with_ground_truth/x/concentration_0_1/kitti/tree1/p.yaml"})
    for seed in (0, 1):
        replay_checks(f"single, seed {seed}", base, nul, seed, A)
    small_B = files(tmp, "rs", 96)
    sm = dict(base, group2_dir=manifest(tmp, "rS.json", small_B), dilution_dataset=manifest(tmp, "rS.json", small_B))
    check("single: the base still loads with |B| = 96 (needs N + 2 n_D = 95)", len(load(sm, 0)[0]) > 0)
    check("single: a pool too small for the new images -> TooFewImagesError",
          raises(lambda: load(dict(nul, group2_dir=sm["group2_dir"], dilution_dataset=sm["dilution_dataset"]), 0), M.TooFewImagesError, "Not enough"))
    # the looser rule (dilution_null.reuse_reference_draw, for the pairs a build lists): |B| = 100 leaves 5 images after the base draws (N + 2 n_D = 95) -- too
    # few for 2 x 5 new ones, unless the base run's 5 reference images may be new images too
    lb = files(tmp, "rl", 100)
    lbase = dict(base, group2_dir=manifest(tmp, "rL.json", lb), dilution_dataset=manifest(tmp, "rL.json", lb))
    lnul = dict(nul, group2_dir=lbase["group2_dir"], dilution_dataset=lbase["dilution_dataset"])
    check("loose: the strict pool is too small -> TooFewImagesError", raises(lambda: load(lnul, 4), M.TooFewImagesError, "Not enough"))
    loose = dict(lnul, dilution_null=dict(lnul["dilution_null"], reuse_reference_draw=True))
    seen, orig = capture_record()
    try:
        b1, b2, _, bd1, bd2 = load(lbase, 4)
        n1, n2, _, nd1, nd2 = load(loose, 4)
    finally:
        M._record_for_replay = orig
    rec = seen[-1]
    new = [y["path"] for x, y in zip(bd1 + bd2, nd1 + nd2) if x["group_name"] != "dilution"]
    forbidden = {os.path.abspath(p) for p in rec["target"] | rec["dilution"]}
    check("loose: reuse_reference_draw -> loads, the base's sizes", (len(n1), len(n2)) == (len(b1), len(b2)))
    check("loose: new images never the base run's target or dilution draws, none twice; the reference draw may recur",
          not set(new) & forbidden and len(set(new)) == len(new) and not set(new) & {os.path.abspath(p) for p in A}
          and set(new) & {os.path.abspath(p) for p in rec["reference"]}, len(set(new) & {os.path.abspath(p) for p in rec["reference"]}))
    check("loose: dilution_null with an unknown key -> refused",
          raises(lambda: load(dict(loose, dilution_null=dict(loose["dilution_null"], reuse=True)), 4), ValueError, "keys base_config"))
    check("loose: reuse_reference_draw not a bool -> refused",
          raises(lambda: load(dict(loose, dilution_null=dict(loose["dilution_null"], reuse_reference_draw="yes")), 4), ValueError, "keys base_config"))

    k, n = 2, 4
    subs = [files(tmp, f"rm{i}", 10) for i in range(k)]
    MB = files(tmp, "rmb", 1000)
    mbase = {"mode": "jsons", "group1": "X + Y", "group2": "Other", "group1_dirs": [manifest(tmp, f"rm{i}.json", s) for i, s in enumerate(subs)],
             "group2_dir": manifest(tmp, "rmB.json", MB), "dilution_dataset": manifest(tmp, "rmB.json", MB), "num_images_per_subset": n,
             "num_images_per_group": k * n, "concentration": c, "min_concentration": c, **FLAGS}
    mnul = dict(mbase, null_construction="dilution_replay", null_difference=True, group1="Other", group2="Other",
                dilution_null={"base_config": "metadata_filtered/multi_difference/x/concentration_0_1/kitti/m.yaml"})
    d1, d2 = replay_checks("multi, seed 3", mbase, mnul, 3, [p for s in subs for p in s])
    check("multi: groups of round(n / c) = 40", len(d1) == 40 == len(d2))


def test_refusals(tmp):
    print("6. fail fast")
    _, base = single_fixture(os.path.join(tmp, "f"))
    st = split(base, 10, True)
    dr = dict(base, null_construction="dilution_replay", null_difference=True, concentration=0.1, min_concentration=0.1,
              dilution_dataset=base["group2_dir"], num_images_per_group=2, dilution_null={"base_config": "a/b.yaml"})
    cases = [
        ("purity 0.9", dict(st, purity=0.9), "purity 1"),
        ("concentration < 1 with split_target", dict(st, concentration=0.5), "has no dilution"),
        ("a dilution set with split_target", dict(st, dilution_dataset=base["group2_dir"]), "has no dilution"),
        ("a null naming two concepts", dict(st, group2="Reference"), "names its one target on both sides"),
        ("split_target without num_images_drawn", {k: v for k, v in st.items() if k != "num_images_drawn"}, "needs data.num_images_drawn"),
        ("split_target in dirs mode", dict(st, mode="dirs"), "defined for jsons and csv"),
        ("an unknown construction", dict(st, null_construction="halves"), "one of"),
        ("null_difference not a bool", dict(st, null_difference="yes"), "true or false"),
        ("null_difference without null_construction", {k: v for k, v in st.items() if k != "null_construction"}, "need data.null_construction"),
        ("dilution_replay with null_difference false", dict(dr, null_difference=False), "must be true"),
        ("dilution_replay without the key", {k: v for k, v in dr.items() if k != "dilution_null"}, "needs the key"),
        ("dilution_replay at another concentration than the base's", dict(dr, concentration=0.2), "at the base's concentration"),
        ("dilution_replay in csv mode", dict(dr, mode="csv"), "defined for jsons mode"),
    ]
    cases.append(("a null whose null fields did not arrive (group1 == group2, no null_construction)",
                  {k: v for k, v in st.items() if k not in ("null_construction", "null_difference", "num_images_drawn")}, "did not arrive"))
    for name, d, text in cases:
        check(f"{name} -> refused", raises(lambda: load(d, 0), ValueError, text))


def test_run_guards():
    print("7. run guards (check_null_difference_run)")
    base = {"mode": "jsons", "group1": "T", "group2": "T", "purity": 1.0, "concentration": 1.0}
    st = dict(base, null_construction="split_target", null_difference=True, num_images_drawn=10)
    key = "metadata_filtered/splits_with_ground_truth/v/concentration_0_001/zod/tree1/p.yaml"
    dr = dict(base, null_construction="dilution_replay", null_difference=True, concentration=0.001, min_concentration=0.001,
              dilution_null={"base_config": key})
    ok = lambda a: not raises(lambda: M.check_null_difference_run(a), Exception, "")
    no = lambda a, t: raises(lambda: M.check_null_difference_run(a), M.NullDifferenceRunError, t)
    # a null config runs only in null mode (components/difference_modes.py), which prepare_run resolves (and checks
    # against the arm's difference_modes) first
    check("a null config outside null mode -> refused", no({"data": st}, "null mode"))
    check("... in null mode -> runs", ok({"data": st, "difference_mode": "null"}))
    check("a comparison config (null_difference false) runs without it", ok({"data": dict(st, null_difference=False, group2="R")}))
    check("an ordinary config is untouched", ok({"data": {"mode": "jsons", "group1": "A", "group2": "B"}}))
    good = {"data": dr, "difference_mode": "null", "comparison_count_for_rng": 17, "rng_base": {"bench_root": "x", "base_config": key, "index": 17}}
    check("a dilution null with the sweep's matching rng_base -> runs", ok(good))
    check("... without rng_base -> refused", no(dict(good, rng_base=None), "without its base run's seed"))
    check("... rng_base naming another base -> refused", no(dict(good, rng_base=dict(good["rng_base"], base_config="o.yaml")), "without its base run's seed"))
    check("... comparison_count_for_rng not the base's index -> refused", no(dict(good, comparison_count_for_rng=3), "without its base run's seed"))


def test_old_configs(tmp):
    print("8. configs without the no-difference keys draw exactly what git HEAD's main.py draws")
    try:
        head_src = subprocess.run(["git", "-C", REPO, "show", "HEAD:main.py"], stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        print("SKIPPED: check 8 (draws against git HEAD's main.py): not a git clone")
        return
    head_path = os.path.join(tmp, "main_head.py")
    with open(head_path, "wb") as f:
        f.write(head_src)
    os.symlink(os.path.join(REPO, "data_dir.json"), os.path.join(tmp, "data_dir.json"))   # main.py reads it beside itself
    spec = importlib.util.spec_from_file_location("main_head", head_path)
    H = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(H)
    o = os.path.join(tmp, "old")
    os.makedirs(o)
    A, single = single_fixture(o)
    single = dict(single, num_images_per_group=8, dilution_dataset=single["group2_dir"])
    bal = {"mode": "jsons", "group1": "Rain", "group2": "Dry", "concentration": 1.0, "balance_strata": True, "num_images_per_group": 9, **FLAGS,
           "group1_dir": manifest(o, "oA.json", files(o, "oa", 30), ["s1"] * 18 + ["s2"] * 12),
           "group2_dir": manifest(o, "oB.json", files(o, "ob", 40), ["s1"] * 25 + ["s2"] * 15)}
    subs = [files(o, f"om{i}", 10) for i in range(2)]
    ref = files(o, "omr", 400)
    multi = {"mode": "jsons", "group1": "X + Y", "group2": "R", "group1_dirs": [manifest(o, f"om{i}.json", s) for i, s in enumerate(subs)],
             "group2_dir": manifest(o, "omr.json", ref), "dilution_dataset": manifest(o, "omr.json", ref), "num_images_per_subset": 4,
             "num_images_per_group": 8, **FLAGS}
    rows = [(p, "Car", "d") for p in files(o, "ocar", 6)] + [(p, "Bus", "d") for p in files(o, "obus", 6)]
    with open(os.path.join(o, "Old.csv"), "w") as f:
        f.write("path,group_name,difference\n" + "".join(f"{p},{g},{d}\n" for p, g, d in rows))
    csv = {"mode": "csv", "root": o, "name": "Old", "subset": False, "group1": "Car", "group2": "Bus", "difference": "d", "purity": 1.0}
    for label, d, concs in (("single", single, (1.0, 0.1)), ("balanced", bal, (1.0,)), ("multi", multi, (1.0, 0.1)), ("csv", csv, (1.0,))):
        for conc in concs:
            same = True
            for seed in (0, 1, 2):
                a = M.load_data({"data": dict(d, concentration=conc, rng=random.default_rng(seed))})
                b = H.load_data({"data": dict(d, concentration=conc, rng=random.default_rng(seed))})
                same &= [[x["path"] for x in a[0]], [x["path"] for x in a[1]], a[2]] == [[x["path"] for x in b[0]], [x["path"] for x in b[1]], b[2]]
            check(f"{label}, c = {conc}, seeds 0-2: identical to git HEAD", same)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        for name, fn in (("s", test_single), ("b", test_balanced), ("m", test_multi), ("c", test_csv), ("r", test_replay)):
            os.makedirs(os.path.join(tmp, name))
            fn(os.path.join(tmp, name))
        test_refusals(tmp)
        test_run_guards()
        test_old_configs(tmp)
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    import shutil
    try:
        main()
    finally:
        shutil.rmtree(_CACHE_TMP, ignore_errors=True)
