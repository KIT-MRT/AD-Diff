"""AD-Diff Bench index sets (components/index_sets.py) and their reading in main.py and
patch_views.

Run: python tests/test_index_sets.py   (CPU only, no server, no benchmark data)

An index set names a set's objects by number per class; the config's data.patch_variant selects the images. Pinned:

  1. format: build / validate round trip, canonical ranges, strata partition; malformed files refused,
  2. expansion: object i -> patch_views.image_dir_rel / patch_filename of the variant; a full-frame variant refused,
  3. main._load_data_jsons: an index-set config draws EXACTLY what the same config with full patch manifests draws
     (concept and dilution draws, c = 1 and c < 1, plain and data.balance_strata, many seeds),
  4. fail fast: index set without data.patch_variant (loader and config_patch_variant), an index beyond the extracted
     objects (MissingImagesError), patch-variant check still applied to the non-index-set manifests,
  5. views (patch_views.ViewResolver) map index-set objects to the view variant's parent entries, by number, and refuse
     a parent whose path or identity does not match.
"""
import json
import logging
import os
import sys
import tempfile

from numpy import random

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import main as M  # noqa: E402
from components import index_sets as IS  # noqa: E402
from components import patch_views as PV  # noqa: E402

logging.disable(logging.INFO)
PASSED, FAILED = [], []


def check(name, cond, detail=""):
    (PASSED if cond else FAILED).append(name)
    print(f"  {'ok  ' if cond else 'FAIL'} {name}{'' if cond else '  -- ' + str(detail)}")


def raises(fn, exc=Exception, needle=""):
    try:
        fn()
    except exc as e:
        return needle in str(e)
    return False


DS = "kitti"
OWN, VIEW = "pad0-5_clip_bbox255-0-0_th5", "pad0-5_clip"
N_OBJ = {"Car": 400, "Pedestrian": 150, "Cyclist": 60}


def _rng(seed):
    return random.Generator(random.Philox(random.SeedSequence([seed])))


def fixture(root):
    """Parent manifests + empty image files of two variants (own, view) of three classes; returns obj -> stratum."""
    for key in (OWN, VIEW):
        for cls, n in N_OBJ.items():
            entries = []
            for i in range(n):
                pp = IS.patchpath(DS, cls, i, key)
                os.makedirs(os.path.dirname(os.path.join(root, pp)), exist_ok=True)
                open(os.path.join(root, pp), "w").close()
                pd = {"original_image_path": f"{cls}/{i // 3:06d}.png", "bbox_top_left": [i % 3 * 50, 10], "bbox_width": 40,
                      "bbox_height": 60, "category": cls, "patch_top_left": [0, 0], "patch_width": 80, "patch_height": 90}
                entries.append({"patchpath": pp, "object_index": i, "patch_data": pd})
            rel = PV.parent_manifest_rel(DS, cls, key)
            os.makedirs(os.path.dirname(os.path.join(root, rel)), exist_ok=True)
            json.dump({"patches": entries}, open(os.path.join(root, rel), "w"))


def write_pair(root, name, objs, strata=None):
    """The same set twice: a full manifest of OWN (with strata if given) and an index set."""
    by_cls = {}
    for c, i in objs:
        by_cls.setdefault(c, []).append(i)
    s = IS.build(DS, by_cls, strata={o: strata[o] for o in objs} if strata else None, set_name=name)
    irel = f"sets/{name}{IS.SUFFIX}"
    os.makedirs(os.path.join(root, "sets"), exist_ok=True)
    json.dump(s, open(os.path.join(root, irel), "w"))
    mrel = f"sets/{name}.json"
    json.dump({"patches": [dict({"patchpath": IS.patchpath(DS, c, i, OWN)}, **({"stratum": strata[(c, i)]} if strata else {}))
                           for c, i in sorted(objs)]}, open(os.path.join(root, mrel), "w"))
    return irel, mrel


def args_for(g1, g2, d, n, c, balance=False, variant=OWN):
    a = {"mode": "jsons", "group1": "A", "group2": "B", "group1_dir": g1, "group2_dir": g2, "num_images_per_group": n,
         "purity": 1.0, "remove_overlaps_A": False, "remove_overlaps_B": True, "remove_overlaps_dilution_A": True,
         "remove_overlaps_dilution_B": False, "concentration": c, "ignore_missing_images": False}
    if d:
        a["dilution_dataset"] = d
    if balance:
        a["balance_strata"] = True
    if variant:
        a["patch_variant"] = variant
    return a


def draws(args, seed):
    d1, d2, _, x1, x2 = M._load_data_jsons(dict(args, rng=_rng(seed)))
    return [x["path"] for x in d1], [x["path"] for x in d2], list(x1), list(x2)


def main():
    print("1. format")
    check("to_ranges merges runs", IS.to_ranges([5, 1, 2, 3, 9, 10]) == [[1, 4], [5, 6], [9, 11]])
    s = IS.build(DS, {"Car": [3, 1, 2], "Pedestrian": [7]}, set_name="t")
    check("build: canonical ranges, num_objects", s["classes"] == {"Car": [[1, 4]], "Pedestrian": [[7, 8]]} and s["num_objects"] == 4)
    check("members in class order, ascending", list(IS.members(s)) == [("Car", 1), ("Car", 2), ("Car", 3), ("Pedestrian", 7)])
    bad = [({**s, "format": "x"}, "not an"), ({**s, "num_objects": 5}, "num_objects"),
           ({**s, "classes": {"Car": [[1, 3], [3, 4]]}, "num_objects": 3}, "canonical"),
           ({**s, "classes": {"Car": [[5, 6], [1, 2]]}, "num_objects": 2}, "canonical"),
           ({**s, "classes": {"Car": [[1, 1]]}, "num_objects": 0}, "canonical"),
           ({**s, "format_version": 2}, "format_version"),
           ({**s, "strata": {"x": {"Car": [[1, 4]]}}}, "cover"),
           ({**s, "strata": {"x": {"Car": [[1, 4]], "Pedestrian": [[7, 8]]}, "y": {"Car": [[2, 3]]}}}, "overlap"),
           ({**s, "strata": {"x": {"Tram": [[0, 1]]}}}, "not in the set")]
    for b, needle in bad:
        check(f"refused: {needle}", raises(lambda: IS.validate(b), ValueError, needle))
    st = IS.build(DS, {"Car": [1, 2, 3]}, strata={("Car", 1): "a", ("Car", 2): "b", ("Car", 3): "a"})
    check("strata grouped as ranges", st["strata"] == {"a": {"Car": [[1, 2], [3, 4]]}, "b": {"Car": [[2, 3]]}})
    check("build refuses a member without stratum", raises(lambda: IS.build(DS, {"Car": [1, 2]}, strata={("Car", 1): "a"}), ValueError, "no stratum"))

    print("2. expansion")
    e = IS.entries(st, VIEW)
    check("paths of the variant", [x["patchpath"] for x in e] == [f"extracted_context_variants/kitti/train/Car/images_pad0-5_clip/kitti_train_Car_{i:06d}.jpg" for i in (1, 2, 3)],
          [x["patchpath"] for x in e])
    check("entries carry class, object_index, stratum", [(x["class"], x["object_index"], x["stratum"]) for x in e] == [("Car", 1, "a"), ("Car", 2, "b"), ("Car", 3, "a")])
    check("full-frame variant refused", raises(lambda: IS.entries(st, "full_image"), ValueError, "per-object"))

    with tempfile.TemporaryDirectory() as root:
        M.data_dir = root
        fixture(root)
        rnd = random.default_rng(11)
        allobj = [(c, i) for c, n in N_OBJ.items() for i in range(n)]
        stratum = {o: f"{o[0]}/{'occ' if o[1] % 4 == 0 else ''}" for o in allobj}
        A = [o for o in allobj if o[0] == "Cyclist"]                                     # 60
        B = [o for o in allobj if o[0] != "Cyclist" and rnd.random() < 0.6]              # ~330, rest of the 'level'
        D = [o for o in allobj if o[0] != "Cyclist"]                                      # B's level: B inside D
        (ai, am), (bi, bm), (di, dm) = (write_pair(root, n, o, stratum) for n, o in (("A", A), ("B", B), ("D", D)))
        # a per-frame-facet-like pair for balance_strata: A and B = the same classes under two 'values' (shared strata)
        A2 = [o for o in allobj if o[1] % 2 == 0]
        B2 = [o for o in allobj if o[1] % 2 == 1]
        (a2i, a2m), (b2i, b2m) = (write_pair(root, n, o, stratum) for n, o in (("A2", A2), ("B2", B2)))

        print("3. index sets draw exactly what full manifests draw")
        for c, n in ((1.0, 40), (0.2, 20)):
            for bal in (False, True):
                (gi, gm) = ((a2i, b2i, b2i), (a2m, b2m, b2m)) if bal else ((ai, bi, di), (am, bm, dm))
                same = all(draws(args_for(*gi, n, c, bal), seed) == draws(args_for(*gm, n, c, bal), seed) for seed in range(60))
                check(f"c={c} balance_strata={bal}: identical draws, 60 seeds", same)
        a1, b1, x1, x2 = draws(args_for(ai, bi, di, 20, 0.2), 3)
        check("draws are the variant's paths", all("/images_pad0-5_clip_bbox255-0-0_th5/" in p for p in a1 + b1 + x1 + x2))
        check("mixing an index set and a manifest gives the same draws",
              all(draws(args_for(ai, bm, di, 20, 0.2), s_) == draws(args_for(am, bm, dm, 20, 0.2), s_) for s_ in range(20)))

        print("4. fail fast")
        check("loader: index set without data.patch_variant", raises(lambda: draws(args_for(ai, bi, None, 10, 1.0, variant=None), 0), ValueError, "patch_variant"))
        check("config_patch_variant: index set without patch_variant", raises(lambda: PV.config_patch_variant(args_for(ai, bi, None, 10, 1.0, variant=None)), ValueError, "patch_variant"))
        check("config_patch_variant: index sets skipped, variant returned", PV.config_patch_variant(args_for(ai, bi, di, 10, 1.0)) == OWN)
        check("config_patch_variant: a manifest of another variant still refused",
              raises(lambda: PV.config_patch_variant(args_for(ai, PV.parent_manifest_rel(DS, "Car", VIEW), None, 10, 1.0)), ValueError, "is a"))
        beyond = IS.build(DS, {"Cyclist": [0, 1, N_OBJ["Cyclist"] + 5]}, set_name="beyond")
        json.dump(beyond, open(os.path.join(root, "sets", f"beyond{IS.SUFFIX}"), "w"))
        check("index beyond the extracted objects: MissingImagesError",
              raises(lambda: draws(args_for(f"sets/beyond{IS.SUFFIX}", bi, None, 2, 1.0), 0), M.MissingImagesError))

        print("5. views")
        data = args_for(ai, bi, di, 20, 0.2)
        res = PV.ViewResolver(root, data, VIEW)
        a1, b1, x1, x2 = draws(data, 4)
        rels = [os.path.relpath(p, root) for p in a1 + b1] + x1 + x2          # dilution draws are data-root relative
        ok = all(res.entry(r)["patchpath"] == r.replace("extracted_patches", "extracted_context_variants").replace("_pad0-5_clip_bbox255-0-0_th5/", "_pad0-5_clip/")
                 for r in rels)
        check("every drawn object maps to the same number in the view variant", ok)
        # a parent whose order does not match the numbers is refused
        rel = PV.parent_manifest_rel(DS, "Cyclist", OWN)
        m = json.load(open(os.path.join(root, rel)))
        m["patches"][0]["patchpath"], m["patches"][1]["patchpath"] = m["patches"][1]["patchpath"], m["patches"][0]["patchpath"]
        json.dump(m, open(os.path.join(root, rel), "w"))
        check("own parent: number and file name disagree: refused", raises(lambda: PV.ViewResolver(root, data, VIEW), ValueError, "disagrees"))
        m["patches"][0]["patchpath"], m["patches"][1]["patchpath"] = m["patches"][1]["patchpath"], m["patches"][0]["patchpath"]
        good = m["patches"][0]["patchpath"]
        m["patches"][0]["patchpath"] = good.replace("/images_pad0-5_clip_bbox255-0-0_th5/", "/images_elsewhere/")
        json.dump(m, open(os.path.join(root, rel), "w"))
        check("own parent listing another path for a number: refused", raises(lambda: PV.ViewResolver(root, data, VIEW), ValueError, "expands to"))
        m["patches"][0]["patchpath"] = good
        m["patches"][2]["patch_data"]["bbox_width"] = 41
        json.dump(m, open(os.path.join(root, rel), "w"))
        check("identity differing between variants: refused", raises(lambda: PV.ViewResolver(root, data, VIEW), ValueError, "identity"))

    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
