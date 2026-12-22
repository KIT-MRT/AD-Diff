"""Patch variants and per-stage views of AD-Diff Bench (components/patch_views.py, since benchmark version 0.8.1).

Run: python tests/test_patch_views.py   (CPU only, no server, no benchmark data; synthetic manifests in a temp dir)

What must hold, and why each check exists:
  * nothing that existed before the variants changes: every original prompt string (pinned by sha256 below), the
    context-mode inference of every original directory name (against the original three-register rule), and the VLM
    request message (and with it the cache key) of every call that passes no per-image texts;
  * a view maps by OBJECT, never by position (the v0.1 Waymo variants hold the same objects in different
    orders), keeps the order of the sampled items (every downstream RNG draw is by position), and refuses manifests
    that do not hold exactly the same objects;
  * coordinates reach the model as one box per image, in the image's own frame, in the requested format;
  * every misconfiguration a view cannot mean fails before any work is done.
"""
import ast
import hashlib
import json
import os
import random
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
_TMP = tempfile.mkdtemp(prefix="patch_views_test_")
os.environ.setdefault("AD_DIFF_CACHE_DELTA", os.path.join(_TMP, "delta"))   # before any cache opens

from components import patch_views as PV  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


def raises(fn, *needles):
    try:
        fn()
    except (ValueError, KeyError, AssertionError) as e:
        return all(n in str(e) for n in needles)
    return False


def function_from_source(src, name, ns):
    for n in ast.parse(src).body:
        if isinstance(n, ast.FunctionDef) and n.name == name:
            exec(compile(ast.Module([n], []), "<src>", "exec"), ns)
            return ns[name]
    raise AssertionError(f"{name} not found")


# ============================================================================ context-mode inference
new_infer = function_from_source(open(os.path.join(REPO, "main.py")).read(), "infer_context_mode_from_path", {"os": os})


def old_infer(path):
    """The original three-register rule, before the variants: patches_no_padding -> no_context,
    patches_with_padding/...bbox... -> red_bbox, patches_with_padding/... -> centered, anything else -> None."""
    if not path:
        return None
    path = os.path.realpath(path) if os.path.exists(path) else path
    if "patches_with_padding" in path:
        return "red_bbox" if "bbox" in path else "centered"
    if "patches_no_padding" in path:
        return "no_context"
    return None


EXISTING_DIRS = [  # variant directory names below patches_with_padding/ of the v0.1 layout (incl. a backup copy's name)
    "pad0-5_clip_bbox255-0-0_thickness5", "pad0-5_clip_bbox255-0-0_thickness2", "pad0-5_clip_bbox255-0-0_thickness2_backup",
    "pad0-5_color0-0-0"]
old_paths = []
for root in ("/ws/v0.1/configs/metadata_filtered/splits_with_ground_truth", "/ws/v0.1/configs/clip_filtered",
             "/ws/v0.1/configs/metadata_filtered/splits_without_ground_truth/nuimages-singapore-boston", "configs/metadata_filtered/splits_with_ground_truth"):
    for d in EXISTING_DIRS:
        for tail in ("", "/raw", "/concentration_0_001/nuimages/vehicle/x.yaml", "/raw/waymo/vehicle/waymo_vehicle_at_night-vehicle-metadata.yaml"):
            old_paths.append(f"{root}/patches_with_padding/{d}{tail}")
    old_paths += [f"{root}/patches_with_padding", f"{root}/patches_no_padding/raw/kitti/car/a.yaml", f"{root}/x.yaml"]
old_paths += ["", None, "data/AD-Diff_Bench/easy.jsonl", "/data/other_bench/configs/pair_1/a.yaml"]
check("inference unchanged for every path of the original layout", all(new_infer(p) == old_infer(p) for p in old_paths))
for key in PV.SAMPLING_VARIANTS:
    v = PV.variant(key)
    p = f"/ws/v0.8.1/configs/metadata_filtered/splits_with_ground_truth/{v.config_dir}/concentration_0_001/nuimages/vehicle/a.yaml"
    check(f"tree of {key} infers its register {v.context_mode}", new_infer(p) == v.context_mode)
check("full_image has no tree", PV.variant("full_image").config_dir is None)

# ============================================================================ registry / geometry / coordinates
check("CONTEXT_MODES keeps the original three first", PV.CONTEXT_MODES[:3] == ("no_context", "centered", "red_bbox"))
check("parent paths: existing under extracted_patches, new under extracted_context_variants",
      PV.parent_manifest_rel("waymo", "vehicle", "pad0-5_clip_bbox255-0-0_th5") == "extracted_patches/waymo/train/vehicle/waymo_train_vehicle_patches_pad0-5_clip_bbox255-0-0_th5.json"
      and PV.parent_manifest_rel("waymo", "vehicle", "pad0-5_clip") == "extracted_context_variants/waymo/train/vehicle/waymo_train_vehicle_patches_pad0-5_clip.json")
for rel, want in [
    ("metadata_filtered/splits_with_ground_truth/nuimages/vehicle/Bicycle/nuimages_train_vehicle_patches_subset_Bicycle.json", ("nuimages", "vehicle", "Bicycle", "nopad")),
    ("metadata_filtered/splits_with_ground_truth/nuimages/vehicle/Bicycle/nuimages_train_vehicle_patches_subset_Bicycle_pad0-5_c0-0-0_bbox255-0-0_th5.json", ("nuimages", "vehicle", "Bicycle", "pad0-5_c0-0-0_bbox255-0-0_th5")),
    ("extracted_patches/kitti/train/Person_sitting/kitti_train_Person_sitting_patches_pad0-5_c0-0-0.json", ("kitti", "Person_sitting", None, "pad0-5_c0-0-0")),
    ("extracted_context_variants/waymo/train/vehicle/waymo_train_vehicle_patches_full_image.json", ("waymo", "vehicle", None, "full_image")),
]:
    check(f"parse_manifest_rel {want}", PV.parse_manifest_rel(rel) == want)
check("v0.8.1 layout: the re-listed Waymo variants live under extracted_context_variants, v0.1 kept them under extracted_patches",
      PV.parent_manifest_rel("waymo", "vehicle", "nopad") == "extracted_context_variants/waymo/train/vehicle/waymo_train_vehicle_patches.json"
      and PV.parent_manifest_rel("waymo", "vehicle", "nopad", "v0.1") == "extracted_patches/waymo/train/vehicle/waymo_train_vehicle_patches.json"
      and PV.image_dir_rel("waymo", "pedestrian", "pad0-5_clip_bbox255-0-0_th2") == "extracted_context_variants/waymo/train/pedestrian/images_pad0-5_clip_bbox255-0-0_th2"
      and PV.parent_manifest_rel("waymo", "vehicle", PV.CANONICAL_VARIANT) == PV.parent_manifest_rel("waymo", "vehicle", PV.CANONICAL_VARIANT, "v0.1")
      and all(PV.parent_manifest_rel(ds, "x", k) == PV.parent_manifest_rel(ds, "x", k, "v0.1") for ds in ("kitti", "nuimages") for k in PV.EXISTING_VARIANTS))
check("parse accepts a re-listed Waymo parent in both layouts",
      PV.parse_manifest_rel("extracted_context_variants/waymo/train/vehicle/waymo_train_vehicle_patches_pad0-5_c0-0-0.json")
      == PV.parse_manifest_rel("extracted_patches/waymo/train/vehicle/waymo_train_vehicle_patches_pad0-5_c0-0-0.json") == ("waymo", "vehicle", None, "pad0-5_c0-0-0"))
check("parse refuses a v0.1 nuImages variant under the v0.8.1 tree",
      raises(lambda: PV.parse_manifest_rel("extracted_context_variants/nuimages/train/vehicle/nuimages_train_vehicle_patches.json"), "lives under"))
check("a v0.8.1 variant has no v0.1 location", raises(lambda: PV.parent_manifest_rel("kitti", "Car", "pad0-5_clip", "v0.1"), "does not exist in the v0.1 layout"))
check("parse refuses a new variant under the old root",
      raises(lambda: PV.parse_manifest_rel("extracted_patches/waymo/train/vehicle/waymo_train_vehicle_patches_pad0-5_clip.json"), "lives under"))
check("parse refuses an unknown layout", raises(lambda: PV.parse_manifest_rel("clip_filtered/foo/bar.json"), "not an AD-Diff-Bench"))
check("manifest_rel_for_variant", PV.manifest_rel_for_variant(
    "metadata_filtered/splits_with_ground_truth/nuimages/vehicle/Bicycle/nuimages_train_vehicle_patches_subset_Bicycle_pad0-5_clip_bbox255-0-0_th5.json", "full_image")
    == "metadata_filtered/splits_with_ground_truth/nuimages/vehicle/Bicycle/nuimages_train_vehicle_patches_subset_Bicycle_full_image.json")
# since v0.8.1: the CLIP-filtered sets in all variants, in the annotation-filtered layout under clip_filtered/
clip_rel = PV.subset_manifest_rel("waymo", "vehicle", "semi-truck", "pad0-5_clip", PV.CLIP_SPLIT_DIR)
check("CLIP-filtered subset path", clip_rel == "clip_filtered/splits_with_ground_truth/waymo/vehicle/semi-truck/waymo_train_vehicle_patches_subset_semi-truck_pad0-5_clip.json")
check("CLIP-filtered subset parses", PV.parse_manifest_rel(clip_rel) == ("waymo", "vehicle", "semi-truck", "pad0-5_clip")
      and PV.manifest_split_dir(clip_rel) == PV.CLIP_SPLIT_DIR and PV.manifest_split_dir(PV.parent_manifest_rel("waymo", "vehicle", "nopad")) is None)
check("CLIP-filtered views stay in the CLIP-filtered split",
      PV.manifest_rel_for_variant(clip_rel, "full_image") == "clip_filtered/splits_with_ground_truth/waymo/vehicle/semi-truck/waymo_train_vehicle_patches_subset_semi-truck_full_image.json"
      and PV.manifest_rel_for_variant(clip_rel, "nopad") == "clip_filtered/splits_with_ground_truth/waymo/vehicle/semi-truck/waymo_train_vehicle_patches_subset_semi-truck.json")
check("the default split dir is still the annotation-filtered one",
      PV.subset_manifest_rel("nuimages", "vehicle", "Bicycle", "nopad") == "metadata_filtered/splits_with_ground_truth/nuimages/vehicle/Bicycle/nuimages_train_vehicle_patches_subset_Bicycle.json")
check("unknown split dir refused", raises(lambda: PV.subset_manifest_rel("waymo", "vehicle", "x", "nopad", "clip_filtered"), "split_dir must be one of"))
# the v0.1 CLIP-filtered manifests never resolve a view (their Waymo nopad / c0-0-0 paths show other objects)
for legacy in ("clip_filtered/waymo/train/vehicle/images/taxi/waymo_train_vehicle_patches_subset_taxi.json",
               "clip_filtered/waymo/train/vehicle/images_pad0-5_c0-0-0/taxi/waymo_train_vehicle_patches_subset_taxi_pad0-5_c0-0-0.json",
               "clip_filtered/waymo/train/vehicle/images_pad0-5_clip_bbox255-0-0_th5/taxi/waymo_train_vehicle_patches_pad0-5_clip_bbox255-0-0_th5_subset_taxi.json"):
    check(f"v0.1 CLIP-filtered manifest refused: {os.path.basename(legacy)}", raises(lambda: PV.parse_manifest_rel(legacy), "not an AD-Diff-Bench"))
for d, mode in (("pad0-5_clip", "clipped"), ("pad0-5_color0-0-0_bbox255-0-0_thickness5", "centered_red_bbox")):
    check(f"CLIP-filtered {d} tree infers {mode}", new_infer(f"/ws/v0.8.1/configs/clip_filtered/patches_with_padding/{d}/waymo/vehicle/taxi.yaml") == mode)
# the corrected copies of the v0.1 nopad / c0-0-0 CLIP-filtered trees keep their variant's register
for tree, mode in (("patches_no_padding_aligned", "no_context"), ("patches_with_padding/pad0-5_color0-0-0_aligned", "centered")):
    p = f"/ws/v0.8.1/configs/clip_filtered/{tree}/waymo/vehicle/taxi.yaml"
    check(f"CLIP-filtered {tree} infers {mode}", new_infer(p) == mode == old_infer(p))
check("frame paths", PV.frame_rel("waymo", "2:seg_1:155") == "extracted_context_variants/waymo/train/frames/seg_1/2_155.jpg"
      and PV.frame_rel("kitti", "training/image_2/000003.png") == "extracted_context_variants/kitti/train/frames/training/image_2/000003.jpg")
# bbox in the image of a variant: centred crop with black fill (negative top-left), clipped crop, full frame
pd_fill = {"bbox_top_left": [49, 185], "bbox_width": 178, "bbox_height": 61, "patch_top_left": [-40, 155], "patch_width": 356, "patch_height": 121}
check("bbox in a centred crop", PV.bbox_in_image(pd_fill) == ([89, 30, 267, 91], [356, 121]))
pd_clip = dict(pd_fill, patch_top_left=[0, 155], patch_width=316)
check("bbox in a clipped crop", PV.bbox_in_image(pd_clip) == ([49, 30, 227, 91], [316, 121]))
pd_full = dict(pd_fill, patch_top_left=[0, 0], patch_width=1242, patch_height=375)
check("bbox in a full frame", PV.bbox_in_image(pd_full) == ([49, 185, 227, 246], [1242, 375]))
check("bbox clipped to the image", PV.bbox_in_image(dict(pd_full, bbox_top_left=[-10, 300], bbox_width=100, bbox_height=100))[0] == [0, 300, 90, 375])
# v0.8.1 trees: a stored file smaller than its window -- the
# ZOD full frame stored at 1924 x 1084 for the 3848 x 2168 frame. The box stays in frame px (an identity field); the
# image size and the box come out in the STORED file's pixels, the top-left floored, the bottom-right ceiled.
pd_half = {"original_image_path": "single_frames/000247/camera_front_blur/000247_golf.jpg", "category": "Animal",
           "bbox_top_left": [1000, 1200], "bbox_width": 300, "bbox_height": 150, "patch_top_left": [0, 0],
           "patch_width": 3848, "patch_height": 2168, "stored_width": 1924, "stored_height": 1084}
check("halved full frame: an even box halves exactly; the stored size is the image size",
      PV.bbox_in_image(pd_half) == ([500, 600, 650, 675], [1924, 1084]))
check("halved full frame: odd corners round OUTWARD (floor the top-left, ceil the bottom-right), x and y separately",
      PV.bbox_in_image(dict(pd_half, bbox_top_left=[1001, 1203], bbox_width=302, bbox_height=152)) == ([500, 601, 652, 678], [1924, 1084]))
check("halved full frame: a box at the right / bottom edge maps to the stored edge; one past it is clipped there",
      PV.bbox_in_image(dict(pd_half, bbox_top_left=[3700, 2100], bbox_width=148, bbox_height=68))[0] == [1850, 1050, 1924, 1084]
      and PV.bbox_in_image(dict(pd_half, bbox_top_left=[3800, 2150], bbox_width=100, bbox_height=50))[0] == [1900, 1075, 1924, 1084])
check("halved full frame: a box outside the image is still refused",
      raises(lambda: PV.bbox_in_image(dict(pd_half, bbox_top_left=[3900, 100], bbox_width=50, bbox_height=50)), "outside its 1924x1084 stored image"))
check("stored size refused: one field without the other, larger than the window, not a positive integer",
      raises(lambda: PV.bbox_in_image({k: v for k, v in pd_half.items() if k != "stored_height"}), "but not ['stored_height']")
      and raises(lambda: PV.bbox_in_image(dict(pd_half, stored_width=4000)), "larger than its 3848x2168 window")
      and raises(lambda: PV.bbox_in_image(dict(pd_half, stored_width=1924.0)), "positive integer")
      and raises(lambda: PV.bbox_in_image(dict(pd_half, stored_height=0)), "positive integer"))
check("stored size equal to the window gives exactly the unscaled result (integer boxes)",
      PV.bbox_in_image(dict(pd_full, stored_width=1242, stored_height=375)) == PV.bbox_in_image(pd_full)
      and PV.bbox_in_image(dict(pd_clip, stored_width=316, stored_height=121)) == PV.bbox_in_image(pd_clip))
check("stored_width / stored_height are geometry, not identity: views still match variants on the frame-px box",
      set(PV.STORED_SIZE_FIELDS) <= set(PV.GEOMETRY_FIELDS) and not set(PV.STORED_SIZE_FIELDS) & set(PV.IDENTITY_FIELDS)
      and PV.identity(pd_half) == PV.identity(dict(pd_half, patch_width=1924, patch_height=1084, stored_width=None))
      and PV.object_key(pd_half) == PV.object_key({k: v for k, v in pd_half.items() if k not in PV.STORED_SIZE_FIELDS}))
_half_full = PV.bbox_in_image({k: v for k, v in pd_half.items() if k not in PV.STORED_SIZE_FIELDS})
check("halved full frame: rel1000 text equals the full-size frame's (exact halving of an even box)",
      PV.format_bbox(*PV.bbox_in_image(pd_half), "rel1000") == PV.format_bbox(*_half_full, "rel1000"))
check("rel1000", PV.format_bbox([89, 30, 267, 91], [356, 121], "rel1000") == "[250, 248, 750, 752]")
check("rel1", PV.format_bbox([89, 30, 267, 91], [356, 121], "rel1") == "[0.250, 0.248, 0.750, 0.752]")
check("pixels scaled to the size sent", PV.format_bbox([100, 50, 300, 150], [400, 200], "pixels", [200, 100]) == "[50, 25, 150, 75]")
check("unknown format refused", raises(lambda: PV.format_bbox([0, 0, 1, 1], [2, 2], "abs"), "must be one of"))

# ============================================================================ stage views: validation
own = "pad0-5_clip_bbox255-0-0_th5"
sv = PV.resolve_stage_view("proposer", None, own)
check("no view = default", sv.is_default and sv.patch_variant == own and sv.context_mode == "red_bbox")
sv = PV.resolve_stage_view("proposer", {"patch_variant": "full_image", "bbox_coordinates": "rel1000"}, own)
check("full frame + coordinates", not sv.is_default and sv.context_mode == "bbox_coords_full_image")
check("crop + coordinates on the clipped tree itself",
      PV.resolve_stage_view("proposer", {"bbox_coordinates": "rel1000"}, "pad0-5_clip").context_mode == "bbox_coords_clipped")
check("ranker view", PV.resolve_stage_view("ranker", {"patch_variant": "pad0-5_c0-0-0"}, own).context_mode == "centered")
for stage, spec, needle in [
    ("ranker", {"patch_variant": "full_image"}, "per-object"),
    ("ranker", {"bbox_coordinates": "rel1000"}, "only the proposer"),
    ("proposer", {"patch_variant": "full_image"}, "needs views.proposer.bbox_coordinates"),
    ("proposer", {"patch_variant": "pad0-5_c0-0-0_bbox255-0-0_th5", "bbox_coordinates": "rel1000"}, "already painted"),
    ("proposer", {"patch_variant": "nopad", "bbox_coordinates": "rel1000"}, "tight crop"),
    ("proposer", {"bbox_coordinates": "pixel"}, "must be one of"),
    ("proposer", {"patch_variant": "nope"}, "unknown patch variant"),
    ("proposer", {"variant": "nopad"}, "unknown keys"),
    ("judge", {}, "unknown stage"),
]:
    check(f"refused: {stage} {spec}", raises(lambda: PV.resolve_stage_view(stage, spec, own), needle))
check("a view on a config without data.patch_variant (v0.1) is refused", raises(lambda: PV.resolve_stage_view("ranker", {"patch_variant": "nopad"}, None), "data.patch_variant"))

# ============================================================================ view resolution on synthetic manifests
DATA = os.path.join(_TMP, "data")


def write_manifest(rel, entries, **hdr):
    os.makedirs(os.path.dirname(os.path.join(DATA, rel)), exist_ok=True)
    json.dump({**hdr, "patches": entries}, open(os.path.join(DATA, rel), "w"))


objs = [{"original_image_path": f"1:seg:{1000 + i // 2}", "bbox_top_left": [10 * i, 20], "bbox_width": 60, "bbox_height": 80,
         "category": "vehicle", "local_datetime": None, "weather": "sunny"} for i in range(40)]
objs[7] = dict(objs[6])          # an exact duplicate annotation (same frame, same box), as nuImages has one


def per_object(key, order, ds="waymo", cls="vehicle", geometry=None):
    out = []
    for pos, i in enumerate(order):
        pd = dict(objs[i], **(geometry(objs[i]) if geometry else {"patch_top_left": [0, 0], "patch_width": 1, "patch_height": 1}))
        e = {"patchpath": f"{PV.image_dir_rel(ds, cls, key)}/{PV.patch_filename(ds, cls, pos)}", "patch_data": pd}
        if PV.variant(key).since == "0.8.1":
            e["object_index"] = i
        out.append(e)
    return out


shuffled = list(range(40))
random.Random(5).shuffle(shuffled)
canon = list(range(40))
centre = lambda o: {"patch_top_left": [o["bbox_top_left"][0] - 30, o["bbox_top_left"][1] - 40], "patch_width": 120, "patch_height": 160}
parents = {
    "nopad": per_object("nopad", shuffled),                                         # Waymo-like: another order
    "pad0-5_clip_bbox255-0-0_th5": per_object("pad0-5_clip_bbox255-0-0_th5", canon),
    "pad0-5_c0-0-0": per_object("pad0-5_c0-0-0", list(reversed(canon)), geometry=centre),
    "pad0-5_clip": per_object("pad0-5_clip", canon),
}
parents["full_image"] = [{"patchpath": PV.frame_rel("waymo", objs[i]["original_image_path"]),
                          "patch_data": dict(objs[i], patch_top_left=[0, 0], patch_width=1920, patch_height=1280), "object_index": i} for i in canon]
for key, entries in parents.items():
    write_manifest(PV.parent_manifest_rel("waymo", "vehicle", key), entries, patch_variant=key if PV.variant(key).since == "0.8.1" else None)
# a subset ("night" = the first 10 objects) in every variant, in each variant's own parent order
for key, entries in parents.items():
    sub = [e for e in entries if next(i for i in range(40) if PV.object_key(objs[i]) == PV.object_key(e["patch_data"])) < 10]
    write_manifest(PV.subset_manifest_rel("waymo", "vehicle", "Night", key), sub, patch_variant=key)
data_block = lambda key: {"mode": "jsons", "patch_variant": key,
                          "group1_dir": PV.subset_manifest_rel("waymo", "vehicle", "Night", key),
                          "group2_dir": PV.parent_manifest_rel("waymo", "vehicle", key),
                          "dilution_dataset": PV.parent_manifest_rel("waymo", "vehicle", key)}
check("config_patch_variant cross-checks the manifests", PV.config_patch_variant(data_block("nopad")) == "nopad"
      and raises(lambda: PV.config_patch_variant(dict(data_block("nopad"), patch_variant="pad0-5_c0-0-0")), "is a 'nopad' manifest"))

res = PV.ViewResolver(DATA, data_block("nopad"), "pad0-5_c0-0-0")
ok = True
for e in parents["nopad"]:
    v = res.entry(e["patchpath"])
    ok &= PV.object_key(v["patch_data"]) == PV.object_key(e["patch_data"])
check("view maps every object by identity across different orders", ok)
check("duplicate annotations map one-to-one", len({res.entry(e["patchpath"])["patchpath"] for e in parents["nopad"]}) == 40)
full = PV.ViewResolver(DATA, data_block("nopad"), "full_image")
e0 = parents["nopad"][3]
check("full-frame view -> the object's frame", full.entry(e0["patchpath"])["patchpath"] == PV.frame_rel("waymo", e0["patch_data"]["original_image_path"]))

items = [{"path": os.path.join(DATA, e["patchpath"]), "group_name": "Vehicle"} for e in parents["nopad"][5:25]]
r_c = PV.ViewResolver(DATA, data_block("nopad"), "pad0-5_c0-0-0")
out = PV.stage_view_items(items, DATA, True, full, r_c)
check("stage items keep order and group names, carry the identity",
      [o[PV.ITEM_OBJECT] for o in out] == [e["patchpath"] for e in parents["nopad"][5:25]] and all(o["group_name"] == "Vehicle" for o in out))
check("proposer sees the frame, with the object's box in frame pixels",
      all(o["path"].endswith(PV.frame_rel("waymo", e["patch_data"]["original_image_path"])) and o[PV.ITEM_BBOX][:2] == e["patch_data"]["bbox_top_left"]
          and o[PV.ITEM_IMAGE_SIZE] == [1920, 1280] for o, e in zip(out, parents["nopad"][5:25])))
rv = PV.ranker_view_items(out)
check("ranker sees the centred patch of the SAME object",
      all(PV.object_key(r_c.entry(e["patchpath"])["patch_data"]) == PV.object_key(e["patch_data"]) and
          r["path"] == os.path.abspath(os.path.join(DATA, r_c.entry(e["patchpath"])["patchpath"])) and set(r) == {"path", "group_name"}
          for r, e in zip(rv, parents["nopad"][5:25])))
own_items = PV.stage_view_items(items, DATA, False, None, None)
check("no resolver -> own paths for both stages", all(o["path"] == i["path"] and o[PV.ITEM_RANKER_PATH] == i["path"] for o, i in zip(own_items, items)))
check("ranker items without views refused", raises(lambda: PV.ranker_view_items(items), "carry no"))
json.dumps(out)   # the result store must be able to carry them (sweeps/sweep_worker.py)
check("stage items are plain JSON", True)
# a variant holding a different object, or a different number of objects, is refused
bad = [dict(e) for e in parents["pad0-5_c0-0-0"]]
bad[3] = dict(bad[3], patch_data=dict(bad[3]["patch_data"], bbox_top_left=[999, 999]))
write_manifest(PV.parent_manifest_rel("waymo", "vehicle", "pad0-5_c0-0-0"), bad)
check("view onto a manifest with a foreign object refused", raises(lambda: PV.ViewResolver(DATA, data_block("nopad"), "pad0-5_c0-0-0"), "is not in"))
write_manifest(PV.parent_manifest_rel("waymo", "vehicle", "pad0-5_c0-0-0"), parents["pad0-5_c0-0-0"][:-1])
check("view onto a shorter manifest refused", raises(lambda: PV.ViewResolver(DATA, data_block("nopad"), "pad0-5_c0-0-0"), "not the same objects"))
bad = [dict(e) for e in parents["pad0-5_c0-0-0"]]
bad[2] = dict(bad[2], patch_data=dict(bad[2]["patch_data"], weather="rain"))
write_manifest(PV.parent_manifest_rel("waymo", "vehicle", "pad0-5_c0-0-0"), bad)
check("same box but other identity fields refused", raises(lambda: PV.ViewResolver(DATA, data_block("nopad"), "pad0-5_c0-0-0"), "other identity fields"))
write_manifest(PV.parent_manifest_rel("waymo", "vehicle", "pad0-5_c0-0-0"), parents["pad0-5_c0-0-0"])

# ============================================================================ prompts: additive only
from components import prompts as P  # noqa: E402
# sha256[:16] of every prompt value that existed before the variants were added (str: utf-8; tuple: json of the list).
# New registers may join the dict prompts; these values never change (a changed prompt changes every result and cache key).
ORIGINAL_PROMPTS = {
    ("CLIP_FRIENDLY", None): "83ff337381d17eb9",
    ("_VLM_PROMPT_FULL_IMAGE", None): "964f83886888cd11",
    ("VLM_PROMPT", "full_image"): "964f83886888cd11",
    ("VLM_PROMPT", "no_context_patch"): "d469ec5ec3fd7041",
    ("VLM_PROMPT", "centered_patch"): "b12b615103a221bd",
    ("VLM_PROMPT", "red_bbox_patch"): "68629cf92498d0c5",
    ("VLM_SYSTEM_PROMPT", None): "d8e94128dde78fe0",
    ("VLM_USER_PROMPT_GROUP_1", None): "6ac023a00c39d8bc",
    ("VLM_USER_PROMPT_GROUP_2", None): "bff14468c241f12a",
    ("VLM_USER_PROMPT_RESPONSE", "full_image"): "b8166394543fa035",
    ("VLM_USER_PROMPT_RESPONSE", "no_context_patch"): "5559061ffcd29d2c",
    ("VLM_USER_PROMPT_RESPONSE", "centered_patch"): "0fac834ad71f6bd5",
    ("VLM_USER_PROMPT_RESPONSE", "red_bbox_patch"): "f2f7917284c27652",
    ("VLM_SYSTEM_PROMPT_ZEROSHOT", None): "acfb01174bd8f635",
    ("CLIP_FRIENDLY_ZEROSHOT", None): "bacf3b508eef8d93",
    ("AUTOINTERP_SYSTEM_PROMPT", None): "2285c53555df5ea0",
    ("INVERSION_PROMPT", None): "cc46b87789d9fb93",
    ("REGISTER_NORMALIZATION_PROMPT", None): "e4560550ae80e578",
    ("CAPTIONING_PROMPT", "full_image"): "b9dd656520e3ede8",
    ("CAPTIONING_PROMPT", "no_context_patch"): "371c734ad829a5e4",
    ("CAPTIONING_PROMPT", "centered_patch"): "524e1537cdf7618a",
    ("CAPTIONING_PROMPT", "red_bbox_patch"): "64955aefc57fe49c",
    ("FEATURE_PROMPT", None): "c67ba4e512711d75",
    ("CROP_PROMPT", None): "255a753c2c12b735",
    ("CROP_PROMPT_SEPARATE", None): "60b3b676452b6429",
    ("CROP_LAYOUTS", None): "de4098361dc07fe8",
    ("CROP_GROUP_A_PROMPT", None): "6e53d6fedc8b504e",
    ("CROP_GROUP_B_PROMPT", None): "8169baccc0e60f75",
    ("CROP_GROUPS_RESPONSE_PROMPT", None): "0f65072c7a756761",
}


def _digest(v):
    b = json.dumps(list(v)).encode() if isinstance(v, tuple) else v.encode()
    return hashlib.sha256(b).hexdigest()[:16]


def _prompt(name, key):
    v = getattr(P, name, None)
    return v if key is None else (v or {}).get(key)


changed = [f"{n}[{k}]" if k else n for (n, k), want in ORIGINAL_PROMPTS.items()
           if not isinstance(_prompt(n, k), (str, tuple)) or _digest(_prompt(n, k)) != want]
check(f"every original prompt value is byte-identical (pinned sha256; changed: {changed})", not changed)
for mode in PV.CONTEXT_MODES:
    check(f"{mode}: VLM_USER_PROMPT_RESPONSE and CAPTIONING_PROMPT have an entry",
          f"{mode}_patch" in P.VLM_USER_PROMPT_RESPONSE and f"{mode}_patch" in P.CAPTIONING_PROMPT)
    check(f"{mode}: VLM_PROMPT has an entry iff it is not a coordinate register",
          (f"{mode}_patch" in P.VLM_PROMPT) == (mode not in PV.COORDINATE_CONTEXT_MODES))
from serve.utils_general import get_context_prompt  # noqa: E402
txt = get_context_prompt("VLM_USER_PROMPT_RESPONSE", "bbox_coords_full_image", True, bbox_coordinates="rel1000")
check("coordinate register: format filled in", "{coordinate_format}" not in txt and "relative coordinates from 0 to 1000" in txt)
check("coordinate register without a format refused",
      raises(lambda: get_context_prompt("VLM_USER_PROMPT_RESPONSE", "bbox_coords_clipped", True), "needs a bbox coordinate format"))
check("missing register named in the error", raises(lambda: get_context_prompt("VLM_PROMPT", "bbox_coords_clipped"), "has no entry for context mode"))
check("original registers unchanged through get_context_prompt",
      _digest(get_context_prompt("VLM_USER_PROMPT_RESPONSE", "red_bbox")) == ORIGINAL_PROMPTS[("VLM_USER_PROMPT_RESPONSE", "red_bbox_patch")])

# ============================================================================ the VLM request: unchanged without texts
import serve.utils_vlm as U  # noqa: E402


class _Client:
    def __init__(self):
        outer = self

        class _C:
            class completions:
                @staticmethod
                def create(**kw):
                    outer.kw = kw
                    msg = type("M", (), {"content": "* a\n* b", "reasoning_content": ""})()
                    return type("R", (), {"choices": [type("Ch", (), {"message": msg, "finish_reason": "stop"})()]})()
        self.chat = _C()


client = _Client()
U.get_openai_client = lambda *a, **k: client
U.get_server_version = lambda *a, **k: "test"
U.get_server_fingerprint = lambda *a, **k: "test"
U.USE_CACHE = False
img = os.path.join(_TMP, "x.jpg")
from PIL import Image  # noqa: E402
Image.new("RGB", (8, 8)).save(img)
U.get_vlm_output([img, img], "P1", "Qwen/Qwen3-VL-30B-A3B-Instruct", "localhost", images2=[img], prompt2="P2", prompt3="P3", system_prompt="S")
content = client.kw["messages"][1]["content"]
check("no texts: [P1, img, img, P2, img, P3] exactly as before",
      [c["type"] if c["type"] == "image_url" else c["text"] for c in content] == ["P1", "image_url", "image_url", "P2", "image_url", "P3"])
U.get_vlm_output([img, img], "P1", "Qwen/Qwen3-VL-30B-A3B-Instruct", "localhost", images2=[img], prompt2="P2", prompt3="P3",
                 image_texts=["a1", "a2"], image_texts2=["b1"])
content = client.kw["messages"][0]["content"]
check("texts interleaved before each image",
      [c["type"] if c["type"] == "image_url" else c["text"] for c in content] == ["P1", "a1", "image_url", "a2", "image_url", "P2", "b1", "image_url", "P3"])
check("text/image count mismatch refused", raises(lambda: U.get_vlm_output([img], "P", "Qwen/Qwen3-VL-30B-A3B-Instruct", "h", image_texts=["a", "b"]), "2 texts for 1 images"))

# ============================================================================ proposers with coordinates (stubbed VLM)
import components.proposer as PR  # noqa: E402
from numpy import random as npr  # noqa: E402
calls = []
PR.get_vlm_output = lambda *a, **k: (calls.append((a, k)), "* first\n* second")[1]
coord_items = [dict(o) for o in out[:3]]
base_args = {"method": "VLMMultipleImageProposer", "model": "Qwen/Qwen3-VL-30B-A3B-Instruct", "num_rounds": 1, "num_samples": 3,
             "prompt1": "VLM_USER_PROMPT_GROUP_1", "prompt2": "VLM_USER_PROMPT_GROUP_2", "prompt3": "VLM_USER_PROMPT_RESPONSE",
             "system_prompt": "VLM_SYSTEM_PROMPT", "context_mode_is_benchmark_patch": True}
p = PR.VLMMultipleImageProposer({**base_args, "context_mode": "bbox_coords_full_image", "bbox_coordinates": "rel1000"}, npr.default_rng(0))
p.get_hypotheses(coord_items, coord_items)
a, k = calls[-1]
want = [P.IMAGE_BBOX_LABEL.format(group="A", index=i + 1, bbox=PV.format_bbox(it[PV.ITEM_BBOX], it[PV.ITEM_IMAGE_SIZE], "rel1000"))
        for i, it in enumerate(coord_items)]
check("multi-image proposer: one label per image with its own box", k["image_texts"] == want and k["image_texts2"][0].startswith("Group B, image 1:"))
check("multi-image proposer: response prompt explains the coordinates", "relative coordinates from 0 to 1000" in k["prompt3"])
p0 = PR.VLMMultipleImageProposer({**base_args, "context_mode": "red_bbox"}, npr.default_rng(0))
p0.get_hypotheses(items[:3], items[:3])
a, k = calls[-1]
check("multi-image proposer without coordinates: no texts, the original prompts",
      k["image_texts"] is None and k["image_texts2"] is None
      and _digest(k["prompt3"]) == ORIGINAL_PROMPTS[("VLM_USER_PROMPT_RESPONSE", "red_bbox_patch")]
      and _digest(a[1]) == ORIGINAL_PROMPTS[("VLM_USER_PROMPT_GROUP_1", None)])
check("coordinate register without a format refused by the proposer",
      raises(lambda: PR.VLMMultipleImageProposer({**base_args, "context_mode": "bbox_coords_clipped"}, npr.default_rng(0)), "needs proposer bbox_coordinates"))
check("coordinate item without a box refused", raises(lambda: p.get_hypotheses(items[:3], items[:3]), "carries no bounding box"))
calls.clear()
cap = [dict(o) for o in out[:2]]
PR.caption_dataset(cap, {"model": "Qwen/Qwen3-VL-30B-A3B-Instruct", "prompt": "CAPTIONING_PROMPT"}, "bbox_coords_full_image", "h", True, bbox_coordinates="rel1000")
want_instr = P.CAPTIONING_PROMPT["bbox_coords_full_image_patch"].replace("{coordinate_format}", PV.COORDINATE_FORMAT_DESCRIPTIONS["rel1000"])
check("captioner with coordinates: the box label is the text before the image, the shared instruction the text after it, no {bbox} anywhere",
      len(calls) == 2 and all(c[1].get("prompt3") == want_instr and "image_texts" not in c[1] for c in calls)
      and "{bbox}" not in want_instr and "stated right before this image" in want_instr and "relative coordinates from 0 to 1000" in want_instr
      and sorted(c[0][1] for c in calls) == sorted(P.CAPTION_BBOX_LABEL.format(bbox=PV.format_bbox(i[PV.ITEM_BBOX], i[PV.ITEM_IMAGE_SIZE], "rel1000")) for i in cap))
a, k = calls[-1]
check("captioner with coordinates: the request reads [label, image, instruction] -- the sweeps' shape for one image",
      [c["type"] if c["type"] == "image_url" else c["text"] for c in U.vlm_messages(a[1], [a[0]], prompt3=k["prompt3"])[0]["content"]] == [a[1], "image_url", k["prompt3"]])
check("no caption prompt carries {bbox} any more; the three coordinate ones say where the box is",
      all("{bbox}" not in v for v in P.CAPTIONING_PROMPT.values()) and all("stated right before this image" in P.CAPTIONING_PROMPT[f"{m}_patch"] for m in PV.COORDINATE_CONTEXT_MODES))
calls.clear()
PR.caption_dataset([dict(i) for i in items[:2]], {"model": "Qwen/Qwen3-VL-30B-A3B-Instruct", "prompt": "CAPTIONING_PROMPT"}, "red_bbox", "h", True)
check("captioner without coordinates: the original prompt as the only text (no prompt3, no image_texts)",
      all(_digest(c[0][1]) == ORIGINAL_PROMPTS[("CAPTIONING_PROMPT", "red_bbox_patch")] and "prompt3" not in c[1] and "image_texts" not in c[1]
          for c in calls) and len(calls) == 2)

# ============================================================================ the painted full-frame view (paint_bbox)
sv_fb = PV.resolve_stage_view("proposer", {"patch_variant": "full_image", "paint_bbox": True}, "pad0-5_c0-0-0")
check("view: full_image + paint_bbox resolves to the red_bbox_full_image register, needs the box, is not the default",
      sv_fb.context_mode == "red_bbox_full_image" and sv_fb.needs_bbox and not sv_fb.is_default and sv_fb.paint_bbox and sv_fb.bbox_coordinates is None
      and "red_bbox_full_image" in PV.CONTEXT_MODES and PV.PAINT_CONTEXT_MODES == ("red_bbox_full_image",)
      and PV.VIEW_KEYS == ("patch_variant", "bbox_coordinates", "paint_bbox") and PV.PAINT_BBOX_COLOR == (255, 0, 0) and PV.PAINT_BBOX_THICKNESS == 5)
check("view: the earlier resolutions keep paint_bbox False (coordinate view, default view, paint_bbox: false)",
      not PV.resolve_stage_view("proposer", {"patch_variant": "full_image", "bbox_coordinates": "rel1000"}, "pad0-5_c0-0-0").paint_bbox
      and PV.resolve_stage_view("proposer", None, "pad0-5_c0-0-0").is_default and PV.resolve_stage_view("proposer", {"paint_bbox": False}, "pad0-5_c0-0-0").is_default)
check("view refused: on the ranker, with coordinates, on an already painted variant, on a crop with a painted twin, on nopad, non-boolean, and full_image without either",
      raises(lambda: PV.resolve_stage_view("ranker", {"patch_variant": "pad0-5_c0-0-0", "paint_bbox": True}, "pad0-5_c0-0-0"), "only the proposer")
      and raises(lambda: PV.resolve_stage_view("proposer", {"patch_variant": "full_image", "paint_bbox": True, "bbox_coordinates": "rel1000"}, "pad0-5_c0-0-0"), "mark the object twice")
      and raises(lambda: PV.resolve_stage_view("proposer", {"patch_variant": "pad0-5_clip_bbox255-0-0_th5", "paint_bbox": True}, "pad0-5_c0-0-0"), "already painted")
      and raises(lambda: PV.resolve_stage_view("proposer", {"patch_variant": "pad0-5_c0-0-0", "paint_bbox": True}, "pad0-5_c0-0-0"), "painted twin")
      and raises(lambda: PV.resolve_stage_view("proposer", {"patch_variant": "nopad", "paint_bbox": True}, "pad0-5_c0-0-0"), "IS the bounding box")
      and raises(lambda: PV.resolve_stage_view("proposer", {"patch_variant": "full_image", "paint_bbox": "yes"}, "pad0-5_c0-0-0"), "true or false")
      and raises(lambda: PV.resolve_stage_view("proposer", {"patch_variant": "full_image"}, "pad0-5_c0-0-0"), "paint_bbox"))
check("prompts: the red_bbox_full_image register exists for the three dict prompts and differs from F's group sentence only in how the object is marked",
      all("red_bbox_full_image_patch" in d for d in (P.VLM_USER_PROMPT_RESPONSE, P.CAPTIONING_PROMPT, P.VLM_PROMPT))
      and P._GROUP_CONTEXT["red_bbox_full_image"] == P._GROUP_CONTEXT["bbox_coords_full_image"].replace(
          "is the one inside the bounding box stated right before that image " + P._COORDS_SPEC, "is highlighted with a red bounding box")
      and "highlighted with a red bounding box" in P.VLM_USER_PROMPT_RESPONSE["red_bbox_full_image_patch"] and "{bbox}" not in P.CAPTIONING_PROMPT["red_bbox_full_image_patch"])
MQ = "Qwen/Qwen3-VL-30B-A3B-Instruct"
paints = [{"bbox": [10, 20, 30, 40], "color": [255, 0, 0], "thickness": 5}, None]
k_plain = U.vlm_cache_key(["/x/a.jpg", "/x/b.jpg"], "p", MQ, greedy=True, max_image_edge=1120)
k_paint = U.vlm_cache_key(["/x/a.jpg", "/x/b.jpg"], "p", MQ, greedy=True, max_image_edge=1120, image_paints=paints)
check("key: `#paint=...` after `#max_image_edge` on the painted image only; without paints the key is as before",
      "#max_image_edge=1120#paint=bbox255-0-0-th5@10,20,30,40" in k_paint and k_paint.count("#paint=") == 1 and k_plain != k_paint
      and k_plain == U.vlm_cache_key(["/x/a.jpg", "/x/b.jpg"], "p", MQ, greedy=True, max_image_edge=1120, image_paints=None) and "#paint" not in k_plain
      and "#paint=bbox255-0-0-th5@1,2,3,4" in U.vlm_cache_key(["/x/a.jpg"], "p", MQ, image_paints=[{"bbox": [1, 2, 3, 4], "color": [255, 0, 0], "thickness": 5}]))
check("paint spec refused: missing keys, empty box, zero thickness; a mismatched count is refused by get_vlm_output",
      raises(lambda: U.paint_tag({"bbox": [1, 2, 3, 4]}), "paint spec") and raises(lambda: U.paint_tag({"bbox": [5, 2, 3, 4], "color": [255, 0, 0], "thickness": 5}), "empty box")
      and raises(lambda: U.paint_tag({"bbox": [1, 2, 3, 4], "color": [255, 0, 0], "thickness": 0}), "no thickness")
      and raises(lambda: U.get_vlm_output([img], "P", MQ, "h", image_paints=[None, None]), "2 paint specs for 1 images"))
check("messages: a paint reaches image_ref with its image; no paints -> image_ref(path, None)",
      [c.get("text") or c["image_url"]["url"] for c in U.vlm_messages("P1", [img, img], image_paints=[paints[0], None], image_ref=lambda p, paint=None: f"{os.path.basename(p)}|{paint is not None}")[0]["content"]]
      == ["P1", "x.jpg|True", "x.jpg|False"])
import io as _io, base64 as _b64  # noqa: E402
frame = os.path.join(_TMP, "frame.jpg")
Image.new("RGB", (640, 480), (40, 120, 200)).save(frame, quality=95)
paint = {"bbox": [100, 100, 300, 260], "color": [255, 0, 0], "thickness": 5}
dec = lambda b64: Image.open(_io.BytesIO(_b64.b64decode(b64))).convert("RGB")
nat, cap, plain = dec(U.get_image_base64(frame, None, paint)), dec(U.get_image_base64(frame, 320, paint)), dec(U.get_image_base64(frame, 320))
reddish = lambda px: px[0] > 150 and px[1] < 110 and px[2] < 130
bluish = lambda px: px[0] < 110 and px[2] > 140
check("paint: at native resolution the band from the box edge 4 px outward is red; inside the box and the rest of the frame keep their colour",
      nat.size == (640, 480) and all(reddish(nat.getpixel(p)) for p in [(98, 180), (302, 180), (200, 98), (200, 262)])
      and all(bluish(nat.getpixel(p)) for p in [(90, 180), (110, 180), (200, 180), (500, 400)]))
check("paint: with a cap the box is painted BEFORE the downscale (the band survives at half size); the unpainted capped image is unchanged",
      cap.size == (320, 240) and reddish(cap.getpixel((49, 90))) and all(bluish(cap.getpixel(p)) for p in [(40, 90), (60, 90), (250, 200)])
      and plain.size == (320, 240) and bluish(plain.getpixel((49, 90))) and plain.tobytes() == dec(U.get_image_base64(frame, 320, None)).tobytes())
calls.clear()
pfb = PR.VLMMultipleImageProposer({**base_args, "context_mode": "red_bbox_full_image", "paint_bbox": True}, npr.default_rng(0))
# Version 0.x.1: the painted full-frame view (red box) on a halved ZOD frame. The proposer paints exactly ITEM_BBOX, i.e. bbox_in_image's floor/ceil
# box in the STORED image's pixels (odd corners: y0 1203 -> 601, where round-half-to-even would give 602), at 5 px.
half = os.path.join(_TMP, "half_frame.jpg")
Image.new("RGB", (1924, 1084), (40, 120, 200)).save(half, quality=95)
hbox, hsize = PV.bbox_in_image(dict(pd_half, bbox_top_left=[1001, 1203], bbox_width=302, bbox_height=152))
half_items = [{"path": half, "group_name": g, PV.ITEM_BBOX: hbox, PV.ITEM_IMAGE_SIZE: hsize} for g in ("A", "A", "A")]
pfb.get_hypotheses(half_items, half_items)
hpaint = calls[-1][1]["image_paints"][0]
hp = dec(U.get_image_base64(half, None, hpaint))
check("painted halved frame (version 0.x.1): the paint spec is the floor/ceil box in stored px with the paper's colour and 5 px",
      hbox == [500, 601, 652, 678] and hsize == [1924, 1084]
      and hpaint == {"bbox": [500, 601, 652, 678], "color": [255, 0, 0], "thickness": 5})
check("painted halved frame (version 0.x.1): the image stays 1924 x 1084; the band 2 px outside each edge is red, inside and away from it blue",
      hp.size == (1924, 1084) and all(reddish(hp.getpixel(p)) for p in [(498, 640), (654, 640), (576, 599), (576, 680)])
      and all(bluish(hp.getpixel(p)) for p in [(492, 640), (508, 640), (576, 640), (1500, 900)]))
calls.clear()
pfb.get_hypotheses(coord_items, coord_items)
a, k = calls[-1]
check("proposer: one paint spec per image with its own box, the paper's colour and thickness, no labels; the response prompt is the painted register",
      k["image_paints"] == [{"bbox": list(it[PV.ITEM_BBOX]), "color": [255, 0, 0], "thickness": 5} for it in coord_items] and len(k["image_paints2"]) == 3
      and k["image_texts"] is None and k["image_texts2"] is None and "highlighted with a red bounding box" in k["prompt3"])
p.get_hypotheses(coord_items, coord_items)
check("proposer: the painted register without paint_bbox is refused; a coordinate view passes no paints; an item without a box is refused",
      raises(lambda: PR.VLMMultipleImageProposer({**base_args, "context_mode": "red_bbox_full_image"}, npr.default_rng(0)), "needs proposer paint_bbox")
      and calls[-1][1]["image_paints"] is None and calls[-1][1]["image_paints2"] is None
      and raises(lambda: pfb.get_hypotheses(items[:3], items[:3]), "carries no bounding box"))

# ============================================================================ main.py's guards (extracted, main is not imported: torch)
main_src = open(os.path.join(REPO, "main.py")).read()
ns = {"PV": PV, "os": os, "Dict": dict, "List": list, "Tuple": tuple, "data_dir": DATA, "print": lambda *a, **k: None}
resolve_stage_views = function_from_source(main_src, "resolve_stage_views", ns)
check_patch_variant = function_from_source(main_src, "check_patch_variant", ns)
apply_stage_views = function_from_source(main_src, "apply_stage_views", ns)


def run_args(views, ranker="CLIPRanker", proposer="VLMMultipleImageProposer", key="nopad", ctx="no_context"):
    return {"views": views, "data": data_block(key), "ranker": {"method": ranker}, "proposer": {"method": proposer}, "context_mode": ctx}


a = run_args(None)
resolve_stage_views(a)
check("no views block: args untouched", "stage_views" not in a)
a = run_args({"proposer": None, "ranker": {}})
resolve_stage_views(a)
check("all-default views: args untouched", "stage_views" not in a)
a = run_args({"proposer": {"patch_variant": "full_image", "bbox_coordinates": "rel1000"}, "ranker": {"patch_variant": "pad0-5_c0-0-0"}})
resolve_stage_views(a)
check("views resolved", a["stage_views"]["proposer"]["context_mode"] == "bbox_coords_full_image" and a["stage_views"]["ranker"]["context_mode"] == "centered")
d1, d2 = apply_stage_views(a, items[:4], items[4:9])
check("apply_stage_views: both groups mapped, ranker paths attached", len(d1) == 4 and len(d2) == 5 and all(PV.ITEM_RANKER_PATH in i and PV.ITEM_BBOX in i for i in d1 + d2))
check("NullRanker + ranker view refused", raises(lambda: resolve_stage_views(run_args({"ranker": {"patch_variant": "pad0-5_c0-0-0"}}, ranker="NullRanker")), "NullRanker"))
check("coordinates for a proposer without per-image boxes refused",
      raises(lambda: resolve_stage_views(run_args({"proposer": {"patch_variant": "full_image", "bbox_coordinates": "rel1000"}}, proposer="VLMProposer")), "cannot take one box per image"))
check("views on a csv-mode config refused", raises(lambda: resolve_stage_views({"views": {"ranker": {"patch_variant": "nopad"}}, "data": {"mode": "csv"}}), "jsons-mode"))
check("unknown views key refused", raises(lambda: resolve_stage_views(run_args({"rankers": {}})), "views must be a mapping"))
check_patch_variant(run_args(None), "x.yaml")
check("patch_variant agrees with the path-inferred register", True)
check("patch_variant contradicting the register refused", raises(lambda: check_patch_variant(run_args(None, ctx="red_bbox"), "x.yaml"), "declares data.patch_variant"))
check("v0.1 config: no check", check_patch_variant({"data": {"mode": "jsons", "group1_dir": "a"}, "context_mode": "red_bbox"}, "x") is None)

print(f"\n{len(PASSED)} checks passed")
