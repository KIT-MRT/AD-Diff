"""A miniature AD-Diff-Bench v0.8.1 tree for tests/test_recreate_benchmark_variants.py.

make_tree(root) writes, below root:
  raw/kitti/training/image_2/00000{1,2}.png       two synthetic KITTI frames (120 x 80)
  raw/zod/single_frames/000007/camera_front_blur/f.jpg   one synthetic ZOD frame (3848 x 2168)
  tree/                                           configs/, ad-datasets/, reports/, web_scraped/ like the real tree.
    Every image is rendered from those frames with the benchmark's own code (data/extract_image_patches.py crop /
    paint_bbox, PIL JPEG defaults; ZOD frames halved), so recreation must reproduce it byte for byte.
  zod_objects/, web_v01/                          the other two build inputs
It returns a dict of the paths and the counts the tests expect.
"""
from __future__ import annotations

import gzip
import importlib.util
import io
import json
import os

import numpy as np
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from components import patch_views as PV  # noqa: E402
from components import index_sets as IS  # noqa: E402

SITE = "/data/site/zod/derived_objects/1"     # an absolute input path as recorded by the extraction
VARIANTS_IN_TREE = ("nopad", "pad0-5_c0-0-0", "pad0-5_c0-0-0_bbox255-0-0_th5", "full_image", "pad0-5_clip")
MF_SUBS = ("splits_with_ground_truth", "multi_difference", "null_difference/single", "null_difference/multi",
           "null_comparison/single", "null_comparison/multi", "dilution_null/single", "dilution_null/multi")
VDIR_OF = {"nopad": "patches_no_padding", "pad0-5_c0-0-0": "patches_with_padding/pad0-5_color0-0-0",
           "pad0-5_c0-0-0_bbox255-0-0_th5": "patches_with_padding/pad0-5_color0-0-0_bbox255-0-0_thickness5"}
CLIP_VDIR_OF = {"nopad": "patches_no_padding_aligned", "pad0-5_c0-0-0": "patches_with_padding/pad0-5_color0-0-0_aligned",
                "pad0-5_c0-0-0_bbox255-0-0_th5": "patches_with_padding/pad0-5_color0-0-0_bbox255-0-0_thickness5"}


def eip():
    spec = importlib.util.spec_from_file_location("extract_image_patches", os.path.join(REPO, "data", "extract_image_patches.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def jpeg(img) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    return buf.getvalue()


def synthetic(w, h, seed):
    r = np.random.default_rng(seed)
    a = (r.integers(0, 255, (h // 8 + 1, w // 8 + 1, 3), dtype=np.uint8)).repeat(8, 0).repeat(8, 1)[:h, :w]
    return Image.fromarray(a, "RGB")


def wjson(path, obj, indent=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=indent)


def wbytes(path, b):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(b)


def render(E, frame, bbox, key, legacy=False):
    v = PV.variant(key)
    if v.full_frame:
        return jpeg(frame), [0, 0], list(frame.size)
    if legacy:
        return jpeg(frame.crop(tuple(bbox))), None, None
    img = frame.copy() if v.painted_bbox else frame
    if v.painted_bbox:
        img = E.paint_bbox(img, bbox, color=v.bbox_color, thickness=v.bbox_thickness)
    patch, tl = E.crop(img, bbox=bbox, pad_factor=v.pad_factor, fill_color=v.fill_color)
    return jpeg(patch), list(tl), list(patch.size)


def make_dataset(E, ad, ds, cls, frames, objects, zod=False):
    """objects: [(frame key, bbox)]; frames: {frame key (original_image_path): PIL image}. Writes the 5 variants.
    KITTI object 0 has no stored geometry in nopad (the October 2025 tight crops)."""
    for key in VARIANTS_IN_TREE:
        ents = []
        for i, (oip, bbox) in enumerate(objects):
            frame = frames[oip]
            legacy = key == "nopad" and not zod and i == 0          # one KITTI tight crop without stored geometry
            if PV.variant(key).full_frame:
                pp = PV.frame_rel(ds, oip)
                fr = frame.reduce(2) if zod else frame
                data = jpeg(fr)
                tl, size = [0, 0], list(frame.size)
            else:
                pp = f"{PV.image_dir_rel(ds, cls, key)}/{PV.patch_filename(ds, cls, i)}"
                data, tl, size = render(E, frame, bbox, key, legacy)
            wbytes(os.path.join(ad, pp), data)
            pd = {"original_image_path": oip, "bbox_width": bbox[2] - bbox[0], "bbox_height": bbox[3] - bbox[1],
                  "bbox_top_left": [bbox[0], bbox[1]], "location": None, "category": cls}
            if tl is not None:
                pd.update(patch_width=size[0], patch_height=size[1], patch_top_left=tl)
            if zod and PV.variant(key).full_frame:
                pd.update(stored_width=frame.size[0] // 2, stored_height=frame.size[1] // 2)
            ents.append({"patchpath": pp, "patch_data": pd, "object_index": i})
        hdr = {"dataset_name": ds, "class_name": cls, "split": "train", "patch_variant": key}
        if zod:
            hdr.update(zod_objects=SITE, generated_by="zod_extract_patches.py")
            man = dict(hdr, num_patches=len(ents), patches=ents)
            wjson(os.path.join(ad, PV.parent_manifest_rel(ds, cls, key)), man)
        else:
            man = {"dataset_name": ds, "class_name": cls, "split": "train", "patches": ents, "patch_variant": key}
            wjson(os.path.join(ad, PV.parent_manifest_rel(ds, cls, key)), man, indent=2)


def make_tree(root: str) -> dict:
    E = eip()
    raw, tree = os.path.join(root, "raw"), os.path.join(root, "tree")
    ad = os.path.join(tree, "ad-datasets")
    # ---- KITTI Car: 4 objects in 2 frames
    kf = {"training/image_2/000001.png": synthetic(120, 80, 1), "training/image_2/000002.png": synthetic(120, 80, 2)}
    for oip, im in kf.items():
        os.makedirs(os.path.dirname(os.path.join(raw, "kitti", oip)), exist_ok=True)
        im.save(os.path.join(raw, "kitti", oip))
    # 6 objects per frame: inside the frame, at its corners and edges (the enlarged crops leave the frame)
    boxes = [[10, 10, 40, 30], [90, 50, 118, 79], [0, 0, 20, 20], [50, 20, 80, 60], [100, 0, 120, 15], [30, 60, 60, 80]]
    kobj = [(f"training/image_2/00000{f}.png", b) for f in (1, 2) for b in boxes]
    make_dataset(E, ad, "kitti", "Car", kf, kobj)
    # ---- ZOD Vehicle: 2 objects in one full-size frame
    zoip = "single_frames/000007/camera_front_blur/f.jpg"
    zf = {zoip: synthetic(3848, 2168, 7)}
    wbytes(os.path.join(raw, "zod", zoip), jpeg(zf[zoip]))
    zf = {zoip: Image.open(os.path.join(raw, "zod", zoip)).convert("RGB")}        # the decoded raw frame
    zboxes = [[100, 200, 300, 500], [3700, 2000, 3848, 2168], [0, 0, 60, 120], [1900, 1000, 1960, 1013], [2000, 50, 2500, 900],
              [10, 2100, 400, 2168], [3000, 1500, 3100, 1600], [500, 500, 551, 560], [1200, 300, 1300, 340], [3800, 0, 3848, 300]]
    make_dataset(E, ad, "zod", "Vehicle", zf, [(zoip, b) for b in zboxes], zod=True)
    # ---- index sets
    idx = {}
    for name, ds, cls, ix in (("ka", "kitti", "Car", range(0, 6)), ("kb", "kitti", "Car", range(6, 12)),
                              ("za", "zod", "Vehicle", range(0, 5)), ("zb", "zod", "Vehicle", range(5, 10))):
        s = IS.build(ds, {cls: ix})
        rel = f"metadata_filtered/index_sets/{ds}/{name}.idxset.json"
        wjson(os.path.join(ad, rel), s)
        idx[name] = rel
    wjson(os.path.join(ad, "metadata_filtered/index_sets/kitti/unused.idxset.json"), IS.build("kitti", {"Car": [11]}))
    # ---- CLIP-filtered set manifests (kitti Car red_car = objects 0-5), all five variants
    for key in VARIANTS_IN_TREE:
        par = json.load(open(os.path.join(ad, PV.parent_manifest_rel("kitti", "Car", key))))
        rel = PV.subset_manifest_rel("kitti", "Car", "red_car", key, PV.CLIP_SPLIT_DIR)
        wjson(os.path.join(ad, rel), dict(par, patches=par["patches"][:6]))
    wjson(os.path.join(ad, "clip_filtered_bench_keywords.json"), {"kitti": {"Car": ["red car"]}})
    # ---- configs
    cfgs = os.path.join(tree, "configs")
    n_kept = 0

    def cfg(rel, data):
        os.makedirs(os.path.dirname(os.path.join(cfgs, rel)), exist_ok=True)
        import yaml
        with open(os.path.join(cfgs, rel), "w") as f:
            yaml.safe_dump({"benchmark_version": "0.8.1", "data": data}, f, sort_keys=False)
    for key, vdir in VDIR_OF.items():
        v = PV.variant(key)
        base = {"mode": "jsons", "num_images_per_group": 5, "min_concentration": 1.0, "patch_variant": key,
                "patch_pad_factor": v.pad_factor, "remove_overlaps_A": False, "remove_overlaps_B": False}
        for sub in MF_SUBS:
            if sub == "splits_with_ground_truth":
                d = dict(base, group1="Vehicle A", group2="Vehicle B", group1_dir=idx["za"], group2_dir=idx["zb"])
                rel = f"metadata_filtered/{sub}/{vdir}/concentration_1_0/zod/tree1/p.yaml"
            elif sub == "multi_difference":
                d = dict(base, group1="A", group2="B", group1_dirs=[idx["ka"]], group2_dir=idx["kb"])
                rel = f"metadata_filtered/{sub}/{vdir}/concentration_1_0/kitti/m.yaml"
            else:
                d = dict(base, group1="Car A", group2="Car B", group1_dir=idx["ka"], group2_dir=idx["kb"])
                rel = f"metadata_filtered/{sub}/{vdir}/kitti/p.yaml"
            cfg(rel, d)
            n_kept += 1
        for croot in ("clip_filtered", "clip_filtered_null/null_difference", "clip_filtered_null/null_comparison"):
            d = dict(base, group1="red car", group2="Car", group1_dir=PV.subset_manifest_rel("kitti", "Car", "red_car", key, PV.CLIP_SPLIT_DIR),
                     group2_dir=PV.parent_manifest_rel("kitti", "Car", key))
            cfg(f"{croot}/{CLIP_VDIR_OF[key]}/kitti/Car/red_car.yaml", d)
            n_kept += 1
    # left out by the release: a clipped-variant tree and an old CLIP tree
    cfg("metadata_filtered/splits_with_ground_truth/patches_with_padding/pad0-5_clip/concentration_1_0/kitti/x.yaml",
        {"mode": "jsons", "group1_dir": idx["ka"], "group2_dir": idx["kb"], "patch_variant": "pad0-5_clip"})
    cfg("clip_filtered/patches_no_padding/kitti/Car/red_car.yaml", {"mode": "jsons", "group1_dir": "x.json", "group2_dir": "y.json"})
    stamp = {"benchmark_version": "0.8.1", "args": {"out": "/data/site/ad-diff-bench/v0.8.1"},
             "concentrations": [1.0, 0.001], "hierarchy_sha256": "ab" * 32, "concepts_sha256": "cd" * 32}
    for base in ("configs", "ad-datasets"):
        wjson(os.path.join(tree, base, "metadata_filtered/splits_with_ground_truth/BENCHMARK.json"), stamp, indent=1)
    # ---- reports
    rp = os.path.join(tree, "reports")
    for rel in ("single_difference/configs.tsv", "single_difference/sets.tsv", "multi_difference/configs.tsv",
                "multi_difference/sets.tsv", "null/configs.tsv", "zod_half_frames/manifests.tsv"):
        wbytes(os.path.join(rp, rel), b"a\tb\n1\t2\n")
    wbytes(os.path.join(rp, "zod_half_frames/frames.tsv.gz"), gzip.compress(b"path\tsha256\nx\ty\n", mtime=0))
    wjson(os.path.join(rp, "zod_half_frames/ZOD_HALF_FRAMES.json"),
          {"name": "zod_half_frames", "args": {"out": "/tmp/zhf"}, "sources": {"tars": [SITE]},
           "processing": {"downscale": "reduce(2)", "note": "x"}, "versions": {"Pillow": "12.3.0"}, "counts": {"frames": 1}})
    wjson(os.path.join(rp, "VALIDATED.json"), {"tree": "/data/site/x"})
    # ---- web: the tree's no-difference files and the v0.1 release files
    for sub in ("null_difference", "null_comparison"):
        for lv in ("easy", "medium", "hard"):
            o = {"category": "c", "difference": "d", "null_construction": "split_target", "null_of": f"{lv}:0",
                 "set1": "s", "set1_images": ["AD-Diff_Bench/easy/0_1/0.jpg"], "set1_images_url": ["https://x.org/home/a.jpg"],
                 "set1_pages_url": ["https://x.org/p"], "set2": "s", "set2_images": ["AD-Diff_Bench/easy/0_1/1.jpg"],
                 "set2_images_url": ["https://x.org/b.jpg"], "set2_pages_url": ["https://x.org/q"]}
            wbytes(os.path.join(tree, "web_scraped", sub, f"{lv}.jsonl"), (json.dumps(o) + "\n").encode())
    web = os.path.join(root, "web_v01")
    for lv in ("easy", "medium", "hard"):
        wbytes(os.path.join(web, "data/AD-Diff_Bench", f"{lv}.jsonl"),
               (json.dumps({"set1": "s", "set1_images": ["AD-Diff_Bench/easy/0_1/0.jpg"], "set1_images_url": ["https://x/home/y"]}) + "\n").encode())
    # ---- ZOD object table
    zo = os.path.join(root, "zod_objects")
    wbytes(os.path.join(zo, "objects.tsv.gz"), gzip.compress(b"frame_id\tuuid\n000007\tu1\n000007\tu2\n", mtime=0))
    wbytes(os.path.join(zo, "frames.tsv.gz"), gzip.compress(b"frame_id\ttime\n000007\tt\n", mtime=0))
    wjson(os.path.join(zo, "summary.json"), {"root": SITE, "frames": 1})
    return {"tree": tree, "raw": raw, "zod_objects": zo, "web_v01": web, "configs_kept": n_kept, "index_sets": 4,
            "kitti_files": 12 * 3 + 2, "zod_files": 10 * 3 + 1}
