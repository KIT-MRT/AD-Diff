#!/usr/bin/env python3
"""Recreate the AD-Diff-Bench patch variants that the release does not ship, from the original datasets.

The public release (AD-Diff-Bench v0.8.1) ships images only for the centred crop with black fill (`pad0-5_c0-0-0`)
of KITTI, nuImages and ZOD, and no Waymo images at all. Every other image the paper uses is listed in the
release's manifests: the tight crop `nopad`, the centred crop with the red box `pad0-5_c0-0-0_bbox255-0-0_th5`, and
the full camera frames `full_image`. This tool renders them from the original dataset:

  python data/recreate_benchmark_variants.py --data-root data/ad-datasets --dataset kitti --raw-root <KITTI> \
      [--variants ...] [--classes ...] [--workers 8] [--checksums AD-Diff_Bench-v0.8.1/checksums/images_kitti.tsv.gz]

  --raw-root, per dataset (the paths inside it are the manifests' `original_image_path`):
    kitti     the KITTI 2D object detection folder that holds training/image_2/*.png
    nuimages  the nuImages folder that holds samples/<camera>/*.jpg
    zod       the Zenseact Open Dataset (ZOD) Frames folder that holds single_frames/<id>/camera_front_blur/*.jpg
              (unpacked from images_blur_*.tar.gz)
    waymo     the Waymo Open Dataset v2.0 perception folder that holds training/camera_image/<segment>.parquet
              (needs pyarrow)
  --variants  default: every paper variant whose images the release lacks. For kitti, nuimages and zod those are
              nopad, pad0-5_c0-0-0_bbox255-0-0_th5 and full_image; for waymo, pad0-5_c0-0-0 as well.
  --checksums the release's per-dataset image list (path, size, sha256). Every file of the requested variants is
              then hashed and compared; the run fails on a mismatch.
  --verify-only  write nothing; only compare the files on disk with --checksums (e.g. the downloaded C images:
              --variants pad0-5_c0-0-0 --verify-only).

Rendering is the benchmark's own (data/extract_image_patches.py):
- per-object crops: crop() and paint_bbox() on a fresh RGB copy of the decoded frame for a painted variant, saved
  with PIL's JPEG defaults (quality 75);
- KITTI and nuImages `nopad` entries without stored geometry: the bare box, cut with PIL's crop;
- full frames: the decoded RGB frame re-encoded; ZOD frames halved with Image.reduce(2) first (stored_width /
  stored_height in the manifest).
Every object's stored geometry (patch_top_left, patch_width, patch_height) is checked against the frame. With the
same Pillow and libjpeg-turbo versions the files are byte-identical to the benchmark's (Pillow 12.0 to 12.3 and
libjpeg-turbo 3.1 were used to build it).

Writes go to <data-root>/<patchpath>, atomically. An existing file is kept unless --overwrite, so an interrupted run
can simply be started again. Exit 1 on any geometry, frame or checksum finding.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import io
import json
import os
import random
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from components import patch_views as PV  # noqa: E402

SHIPPED = "pad0-5_c0-0-0"
PAPER_VARIANTS = ("pad0-5_c0-0-0", "nopad", "pad0-5_c0-0-0_bbox255-0-0_th5", "full_image")
DATASETS = ("kitti", "nuimages", "waymo", "zod")
ZOD_FRAME = (3848, 2168)
_W = {}


# ----------------------------------------------------------------------------- rendering (worker side)


def _eip():
    """data/extract_image_patches.py (data/ is not a package): its crop() and paint_bbox() made every patch."""
    if "eip" not in _W:
        import importlib.util
        spec = importlib.util.spec_from_file_location("extract_image_patches", os.path.join(REPO, "data", "extract_image_patches.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _W["eip"] = mod
    return _W["eip"]


def jpeg_bytes(img) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="JPEG")          # PIL's defaults (quality 75), as every benchmark image
    return buf.getvalue()


def bbox_of(pd: dict) -> list:
    x0, y0 = pd["bbox_top_left"]
    vals = [x0, y0, x0 + pd["bbox_width"], y0 + pd["bbox_height"]]
    ints = [int(v) for v in vals]
    if any(float(a) != float(b) for a, b in zip(vals, ints)):
        raise ValueError(f"non-integer box {vals}")
    return ints


def render_object(frame, pd: dict, key: str) -> bytes:
    """One object's image in a per-object variant; checks the stored geometry."""
    v = PV.variant(key)
    bbox = bbox_of(pd)
    if pd.get("patch_top_left") is None:
        # no stored geometry: the KITTI / nuImages tight crops of October 2025, PIL's crop of the bare box (black
        # outside the frame); identical to crop() for a box inside the frame
        if key != "nopad":
            raise ValueError(f"{key} entry without stored geometry")
        patch = frame.crop(tuple(bbox))
        if list(patch.size) != [bbox[2] - bbox[0], bbox[3] - bbox[1]]:
            raise ValueError(f"box crop size {patch.size} for {bbox}")
        return jpeg_bytes(patch)
    eip = _eip()
    img = frame.copy() if v.painted_bbox else frame       # paint_bbox draws in place
    if v.painted_bbox:
        img = eip.paint_bbox(img, bbox, color=v.bbox_color, thickness=v.bbox_thickness)
    patch, tl = eip.crop(img, bbox=bbox, pad_factor=v.pad_factor, fill_color=v.fill_color)
    want = (list(pd["patch_top_left"]), [pd["patch_width"], pd["patch_height"]])
    if (list(tl), list(patch.size)) != want:
        raise ValueError(f"geometry {list(tl)} {list(patch.size)} != stored {want[0]} {want[1]} (frame {frame.size})")
    return jpeg_bytes(patch)


def render_frame(frame, pd: dict) -> bytes:
    """The full_image variant of a decoded RGB frame; ZOD frames are stored at half size."""
    if [pd["patch_width"], pd["patch_height"]] != list(frame.size) or list(pd.get("patch_top_left") or [0, 0]) != [0, 0]:
        raise ValueError(f"full_image geometry {pd['patch_width']}x{pd['patch_height']} != frame {frame.size}")
    if pd.get("stored_width") is not None:
        half = frame.reduce(2)
        if [half.size[0], half.size[1]] != [pd["stored_width"], pd["stored_height"]]:
            raise ValueError(f"reduce(2) gave {half.size}, stored size {pd['stored_width']}x{pd['stored_height']}")
        return jpeg_bytes(half)
    return jpeg_bytes(frame)


def _write(path: str, data: bytes) -> bool:
    if os.path.exists(path) and not _W["overwrite"]:
        return False
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)
    return True


def _open_rgb(src):
    from PIL import Image
    return Image.open(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src).convert("RGB")


def _process(oip: str, frame, jobs: list, out: dict):
    if _W["dataset"] == "zod" and frame.size != ZOD_FRAME:
        raise ValueError(f"{oip}: ZOD frame {frame.size}, expected {ZOD_FRAME}")
    for key, patchpath, pd in jobs:
        path = os.path.join(_W["data_root"], patchpath)
        if os.path.exists(path) and not _W["overwrite"]:
            out["kept"] += 1
            continue
        try:
            data = render_frame(frame, pd) if PV.variant(key).full_frame else render_object(frame, pd, key)
        except ValueError as e:
            out["findings"].append(f"{patchpath}: {e}")
            continue
        out["written"] += _write(path, data)


def run_task(task):
    kind, items = task
    out = {"written": 0, "kept": 0, "frames": 0, "findings": []}
    if kind == "files":
        for oip, jobs in items:
            src = os.path.join(_W["raw_root"], oip)
            if not os.path.isfile(src):
                out["findings"].append(f"raw frame missing: {src}")
                continue
            _process(oip, _open_rgb(src), jobs, out)
            out["frames"] += 1
    else:                                  # waymo: one segment's camera_image parquet, only the frames needed
        import pyarrow.parquet as pq
        segment, frames = items
        need = dict(frames)
        stamps = sorted({int(o.split(":")[2]) for o in need})
        path = os.path.join(_W["raw_root"], "training", "camera_image", f"{segment}.parquet")
        if not os.path.isfile(path):
            out["findings"].append(f"raw segment missing: {path}")
            return out
        cols = ["key.segment_context_name", "key.frame_timestamp_micros", "key.camera_name", "[CameraImageComponent].image"]
        table = pq.read_table(path, columns=cols, filters=[("key.frame_timestamp_micros", "in", stamps)])
        seen = set()
        for seg, ts, cam, img in zip(*(table.column(c).to_pylist() for c in cols)):
            oip = f"{cam}:{seg}:{ts}"
            if oip not in need:
                continue
            if oip in seen:
                out["findings"].append(f"waymo frame {oip} twice in {path}")
                continue
            seen.add(oip)
            _process(oip, _open_rgb(img), need[oip], out)
            out["frames"] += 1
        for oip in sorted(set(need) - seen):
            out["findings"].append(f"waymo frame {oip} not in {path}")
    return out


def _init(cfg):
    _W.update(cfg)
    _eip()


# ----------------------------------------------------------------------------- main side


def sha256_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_checksums(path: str, data_root_rel: str = "data/ad-datasets") -> dict:
    rows = gzip.decompress(open(path, "rb").read()).decode().split("\n")
    if rows[0] != "path\tsize\tsha256":
        raise SystemExit(f"{path}: not a release image list")
    out = {}
    for r in rows[1:]:
        if r:
            p, n, s = r.split("\t")
            out[p[len(data_root_rel) + 1:] if p.startswith(data_root_rel + "/") else p] = (int(n), s)
    return out


def classes_in(data_root: str, ds: str) -> list:
    out = set()
    for root in (PV.PATCHES_ROOT, PV.CONTEXT_VARIANTS_ROOT):
        d = os.path.join(data_root, root, ds, "train")
        if os.path.isdir(d):
            out.update(c for c in os.listdir(d) if c != "frames" and os.path.isdir(os.path.join(d, c)))
    return sorted(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True, help="the release's data/ad-datasets")
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--raw-root", default=None, help="the original dataset (see above); not needed with --verify-only")
    ap.add_argument("--variants", nargs="*", default=None, choices=PAPER_VARIANTS)
    ap.add_argument("--classes", nargs="*", default=None, help="default: every class with a manifest in the data root")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--frames-per-task", type=int, default=32)
    ap.add_argument("--checksums", default=None, help="the release's images_<dataset>.tsv.gz")
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--overwrite", action="store_true", help="re-render files that exist")
    ap.add_argument("--sample-frames", type=int, default=None, help="only N frames, chosen with --seed (a test run)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frames-list", default=None, help="only the frames named in this file, one original_image_path per line")
    ap.add_argument("--compare-root", default=None, help="a data root with the benchmark's own images: for every checksum "
                    "mismatch, report the decoded pixel difference to it (diagnostics)")
    ap.add_argument("--report", default=None)
    a = ap.parse_args()
    t0 = time.time()
    ds, data_root = a.dataset, os.path.abspath(a.data_root)
    variants = a.variants or [k for k in PAPER_VARIANTS if ds == "waymo" or k != SHIPPED]
    classes = a.classes or classes_in(data_root, ds)
    if not classes:
        raise SystemExit(f"no {ds} manifests under {data_root}")
    if not a.verify_only and (not a.raw_root or not os.path.isdir(a.raw_root)):
        raise SystemExit("--raw-root is required (and must exist) unless --verify-only")
    if a.verify_only and not a.checksums:
        raise SystemExit("--verify-only needs --checksums")

    # ---- the files to make: manifest entries per frame
    per_frame = collections.defaultdict(list)       # original_image_path -> [(variant, patchpath, patch_data)]
    targets = set()
    n_entries = collections.Counter()
    for cls in classes:
        for key in variants:
            rel = PV.parent_manifest_rel(ds, cls, key)
            p = os.path.join(data_root, rel)
            if not os.path.isfile(p):
                raise SystemExit(f"{rel} is missing from the data root")
            m = json.load(open(p))
            if m.get("patch_variant", key) != key:
                raise SystemExit(f"{rel}: header says patch_variant {m.get('patch_variant')!r}")
            for e in m["patches"]:
                pp = e["patchpath"]
                if os.path.isabs(pp) or ".." in pp.split("/"):
                    raise SystemExit(f"{rel}: patchpath {pp!r}")
                n_entries[key] += 1
                if pp in targets:          # a full frame shared by several objects is made once
                    continue
                targets.add(pp)
                per_frame[e["patch_data"]["original_image_path"]].append((key, pp, e["patch_data"]))
    frames = sorted(per_frame)
    if a.frames_list:
        want = {l.strip() for l in open(a.frames_list) if l.strip()}
        unknown = sorted(want - set(per_frame))
        if unknown:
            raise SystemExit(f"--frames-list: {len(unknown)} frames have no object in these manifests, e.g. {unknown[:3]}")
        frames = sorted(want)
        targets = {pp for f in frames for _, pp, _ in per_frame[f]}
    if a.sample_frames is not None:
        frames = sorted(random.Random(a.seed).sample(frames, min(a.sample_frames, len(frames))))
        targets = {pp for f in frames for _, pp, _ in per_frame[f]}
    print(f"{ds}: {len(classes)} classes, variants {variants}: {dict(n_entries)} entries, {len(targets)} files from "
          f"{len(frames)} frames", flush=True)

    out = {"written": 0, "kept": 0, "frames": 0, "findings": []}
    if not a.verify_only:
        if ds == "waymo":
            by_seg = collections.defaultdict(list)
            for oip in frames:
                by_seg[oip.split(":")[1]].append((oip, per_frame[oip]))
            tasks = [("waymo", (seg, fl)) for seg, fl in sorted(by_seg.items())]
        else:
            items = [(oip, per_frame[oip]) for oip in frames]
            tasks = [("files", items[k:k + a.frames_per_task]) for k in range(0, len(items), a.frames_per_task)]
        cfg = {"data_root": data_root, "raw_root": os.path.abspath(a.raw_root), "dataset": ds, "overwrite": a.overwrite}
        from multiprocessing import get_context
        with get_context("spawn").Pool(a.workers, initializer=_init, initargs=(cfg,)) as pool:
            for k, r in enumerate(pool.imap_unordered(run_task, tasks, chunksize=1), 1):
                for f in ("written", "kept", "frames"):
                    out[f] += r[f]
                out["findings"] += r["findings"]
                if k % 50 == 0 or k == len(tasks):
                    print(f"  {k}/{len(tasks)} tasks, {out['frames']} frames, {out['written']} written, {out['kept']} kept, "
                          f"{len(out['findings'])} findings [{time.time() - t0:.0f}s]", flush=True)

    if a.checksums:
        want = load_checksums(a.checksums)
        bad, missing, unlisted, ok = [], [], [], 0
        for pp in sorted(targets):
            path = os.path.join(data_root, pp)
            if pp not in want:
                unlisted.append(pp)
            elif not os.path.isfile(path):
                missing.append(pp)
            elif os.path.getsize(path) != want[pp][0] or sha256_file(path) != want[pp][1]:
                bad.append(pp)
            else:
                ok += 1
        out["checksums"] = {"ok": ok, "mismatch": len(bad), "missing": len(missing), "not_in_list": len(unlisted),
                            "mismatch_examples": bad[:20], "missing_examples": missing[:20], "unlisted_examples": unlisted[:20]}
        if bad and a.compare_root:
            import numpy as np
            from PIL import Image
            diffs = []
            for pp in bad[:200]:
                x = np.asarray(Image.open(os.path.join(data_root, pp)).convert("RGB"), dtype=np.int16)
                y = np.asarray(Image.open(os.path.join(a.compare_root, pp)).convert("RGB"), dtype=np.int16)
                diffs.append({"path": pp, "shape_equal": x.shape == y.shape,
                              "mean_abs": float(np.abs(x - y).mean()) if x.shape == y.shape else None,
                              "max_abs": int(np.abs(x - y).max()) if x.shape == y.shape else None})
            out["checksums"]["pixel_diff_of_mismatches"] = diffs
        print(f"checksums: {ok} ok, {len(bad)} differ, {len(missing)} missing, {len(unlisted)} not in the list", flush=True)
        out["findings"] += [f"checksum differs: {p}" for p in bad] + [f"missing: {p}" for p in missing] + \
                           [f"not in the list: {p}" for p in unlisted]
    rep = {"dataset": ds, "variants": variants, "classes": classes, "files": len(targets), "frames_selected": len(frames),
           **{k: v for k, v in out.items() if k != "findings"}, "findings": len(out["findings"]),
           "finding_examples": out["findings"][:50], "pillow": __import__("PIL").__version__, "seconds": round(time.time() - t0)}
    if a.report:
        with open(a.report, "w") as f:
            json.dump(rep, f, indent=1)
    print(json.dumps({k: v for k, v in rep.items() if k not in ("finding_examples", "classes")}, indent=1))
    for m in out["findings"][:20]:
        print("  ", m)
    sys.exit(1 if out["findings"] else 0)


if __name__ == "__main__":
    main()
