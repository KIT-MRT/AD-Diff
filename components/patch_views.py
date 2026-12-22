"""AD-Diff Bench patch variants ("context variants") and per-stage VIEWS of the same sampled objects.

A *patch variant* is one way of showing an annotated object to a model: a tight crop, an enlarged crop that is
clipped at the image border or padded so the object stays centred, with or without the red bounding box painted
in, or the full camera frame. Every variant of the annotation-filtered split is extracted from the SAME parent
object list, so position i of every variant's parent manifest -- and the file name
``<ds>_train_<class>_<i:06d>.jpg`` of every per-object variant -- is the same annotated object. That alignment is
what this module relies on and what the benchmark construction verified:

  * sampling is variant-independent: ``main._sample`` draws from ``sorted(patchpaths)``, and within one manifest
    the paths differ only in the zero-padded index, so the same seed draws the same OBJECTS in every per-object
    variant's config tree;
  * a *view* maps the objects a run sampled from its config's own variant to another variant of the same
    objects, so the proposer and the ranker can be shown different variants (``views:`` block of an arm/base
    config, resolved in main.py) and the proposer can be given bounding-box coordinates instead of a painted box.

Stdlib only: imported by main.py and by the benchmark construction code (which runs in the Waymo extraction env).
"""
from __future__ import annotations

import json
import os
import re
from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

# Data-root-relative trees holding the per-class parent manifests and patch images.
PATCHES_ROOT = "extracted_patches"                       # the v0.1 variants; shared by every version, never written
CONTEXT_VARIANTS_ROOT = "extracted_context_variants"     # variants added in v0.8.1 (separate tree: the one above is frozen)
SPLIT_DIR = os.path.join("metadata_filtered", "splits_with_ground_truth")
# Since v0.8.1: the CLIP-filtered sets in all seven variants, same layout as SPLIT_DIR (one directory per
# set, `<ds>_train_<class>_patches_subset_<keyword><suffix>.json`), generated from the th5 tree's sets -- the variant
# the CLIP retrieval ran on -- by object_index. The v0.1 CLIP-filtered
# manifests (`clip_filtered/<ds>/train/<class>/images*/<keyword>/...`) are not in this layout and never resolve a view:
# in their Waymo nopad and pad0-5_c0-0-0 copies most paths show another object than their patch_data describes
CLIP_SPLIT_DIR = os.path.join("clip_filtered", "splits_with_ground_truth")
SPLIT_DIRS = (SPLIT_DIR, CLIP_SPLIT_DIR)
# Index sets: a set as object numbers per class, the same file for every variant (components/index_sets.py)
INDEX_SET_SUFFIX = ".idxset.json"


@dataclass(frozen=True)
class PatchVariant:
    key: str                      # stable name: data.patch_variant of a v0.8.1 config, views.<stage>.patch_variant
    suffix: str                   # manifest / image-directory suffix, as data/extract_image_patches.py names them
    root: str                     # PATCHES_ROOT or CONTEXT_VARIANTS_ROOT
    config_dir: Optional[str]     # benchmark config subtree below splits_with_ground_truth; None = view only
    pad_factor: float
    fill_color: Optional[Tuple[int, int, int]]   # None = crop clipped at the image border
    bbox_color: Optional[Tuple[int, int, int]]   # None = no box painted into the image
    bbox_thickness: int
    full_frame: bool              # the whole camera frame (several objects can share one image file)
    context_mode: Optional[str]   # prompt register without coordinates; None = only usable with coordinates
    coords_context_mode: Optional[str]           # prompt register with bounding-box coordinates; None = not allowed
    since: str                    # the first released benchmark version with the variant ("0.1" or "0.8.1")
    # Prompt register when the CLIENT paints the object's box into this variant's image just before it is
    # sent (views.<stage>.paint_bbox; serve/utils_vlm.py paint_bbox, keyed in the request). None = not allowed: the box is
    # already painted (the *_bbox255-0-0_* variants), a tight crop IS the box (nopad), or a painted twin exists on disk.
    paint_context_mode: Optional[str] = None

    @property
    def per_object(self) -> bool:
        return not self.full_frame

    @property
    def painted_bbox(self) -> bool:
        return self.bbox_color is not None


VARIANTS: "OrderedDict[str, PatchVariant]" = OrderedDict((v.key, v) for v in [
    PatchVariant("nopad", "", PATCHES_ROOT, "patches_no_padding",
                 0.0, None, None, 0, False, "no_context", None, "0.1"),
    PatchVariant("pad0-5_c0-0-0", "_pad0-5_c0-0-0", PATCHES_ROOT, "patches_with_padding/pad0-5_color0-0-0",
                 0.5, (0, 0, 0), None, 0, False, "centered", "bbox_coords_centered", "0.1"),
    PatchVariant("pad0-5_clip_bbox255-0-0_th2", "_pad0-5_clip_bbox255-0-0_th2", PATCHES_ROOT,
                 "patches_with_padding/pad0-5_clip_bbox255-0-0_thickness2",
                 0.5, None, (255, 0, 0), 2, False, "red_bbox", None, "0.1"),
    PatchVariant("pad0-5_clip_bbox255-0-0_th5", "_pad0-5_clip_bbox255-0-0_th5", PATCHES_ROOT,
                 "patches_with_padding/pad0-5_clip_bbox255-0-0_thickness5",
                 0.5, None, (255, 0, 0), 5, False, "red_bbox", None, "0.1"),
    # ---- since v0.8.1: completes the 2x2 {clipped, centred} x {no box, red box} of the enlarged crops ...
    PatchVariant("pad0-5_c0-0-0_bbox255-0-0_th5", "_pad0-5_c0-0-0_bbox255-0-0_th5", CONTEXT_VARIANTS_ROOT,
                 "patches_with_padding/pad0-5_color0-0-0_bbox255-0-0_thickness5",
                 0.5, (0, 0, 0), (255, 0, 0), 5, False, "centered_red_bbox", None, "0.8.1"),
    PatchVariant("pad0-5_clip", "_pad0-5_clip", CONTEXT_VARIANTS_ROOT, "patches_with_padding/pad0-5_clip",
                 0.5, None, None, 0, False, "clipped", "bbox_coords_clipped", "0.8.1"),
    # ---- ... and the full camera frame, which only makes sense together with the object's coordinates.
    PatchVariant("full_image", "_full_image", CONTEXT_VARIANTS_ROOT, None,
                 0.0, None, None, 0, True, None, "bbox_coords_full_image", "0.8.1", paint_context_mode="red_bbox_full_image"),
])
EXISTING_VARIANTS = tuple(k for k, v in VARIANTS.items() if v.since == "0.1")      # the four of v0.1
# The variant whose parent order defines `object_index` (and the file names of every variant added in v0.8.1). nuImages and
# KITTI parents are position-aligned across all four existing variants, but the WAYMO extraction ordered its objects
# differently in every run (a polars group_by without maintain_order), so the existing Waymo variants contain the
# same objects in different orders. th5 is canonical because it is the paper's default variant and the one the
# public release's Waymo JSONs describe (data/extract_image_patches.py `recreate` processes th5 only by default).
CANONICAL_VARIANT = "pad0-5_clip_bbox255-0-0_th5"

# v0.8.1 LAYOUT (all context variants list their objects in the same order): the three Waymo variants that the v0.1 extraction ordered differently are RE-LISTED in canonical order -- their stored JPEGs
# copied byte for byte to canonical-index file names under CONTEXT_VARIANTS_ROOT (by the benchmark construction), with
# canonical-order parent manifests next to them. Sampling draws from sorted(patchpaths), i.e. by file-name index, so
# only renamed files (not a reordered manifest) make a seed draw the same objects in every variant. Every other
# (dataset, variant) keeps its v0.1 location. The v0.1 layout is kept for reading the v0.1 trees.
REORDERED_WAYMO_VARIANTS = frozenset({("waymo", "nopad"), ("waymo", "pad0-5_c0-0-0"), ("waymo", "pad0-5_clip_bbox255-0-0_th2")})
LAYOUTS = ("v0.1", "v0.8.1")
NEW_VARIANTS = tuple(k for k, v in VARIANTS.items() if v.since == "0.8.1")
SAMPLING_VARIANTS = tuple(k for k, v in VARIANTS.items() if v.config_dir is not None)

# Every prompt register a stage can be in. The first three are the v0.1 ones (unchanged); main.py's
# CONTEXT_MODES is this tuple.
CONTEXT_MODES = ("no_context", "centered", "red_bbox",
                 "centered_red_bbox", "clipped",
                 "bbox_coords_full_image", "bbox_coords_clipped", "bbox_coords_centered",
                 "red_bbox_full_image")   # the full frame with the object's box painted in by the client (views only)
COORDINATE_CONTEXT_MODES = tuple(m for m in CONTEXT_MODES if m.startswith("bbox_coords_"))
PAINT_CONTEXT_MODES = tuple(v.paint_context_mode for v in VARIANTS.values() if v.paint_context_mode)
# The box the client paints for views.<stage>.paint_bbox -- the paper's (data/extract_image_patches.py paint_bbox: five
# one-pixel rectangles growing OUTWARD from the box, colour 255-0-0), at the frame's native resolution, before any
# max_image_edge downscale. Part of the VLM cache key (serve/utils_vlm.py vlm_cache_key, `#paint=...`).
PAINT_BBOX_COLOR = (255, 0, 0)
PAINT_BBOX_THICKNESS = 5

# Fields of a patch's patch_data that identify the OBJECT (equal in every variant); the rest is the geometry of
# the image a variant shows: the window of the frame it covers, in FRAME pixels (patch_top_left / patch_width /
# patch_height), and -- only where the stored file is smaller than that window -- the file's own pixel size
# (stored_width / stored_height; AD-Diff Bench v0.8.1: the ZOD full frames at 1924 x 1084 for the
# 3848 x 2168 frame). Without them the file has the window's size.
GEOMETRY_FIELDS = ("patch_width", "patch_height", "patch_top_left", "stored_width", "stored_height")
STORED_SIZE_FIELDS = ("stored_width", "stored_height")
IDENTITY_FIELDS = ("original_image_path", "bbox_width", "bbox_height", "bbox_top_left", "location", "category",
                   "sub_categories", "attributes", "log", "vehicle", "local_datetime", "camera", "weather", "speed",
                   "acceleration", "yaw_rate")


def variant(key: str) -> PatchVariant:
    try:
        return VARIANTS[key]
    except KeyError:
        raise ValueError(f"unknown patch variant {key!r}; known: {list(VARIANTS)}") from None


def variant_by_suffix(suffix: str) -> PatchVariant:
    for v in VARIANTS.values():
        if v.suffix == suffix:
            return v
    raise ValueError(f"no patch variant has the suffix {suffix!r}")


def variant_by_config_dir(config_dir: str) -> Optional[PatchVariant]:
    for v in VARIANTS.values():
        if v.config_dir == config_dir:
            return v
    return None


# ----------------------------------------------------------------------------- paths (data-root relative)


def variant_root(dataset: str, key: str, layout: str = "v0.8.1") -> str:
    """The data-root-relative tree holding (dataset, variant)'s parents and images in a benchmark layout."""
    v = variant(key)
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {LAYOUTS}, got {layout!r}")
    if layout == "v0.1" and v.since != "0.1":
        raise ValueError(f"variant {key!r} does not exist in the v0.1 layout")
    if layout == "v0.8.1" and (dataset, key) in REORDERED_WAYMO_VARIANTS:
        return CONTEXT_VARIANTS_ROOT
    return v.root


def parent_manifest_rel(dataset: str, class_name: str, key: str, layout: str = "v0.8.1") -> str:
    v = variant(key)
    return f"{variant_root(dataset, key, layout)}/{dataset}/train/{class_name}/{dataset}_train_{class_name}_patches{v.suffix}.json"


def image_dir_rel(dataset: str, class_name: str, key: str, layout: str = "v0.8.1") -> str:
    v = variant(key)
    if v.full_frame:
        raise ValueError(f"variant {key!r} has no per-object image directory (full frames live under frames/)")
    return f"{variant_root(dataset, key, layout)}/{dataset}/train/{class_name}/images{v.suffix}"


def patch_filename(dataset: str, class_name: str, index: int) -> str:
    return f"{dataset}_train_{class_name}_{index:06d}.jpg"


def frame_rel(dataset: str, original_image_path: str) -> str:
    """Where the full frame of `original_image_path` (patch_data.original_image_path) is stored.

    nuImages/KITTI: the dataset-relative path with a .jpg extension; Waymo ('<camera>:<segment>:<timestamp_us>'):
    one directory per segment. Re-encoded like every patch (PIL JPEG defaults).
    """
    if dataset == "waymo":
        cam, seg, ts = original_image_path.split(":")
        rel = f"{seg}/{cam}_{ts}.jpg"
    else:
        rel = os.path.splitext(original_image_path)[0] + ".jpg"
        if rel.startswith("/") or ".." in rel.split("/"):
            raise ValueError(f"refusing frame path {original_image_path!r}")
    return f"{CONTEXT_VARIANTS_ROOT}/{dataset}/train/frames/{rel}"


def subset_manifest_rel(dataset: str, class_name: str, name: str, key: str, split_dir: str = SPLIT_DIR) -> str:
    if split_dir not in SPLIT_DIRS:
        raise ValueError(f"split_dir must be one of {SPLIT_DIRS}, got {split_dir!r}")
    return f"{split_dir}/{dataset}/{class_name}/{name}/{dataset}_train_{class_name}_patches_subset_{name}{variant(key).suffix}.json"


def set_ref_to_manifest_rel(ref: str, key: str, layout: str = "v0.8.1") -> str:
    """'<ds>/<class>' (the whole class) or '<ds>/<class>/<Set>' (a subset of sets.yaml) -> manifest path."""
    parts = ref.split("/")
    if len(parts) == 2:
        return parent_manifest_rel(parts[0], parts[1], key, layout)
    if len(parts) == 3:
        return subset_manifest_rel(parts[0], parts[1], parts[2], key)
    raise ValueError(f"bad set reference {ref!r}")


_SUBSET_RE = re.compile(r"^(?P<split>" + "|".join(re.escape(s) for s in SPLIT_DIRS) + r")/(?P<ds>[^/]+)/(?P<cls>[^/]+)/(?P<name>[^/]+)/"
                        r"(?P=ds)_train_(?P=cls)_patches_subset_(?P=name)(?P<suffix>[^/]*)\.json$")
_PARENT_RE = re.compile(r"^(?P<root>" + re.escape(PATCHES_ROOT) + "|" + re.escape(CONTEXT_VARIANTS_ROOT) + r")/"
                        r"(?P<ds>[^/]+)/train/(?P<cls>[^/]+)/(?P=ds)_train_(?P=cls)_patches(?P<suffix>[^/]*)\.json$")


def parse_manifest_rel(rel: str) -> Tuple[str, str, Optional[str], str]:
    """A benchmark manifest path -> (dataset, class, set name or None for a whole-class parent, variant key).

    Raises ValueError for anything that is not one of the two layouts above or whose suffix is no known variant --
    a view cannot be resolved for a manifest whose variant is not certain.
    """
    rel = os.path.normpath(rel)
    m = _SUBSET_RE.match(rel)
    if m:
        v = variant_by_suffix(m.group("suffix"))
        return m.group("ds"), m.group("cls"), m.group("name"), v.key
    m = _PARENT_RE.match(rel)
    if m:
        v = variant_by_suffix(m.group("suffix"))
        ds = m.group("ds")
        roots = {variant_root(ds, v.key, "v0.8.1")} | ({variant_root(ds, v.key, "v0.1")} if v.since == "0.1" else set())
        if m.group("root") not in roots:
            raise ValueError(f"{rel}: variant {v.key!r} of {ds} lives under {' or '.join(sorted(roots))}/, not {m.group('root')}/")
        return ds, m.group("cls"), None, v.key
    raise ValueError(f"{rel!r} is not an AD-Diff-Bench variant manifest path "
                     f"(<{'|'.join(SPLIT_DIRS)}>/<ds>/<class>/<Set>/... or <{PATCHES_ROOT}|{CONTEXT_VARIANTS_ROOT}>/<ds>/train/<class>/...)")


def manifest_split_dir(rel: str) -> Optional[str]:
    """The split directory (one of SPLIT_DIRS) of a subset manifest path, None for a whole-class parent."""
    m = _SUBSET_RE.match(os.path.normpath(rel))
    return m.group("split") if m else None


def manifest_rel_for_variant(rel: str, key: str) -> str:
    ds, cls, name, _ = parse_manifest_rel(rel)
    return parent_manifest_rel(ds, cls, key) if name is None else subset_manifest_rel(ds, cls, name, key, manifest_split_dir(rel))


# ----------------------------------------------------------------------------- identity and geometry


def identity(patch_data: dict) -> tuple:
    """The object a patch shows, as a hashable tuple of every identity field (equal across variants)."""
    return tuple(json.dumps(patch_data.get(f), sort_keys=True) for f in IDENTITY_FIELDS)


def object_key(patch_data: dict) -> tuple:
    """Compact identity: frame + annotated box. Unique per object except for exact duplicate annotations (same
    frame, same box), which show identical pixels in every variant; callers match those by occurrence order and
    then compare the full identity()."""
    x, y = patch_data["bbox_top_left"]
    return (patch_data["original_image_path"], x, y, patch_data["bbox_width"], patch_data["bbox_height"])


def object_index(entry: dict, dataset: str, class_name: str) -> int:
    """Parent position of a manifest entry: its `object_index` field (v0.8.1 manifests), else the index in a
    per-object file name. Raises if neither is available or they disagree."""
    explicit = entry.get("object_index")
    m = re.fullmatch(re.escape(f"{dataset}_train_{class_name}_") + r"(\d{6,})\.jpg", os.path.basename(entry["patchpath"]))
    from_name = int(m.group(1)) if m else None
    if explicit is not None and from_name is not None and int(explicit) != from_name:
        raise ValueError(f"{entry['patchpath']}: object_index {explicit} disagrees with the file name index {from_name}")
    if explicit is None and from_name is None:
        raise ValueError(f"{entry['patchpath']}: no object_index and no per-object file name -- cannot identify the object")
    return int(explicit if explicit is not None else from_name)


def bbox_in_image(patch_data: dict) -> Tuple[List[int], List[int]]:
    """([x_min, y_min, x_max, y_max] of the object in THIS variant's image, [width, height] of that image).

    The bbox of the annotation is (bbox_top_left, bbox_width, bbox_height) in frame pixels; a variant's image
    covers the frame from patch_top_left (negative where a centred crop was padded beyond the border) with size
    patch_width x patch_height. A full frame has patch_top_left [0, 0]. The result is clipped to the image.

    A stored file smaller than its window (stored_width / stored_height, v0.x.1's halved ZOD frames) is mapped into: x
    scaled by stored_width / patch_width, y by stored_height / patch_height, the top-left floored and the bottom-right
    ceiled (the box contains the annotated box, the rule the ZOD extraction used), clipped to the stored image, whose
    size is returned. Without those fields the computation below is the one every earlier tree was read with.
    """
    if any(f in patch_data for f in STORED_SIZE_FIELDS):
        return _bbox_in_stored_image(patch_data)
    x0, y0 = patch_data["bbox_top_left"]
    px, py = patch_data.get("patch_top_left") or [0, 0]
    w, h = int(patch_data["patch_width"]), int(patch_data["patch_height"])
    bx0, by0 = x0 - px, y0 - py
    bx1, by1 = bx0 + patch_data["bbox_width"], by0 + patch_data["bbox_height"]
    clip = lambda v, hi: int(round(min(max(v, 0), hi)))
    box = [clip(bx0, w), clip(by0, h), clip(bx1, w), clip(by1, h)]
    if box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError(f"bounding box {[bx0, by0, bx1, by1]} lies outside its {w}x{h} image: {patch_data}")
    return box, [w, h]


def _bbox_in_stored_image(patch_data: dict) -> Tuple[List[int], List[int]]:
    """bbox_in_image for a stored file smaller than its window (exact arithmetic: no float rounding at .5 corners)."""
    import math
    from fractions import Fraction
    missing = [f for f in STORED_SIZE_FIELDS if f not in patch_data]
    if missing:
        raise ValueError(f"patch_data has {[f for f in STORED_SIZE_FIELDS if f in patch_data]} but not {missing}: {patch_data}")
    sw, sh = patch_data["stored_width"], patch_data["stored_height"]
    pw, ph = patch_data["patch_width"], patch_data["patch_height"]
    for name, v in (("stored_width", sw), ("stored_height", sh), ("patch_width", pw), ("patch_height", ph)):
        if not isinstance(v, int) or isinstance(v, bool) or v < 1:
            raise ValueError(f"{name} must be a positive integer, got {v!r}: {patch_data}")
    if sw > pw or sh > ph:
        raise ValueError(f"stored size {sw}x{sh} is larger than its {pw}x{ph} window: {patch_data}")
    sx, sy = Fraction(sw, pw), Fraction(sh, ph)
    x0, y0 = (Fraction(v) for v in patch_data["bbox_top_left"])
    px, py = (Fraction(v) for v in (patch_data.get("patch_top_left") or [0, 0]))
    bx0, by0 = (x0 - px) * sx, (y0 - py) * sy
    bx1, by1 = (x0 - px + Fraction(patch_data["bbox_width"])) * sx, (y0 - py + Fraction(patch_data["bbox_height"])) * sy
    clip = lambda v, hi: min(max(v, 0), hi)
    box = [clip(math.floor(bx0), sw), clip(math.floor(by0), sh), clip(math.ceil(bx1), sw), clip(math.ceil(by1), sh)]
    if box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError(f"bounding box {[float(v) for v in (bx0, by0, bx1, by1)]} lies outside its {sw}x{sh} stored image: {patch_data}")
    return [int(v) for v in box], [sw, sh]


# ----------------------------------------------------------------------------- coordinates in prompts

# How bounding-box coordinates are written into a prompt. The model must have been trained on the format:
#   rel1000  integers in [0, 1000]: x normalised by the image width, y by its height, scaled to 1000 -- the
#            grounding convention of Qwen3-VL. Independent of any client- or server-side resize, which is why it
#            is the default. Check the model card of any other model before relying on it.
#   rel1     floats in [0, 1] with three decimals, same normalisation.
#   pixels   integer pixels of the image AS SENT (after max_image_edge downscaling, if the arm sets one). A model
#            whose processor resizes the image again (e.g. Qwen2.5-VL's absolute-coordinate grounding) sees other
#            pixel coordinates; use this only for a model documented to take coordinates in the input image.
BBOX_COORDINATE_FORMATS = ("rel1000", "rel1", "pixels")


def format_bbox(box: List[int], size: List[int], fmt: str, sent_size: Optional[List[int]] = None) -> str:
    """`box` in pixels of an image of `size`; `sent_size` = the size actually sent (pixels format only)."""
    if fmt not in BBOX_COORDINATE_FORMATS:
        raise ValueError(f"bbox coordinate format must be one of {BBOX_COORDINATE_FORMATS}, got {fmt!r}")
    w, h = size
    x0, y0, x1, y1 = box
    if fmt == "rel1000":
        vals = [round(1000 * x0 / w), round(1000 * y0 / h), round(1000 * x1 / w), round(1000 * y1 / h)]
        vals = [min(max(int(v), 0), 1000) for v in vals]
    elif fmt == "rel1":
        vals = [f"{min(max(v, 0.0), 1.0):.3f}" for v in (x0 / w, y0 / h, x1 / w, y1 / h)]
        return "[" + ", ".join(vals) + "]"
    else:
        sw, sh = sent_size or size
        vals = [round(x0 * sw / w), round(y0 * sh / h), round(x1 * sw / w), round(y1 * sh / h)]
    return "[" + ", ".join(str(int(v)) for v in vals) + "]"


COORDINATE_FORMAT_DESCRIPTIONS = {
    "rel1000": "relative coordinates from 0 to 1000 (0 = left/top image edge, 1000 = right/bottom image edge)",
    "rel1": "relative coordinates from 0 to 1 (0 = left/top image edge, 1 = right/bottom image edge)",
    "pixels": "pixel coordinates of the image, with the origin at its top-left corner",
}


# ----------------------------------------------------------------------------- views


STAGES = ("proposer", "ranker")
VIEW_KEYS = ("patch_variant", "bbox_coordinates", "paint_bbox")
# Proposers that read a view's per-image bounding box (components/proposer.py). Every other proposer can be shown
# another per-object variant, but not coordinates: their prompts have no place for one box per image.
COORDINATE_PROPOSERS = ("VLMMultipleImageProposer", "LLMProposer", "HypotheSAEsProposer")   # HypotheSAEs: its caption tier
# Proposers that paint a view's per-image box into the image before sending it (one paint spec per image through
# get_vlm_output's image_paints). The captioners paint too -- LLMProposer and HypotheSAEs' caption tier caption the
# painted frame (components.proposer.caption_request, register red_bbox_full_image).
PAINT_PROPOSERS = ("VLMMultipleImageProposer", "LLMProposer", "HypotheSAEsProposer")


@dataclass(frozen=True)
class StageView:
    stage: str
    patch_variant: str            # resolved: the config's own variant when the view does not name one
    bbox_coordinates: Optional[str]
    is_default: bool              # True = the config's own patches, no coordinates, no painting: nothing is remapped
    paint_bbox: bool = False      # the client paints the object's box into the image (PAINT_BBOX_COLOR / _THICKNESS)

    @property
    def needs_bbox(self) -> bool:
        """Whether the stage's items must carry the object's box (ITEM_BBOX): coordinates in the text or paint in the image."""
        return bool(self.bbox_coordinates) or self.paint_bbox

    @property
    def context_mode(self) -> str:
        v = variant(self.patch_variant)
        mode = v.coords_context_mode if self.bbox_coordinates else (v.paint_context_mode if self.paint_bbox else v.context_mode)
        if mode is None:
            raise AssertionError("validated in resolve_stage_view")
        return mode


def resolve_stage_view(stage: str, spec: Optional[dict], own_variant: Optional[str]) -> StageView:
    """Validate `views.<stage>` of a run config against the config's own variant; fail fast on anything unclear."""
    if stage not in STAGES:
        raise ValueError(f"views: unknown stage {stage!r}; known: {STAGES}")
    spec = dict(spec or {})
    unknown = sorted(set(spec) - set(VIEW_KEYS))
    if unknown:
        raise ValueError(f"views.{stage}: unknown keys {unknown}; known: {list(VIEW_KEYS)}")
    key = spec.get("patch_variant")
    fmt = spec.get("bbox_coordinates")
    paint = spec.get("paint_bbox", False)
    if paint is not None and not isinstance(paint, bool):
        raise ValueError(f"views.{stage}.paint_bbox must be true or false, got {paint!r}")
    paint = bool(paint)
    if key is None and fmt is None and not paint:
        return StageView(stage, own_variant or "", None, True)
    if own_variant is None:
        raise ValueError(
            f"views.{stage} is set, but this config does not declare data.patch_variant. Views need an "
            f"annotation-filtered config of v0.8.1 or one of its CLIP-filtered trees of the new variants (pad0-5_clip, "
            f"pad0-5_color0-0-0_bbox255-0-0_thickness5), whose every patch variant is extracted from the same aligned "
            f"object list (components/patch_views.py); v0.1 trees, the three v0.1 CLIP-filtered trees and the "
            f"web-scraped split have no such guarantee.")
    variant(own_variant)
    key = key or own_variant
    v = variant(key)
    if stage == "ranker" and not v.per_object:
        raise ValueError(f"views.ranker: variant {key!r} is not one image per object (several objects share one frame); "
                         f"the ranker scores whole images and needs a per-object variant")
    if fmt is not None:
        if fmt not in BBOX_COORDINATE_FORMATS:
            raise ValueError(f"views.{stage}.bbox_coordinates must be one of {BBOX_COORDINATE_FORMATS} (or null), got {fmt!r}")
        if stage != "proposer":
            raise ValueError(f"views.{stage}.bbox_coordinates: only the proposer can be given coordinates; a ranker "
                             f"scores whole images")
        if v.coords_context_mode is None:
            raise ValueError(f"views.{stage}: variant {key!r} cannot be combined with bbox_coordinates -- "
                             + ("its box is already painted into the image" if v.painted_bbox else
                                "a tight crop IS the bounding box") +
                             "; use full_image, pad0-5_clip or pad0-5_c0-0-0")
    if paint:
        # painting on the fly is for the full frame, whose painted copy exists nowhere on disk
        if stage != "proposer":
            raise ValueError(f"views.{stage}.paint_bbox: only the proposer's images are painted; a ranker scores whole images")
        if fmt is not None:
            raise ValueError(f"views.{stage}: paint_bbox and bbox_coordinates together would mark the object twice; set one")
        if v.paint_context_mode is None:
            raise ValueError(f"views.{stage}: variant {key!r} cannot be painted on the fly -- "
                             + ("its box is already painted into the image" if v.painted_bbox else
                                "a tight crop IS the bounding box" if v.pad_factor == 0 and v.per_object else
                                "its painted twin exists on disk (pad0-5_c0-0-0_bbox255-0-0_th5 / pad0-5_clip_bbox255-0-0_th5)")
                             + "; paint_bbox is for full_image")
    elif fmt is None and v.context_mode is None:
        raise ValueError(f"views.{stage}: variant {key!r} does not identify the object on its own (several objects "
                         f"share one frame); it needs views.{stage}.bbox_coordinates or views.{stage}.paint_bbox")
    return StageView(stage, key, fmt, key == own_variant and fmt is None and not paint, paint)


def config_sets(data_block: dict) -> List[Tuple[str, str]]:
    """(field, data-root-relative path) of every set a config's data block names, group 1 first: data.group1_dir, or
    each entry of data.group1_dirs (a multiple-differences config, labelled "group1_dirs[i]"), then
    data.group2_dir and data.dilution_dataset, each only when set.

    Every reader of a config's sets goes through this, so that a multi-difference config's k sub-target sets are never
    left out by a reader that knows only the three single-difference fields. Fails fast on the shapes
    main._load_data_jsons_multi refuses as well: both group1_dir and group1_dirs, fewer than 2 sub-target sets, a
    non-string or empty entry."""
    if "group1_dirs" in data_block:
        if "group1_dir" in data_block:
            raise ValueError("a config sets data.group1_dir or data.group1_dirs (multi-difference), not both")
        subs = data_block["group1_dirs"]
        if not isinstance(subs, list) or len(subs) < 2 or not all(isinstance(p, str) and p for p in subs):
            raise ValueError(f"data.group1_dirs must list at least 2 sub-target sets, got {subs!r}")
        out = [(f"group1_dirs[{i}]", p) for i, p in enumerate(subs)]
    else:
        out = [("group1_dir", data_block["group1_dir"])] if data_block.get("group1_dir") else []
    return out + [(k, data_block[k]) for k in ("group2_dir", "dilution_dataset") if data_block.get(k)]


def config_patch_variant(data_block: dict) -> Optional[str]:
    """The config's own variant: data.patch_variant (v0.8.1), cross-checked against every manifest it names."""
    key = data_block.get("patch_variant")
    sets = config_sets(data_block)
    index_sets = [k for k, rel in sets if str(rel).endswith(INDEX_SET_SUFFIX)]
    if key is None:
        if index_sets:
            raise ValueError(f"data.{index_sets[0]} is an index set ({INDEX_SET_SUFFIX}), which holds no variant of its own -- "
                             f"the config must declare data.patch_variant")
        return None
    variant(key)
    for k, rel in sets:
        if k in index_sets:
            continue                     # an index set is variant-free: data.patch_variant selects its images
        _, _, _, got = parse_manifest_rel(rel)
        if got != key:
            raise ValueError(f"data.patch_variant is {key!r}, but data.{k} = {rel} is a {got!r} manifest")
    return key


def _same_identity(a: dict, b: dict) -> bool:
    return all(a.get(f) == b.get(f) for f in IDENTITY_FIELDS)


class ViewResolver:
    """Map the patches a run sampled (data-root-relative patchpaths of the config's own variant) to another variant of
    the SAME objects. For every manifest the config names, loads the view variant's manifest of the same set and
    matches the two BY OBJECT (patch_views.object_key; exact duplicate annotations in order of occurrence), never by
    position: the v0.1 Waymo variants hold the same objects in different orders. Fails unless both manifests
    hold exactly the same objects with identical identity fields, so a view can never show a stage another object."""

    def __init__(self, data_root: str, data_block: dict, view_key: str):
        self.data_root = data_root
        self.view_key = view_key
        self.own_key = config_patch_variant(data_block)
        if self.own_key is None:
            raise ValueError("views need a config with data.patch_variant (v0.8.1)")
        variant(view_key)
        self._map: Dict[str, dict] = {}
        self._parents: Dict[Tuple[str, str, str], Dict[int, dict]] = {}   # (ds, class, variant) -> object_index -> entry
        self.manifests: List[Tuple[str, str]] = []
        seen = set()
        for _k, rel in config_sets(data_block):      # multi-difference configs: each sub-target set too
            if os.path.normpath(rel) in seen:
                continue
            seen.add(os.path.normpath(rel))
            self._add(os.path.normpath(rel))

    def _load(self, rel: str) -> dict:
        with open(os.path.join(self.data_root, rel)) as f:
            return json.load(f)

    def _parent(self, ds: str, cls: str, key: str) -> Dict[int, dict]:
        """object_index -> entry of a (dataset, class, variant) parent manifest (v0.8.1 layout), loaded once."""
        k = (ds, cls, key)
        if k not in self._parents:
            rel = parent_manifest_rel(ds, cls, key)
            by_idx: Dict[int, dict] = {}
            for e in self._load(rel)["patches"]:
                i = object_index(e, ds, cls)
                if i in by_idx:
                    raise ValueError(f"{rel}: object_index {i} occurs twice")
                by_idx[i] = e
            self._parents[k] = by_idx
        return self._parents[k]

    def _add_index_set(self, rel: str):
        """An index set: object i of the config's own variant -> object i's entry in the view variant's parent.
        The same number is the same object in every v0.8.1-layout variant; checked anyway -- the own variant's parent
        entry must have the path the index set expands to, and both entries the same identity fields."""
        from components import index_sets as IS     # local: index_sets imports this module
        s = IS.load(os.path.join(self.data_root, rel))
        ds = s["dataset"]
        for c, i in IS.members(s):
            own_path = IS.patchpath(ds, c, i, self.own_key)
            po, pv = self._parent(ds, c, self.own_key).get(i), self._parent(ds, c, self.view_key).get(i)
            if po is None or pv is None:
                raise ValueError(f"{rel}: object {c} {i} is not in the {self.own_key if po is None else self.view_key!r} parent manifest of {ds}")
            if os.path.normpath(po["patchpath"]) != own_path:
                raise ValueError(f"{rel}: object {c} {i} expands to {own_path}, but the {self.own_key!r} parent lists {po['patchpath']}")
            if not _same_identity(po["patch_data"], pv["patch_data"]):
                raise ValueError(f"view {self.view_key!r}: object {c} {i} of {ds} differs in its identity fields between "
                                 f"the {self.own_key!r} and {self.view_key!r} parents")
            prev = self._map.get(own_path)
            if prev is not None and prev["patchpath"] != pv["patchpath"]:
                raise ValueError(f"{own_path} maps to two different {self.view_key!r} images")
            self._map[own_path] = pv
        self.manifests.append((rel, f"parents of {ds} in {self.view_key}"))

    def _add(self, own_rel: str):
        if own_rel.endswith(INDEX_SET_SUFFIX):
            return self._add_index_set(own_rel)
        _, _, _, own = parse_manifest_rel(own_rel)
        view_rel = manifest_rel_for_variant(own_rel, self.view_key)
        own_m = self._load(own_rel)
        view_m = own_m if view_rel == own_rel else self._load(view_rel)
        for rel, m, key in ((own_rel, own_m, own), (view_rel, view_m, self.view_key)):
            declared = m.get("patch_variant")
            if declared is not None and declared != key:
                raise ValueError(f"{rel}: header declares patch_variant {declared!r}, its path says {key!r}")
        a, b = own_m["patches"], view_m["patches"]
        if len(a) != len(b):
            raise ValueError(f"view {self.view_key!r}: {view_rel} has {len(b)} patches, {own_rel} has {len(a)} -- not the same objects")
        by_key: Dict[tuple, List[dict]] = {}
        for e in b:
            by_key.setdefault(object_key(e["patch_data"]), []).append(e)
        used: Dict[tuple, int] = {}
        for pa in a:
            k = object_key(pa["patch_data"])
            n = used.get(k, 0)
            cands = by_key.get(k, ())
            if n >= len(cands):
                raise ValueError(f"view {self.view_key!r}: object {k} of {own_rel} is not in {view_rel}")
            pb = cands[n]
            used[k] = n + 1
            if not _same_identity(pa["patch_data"], pb["patch_data"]):
                raise ValueError(f"view {self.view_key!r}: {pa['patchpath']} and {pb['patchpath']} share frame and box but "
                                 f"differ in their other identity fields")
            if "object_index" in pa and "object_index" in pb and pa["object_index"] != pb["object_index"]:
                raise ValueError(f"view {self.view_key!r}: object_index {pa['object_index']} != {pb['object_index']} for {k}")
            prev = self._map.get(pa["patchpath"])
            if prev is not None and prev["patchpath"] != pb["patchpath"]:
                raise ValueError(f"{pa['patchpath']} maps to two different {self.view_key!r} images")
            self._map[pa["patchpath"]] = pb
        self.manifests.append((own_rel, view_rel))

    def entry(self, own_rel: str) -> dict:
        try:
            return self._map[os.path.normpath(own_rel)]
        except KeyError:
            raise KeyError(f"view {self.view_key!r}: {own_rel} is in none of the config's manifests") from None


# Keys a view adds to load_data()'s item dicts ({"path", "group_name"}). Plain JSON, so the sweep driver's result
# store can carry the proposer's items to a rank stage in another process (sweeps/sweep_worker.py).
ITEM_OBJECT = "view_object"        # data-root-relative patchpath of the config's own variant: the object's identity
ITEM_RANKER_PATH = "ranker_path"   # absolute path of the ranker's view of the object
ITEM_BBOX = "bbox"                 # [x0, y0, x1, y1] of the object in the proposer's image (pixels), coordinate views only
ITEM_IMAGE_SIZE = "image_size"     # [w, h] of the proposer's image, coordinate views only


def stage_view_items(items: List[dict], data_root: str, with_bbox: bool,
                     proposer_resolver: Optional[ViewResolver], ranker_resolver: Optional[ViewResolver]) -> List[dict]:
    """load_data()'s items -> the proposer's view of the same objects, in the same order (every RNG draw downstream
    is by position), each carrying the ranker's view (ITEM_RANKER_PATH) for rank(). A resolver of None = that stage
    sees the config's own patch (no coordinates)."""
    root = os.path.abspath(data_root)
    absp = lambda rel: os.path.abspath(os.path.join(root, rel))      # == main.abs_path for a data path
    out = []
    for it in items:
        own_rel = os.path.normpath(os.path.relpath(it["path"], root))
        new = dict(it)
        new[ITEM_OBJECT] = own_rel
        if proposer_resolver is not None:
            e = proposer_resolver.entry(own_rel)
            new["path"] = absp(e["patchpath"])
            if with_bbox:
                box, size = bbox_in_image(e["patch_data"])
                new[ITEM_BBOX], new[ITEM_IMAGE_SIZE] = box, size
        elif with_bbox:
            raise AssertionError("coordinates need a resolver for the proposer's own manifest entries")
        new[ITEM_RANKER_PATH] = absp(ranker_resolver.entry(own_rel)["patchpath"]) if ranker_resolver is not None else it["path"]
        out.append(new)
    return out


def ranker_view_items(items: List[dict]) -> List[dict]:
    """The proposer's items (stage_view_items) -> what the ranker sees: {"path": its view, "group_name"}."""
    missing = sum(1 for it in items if ITEM_RANKER_PATH not in it)
    if missing:
        raise ValueError(f"views are configured, but {missing}/{len(items)} items carry no {ITEM_RANKER_PATH!r} -- they "
                         f"were not produced by main.propose() under the same views (e.g. a result store written before "
                         f"the views were added)")
    return [{"path": it[ITEM_RANKER_PATH], "group_name": it["group_name"]} for it in items]
