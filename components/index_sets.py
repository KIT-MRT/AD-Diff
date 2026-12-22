"""AD-Diff Bench index sets: a benchmark set as object numbers per class, valid for EVERY patch variant.

In v0.8.1 every per-object variant of a (dataset, class) lists the same objects in the same canonical order, and object
i's image of variant v is always `patch_views.image_dir_rel(ds, cls, v) / patch_views.patch_filename(ds, cls, i)`. A
set is therefore fully described by its object numbers -- one small file instead of one full patch manifest per variant
(the annotation-filtered split has sets of up to 1.7 M objects; as patch manifests, ~650 GB over seven variants). The config
names the variant (data.patch_variant); `entries()` expands the numbers to exactly the patchpaths a full manifest of
that variant lists, so main.py's overlap removal, sampling (sorted patchpaths) and strata are unchanged.

File (`*.idxset.json`, data-root relative like a manifest):

    {"format": "ad-diff-index-set", "format_version": 1, "dataset": "zod", "num_objects": 3,
     "classes": {"Vehicle": [[0, 2], [7, 8]]},          # half-open ranges, sorted, disjoint, not touching
     "strata": {"car/": {"Vehicle": [[0, 2]]}, ...},   # optional: a partition of `classes` (data.balance_strata)
     ...provenance fields (free-form; benchmark_version, set_name, construction, generator)...}

Fail-fast: a malformed file, a non-canonical range list, strata that do not partition the set, or a variant without
per-object images raises ValueError. Indices beyond a class's objects are caught where the paths are used (main.py's
missing-file check; the benchmark construction verified every expanded path against the parent manifests).
"""
import json
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

from components import patch_views as PV

FORMAT = "ad-diff-index-set"
FORMAT_VERSION = 1
SUFFIX = PV.INDEX_SET_SUFFIX


def is_index_set_rel(rel) -> bool:
    return str(rel).endswith(SUFFIX)


def to_ranges(indices: Iterable[int]) -> List[List[int]]:
    """Sorted distinct non-negative ints -> canonical half-open ranges [[start, stop], ...]."""
    out: List[List[int]] = []
    for i in sorted(set(indices)):
        if not isinstance(i, int) or isinstance(i, bool) or i < 0:
            raise ValueError(f"object index must be a non-negative int, got {i!r}")
        if out and out[-1][1] == i:
            out[-1][1] = i + 1
        else:
            out.append([i, i + 1])
    return out


def _check_ranges(r, where: str) -> int:
    if not isinstance(r, list) or not r:
        raise ValueError(f"{where}: ranges must be a non-empty list")
    prev, n = -1, 0
    for x in r:
        if not (isinstance(x, list) and len(x) == 2 and all(isinstance(v, int) and not isinstance(v, bool) for v in x)):
            raise ValueError(f"{where}: bad range {x!r}")
        s, e = x
        if not (s > prev and e > s) or s < 0:          # s > prev: sorted, disjoint AND not touching (canonical)
            raise ValueError(f"{where}: ranges not canonical (sorted, disjoint, non-touching, non-empty) at {x!r}")
        prev, n = e, n + e - s
    return n


def _expand(ranges: List[List[int]]) -> Iterator[int]:
    for s, e in ranges:
        yield from range(s, e)


def validate(s: dict, where: str = "index set") -> dict:
    if not isinstance(s, dict) or s.get("format") != FORMAT:
        raise ValueError(f"{where}: not an {FORMAT} file (format={s.get('format') if isinstance(s, dict) else None!r})")
    if s.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"{where}: format_version {s.get('format_version')!r}, this code reads {FORMAT_VERSION}")
    if not isinstance(s.get("dataset"), str) or not s["dataset"]:
        raise ValueError(f"{where}: no dataset")
    classes = s.get("classes")
    if not isinstance(classes, dict) or not classes:
        raise ValueError(f"{where}: no classes")
    n = sum(_check_ranges(r, f"{where} classes[{c}]") for c, r in classes.items())
    if s.get("num_objects") != n:
        raise ValueError(f"{where}: num_objects {s.get('num_objects')!r}, the ranges hold {n}")
    if s.get("strata") is not None:
        seen: Dict[str, set] = {c: set() for c in classes}
        for st, per_cls in s["strata"].items():
            if not st or not isinstance(per_cls, dict) or not per_cls:
                raise ValueError(f"{where}: bad stratum {st!r}")
            for c, r in per_cls.items():
                if c not in classes:
                    raise ValueError(f"{where}: stratum {st!r} has class {c!r}, which is not in the set")
                _check_ranges(r, f"{where} strata[{st}][{c}]")
                idx = set(_expand(r))
                if idx & seen[c]:
                    raise ValueError(f"{where}: strata overlap in class {c!r} (stratum {st!r})")
                seen[c] |= idx
        for c, r in classes.items():
            if seen[c] != set(_expand(r)):
                raise ValueError(f"{where}: strata do not cover class {c!r} exactly")
    return s


def load(path: str) -> dict:
    with open(path) as f:
        return validate(json.load(f), path)


def members(s: dict) -> Iterator[Tuple[str, int]]:
    """(class, object index) of every object, classes in sorted order, indices ascending."""
    for c in sorted(s["classes"]):
        for i in _expand(s["classes"][c]):
            yield c, i


def patchpath(dataset: str, class_name: str, index: int, key: str) -> str:
    """Data-root-relative image of object `index` in per-object variant `key` (v0.8.1 layout)."""
    return f"{PV.image_dir_rel(dataset, class_name, key)}/{PV.patch_filename(dataset, class_name, index)}"


def entries(s: dict, key: str) -> List[dict]:
    """The set as manifest entries of variant `key`: {"patchpath", "class", "object_index"[, "stratum"]}."""
    v = PV.variant(key)
    if not v.per_object:
        raise ValueError(f"patch variant {key!r} has no per-object images; an index set can only be read in a per-object "
                         f"variant (full frames are a view, resolved by patch_views.ViewResolver)")
    ds = s["dataset"]
    stratum: Optional[Dict[Tuple[str, int], str]] = None
    if s.get("strata") is not None:
        stratum = {(c, i): st for st, per_cls in s["strata"].items() for c, r in per_cls.items() for i in _expand(r)}
    out = []
    for c, i in members(s):
        e = {"patchpath": patchpath(ds, c, i, key), "class": c, "object_index": i}
        if stratum is not None:
            e["stratum"] = stratum[(c, i)]
        out.append(e)
    return out


def build(dataset: str, by_class: Dict[str, Iterable[int]], strata: Optional[Dict[Tuple[str, int], str]] = None,
          **provenance) -> dict:
    """An index set from {class: indices} (and optionally {(class, index): stratum} for every member); validated."""
    classes = {c: to_ranges(ix) for c, ix in sorted(by_class.items()) if ix}
    s = {"format": FORMAT, "format_version": FORMAT_VERSION, "dataset": dataset,
         "num_objects": sum(e - b for r in classes.values() for b, e in r)}
    s.update(provenance)
    s["classes"] = classes
    if strata is not None:
        grouped: Dict[str, Dict[str, List[int]]] = {}
        for c, r in classes.items():
            for i in _expand(r):
                if (c, i) not in strata:
                    raise ValueError(f"no stratum for {dataset} {c} {i}")
                grouped.setdefault(strata[(c, i)], {}).setdefault(c, []).append(i)
        s["strata"] = {st: {c: to_ranges(ix) for c, ix in sorted(per.items())} for st, per in sorted(grouped.items())}
    return validate(s, f"index set {provenance.get('set_name', '')}".strip())
