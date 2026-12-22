"""Build the training corpus of a ProtoSim prototype bank from AD-Diff Bench v0.8.1 configs: a seeded per-dataset sample of the
objects the benchmark's configs use, written as a list of image paths for external/ProtoSim/main.py --data_list.

The AD bank of the ProtoSim arms (`bank_corpus: ad_v06_c_dinov3l`, K = 1024 prototypes, one bank for the annotation- and the
CLIP-filtered split) was trained on 500,000 objects of the C variant (pad0-5_c0-0-0), drawn with equal allocation:

    python tools/make_protosim_bank_corpus.py \
        --bench-root <bench_root>/configs/metadata_filtered/splits_with_ground_truth/patches_with_padding/pad0-5_color0-0-0 \
        --data-root <data_root> \
        --variant pad0-5_c0-0-0 --total 500000 --allocation equal --seed 20261125 --out <out_dir>/corpus.txt

Population: every object of every index set a config under --bench-root references (group1_dir / group1_dirs, group2_dir,
dilution_dataset), deduplicated by (dataset, class, object index). The index sets are read under --read-root (default: the
`ad-datasets` directory next to the bench root's `configs`); the list carries --data-root + the variant's per-object path
(components.index_sets.patchpath), i.e. the paths as the training job sees them. Nothing is stat'ed or opened: the list is
pure JSON arithmetic (the pool is ~2 M objects; resolving it would be a large metadata walk). A config that names a
manifest instead of an index set (v0.1) is refused.

Allocation over datasets (the per-dataset quota; within a dataset the draw is uniform over its objects, i.e. its natural
class frequencies):
  proportional  quota ~ pool size (largest remainder): the sample mirrors the pool (~85 % ZOD).
  equal         the same quota per dataset; a dataset smaller than its share gives all of it and the rest is shared by
                the others (water-filling).
  quota         --quota dataset=N ... explicitly, every dataset of the pool named.
Reproducible: one numpy Generator per dataset seeded from (--seed, dataset name), over the objects sorted by
(class, index). Output: the list (sorted) and <out>.json -- inputs, allocation, per-dataset pool / quota / per-class
counts, the list's sha256. CPU test: tests/test_protosim_dinov3.py.
"""
import argparse
import collections
import glob
import hashlib
import json
import os
import sys
import zlib

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from components import index_sets as IS  # noqa: E402
from components import patch_views as PV  # noqa: E402

REF_KEYS = ("group1_dir", "group2_dir", "dilution_dataset")
ALLOCATIONS = ("proportional", "equal", "quota")


def config_refs(bench_roots):
    """Every set reference of every config under the roots, and the number of configs."""
    refs, n = set(), 0
    for root in bench_roots:
        files = sorted(glob.glob(os.path.join(root, "**", "*.yaml"), recursive=True))
        if not files:
            raise FileNotFoundError(f"no configs under {root}")
        for f in files:
            with open(f) as fh:
                d = (yaml.safe_load(fh) or {}).get("data") or {}
            n += 1
            for k in REF_KEYS:
                if d.get(k):
                    refs.add(d[k])
            for v in d.get("group1_dirs") or []:
                refs.add(v)
    bad = sorted(r for r in refs if not IS.is_index_set_rel(r))
    if bad:
        raise ValueError(f"{len(bad)} set reference(s) are not index sets (e.g. {bad[0]!r}): this tool reads v0.8.1 trees only")
    return refs, n


def population(refs, read_root):
    pool = collections.defaultdict(set)
    for r in sorted(refs):
        s = IS.load(os.path.join(read_root, r))
        for c, i in IS.members(s):
            pool[s["dataset"]].add((c, i))
    return {ds: sorted(v) for ds, v in pool.items()}


def allocate(sizes, total, allocation, quota=None):
    """{dataset: quota}; every quota <= its pool, the quotas sum to `total`."""
    if total > sum(sizes.values()):
        raise ValueError(f"--total {total} exceeds the pool ({sum(sizes.values())} objects)")
    if allocation == "quota":
        quota = dict(quota or {})
        if set(quota) != set(sizes):
            raise ValueError(f"--quota must name every dataset of the pool {sorted(sizes)}, got {sorted(quota)}")
        over = {ds: q for ds, q in quota.items() if q > sizes[ds] or q < 0}
        if over:
            raise ValueError(f"--quota outside 0..pool size: {over} (pool {sizes})")
        if sum(quota.values()) != total:
            raise ValueError(f"--quota sums to {sum(quota.values())}, not --total {total}")
        return quota
    if allocation == "proportional":
        n = sum(sizes.values())
        exact = {ds: total * s / n for ds, s in sizes.items()}
        out = {ds: int(np.floor(v)) for ds, v in exact.items()}
        for ds in sorted(exact, key=lambda d: (-(exact[d] - out[d]), d))[: total - sum(out.values())]:
            out[ds] += 1
        return out
    if allocation == "equal":
        out, left, open_ds = {}, total, sorted(sizes)
        while open_ds:
            share = left // len(open_ds)
            small = [ds for ds in open_ds if sizes[ds] <= share]
            if not small:
                extra = left - share * len(open_ds)
                for k, ds in enumerate(open_ds):
                    out[ds] = share + (1 if k < extra else 0)
                break
            for ds in small:
                out[ds] = sizes[ds]
                left -= sizes[ds]
            open_ds = [ds for ds in open_ds if ds not in small]
        return out
    raise ValueError(f"--allocation must be one of {ALLOCATIONS}")


def draw(pool, quotas, seed):
    picked = {}
    for ds in sorted(pool):
        rng = np.random.default_rng([int(seed), zlib.crc32(ds.encode())])
        objs = pool[ds]
        idx = rng.choice(len(objs), size=quotas[ds], replace=False) if quotas[ds] < len(objs) else np.arange(len(objs))
        picked[ds] = [objs[i] for i in sorted(idx.tolist())]
    return picked


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bench-root", action="append", required=True, help="config tree(s) (v0.8.1), e.g. the C variant's")
    ap.add_argument("--read-root", default=None, help="where the index sets are read (default: <...>/ad-datasets next to configs/)")
    ap.add_argument("--data-root", required=True, help="the prefix of every listed path, as jobs see it")
    ap.add_argument("--variant", default="pad0-5_c0-0-0", help="per-object patch variant of the listed images (default C)")
    ap.add_argument("--total", type=int, required=True)
    ap.add_argument("--allocation", choices=ALLOCATIONS, required=True)
    ap.add_argument("--quota", nargs="*", default=None, metavar="DATASET=N")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if not os.path.isabs(a.data_root):
        raise SystemExit(f"--data-root must be absolute (the training list must not depend on a cwd): {a.data_root!r}")
    PV.variant(a.variant)          # unknown variant -> KeyError/ValueError from the registry
    read_root = a.read_root
    if read_root is None:
        head = os.path.abspath(a.bench_root[0]).split(os.sep + "configs" + os.sep)[0]
        read_root = os.path.join(head, "ad-datasets")
    refs, n_cfg = config_refs(a.bench_root)
    pool = population(refs, read_root)
    sizes = {ds: len(v) for ds, v in pool.items()}
    quota = None
    if a.allocation == "quota":
        quota = {}
        for q in a.quota or []:
            ds, _, n = q.partition("=")
            quota[ds] = int(n)
    elif a.quota:
        raise SystemExit("--quota is only for --allocation quota")
    quotas = allocate(sizes, a.total, a.allocation, quota)
    picked = draw(pool, quotas, a.seed)
    lines = sorted(os.path.join(a.data_root, IS.patchpath(ds, c, i, a.variant)) for ds in picked for c, i in picked[ds])
    if len(set(lines)) != len(lines) or len(lines) != a.total:
        raise RuntimeError(f"internal: {len(lines)} lines, {len(set(lines))} distinct, --total {a.total}")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    body = "".join(p + "\n" for p in lines)
    with open(a.out, "w") as f:
        f.write(body)
    summary = {
        "tool": "tools/make_protosim_bank_corpus.py", "bench_roots": a.bench_root, "read_root": read_root,
        "data_root": a.data_root, "variant": a.variant, "configs": n_cfg, "index_sets": len(refs),
        "allocation": a.allocation, "total": a.total, "seed": a.seed,
        "datasets": {ds: {"pool": sizes[ds], "quota": quotas[ds],
                          "classes": dict(sorted(collections.Counter(c for c, _ in picked[ds]).items()))} for ds in sorted(pool)},
        "sha256": hashlib.sha256(body.encode()).hexdigest(), "list": os.path.abspath(a.out),
    }
    with open(a.out + ".json", "w") as f:
        json.dump(summary, f, indent=1)
    print(f"{a.total} images from {sum(sizes.values())} ({n_cfg} configs, {len(refs)} index sets), allocation {a.allocation}: "
          + ", ".join(f"{ds} {quotas[ds]}/{sizes[ds]}" for ds in sorted(pool)) + f" -> {a.out} (sha256 {summary['sha256'][:12]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
