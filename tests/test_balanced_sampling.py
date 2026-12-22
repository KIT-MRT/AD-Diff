"""main._load_data_jsons with data.balance_strata: both sides drawn with the same per-stratum counts.

Run: python tests/test_balanced_sampling.py   (CPU only, no server, no benchmark data)

Why this exists. Facet pairs of per-frame values (weather, road condition, road type, light) compare one node --
road_object -- under two values. The node mixes classes, and the mix shifts with the
value (fewer cyclists in the rain), so an unbalanced draw has a second, unintended true difference. With the opt-in flag
data.balance_strata each manifest entry carries a `stratum` (leaf node + occupancy) and A and B are drawn with equal
counts per stratum. Pinned here:

  1. equal per-stratum counts on both sides, N per side, strata present on one side only never drawn (many seeds),
  2. the allocation is proportional to the pooled stratum sizes and respects min(|A_s|, |B_s|) (redistribution),
  3. deterministic for a seed; different seeds draw different images,
  4. flag absent or false: the concept draws are exactly the run's plain first two draws (RNG use unchanged),
  5. fail fast: a manifest entry without a stratum (ValueError), too few shared images (TooFewImagesError), csv / dirs
     modes refuse the flag,
  6. at c < 1 the dilution draws stay disjoint from both balanced concept draws.
"""
import collections
import json
import logging
import os
import sys
import tempfile

from numpy import random

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import main as M  # noqa: E402

logging.disable(logging.INFO)

PASSED = []
FAILED = []


def check(name, cond, detail=""):
    (PASSED if cond else FAILED).append(name)
    print(f"  {'ok  ' if cond else 'FAIL'} {name}{'' if cond else '  -- ' + detail}")


def _manifest(dirpath, name, entries, with_stratum=True):
    """entries: [(path, stratum)] -- writes the manifest and the (empty) files it lists."""
    for p, _ in entries:
        open(p, "w").close()
    out = os.path.join(dirpath, name)
    with open(out, "w") as f:
        json.dump({"patches": [dict({"patchpath": p}, **({"stratum": s} if with_stratum else {})) for p, s in entries]}, f)
    return out


def _side(imgs, tag, counts):
    return [(os.path.join(imgs, f"{tag}_{s}_{i:05d}.jpg"), s) for s, n in counts.items() for i in range(n)]


STRATUM = lambda p: os.path.basename(p).split("_")[1]


def _fixture(tmp, a_counts, b_counts, n=20, concentration=1.0, with_stratum=True, pool=0):
    imgs = os.path.join(tmp, "img")
    os.makedirs(imgs, exist_ok=True)
    a, b = _side(imgs, "A", a_counts), _side(imgs, "B", b_counts)
    g1 = _manifest(tmp, "group1.json", a, with_stratum)
    g2 = _manifest(tmp, "group2.json", b, with_stratum)
    args = {"mode": "jsons", "group1": "Car in the Rain", "group2": "Car in Other Weather", "group1_dir": g1,
            "group2_dir": g2, "num_images_per_group": n, "purity": 1.0, "remove_overlaps_A": False,
            "remove_overlaps_B": True, "remove_overlaps_dilution_A": True, "remove_overlaps_dilution_B": True,
            "concentration": concentration, "ignore_missing_images": False, "balance_strata": True}
    if concentration < 1.0:
        d = [(os.path.join(imgs, f"D_bg_{i:05d}.jpg"), "bg") for i in range(pool)]
        args["dilution_dataset"] = _manifest(tmp, "dilution.json", d + b, with_stratum)
    return args


def _rng(seed):
    return random.Generator(random.Philox(random.SeedSequence([seed])))


def _draws(args, seed):
    d1, d2, _, dil1, dil2 = M._load_data_jsons(dict(args, rng=_rng(seed)))
    return [x["path"] for x in d1], [x["path"] for x in d2], list(dil1), list(dil2)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        M.data_dir = tmp
        # A (rain): many cars, few pedestrians, trams only here; B (other): cars, pedestrians, bicycles only here
        A = {"car": 300, "pedestrian": 6, "tram": 9}
        B = {"car": 900, "pedestrian": 200, "bicycle": 150}
        args = _fixture(tmp, A, B, n=20)

        print("1. equal per-stratum counts, N per side, one-side strata never drawn")
        bad = 0
        for seed in range(200):
            a, b, _, _ = _draws(args, seed)
            ca, cb = collections.Counter(map(STRATUM, a)), collections.Counter(map(STRATUM, b))
            bad += (ca != cb) + (len(a) != 20) + (len(b) != 20) + bool({"tram", "bicycle"} & (set(ca) | set(cb)))
            bad += (len(set(a)) != 20) + (len(set(b)) != 20)
        check("200 seeds: same stratum counts, 20 per side, no duplicates, no tram / bicycle", bad == 0, f"{bad} defects")
        check("the fixture's raw mix differs (pedestrian share A 2 % vs B 18 %)", A["pedestrian"] / 306 < 0.05 < B["pedestrian"] / 1100)

        print("2. allocation: proportional to pooled sizes, capped by min(|A_s|, |B_s|)")
        alloc = M._balanced_allocation({"car": 300, "pedestrian": 6}, {"car": 1200, "pedestrian": 206}, 20)
        check("car 1200 : pedestrian 206 -> 17 : 3 (largest remainder)", alloc == {"car": 17, "pedestrian": 3}, str(alloc))
        alloc = M._balanced_allocation({"x": 2, "y": 50}, {"x": 1000, "y": 100}, 30)
        check("a capped stratum hands its share on: x 2 (cap), y 28", alloc == {"x": 2, "y": 28}, str(alloc))
        alloc = M._balanced_allocation({"x": 5, "y": 5}, {"x": 1, "y": 1}, 10)
        check("exactly the capacity: every stratum full", alloc == {"x": 5, "y": 5}, str(alloc))

        print("3. deterministic for a seed")
        check("same seed, same draws", _draws(args, 7)[:2] == _draws(args, 7)[:2])
        check("other seed, other draws", _draws(args, 7)[:2] != _draws(args, 8)[:2])

        print("4. without the flag: the run's plain first two draws, as before")
        ok = True
        for flag in (None, False):
            plain = dict(args)
            if flag is None:
                plain.pop("balance_strata")
            else:
                plain["balance_strata"] = False
            for seed in range(30):
                a, b, _, _ = _draws(plain, seed)
                r = _rng(seed)
                with open(args["group1_dir"]) as f:
                    p1 = {e["patchpath"] for e in json.load(f)["patches"]}
                with open(args["group2_dir"]) as f:
                    p2 = {e["patchpath"] for e in json.load(f)["patches"]}
                ea = M._sample(r, p1, 20)
                eb = M._sample(r, p2 - p1, 20)
                ok &= [M.abs_path(x) for x in ea] == a and [M.abs_path(x) for x in eb] == b
        check("flag absent / false: identical to two plain _sample() calls (30 seeds each)", ok)

        print("5. fail fast")
        with tempfile.TemporaryDirectory() as t2:
            M.data_dir = t2
            try:
                _draws(_fixture(t2, A, B, with_stratum=False), 0)
                check("entry without stratum -> ValueError", False, "no error")
            except ValueError as e:
                check("entry without stratum -> ValueError", "stratum" in str(e), str(e))
        M.data_dir = tmp
        try:
            _draws(dict(args, num_images_per_group=400), 0)
            check("more than the shared strata hold -> TooFewImagesError", False, "no error")
        except M.TooFewImagesError:
            check("more than the shared strata hold -> TooFewImagesError", True)
        for fn, extra in ((M._load_data_csv, {}), (M._load_data_dirs, {})):
            try:
                fn(dict(args, concentration=1, **extra))
                check(f"{fn.__name__} refuses data.balance_strata", False, "no error")
            except ValueError as e:
                check(f"{fn.__name__} refuses data.balance_strata", "balance_strata" in str(e), str(e))

        print("6. c < 1: dilution disjoint from the balanced concept draws")
        with tempfile.TemporaryDirectory() as t3:
            M.data_dir = t3
            argsd = _fixture(t3, A, B, n=10, concentration=0.1, pool=400)
            bad = 0
            for seed in range(100):
                a, b, d1, d2 = _draws(argsd, seed)
                sets = [set(a), set(b), set(d1), set(d2)]
                bad += sum(len(sets[i] & sets[j]) for i in range(4) for j in range(i + 1, 4))
                bad += collections.Counter(map(STRATUM, a)) != collections.Counter(map(STRATUM, b))
            check("100 seeds: four draws pairwise disjoint, concept draws balanced", bad == 0, f"{bad} defects")
        M.data_dir = tmp

    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
