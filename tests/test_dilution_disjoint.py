"""main._load_data_jsons / load_data: the dilution draws share no image with either side's concept draw or each other.

Run: python tests/test_dilution_disjoint.py   (CPU only, no server, no benchmark data)

Why this exists. At c < 1 each group is its N concept images plus M = round(N (1/c - 1)) dilution images. In most
annotation-filtered configs the reference set B IS the dilution set, so a dilution pool that excludes only its own side's
concept draw (an earlier rule) would let group 1's dilution pick up about (1-c)/2 of B's sampled images: the same
image in both groups, and twice in group 1 once a purity swap moved it there. Pinned here:

  1. the four draws (A, B, dilution 1, dilution 2) are pairwise disjoint, on a fixture where B lies inside the pool,
  2. after the purity swap and the dilution mix the two groups share no image and repeat none, at the usual sizes,
  3. the concept draws are exactly the plain first two draws of the run's RNG (the fix touches only the dilution),
  4. a config whose dilution pool cannot meet B (remove_overlaps_dilution_B) draws exactly what the old rule drew,
  5. a pool sized by the generator's rule (N = int(c * floor(D/2))) never runs short, in every seed.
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

logging.disable(logging.INFO)

PASSED = []
FAILED = []


def check(name, cond, detail=""):
    (PASSED if cond else FAILED).append(name)
    print(f"  {'ok  ' if cond else 'FAIL'} {name}{'' if cond else '  -- ' + detail}")


def _manifest(dirpath, name, paths):
    """Write a patch manifest plus the (empty) files it lists -- the loader filters to what exists."""
    for p in paths:
        open(p, "w").close()
    out = os.path.join(dirpath, name)
    with open(out, "w") as f:
        json.dump({"patches": [{"patchpath": p} for p in paths]}, f)
    return out


def _fixture(tmp, n_concept=12, n_pool=200, num_images_per_group=5, concentration=0.1, dilution_b=False):
    imgs = os.path.join(tmp, "img")
    os.makedirs(imgs, exist_ok=True)
    concept = [os.path.join(imgs, f"concept_{i:05d}.jpg") for i in range(n_concept)]
    background = [os.path.join(imgs, f"bg_{i:05d}.jpg") for i in range(n_pool)]
    g1 = _manifest(tmp, "group1.json", concept)
    # B is the class parent and also the dilution set (group2_dir == dilution_dataset), as in most benchmark configs
    g2 = _manifest(tmp, "group2.json", background + concept)
    return {
        "mode": "jsons", "group1": "Concept", "group2": "Class", "group1_dir": g1, "group2_dir": g2,
        "dilution_dataset": g2, "num_images_per_group": num_images_per_group, "purity": 1.0,
        "remove_overlaps_A": False, "remove_overlaps_B": True,
        "remove_overlaps_dilution_A": True, "remove_overlaps_dilution_B": dilution_b,
        "concentration": concentration, "ignore_missing_images": False,
    }, set(concept), set(background)


def _rng(seed):
    return random.Generator(random.Philox(random.SeedSequence([seed])))


def _draws(args, seed):
    a = dict(args, rng=_rng(seed))
    d1, d2, _, dil1, dil2 = M._load_data_jsons(a)
    return [x["path"] for x in d1], [x["path"] for x in d2], list(dil1), list(dil2)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        M.data_dir = tmp
        args, concept, background = _fixture(tmp)
        N = args["num_images_per_group"]
        Mdil = int(round(N * (1.0 / args["concentration"] - 1.0)))
        print("1. the four draws are pairwise disjoint (B inside the dilution pool)")
        bad, b_in_pool = 0, 0
        for seed in range(300):
            a, b, d1, d2 = _draws(args, seed)
            sets = [set(a), set(b), set(d1), set(d2)]
            bad += sum(len(sets[i] & sets[j]) for i in range(4) for j in range(i + 1, 4))
            bad += sum(len(x) != len(s) for x, s in zip((a, b, d1, d2), sets))
            b_in_pool += len(set(b) & background)
        check("no image in two draws, none twice in one (300 seeds)", bad == 0, f"{bad} shared")
        check("the fixture exercises the case: B's draw lies in the dilution pool", b_in_pool == 300 * N, str(b_in_pool))
        check("sizes: N concept and M dilution images per side", (len(a), len(b), len(d1), len(d2)) == (N, N, Mdil, Mdil),
              str((len(a), len(b), len(d1), len(d2))))

        print("2. load_data with a purity swap: the final groups share nothing and repeat nothing")
        bad = 0
        for p in (1.0, 0.8, 0.6):
            for seed in range(100):
                g1, g2, _ = M.load_data({"data": dict(args, purity=p, rng=_rng(seed))})
                p1, p2 = [x["path"] for x in g1], [x["path"] for x in g2]
                bad += len(set(p1) & set(p2)) + (len(p1) - len(set(p1))) + (len(p2) - len(set(p2)))
                bad += (len(p1), len(p2)) != (N + Mdil, N + Mdil)
        check("purity 1.0 / 0.8 / 0.6 x 100 seeds: disjoint, duplicate-free, N + M each", bad == 0, f"{bad} defects")

        print("3. the concept draws are the run's plain first two draws")
        ok = True
        for seed in range(50):
            a, b, _, _ = _draws(args, seed)
            r = _rng(seed)
            ok &= a == M._sample(r, concept, N) and b == M._sample(r, background, N)   # B's pool: B - A
        check("A and B drawn exactly as _sample(A), _sample(B - A) (50 seeds)", ok)

        print("4. a pool that cannot meet B draws what the old rule drew")
        tb = os.path.join(tmp, "b")
        os.makedirs(os.path.join(tb, "img_other"))
        args_b, concept_b, background_b = _fixture(tb, dilution_b=True)
        # a dilution set of its own that overlaps B (and not A); remove_overlaps_dilution_B takes B out of it, so the
        # pool is exactly `extra` and can never contain one of B's images -- the old and the new rule coincide
        extra = [os.path.join(tb, "img_other", f"other_{i:05d}.jpg") for i in range(200)]
        args_b["dilution_dataset"] = _manifest(tb, "dilution.json", extra + sorted(background_b)[:20])
        ok = True
        for seed in range(50):
            a, b, d1, d2 = _draws(args_b, seed)
            r = _rng(seed)
            a0, b0 = M._sample(r, concept_b, N), M._sample(r, background_b, N)
            pool = set(extra)                                                  # D - A - B
            o1 = M._sample(r, pool - set(a0), Mdil)                            # the old rule, side 1
            o2 = M._sample(r, (pool - set(b0)) - set(o1), Mdil)                # the old rule, side 2
            ok &= (a, b, d1, d2) == (a0, b0, o1, o2)
        check("remove_overlaps_dilution_B: all four draws identical to the old rule (50 seeds)", ok)

        print("5. the generator's size rule never runs the pool short")
        c = 0.1
        tc = os.path.join(tmp, "c")
        os.makedirs(tc)
        args5, _, _ = _fixture(tc, n_concept=30, n_pool=200, concentration=c)
        args5["num_images_per_group"] = int(c * (200 // 2))                    # N = c * D'/2 on D' = 200: N = 10, M = 90
        errors = 0
        for seed in range(300):
            try:
                _draws(args5, seed)
            except M.TooFewImagesError:
                errors += 1
        check(f"N = {args5['num_images_per_group']}, M = 90, |D'| = 200: no TooFewImagesError in 300 seeds", errors == 0,
              f"{errors} errors")

    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
