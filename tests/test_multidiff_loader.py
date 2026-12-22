"""main.load_data with data.group1_dirs: the multiple-differences configs of AD-Diff Bench (_load_data_jsons_multi).

Run: python tests/test_multidiff_loader.py   (CPU only, no server, no benchmark data; check 6 needs a git clone)

What must hold:
  1. group 1 = exactly n images of EACH of the k sub-target sets plus n_D = round(n / c) - k*n dilution images, so
     each sub-target makes up c of its group; group 2 = N = k*n reference images plus n_D dilution images,
  2. the draws are pairwise disjoint (no image in both groups, none twice), at c < 1 and c = 1,
  3. the same seed gives the same groups; at c = 1 group 1 is shuffled, not in sub-target blocks,
  4. fail fast: < 2 sub-targets, overlapping sub-targets, N != k*n, group1_dir together with group1_dirs, purity < 1,
     balance_strata, a non-jsons mode, a missing set, a pool too small for the dilution draws,
  5. the per-sub-target dilution is not undone by load_data's single-difference re-mix (250 concept images stay 250),
  6. single-difference configs (no group1_dirs) draw exactly what the committed main.py (git HEAD) draws: a guard
     for edits to main.py, skipped (with a SKIPPED line) outside a git clone.
"""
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
_CACHE_TMP = tempfile.mkdtemp(prefix="test_multidiff_cache_")
os.makedirs(os.path.join(_CACHE_TMP, "base"))
os.environ.update(AD_DIFF_CACHE_ROOT=_CACHE_TMP, AD_DIFF_CACHE_BACKEND="lmdb")
for _k in ("AD_DIFF_CACHE_BASE", "AD_DIFF_CACHE_DELTA"):
    os.environ.pop(_k, None)

import main as M  # noqa: E402

logging.disable(logging.INFO)
PASSED, FAILED = [], []


def check(name, cond, detail=""):
    (PASSED if cond else FAILED).append(name)
    print(f"  {'ok  ' if cond else 'FAIL'} {name}{'' if cond else '  -- ' + detail}")


def raises(fn, exc, text):
    try:
        fn()
    except exc as e:
        return text in str(e)
    return False


def _manifest(dirpath, name, paths):
    for p in paths:
        open(p, "w").close()
    out = os.path.join(dirpath, name)
    with open(out, "w") as f:
        json.dump({"patches": [{"patchpath": p} for p in paths]}, f)
    return out


def _fixture(tmp, k=3, n=4, n_sub=10, n_ref=150, concentration=0.1):
    imgs = os.path.join(tmp, "img")
    os.makedirs(imgs, exist_ok=True)
    subs = []
    for i in range(k):
        paths = [os.path.join(imgs, f"sub{i}_{j:04d}.jpg") for j in range(n_sub)]
        subs.append(_manifest(tmp, f"sub{i}.json", paths))
    ref = _manifest(tmp, "ref.json", [os.path.join(imgs, f"ref_{j:05d}.jpg") for j in range(n_ref)])
    data = {"mode": "jsons", "group1": "Multi", "group2": "Reference", "group1_dirs": subs, "group2_dir": ref,
            "dilution_dataset": ref, "num_images_per_subset": n, "num_images_per_group": k * n, "purity": 1.0,
            "concentration": concentration, "remove_overlaps_A": False, "remove_overlaps_B": True,
            "remove_overlaps_dilution_A": True, "remove_overlaps_dilution_B": False}
    return data


def _load(data, seed):
    return M.load_data({"data": dict(data, rng=random.default_rng(seed))})


def main():
    with tempfile.TemporaryDirectory() as tmp:
        k, n, c = 3, 4, 0.1
        data = _fixture(tmp, k=k, n=n, concentration=c)
        N, nD = k * n, int(round(n / c)) - k * n
        sub_of = {}
        for i, p in enumerate(data["group1_dirs"]):
            for e in json.load(open(p))["patches"]:
                sub_of[os.path.abspath(e["patchpath"])] = i

        # 1 + 2
        d1, d2, names = _load(data, 7)
        p1, p2 = [x["path"] for x in d1], [x["path"] for x in d2]
        per_sub = [sum(1 for p in p1 if sub_of.get(p) == i) for i in range(k)]
        check("group 1: exactly n images of every sub-target", per_sub == [n] * k, str(per_sub))
        check(f"group 1 size = round(n/c) = {round(n / c)} (each sub-target makes up c)", len(p1) == round(n / c), str(len(p1)))
        check(f"group 2 size = N + n_D = {N + nD}", len(p2) == N + nD, str(len(p2)))
        check("group 1 dilution images come from the reference pool only",
              sum(1 for p in p1 if p not in sub_of) == nD and all("ref_" in p for p in p1 if p not in sub_of))
        check("no image in both groups, none twice", not (set(p1) & set(p2)) and len(set(p1)) == len(p1) and len(set(p2)) == len(p2))
        check("group names", names == ["Multi", "Reference"])

        # 3
        e1, e2, _ = _load(data, 7)
        check("same seed -> same groups", [x["path"] for x in e1] == p1 and [x["path"] for x in e2] == p2)
        f1, _, _ = _load(data, 8)
        check("another seed -> other draws", [x["path"] for x in f1] != p1)
        d1c, d2c, _ = _load(dict(data, concentration=1.0), 7)
        q1 = [x["path"] for x in d1c]
        blocks = [sub_of[p] for p in q1]
        check("c = 1: group 1 = k*n images, group 2 = N, no dilution", len(q1) == N and len(d2c) == N and all(p in sub_of for p in q1))
        check("c = 1: group 1 shuffled, not in sub-target blocks", blocks != sorted(blocks), str(blocks))

        # 4
        check("fewer than 2 sub-targets refused",
              raises(lambda: _load(dict(data, group1_dirs=data["group1_dirs"][:1], num_images_per_group=n), 1), ValueError, "at least 2"))
        ov = _manifest(tmp, "overlap.json", [os.path.join(tmp, "img", "sub0_0000.jpg"), os.path.join(tmp, "img", "sub1_0000.jpg")])
        check("overlapping sub-target sets refused",
              raises(lambda: _load(dict(data, group1_dirs=[data["group1_dirs"][0], ov], num_images_per_group=2 * n), 1), ValueError, "share"))
        check("N != k * n refused", raises(lambda: _load(dict(data, num_images_per_group=N + 1), 1), ValueError, "must be k *"))
        check("group1_dir together with group1_dirs refused",
              raises(lambda: _load(dict(data, group1_dir=data["group1_dirs"][0]), 1), ValueError, "not both"))
        check("purity < 1 refused", raises(lambda: _load(dict(data, purity=0.9), 1), ValueError, "purity"))
        check("balance_strata refused", raises(lambda: _load(dict(data, balance_strata=True), 1), ValueError, "balance_strata"))
        check("non-jsons mode refused", raises(lambda: _load(dict(data, mode="dirs"), 1), ValueError, "needs data.mode jsons"))
        check("a missing sub-target set refused",
              raises(lambda: _load(dict(data, group1_dirs=data["group1_dirs"] + [os.path.join(tmp, "nope.json")], num_images_per_group=4 * n), 1),
                     ValueError, "do not exist"))
        small_dir = os.path.join(tmp, "small")
        os.makedirs(small_dir)
        small = _fixture(small_dir, k=k, n=n, n_ref=60)
        check("a reference pool too small for N + 2 n_D refused (TooFewImagesError)",
              raises(lambda: _load(small, 1), M.TooFewImagesError, "Not enough images"))

        # 5: k = 5, n = 5, c = 0.01: n_D = 475; the single-difference re-mix would keep int(min(2500, 479) * 0.01) = 4
        # of the 25 concept images (the same effect as 250 -> 49 at k = 5, n = 50, c = 0.001, with ~1k files, not ~100k)
        big = os.path.join(tmp, "big")
        os.makedirs(big)
        bigdata = _fixture(big, k=5, n=5, n_sub=8, n_ref=1000, concentration=0.01)
        b1, b2, _ = _load(bigdata, 3)
        bsub = {os.path.abspath(e["patchpath"]) for p in bigdata["group1_dirs"] for e in json.load(open(p))["patches"]}
        n_concept = sum(1 for x in b1 if x["path"] in bsub)
        check("k = 5, n = 5, c = 0.01: group 1 keeps all 25 concept images (not 4)", n_concept == 25, str(n_concept))
        check("k = 5, n = 5, c = 0.01: groups of round(n/c) = 500", len(b1) == 500 and len(b2) == 500, f"{len(b1)} / {len(b2)}")

        # 6: single-difference configs unchanged against git HEAD's main.py
        try:
            head_src = subprocess.run(["git", "-C", REPO, "show", "HEAD:main.py"], stdout=subprocess.PIPE,
                                      stderr=subprocess.DEVNULL, check=True).stdout
        except (OSError, subprocess.CalledProcessError):
            print("SKIPPED: check 6 (single-difference draws against git HEAD's main.py): not a git clone")
            return report()
        head_path = os.path.join(tmp, "main_head.py")
        with open(head_path, "wb") as f:
            f.write(head_src)
        os.symlink(os.path.join(REPO, "data_dir.json"), os.path.join(tmp, "data_dir.json"))   # main.py reads it beside itself
        spec = importlib.util.spec_from_file_location("main_head", head_path)
        H = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(H)
        single = dict(data)
        single.pop("group1_dirs")
        single.pop("num_images_per_subset")
        single["group1_dir"] = data["group1_dirs"][0]
        single["num_images_per_group"] = 5
        for conc in (1.0, 0.1):
            for seed in (0, 1, 2):
                a = M.load_data({"data": dict(single, concentration=conc, rng=random.default_rng(seed))})
                b = H.load_data({"data": dict(single, concentration=conc, rng=random.default_rng(seed))})
                ok = [[x["path"] for x in a[0]], [x["path"] for x in a[1]], a[2]] == [[x["path"] for x in b[0]], [x["path"] for x in b[1]], b[2]]
                check(f"single-difference config, c = {conc}, seed {seed}: identical to git HEAD", ok)
    report()


def report():
    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    import shutil
    try:
        main()
    finally:
        shutil.rmtree(_CACHE_TMP, ignore_errors=True)
