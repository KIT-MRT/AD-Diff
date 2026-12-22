"""data/recreate_benchmark_variants.py on the miniature tree (tests/release_fixture.py).

  python -m pytest tests/test_recreate_benchmark_variants.py -q

The fixture's images were rendered with the benchmark's own code from synthetic raw frames. The tool deletes
nothing: it recreates the variants into a copy of the data root without them, and must reproduce them byte for
byte, KITTI (incl. a tight crop without stored geometry) and ZOD (incl. the half-size frame). Negative controls: a
changed checksum, a wrong stored geometry, a missing raw frame.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import shutil
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "tests"))
import release_fixture as FX  # noqa: E402
from components import patch_views as PV  # noqa: E402

TOOL = os.path.join(REPO, "data", "recreate_benchmark_variants.py")
OTHER = ("nopad", "pad0-5_c0-0-0_bbox255-0-0_th5", "full_image")


def entries(ad, ds, cls, key):
    return json.load(open(os.path.join(ad, PV.parent_manifest_rel(ds, cls, key))))["patches"]


def release_copy(fx, tmp):
    """A data root as the release ships it: every manifest, only the C images; and the checksum lists."""
    src = os.path.join(fx["tree"], "ad-datasets")
    dst = os.path.join(tmp, "data", "ad-datasets")
    sums = {}
    for ds, cls in (("kitti", "Car"), ("zod", "Vehicle")):
        rows = []
        for key in ("pad0-5_c0-0-0",) + OTHER:
            rel = PV.parent_manifest_rel(ds, cls, key)
            os.makedirs(os.path.dirname(os.path.join(dst, rel)), exist_ok=True)
            shutil.copy(os.path.join(src, rel), os.path.join(dst, rel))
            for e in entries(src, ds, cls, key):
                p = os.path.join(src, e["patchpath"])
                b = open(p, "rb").read()
                rows.append(f"data/ad-datasets/{e['patchpath']}\t{len(b)}\t{hashlib.sha256(b).hexdigest()}")
                if key == "pad0-5_c0-0-0":
                    os.makedirs(os.path.dirname(os.path.join(dst, e["patchpath"])), exist_ok=True)
                    shutil.copy(p, os.path.join(dst, e["patchpath"]))
        lst = os.path.join(tmp, f"images_{ds}.tsv.gz")
        open(lst, "wb").write(gzip.compress(("path\tsize\tsha256\n" + "\n".join(sorted(set(rows))) + "\n").encode()))
        sums[ds] = lst
    return dst, sums


def run(*args):
    p = subprocess.run([sys.executable, TOOL, *args], capture_output=True, text=True, cwd=REPO)
    return p.returncode, p.stdout + p.stderr


@pytest.mark.parametrize("ds,cls", [("kitti", "Car"), ("zod", "Vehicle")])
def test_recreates_byte_identical(tmp_path, ds, cls):
    fx = FX.make_tree(str(tmp_path / "fx"))
    dst, sums = release_copy(fx, str(tmp_path / "rel"))
    rc, out = run("--data-root", dst, "--dataset", ds, "--raw-root", os.path.join(fx["raw"], ds), "--workers", "2",
                  "--checksums", sums[ds], "--report", str(tmp_path / "r.json"))
    assert rc == 0, out
    rep = json.load(open(tmp_path / "r.json"))
    assert rep["checksums"]["ok"] == rep["files"] and rep["checksums"]["mismatch"] == 0
    for key in OTHER:
        for e in entries(dst, ds, cls, key):
            assert open(os.path.join(dst, e["patchpath"]), "rb").read() == \
                open(os.path.join(fx["tree"], "ad-datasets", e["patchpath"]), "rb").read(), e["patchpath"]
    # a second run keeps every file
    rc, out = run("--data-root", dst, "--dataset", ds, "--raw-root", os.path.join(fx["raw"], ds), "--workers", "1",
                  "--report", str(tmp_path / "r2.json"))
    assert rc == 0 and json.load(open(tmp_path / "r2.json"))["written"] == 0, out
    # the shipped C images verify without raw data
    rc, out = run("--data-root", dst, "--dataset", ds, "--variants", "pad0-5_c0-0-0", "--verify-only", "--checksums", sums[ds])
    assert rc == 0, out


def test_checksum_mismatch_fails(tmp_path):
    fx = FX.make_tree(str(tmp_path / "fx"))
    dst, sums = release_copy(fx, str(tmp_path / "rel"))
    rows = gzip.decompress(open(sums["kitti"], "rb").read()).decode().split("\n")
    rows[1] = "\t".join(rows[1].split("\t")[:2] + ["0" * 64])
    open(sums["kitti"], "wb").write(gzip.compress("\n".join(rows).encode()))
    rc, out = run("--data-root", dst, "--dataset", "kitti", "--raw-root", os.path.join(fx["raw"], "kitti"), "--checksums", sums["kitti"])
    assert rc == 1 and "1 differ" in out, out


def test_wrong_geometry_and_missing_frame_fail(tmp_path):
    fx = FX.make_tree(str(tmp_path / "fx"))
    dst, _ = release_copy(fx, str(tmp_path / "rel"))
    p = os.path.join(dst, PV.parent_manifest_rel("kitti", "Car", "pad0-5_c0-0-0_bbox255-0-0_th5"))
    m = json.load(open(p))
    m["patches"][8]["patch_data"]["patch_top_left"][0] += 1     # object 8 is in frame 000002
    json.dump(m, open(p, "w"))
    os.remove(os.path.join(fx["raw"], "kitti", "training/image_2/000001.png"))
    rc, out = run("--data-root", dst, "--dataset", "kitti", "--raw-root", os.path.join(fx["raw"], "kitti"))
    assert rc == 1 and "geometry" in out and "raw frame missing" in out, out


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
