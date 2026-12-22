"""main.py's manifest existence filter: one directory listing instead of one stat per path.

Run: python tests/test_existing_paths.py   (CPU only, no server, no benchmark data)

Why this exists. _filter_existing_paths() would otherwise stat every path a manifest lists, which on a shared
parallel file system is a metadata-heavy load. The nuImages vehicle manifest lists 136,850 patches, all in ONE
directory:

    136,850 x os.path.exists   1.552 ms each (cold)   ~212 s
    one os.listdir             136,850 entries         0.35 s      ~600x

The bar for the replacement is not "faster" but "the same answer". The one place a listing and a
stat genuinely disagree is symlinks -- os.path.exists FOLLOWS a link, so a broken one is False, while
its name is still in the listing -- so that case is pinned explicitly here rather than assumed away.
"""
import os
import shutil
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from main import _existing_paths, _dir_contents, _DIR_LISTING_CACHE  # noqa: E402
from serve import dir_listing as _DL  # noqa: E402  (the listing layer under _DIR_LISTING_CACHE)

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


def reference(paths):
    """What the code did before: one os.path.exists per path. The answer to match, exactly."""
    return {p for p in paths if os.path.exists(p)}


TMP = tempfile.mkdtemp(prefix="adiff-existing-paths-")
d1 = os.path.join(TMP, "images")
d2 = os.path.join(TMP, "other")
os.makedirs(d1)
os.makedirs(d2)
for i in range(6):
    open(os.path.join(d1, f"a{i}.jpg"), "wb").write(b"x")
open(os.path.join(d2, "b0.jpg"), "wb").write(b"y")
os.makedirs(os.path.join(d1, "subdir"))                      # a directory: exists() is True for it
os.symlink(os.path.join(d1, "a0.jpg"), os.path.join(d1, "link_ok.jpg"))
os.symlink(os.path.join(d1, "gone.jpg"), os.path.join(d1, "link_broken.jpg"))

# Absolute paths on purpose: abs_path() returns them unchanged, so this test does not depend on
# data_dir pointing anywhere in particular.
present = [os.path.join(d1, f"a{i}.jpg") for i in range(6)] + [os.path.join(d2, "b0.jpg")]
absent = [os.path.join(d1, "nope.jpg"), os.path.join(d2, "missing.jpg")]
in_missing_dir = [os.path.join(TMP, "no-such-dir", "x.jpg")]
link_ok = os.path.join(d1, "link_ok.jpg")
link_broken = os.path.join(d1, "link_broken.jpg")
subdir = os.path.join(d1, "subdir")

check("plain files present are kept", _existing_paths(set(present)) == set(present))
check("names not on disk are dropped", _existing_paths(set(present + absent)) == set(present))
check("a directory that does not exist drops everything under it, rather than raising",
      _existing_paths(set(present + in_missing_dir)) == set(present))
check("paths spanning several directories are all resolved",
      _existing_paths({present[0], present[-1]}) == {present[0], present[-1]})

# The symlink cases: the only way a listing and a stat can disagree.
check("a symlink to a real file is kept, as os.path.exists would", _existing_paths({link_ok}) == {link_ok})
check("a BROKEN symlink is dropped, as os.path.exists would -- its name IS in the listing",
      _existing_paths({link_broken}) == set())
check("and that matches the reference implementation exactly",
      _existing_paths({link_ok, link_broken}) == reference({link_ok, link_broken}))
check("a subdirectory counts as existing, as os.path.exists would",
      _existing_paths({subdir}) == reference({subdir}) == {subdir})

# The property that actually matters, over every combination at once.
everything = set(present + absent + in_missing_dir + [link_ok, link_broken, subdir])
check("identical to one-stat-per-path over the whole mixture",
      _existing_paths(everything) == reference(everything))
check("empty input is empty output, no directory read", _existing_paths(set()) == set())

# One directory read per directory, not one per path.
_DIR_LISTING_CACHE.clear(); _DL._PROCESS.clear()
_scans = {"n": 0}
_real_scandir = os.scandir


def counting_scandir(path):
    _scans["n"] += 1
    return _real_scandir(path)


os.scandir = counting_scandir
try:
    _existing_paths(set(present))                       # two directories
    check("one scandir per directory, not per path", _scans["n"] == 2)
    _existing_paths(set(present))                       # again: served from the cache
    check("repeat lookups reuse the cached listing", _scans["n"] == 2)
    _DIR_LISTING_CACHE.clear(); _DL._PROCESS.clear()
    _existing_paths(set(present))
    check("clearing the cache re-reads", _scans["n"] == 4)
finally:
    os.scandir = _real_scandir

check("a missing directory is cached as missing, not retried per path",
      _dir_contents(os.path.join(TMP, "no-such-dir")) is None)

shutil.rmtree(TMP, ignore_errors=True)
print(f"\n{len(PASSED)} checks passed")
