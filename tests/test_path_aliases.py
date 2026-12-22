"""Path aliases (AD_DIFF_PATH_ALIASES): serve.utils_general.fast_realpath maps a resolved prefix back to its canonical
spelling, so a machine that reaches the canonical data paths through symlinks into other storage (e.g. <mount point> ->
/dev/shm/<unpacked copy>) keys every image exactly as a machine that has the data at those paths.
Run: python tests/test_path_aliases.py   (CPU only, no server)
What must hold:
  * unset / empty: fast_realpath == os.path.realpath (the storage spelling), no [paths] line;
  * set: the canonical path of an image in a "mounted" layout and in the symlinked layout give the SAME string -- including
    a symlink inside one copy that points at another copy's canonical path, and nested aliases (longest prefix wins);
  * the alias applies on a path-component boundary only, is idempotent, and leaves paths outside every alias alone;
  * the CLIP key path / file:// URL (utils_clip._resolve), the VLM key's image paths and image_stats_match see the
    canonical spelling;
  * every malformed spec is refused (PathAliasError), above all a canonical prefix that does not resolve to its resolved
    prefix (the typo case).
"""
import io
import os
import shutil
import sys
import tempfile
from contextlib import redirect_stderr

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.pop("AD_DIFF_PATH_ALIASES", None)

from serve import utils_general as UG  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


def reset(spec=None):
    """A fresh process as far as fast_realpath is concerned: the env, the parsed aliases and every memo."""
    if spec is None:
        os.environ.pop(UG.PATH_ALIASES_ENV, None)
    else:
        os.environ[UG.PATH_ALIASES_ENV] = spec
    UG._PATH_ALIASES = None
    UG._REALPATH_CACHE.clear()
    UG._REALDIR_CACHE.clear()
    UG._DIR_SYMLINKS_CACHE.clear()


def raises(fn, needle):
    try:
        fn()
    except UG.PathAliasError as e:
        return needle in str(e)
    return False


TMP = os.path.realpath(tempfile.mkdtemp(prefix="path_aliases_"))
J = os.path.join
try:
    # the storage the data copies are unpacked into (e.g. /dev/shm/addiff-data/<copy>)
    SHM = J(TMP, "shm", "addiff-data")
    A, B, AB = J(SHM, "bundleA"), J(SHM, "bundleB"), J(SHM, "bundleA-extra")
    for d in (J(A, "nuimages", "car"), J(A, "nested", "inner"), J(B, "zod"), J(AB, "x")):
        os.makedirs(d)
    for f in (J(A, "nuimages", "car", "0001.jpg"), J(A, "nested", "inner", "n.jpg"), J(B, "zod", "z.jpg"), J(AB, "x", "e.jpg")):
        open(f, "wb").write(b"img")
    # the canonical paths: mount points, here symlinks into that storage
    CANON = J(TMP, "canonical", "data")
    os.makedirs(CANON)
    MA, MB, MN = J(CANON, "patches"), J(CANON, "zod", "mnt"), J(CANON, "nested-mount")
    os.makedirs(os.path.dirname(MB))
    os.symlink(A, MA)
    os.symlink(B, MB)
    os.symlink(J(A, "nested"), MN)                     # a second mount point INSIDE bundle A's storage: nested aliases
    os.symlink(J(MB, "zod", "z.jpg"), J(A, "nuimages", "car", "0002.jpg"))   # bundle A links to bundle B's CANONICAL path
    # a site that MOUNTS the bundles at the canonical paths: os.path.realpath there returns the canonical string itself
    img1, img2, imgz, imgn = (J(MA, "nuimages", "car", "0001.jpg"), J(MA, "nuimages", "car", "0002.jpg"),
                              J(MB, "zod", "z.jpg"), J(MN, "inner", "n.jpg"))
    SPEC = f"{A}={MA};{B}={MB};{J(A, 'nested')}={MN}"

    # ---- 1. unset: exactly os.path.realpath ------------------------------------------------------------------------------
    reset()
    err = io.StringIO()
    with redirect_stderr(err):
        got = [UG.fast_realpath(p) for p in (img1, img2, imgz, imgn)]
    check("unset: fast_realpath == os.path.realpath (the storage spelling), no [paths] line",
          got == [os.path.realpath(p) for p in (img1, img2, imgz, imgn)] and got[0].startswith(A + os.sep)
          and "[paths]" not in err.getvalue() and UG.path_aliases() == [])
    reset("  ;  ")
    check("empty / blank entries: no aliases", UG.path_aliases() == [] and UG.fast_realpath(img1) == os.path.realpath(img1))

    # ---- 2. set: the canonical spelling, as a mounting site has it -------------------------------------------------------
    reset(SPEC)
    err = io.StringIO()
    with redirect_stderr(err):
        got = {p: UG.fast_realpath(p) for p in (img1, img2, imgz, imgn)}
    check("set: every image keys under its canonical path (what os.path.realpath gives where the bundles are mounted)",
          got == {img1: img1, img2: imgz, imgz: imgz, imgn: imgn})
    check("a symlink inside bundle A to bundle B's canonical path resolves to B's CANONICAL path", got[img2] == imgz)
    check("nested aliases: the longest resolved prefix wins (bundle A's nested mount keeps its own canonical name)",
          got[imgn] == imgn and not got[imgn].startswith(MA))
    check("the [paths] line names the aliases once", err.getvalue().count("[paths]") == 1 and MA in err.getvalue())
    check("idempotent: the canonical spelling maps to itself", all(UG.fast_realpath(v) == v for v in got.values()))
    check("the storage spelling itself maps to the canonical one too", UG.fast_realpath(J(A, "nuimages", "car", "0001.jpg")) == img1)
    check("component boundary: bundleA's alias leaves bundleA-extra alone",
          UG.fast_realpath(J(AB, "x", "e.jpg")) == J(AB, "x", "e.jpg") and UG.apply_path_alias(A + "-extra/x") == A + "-extra/x")
    check("a path outside every alias is untouched", UG.fast_realpath(J(TMP, "canonical")) == J(TMP, "canonical"))
    check("the prefix itself maps", UG.apply_path_alias(A) == MA and UG.apply_path_alias(B) == MB)

    # ---- 3. the key builders see the canonical spelling ------------------------------------------------------------------
    from serve import utils_clip as UC  # noqa: E402
    check("CLIP: _resolve (the key path and the file:// URL the ranker sends) is the canonical path",
          UC._resolve(img1) == img1 and UC._resolve(img2) == imgz)
    stats = UG.get_image_stats([img1])
    check("image_stats_match: an entry filed under the canonical path matches the symlinked site's file",
          UG.image_stats_match(stats, [UG.fast_realpath(img1)]) and UG.image_stats_match({img1: stats[img1]}, [img1]))
    from serve import utils_vlm as UV  # noqa: E402
    k_canon = UV.vlm_request_key([imgz], "describe", "Qwen/Qwen3.8-27B")
    k_storage = UV.vlm_request_key([J(B, "zod", "z.jpg")], "describe", "Qwen/Qwen3.8-27B")
    k_link = UV.vlm_request_key([img2], "describe", "Qwen/Qwen3.8-27B")
    reset()
    k_unset = UV.vlm_request_key([J(B, "zod", "z.jpg")], "describe", "Qwen/Qwen3.8-27B")
    reset(SPEC)
    check("VLM: the request key (resolved paths) is the same for the canonical path, the storage path and a link to it -- "
          "and differs from the unaliased key", k_canon == k_storage == k_link and k_unset != k_canon
          and imgz in k_canon and B not in k_canon)

    # ---- 4. refusals -----------------------------------------------------------------------------------------------------
    P = UG.parse_path_aliases
    check("refused: no '='", raises(lambda: P(f"{A}"), "is not '<resolved prefix>=<canonical prefix>'"))
    check("refused: two '='", raises(lambda: P(f"{A}={MA}={MB}"), "is not '<resolved prefix>=<canonical prefix>'"))
    check("refused: a relative prefix", raises(lambda: P(f"shm/x={MA}"), "absolute, normalised"))
    check("refused: a trailing slash", raises(lambda: P(f"{A}/={MA}"), "absolute, normalised"))
    check("refused: '..' in a prefix", raises(lambda: P(f"{A}/../bundleA={MA}"), "absolute, normalised"))
    check("refused: '/'", raises(lambda: P(f"/={MA}"), "absolute, normalised"))
    check("refused: a prefix mapped to itself", raises(lambda: P(f"{A}={A}"), "to itself"))
    check("refused: a resolved prefix given twice", raises(lambda: P(f"{A}={MA};{A}={MA}"), "given twice"))
    check("refused: a canonical prefix that resolves elsewhere (the typo case)", raises(lambda: P(f"{A}={MB}"), "does not reach"))
    check("refused: a canonical prefix that does not exist", raises(lambda: P(f"{A}={MA}-typo"), "does not reach"))
    reset(f"{A}={MB}")
    check("...and fast_realpath raises on its first call instead of keying under the wrong name",
          raises(lambda: UG.fast_realpath(img1), "does not reach"))

finally:
    reset()
    shutil.rmtree(TMP, ignore_errors=True)

print(f"{len(PASSED)} checks passed")
