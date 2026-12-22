"""One image-directory listing per node, shared by main._dir_contents and fast_realpath (serve/dir_listing.py).

Run: python tests/test_dir_listing.py   (CPU only, no server, no data; its temporary trees go to the system temp dir)

What must hold:
  * the listing is one os.scandir pass's answer (names that are not / are symlinks), incl. odd names;
  * both callers share ONE listing per directory per process, with nothing set;
  * the directory's own errors keep their meaning (missing -> None in both callers; a file -> NotADirectoryError);
  * with AD_DIFF_DIRLIST_CACHE set: a settled directory is listed once and filed; a fresh process reads the file without
    listing; 8 processes arriving together list it ONCE; a recently modified directory is never filed; a changed directory
    is a new key; a malformed or foreign file is ignored and replaced; a name with a newline is never filed;
  * a failure of the cache itself never turns into "missing" (it lists directly), and an uncreatable cache dir raises.
"""
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import main as M  # noqa: E402
from serve import dir_listing as DL  # noqa: E402
from serve import utils_general as UG  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


def truth(d):
    plain, links = set(), set()
    with os.scandir(d) as it:
        for e in it:
            (links if e.is_symlink() else plain).add(e.name)
    return frozenset(plain), frozenset(links)


def reset():
    DL._PROCESS.clear()
    DL._WARNED.clear()
    M._DIR_LISTING_CACHE.clear()
    UG._DIR_SYMLINKS_CACHE.clear()
    UG._REALPATH_CACHE.clear()
    UG._REALDIR_CACHE.clear()


def settle(d, age=3600.0):
    t = time.time() - age
    os.utime(d, (t, t))


def make_dir(path, n=6, odd=True):
    os.makedirs(path)
    for i in range(n):
        open(os.path.join(path, f"a{i}.jpg"), "wb").write(b"x")
    os.makedirs(os.path.join(path, "subdir"))
    os.symlink(os.path.join(path, "a0.jpg"), os.path.join(path, "link_ok.jpg"))
    os.symlink(os.path.join(path, "gone.jpg"), os.path.join(path, "link_broken.jpg"))
    if odd:
        open(os.path.join(path, "straße é.jpg"), "wb").write(b"u")
        open(os.path.join(os.fsencode(path), b"raw\xff\xfe.jpg"), "wb").write(b"b")   # not UTF-8: surrogate-escaped name
    return path


CHILD = r"""
import json, os, sys
sys.path.insert(0, sys.argv[1])
from serve import dir_listing as DL
mode, d, count = sys.argv[2], sys.argv[3], sys.argv[4]
real_scan = DL._scan
def scan(real):
    if mode == "forbid":
        raise AssertionError("listed although a filed listing exists")
    with open(count, "a") as f:
        f.write(f"{os.getpid()}\n")
    if mode == "slow":
        import time; time.sleep(1.5)        # the others arrive while this one lists
    return real_scan(real)
DL._scan = scan
p, l = DL.listing(d)
print(json.dumps([sorted(p), sorted(l)]))
"""


def child(mode, d, count, env):
    return subprocess.Popen([sys.executable, "-c", CHILD, REPO, mode, d, count], env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, errors="surrogateescape")


def as_listing(out):
    p, l = json.loads(out)
    return frozenset(p), frozenset(l)


def lists_in(root):
    return sorted(f for f in os.listdir(root) if f.endswith(".list"))


class Capture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.msgs = []

    def emit(self, record):
        self.msgs.append(record.getMessage())


cap = Capture()
logging.getLogger().addHandler(cap)
logging.getLogger().setLevel(logging.INFO)

TMP = tempfile.mkdtemp(prefix="dirlist-test-")
os.environ.pop(DL.ENV, None)
try:
    # --- nothing set: the process layer -------------------------------------------------------------------------
    d = make_dir(os.path.join(TMP, "d"))
    settle(d)
    reset()
    check("the listing is one scandir pass's answer (plain / symlinks, odd names incl. undecodable bytes)",
          DL.listing(d) == truth(d) and "raw\udcff\udcfe.jpg" in truth(d)[0] and "link_broken.jpg" in truth(d)[1])
    reset()
    scans = []
    real_scan = DL._scan
    DL._scan = lambda real: scans.append(real) or real_scan(real)
    try:
        dc = M._dir_contents(d)
        rp = UG.fast_realpath(os.path.join(d, "link_ok.jpg"))
        rp2 = UG.fast_realpath(os.path.join(d, "a1.jpg"))
    finally:
        DL._scan = real_scan
    check("main._dir_contents and fast_realpath share ONE listing per directory per process", len(scans) == 1)
    check("and their answers are unchanged", dc == truth(d) and rp == os.path.realpath(os.path.join(d, "link_ok.jpg"))
          and rp2 == os.path.realpath(os.path.join(d, "a1.jpg")))
    check("the existence check over that listing still matches os.path.exists",
          M._existing_paths({os.path.join(d, n) for n in ("a0.jpg", "nope.jpg", "link_ok.jpg", "link_broken.jpg", "subdir")})
          == {os.path.join(d, n) for n in ("a0.jpg", "link_ok.jpg", "subdir")})
    missing, afile = os.path.join(TMP, "no-such-dir"), os.path.join(d, "a0.jpg")
    reset()
    try:
        DL.listing(missing)
        raised = None
    except OSError as e:
        raised = type(e)
    check("a missing directory raises FileNotFoundError; both callers answer None as before",
          raised is FileNotFoundError and M._dir_contents(missing) is None and UG._dir_symlinks(missing) is None)
    try:
        DL.listing(afile)
        raised = None
    except OSError as e:
        raised = type(e)
    check("a file raises NotADirectoryError; main._dir_contents answers None as before",
          raised is NotADirectoryError and M._dir_contents(afile) is None)
    check("nothing set: no file is written anywhere", DL.node_root() is None)

    # --- AD_DIFF_DIRLIST_CACHE set: the node layer -----------------------------------------------------------------
    root = os.path.join(TMP, "node-cache")          # created on first use
    env = dict(os.environ, **{DL.ENV: root})
    os.environ[DL.ENV] = root
    reset()
    check("a settled directory is listed and filed once", DL.listing(d) == truth(d) and len(lists_in(root)) == 1)
    count = os.path.join(TMP, "count-forbid")
    p = child("forbid", d, count, env)
    out, err = p.communicate(timeout=120)
    check("a fresh process reads the filed listing without listing (odd names round-trip)",
          p.returncode == 0 and as_listing(out) == truth(d))
    d2 = os.path.join(TMP, "d2")
    make_dir(d2, n=2000, odd=False)
    settle(d2)
    count = os.path.join(TMP, "count-race")
    procs = [child("slow", d2, count, env) for _ in range(8)]
    outs = [pr.communicate(timeout=300) for pr in procs]
    n_scans = len(open(count).read().split()) if os.path.exists(count) else 0
    check("8 processes arriving together list the directory ONCE and all get its listing",
          all(pr.returncode == 0 for pr in procs) and n_scans == 1 and all(as_listing(o) == truth(d2) for o, _ in outs))
    d3 = os.path.join(TMP, "d3")
    make_dir(d3, odd=False)                          # mtime = now: not settled
    before = lists_in(root)
    reset()
    check("a recently modified directory is listed directly and never filed",
          DL.listing(d3) == truth(d3) and lists_in(root) == before)
    open(os.path.join(d, "added.jpg"), "wb").write(b"n")
    settle(d, age=1800.0)                            # changed, then settled again under another mtime
    reset()
    got = DL.listing(d)
    check("a changed directory is a new key: the new listing, filed beside the old",
          got == truth(d) and "added.jpg" in got[0] and len(lists_in(root)) == len(before) + 1)
    # malformed: drop the last name line of d's current file, keep its header
    reset()
    sig = (lambda st: [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns])(os.stat(os.path.realpath(d)))
    fpath = DL._file_for(root, os.path.realpath(d), sig)
    lines = open(fpath, encoding="utf-8", errors="surrogateescape", newline="").read().split("\n")
    open(fpath, "w", encoding="utf-8", errors="surrogateescape", newline="").write("\n".join(lines[:-2] + [""]))
    cap.msgs.clear()
    got = DL.listing(d)
    check("a malformed file is ignored with a warning and replaced by a valid one",
          got == truth(d) and any("malformed or foreign" in m for m in cap.msgs) and DL._read(fpath, os.path.realpath(d), sig) == truth(d))
    sig2 = (lambda st: [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns])(os.stat(os.path.realpath(d2)))
    shutil.copy(DL._file_for(root, os.path.realpath(d2), sig2), fpath)    # d2's listing under d's name
    reset()
    check("a foreign file (another directory's listing under this key) is never served", DL.listing(d) == truth(d))
    # a name with a newline: listed correctly, never filed
    d4 = os.path.join(TMP, "d4")
    make_dir(d4, odd=False)
    open(os.path.join(d4, "two\nlines.jpg"), "wb").write(b"z")
    settle(d4)
    before = lists_in(root)
    reset()
    check("a name with a newline is listed correctly and never filed",
          DL.listing(d4) == truth(d4) and "two\nlines.jpg" in truth(d4)[0] and lists_in(root) == before)
    # the cache itself fails (lock cannot be created): the answer is the listing, never "missing"
    d5 = os.path.join(TMP, "d5")
    make_dir(d5, odd=False)
    settle(d5)
    os.chmod(root, 0o500)
    try:
        reset()
        cap.msgs.clear()
        dc = M._dir_contents(d5)
        DL._PROCESS.clear()                          # the second caller must meet the failing cache too
        fr = UG._dir_symlinks(os.path.realpath(d5))
    finally:
        os.chmod(root, 0o700)
    check("a failing cache (lock not creatable) lists directly with a warning; neither caller answers 'missing'",
          dc == truth(d5) and fr == truth(d5)[1] and any("cannot open the lock" in m for m in cap.msgs))
    # an uncreatable cache dir is a configuration error: it raises, and neither caller turns it into None
    os.environ[DL.ENV] = os.path.join(d, "a0.jpg", "sub")
    reset()
    errs = []
    for fn in (lambda: DL.listing(d), lambda: M._dir_contents(d), lambda: UG._dir_symlinks(os.path.realpath(d))):
        try:
            fn()
            errs.append(None)
        except RuntimeError as e:
            errs.append(DL.ENV in str(e))
    check("an uncreatable AD_DIFF_DIRLIST_CACHE raises RuntimeError naming it, in both callers", errs == [True, True, True])
    os.environ[DL.ENV] = root

    # --- for the record: a big directory, listed vs read from its file -----------------------------------------------
    big = os.path.join(TMP, "big")
    os.makedirs(big)
    for i in range(20000):
        open(os.path.join(big, f"crop_{i:024d}.png"), "wb").close()
    settle(big)
    reset()
    t0 = time.perf_counter()
    DL.listing(big)
    t1 = time.perf_counter()
    reset()
    DL.listing(big)
    t2 = time.perf_counter()
    print(f"20,000 entries: listed + filed {t1 - t0:.2f}s, read from the file {t2 - t1:.2f}s (this filesystem: {TMP})")
finally:
    try:
        os.chmod(os.path.join(TMP, "node-cache"), 0o700)
    except OSError:
        pass
    shutil.rmtree(TMP, ignore_errors=True)
print(f"{len(PASSED)} checks passed")
