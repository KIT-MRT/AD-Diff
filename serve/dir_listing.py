"""One listing per image directory, shared by every caller in a process and, optionally, by every process on a machine.

Two callers read whole image directories, each to answer a question for every file in it with ONE directory read instead
of one stat per path:
  * main._dir_contents -- load_data's existence check (which manifest paths are on disk);
  * serve.utils_general._dir_symlinks -- fast_realpath's question "is this basename a symlink?".
Benchmark image directories can hold hundreds of thousands of files, and on network or FUSE file systems many processes
listing the same huge directories at once can dominate a sweep's data loading.

listing(abs_dir) -> (plain, links): frozensets of the names in abs_dir that are not / are symlinks, exactly one os.scandir
pass's answer (DirEntry.is_symlink()). It raises the OSError os.stat / os.scandir raise for the directory itself; callers
map that to their own "missing" answer.

Layers:
  1. process: one listing per RESOLVED directory, shared by both callers;
  2. machine, opt-in: AD_DIFF_DIRLIST_CACHE=<dir> -- a machine-local, private directory (e.g. under /dev/shm, created if
     missing). The first process that needs a directory lists it under an exclusive flock and files the listing there;
     processes that arrive meanwhile wait for the lock and read the file. Unset or empty = layer 1 only. A value that
     cannot be created as a directory raises (a setup error, not a cache miss).

When a filed listing is used. Only for the directory it was taken of, unchanged: the file is named by, and its header
records, the resolved path and the directory's (st_dev, st_ino, st_size, st_mtime_ns) at listing time, and a read must match
all of them and the entry counts. Adding or removing an entry sets the directory's mtime to the current time, so a directory
that changed since is a different key. That argument fails only inside one mtime tick (a change in the same tick as the
listing would keep the old stamp), so a directory modified less than SETTLE_S ago is listed directly and never filed. The
benchmark trees are write-once; a private cache directory per run bounds the rest.

Failures of the cache itself (lock, read, write) never change an answer: they log a warning and the directory is listed
directly. They must never surface as an OSError of the directory, which a caller would read as "missing" and so drop every
image under it.
"""
import fcntl
import hashlib
import json
import logging
import os
import stat
import time
from typing import Dict, FrozenSet, Optional, Tuple

ENV = "AD_DIFF_DIRLIST_CACHE"
SETTLE_S = 600.0          # a directory modified less than this many seconds ago is never filed (module docstring)
SLOW_S = 10.0             # a listing or a lock wait longer than this is logged at INFO with its time
FORMAT = 1

Listing = Tuple[FrozenSet[str], FrozenSet[str]]
_PROCESS: Dict[str, Listing] = {}
_WARNED = set()


def _warn_once(kind: str, msg: str) -> None:
    if kind not in _WARNED:
        _WARNED.add(kind)
        logging.warning(f"[dirlist] {msg} -- listing directly (answers unchanged); further warnings of this kind suppressed")


def _scan(real: str) -> Listing:
    t0 = time.perf_counter()
    plain, links = set(), set()
    with os.scandir(real) as it:
        for entry in it:
            (links if entry.is_symlink() else plain).add(entry.name)
    dt = time.perf_counter() - t0
    if dt > SLOW_S:
        logging.info(f"[dirlist] listed {real}: {len(plain) + len(links)} entries in {dt:.1f}s (pid {os.getpid()})")
    return frozenset(plain), frozenset(links)


def node_root() -> Optional[str]:
    root = os.environ.get(ENV, "")
    if not root:
        return None
    try:
        os.makedirs(root, mode=0o700, exist_ok=True)
    except OSError as e:
        raise RuntimeError(f"{ENV}={root!r} cannot be created as a directory ({type(e).__name__}: {e}); "
                           f"set it to a machine-local writable directory or unset it") from e
    if not os.path.isdir(root):
        raise RuntimeError(f"{ENV}={root!r} is not a directory")
    return root


def _file_for(root: str, real: str, sig: list) -> str:
    key = json.dumps([real, sig]).encode("ascii")      # ensure_ascii: any name, incl. surrogate-escaped bytes, is ASCII here
    return os.path.join(root, hashlib.sha256(key).hexdigest()[:40] + ".list")


def _read(path: str, real: str, sig: list) -> Optional[Listing]:
    """The filed listing at `path` if it is the listing of `real` at `sig`, else None (absent, foreign or malformed)."""
    try:
        with open(path, encoding="utf-8", errors="surrogateescape", newline="") as f:
            data = f.read()
    except FileNotFoundError:
        return None
    lines = data.split("\n")
    try:
        head = json.loads(lines[0])
    except ValueError:
        head = None
    ok = (isinstance(head, dict) and head.get("v") == FORMAT and head.get("dir") == real and head.get("stat") == sig
          and isinstance(head.get("plain"), int) and isinstance(head.get("links"), int)
          and lines[-1] == "" and len(lines) == 2 + head["plain"] + head["links"])
    if not ok:
        _warn_once("malformed", f"ignoring a malformed or foreign listing file {path} for {real}")
        return None
    n = head["plain"]
    return frozenset(lines[1:1 + n]), frozenset(lines[1 + n:-1])


def _write(path: str, real: str, sig: list, result: Listing) -> None:
    plain, links = sorted(result[0]), sorted(result[1])
    if any("\n" in name for name in plain) or any("\n" in name for name in links):
        _warn_once("newline", f"{real} holds a name with a newline; not filing its listing")
        return
    head = json.dumps({"v": FORMAT, "dir": real, "stat": sig, "plain": len(plain), "links": len(links)})
    tmp = f"{path}.tmp{os.getpid()}"
    try:
        with open(tmp, "w", encoding="utf-8", errors="surrogateescape", newline="") as f:
            f.write(head + "\n")
            if plain:
                f.write("\n".join(plain) + "\n")
            if links:
                f.write("\n".join(links) + "\n")
        os.replace(tmp, path)
    except OSError as e:
        _warn_once("write", f"cannot file the listing of {real} under {path} ({type(e).__name__}: {e})")
        try:
            os.unlink(tmp)
        except OSError:
            pass


def _node_listing(root: str, real: str) -> Listing:
    st = os.stat(real)                                   # the directory's own error (missing, no permission) propagates
    if not stat.S_ISDIR(st.st_mode):
        return _scan(real)                               # raises NotADirectoryError, as os.scandir always did
    if time.time() - st.st_mtime_ns / 1e9 < SETTLE_S:
        return _scan(real)                               # recently changed: could change again within its mtime tick
    sig = [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns]
    path = _file_for(root, real, sig)
    try:
        got = _read(path, real, sig)
    except OSError as e:
        _warn_once("read", f"cannot read {path} ({type(e).__name__}: {e})")
        return _scan(real)
    if got is not None:
        return got
    try:
        fd = os.open(path + ".lock", os.O_CREAT | os.O_RDWR, 0o600)
    except OSError as e:
        _warn_once("lock", f"cannot open the lock {path}.lock ({type(e).__name__}: {e})")
        return _scan(real)
    try:
        t0 = time.perf_counter()
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
        except OSError as e:
            _warn_once("lock", f"cannot lock {path}.lock ({type(e).__name__}: {e})")
            return _scan(real)
        waited = time.perf_counter() - t0
        if waited > SLOW_S:
            logging.info(f"[dirlist] waited {waited:.1f}s for another process's listing of {real} (pid {os.getpid()})")
        try:
            got = _read(path, real, sig)                 # filed by the process we waited for
        except OSError as e:
            _warn_once("read", f"cannot read {path} ({type(e).__name__}: {e})")
            got = None
        if got is not None:
            return got
        result = _scan(real)
        _write(path, real, sig, result)
        return result
    finally:
        os.close(fd)                                     # releases the flock


def listing(abs_dir: str) -> Listing:
    """(names that are not symlinks, names that are) in abs_dir: one listing per resolved directory per process, and per
    machine when AD_DIFF_DIRLIST_CACHE is set. Raises what os.stat / os.scandir raise for the directory itself."""
    real = os.path.realpath(abs_dir)
    hit = _PROCESS.get(real)
    if hit is not None:
        return hit
    root = node_root()
    result = _scan(real) if root is None else _node_listing(root, real)
    _PROCESS[real] = result
    return result
