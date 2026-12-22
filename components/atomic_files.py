"""Content-addressed files that several workers may write at once: the first complete file wins and is never replaced.

ProtoSim's crop / montage PNGs are named by a hash of what they show, and the VLM request that sends one is cached
under its resolved path, checked against the file's (mtime_ns, size) on every hit (serve/utils_general image_stats).
Two writers of one name produce identical bytes, but a second os.replace() still gives the file a new mtime, so an
entry cached with the first file's stats would then fail its check and be deleted and re-queried.

The writes are atomic (a private temporary name, then a link), so a reader never sees a half-written PNG, and safe for
GPU workers on several nodes that share one output directory:
  * the temporary name carries the host as well as the pid and thread (pids repeat across nodes);
  * the file is published with os.link(), which fails when the name exists: the first writer wins, later writers drop
    their copy, the published file is never replaced (stable mtime). A filesystem without hard links raises here
    instead of falling back to a replace (tmpfs and GPFS have them).
"""
from __future__ import annotations

import os
import socket
import threading
from typing import Callable


def temp_name(path: str) -> str:
    """The private temporary name next to `path`: <name>.tmp-<host>-<pid>-<thread> (no leading dot, so a glob sees it)."""
    return f"{path}.tmp-{socket.gethostname()}-{os.getpid()}-{threading.get_ident()}"


def write_once(path: str, write: Callable[[str], None]) -> str:
    """Write `path` through `write(tmp)` unless a complete file is already published there; return `path`.

    The bytes go to temp_name(path), then os.link() publishes them under `path`. FileExistsError means another writer
    published first: its file stays as it is and this copy is removed. The temporary file never outlives the call."""
    tmp = temp_name(path)
    try:
        write(tmp)
        try:
            os.link(tmp, path)
        except FileExistsError:
            pass                    # another writer won; identical content by construction (content-addressed name)
    finally:
        try:
            os.remove(tmp)
        except FileNotFoundError:
            pass
    return path
