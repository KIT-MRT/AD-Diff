"""components/atomic_files.write_once: content-addressed files shared by workers on several nodes.
Run: python tests/test_atomic_files.py   (CPU, a temp dir; no server)
What must hold:
  * the first complete file wins: a second write of the same name leaves the published file untouched (same bytes,
    same inode, same mtime_ns -- the VLM cache's image_stats), and the second writer's copy is gone;
  * the temporary name carries the host, the pid and the thread, sits next to the target and has no leading dot;
  * a writer that fails leaves neither a temporary file nor a target behind, and its error propagates;
  * a filesystem without hard links raises (no silent fallback to a replace);
  * 32 threads writing one name: one file, no temporary file, every writer returned the target;
  * the production writer (ProtoSim's _save_atomic) goes through write_once, and a second _save_atomic of an existing
    crop does not change its mtime.
"""
import os
import socket
import sys
import tempfile
import threading
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from tests.optional_protosim import AVAILABLE as PROTOSIM_AVAILABLE, skipped as protosim_skipped  # noqa: E402
from components import atomic_files as AF  # noqa: E402

failures, checks = [], 0


def check(name, cond):
    global checks
    checks += 1
    if not cond:
        failures.append(name)
        print("FAIL:", name)


def raises(fn, exc):
    try:
        fn()
    except exc:
        return True
    except Exception as e:  # noqa: BLE001
        print("  (raised", type(e).__name__, e, ")")
        return False
    return False


td = tempfile.mkdtemp(prefix="adiff-atomic-")
target = os.path.join(td, "montage_abc.png")


def writer(content):
    def w(tmp):
        with open(tmp, "wb") as f:
            f.write(content)
    return w


AF.write_once(target, writer(b"first"))
st0 = os.stat(target)
time.sleep(0.02)
AF.write_once(target, writer(b"second"))
st1 = os.stat(target)
check("a second write of a published name leaves it untouched (bytes, inode, mtime_ns)",
      open(target, "rb").read() == b"first" and st1.st_ino == st0.st_ino and st1.st_mtime_ns == st0.st_mtime_ns)
check("no temporary file left after either write", sorted(os.listdir(td)) == ["montage_abc.png"])

tmp = AF.temp_name(target)
check("the temporary name: next to the target, no leading dot, host + pid + thread",
      os.path.dirname(tmp) == td and not os.path.basename(tmp).startswith(".")
      and tmp == f"{target}.tmp-{socket.gethostname()}-{os.getpid()}-{threading.get_ident()}")


def boom(tmp):
    with open(tmp, "wb") as f:
        f.write(b"half")
    raise RuntimeError("encoder died")


t2 = os.path.join(td, "crop_fail.png")
check("a failing writer's error propagates", raises(lambda: AF.write_once(t2, boom), RuntimeError))
check("... and leaves neither the target nor a temporary file", sorted(os.listdir(td)) == ["montage_abc.png"])

real_link = os.link


def no_links(src, dst):
    raise PermissionError(1, "Operation not permitted (no hard links here)")


os.link = no_links
try:
    t3 = os.path.join(td, "crop_nolink.png")
    check("a filesystem without hard links raises (no fallback to a replace)", raises(lambda: AF.write_once(t3, writer(b"x")), PermissionError))
    check("... and leaves nothing behind", not os.path.exists(t3) and sorted(os.listdir(td)) == ["montage_abc.png"])
finally:
    os.link = real_link

many = os.path.join(td, "many"); os.makedirs(many)
t4 = os.path.join(many, "crop_same.png")
outs, errs = [], []


def run_one(i):
    try:
        outs.append(AF.write_once(t4, writer(b"identical bytes")))
    except Exception as e:  # noqa: BLE001
        errs.append(repr(e))


ths = [threading.Thread(target=run_one, args=(i,)) for i in range(32)]
[t.start() for t in ths]
[t.join() for t in ths]
check("32 threads, one name: no error, every call returned the target, one file and no temporary file",
      not errs and outs == [t4] * 32 and os.listdir(many) == ["crop_same.png"] and open(t4, "rb").read() == b"identical bytes")

# ---- the production writer ----------------------------------------------------------------------------------------
# ProtoSim's _save_atomic is compiled from its source with write_once in scope: importing the whole adapter would need
# torch and ProtoSim's nested DINO checkout, which this check does not.
if PROTOSIM_AVAILABLE:
    import ast  # noqa: E402
    import numpy as np  # noqa: E402
    from PIL import Image  # noqa: E402

    ps_path = os.path.join(REPO, "external", "ProtoSim", "addiff_proposer.py")
    ps_src = open(ps_path).read()
    check("ProtoSim's _save_atomic goes through write_once", "write_once(path, lambda tmp: im.save(tmp" in ps_src
          and "from components.atomic_files import write_once" in ps_src)
    fn = [n for n in ast.parse(ps_src).body if isinstance(n, ast.FunctionDef) and n.name == "_save_atomic"]
    check("ProtoSim's adapter defines _save_atomic at module level", len(fn) == 1)
    ns = {"write_once": AF.write_once}
    exec(compile(ast.Module(body=fn, type_ignores=[]), ps_path, "exec"), ns)
    png = os.path.join(td, "crop_real.png")
    img = Image.fromarray((np.random.default_rng(0).random((40, 60, 3)) * 255).astype(np.uint8))
    ns["_save_atomic"](img, png)
    m0 = os.stat(png).st_mtime_ns
    time.sleep(0.02)
    ns["_save_atomic"](Image.new("RGB", (4, 4)), png)
    check("a second _save_atomic of an existing crop keeps the first file (mtime_ns and size unchanged)",
          os.stat(png).st_mtime_ns == m0 and Image.open(png).size == (60, 40))
else:
    protosim_skipped("the production writer (ProtoSim's _save_atomic)")

print(f"{checks - len(failures)}/{checks} checks passed" if not failures else f"{len(failures)} of {checks} checks FAILED")
sys.exit(1 if failures else 0)
