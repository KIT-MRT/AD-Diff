"""End to end: the Valkey host (`python -m serve.cache_backends host`) and the cache clients of other processes.

Run: python tests/test_valkey_host_client.py   (needs valkey-server: $AD_DIFF_VALKEY_BIN or on PATH, else SKIPPED; CPU only,
about 10 s; one short-lived server on a free port, killed by PID at the end whatever happens)
What must hold:
  * the host launches the server, writes <state>/server.json (host, port, pid) and prints `VALKEY READY host:port`;
  * a client process (AD_DIFF_CACHE_BACKEND=valkey, the same state directory) finds it through server.json: a miss is None,
    first-write-wins, bulk writes report what landed, get_many keeps order, roles are namespaced, bytes round-trip raw;
  * a second host on the same state directory refuses to start (`VALKEY ALREADY-RUNNING`, exit 1);
  * on SIGTERM the host saves the RDB (`VALKEY SAVED`), stops the server (`VALKEY STOPPED ... rc=0`) and exits 0;
  * a restarted host loads that RDB: a fresh client reads every entry written before the stop.
"""
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)
    print(f"ok   {name}", flush=True)


binary = os.environ.get("AD_DIFF_VALKEY_BIN") or shutil.which("valkey-server")
if not binary or not os.path.exists(binary):
    print("SKIPPED: no valkey-server (set AD_DIFF_VALKEY_BIN or put valkey-server on PATH)")
    print("OK 0 checks passed")
    sys.exit(0)


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


tmp = tempfile.mkdtemp(prefix="adiff-valkey-host-")
state = os.path.join(tmp, "valkey")
env = {k: v for k, v in os.environ.items() if not k.startswith("AD_DIFF_CACHE")}
env.update(AD_DIFF_CACHE_BACKEND="valkey", AD_DIFF_CACHE_VALKEY_STATE=state, AD_DIFF_VALKEY_BIN=binary,
           AD_DIFF_CACHE_VALKEY_PORT=str(free_port()), AD_DIFF_CACHE_VALKEY_ADVERTISE_HOST="127.0.0.1",
           PYTHONPATH=REPO + os.pathsep + env.get("PYTHONPATH", ""))

CLIENT = r"""
import json, sys
from serve import cache_backends as cb
llm = cb.open_cache("llm", "unused-llm-path")
out = {"type": type(llm).__name__, "connected": cb.ValkeyCache._client is not None}
if sys.argv[1] == "write":
    out["miss"] = llm.get("k1")
    llm.put_if_absent("k1", "v1")
    llm.put_if_absent("k1", "v1-second-write")
    out["first_write"] = llm.get("k1")
    out["landed"] = cb.bulk_put_if_absent(llm, [("k2", "v2"), ("k3", "v3"), ("k1", "x")])
    out["many"] = llm.get_many(["k3", "absent", "k1", "k2"])
    out["other_role"] = cb.open_cache("vlm", "unused-vlm-path").get("k1")
    llm.put_if_absent("bin", b"\x00\x01raw bytes")
    out["raw"] = llm.get("bin", raw=True).hex()
else:
    out["many"] = llm.get_many(["k1", "k2", "k3"])
    out["raw"] = (llm.get("bin", raw=True) or b"").hex()
print("RESULT " + json.dumps(out), flush=True)
"""


def run_client(mode):
    p = subprocess.run([sys.executable, "-c", CLIENT, mode], cwd=REPO, env=env, capture_output=True, text=True, timeout=60)
    found = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT ")]
    assert p.returncode == 0 and found, f"client failed (rc {p.returncode}):\n{p.stdout}\n{p.stderr}"
    return json.loads(found[-1][len("RESULT "):])


class Host:
    """A host process whose output lines are collected by a reader thread."""

    def __init__(self):
        self.lines = []
        self.proc = subprocess.Popen([sys.executable, "-m", "serve.cache_backends", "host", "--poll", "0.2"], cwd=REPO, env=env,
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for ln in self.proc.stdout:
            self.lines.append(ln.rstrip("\n"))

    def find(self, pattern):
        return next((m for m in (re.search(pattern, ln) for ln in list(self.lines)) if m), None)

    def wait_for(self, pattern, timeout):
        """The first output line matching `pattern`, waiting up to `timeout` s (less if the host exits)."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and self.proc.poll() is None:
            m = self.find(pattern)
            if m:
                return m
            time.sleep(0.1)
        time.sleep(0.3)                  # let the reader drain the last lines
        return self.find(pattern)

    def output(self):
        return "\n".join(self.lines)


hosts, server_pids, finished = [], set(), False


def remember_server():
    try:
        with open(os.path.join(state, "server.json")) as f:
            server_pids.add(int(json.load(f)["pid"]))
    except (OSError, ValueError, KeyError):
        pass


try:
    # ---- 1. the host launches and announces the server ------------------------------------------------------------------
    h1 = Host()
    hosts.append(h1)
    m = h1.wait_for(r"VALKEY READY (\S+):(\d+)", 60)
    remember_server()
    check("the host prints VALKEY READY host:port", m is not None and m.group(1) == "127.0.0.1")
    info = json.load(open(os.path.join(state, "server.json")))
    check("server.json names the announced address and the server's pid",
          info["host"] == "127.0.0.1" and str(info["port"]) == m.group(2) and int(info["pid"]) > 0)
    check("the state directory holds the password file and the RDB directory",
          os.path.isfile(os.path.join(state, "auth")) and os.path.isdir(os.path.join(state, "data")))

    # ---- 2. a client in another process -----------------------------------------------------------------------------
    out = run_client("write")
    check("the client opens a ValkeyCache and is connected when open_cache returns", out["type"] == "ValkeyCache" and out["connected"])
    check("a miss is None", out["miss"] is None)
    check("first-write-wins (SET NX)", out["first_write"] == "v1")
    check("bulk_put_if_absent reports the two new keys, not the existing one", out["landed"] == 2)
    check("get_many keeps order and gives None for a miss", out["many"] == ["v3", None, "v1", "v2"])
    check("roles are namespaced on the shared server", out["other_role"] is None)
    check("bytes round-trip through a raw read", bytes.fromhex(out["raw"]) == b"\x00\x01raw bytes")

    # ---- 3. a second host on the same state directory refuses ---------------------------------------------------------
    p2 = subprocess.run([sys.executable, "-m", "serve.cache_backends", "host"], cwd=REPO, env=env, capture_output=True, text=True,
                        timeout=60)
    check("a second host refuses while server.json names a live server (VALKEY ALREADY-RUNNING, exit 1)",
          p2.returncode == 1 and "VALKEY ALREADY-RUNNING" in p2.stdout)

    # ---- 4. SIGTERM: save, stop, exit 0 -------------------------------------------------------------------------------
    h1.proc.send_signal(signal.SIGTERM)
    rc = h1.proc.wait(timeout=120)
    check("on SIGTERM the host saves the RDB and stops the server cleanly (VALKEY SAVED, VALKEY STOPPED rc=0, exit 0)",
          rc == 0 and h1.wait_for(r"VALKEY SAVED", 5) is not None and h1.wait_for(r"VALKEY STOPPED \S+ rc=0", 5) is not None)
    check("the RDB is on disk", os.path.getsize(os.path.join(state, "data", "dump.rdb")) > 0)

    # ---- 5. a restarted host loads it ---------------------------------------------------------------------------------
    h2 = Host()
    hosts.append(h2)
    m2 = h2.wait_for(r"VALKEY READY (\S+):(\d+)", 60)
    remember_server()
    check("a restarted host comes up on the same state directory", m2 is not None)
    out2 = run_client("read")
    check("a fresh client reads every entry written before the stop", out2["many"] == ["v1", "v2", "v3"]
          and bytes.fromhex(out2["raw"]) == b"\x00\x01raw bytes")
    h2.proc.send_signal(signal.SIGTERM)
    check("...and that host stops cleanly as well", h2.proc.wait(timeout=120) == 0)
    finished = True
finally:
    for h in hosts:
        if h.proc.poll() is None:
            h.proc.kill()
            h.proc.wait(timeout=30)
    remember_server()
    for pid in server_pids:             # the server runs in its own session: kill it by PID, never by pattern
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                ours = os.path.basename(binary).encode() in f.read()
        except OSError:
            ours = False                # already gone
        if ours:
            os.kill(pid, signal.SIGKILL)
    if not finished:
        for h in hosts:
            print("---- host output ----\n" + h.output())
    shutil.rmtree(tmp, ignore_errors=True)

print(f"OK {len(PASSED)} checks passed")
