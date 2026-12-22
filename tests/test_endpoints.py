"""serve/endpoints.py: replica round-robin over host[:port] lists and the per-role in-flight gate.

Run: python tests/test_endpoints.py   (CPU only, no server)
"""
import os
import sys
import threading
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ["AD_DIFF_INFLIGHT_LLM"] = "2"
os.environ.pop("AD_DIFF_INFLIGHT_VLM", None)

from serve import endpoints as E  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


check("a plain host keeps the default port", E.parse_endpoints("node0405", "8000") == [("node0405", "8000")])
check("host:port entries keep their port; mixed lists keep order", E.parse_endpoints("a:8001, b ,c:8090", "8000") == [("a", "8001"), ("b", "8000"), ("c", "8090")])
check("a host name with digits and a suffix still parses", E.parse_endpoints("node0149i:8000", "1") == [("node0149i", "8000")])
seq = [E.resolve_endpoint("a:1,b:2,c", "9") for _ in range(7)]
check("resolve_endpoint round-robins per spec", seq == [("a", "1"), ("b", "2"), ("c", "9"), ("a", "1"), ("b", "2"), ("c", "9"), ("a", "1")])
check("a single-entry spec always returns itself", all(E.resolve_endpoint("h", "8000") == ("h", "8000") for _ in range(3)))
try:
    E.parse_endpoints(" , ", "1"); raised = False
except ValueError:
    raised = True
check("an empty spec raises", raised)
check("'none' parses as the absent-role sentinel", E.parse_endpoints("none", "8000") == [("none", "8000")])
try:
    E.resolve_endpoint("none", "8000"); raised = False
except RuntimeError as e:
    raised = "no server endpoint configured" in str(e)
check("resolving 'none' raises instead of falling back to localhost", raised)

# gate: AD_DIFF_INFLIGHT_LLM=2 -> at most two concurrent slots; no env -> no gate
peak = [0]; cur = [0]; lock = threading.Lock()
def work():
    with E.server_slot("llm"):
        with lock:
            cur[0] += 1; peak[0] = max(peak[0], cur[0])
        time.sleep(0.15)
        with lock:
            cur[0] -= 1
ts = [threading.Thread(target=work) for _ in range(6)]
t0 = time.perf_counter(); [t.start() for t in ts]; [t.join() for t in ts]; dt = time.perf_counter() - t0
check("the llm gate admits at most 2 concurrent requests (6 jobs of 0.15 s take >= 0.45 s)", peak[0] == 2 and dt >= 0.44)
peak[0] = 0
def work2():
    with E.server_slot("vlm"):
        with lock:
            cur[0] += 1; peak[0] = max(peak[0], cur[0])
        time.sleep(0.05)
        with lock:
            cur[0] -= 1
ts = [threading.Thread(target=work2) for _ in range(6)]; [t.start() for t in ts]; [t.join() for t in ts]
check("a role without a budget is not gated", peak[0] == 6)
check("the patched server modules import and use the resolver", all(
    "resolve_endpoint(" in open(os.path.join(REPO, "serve", f)).read() and "server_slot(" in open(os.path.join(REPO, "serve", f)).read()
    for f in ("utils_llm.py", "utils_vlm.py", "utils_clip.py")))
import serve.global_vars as G  # noqa: E402
check("ports are env-overridable per process", isinstance(G.VLLM_PORT, str) and isinstance(G.CLIP_PORT, str))
print(f"{len(PASSED)} checks passed")
