"""Server endpoints and per-role in-flight budgets.

Replicas: a hostname argument may be a comma-separated list of `host[:port]` entries; `resolve_endpoint()` returns
one (host, port) per call, round-robin per spec, so a process spreads its requests over the replicas it was given. A
plain `host` keeps the role's default port (serve/global_vars.py: VLLM_PORT / CLIP_PORT, both overridable per
process through AD_DIFF_VLLM_PORT / AD_DIFF_CLIP_PORT, which is how the sweep driver points a worker's external
adapters -- HypotheSAEs builds `http://{host}:{VLLM_PORT}` itself -- at its VLM replica). The replicas of a role must be
identical servers: which replica answers does not enter a request's payload or cache key.

Budgets: `server_slot(role)` is a per-process gate on concurrent requests to a role ("vlm", "llm", "clip"), sized by
AD_DIFF_INFLIGHT_{VLM,LLM,CLIP}; unset = no gate. The sweep driver sets each worker's share of the overall budget. The
gate wraps only the request itself (never the cache lookup), so cache hits are never throttled.
"""
from __future__ import annotations

import contextlib
import itertools
import os
import threading
from typing import Dict, Iterable, Iterator, Optional, Tuple

_lock = threading.Lock()
_cycles: Dict[Tuple[str, str], Iterator[Tuple[str, str]]] = {}
_gates: Dict[str, Optional[threading.BoundedSemaphore]] = {}
_parsed: Dict[Tuple[str, str], list] = {}


NONE = "none"   # a role with no server in this layout: resolve_endpoint() raises on use (fail fast, never localhost)


def parse_endpoints(spec: str, default_port: str) -> list[Tuple[str, str]]:
    if str(spec).strip().lower() == NONE:
        return [(NONE, str(default_port))]
    out = []
    for item in str(spec).split(","):
        item = item.strip()
        if not item:
            continue
        host, sep, port = item.rpartition(":")
        if sep and port.isdigit() and host:
            out.append((host, port))
        else:
            out.append((item, str(default_port)))
    if not out:
        raise ValueError(f"empty endpoint spec {spec!r}")
    return out


def resolve_endpoint(spec: str, default_port: str, exclude: Optional[Iterable[Tuple[str, str]]] = None) -> Tuple[str, str]:
    """One (host, port) for this request: round-robin over the entries of `spec`. `exclude`: entries to avoid when others
    exist (a retry that should go to another replica)."""
    if str(spec).strip().lower() == NONE:
        raise RuntimeError("no server endpoint configured for this role (endpoint spec 'none'): this stage needs a server "
                           "the current layout does not provide -- check the driver's --*-endpoints")
    key = (str(spec), str(default_port))
    with _lock:
        eps = _parsed.get(key)
        if eps is None:
            eps = _parsed[key] = parse_endpoints(spec, default_port)
    avoid = {(str(h), str(p)) for h, p in (exclude or ())}
    cands = [e for e in eps if e not in avoid] or eps
    if len(cands) == 1:
        return cands[0]
    with _lock:
        cyc = _cycles.get(key)
        if cyc is None:
            cyc = _cycles[key] = itertools.cycle(eps)
        for _ in range(len(eps)):
            ep = next(cyc)
            if ep in cands:
                return ep
    return cands[0]


def _gate(role: str) -> Optional[threading.BoundedSemaphore]:
    with _lock:
        if role not in _gates:
            raw = os.environ.get(f"AD_DIFF_INFLIGHT_{role.upper()}")
            _gates[role] = threading.BoundedSemaphore(int(raw)) if raw and int(raw) > 0 else None
        return _gates[role]


@contextlib.contextmanager
def server_slot(role: str):
    """Hold one of the role's in-flight slots for the duration of a request (no-op without a budget)."""
    sem = _gate(role)
    if sem is None:
        yield
        return
    with sem:
        yield


def reset_for_tests() -> None:
    with _lock:
        _cycles.clear()
        _gates.clear()
        _parsed.clear()
