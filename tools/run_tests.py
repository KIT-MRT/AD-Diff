#!/usr/bin/env python3
"""Run the whole test suite and say, in one line, whether it passes.

The tests are plain scripts (`python tests/<file>.py`), not a pytest suite; this is their runner. They need no GPU, no
model server, no network and no benchmark data (fixtures are built in temporary directories), but the full environment
of README.md: requirements.txt, torch / torchvision / transformers (CPU builds suffice), the HypotheSAEs install
(`pip install -e external/HypotheSAEs`), the submodules (`git clone --recursive`), `anthropic` and `pytest`. Run it from
the repository root:

    python tools/run_tests.py                 # every tests/test_*.py
    python tools/run_tests.py views null      # only files whose name contains one of these strings
    python tools/run_tests.py -j 2            # 2 files at a time (still one process each)
    python tools/run_tests.py --all           # include the gated files (none at present)

ONE PROCESS PER FILE. The isolation is load-bearing: some modules keep global state for the life of the process (e.g. the
cache backend is chosen once per process) and many tests replace module globals (a stubbed model call, a fake cache)
without restoring them, so running the suite in one interpreter would turn those into cross-file interactions.

WHAT COUNTS AS FAILURE:
  1. a non-zero exit, and
  2. EXIT 0 WITH NO RESULT LINE. A file that returned early, or swallowed an exception at module scope, exits 0 and
     would be indistinguishable from a pass. A file must SAY how many checks it ran, or it did not run.

Both styles are handled: script-style files print `OK <n> checks passed`, and pytest-style ones carry a `__main__` block
that delegates to pytest and prints `<n> passed`. A file may print `SKIPPED: <reason>` lines for checks it could not run
(e.g. an optional binary that is not installed); they are listed under the file.

PER-FILE COUNTS ARE PRINTED, not just the total, so a file quietly dropping from 92 checks to 12 stays visible.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import glob
import os
import re
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Files that need more than a CPU and the environment (e.g. real model weights), skipped BY DEFAULT and reported loudly
# -- a skip that only shows in prose is the same failure class as a file that exits 0 having asserted nothing. Every
# current test runs on a CPU, so the list is empty.
GATED: dict = {}   # test file name -> why it is gated

# Result lines in this suite:
#   `OK  105 checks passed`     the common script-style ending
#   `105 checks passed`         the same without the OK banner
#   `10/10 checks passed`       files that report passed-of-total
#   `20 passed in 15.7s`        pytest-style files, via their __main__ delegation
# No leading (?:^|\s) anchor: in `10/10 checks passed` the digit run is preceded by `/`. A false
# "no result line" is worse than a miss, so this is deliberately permissive and the LAST match wins.
COUNT_RE = re.compile(r"(\d+)\s+(?:checks\s+)?passed\b")
# COMPLETION is a weaker signal than a COUNT: a file ending with `OK  all checks passed` (a banner
# without a number) reached its end and PASSES, its count shown as `?`. The genuine no-op prints
# NEITHER and is still caught. Only for files that finish WITHOUT a number; everything countable is
# handled by COUNT_RE above.
DONE_RE = re.compile(r"^\s*OK\b", re.M)
SKIP_RE = re.compile(r"^\s*SKIPPED:\s*(.+)$", re.M)


def run_one(path: str, timeout: int) -> dict:
    t0 = time.monotonic()
    try:
        p = subprocess.run([sys.executable, path], cwd=REPO, capture_output=True, text=True,
                           timeout=timeout)
        out, rc = p.stdout + p.stderr, p.returncode
    except subprocess.TimeoutExpired:
        return {"file": path, "ok": False, "checks": 0, "counted": False,
                "secs": time.monotonic() - t0, "why": f"TIMEOUT after {timeout}s",
                "skips": [], "tail": ""}
    counts = COUNT_RE.findall(out)
    checks = int(counts[-1]) if counts else None
    # A COUNT IMPLIES COMPLETION: the files end in several different ways, so matching the shape of
    # the closing line is fragile. If a number of passing checks was extracted, the file reached its
    # end; DONE_RE is needed ONLY for the countless banner case.
    finished = checks is not None or bool(DONE_RE.search(out))
    skips = SKIP_RE.findall(out)
    if rc != 0:
        why = f"exit {rc}"
    elif not finished:
        # the important case: green exit, no sign the file ran
        why = "exit 0 but printed NO completion line -- it asserted nothing, or returned early"
    else:
        why = ""
    return {"file": path, "ok": not why, "checks": checks or 0, "counted": checks is not None,
            "secs": time.monotonic() - t0, "why": why, "skips": skips,
            "tail": "\n".join(out.strip().splitlines()[-25:])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("filters", nargs="*", help="only run files whose basename contains one of these")
    ap.add_argument("--all", action="store_true", help="include the gated files (GATED)")
    ap.add_argument("-j", "--jobs", type=int, default=1,
                    help="files in flight at once; still one PROCESS each (default 1)")
    ap.add_argument("--timeout", type=int, default=1800, help="per-file timeout in seconds")
    args = ap.parse_args(argv)

    # ENVIRONMENT PREFLIGHT. Every test runs under THIS interpreter (sys.executable), so the wrong one
    # would fail the whole suite in a way that looks like dozens of broken files. Refuse up front,
    # naming the interpreter.
    env_name = os.environ.get("CONDA_DEFAULT_ENV", "<no conda env>")
    print(f"interpreter: {sys.executable}   conda env: {env_name}", flush=True)
    try:
        import lmdb   # noqa: F401  -- the repo's cache seam; absent in the system/base python
    except ImportError:
        print("REFUSING: this interpreter cannot import `lmdb`, which every cached call in the suite "
              "needs. That means the repository's Python environment is not active -- the result would be "
              "dozens of ModuleNotFoundError failures that have nothing to do with the code. Activate the "
              "environment with the packages of requirements.txt first.", flush=True)
        return 2

    files = sorted(glob.glob(os.path.join(REPO, "tests", "test_*.py")))
    if args.filters:
        files = [f for f in files if any(s in os.path.basename(f) for s in args.filters)]
    gated = [f for f in files if os.path.basename(f) in GATED]
    if not args.all:
        files = [f for f in files if os.path.basename(f) not in GATED]

    if not files:
        print("no test files matched -- refusing to report success over an empty set")
        return 2

    width = max(len(os.path.basename(f)) for f in files) + 2

    def emit(r, i):
        """Print as each file finishes, flushed: Python block-buffers stdout to a file, so printing
        only at the end would make a long run indistinguishable from a hang."""
        name = os.path.basename(r["file"])
        status = "ok  " if r["ok"] else "FAIL"
        n = f"{r['checks']:>5}" if r["counted"] else "    ?"
        print(f"  [{i:>2}/{len(files)}] {status} {name:<{width}} {n} checks  "
              f"{r['secs']:>6.1f}s" + (f"   {r['why']}" if r["why"] else ""), flush=True)
        for sk in r["skips"]:
            print(f"            SKIPPED: {sk}", flush=True)

    print(f"running {len(files)} file(s), one process each, jobs={args.jobs}\n", flush=True)
    results = []
    if args.jobs > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as ex:
            futs = {ex.submit(run_one, f, args.timeout): f for f in files}
            for i, fut in enumerate(concurrent.futures.as_completed(futs), 1):
                r = fut.result()
                results.append(r)
                emit(r, i)
    else:
        for i, f in enumerate(files, 1):
            r = run_one(f, args.timeout)
            results.append(r)
            emit(r, i)

    results.sort(key=lambda r: r["file"])

    failed = [r for r in results if not r["ok"]]
    total = sum(r["checks"] for r in results)
    uncounted = [r for r in results if r["ok"] and not r["counted"]]
    print(f"\n  {len(results) - len(failed)}/{len(results)} files, {total} checks"
          + (f"  (+{len(uncounted)} file(s) passed without reporting a count)" if uncounted else ""))
    for r in uncounted:
        print(f"    no count: {os.path.basename(r['file'])} -- it says OK but not how many; the "
              f"total above understates coverage and a silent drop there would not show")
    if gated and not args.all:
        for g in gated:
            print(f"  NOT RUN (gated): {os.path.basename(g)} -- {GATED[os.path.basename(g)]}."
                  f" Pass --all to include it.")
    for r in failed:
        print(f"\n===== {os.path.basename(r['file'])}: {r['why']}\n{r['tail']}")
    print("\n  RESULT: " + ("PASS" if not failed else f"FAIL ({len(failed)} file(s))"))
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
