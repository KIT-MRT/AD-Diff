"""The judge (LLMEvaluator) scores a config's hypotheses concurrently.

Run: python tests/test_judge_concurrency.py   (CPU only, the judge is a stub)

`evaluator.max_workers` (default n_hypotheses) bounds the verdict requests in flight within one evaluate() call; results
come back in input order and a failure propagates. Verdicts and metrics must be identical to the sequential loop
(max_workers: 1): same requests, same cache keys, same greedy judge.
"""
import os
import sys
import tempfile
import threading
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.pop("AD_DIFF_CACHE_ROOT", None)
os.environ.pop("AD_DIFF_CACHE_BACKEND", None)
os.environ["AD_DIFF_CACHE_DELTA"] = tempfile.mkdtemp(prefix="judge_concurrency_cache_")   # a throwaway LMDB, not the repo's cache/
os.chdir(REPO)

import components.evaluator as E  # noqa: E402
from components.evaluator import LLMEvaluator, UnparseableJudgeAnswerError  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


ARGS = {"model": "stub", "think": False, "greedy": True, "n_hypotheses": 5, "eval_llm_hostname": "localhost"}
HYPS = ["HYP-ALPHA", "HYP-BRAVO", "HYP-CHARLIE", "HYP-DELTA", "HYP-ECHO"]
VERDICTS = {"HYP-ALPHA": "2", "HYP-BRAVO": "0", "HYP-CHARLIE": "1", "HYP-DELTA": "0", "HYP-ECHO": "1"}
DELAY = 0.25


def install_fake(verdict_of, delay=DELAY):
    """A judge stub that sleeps `delay` per call and records how many calls overlapped."""
    state = {"active": 0, "peak": 0, "calls": []}
    lock = threading.Lock()

    def fake(prompt, model, **kw):
        text = max((h for h in verdict_of if h in prompt), key=len)   # the hypothesis is in the user prompt
        with lock:
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
            state["calls"].append(text)
        try:
            time.sleep(delay)
            return (verdict_of[text], "")
        finally:
            with lock:
                state["active"] -= 1

    E.get_llm_output = fake
    return state


REAL = E.get_llm_output
try:
    # ---- 1. default: n_hypotheses verdicts in flight, results in input order -----------------------------------------
    st = install_fake(VERDICTS)
    t0 = time.perf_counter()
    m, rows = LLMEvaluator(ARGS).evaluate(HYPS, "gt_a", "gt_b")
    dt = time.perf_counter() - t0
    check("default max_workers is n_hypotheses", LLMEvaluator(ARGS).judge_workers() == 5)
    check(f"five verdicts overlapped (peak {st['peak']}) and took {dt:.2f} s, well under five sequential delays", st["peak"] >= 2 and dt < 4 * DELAY)
    check("rows are in input order with the scripted verdicts", [r["hypothesis"] for r in rows] == HYPS and [r["score"] for r in rows] == [2, 0, 1, 0, 1])
    check("metrics follow from the ordered verdicts", m["acc@1"] == 1.0 and m["acc@5"] == 1.0 and m["n_candidates"] == 5)
    check("every hypothesis was judged exactly once", sorted(st["calls"]) == sorted(HYPS))

    # ---- 2. max_workers: 1 is the sequential loop ---------------------------------------------------------------------
    st1 = install_fake(VERDICTS)
    t0 = time.perf_counter()
    m1, rows1 = LLMEvaluator({**ARGS, "max_workers": 1}).evaluate(HYPS, "gt_a", "gt_b")
    dt1 = time.perf_counter() - t0
    check(f"max_workers 1: no overlap (peak {st1['peak']}), calls in input order, {dt1:.2f} s", st1["peak"] == 1 and st1["calls"] == HYPS and dt1 >= 5 * DELAY * 0.9)
    check("sequential and concurrent give identical metrics and rows", m1 == m and rows1 == rows)
    check("max_workers 0 or 2 are honoured as 1 and 2", LLMEvaluator({**ARGS, "max_workers": 0}).judge_workers() == 1 and LLMEvaluator({**ARGS, "max_workers": 2}).judge_workers() == 2)
    st2 = install_fake(VERDICTS)
    LLMEvaluator({**ARGS, "max_workers": 2}).evaluate(HYPS, "gt_a", "gt_b")
    check(f"max_workers 2 keeps at most two in flight (peak {st2['peak']})", st2["peak"] == 2)

    # ---- 3. a bad verdict still aborts, named in input order ----------------------------------------------------------
    install_fake({**VERDICTS, "HYP-CHARLIE": "7"})
    try:
        LLMEvaluator(ARGS).evaluate(HYPS, "gt_a", "gt_b")
        raised = None
    except UnparseableJudgeAnswerError as e:
        raised = str(e)
    check("a verdict outside the rubric raises UnparseableJudgeAnswerError under concurrency, naming the hypothesis", raised is not None and "HYP-CHARLIE" in raised)

finally:
    E.get_llm_output = REAL
print(f"{len(PASSED)} checks passed")
