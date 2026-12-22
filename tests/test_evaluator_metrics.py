#!/usr/bin/env python
"""A judge that cannot return a verdict aborts the run loudly -- after re-sampling, never by NaN (LLMEvaluator).

Run: python tests/test_evaluator_metrics.py   (CPU only, the judge is a stub)

An empty verdict is a reasoning-only generation of the judge: vLLM applies the guided_choice grammar only after the
harmony marker <|start|>assistant<|channel|>final<|message|>, so a generation that ends inside the analysis channel
returns '' although the constraint was sent. A judge failure is the evaluation's, not the method's, so the retry lives
in the judge only, and a pair is never silently dropped (a NaN would change a mean in a way that may depend on the
method's output).

What must hold:
  * an empty or None verdict is re-sampled, up to JUDGE_VERDICT_ATTEMPTS fresh samples in total, with the cache bypassed
    on the retries so a stale or empty entry can never be replayed;
  * that many empties in a row raises UnparseableJudgeAnswerError -- there is no NaN branch;
  * a NON-empty verdict outside the rubric raises immediately, without a retry (a retry would hide a protocol break).
"""
import math
import os
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.pop("AD_DIFF_CACHE_ROOT", None)
os.environ.pop("AD_DIFF_CACHE_BACKEND", None)
os.environ["AD_DIFF_CACHE_DELTA"] = tempfile.mkdtemp(prefix="evaluator_metrics_cache_")   # a throwaway LMDB, not the repo's cache/

import components.evaluator as E  # noqa: E402
from components.evaluator import JUDGE_CHOICES, JUDGE_VERDICT_ATTEMPTS, UnparseableJudgeAnswerError  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


ARGS = {"model": "stub", "think": False, "greedy": True, "n_hypotheses": 5,
        "eval_llm_hostname": "localhost",
        "max_workers": 1}   # the stub below scripts verdicts IN CALL ORDER, so the judge must call sequentially


def run(verdicts, n_hyp=None):
    """Run the evaluator with a stubbed judge that hands out `verdicts` IN CALL ORDER -- so a retry
    consumes the next item. Returns (metrics, calls, use_cache flags per call). A call beyond the
    list is a test failure, not an IndexError: it means the evaluator retried when it should not."""
    seq = list(verdicts)
    calls = {"n": 0, "use_cache": []}

    def fake_llm(prompt, model, **kw):
        i = calls["n"]; calls["n"] += 1
        assert i < len(seq), f"evaluator made call #{i + 1} but only {len(seq)} verdicts were scripted"
        calls["use_cache"].append(kw.get("use_cache", True))
        return (seq[i], "some reasoning" if seq[i] in (None, "", "  ") else "")

    real = E.get_llm_output
    E.get_llm_output = fake_llm
    try:
        hyps = [f"h{i}" for i in range(len(seq) if n_hyp is None else n_hyp)]
        m, _ = E.LLMEvaluator(ARGS).evaluate(hyps, "gt_a", "gt_b")
        return m, calls["n"], calls["use_cache"]
    finally:
        E.get_llm_output = real


def metrics_for(verdicts):
    return run(verdicts)[0]


def raises(verdicts, n_hyp=None):
    try:
        run(verdicts, n_hyp)
    except UnparseableJudgeAnswerError as e:
        return e
    return None


check("the attempt budget is a named constant, and it is 3", JUDGE_VERDICT_ATTEMPTS == 3)

# ---- 1. a transient empty verdict clears on re-sample ---------------------------------------
m, n, uc = run(["", "", "1"], n_hyp=1)
check("'' then '' then '1' on one hypothesis scores the '1': acc@1 == 0.5", m["acc@1"] == 0.5)
check("... using exactly three calls", n == 3)
check("... the first call may use the cache, the retries MUST bypass it", uc == [True, False, False])
m, n, _ = run(["", "2"], n_hyp=1)
check("one empty then a verdict: two calls, verdict scored", n == 2 and m["acc@1"] == 1.0)
m, n, _ = run([None, "2"], n_hyp=1)
check("None is the same event as '' (a null content field), not a separate branch", n == 2 and m["acc@1"] == 1.0)
m, n, _ = run(["  ", "0"], n_hyp=1)
check("whitespace-only is empty", n == 2 and m["acc@1"] == 0.0)

# ---- 2. a persistent empty ABORTS -- there is no NaN branch ------------------------------------
e = raises(["", "", ""], n_hyp=1)
check("three empties in a row raise UnparseableJudgeAnswerError", e is not None)
check("... the message says it was no verdict, and how many samples were tried",
      "no verdict" in str(e) and str(JUDGE_VERDICT_ATTEMPTS) in str(e))
check("... and does NOT claim the constraint is inert (it is enforced on the judge host)",
      "inert" not in str(e))
e = raises([None, None, None], n_hyp=1)
check("three Nones likewise raise -- there is no NaN path", e is not None)
check("there is no float('nan') appended for a missing judge verdict anywhere in evaluate()",
      "scores.append(float('nan'))" not in open(os.path.join(REPO, "components", "evaluator.py")).read())

# ---- 3. the retry never masks an out-of-rubric verdict ------------------------------------------
e = raises(["3"], n_hyp=1)
check("a NON-empty out-of-rubric verdict raises on the FIRST call -- no retry for a protocol break",
      e is not None and "3" in str(e))
e = raises(["", "3"], n_hyp=1)
check("an out-of-rubric verdict on a RETRY is still refused", e is not None and "'3'" in str(e))

# ---- 4. mid-list: an empty on hypothesis #2 costs one extra call and nothing else -------------
m, n, _ = run(["2", "", "1", "0", "0", "0"], n_hyp=5)
check("acc@1 is the top hypothesis's verdict, untouched", m["acc@1"] == 1.0)
check("the re-sampled '1' lands on hypothesis #2 and the rest shift correctly: acc@5 == 1.0",
      m["acc@5"] == 1.0)
check("six calls for five hypotheses: exactly one retry", n == 6)
check("acc@1 and acc@5 are both present -- no NaN can enter from the judge path",
      not math.isnan(m["acc@1"]) and not math.isnan(m["acc@5"]))
e = raises(["2", None, None, None], n_hyp=5)
check("a judge that cannot answer hypothesis #2 aborts the pair instead of NaN-ing it", e is not None)

# ---- 5. the ordinary path is unchanged --------------------------------------------------------
m = metrics_for(["1", "2", "0", "0", "0"])
check("with no failures acc@1 is scores[0]/2", m["acc@1"] == 0.5)
check("with no failures acc@5 is max/2", m["acc@5"] == 1.0)
check("n_candidates counts the hypotheses offered, not the ones rated", m["n_candidates"] == 5)

# ---- 6. no hypotheses at all ------------------------------------------------------------------
m = metrics_for([])
check("a method that returned nothing gives NaN metrics",
      math.isnan(m["acc@1"]) and math.isnan(m["acc@5"]))

# ---- 7. the helper's contract, directly --------------------------------------------------------
nan = float("nan")
check("_max_over_rated ignores NaN", E._max_over_rated([2.0, nan, 1.0]) == 2.0)
check("_max_over_rated of an all-NaN slice is NaN, silently",
      math.isnan(E._max_over_rated([nan, nan])))
check("_max_over_rated of an empty slice is NaN", math.isnan(E._max_over_rated([])))
check("np.max would NOT ignore NaN -- why the helper exists",
      __import__("numpy").isnan(__import__("numpy").max([2.0, nan, 1.0])))

# ---- 8. a verdict outside the rubric is REFUSED, not averaged ----------------------------------
# "3" / "10" / "-1" parse as integers; scored, "10" would give acc@1 = 10/2 = 5.0, outside the metric's [0, 1] range.

check("the admissible verdicts live in ONE place, shared with from_choices",
      JUDGE_CHOICES == ("0", "1", "2"))
_src = open(os.path.join(REPO, "components", "evaluator.py")).read()
check("...and the get_llm_output call uses that constant rather than a second literal",
      "from_choices=JUDGE_CHOICES" in _src and 'from_choices=("0", "1", "2")' not in _src)

for _bad in ("3", "10", "-1", "2.0", " 5 ", "02"):
    try:
        metrics_for([_bad])
        check(f"an out-of-range verdict {_bad!r} is refused", False)
    except UnparseableJudgeAnswerError as _e:
        check(f"an out-of-range verdict {_bad!r} is refused", _bad.strip() in str(_e))
try:
    metrics_for(["10"])
except UnparseableJudgeAnswerError as _e:
    check("the refusal message names the admissible set", str(JUDGE_CHOICES) in str(_e))

# the in-range values still work, including the boundaries
for _ok, _exp in (("0", 0.0), ("1", 0.5), ("2", 1.0)):
    check(f"an in-range verdict {_ok!r} still scores {_exp}", metrics_for([_ok])["acc@1"] == _exp)
check("whitespace around a valid verdict is tolerated", metrics_for([" 2 "])["acc@1"] == 1.0)
check("acc@1 never exceeds 1.0 -- the range the metric claims",
      all(metrics_for([v])["acc@1"] <= 1.0 for v in ("0", "1", "2")))


print(f"\nOK  {len(PASSED)} checks passed")
for n in PASSED:
    print(f"  - {n}")
