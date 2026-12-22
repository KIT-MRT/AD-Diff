"""evaluator.judge_label: the name of a judge's verdicts.

Run: python tests/test_judge_label.py   (CPU only, no server: the judge is a stub)

Explicit `evaluator.judge_label`, else derived from model + think (+ greedy); validated for use in wandb metric keys and
sweep tags; stamped into the metrics (`judge_label`) and into every evaluated row.
"""
import os
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.pop("AD_DIFF_CACHE_ROOT", None)
os.environ.pop("AD_DIFF_CACHE_BACKEND", None)
os.environ["AD_DIFF_CACHE_DELTA"] = tempfile.mkdtemp(prefix="judge_label_cache_")   # a throwaway LMDB, not the repo's cache/

import components.evaluator as E  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


def raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False


# ---- derivation and validation -------------------------------------------------------------------------------
check("the paper's judge derives gpt-oss-120b-think", E.judge_label_for({"model": "openai/gpt-oss-120b", "think": True, "greedy": False}) == "gpt-oss-120b-think")
check("non-thinking greedy derives ...-nothink-greedy", E.judge_label_for({"model": "Qwen/Qwen3-VL-30B-A3B-Instruct", "think": False, "greedy": True}) == "Qwen3-VL-30B-A3B-Instruct-nothink-greedy")
check("an explicit label wins", E.judge_label_for({"model": "openai/gpt-oss-120b", "think": True, "judge_label": "judge-v2.rubric3"}) == "judge-v2.rubric3")
for bad in ("", "a/b", "with space", "-leading", 3, "x:y"):
    check(f"label {bad!r} is refused", raises(lambda: E.judge_label_for({"model": "m", "judge_label": bad})))

# ---- the judge stamps it into metrics and rows ------------------------------------------------------------------
REAL = E.get_llm_output


def fake(prompt, model, **kw):
    return ("2", "")


E.get_llm_output = fake
ARGS = {"model": "openai/gpt-oss-120b", "think": True, "greedy": False, "n_hypotheses": 2, "max_workers": 1,
        "eval_llm_hostname": "nowhere"}
j = E.LLMEvaluator(dict(ARGS))
m, rows = j.evaluate(["red cars", "blue cars"], "red cars", "blue cars")
check("metrics carry judge_label (default label)", m["judge_label"] == "gpt-oss-120b-think" and m["acc@1"] == 1.0)
check("every evaluated row carries judge_label", len(rows) == 2 and all(r["judge_label"] == "gpt-oss-120b-think" for r in rows))
j2 = E.LLMEvaluator(dict(ARGS, judge_label="judge-v2"))
m2, rows2 = j2.evaluate([], "a", "b")
check("explicit label, also on the no-candidates path", m2["judge_label"] == "judge-v2" and rows2 == [])
check("an invalid label fails at construction, before any request", raises(lambda: E.LLMEvaluator(dict(ARGS, judge_label="no/slash"))))
E.get_llm_output = REAL

print(f"\nAll {len(PASSED)} checks passed.")
