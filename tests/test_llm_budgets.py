"""The caption proposer's list and the two hypothesis rewrites get per-MODEL completion budgets (Qwen3.8: 512 / 256; no
budget for other models), through the max_tokens argument of get_llm_output.
Run: python tests/test_llm_budgets.py   (no server; the LLM call is faked at components.proposer's seam)
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import components.proposer as P  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


M38, MVL = "Qwen/Qwen3.8-27B", "Qwen/Qwen3-VL-30B-A3B-Instruct"
CALLS = []


def fake_llm(prompt, model, vllm_hostname=None, **kw):
    CALLS.append({"model": model, **kw})
    return ("* a red roof\n* wet asphalt", "")


P.get_llm_output = fake_llm
check("the tables: Qwen3.8 list 512 / rewrites 256, nothing for Qwen3-VL",
      P.list_max_tokens_for(M38) == 512 and P.rewrite_max_tokens_for(M38) == 256 and P.list_max_tokens_for(MVL) is None and P.rewrite_max_tokens_for(MVL) is None)
# ---- the two rewrites ---------------------------------------------------------------------------------------------------------
CALLS.clear(); P.normalize_hypothesis_register(["a red roof"], M38, "h")
check("register normalisation on Qwen3.8 sends max_tokens 256, greedy", CALLS[-1]["max_tokens"] == 256 and CALLS[-1]["greedy"] is True)
CALLS.clear(); P.normalize_hypothesis_register(["a red roof"], MVL, "h")
check("...on Qwen3-VL no budget field", "max_tokens" not in CALLS[-1])
CALLS.clear(); P.normalize_hypothesis_register(["a red roof"], MVL, "h", max_tokens=64)
check("...an explicit budget wins on any model", CALLS[-1]["max_tokens"] == 64)
CALLS.clear(); P.invert_hypothesis_direction(["a red roof"], M38, "h")
check("inversion on Qwen3.8 sends max_tokens 256", CALLS[-1]["max_tokens"] == 256 and CALLS[-1]["greedy"] is True)
CALLS.clear(); P.invert_hypothesis_direction(["a red roof"], MVL, "h")
check("...on Qwen3-VL none", "max_tokens" not in CALLS[-1])
# ---- the caption proposer's list ----------------------------------------------------------------------------------------------
def stub(model, **extra):
    s = P.LLMProposer.__new__(P.LLMProposer)
    s.args = {"model": model, "greedy": False, **extra}
    s.llm_hostname, s.prompt = "h", "{text}"
    s.claude, s.no_difference = None, None
    s.captioning = lambda ds: None
    return s


A = [{"path": "/a.jpg", "caption": "a red roof"}]; B = [{"path": "/b.jpg", "caption": "wet asphalt"}]
CALLS.clear(); hyps, logs = stub(M38).get_hypotheses(A, B)
check("the caption proposer's list on Qwen3.8 sends max_tokens 512 (as the image proposer's list), sampled as before",
      CALLS[-1]["max_tokens"] == 512 and CALLS[-1]["greedy"] is False and hyps == ["a red roof", "wet asphalt"] and "Group A: a red roof" in logs["prompt"])
CALLS.clear(); stub(MVL).get_hypotheses(A, B)
check("...on Qwen3-VL no budget field", "max_tokens" not in CALLS[-1])
CALLS.clear(); stub(M38, max_tokens=100).get_hypotheses(A, B)
check("...an arm's explicit proposer.max_tokens wins", CALLS[-1]["max_tokens"] == 100)
src = open(os.path.join(REPO, "serve", "utils_llm.py")).read()
check("get_llm_output has the max_tokens argument and applies it to the payload", "max_tokens: int | None = None" in src and 'extra_args["max_tokens"] = int(max_tokens)' in src)
print(f"\n{len(PASSED)} checks passed.")
