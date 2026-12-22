"""The HypotheSAEs text tier puts `chat_template_kwargs.enable_thinking=false` on every Responses request (interpretation
and fidelity annotation) and, on a model that thinks by default, probes once per process that the server honours it --
failing fast otherwise (`proposer.llm_enable_thinking`).
Run: python tests/test_hypothesaes_thinking_toggle.py   (CPU only, no server, no model download)
"""
import os
import sys
import types

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import hypothesaes.adiff_proposer as AP  # noqa: E402
import hypothesaes.llm_api as LLM  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


def raises(fn, needle=None):
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        return needle is None or needle in str(e)
    return False


TOGGLE = {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
BASE = {"model": "Qwen/Qwen3.8-27B", "captioner": {"model": "Qwen/Qwen3.8-27B", "prompt": "CAPTIONING_PROMPT"}, "context_mode": "no_context",
        "num_hypotheses": 10, "n_candidate_interpretations": 3, "n_scoring_examples": 200}


def make(**over):
    return AP.HypotheSAEsProposer({**BASE, **over}, np.random.default_rng(0))


# ---- 1. the toggle on both request kinds ------------------------------------------------------------------------------------
p = make()
check("default: enable_thinking=false travels in the interpretation config's llm_kwargs", p._build_interpret_config(1).llm.llm_kwargs == TOGGLE)
CALLS = []


class FakeInterpreter:
    def score_interpretations(self, texts, activations, interpretations, config, show_progress, **kw):
        CALLS.append(dict(kw))
        return {n: {c: {"f1": 1.0, "precision": 1.0, "recall": 1.0, "correlation": 0.0} for c in cs} for n, cs in interpretations.items()}


p._pick_best_interpretations(FakeInterpreter(), ["t"] * 4, np.zeros((4, 4)), {3: ["a", "b"]})
check("default: the annotation request carries the toggle AND the annotator's temperature 0", CALLS[-1] == {"temperature": 0.0, **TOGGLE})
pn = make(llm_enable_thinking=None)
CALLS.clear(); pn._pick_best_interpretations(FakeInterpreter(), ["t"] * 4, np.zeros((4, 4)), {3: ["a", "b"]})
check("null: no toggle anywhere", pn._build_interpret_config(1).llm.llm_kwargs == {} and CALLS[-1] == {"temperature": 0.0})
check("true asks for thinking explicitly", make(llm_enable_thinking=True)._build_interpret_config(1).llm.llm_kwargs["extra_body"]["chat_template_kwargs"]["enable_thinking"] is True)
check("other values are refused", raises(lambda: make(llm_enable_thinking="no"), "llm_enable_thinking"))

# ---- 2. the probe ------------------------------------------------------------------------------------------------------------
REQ = []


def fake_client(text="OK", reasoning=0, with_usage=True):
    def create(**kw):
        REQ.append(kw)
        usage = types.SimpleNamespace(output_tokens_details=types.SimpleNamespace(reasoning_tokens=reasoning)) if with_usage else None
        return types.SimpleNamespace(output_text=text, usage=usage)
    return types.SimpleNamespace(responses=types.SimpleNamespace(create=create))


AP.HypotheSAEsProposer._THINKING_PROBED.clear()
LLM.get_client = lambda: fake_client("OK", 0)
r = make()._check_thinking_toggle()
check("Qwen3.8 + toggle off: one 16-token probe WITH the toggle; zero reasoning tokens and visible text pass",
      r == {"text": "OK", "reasoning_tokens": 0} and len(REQ) == 1 and REQ[0]["max_output_tokens"] == 16 and REQ[0]["extra_body"] == TOGGLE["extra_body"]
      and REQ[0]["model"] == "Qwen/Qwen3.8-27B")
REQ.clear()
check("...and only once per process and (model, endpoint)", make()._check_thinking_toggle() is None and REQ == [])
AP.HypotheSAEsProposer._THINKING_PROBED.clear()
LLM.get_client = lambda: fake_client("OK", 7)
check("reasoning tokens reported -> the server ignored the toggle -> fail fast", raises(lambda: make()._check_thinking_toggle(), "ignored chat_template_kwargs.enable_thinking"))
LLM.get_client = lambda: fake_client("", None, with_usage=False)
check("no usage details and no visible text (the budget went to thinking) -> fail fast", raises(lambda: make()._check_thinking_toggle(), "ignored"))
LLM.get_client = lambda: fake_client("OK", None, with_usage=False)
check("no usage details but visible text -> accepted (a server that does not report reasoning tokens)",
      make()._check_thinking_toggle() == {"text": "OK", "reasoning_tokens": None})
REQ.clear(); AP.HypotheSAEsProposer._THINKING_PROBED.clear()
LLM.get_client = lambda: fake_client("OK", 99)
check("Qwen3-VL-Instruct is not probed (nothing to turn off)", make(model="Qwen/Qwen3-VL-30B-A3B-Instruct")._check_thinking_toggle() is None and REQ == [])
check("llm_enable_thinking null / true: no probe", make(llm_enable_thinking=None)._check_thinking_toggle() is None
      and make(llm_enable_thinking=True)._check_thinking_toggle() is None and REQ == [])
src = open(os.path.join(REPO, "external", "HypotheSAEs", "hypothesaes", "adiff_proposer.py")).read()
check("propose() probes right before the first interpretation call of the text tier",
      src.index("self._check_thinking_toggle()") < src.index("interpretations = interpreter.interpret_neurons(")
      and src.count("self._check_thinking_toggle()") == 1)
doc = open(os.path.join(REPO, "external", "HypotheSAEs", "ADDIFF.md")).read()
check("the fork's ADDIFF.md documents llm_enable_thinking", "llm_enable_thinking" in doc)
print(f"\nOK {len(PASSED)} checks passed")
