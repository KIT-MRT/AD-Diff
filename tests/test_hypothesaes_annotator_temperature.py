"""The caption tier's fidelity annotator decodes greedily -- `proposer.annotation_temperature`, default 0.0 (the paper's),
`null` = send no temperature (the server's default sampling, as upstream's released code does); and the answer budgets
`annotation_max_tokens` / `max_interpretation_tokens`.
Run: python tests/test_hypothesaes_annotator_temperature.py   (CPU only, no server, no model download)
"""
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import hypothesaes.adiff_proposer as AP  # noqa: E402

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


BASE = {"model": "fake/vlm", "captioner": {"model": "fake/vlm", "prompt": "CAPTIONING_PROMPT"}, "context_mode": "no_context",
        "num_hypotheses": 10, "n_candidate_interpretations": 3, "n_scoring_examples": 200}


def make(**over):
    return AP.HypotheSAEsProposer({**BASE, **over}, np.random.default_rng(0))


CALLS = []
# Every Responses request of the adapter also carries the thinking toggle as extra_body; this test is about the
# temperature, so the toggle is recorded separately and checked once below.
TOGGLES = []


class FakeInterpreter:
    def score_interpretations(self, texts, activations, interpretations, config, show_progress, **annotation_kwargs):
        TOGGLES.append(annotation_kwargs.pop("extra_body", None))
        CALLS.append({"n_examples": config.n_examples, **annotation_kwargs})
        return {n: {c: {"f1": 1.0 if c.endswith("best") else 0.0, "precision": 1.0, "recall": 1.0, "correlation": 0.0} for c in cs}
                for n, cs in interpretations.items()}


interps = {3: ["c-a", "c-best", "c-b"]}
check("the default is the paper's temperature 0", make().annotation_temperature == 0.0)
check("null sends the server default", make(annotation_temperature=None).annotation_temperature is None)
check("a float is kept", make(annotation_temperature=0.3).annotation_temperature == 0.3)
check("negative / non-numeric / boolean values are refused",
      raises(lambda: make(annotation_temperature=-1), "annotation_temperature") and raises(lambda: make(annotation_temperature="0"), "annotation_temperature")
      and raises(lambda: make(annotation_temperature=True), "annotation_temperature"))
CALLS.clear()
best = make()._pick_best_interpretations(FakeInterpreter(), ["t"] * 4, np.zeros((4, 4)), interps)
check("the scorer is called with temperature 0.0 and the paper's 200 examples, and the best-F1 candidate wins",
      CALLS == [{"n_examples": 200, "temperature": 0.0}] and best == {3: "c-best"})
CALLS.clear()
make(annotation_temperature=None)._pick_best_interpretations(FakeInterpreter(), ["t"] * 4, np.zeros((4, 4)), interps)
check("null: no temperature field at all", CALLS == [{"n_examples": 200}])
CALLS.clear()
make(annotation_temperature=0.7)._pick_best_interpretations(FakeInterpreter(), ["t"] * 4, np.zeros((4, 4)), interps)
check("an explicit float travels as given", CALLS == [{"n_examples": 200, "temperature": 0.7}])
check("each scored request also carried the thinking toggle", TOGGLES and all(t == {"chat_template_kwargs": {"enable_thinking": False}} for t in TOGGLES))
# ---- answer budgets --------------------------------------------------------------------------------------------------------------
check("without annotation_max_tokens no budget field goes out (upstream's 2048)", all("max_output_tokens" not in c for c in CALLS))
CALLS.clear()
make(annotation_max_tokens=128)._pick_best_interpretations(FakeInterpreter(), ["t"] * 4, np.zeros((4, 4)), interps)
check("annotation_max_tokens 128 travels as max_output_tokens beside temperature 0", CALLS == [{"n_examples": 200, "temperature": 0.0, "max_output_tokens": 128}])
check("max_interpretation_tokens 256 reaches the interpreter config; unset = None (upstream's 2048)",
      make(max_interpretation_tokens=256)._build_interpret_config(1).llm.max_output_tokens == 256 and make()._build_interpret_config(1).llm.max_output_tokens is None)
check("both keys are validated", raises(lambda: make(annotation_max_tokens=0), "annotation_max_tokens") and raises(lambda: make(max_interpretation_tokens="256"), "max_interpretation_tokens"))
CALLS.clear()
make(n_scoring_examples=0)._pick_best_interpretations(FakeInterpreter(), ["t"] * 4, np.zeros((4, 4)), interps)
check("n_scoring_examples 0 still skips the scorer entirely", CALLS == [])
CALLS.clear()
make()._pick_best_interpretations(FakeInterpreter(), ["t"] * 4, np.zeros((4, 4)), {3: ["only"]})
check("a single candidate still skips the scorer (nothing to choose between)", CALLS == [])
doc = open(os.path.join(REPO, "external", "HypotheSAEs", "ADDIFF.md")).read()
check("the fork's ADDIFF.md documents annotation_temperature", "`annotation_temperature` | 0.0 |" in doc)
print(f"\nOK {len(PASSED)} checks passed")
