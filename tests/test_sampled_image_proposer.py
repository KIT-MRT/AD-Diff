"""The image-based proposer's decoding request: greedy (the paper's arms) or sampled (`proposer.greedy: false`), with the
arm's presence penalty (VLMMultipleImageProposer -> serve.utils_vlm.get_vlm_output).

Run: python tests/test_sampled_image_proposer.py   (CPU only, no server: get_vlm_output is a stub that records the
proposer's call, whose arguments then build the real request key)

What must hold:
  * two_stage_image_based sends Qwen3.8's greedy non-thinking request (temperature 0, top_p 0.1, top_k 1) with the arm's
    budget (512), the 10-bullet grammar and presence penalty 0.0; the long-prompt context-ablation arm the same with the
    model's presence penalty 1.5;
  * with proposer.greedy false the same arm sends the sampled request (temperature 0.7, top_p 0.8, top_k 20), presence 0.0;
  * the greedy and the sampled request are different cache populations with byte-identical messages;
  * both arms resolve to the same classes.
"""
import json
import os
import sys

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)
import serve.utils_vlm as UV  # noqa: E402
import components.proposer as P  # noqa: E402
import main as M  # noqa: E402
from numpy import random as npr  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


MAIN, LONG = "two_stage_image_based", "context_ablation/two_stage_image_based_long_prompt"
cfg = {s: yaml.safe_load(open(f"configs/arms/{s}.yaml")) for s in (MAIN, LONG)}
check("both arms resolve to the same classes", M.resolve_components(cfg[MAIN]) == M.resolve_components(cfg[LONG]))

calls = []
P.get_vlm_output = lambda *a, **kw: calls.append((a, kw)) or "* a\n* b"
items = [{"path": "/x/a.jpg"}, {"path": "/x/b.jpg"}]
keys, payloads = {}, {}
VARIANTS = {MAIN: cfg[MAIN]["proposer"], LONG: cfg[LONG]["proposer"], "sampled": {**cfg[MAIN]["proposer"], "greedy": False}}
for name, prop in VARIANTS.items():
    args = {**prop, "captioner": cfg[MAIN]["captioner"], "context_mode": "no_context", "context_mode_is_benchmark_patch": False}
    P.VLMMultipleImageProposer(args, npr.default_rng(0)).get_hypotheses(items, items)
    a, kw = calls[-1]
    keys[name] = UV.vlm_request_key(a[0], a[1], a[2], **{k: v for k, v in kw.items()})
    payloads[name] = json.loads(keys[name])

grammar = {"regex": UV.structured_output_regex({"bullets": 10})}


def request(greedy, pp):
    t, top_p, top_k = (0.0, 0.1, 1) if greedy else (0.7, 0.8, 20)
    return {"model": "Qwen/Qwen3.8-27B", "max_tokens": 512, "temperature": t, "top_p": top_p, "presence_penalty": pp,
            "extra_body": {"top_k": top_k, "chat_template_kwargs": {"enable_thinking": False}, "structured_outputs": grammar}}


def without_messages(p):
    return {k: v for k, v in p.items() if k != "messages"}


check("two_stage_image_based: Qwen3.8's greedy non-thinking request (0 / 0.1 / 1), budget 512, the 10-bullet grammar, "
      "presence 0.0", without_messages(payloads[MAIN]) == request(True, 0.0))
check("the long-prompt arm: the same greedy request with the model's presence penalty 1.5",
      without_messages(payloads[LONG]) == request(True, 1.5))
check("proposer.greedy false: Qwen3.8's sampled non-thinking request (0.7 / 0.8 / 20), presence 0.0",
      without_messages(payloads["sampled"]) == request(False, 0.0))
check("the three requests are three cache populations", len(set(keys.values())) == 3)
check("...the greedy and the sampled request of one arm with byte-identical messages (prompts, images)",
      payloads[MAIN]["messages"] == payloads["sampled"]["messages"] != payloads[LONG]["messages"])
print(f"{len(PASSED)} checks passed")
