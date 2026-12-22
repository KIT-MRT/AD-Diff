"""`proposer.presence_penalty`: an arm's override of the hypothesis call's presence penalty (the two-stage image- and
caption-based arms of the main table set 0.0; the captioner keeps the model's default).

Run: python tests/test_presence_penalty_override.py   (no GPU, no server: the model calls are fakes, the cache is off)
What must hold:
  * without the key every request (VLM and LLM, greedy and sampled) is unchanged -- the payload is the cache key;
  * with it the hypothesis call sends that penalty in place of Qwen3.8's 1.5, greedy and sampled, image and caption proposer;
  * the captioner never sees it: the caption requests keep 1.5, so arms with and without the override share their captions;
  * a bad value (a bool, a string, outside [-2, 2]) fails at construction; main refuses the key on a proposer that would ignore it;
  * the main-table arms set 0.0, their long-prompt context-ablation counterparts do not set it, and both resolve to the same
    classes with the same captioner block.
"""
import os
import sys

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)
import serve.utils_vlm as UV  # noqa: E402
import serve.utils_llm as UL  # noqa: E402
import components.proposer as P  # noqa: E402
import main as M  # noqa: E402
from numpy import random as npr  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


def raises(fn, needle):
    try:
        fn()
    except ValueError as e:
        return needle in str(e) or print("  message:", e)
    return False


M38, MVL = "Qwen/Qwen3.8-27B", "Qwen/Qwen3-VL-30B-A3B-Instruct"

# ---- the VLM path -------------------------------------------------------------------------------------------------------------
g = UV.vlm_extra_args(M38, greedy=True, max_tokens=512, structured_output={"bullets": 10})
check("no override: the greedy Qwen3.8 proposer call keeps the entry's 1.5, and presence_penalty=None is the same dict",
      g["presence_penalty"] == 1.5 and UV.vlm_extra_args(M38, greedy=True, max_tokens=512, structured_output={"bullets": 10},
                                                         presence_penalty=None) == g)
g0 = UV.vlm_extra_args(M38, greedy=True, max_tokens=512, structured_output={"bullets": 10}, presence_penalty=0.0)
check("override 0: only presence_penalty changes (to 0.0) on the greedy call",
      g0["presence_penalty"] == 0.0 and {k: v for k, v in g0.items() if k != "presence_penalty"} == {k: v for k, v in g.items() if k != "presence_penalty"})
s0, s = UV.vlm_extra_args(M38, presence_penalty=0), UV.vlm_extra_args(M38)
check("override 0 on a sampled call too, as a float", s0["presence_penalty"] == 0.0 and isinstance(s0["presence_penalty"], float)
      and {k: v for k, v in s0.items() if k != "presence_penalty"} == {k: v for k, v in s.items() if k != "presence_penalty"})
check("Qwen3-VL without the key: still no presence_penalty", "presence_penalty" not in UV.vlm_extra_args(MVL, greedy=True))
k, k0 = (UV.vlm_request_key(["/x/a.jpg"], "p", M38, greedy=True, max_tokens=512, **kw) for kw in ({}, {"presence_penalty": 0.0}))
check("the key is the payload: no override -> 1.5 in the key and == the key with presence_penalty=None; override -> 0.0, another key",
      '"presence_penalty": 1.5' in k and k == UV.vlm_request_key(["/x/a.jpg"], "p", M38, greedy=True, max_tokens=512, presence_penalty=None)
      and '"presence_penalty": 0.0' in k0 and k0 != k)
for bad in (True, "0", 2.5, -3):
    check(f"a bad penalty {bad!r} is refused", raises(lambda: UV.presence_penalty_override(bad), "proposer.presence_penalty must be"))


# ---- the LLM path (fake client, cache off) ------------------------------------------------------------------------------------
class _Completions:
    def __init__(self):
        self.calls = []

    def create(self, **kw):
        self.calls.append(kw)
        msg = type("Msg", (), {"content": "* a\n* b", "reasoning_content": ""})()
        return type("C", (), {"choices": [type("Ch", (), {"message": msg, "finish_reason": "stop"})()]})()


class _Client:
    def __init__(self):
        self.chat = type("Chat", (), {})()
        self.chat.completions = _Completions()


CLIENT = _Client()
CALLS = CLIENT.chat.completions.calls
UL.get_openai_client = lambda key, base_url: CLIENT
UL.get_server_version = lambda host, port: "0.28.0"
UL.USE_CACHE = False


def llm_payload(**kw):
    CALLS.clear()
    UL.get_llm_output("p", M38, "localhost", use_cache=False, **kw)
    return CALLS[-1]


ls, ls0 = llm_payload(max_tokens=512), llm_payload(max_tokens=512, presence_penalty=0.0)
check("LLM sampled (the caption proposer): 1.5 without the key, 0.0 with it, nothing else changes",
      ls["presence_penalty"] == 1.5 and ls0["presence_penalty"] == 0.0
      and {k: v for k, v in ls0.items() if k != "presence_penalty"} == {k: v for k, v in ls.items() if k != "presence_penalty"})
lg, lg0 = llm_payload(greedy=True), llm_payload(greedy=True, presence_penalty=0.0)
check("LLM greedy: 1.5 without the key, 0.0 with it", lg["presence_penalty"] == 1.5 and lg0["presence_penalty"] == 0.0)
check("LLM: presence_penalty=None is the payload without the argument", llm_payload(max_tokens=512, presence_penalty=None) == ls)
check("LLM: a bad penalty is refused", raises(lambda: llm_payload(presence_penalty=9), "proposer.presence_penalty must be"))


# ---- the arms ------------------------------------------------------------------------------------------------------------------
def flat(d, pfx=""):
    out = {}
    for key, v in (d or {}).items():
        out.update(flat(v, f"{pfx}{key}.") if isinstance(v, dict) else {f"{pfx}{key}": v})
    return out


# the main-table arm (override 0.0) -> its long-prompt context-ablation counterpart (no override)
ARMS = {"two_stage_image_based": "context_ablation/two_stage_image_based_long_prompt",
        "two_stage_caption_based": "context_ablation/two_stage_caption_based_long_prompt"}
cfg = {}
for stem, other in ARMS.items():
    a, p = (yaml.safe_load(open(f"configs/arms/{x}.yaml")) for x in (stem, other))
    cfg[stem], cfg[other] = a, p
    fa, fp = flat(a), flat(p)
    check(f"{stem}: proposer.presence_penalty 0.0; {other}: no override",
          fa["proposer.presence_penalty"] == 0.0 and "proposer.presence_penalty" not in fp)
    check(f"{stem}: resolves to the same classes as {other}", M.resolve_components(a) == M.resolve_components(p))
    check(f"{stem}: the captioner block is {other}'s, with no penalty key",
          a["captioner"] == p["captioner"] and "presence_penalty" not in a["captioner"])

# ---- the proposers send it on their hypothesis call, and only there --------------------------------------------------------------
items = [{"path": "/nonexistent/x.jpg"}]
vlm_calls, cap_args = [], []
P.get_vlm_output = lambda *a, **kw: vlm_calls.append(kw) or "* a\n* b"


def args_of(stem):
    c = cfg[stem]
    return {**c["proposer"], "captioner": c["captioner"], "context_mode": "no_context", "context_mode_is_benchmark_patch": False}


for stem, want in (("two_stage_image_based", 0.0), ("context_ablation/two_stage_image_based_long_prompt", None)):
    P.VLMMultipleImageProposer(args_of(stem), npr.default_rng(0)).get_hypotheses(items, items)
    check(f"image proposer {stem}: the hypothesis call gets presence_penalty={want}", vlm_calls[-1].get("presence_penalty", None) == want
          and (want is not None or "presence_penalty" not in vlm_calls[-1]))


def fake_caption_dataset(dataset, captioner_args, *a, **kw):
    cap_args.append(captioner_args)
    for it in dataset:
        it["caption"] = "a car"


P.caption_dataset = fake_caption_dataset
P.get_llm_output = UL.get_llm_output
for stem, want in (("two_stage_caption_based", 0.0), ("context_ablation/two_stage_caption_based_long_prompt", 1.5)):
    CALLS.clear()
    P.LLMProposer({**args_of(stem), "proposer_llm_hostname": "localhost"}, npr.default_rng(0)).get_hypotheses([dict(i) for i in items], [dict(i) for i in items])
    check(f"caption proposer {stem}: the list call sends presence_penalty {want}", CALLS[-1]["presence_penalty"] == want)
check("the captioner gets the captioner block, without the proposer's penalty", all("presence_penalty" not in c for c in cap_args)
      and cap_args[0] == cfg["two_stage_caption_based"]["captioner"])
plan = P.caption_plan(cfg["two_stage_caption_based"]["captioner"], "no_context", False)
rk = UV.vlm_request_key(**P.caption_request({"path": "/x/a.jpg"}, plan))
plan_p = P.caption_plan(cfg["context_ablation/two_stage_caption_based_long_prompt"]["captioner"], "no_context", False)
check("the caption requests keep 1.5 and are the same keys with and without the override (shared captions)",
      '"presence_penalty": 1.5' in rk and rk == UV.vlm_request_key(**P.caption_request({"path": "/x/a.jpg"}, plan_p)))
check("a bad proposer.presence_penalty fails at construction",
      raises(lambda: P.VLMMultipleImageProposer({**args_of("two_stage_image_based"), "presence_penalty": "0"}, npr.default_rng(0)),
             "proposer.presence_penalty must be"))
check("main refuses the key on a proposer that would ignore it (VLMProposer, NullProposer)",
      raises(lambda: M.check_presence_penalty({"method": "VLMProposer", "presence_penalty": 0.0}, P.VLMProposer), "implemented by")
      and raises(lambda: M.check_presence_penalty({"method": "NullProposer", "presence_penalty": 0.0}, P.NullProposer), "implemented by"))
M.check_presence_penalty({"presence_penalty": 0.0}, P.VLMMultipleImageProposer)
M.check_presence_penalty({"presence_penalty": 0.0}, P.LLMProposer)
M.check_presence_penalty({"method": "VLMProposer"}, P.VLMProposer)
check("...and accepts it on the two proposers that read it (and a missing key anywhere)", True)

print(f"{len(PASSED)} checks passed")
