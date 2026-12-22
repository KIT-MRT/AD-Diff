"""The image- and caption-based single-stage arms in the null and multi difference modes.

Run: python tests/test_single_stage_modes.py   (CPU only, no server, no data)

What must hold:
  * the six mode prompts are their single-mode prompts with exactly the mode sentences replaced (every other character
    identical, every register of VLM_USER_PROMPT_RESPONSE), and the three single-mode prompts they derive from have their
    pinned content;
  * the grammars: null = exactly NO DIFFERENCE or exactly 5 bullets; multi = 2 to 25 bullets; the single-mode forms;
  * the proposers return [] for exactly NO DIFFERENCE, refuse it mixed with a list, and refuse no_difference_answer outside
    null mode;
  * the two arms declare [single, null, multi] with their proposer_modes; their context-ablation variants are single-mode only;
  * main.propose applies proposer_modes in null / multi mode and nothing in single mode; a malformed block is refused;
  * the real classes send the mode prompt, grammar and budget (the model calls faked) and parse the answers.
"""
import hashlib
import json
import os
import re
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)
TMP = tempfile.mkdtemp(prefix="single_stage_modes_")
os.environ.pop("AD_DIFF_CACHE_ROOT", None)
os.environ.pop("AD_DIFF_CACHE_BACKEND", None)
os.environ["AD_DIFF_CACHE_DELTA"] = os.path.join(TMP, "delta")

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from components import difference_modes as DM  # noqa: E402
from components import prompts as P  # noqa: E402
from serve.utils_vlm import structured_output_regex  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


def raises(fn, exc=Exception, text=None):
    try:
        fn()
    except exc as e:
        return text is None or text in str(e)
    return False


# ---- 1. the prompts: the mode sentences, nothing else ----------------------------------------------------------------------
ND = "NO DIFFERENCE"
ZS_ASK = ("Come up with 5 distinct concepts that are more likely to be true for Group A compared to Group B. Sort the concepts in "
          "order of importance, with the most distinctive differences listed first.")
ZS_FMT = 'Please write a list of captions (separated by bullet points "*"). Answer with the list only, no introduction.'
NULL_ASK = ZS_ASK + (" Group A and Group B may also not differ at all, both drawn from the same distribution: if no concept "
                              "is more likely to be true for Group A than for Group B, do not make one up, and answer with exactly "
                              "NO DIFFERENCE instead of a list.")
NULL_FMT = 'Otherwise, please write a list of captions (separated by bullet points "*"). Answer with the list or NO DIFFERENCE only, no introduction.'
MULTI_ASK = ("Group A and Group B differ in more than one way. Come up with one concept for each distinct difference: concepts "
                      "that are more likely to be true for Group A compared to Group B, each describing a different difference. Never "
                      "write two concepts for the same difference (no rewording, synonym, subset or superset of a concept already "
                      "listed). Write as many concepts as there are distinct differences, at most 25, and stop when no further "
                      "difference remains. Sort the concepts by confidence, with the differences you are most certain of listed first.")
R_ASK = "List properties that hold more often for the images in Group A compared to Group B."
R_FMT = 'Answer with a list (separated by bullet points "*"). Answer with the list only, no introduction.'
R_NULL_ASK = "List properties that hold more often for the images in Group A compared to Group B, or answer NO DIFFERENCE if there is none."
R_NULL_FMT = 'Answer with a list (separated by bullet points "*") or with NO DIFFERENCE only, no introduction.'
R_MULTI_ASK = ("List the distinct differences: for each one, a property that holds more often for the images in Group A compared to "
               "Group B, each difference only once, as many as there are (at most 25), the most certain first.")
C_ASK = "List properties that hold more often for the images (not captions) in group A compared to group B."
C_NULL_ASK = "List properties that hold more often for the images (not captions) in group A compared to group B, or answer NO DIFFERENCE if there is none."
C_MULTI_ASK = ("List the distinct differences: for each one, a property that holds more often for the images (not captions) in group A "
               "compared to group B, each difference only once, as many as there are (at most 25), the most certain first.")


def only_these(mode_text, base_text, pairs):
    """mode_text holds each new sentence once, and undoing exactly those replacements gives base_text back."""
    t = mode_text
    for old, new in reversed(pairs):
        if t.count(new) != 1:
            return False
        t = t.replace(new, old)
    return t == base_text


CASES = [
    ("VLM_SYSTEM_PROMPT_ZEROSHOT_NULL", "VLM_SYSTEM_PROMPT_ZEROSHOT", [(ZS_ASK, NULL_ASK), (ZS_FMT, NULL_FMT)]),
    ("VLM_SYSTEM_PROMPT_ZEROSHOT_MULTI", "VLM_SYSTEM_PROMPT_ZEROSHOT", [(ZS_ASK, MULTI_ASK)]),
    ("VLM_USER_PROMPT_RESPONSE_NULL", "VLM_USER_PROMPT_RESPONSE", [(R_ASK, R_NULL_ASK), (R_FMT, R_NULL_FMT)]),
    ("VLM_USER_PROMPT_RESPONSE_MULTI", "VLM_USER_PROMPT_RESPONSE", [(R_ASK, R_MULTI_ASK)]),
    ("CLIP_FRIENDLY_ZEROSHOT_NULL", "CLIP_FRIENDLY_ZEROSHOT", [(ZS_ASK + " " + ZS_FMT, NULL_ASK + " " + NULL_FMT),
                                                                (C_ASK, C_NULL_ASK), (R_FMT, R_NULL_FMT)]),
    ("CLIP_FRIENDLY_ZEROSHOT_MULTI", "CLIP_FRIENDLY_ZEROSHOT", [(ZS_ASK, MULTI_ASK), (C_ASK, C_MULTI_ASK)]),
]
for name, base, pairs in CASES:
    m, b = getattr(P, name), getattr(P, base)
    if isinstance(b, dict):
        ok = set(m) == set(b) and all(only_these(m[k], b[k], pairs) for k in b)
    else:
        ok = only_these(m, b, pairs)
    check(f"{name} = {base} with exactly the mode sentences replaced" + (" (every register)" if isinstance(b, dict) else ""), ok)
BASES = ("VLM_SYSTEM_PROMPT_ZEROSHOT", "VLM_USER_PROMPT_RESPONSE", "CLIP_FRIENDLY_ZEROSHOT")
_digest = hashlib.sha256(json.dumps({k: getattr(P, k) for k in BASES}, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
check(f"the single-mode prompts {BASES} (runtime values, every register) have the paper's content (sha256 {_digest[:12]}...)",
      _digest == "b77be1ce6545ee672d832599fe82ea0b55211b4312de38e311068364eeafa418")
check("the no-difference answer is NO DIFFERENCE", P.NO_DIFFERENCE_ANSWER == ND)

# ---- 2. grammars --------------------------------------------------------------------------------------------------------
gn = structured_output_regex({"bullets": 5, "alternative": ND})
gm = structured_output_regex({"bullets": 25, "min_bullets": 2})
L = lambda k: "\n".join(f"* concept {i}" for i in range(k))
check("null grammar: exactly NO DIFFERENCE, or exactly 5 bullets; nothing mixed, no other count",
      re.fullmatch(gn, ND) and re.fullmatch(gn, L(5)) and not re.fullmatch(gn, L(4)) and not re.fullmatch(gn, L(6))
      and not re.fullmatch(gn, ND + "\n" + L(5)) and not re.fullmatch(gn, L(5) + "\n" + ND))
check("null grammar: no preamble around NO DIFFERENCE", not re.fullmatch(gn, "There is NO DIFFERENCE") and not re.fullmatch(gn, ND + "."))
check("multi grammar: 2 to 25 bullets", re.fullmatch(gm, L(2)) and re.fullmatch(gm, L(25)) and not re.fullmatch(gm, L(1))
      and not re.fullmatch(gm, L(26)) and not re.fullmatch(gm, ND))
check("the single-mode forms (exactly 5; 1..5)", structured_output_regex({"bullets": 5}) == r'(\* [^\n*"“”]{1,200}' + "\n){4}" + r'\* [^\n*"“”]{1,200}'
      and structured_output_regex({"bullets": 5, "min_bullets": 1}) == r'\* [^\n*"“”]{1,200}(' + "\n" + r'\* [^\n*"“”]{1,200}){0,4}')
check("an alternative that is not capital words is refused", raises(lambda: structured_output_regex({"bullets": 5, "alternative": "no (diff)"}), ValueError))

# ---- 3. the sentinel helpers --------------------------------------------------------------------------------------------
from components import proposer as PR  # noqa: E402

check("is_no_difference_answer: exact (whitespace around it allowed) -> True; a list -> False; no sentinel -> False",
      PR.is_no_difference_answer(" NO DIFFERENCE\n", ND) and not PR.is_no_difference_answer(L(5), ND) and not PR.is_no_difference_answer(ND, None))
check("is_no_difference_answer refuses the sentence mixed with a list", raises(lambda: PR.is_no_difference_answer("* a\nNO DIFFERENCE", ND), ValueError, "mixes"))
SENT5 = "\n".join(["* NO DIFFERENCE"] * 5)        # the sentinel as each of the 5 bullets (the 5-bullet grammar allows it)
check("a list whose every bullet is exactly NO DIFFERENCE is the no-difference answer; a list mixing it with a concept "
      "is still refused", PR.is_no_difference_answer(SENT5, ND) and PR.is_no_difference_answer("* NO DIFFERENCE", ND)
      and raises(lambda: PR.is_no_difference_answer("* NO DIFFERENCE\n* red cars", ND), ValueError, "mixes")
      and raises(lambda: PR.is_no_difference_answer("* NO DIFFERENCE in color", ND), ValueError, "mixes")
      and not PR.is_no_difference_answer("* No difference", ND))
check("null_mode_sentinel: only in null mode", PR.null_mode_sentinel({"no_difference_answer": ND, "downstream": {"difference_mode": "null"}}) == ND
      and raises(lambda: PR.null_mode_sentinel({"no_difference_answer": ND, "downstream": {}}), ValueError, "null-mode key")
      and raises(lambda: PR.null_mode_sentinel({"no_difference_answer": ND, "downstream": {"difference_mode": "multi"}}), ValueError)
      and PR.null_mode_sentinel({"downstream": {"difference_mode": "null"}}) is None)

# ---- 4. the arms ----------------------------------------------------------------------------------------------------------
IMG, CAP = "configs/arms/single_stage_image_based.yaml", "configs/arms/single_stage_caption_based.yaml"
img, cap = yaml.safe_load(open(IMG)), yaml.safe_load(open(CAP))
check("the image arm: [single, null, multi] and its proposer_modes",
      img["difference_modes"] == ["single", "null", "multi"] and img["proposer_modes"] == {
          "null": {"system_prompt": "VLM_SYSTEM_PROMPT_ZEROSHOT_NULL", "prompt3": "VLM_USER_PROMPT_RESPONSE_NULL",
                   "structured_output": {"bullets": 5, "alternative": ND}, "no_difference_answer": ND},
          "multi": {"system_prompt": "VLM_SYSTEM_PROMPT_ZEROSHOT_MULTI", "prompt3": "VLM_USER_PROMPT_RESPONSE_MULTI",
                    "structured_output": {"bullets": 25, "min_bullets": 2}, "max_tokens": 1536, "truncated_list_keep_first": 25}})
check("the caption arm: [single, null, multi] and its proposer_modes",
      cap["difference_modes"] == ["single", "null", "multi"] and cap["proposer_modes"] == {
          "null": {"prompt": "CLIP_FRIENDLY_ZEROSHOT_NULL", "structured_output": {"bullets": 5, "alternative": ND}, "no_difference_answer": ND},
          "multi": {"prompt": "CLIP_FRIENDLY_ZEROSHOT_MULTI", "structured_output": {"bullets": 25, "min_bullets": 2}, "max_tokens": 1536}})
twins = [f"context_ablation/{f}" for f in os.listdir("configs/arms/context_ablation") if f.startswith("single_stage_")]
check(f"the {len(twins)} single-stage context-ablation arms are single-mode only (no difference_modes / proposer_modes)",
      len(twins) == 6 and all(not {"difference_modes", "proposer_modes"} & set(yaml.safe_load(open(f"configs/arms/{f}"))) for f in twins))

# ---- 5. main.propose applies the block; validation ----------------------------------------------------------------------------
import main as M  # noqa: E402

SEEN = {}


class FakeVLM(PR.VLMMultipleImageProposer):
    def __init__(self, args, rng):
        SEEN["args"] = args

    def propose(self, d1, d2):
        return [], [{}], []


orig = M._resolve_proposer_class
M._resolve_proposer_class = lambda name: FakeVLM
data = {"group1": "P + Q", "group2": "B", "group1_dirs": ["p", "q"], "group1_parts": ["P", "Q"], "max_full_dataset_samples": None}
items = ([{"path": "/i/1.jpg", "group_name": "P + Q"}], [{"path": "/i/2.jpg", "group_name": "B"}])
try:
    def prop(mode, dat=data, arm=img):
        args = dict(arm, proposer=dict(arm["proposer"], rng=np.random.default_rng(0)), hostnames={}, wandb=False, context_mode="centered",
                    data=dat, cfg_path="/x/p.yaml", difference_mode=mode)
        M.propose(args, *items)
        return SEEN["args"]
    a = prop("multi")
    check("main.propose, multi mode: the arm's multi keys replace the proposer block's",
          a["system_prompt"] == "VLM_SYSTEM_PROMPT_ZEROSHOT_MULTI" and a["prompt3"] == "VLM_USER_PROMPT_RESPONSE_MULTI"
          and a["structured_output"] == {"bullets": 25, "min_bullets": 2} and a["max_tokens"] == 1536 and a["truncated_list_keep_first"] == 25
          and a["prompt1"] == "VLM_USER_PROMPT_GROUP_1" and "proposer_modes" not in a)
    a = prop("null", dat={"group1": "A", "group2": "A", "group1_dir": "a", "null_difference": True, "null_construction": "split_target",
                         "max_full_dataset_samples": None})
    check("main.propose, null mode: the null keys, incl. no_difference_answer",
          a["system_prompt"] == "VLM_SYSTEM_PROMPT_ZEROSHOT_NULL" and a["no_difference_answer"] == ND and a["max_tokens"] == 512
          and a["structured_output"] == {"bullets": 5, "alternative": ND} and a["truncated_list_keep_first"] == 5)
    a = prop("single", dat={"group1": "A", "group2": "B", "group1_dir": "a", "max_full_dataset_samples": None})
    check("main.propose, single mode: the arm's proposer block unchanged (no mode key changed or added)",
          all(a[k] == v for k, v in img["proposer"].items()) and "no_difference_answer" not in a and "difference_mode" not in a["downstream"])
finally:
    M._resolve_proposer_class = orig
base = {"data": {"group1": "A", "group2": "B", "group1_dir": "a"}}
check("proposer_modes refused: a mode the arm does not declare, an unknown mode, an empty entry, a method / model change",
      raises(lambda: DM.resolve_difference_mode(dict(base, proposer_modes={"null": {"prompt": "X"}})), DM.DifferenceModeError, "does not declare")
      and raises(lambda: DM.proposer_mode_overrides({"difference_modes": ["single", "null"], "proposer_modes": {"maybe": {"a": 1}}}, "null"), DM.DifferenceModeError)
      and raises(lambda: DM.proposer_mode_overrides({"difference_modes": ["single", "null"], "proposer_modes": {"null": {}}}, "null"), DM.DifferenceModeError)
      and raises(lambda: DM.proposer_mode_overrides({"difference_modes": ["single", "null"], "proposer_modes": {"null": {"model": "m"}}}, "null"),
                 DM.DifferenceModeError, "not which"))
check("a YAML-null mode (an unquoted `difference_mode: null`) is refused, not read as 'no mode'",
      raises(lambda: DM.resolve_difference_mode(yaml.safe_load("difference_mode: null\ndata: {group1: A, group2: B, group1_dir: a}")),
             DM.DifferenceModeError, "YAML null")
      and DM.resolve_difference_mode(dict(yaml.safe_load('difference_mode: "null"\ndifference_modes: [single, "null"]'),
                                          data={"group1": "A", "group2": "A", "group1_dir": "a", "null_difference": True,
                                                "null_construction": "split_target"})) == "null")
from sweeps import sweep_enum as E  # noqa: E402
_sp = os.path.join(TMP, "nullspec.yaml")
open(_sp, "w").write("kind: ad_datasets\nrun_name: x\nbench_root: /x\nbase_config: configs/base.yaml\nroot_seed: 20261118\ndifference_mode: null\n")
check("... and so is one in a sweep spec", raises(lambda: E.SweepSpec.load(_sp), ValueError, "YAML null"))
check("resolve accepts both arms in every mode they declare",
      DM.resolve_difference_mode(dict(img, data=base["data"])) == "single"
      and DM.resolve_difference_mode(dict(cap, data=data, difference_mode="multi")) == "multi")

# ---- 6. the real classes, model calls faked ---------------------------------------------------------------------------------
SENT = {}
ANSWER = {"text": ND}


def fake_vlm(images, prompt, model, host, **kw):
    SENT.update(kw, images=images, prompt=prompt)
    return ANSWER["text"]


def fake_llm(prompt, model, **kw):
    SENT.update(kw, prompt=prompt)
    return ANSWER["text"], None


PR.get_vlm_output, PR.get_llm_output = fake_vlm, fake_llm


def build(cls, arm, mode):
    args = dict(arm["proposer"], **DM.proposer_mode_overrides(arm, mode), context_mode="centered", context_mode_is_benchmark_patch=True,
                run_meta={}, captioner=arm["captioner"], downstream=({"difference_mode": mode} if mode != "single" else {}))
    return cls(args, np.random.default_rng(0))


s1, s2 = [{"path": f"/i/a{i}.jpg"} for i in range(3)], [{"path": f"/i/b{i}.jpg"} for i in range(3)]
v = build(PR.VLMMultipleImageProposer, img, "null")
hyps, logs = v.get_hypotheses(s1, s2)
check("image arm, null mode: NO DIFFERENCE -> [], logged; the request carries the null prompts and grammar",
      hyps == [] and logs["no_difference_answer"] is True and SENT["system_prompt"] == P.VLM_SYSTEM_PROMPT_ZEROSHOT_NULL
      and SENT["prompt3"] == P.VLM_USER_PROMPT_RESPONSE_NULL["centered_patch"] and SENT["structured_output"] == {"bullets": 5, "alternative": ND})
ANSWER["text"] = L(5)
hyps, logs = v.get_hypotheses(s1, s2)
check("image arm, null mode: a 5-bullet list -> 5 hypotheses", hyps == [f"concept {i}" for i in range(5)] and logs["no_difference_answer"] is False)
ANSWER["text"] = "* a\nNO DIFFERENCE"
check("image arm, null mode: a mixed answer is refused", raises(lambda: v.get_hypotheses(s1, s2), ValueError, "mixes"))
ANSWER["text"] = SENT5
hyps, logs = v.get_hypotheses(s1, s2)
check("image arm, null mode: five NO DIFFERENCE bullets -> [], logged as the no-difference answer",
      hyps == [] and logs["no_difference_answer"] is True)
ANSWER["text"] = L(3)
v = build(PR.VLMMultipleImageProposer, img, "multi")
hyps, logs = v.get_hypotheses(s1, s2)
check("image arm, multi mode: the multi prompts, 2-25 grammar and budget; 3 bullets -> 3 hypotheses, no null log key",
      hyps == ["concept 0", "concept 1", "concept 2"] and SENT["system_prompt"] == P.VLM_SYSTEM_PROMPT_ZEROSHOT_MULTI
      and SENT["structured_output"] == {"bullets": 25, "min_bullets": 2} and SENT["max_tokens"] == 1536 and "no_difference_answer" not in logs)
v = build(PR.VLMMultipleImageProposer, img, "single")
v.get_hypotheses(s1, s2)
check("image arm, single mode: the single-mode request (ZEROSHOT prompts, exactly 5 bullets, 512)",
      SENT["system_prompt"] == P.VLM_SYSTEM_PROMPT_ZEROSHOT and SENT["structured_output"] == {"bullets": 5} and SENT["max_tokens"] == 512)
check("a no_difference_answer outside null mode is refused at construction",
      raises(lambda: PR.VLMMultipleImageProposer(dict(img["proposer"], no_difference_answer=ND, context_mode="centered", run_meta={}, downstream={}),
                                                 np.random.default_rng(0)), ValueError, "null-mode key"))
PR.LLMProposer.captioning = lambda self, ds: [d.update(caption=f"cap {d['path']}") for d in ds]
ANSWER["text"] = ND
c = build(PR.LLMProposer, cap, "null")
hyps, logs = c.get_hypotheses([dict(x) for x in s1], [dict(x) for x in s2])
check("caption arm, null mode: NO DIFFERENCE -> []; the prompt is CLIP_FRIENDLY_ZEROSHOT_NULL with the captions, the null grammar",
      hyps == [] and logs["no_difference_answer"] is True and SENT["prompt"].startswith(P.CLIP_FRIENDLY_ZEROSHOT_NULL.split("{text}")[0])
      and "Group A: cap /i/a0.jpg" in SENT["prompt"] and SENT["structured_output"] == {"bullets": 5, "alternative": ND})
ANSWER["text"] = L(4)
c = build(PR.LLMProposer, cap, "multi")
hyps, logs = c.get_hypotheses([dict(x) for x in s1], [dict(x) for x in s2])
check("caption arm, multi mode: CLIP_FRIENDLY_ZEROSHOT_MULTI, 2-25 grammar, budget 1536; 4 bullets -> 4 hypotheses",
      len(hyps) == 4 and SENT["prompt"].startswith(P.CLIP_FRIENDLY_ZEROSHOT_MULTI.split("{text}")[0])
      and SENT["structured_output"] == {"bullets": 25, "min_bullets": 2} and SENT["max_tokens"] == 1536)
print(f"{len(PASSED)} checks passed")
