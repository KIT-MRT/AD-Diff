"""The SHORT prompt variant of the two-stage image- and caption-based proposers and the arms that use it.

Run: python tests/test_short_prompt_variant.py   (CPU only, no server)

What must hold:
  * each short prompt is its long parent with exactly these edits: "Keep each concept short: 1-3 words." once, right before
    the LAST "Answer with the list only, no introduction.", and the 4-5-word example captions (and the 5-word CORRECTED one)
    replaced by 1-3-word ones -- reversing those edits gives the parent byte for byte, in every register;
  * every example caption and CORRECTED output in a short prompt is 1-3 words;
  * two_stage_image_based / two_stage_caption_based are their long-prompt context-ablation arms with only the prompt keys
    and presence penalty 0.0 changed (and the difference-mode blocks added), resolve to the same classes, and render the
    sentence for the web-scraped register (full_image) and the enlarged-crop register (centered_patch).
"""
import os
import re
import sys

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)
import components.prompts as P  # noqa: E402
from serve.utils_general import get_context_prompt  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


S, LIST_ONLY = P.SHORT_CONCEPTS_SENTENCE, "Answer with the list only, no introduction."
check("the length sentence", S == "Keep each concept short: 1-3 words.")


def unshort(text):
    text = text.replace(S + " ", "", 1)
    for old, new in P._SHORT_EXAMPLES:
        text = text.replace(new, old)
    return text


def sentence_placed(text):
    return text.count(S) == 1 and text.index(S) + len(S) + 1 == text.rfind(LIST_ONLY)


check("VLM_SYSTEM_PROMPT_SHORT = the parent with the example edits only (no length sentence: it is in the final ask)",
      S not in P.VLM_SYSTEM_PROMPT_SHORT and unshort(P.VLM_SYSTEM_PROMPT_SHORT) == P.VLM_SYSTEM_PROMPT
      and P.VLM_SYSTEM_PROMPT_SHORT != P.VLM_SYSTEM_PROMPT)
check("VLM_USER_PROMPT_RESPONSE_SHORT: every register of the parent, each = parent + the sentence before the final ask",
      sorted(P.VLM_USER_PROMPT_RESPONSE_SHORT) == sorted(P.VLM_USER_PROMPT_RESPONSE)
      and all(sentence_placed(v) and v.replace(S + " ", "", 1) == P.VLM_USER_PROMPT_RESPONSE[k]
              for k, v in P.VLM_USER_PROMPT_RESPONSE_SHORT.items()))
check("CLIP_FRIENDLY_SHORT = parent + the example edits + the sentence before the LAST 'Answer with the list only'",
      sentence_placed(P.CLIP_FRIENDLY_SHORT) and unshort(P.CLIP_FRIENDLY_SHORT) == P.CLIP_FRIENDLY
      and P.CLIP_FRIENDLY_SHORT.count(LIST_ONLY) == P.CLIP_FRIENDLY.count(LIST_ONLY) == 2
      and P.CLIP_FRIENDLY_SHORT.index(LIST_ONLY) < P.CLIP_FRIENDLY_SHORT.index(S))   # the first ask stays as it was


def examples(text):
    return re.findall(r'^\s*\* "([^"]+)"\s*$', text, flags=re.M) + re.findall(r'CORRECTED: "([^"]+)"', text)


for name in ("VLM_SYSTEM_PROMPT_SHORT", "CLIP_FRIENDLY_SHORT"):
    ex = examples(getattr(P, name))
    check(f"{name}: all {len(ex)} example captions and corrections are 1-3 words",
          len(ex) == 13 and all(1 <= len(e.split()) <= 3 for e in ex))
check("the parents carry their longer examples", any(len(e.split()) > 3 for e in examples(P.VLM_SYSTEM_PROMPT)))

def flat(d, pfx=""):
    out = {}
    for k, v in (d or {}).items():
        out.update(flat(v, f"{pfx}{k}.") if isinstance(v, dict) else {f"{pfx}{k}": v})
    return out


import main as M  # noqa: E402
MODE_KEYS = {"difference_modes", "ranker_modes.multi.multi_redundancy"}   # the short arms are the main-table arms
ARMS = {"two_stage_image_based": ("context_ablation/two_stage_image_based_long_prompt",
                                  {"proposer.prompt3": "VLM_USER_PROMPT_RESPONSE_SHORT", "proposer.system_prompt": "VLM_SYSTEM_PROMPT_SHORT"}),
        "two_stage_caption_based": ("context_ablation/two_stage_caption_based_long_prompt", {"proposer.prompt": "CLIP_FRIENDLY_SHORT"})}
for stem, (parent, changed) in ARMS.items():
    a, p = (yaml.safe_load(open(f"configs/arms/{x}.yaml")) for x in (stem, parent))
    fa, fp = flat(a), flat(p)
    diff = {k for k in set(fa) | set(fp) if fa.get(k) != fp.get(k)}
    check(f"{stem}: {parent} with only {sorted(changed)} and presence penalty 0.0 changed (plus the mode blocks)",
          diff == set(changed) | {"proposer.presence_penalty"} | MODE_KEYS and all(fa[k] == v for k, v in changed.items())
          and fa["proposer.presence_penalty"] == 0.0 and "proposer.presence_penalty" not in fp)
    check(f"{stem}: resolves to its parent's classes", M.resolve_components(a) == M.resolve_components(p))
    for key in [k for k in changed]:
        name = fa[key]
        web = get_context_prompt(name, "no_context", False)
        c_tree = get_context_prompt(name, "centered", True)
        has = (lambda t: S in t) if name != "VLM_SYSTEM_PROMPT_SHORT" else (lambda t: '"dog and horse"' in t)
        check(f"{stem}: {key} = {name} renders for web (full_image) and the enlarged-crop register (centered_patch)",
              has(web) and has(c_tree))

print(f"{len(PASSED)} checks passed")
