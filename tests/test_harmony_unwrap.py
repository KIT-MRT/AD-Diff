"""CPU-only tests for serve/utils_llm.py's leaked-harmony guard and its from_choices cache refusal.

Run: python tests/test_harmony_unwrap.py   (plain asserts, no server, no network)

gpt-oss speaks the harmony format and vLLM normally parses it, but occasionally hands back the whole envelope as
`message.content`, e.g. '<|start|>assistant<|channel|>final 0<|return|>' (seen with gpt-oss-120b as the judge, with
from_choices). Because the cache is first-write-wins under a deterministic key, one such response, cached once, would be
replayed for that request forever.

Three behaviours are pinned: unwrap what can be unwrapped, never cache what cannot, and treat an already-poisoned entry as
a miss so it heals on contact.
"""
import os
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

_SCRATCH = tempfile.mkdtemp(prefix="adiff-harmony-test-")
os.environ["AD_DIFF_CACHE_ROOT"] = _SCRATCH
os.makedirs(os.path.join(_SCRATCH, "base"), exist_ok=True)

import serve.utils_llm as U  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


# ---- the shapes observed in practice -----------------------------------------------------------
# Both samples lack a <|message|> token -- a bare space between `final` and the digit -- which is why
# that token is optional in the pattern.
OBSERVED = "<|start|>assistant<|channel|>final 0<|return|>"
OBSERVED_1 = "<|start|>assistant<|channel|>final 1<|return|>"
check("unwraps the observed leak", U.unwrap_leaked_harmony(OBSERVED) == "0")
check("unwraps the other observed leak", U.unwrap_leaked_harmony(OBSERVED_1) == "1")
check("the observed leak is recognised as markup", U._looks_like_harmony_markup(OBSERVED))

# ---- other harmony shapes ----------------------------------------------------------------------
check("unwraps the canonical form with <|message|>",
      U.unwrap_leaked_harmony("<|start|>assistant<|channel|>final<|message|>2<|return|>") == "2")
check("unwraps a multi-word final channel",
      U.unwrap_leaked_harmony("<|start|>assistant<|channel|>final<|message|>a red van<|return|>")
      == "a red van")
check("drops the analysis channel and keeps final",
      U.unwrap_leaked_harmony(
          "<|start|>assistant<|channel|>analysis<|message|>let me think about it<|end|>"
          "<|start|>assistant<|channel|>final<|message|>1<|return|>") == "1")
check("handles a missing trailing token",
      U.unwrap_leaked_harmony("<|start|>assistant<|channel|>final<|message|>1") == "1")

# ---- it must not touch ordinary responses ------------------------------------------------------
for ordinary in ["0", "2", "a red van", "* orange cones\n* traffic cones", "", None,
                 "Response: 1", "x <| y |> z"]:
    check(f"leaves {ordinary!r} untouched", U.unwrap_leaked_harmony(ordinary) == ordinary)
check("ordinary text is not flagged as markup", not U._looks_like_harmony_markup("a red van"))
check("empty content is not flagged as markup", not U._looks_like_harmony_markup(""))
check("None content is not flagged as markup", not U._looks_like_harmony_markup(None))
check("angle-bracket prose is not flagged -- the matcher requires the exact <|lower_case|> shape",
      not U._looks_like_harmony_markup("x <| y |> z"))

# ---- unwrappable-to-nothing stays unwrapped, so the caller's own validation sees the truth ------
for unsettled in ["<|start|>assistant<|channel|>final<|message|><|return|>",           # empty final
                  "<|start|>assistant<|channel|>analysis<|message|>thinking<|end|>"]:  # no final
    check(f"leaves {unsettled[:40]!r}... unchanged when nothing usable can be extracted",
          U.unwrap_leaked_harmony(unsettled) == unsettled)
    check("and it is still recognised as markup, so it will not be cached",
          U._looks_like_harmony_markup(unsettled))

# ---- the read path deletes a poisoned entry and reports a miss ----------------------------------
import json  # noqa: E402

KEY = "test-key-for-poisoned-entry"
POISON = json.dumps({"content": OBSERVED, "reasoning": "", "vllm_version": "0.25.1",
                     "server_fingerprint": "fp"})
GOOD = json.dumps({"content": "0", "reasoning": "", "vllm_version": "0.25.1",
                   "server_fingerprint": "fp"})

U.save_to_cache(KEY, POISON, U.llm_cache)
check("poisoned entry is in the cache to begin with", U.get_from_cache(KEY, U.llm_cache) is not None)
check("a poisoned entry reads as a MISS", U._get_cached_llm_output(KEY, "0.25.1", "fp") is None)
check("a poisoned entry is deleted, so a re-query can repopulate it",
      U.get_from_cache(KEY, U.llm_cache) is None)
U.save_to_cache(KEY, GOOD, U.llm_cache)
check("the healed entry reads back normally", U._get_cached_llm_output(KEY, "0.25.1", "fp") == ("0", ""))

# ---- from_choices: refuse to CACHE an answer outside the choice set, but still RETURN it --------
# Same first-write-wins hazard as the harmony leak, different trigger: a constrained call whose answer
# is free prose because the server did not honour the constraint (not every vLLM version binds
# guided_choice).
#
# The split matters: only CACHING is refused. The response is returned unchanged so the caller's own
# validation still fires -- LLMEvaluator raises UnparseableJudgeAnswerError exactly as designed, and
# no unparseable answer is ever silently scored. Without the refusal that raise would recur forever
# off a cached entry; with it, a rerun re-queries.
check("an exact choice is accepted", U._answer_in_choices("0", ("0", "1", "2")))
check("surrounding whitespace is tolerated -- not the failure being guarded",
      U._answer_in_choices(" 1 ", ("0", "1", "2")))
check("free prose containing a choice is REFUSED (this is the poisoning case)",
      not U._answer_in_choices("The prediction partially matches, so 1", ("0", "1", "2")))
check("a Yes/No choice set works the same", U._answer_in_choices("Yes", ("Yes", "No")))
check("matching is case-SENSITIVE: from_choices is an exact-match contract, and accepting 'yes' "
      "would cache an answer the caller's parser may still reject",
      not U._answer_in_choices("yes", ("Yes", "No")))
check("an unconstrained call is unaffected -- every ordinary response still caches",
      U._answer_in_choices("a red van", None) and U._answer_in_choices("anything at all", ()))
check("a None response to a constrained call is refused", not U._answer_in_choices(None, ("0",)))

print(f"\nAll {len(PASSED)} checks passed.")
