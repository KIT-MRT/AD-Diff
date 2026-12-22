"""The requests the Qwen3.8 proposers send (serve/utils_vlm.py, serve/llm_sampling_params.py): sampling parameters,
greedy and thinking calls, structured outputs and what of it lands in the VLM cache key.

Run: python tests/test_qwen38_requests.py   (CPU only; no server: only the payload and key builders are called)

What must hold:
  * the "qwen3.8" sampling entry is the model card's (non-thinking 0.7 / 0.8 / 20 / presence 1.5, thinking
    1.0 / 0.95 / 20 / 0.0); the VLM seam knows the Qwen3.8, Qwen3-VL and Qwen3.5 families, and not gpt-oss;
  * a greedy Qwen3.8 call is argmax (temperature 0, top_p 0.1, top_k 1) with the caller's budget and the card's presence
    penalty, which an arm's proposer.presence_penalty replaces; a thinking call turns thinking on; Qwen3-VL sends
    its server defaults and no penalty;
  * the model name, max_image_edge and the structured-output regex are part of the cache key;
  * structured_output {bullets: N} admits exactly N "* " lines without preamble, blank line, epilogue, double quotes or
    over-long items; min_bullets allows K..N lines, `alternative` the one sentence instead of the list; bad specs are refused;
  * the text-LLM dispatch matches "qwen3.8" before the generic "qwen3" entry.
"""
import atexit
import json
import os
import re
import shutil
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)
# every cache the imports open is a throwaway LMDB delta (no base, no Valkey), removed at exit
for _k in ("AD_DIFF_CACHE_ROOT", "AD_DIFF_CACHE_BACKEND", "AD_DIFF_CACHE_BASE", "AD_DIFF_CACHE_VALKEY_STATE"):
    os.environ.pop(_k, None)
_CACHE_TMP = tempfile.mkdtemp(prefix="qwen38-requests-cache-")
os.environ["AD_DIFF_CACHE_DELTA"] = _CACHE_TMP
atexit.register(shutil.rmtree, _CACHE_TMP, ignore_errors=True)

from serve import utils_vlm as uv  # noqa: E402
from serve.llm_sampling_params import llm_sampling_params  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


M38, MVL = "Qwen/Qwen3.8-27B", "Qwen/Qwen3-VL-30B-A3B-Instruct"

# ---- sampling parameters and dispatch ---------------------------------------------------------------------------------
e = llm_sampling_params["qwen3.8"]
check("entry: the model card's non-thinking (0.7 / 0.8 / 20 / presence 1.5) and thinking (1.0 / 0.95 / 20 / 0.0) parameters",
      tuple(e["non_thinking"][k] for k in ("temperature", "top_p", "top_k", "presence_penalty")) == (0.7, 0.8, 20, 1.5)
      and tuple(e["thinking"][k] for k in ("temperature", "top_p", "top_k", "presence_penalty")) == (1.0, 0.95, 20, 0.0))
check("dispatch: the VLM seam knows Qwen3.8, Qwen3-VL and Qwen3.5, not gpt-oss",
      uv.vlm_model_supported(M38) and uv.vlm_model_supported(MVL) and uv.vlm_model_supported("Qwen/Qwen3.5-122B")
      and not uv.vlm_model_supported("openai/gpt-oss-120b"))
a = uv.vlm_extra_args(M38)
check("sampled non-thinking call: the card's parameters, presence_penalty 1.5, thinking off, the entry's budget",
      a == {"max_tokens": 4096, "temperature": 0.7, "top_p": 0.8,
            "extra_body": {"top_k": 20, "chat_template_kwargs": {"enable_thinking": False}}, "presence_penalty": 1.5})
g = uv.vlm_extra_args(M38, greedy=True, max_tokens=512)
check("greedy call: argmax (temperature 0, top_p 0.1, top_k 1), the caller's budget, and the card's presence penalty 1.5",
      g == {"max_tokens": 512, "temperature": 0.0, "top_p": 0.1, "presence_penalty": 1.5,
            "extra_body": {"top_k": 1, "chat_template_kwargs": {"enable_thinking": False}}})
g0 = uv.vlm_extra_args(M38, greedy=True, max_tokens=512, presence_penalty=0.0)
check("an arm's presence_penalty 0.0 replaces the card's 1.5 and changes nothing else",
      g0 == dict(g, presence_penalty=0.0))
check("the penalty is in the greedy Qwen3.8 cache key",
      '"presence_penalty": 1.5' in uv.vlm_cache_key(["/data/a.jpg"], "p", M38, greedy=True, max_tokens=512))
t = uv.vlm_extra_args(M38, thinking=True)
check("thinking call: enable_thinking true, the card's thinking parameters, presence 0.0, the thinking budget",
      t["extra_body"]["chat_template_kwargs"]["enable_thinking"] is True and t["temperature"] == 1.0 and t["presence_penalty"] == 0.0
      and t["max_tokens"] == 32768)
check("Qwen3-VL: the server's default parameters and no penalty",
      uv.vlm_extra_args(MVL, greedy=True, max_tokens=2048)
      == {"max_tokens": 2048, "temperature": 0.0, "top_p": 0.1, "extra_body": {"chat_template_kwargs": {"enable_thinking": False}, "top_k": 1}}
      and "presence_penalty" not in uv.vlm_extra_args(MVL))
k38 = uv.vlm_cache_key(["/data/a.jpg"], "p", M38, greedy=True, max_tokens=2048)
kvl = uv.vlm_cache_key(["/data/a.jpg"], "p", MVL, greedy=True, max_tokens=2048)
check("cache key: the model name is in the payload, so each model has its own entries", k38 != kvl and json.loads(k38)["model"] == M38)
check("cache key: max_image_edge is part of it; without one the key carries none",
      "#max_image_edge=1120" in uv.vlm_cache_key(["/data/a.jpg"], "p", M38, greedy=True, max_tokens=512, max_image_edge=1120)
      and "#max_image_edge" not in uv.vlm_cache_key(["/data/a.jpg"], "p", M38, greedy=True, max_tokens=512))
src_llm = open(os.path.join(REPO, "serve", "utils_llm.py")).read()
check("text-LLM dispatch: 'qwen3.8' is matched before the generic 'qwen3' entry",
      src_llm.index('elif "qwen3.8" in model.lower()') < src_llm.index('elif "qwen3" in model.lower()'))

# ---- structured outputs -----------------------------------------------------------------------------------------------
rx10, rx5 = uv.structured_output_regex({"bullets": 10}), uv.structured_output_regex({"bullets": 5})
good10 = "\n".join(f"* concept {i}" for i in range(10))
good5 = "\n".join(f"* a dog next to a horse {i}" for i in range(5))
check("regex: exactly N lines of '* ' + text; 10 and 5 full-match a clean list; None is no constraint",
      re.fullmatch(rx10, good10) and re.fullmatch(rx5, good5) and uv.structured_output_regex(None) is None)
PRE = "Based on the visual content of the two groups of images, here are the major differences between Group A and Group B:\n"
check("regex: rejects a preamble, a blank line, an epilogue, 9 or 11 items, a one-line ' / * ' runaway and a mid-line '*'",
      not re.fullmatch(rx10, PRE + good10) and not re.fullmatch(rx10, good10.replace("* concept 4", "* concept 4\n", 1))
      and not re.fullmatch(rx10, good10 + "\nThese differences highlight the two settings.")
      and not re.fullmatch(rx10, "\n".join(good10.splitlines()[:9])) and not re.fullmatch(rx10, good10 + "\n* concept 10")
      and not re.fullmatch(rx10, "* a / * b / * c") and not re.fullmatch(rx5, good5.replace("* a dog", "* **a dog", 1)))
check("regex: no double quote inside an item, ASCII or curly; apostrophes, commas, parentheses, dashes and non-ASCII letters pass",
      not re.fullmatch(rx5, good5.replace("* a dog", '* "a dog', 1).replace("horse 0", 'horse 0"', 1))
      and not re.fullmatch(rx5, good5.replace("* a dog", "* \u201ca dog", 1))
      and not re.fullmatch(rx5, good5.replace("horse 0", "horse 0\u201d", 1)) and not re.fullmatch(rx5, good5.replace("a dog", 'a "dog"', 1))
      and re.fullmatch(rx5, good5.replace("a dog", "a pedestrian's dog, (small) -- na\u00efve, 3.5 m", 1)))
check("regex: an item is at most max_chars characters (200 by default); {'regex': ...} is used verbatim",
      not re.fullmatch(rx5, "\n".join("* " + "x" * 201 for _ in range(5))) and re.fullmatch(rx5, "\n".join("* " + "x" * 200 for _ in range(5)))
      and uv.structured_output_regex({"bullets": 1}) == r'\* [^\n*"“”]{1,200}' and uv.structured_output_regex({"regex": "abc"}) == "abc")
rx_multi = uv.structured_output_regex({"bullets": 25, "min_bullets": 2})
check("regex: min_bullets 2 of 25 admits 2..25 lines, not 1 or 26",
      re.fullmatch(rx_multi, "* a\n* b") and re.fullmatch(rx_multi, "\n".join(["* x"] * 25))
      and not re.fullmatch(rx_multi, "* a") and not re.fullmatch(rx_multi, "\n".join(["* x"] * 26)))
rx_null = uv.structured_output_regex({"bullets": 5, "alternative": "NO DIFFERENCE"})
check("regex: `alternative` admits exactly that sentence instead of the list",
      re.fullmatch(rx_null, "NO DIFFERENCE") and re.fullmatch(rx_null, good5) and not re.fullmatch(rx_null, "NO DIFFERENCE.")
      and not re.fullmatch(rx_null, "NO DIFFERENCE\n" + good5))
for bad in ({"bullets": 0}, {"foo": 1}, {"regex": "a", "bullets": 2}, "bullets:10", {"bullets": 3, "min_bullets": 4},
            {"bullets": 5, "alternative": "no difference"}):
    try:
        uv.structured_output_regex(bad)
        check(f"regex: refuses {bad!r}", False)
    except (ValueError, TypeError):
        check(f"regex: refuses {bad!r}", True)
g10 = uv.vlm_extra_args(M38, greedy=True, max_tokens=512, structured_output={"bullets": 10})
check("request: extra_body.structured_outputs.regex beside top_k and the thinking toggle; nothing else moves",
      g10["extra_body"] == {"top_k": 1, "chat_template_kwargs": {"enable_thinking": False}, "structured_outputs": {"regex": rx10}}
      and {k: v for k, v in g10.items() if k != "extra_body"} == {k: v for k, v in g.items() if k != "extra_body"})
k10 = uv.vlm_cache_key(["/data/a.jpg"], "p", M38, greedy=True, max_tokens=512, structured_output={"bullets": 10})
check("cache key: the constraint is part of it; without one the key has none",
      '"structured_outputs"' in k10 and '"structured_outputs"' not in uv.vlm_cache_key(["/data/a.jpg"], "p", M38, greedy=True, max_tokens=512))
check("the multi-image proposer forwards the arm's structured_output",
      'structured_output=self.args.get("structured_output")' in open(os.path.join(REPO, "components", "proposer.py")).read())

print(f"OK  {len(PASSED)} checks passed")
