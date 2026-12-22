"""The greedy LLM path sends a sampling entry's presence penalty too, as the VLM path does (serve/utils_llm.py).
Run: python tests/test_llm_greedy_presence_penalty.py   (no server: get_llm_output is driven against a fake client, cache off)
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import serve.utils_llm as U  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


class _Msg:
    def __init__(self, content):
        self.content, self.reasoning_content = content, ""


class _Choice:
    def __init__(self, content):
        self.message, self.finish_reason = _Msg(content), "stop"


class _Completion:
    def __init__(self, content):
        self.choices = [_Choice(content)]


class _Completions:
    def __init__(self):
        self.calls = []

    def create(self, **kw):
        self.calls.append(kw)
        return _Completion("fine")


class _Client:
    def __init__(self):
        self.chat = type("Chat", (), {})()
        self.chat.completions = _Completions()


CLIENT = _Client()
CALLS = CLIENT.chat.completions.calls
U.get_openai_client = lambda key, base_url: CLIENT
U.get_server_version = lambda host, port: "0.28.0"
U.USE_CACHE = False                       # no cache, no fingerprint probe: the request payload is what we inspect

M38, MVL = "Qwen/Qwen3.8-27B", "Qwen/Qwen3-VL-30B-A3B-Instruct"


def payload(model, **kw):
    CALLS.clear()
    U.get_llm_output("p", model, "localhost", use_cache=False, **kw)
    return CALLS[-1]


g38 = payload(M38, greedy=True)
check("Qwen3.8 greedy: argmax (temperature 0, top_p 0.1, top_k 1), thinking off, the entry's budget AND presence penalty 1.5",
      g38["temperature"] == 0.0 and g38["top_p"] == 0.1 and g38["extra_body"]["top_k"] == 1 and g38["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False}
      and g38["max_tokens"] == 4096 and g38["presence_penalty"] == 1.5)
s38 = payload(M38, greedy=False)
check("Qwen3.8 sampled: the model card's parameters with the penalty", s38["temperature"] == 0.7 and s38["top_p"] == 0.8 and s38["extra_body"]["top_k"] == 20 and s38["presence_penalty"] == 1.5 and s38["max_tokens"] == 4096)
gvl = payload(MVL, greedy=True)
check("Qwen3-VL greedy: no presence key, budget 2048", "presence_penalty" not in gvl and gvl["max_tokens"] == 2048 and gvl["temperature"] == 0.0)
svl = payload(MVL, greedy=False)
check("Qwen3-VL sampled: the empty entry's defaults, no presence key", "presence_penalty" not in svl and "temperature" not in svl and svl["max_tokens"] == 2048)
check("the payload is the cache key: the presence penalty is part of the Qwen3.8 greedy key only",
      "presence_penalty" in g38 and "presence_penalty" not in gvl)
# ---- a caller's budget overrides the entry's ---------------------------------------------------------------------------------
check("max_tokens overrides the entry's budget on both models, everything else unchanged",
      payload(M38, greedy=True, max_tokens=256)["max_tokens"] == 256 and payload(MVL, greedy=True, max_tokens=256)["max_tokens"] == 256
      and payload(M38, greedy=True)["max_tokens"] == 4096 and payload(M38, greedy=True, max_tokens=256)["presence_penalty"] == 1.5)
print(f"\n{len(PASSED)} checks passed.")
