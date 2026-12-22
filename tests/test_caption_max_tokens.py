"""Every caption goes out with its captioning model's one max_tokens budget (one caption population per model for every
caption-based arm): caption_dataset() with the VLM call stubbed.
Run: python tests/test_caption_max_tokens.py   (CPU only, seconds)
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)

import components.proposer as P  # noqa: E402

FAILS, N = [], [0]


def check(name, cond):
    N[0] += 1
    print(("ok   " if cond else "FAIL ") + name)
    if not cond:
        FAILS.append(name)


calls = []


def fake_vlm(images, prompt, model, hostname, **kw):
    calls.append(dict(images=images, prompt=prompt, model=model, hostname=hostname, **kw))
    return f"caption of {images}"


P.get_vlm_output = fake_vlm
data = [{"path": "/img/a.jpg"}, {"path": "/img/b.jpg"}]
cap = {"model": "Qwen/Qwen3-VL-30B-A3B-Instruct", "prompt": "CAPTIONING_PROMPT"}

check("CAPTION_MAX_TOKENS (the budget of a model without an entry) is 8192", P.CAPTION_MAX_TOKENS == 8192)
calls.clear()
out = P.caption_dataset([dict(d) for d in data], dict(cap), "red_bbox", "h")
check("no captioner.max_tokens -> every caption request carries max_tokens=8192", len(calls) == 2 and all(c["max_tokens"] == 8192 for c in calls))
check("...greedy and drop-on-truncation unchanged", all(c["greedy"] is True and c["on_truncation"] == "drop" for c in calls))
check("captions set in place", [d["caption"] for d in out] == ["caption of /img/a.jpg", "caption of /img/b.jpg"])
calls.clear()
P.caption_dataset([dict(d) for d in data], dict(cap, max_tokens=8192), "red_bbox", "h")
check("an explicit captioner.max_tokens equal to the model's budget (8192) is accepted and identical", len(calls) == 2 and all(c["max_tokens"] == 8192 for c in calls))
for bad in (2048, 4096, "8191", True):
    try:
        P.caption_dataset([dict(d) for d in data], dict(cap, max_tokens=bad), "red_bbox", "h")
        check(f"captioner.max_tokens={bad!r} is refused", False)
    except ValueError as e:
        check(f"captioner.max_tokens={bad!r} is refused, naming the model's budget", "8192" in str(e) and "caption_max_tokens_for" in str(e))
# ---- a per-model budget: Qwen3.8 captions at 1024 (measured captions reach about 860 tokens) ---------------------------------
cap38 = {"model": "Qwen/Qwen3.8-27B", "prompt": "CAPTIONING_PROMPT"}
check("caption_max_tokens_for: 8192 for Qwen3-VL, 1024 for Qwen3.8, 8192 for a model without an entry",
      P.caption_max_tokens_for("Qwen/Qwen3-VL-30B-A3B-Instruct") == 8192 and P.caption_max_tokens_for("Qwen/Qwen3.8-27B") == 1024
      and P.caption_max_tokens_for("some/other-model") == 8192 and P.CAPTION_MAX_TOKENS_BY_MODEL == {"qwen3.8": 1024})
calls.clear()
P.caption_dataset([dict(d) for d in data], dict(cap38), "red_bbox", "h")
check("Qwen3.8 without captioner.max_tokens -> every caption request carries max_tokens=1024", len(calls) == 2 and all(c["max_tokens"] == 1024 for c in calls))
calls.clear()
P.caption_dataset([dict(d) for d in data], dict(cap38, max_tokens=1024), "red_bbox", "h")
check("Qwen3.8 with an explicit 1024 is accepted and identical", len(calls) == 2 and all(c["max_tokens"] == 1024 for c in calls))
for bad38 in (8192, 512):
    try:
        P.caption_dataset([dict(d) for d in data], dict(cap38, max_tokens=bad38), "red_bbox", "h")
        check(f"Qwen3.8 with {bad38} is refused", False)
    except ValueError as e:
        check(f"Qwen3.8 with {bad38} is refused, naming the model's budget", "1024" in str(e) and "caption_max_tokens_for" in str(e))
src = open(os.path.join(REPO, "components", "proposer.py")).read()
check("the pool size and the budget are the two named constants next to each other (the pool defaults to 64 unless "
      "AD_DIFF_CAPTION_MAX_WORKERS is set)",
      "CAPTION_MAX_WORKERS = _caption_max_workers()" in src and "return 64" in src and "CAPTION_MAX_TOKENS = 8192" in src
      and (os.environ.get("AD_DIFF_CAPTION_MAX_WORKERS") or P.CAPTION_MAX_WORKERS == 64))

if FAILS:
    print(f"\nFAILED: {len(FAILS)} of {N[0]} checks")
    sys.exit(1)
print(f"\nOK {N[0]} checks passed")
