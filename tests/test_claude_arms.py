"""The Claude single-stage arms and the long-caption Qwen3.8 arms (configs/arms/proprietary_models/): serve/utils_claude.py,
the proposers' Claude path, the sparse-difference prompt, tools/claude_batch.py's offline parts, and the proposer-server
guard of the long-caption arms.

Run: python tests/test_claude_arms.py   (CPU only; no network and no server: a dict stands in for the cache, the proposers'
     Claude call and the server's /v1/models answer are stubbed; temporary files in the system temp directory, removed at the end)

What must hold:
  * the resize rule is downscale-only: short side 200 unless the long side would pass 400, then long side 400; an image
    inside it is sent as its original bytes; the cost estimate is ceil(w/28) * ceil(h/28) after the resize;
  * the request is one user turn in vlm_messages' order (prompt1, A's images, prompt2, B's images, prompt3) with the system
    prompt; thinking off is {type: between_tools} on Sonnet 5.5 and {type: disabled} on Haiku 5.5, on is {type: adaptive};
    no sampling parameter; the cache key holds image references (resolved path + resize), never bytes;
  * a miss raises ClaudeResponseMissing; plan mode writes the complete request (base64 images) and answers the placeholder;
    a cached answer is returned; a changed image makes it stale (raised); answers are 1..5 '* ' bullets;
  * the proposers send the Qwen3.8 arms' prompts unchanged, the caption arms one text turn of the formatted captions; settings
    the Claude path cannot honour are refused;
  * the sparse prompt = CLIP_FRIENDLY_ZEROSHOT + the one sparse-difference sentence; the 800-caption arms use it;
  * claude_batch: Batch prices; submit refuses an uncounted request and a worst case above --max-usd before any API call;
    import writes only end_turn answers that are 1..5 '* ' bullets (more with --allow-extra-items), under the planned key;
  * the 800-caption Qwen3.8 arm draws exactly the Sonnet 800-caption arm's images; every replica's max_model_len must equal
    proposer.server_max_model_len, checked before any caption is read.
"""
import argparse
import atexit
import base64
import io
import json
import os
import shutil
import sys
import tempfile

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)
# every cache the imports open is a throwaway LMDB delta (no base, no Valkey), removed at exit
for _k in ("AD_DIFF_CACHE_ROOT", "AD_DIFF_CACHE_BACKEND", "AD_DIFF_CACHE_BASE", "AD_DIFF_CACHE_VALKEY_STATE"):
    os.environ.pop(_k, None)
_CACHE_TMP = tempfile.mkdtemp(prefix="claude-arms-cache-")
os.environ["AD_DIFF_CACHE_DELTA"] = _CACHE_TMP
atexit.register(shutil.rmtree, _CACHE_TMP, ignore_errors=True)
import serve.utils_claude as UC  # noqa: E402
import components.prompts as PR  # noqa: E402
import components.proposer as P  # noqa: E402
from numpy import random as npr  # noqa: E402
from PIL import Image  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


def raises(fn, exc, needle=""):
    try:
        fn()
    except exc as e:
        return needle in str(e) or print("  message:", e)
    return False


class FakeCache(dict):
    def put_if_absent(self, k, v):
        self.setdefault(k, v)


def arm(name):
    return yaml.safe_load(open(f"configs/arms/{name}.yaml"))


PM = "proprietary_models"
SONNET_IMG = arm(f"{PM}/claude_sonnet_5_5_single_stage_image_based")
SONNET_CAP = arm(f"{PM}/claude_sonnet_5_5_single_stage_caption_based")
HAIKU_CAP = arm(f"{PM}/claude_haiku_5_5_single_stage_caption_based")
SONNET_800 = arm(f"{PM}/claude_sonnet_5_5_single_stage_caption_based_800_captions")
QWEN_LONG = {n: arm(f"{PM}/single_stage_caption_based_{n}") for n in ("340_captions", "800_captions_yarn", "1250_captions_yarn")}

TMP = tempfile.mkdtemp(prefix="claude-arms-test-")
try:
    RS = {"short_side": 200, "long_side": 400}
    check("resize: 1000x500 -> 400x200 (the long side binds), 900x600 -> 300x200, 300x200 fits (None)",
          UC.resized_size(1000, 500, RS) == (400, 200) and UC.resized_size(900, 600, RS) == (300, 200) and UC.resized_size(300, 200, RS) is None
          and UC.resized_size(50, 40, RS) is None and UC.resized_size(2000, 2000, RS) == (200, 200))
    check("cost estimate: ceil(w/28)*ceil(h/28) after the resize",
          UC.visual_tokens(1000, 500, RS) == 15 * 8 and UC.visual_tokens(200, 200, RS) == 64 and UC.visual_tokens(50, 40, RS) == 2 * 2)
    big, small = os.path.join(TMP, "big.jpg"), os.path.join(TMP, "small.png")
    Image.new("RGB", (900, 600), (10, 20, 30)).save(big, "JPEG")
    Image.new("RGB", (50, 40), (1, 2, 3)).save(small, "PNG")
    link = os.path.join(TMP, "link.jpg")
    os.symlink(big, link)   # before any key: fast_realpath caches a directory's listing for the process
    b = UC.image_block(big, RS)
    with Image.open(io.BytesIO(base64.b64decode(b["source"]["data"]))) as im:
        big_size = im.size
    s = UC.image_block(small, RS)
    check("image_block: a big image is downscaled (300x200 JPEG), a small one is sent as its original PNG bytes",
          big_size == (300, 200) and b["source"]["media_type"] == "image/jpeg" and s["source"]["media_type"] == "image/png"
          and base64.b64decode(s["source"]["data"]) == open(small, "rb").read())
    OFF = UC.claude_options({"max_tokens": 1024, "thinking": "off", "effort": None, "image_resize": RS})
    ON = UC.claude_options({"max_tokens": 16000, "thinking": "adaptive", "effort": None, "image_resize": RS})
    check("the arms' claude blocks validate: 1024 tokens, thinking off, the API's default effort; images resized 200 / 400 on "
          "the image arm, none on the caption arms",
          UC.claude_options(SONNET_IMG["proposer"]["claude"]) == OFF
          and all(UC.claude_options(a["proposer"]["claude"]) == dict(OFF, image_resize=None) for a in (SONNET_CAP, HAIKU_CAP, SONNET_800)))
    for bad, needle in (({"max_tokens": 0, "thinking": "off"}, "max_tokens"), ({"max_tokens": 5, "thinking": "none"}, "thinking"),
                        ({"max_tokens": 5, "thinking": "off", "effort": "max"}, "high or below"),
                        ({"max_tokens": 5, "thinking": "off", "temperature": 0}, "unknown keys"),
                        ({"max_tokens": 5, "thinking": "off", "image_resize": {"short_side": 500, "long_side": 400}}, "image_resize")):
        check(f"claude_options refuses {bad}", raises(lambda: UC.claude_options(bad), ValueError, needle))
    parts = [("text", "P1"), ("image", big), ("text", "P2"), ("image", small), ("text", "P3")]
    params = UC.request_params("claude-sonnet-5-5", "SYS", parts, OFF, lambda p: UC.image_block(p, RS))
    check("request: one user turn in order, the system prompt, thinking between_tools, max_tokens, no sampling parameter",
          [c["type"] for c in params["messages"][0]["content"]] == ["text", "image", "text", "image", "text"]
          and params["system"] == "SYS" and params["thinking"] == {"type": "between_tools"} and params["max_tokens"] == 1024
          and not ({"temperature", "top_p", "top_k", "output_config"} & set(params)))
    check("thinking on: {type: adaptive}", UC.request_params("claude-sonnet-5-5", None, parts[:1], ON, None)["thinking"] == {"type": "adaptive"})
    check("Haiku 5.5 turns thinking off with {type: disabled}",
          UC.request_params("claude-haiku-5-5", None, parts[:1], OFF, None)["thinking"] == {"type": "disabled"}
          and UC.request_params("claude-haiku-5-5", None, parts[:1], ON, None)["thinking"] == {"type": "adaptive"})
    key = UC.request_key("claude-sonnet-5-5", "SYS", parts, OFF)
    check("key: image references (resolved path#resize), no bytes; another spelling of the same file has the same key",
          os.path.realpath(big) + "#claude_resize=200x400" in key and b["source"]["data"][:40] not in key
          and UC.request_key("claude-sonnet-5-5", "SYS", [("text", "P1"), ("image", link)] + parts[2:], OFF) == key)
    check("key: another resize or thinking is another key", key != UC.request_key("claude-sonnet-5-5", "SYS", parts, ON))
    check("an unknown Claude model is refused", raises(lambda: UC.request_key("claude-opus-5-5", None, parts[:1], OFF), ValueError, "not one of"))

    cache = FakeCache()
    UC._cache = lambda: cache
    check("a miss outside plan mode raises ClaudeResponseMissing", raises(lambda: UC.get_claude_output("claude-sonnet-5-5", "SYS", parts, OFF),
                                                                          UC.ClaudeResponseMissing, "no cached Claude answer"))
    plan = os.path.join(TMP, "plan")
    os.makedirs(plan)
    os.environ[UC.PLAN_ENV] = plan
    out = UC.get_claude_output("claude-sonnet-5-5", "SYS", parts, OFF, meta={"x": 1})
    del os.environ[UC.PLAN_ENV]
    recs = [json.loads(line) for f in os.listdir(plan) for line in open(os.path.join(plan, f))]
    check("plan mode: the complete request (base64 images) and its key are written, the placeholder answered, nothing cached",
          out == UC.PLAN_PLACEHOLDER and len(recs) == 1 and recs[0]["key"] == key and recs[0]["custom_id"] == UC.custom_id(key)
          and recs[0]["params"]["messages"][0]["content"][1]["source"]["type"] == "base64" and not cache)
    msg = {"content": [{"type": "text", "text": "* a\n* b"}], "stop_reason": "end_turn", "usage": {"input_tokens": 9}, "model": "claude-sonnet-5-5"}
    cache[key] = UC.cache_entry(recs[0], msg, "batch1")
    check("a cached answer is returned", UC.get_claude_output("claude-sonnet-5-5", "SYS", parts, OFF) == "* a\n* b")
    os.utime(small, ns=(1, 1))
    check("an image changed since the answer was made: stale, raised",
          raises(lambda: UC.get_claude_output("claude-sonnet-5-5", "SYS", parts, OFF), UC.ClaudeStaleEntry, "changed"))
    check("validate_answer: 1..5 '* ' bullets only",
          UC.validate_answer("* a\n* b\n", 5) == ["a", "b"] and raises(lambda: UC.validate_answer("Here are:\n* a", 5), ValueError)
          and raises(lambda: UC.validate_answer("\n".join(["* x"] * 6), 5), ValueError) and raises(lambda: UC.validate_answer("", 5), ValueError))
    check("allow_extra_items passes a longer bullet list, and only bullets",
          UC.validate_answer("\n".join(["* x"] * 10), 5, allow_extra_items=True) == ["x"] * 10
          and raises(lambda: UC.validate_answer("Here are:\n* a", 5, allow_extra_items=True), ValueError)
          and raises(lambda: UC.validate_answer("", 5, allow_extra_items=True), ValueError))

    # ---- the sparse-difference prompt -----------------------------------------------------------------------------------
    check("the sparse prompt = CLIP_FRIENDLY_ZEROSHOT + exactly the one sparse-difference sentence",
          PR.CLIP_FRIENDLY_ZEROSHOT_SPARSE.replace(" " + PR.SPARSE_DIFFERENCE_NOTE, "", 1) == PR.CLIP_FRIENDLY_ZEROSHOT
          and PR.CLIP_FRIENDLY_ZEROSHOT_SPARSE.count(PR.SPARSE_DIFFERENCE_NOTE) == 1)
    check("the 800-caption Sonnet arm and the long-caption Qwen3.8 arms use it; the 100-caption Claude arms do not",
          all(a["proposer"]["prompt"] == "CLIP_FRIENDLY_ZEROSHOT_SPARSE" for a in [SONNET_800, *QWEN_LONG.values()])
          and SONNET_CAP["proposer"]["prompt"] == HAIKU_CAP["proposer"]["prompt"] == "CLIP_FRIENDLY_ZEROSHOT")

    # ---- the proposers ------------------------------------------------------------------------------------------------------
    calls = []
    P.get_claude_output = lambda model, system, parts, opts, meta=None: calls.append((model, system, parts, opts)) or "* x\n* y"
    items = [{"path": big}, {"path": small}]
    ctx = {"context_mode": "centered", "context_mode_is_benchmark_patch": True}
    ia = {**SONNET_IMG["proposer"], "captioner": {}, **ctx}
    hyps, logs = P.VLMMultipleImageProposer(ia, npr.default_rng(0)).get_hypotheses(items[:1], items[1:])
    m, system, sent, opts = calls[-1]
    qwen = P.VLMMultipleImageProposer({**arm("single_stage_image_based")["proposer"], "captioner": {}, **ctx}, npr.default_rng(0))
    check("image proposer: the Qwen3.8 single-stage arm's prompts and system prompt, vlm_messages' order, the answer parsed as bullets",
          m == "claude-sonnet-5-5" and hyps == ["x", "y"] and system == qwen.system_prompt
          and sent == [("text", qwen.prompt1), ("image", big), ("text", qwen.prompt2), ("image", small), ("text", qwen.prompt3)]
          and opts["image_resize"] == RS)
    for extra, needle in (({"structured_output": {"bullets": 5}}, "cannot honour"), ({"greedy": True}, "greedy: false"),
                          ({"max_tokens": 512}, "cannot honour"), ({"truncated_list_keep_first": 5}, "cannot honour"),
                          ({"max_image_edge": 1120}, "cannot honour"), ({"presence_penalty": 1.5}, "cannot honour")):
        check(f"image proposer refuses {extra}", raises(lambda: P.VLMMultipleImageProposer({**ia, **extra}, npr.default_rng(0)), ValueError, needle))
    check("a non-Claude model with a claude block is refused",
          raises(lambda: P.VLMMultipleImageProposer({**ia, "model": "Qwen/Qwen3.8-27B"}, npr.default_rng(0)), ValueError, "not a Claude model"))
    P.caption_dataset = lambda dataset, *a, **kw: [it.__setitem__("caption", f"cap of {os.path.basename(it['path'])}") for it in dataset]
    for label, a, prompt in (("Sonnet 100 captions", SONNET_CAP, PR.CLIP_FRIENDLY_ZEROSHOT),
                             ("Haiku 100 captions", HAIKU_CAP, PR.CLIP_FRIENDLY_ZEROSHOT),
                             ("Sonnet 800 captions", SONNET_800, PR.CLIP_FRIENDLY_ZEROSHOT_SPARSE)):
        ca = {**a["proposer"], "captioner": a["captioner"], **ctx}
        P.LLMProposer(ca, npr.default_rng(0)).get_hypotheses([dict(items[0])], [dict(items[1])])
        m, system, sent, opts = calls[-1]
        want = prompt.format(text="Group A: cap of big.jpg\nGroup B: cap of small.png")
        check(f"caption proposer ({label}): one text turn, the prompt with the captions, no system prompt, no image",
              m == a["proposer"]["model"] and system is None and sent == [("text", want)] and opts["image_resize"] is None)

    # ---- claude_batch offline -----------------------------------------------------------------------------------------------
    import importlib.util
    B = importlib.util.module_from_spec(importlib.util.spec_from_file_location("claude_batch", "tools/claude_batch.py"))
    B.__spec__.loader.exec_module(B)
    out = os.path.join(TMP, "batch")
    os.makedirs(os.path.join(out, "sweep-x"))
    rec = dict(recs[0], index=3)
    rec2 = dict(recs[0], index=4, custom_id="r2", key=recs[0]["key"] + "#2")
    json.dump(rec, open(os.path.join(out, "sweep-x", "0003.json"), "w"))
    json.dump(rec2, open(os.path.join(out, "sweep-x", "0004.json"), "w"))
    json.dump({"cached": True, "index": 5}, open(os.path.join(out, "sweep-x", "0005.json"), "w"))
    check("Batch prices: Sonnet 5.5 $1 / $5 at any length; Haiku 5.5 $0.05 / $0.25 up to 100k prompt tokens, $0.25 / $1.25 above",
          abs(B.request_usd("claude-sonnet-5-5", 800_000, 1000) - 0.805) < 1e-9
          and abs(B.request_usd("claude-haiku-5-5", 100_000, 1000) - (0.005 + 0.00025)) < 1e-9
          and abs(B.request_usd("claude-haiku-5-5", 800_000, 1000) - (0.2 + 0.00125)) < 1e-9)
    sub = argparse.Namespace(out=out, sweeps=["sweep-x"], max_usd=1.0)
    check("submit refuses while a request is uncounted", raises(lambda: B.cmd_submit(sub), SystemExit, "not counted"))
    json.dump({rec["custom_id"]: 2_000_000, "r2": 10}, open(os.path.join(out, "counts.json"), "w"))
    check("submit refuses a worst case above --max-usd (2M input tokens = $2 > $1), before touching the API",
          raises(lambda: B.cmd_submit(sub), SystemExit, "exceeds --max-usd"))
    os.makedirs(os.path.join(out, "results"))
    good = {"custom_id": rec["custom_id"], "type": "succeeded", "message": msg}
    bad = {"custom_id": "r2", "type": "succeeded", "message": dict(msg, content=[{"type": "text", "text": "Sure! Here:\n* a"}])}
    with open(os.path.join(out, "results", "b1.jsonl"), "w") as fh:
        fh.write(json.dumps(good) + "\n" + json.dumps(bad) + "\n")
    import serve.utils_llm as UL
    UL.llm_cache = fake = FakeCache()
    check("import writes the valid answer under its key and refuses the preamble (exit 1)",
          raises(lambda: B.cmd_import(argparse.Namespace(out=out, sweeps=None, allow_extra_items=False)), SystemExit)
          and list(fake) == [rec["key"]]
          and json.loads(fake[rec["key"]])["content"] == "* a\n* b" and json.loads(fake[rec["key"]])["batch_id"] == "b1")
    ten = "\n".join(f"* h{i}" for i in range(10))
    with open(os.path.join(out, "results", "b1.jsonl"), "w") as fh:
        fh.write(json.dumps({"custom_id": "r2", "type": "succeeded", "message": dict(msg, content=[{"type": "text", "text": ten}])}) + "\n")
    UL.llm_cache = fake = FakeCache()
    check("a 10-bullet answer is refused by default (exit 1, nothing written)",
          raises(lambda: B.cmd_import(argparse.Namespace(out=out, sweeps=None, allow_extra_items=False)), SystemExit) and not fake)
    B.cmd_import(argparse.Namespace(out=out, sweeps=None, allow_extra_items=True))
    check("--allow-extra-items imports it unchanged (exit 0)", json.loads(fake[rec2["key"]])["content"] == ten)

    # ---- the long-caption Qwen3.8 arms ------------------------------------------------------------------------------------
    ds1 = [{"path": f"/data/a/{i}.jpg"} for i in range(5000)]
    ds2 = [{"path": f"/data/b/{i}.jpg"} for i in range(6400)]

    def draws(a, seed=20261118):
        pr = P.LLMProposer({**a["proposer"], "captioner": a["captioner"], **ctx}, npr.default_rng(seed))
        n = pr.args["num_samples"]
        return [it["path"] for it in pr.sample(ds1, n)], [it["path"] for it in pr.sample(ds2, n)]
    d800, dcap = draws(QWEN_LONG["800_captions_yarn"]), draws(SONNET_800)
    check("the 800-caption Qwen3.8 arm draws exactly the Sonnet 800-caption arm's images (same generator, same order)",
          d800 == dcap and len(d800[0]) == len(d800[1]) == 800)
    check("the 340 / 1,250-caption arms draw 340 / 1,250 per set",
          [len(draws(QWEN_LONG[n])[0]) for n in ("340_captions", "1250_captions_yarn")] == [340, 1250])
    import serve.utils_general as UG
    served = {}
    real_info = UG.get_model_info
    UG.get_model_info = lambda h, port, model: served.get((h, port), {"id": model, "root": "x", "max_model_len": 262144})
    a8 = {**QWEN_LONG["800_captions_yarn"]["proposer"], "captioner": {}, **ctx}
    try:
        P._SERVER_CHECKED.clear()
        served.update({("y1", "8000"): {"max_model_len": 655360}, ("y2", "8001"): {"max_model_len": 655360}})
        P.check_proposer_server(a8, "y1,y2:8001")
        ok1 = ("y1,y2:8001", "Qwen/Qwen3.8-27B", 655360) in P._SERVER_CHECKED
        P._SERVER_CHECKED.clear()
        served[("y2", "8001")] = {"max_model_len": 1000000}
        ok2 = raises(lambda: P.check_proposer_server(a8, "y1,y2:8001"), ValueError, "max_model_len 1000000")
        served[("y2", "8001")] = {"id": "unavailable"}      # a server that did not answer /v1/models: no max_model_len
        ok3 = raises(lambda: P.check_proposer_server(a8, "y1,y2:8001"), ValueError, "max_model_len None")
        ok4 = raises(lambda: P.check_proposer_server(a8, "native"), ValueError, "max_model_len 262144")
        P._SERVER_CHECKED.clear()
        P.check_proposer_server({**a8, "server_max_model_len": None}, "anything")   # an arm without the key: never asks
        ok5 = not P._SERVER_CHECKED
        calls_before = len(calls)
        P.get_llm_output = lambda *a, **kw: (_ for _ in ()).throw(AssertionError("asked the LLM"))
        ok6 = raises(lambda: P.LLMProposer(a8, npr.default_rng(0)).get_hypotheses([dict(items[0])], [dict(items[1])]), ValueError,
                     "needs its own proposer server") and len(calls) == calls_before
        ok7 = all(raises(lambda v=v: P.LLMProposer({**a8, "server_max_model_len": v}, npr.default_rng(0)), ValueError, "positive integer")
                  for v in (0, -5, 655360.0, "655360", True))
        ok8 = raises(lambda: P.LLMProposer({**SONNET_800["proposer"], "server_max_model_len": 655360, "captioner": {}, **ctx},
                                           npr.default_rng(0)), ValueError, "Claude proposer has none")
    finally:
        UG.get_model_info = real_info
        P._SERVER_CHECKED.clear()
    check("guard: every replica's max_model_len must equal proposer.server_max_model_len (checked once per process); one "
          "mismatching replica, an unanswered /v1/models or the native server is refused; no key = no check", ok1 and ok2 and ok3 and ok4 and ok5)
    check("guard: LLMProposer refuses before reading any caption or asking the LLM; a non-positive-int value and a Claude "
          "proposer with the key are refused at construction", ok6 and ok7 and ok8)
finally:
    shutil.rmtree(TMP, ignore_errors=True)
print(f"OK  {len(PASSED)} checks passed")
