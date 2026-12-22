"""proposer.truncated_list_keep_first: a truncated hypothesis list keeps its first n complete hypotheses.

Run: python tests/test_single_stage_truncation_keep.py   (CPU only, no server, no benchmark data)

A greedy decode on a seed-fixed image sample can run away deterministically (e.g. '* bicycles / * motorcycles / * cats /
* tennis / * backpacks' and then '* people in retirement attire' until max_tokens), so a resume reproduces it. The key
keeps the list the model produced before the cap: the first n COMPLETE hypotheses, the model's own top n in its own order.
`allow_truncated` cannot do that -- it keeps everything and relies on a re-ranker, and main.py refuses it with NullRanker --
so this is a separate, default-off key.

What must hold, and is checked here by calling the code, not by reading it:
  * the parser keeps exactly the first n complete lines, never the line the cap cut through;
  * get_vlm_output reports a tolerated truncation to a sink, and reports nothing otherwise;
  * the key is INERT on an untruncated output (all lines kept, however many);
  * without the key the proposer still asks for "raise";
  * a malformed key, the key beside allow_truncated, and the key on a proposer that does not
    implement it are all refused;
  * the Qwen3.8 image-based arms carry the key (5 single-stage, 10 two-stage), the single-stage one on NullRanker, without
    allow_truncated.
"""
import os
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

_TMP = tempfile.mkdtemp(prefix="single_stage_trunc_test_")
os.environ["AD_DIFF_CACHE_DELTA"] = os.path.join(_TMP, "delta")   # before the first cache open

import yaml  # noqa: E402
from numpy import random  # noqa: E402

import serve.utils_vlm as V  # noqa: E402
import components.proposer as P  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


def raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False


# ---- 1. the parser --------------------------------------------------------------------------------
RUNAWAY = ("* bicycles\n* motorcycles\n* cats\n* tennis\n* backpacks\n"
           + "* people in retirement attire\n" * 300 + "* people in retir")
keep = P.keep_first_complete_hypotheses
check("a runaway after five items -> the model's first five, in its order",
      keep(RUNAWAY, 5) == ["bicycles", "motorcycles", "cats", "tennis", "backpacks"])
check("the line the cap cut through is never kept", keep("* a\n* b\n* c-cut", 5) == ["a", "b"])
check("blank lines do not take a slot",
      keep("* a\n\n* b\n\n* c\n* d\n* e\n* f\n* g", 5) == ["a", "b", "c", "d", "e"])
check("a runaway inside the first item leaves nothing", keep("* aaaaaaaaaaaaaaaa", 5) == [])
check("fewer complete lines than n -> all of them, no padding", keep("* a\n* b\n* c", 5) == ["a", "b"])
check("n is honoured below 5 too", keep(RUNAWAY, 2) == ["bicycles", "motorcycles"])
check("parsed like the untruncated path ('* ' stripped, nothing else touched)",
      keep('* "a dog"\n* cars  \n* x', 5) == ['"a dog"', "cars  "])


# ---- 2. get_vlm_output reports tolerated truncations to the sink ----------------------------------
class _Msg:
    def __init__(self, content):
        self.content, self.reasoning_content = content, ""


class _Choice:
    def __init__(self, content, finish_reason):
        self.message, self.finish_reason = _Msg(content), finish_reason


class _Completion:
    def __init__(self, content, finish_reason):
        self.choices = [_Choice(content, finish_reason)]


class _Client:
    def __init__(self, completion):
        class _Chat:
            class _Completions:
                @staticmethod
                def create(**kw):
                    return completion
            completions = _Completions()
        self.chat = _Chat()


_N_CALLS = [0]


def vlm_call(completion, **kw):
    """One get_vlm_output call; each call sends its own prompt, so no call is served from an earlier call's cache entry."""
    _N_CALLS[0] += 1
    V.get_openai_client = lambda *a, **k: _Client(completion)
    V.get_server_version = lambda *a, **k: "test"
    V.get_server_fingerprint = lambda *a, **k: "test"
    img = os.path.join(_TMP, "x.jpg")
    if not os.path.exists(img):
        from PIL import Image
        Image.new("RGB", (32, 32), (10, 20, 30)).save(img, format="JPEG")
    return V.get_vlm_output([img], f"prompt {_N_CALLS[0]}", "Qwen/Qwen3-VL-30B-A3B-Instruct", "localhost", **kw)


_saved = []
_store = V._store_vlm_output
V._store_vlm_output = lambda key, value, *a: (_saved.append((key, value)), _store(key, value, *a))[1]   # records every store

sink = []
out = vlm_call(_Completion(RUNAWAY, "length"), on_truncation="partial", truncation_sink=sink)
check("partial: the text comes back unchanged", out == RUNAWAY)
check("partial: exactly one record reaches the sink", len(sink) == 1)
check("partial: the record says what happened",
      sink[0] == {"mode": "partial", "finish_reason": "length", "chars": len(RUNAWAY)})
check("partial: still NOT cached", _saved == [])

sink = []
out = vlm_call(_Completion(RUNAWAY, "length"), on_truncation="drop", truncation_sink=sink)
check("drop: '' comes back and the sink says mode=drop", out == "" and sink and sink[0]["mode"] == "drop")

sink = []
out = vlm_call(_Completion("* a\n* b", "stop"), on_truncation="partial", truncation_sink=sink)
check("a healthy generation leaves the sink EMPTY (so the proposer does not trim it) and IS cached (the store is observed)",
      sink == [] and len(_saved) == 1 and _saved[0][1] and '"content": "* a\\n* b"' in _saved[0][1])

sink = []
check("raise mode still raises on truncation",
      raises(lambda: vlm_call(_Completion(RUNAWAY, "length"), truncation_sink=sink), RuntimeError))
check("...and a raised truncation appends nothing", sink == [])

_saved.clear()
check("no sink passed: the partial text is returned",
      vlm_call(_Completion(RUNAWAY, "length"), on_truncation="partial") == RUNAWAY)


# ---- 3. the proposer ------------------------------------------------------------------------------
ARM = os.path.join(REPO, "configs", "arms", "single_stage_image_based.yaml")
with open(ARM, encoding="utf-8") as f:
    arm = yaml.safe_load(f)


def make(extra=None, drop=()):
    args = dict(arm["proposer"])
    for k in drop:
        args.pop(k, None)
    args.update({"context_mode": "no_context", "vlm_hostname": "localhost"})
    args.update(extra or {})
    return P.VLMMultipleImageProposer(args, random.default_rng(0))


calls = []


def fake_vlm(text, truncated):
    def _f(*a, **kw):
        calls.append(kw)
        mode, snk = kw.get("on_truncation", "raise"), kw.get("truncation_sink")
        if truncated:
            if mode == "raise":
                raise V.TruncatedVLMOutputError("stub: truncated")
            if snk is not None:
                snk.append({"mode": mode, "finish_reason": "length", "chars": len(text)})
            return "" if mode == "drop" else text
        return text
    return _f


items = [{"path": f"/nonexistent/{i}.jpg"} for i in range(3)]

P.get_vlm_output = fake_vlm(RUNAWAY, truncated=True)
hyps, logs = make().get_hypotheses(items, items)
check("the arm, truncated: the first five complete hypotheses",
      hyps == ["bicycles", "motorcycles", "cats", "tennis", "backpacks"])
check("...the request asked for partial text", calls[-1]["on_truncation"] == "partial")
check("...and the logs record the truncation", logs["truncated"] is True)
check("...and keep the FULL raw output for inspection", logs["output"] == RUNAWAY)

# A runaway that began BEFORE the fifth item: the complete items are kept, and a WARNING with a fixed marker says how many
# of the asked-for n this round contributed.
import logging as _logging  # noqa: E402


class _Capture(_logging.Handler):
    def __init__(self):
        super().__init__()
        self.msgs = []

    def emit(self, record):
        self.msgs.append(record.getMessage())


_cap = _Capture()
_logging.getLogger().addHandler(_cap)
SHORT = "* bicycles\n* motorcycles\n* cats\n* cats and cats and cats and cats and cats and cats and ca"
P.get_vlm_output = fake_vlm(SHORT, truncated=True)
_cap.msgs.clear()
hyps, logs = make().get_hypotheses(items, items)
_short = [m for m in _cap.msgs if "TRUNCATED HYPOTHESIS LIST SHORT OF TARGET" in m]
check("a runaway that began before the fifth item: the three complete items are kept",
      hyps == ["bicycles", "motorcycles", "cats"])
check("...and the SHORT-OF-TARGET warning is logged once, naming kept and asked-for counts, with HEAD and TAIL",
      len(_short) == 1 and "kept 3 of the 5" in _short[0] and "truncated_list_keep_first=5" in _short[0]
      and "HEAD: " in _short[0] and "TAIL: " in _short[0])
check("...and the round's logs record kept / target", logs["truncated_kept"] == 3 and logs["truncated_target"] == 5)
_cap.msgs.clear()
P.get_vlm_output = fake_vlm(RUNAWAY, truncated=True)
hyps, logs = make().get_hypotheses(items, items)
check("a runaway with five complete items logs no SHORT-OF-TARGET warning",
      not any("SHORT OF TARGET" in m for m in _cap.msgs) and logs["truncated_kept"] == 5 and logs["truncated_target"] == 5)

SEVEN = "* a\n* b\n* c\n* d\n* e\n* f\n* g"
P.get_vlm_output = fake_vlm(SEVEN, truncated=False)
hyps, logs = make().get_hypotheses(items, items)
check("the arm, NOT truncated: inert -- all seven lines kept",
      hyps == ["a", "b", "c", "d", "e", "f", "g"])
check("...and logs say not truncated", logs["truncated"] is False)

P.get_vlm_output = fake_vlm(RUNAWAY, truncated=True)
check("without the key: the fail-fast default is untouched (raises)",
      raises(lambda: make(drop=("truncated_list_keep_first",)).get_hypotheses(items, items),
             V.TruncatedVLMOutputError))
check("...and the request asked for raise", calls[-1]["on_truncation"] == "raise")

P.get_vlm_output = fake_vlm(RUNAWAY, truncated=True)
hyps, _ = make({"truncated_list_keep_first": None, "allow_truncated": True},
               ).get_hypotheses(items, items)
check("allow_truncated alone keeps its old meaning (everything, for a re-ranker)",
      len(hyps) == len(RUNAWAY.splitlines()) and hyps[-1] == "people in retir")

for bad in (0, -1, True, "5", 2.0):
    check(f"a malformed key is refused ({bad!r})", raises(lambda: make({"truncated_list_keep_first": bad})))
check("the key beside allow_truncated is refused",
      raises(lambda: make({"allow_truncated": True})))


# ---- 4. main.py refuses the key on a proposer that does not implement it --------------------------
import main as M  # noqa: E402
M.check_truncated_list_keep_first({"truncated_list_keep_first": 5, "method": "VLMMultipleImageProposer"},
                                  P.VLMMultipleImageProposer)
check("main: accepted on VLMMultipleImageProposer", True)
for cls in (P.VLMProposer, P.LLMProposer, P.NullProposer):
    check(f"main: refused on {cls.__name__}",
          raises(lambda: M.check_truncated_list_keep_first(
              {"truncated_list_keep_first": 5, "method": cls.__name__}, cls)))
M.check_truncated_list_keep_first({"method": "VLMProposer"}, P.VLMProposer)
check("main: absent key is fine on any proposer", True)


# ---- 5. the shipped arm ---------------------------------------------------------------------------
check("arm: truncated_list_keep_first is 5 (VLM_SYSTEM_PROMPT_ZEROSHOT asks for five)",
      arm["proposer"].get("truncated_list_keep_first") == 5)
check("arm: the zero-shot prompt really does ask for 5",
      "Come up with 5 distinct concepts" in __import__("components.prompts", fromlist=["x"]).VLM_SYSTEM_PROMPT_ZEROSHOT)
check("arm: still NullRanker", arm["ranker"]["method"] == "NullRanker")
check("arm: allow_truncated NOT set (main.py refuses it with NullRanker)",
      not arm["proposer"].get("allow_truncated", False))
# Every Qwen3.8 image-based arm carries the key, with its family's count (VLM_SYSTEM_PROMPT asks for ten concepts,
# VLM_SYSTEM_PROMPT_ZEROSHOT for five); the Claude arm and every other proposer do not.
_ARMS = os.path.join(REPO, "configs", "arms")
_all = sorted(os.path.relpath(os.path.join(d, f), _ARMS) for d, _, fs in os.walk(_ARMS) for f in fs if f.endswith(".yaml"))
_cfg = {f: yaml.safe_load(open(os.path.join(_ARMS, f), encoding="utf-8")) for f in _all}
_with_key = sorted(f for f in _all if "truncated_list_keep_first" in _cfg[f]["proposer"])
_expected_keep = {f: (5 if "single_stage" in f else 10) for f in _all
                  if _cfg[f]["proposer"].get("method") == "VLMMultipleImageProposer" and _cfg[f]["proposer"].get("model") == "Qwen/Qwen3.8-27B"}
check(f"arm: exactly the {len(_expected_keep)} Qwen3.8 image-based arms carry the key, each with its family's count",
      len(_expected_keep) == 9 and set(_with_key) == set(_expected_keep)
      and all(_cfg[f]["proposer"]["truncated_list_keep_first"] == n for f, n in _expected_keep.items()))
check("arm: two_stage_image_based keeps the first 10 (VLM_SYSTEM_PROMPT asks for ten)",
      _cfg["two_stage_image_based.yaml"]["proposer"].get("truncated_list_keep_first") == 10)

import shutil  # noqa: E402
shutil.rmtree(_TMP, ignore_errors=True)
print(f"\n{len(PASSED)} checks passed")
