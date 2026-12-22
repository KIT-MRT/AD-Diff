"""VisDiff's VLMRanker and LLMRanker (not used in the paper) run through the ranker interface.

Run: python tests/test_vlm_llm_rankers.py   (CPU only, no server: the VLM and LLM calls are stubbed)

What must hold:
  * both take the base class's score_hypothesis(hypothesis, dataset, set1), accept string and dict hypotheses, and rank
    through rerank_hypotheses() and main.rank();
  * VLMRanker asks VisDiff's question per image with ranker.model at the VLM endpoint; LLMRanker captions every image ONCE
    per rerank with caption_dataset's requests (the caption-based proposers' requests for the same captioner block,
    context_mode and patch flag) and asks VisDiff's yes/no prompt with ranker.model at the approach's LLM endpoint;
  * a yes is 1, a no 0, anything else is left out; a group without a single yes or no is an error;
  * LLMRanker refuses a missing ranker.captioner; the input items are not modified;
  * the sweep driver reports the servers they need for the rank stage.
"""
import os
import sys
import tempfile
import threading

os.environ.setdefault("WANDB_MODE", "offline")
os.environ.setdefault("WANDB_SILENT", "true")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)
os.environ["AD_DIFF_USE_CACHE"] = "0"   # every model call is stubbed: no cache is opened (none appears under cache/)
import numpy as np  # noqa: E402
import yaml  # noqa: E402

import components.ranker as R  # noqa: E402
import components.proposer as P  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


def raises(fn, needle=None):
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        return needle is None or needle in str(e)
    return False


N = 40
D1 = [{"path": f"a{i}.jpg", "group_name": "A"} for i in range(N)]   # every A image shows a red car
D2 = [{"path": f"b{i}.jpg", "group_name": "B"} for i in range(N)]
LOCK = threading.Lock()
VLM_CALLS, LLM_CALLS = [], []


def fake_vlm(images, prompt, model, hostname, **kw):
    with LOCK:
        VLM_CALLS.append({"images": images, "prompt": prompt, "model": model, "hostname": hostname, **kw})
    path = images if isinstance(images, str) else images[0]
    if prompt.startswith("Does this image contain"):                        # VLMRanker
        if path == "a0.jpg":
            return "Unclear."                                                # neither yes nor no: left out
        if "nothing at all" in prompt:
            return "maybe"
        return "Yes." if ("red car" in prompt and path.startswith("a")) else "No."
    return f"a red car on a road\n(image {path})" if path.startswith("a") else f"an empty road (image {path})"   # captioner


def fake_llm(prompt, model, vllm_hostname, **kw):
    with LOCK:
        LLM_CALLS.append({"prompt": prompt, "model": model, "hostname": vllm_hostname})
    caption = prompt.split('Given the caption "', 1)[1].split('" and the concept', 1)[0]
    concept = prompt.split('and the concept "', 1)[1].split('"', 1)[0]
    if concept == "nothing at all":
        return "unsure", ""
    return ("yes" if (concept == "red car" and "red car" in caption) else "no"), ""


R.get_vlm_output = fake_vlm
R.get_llm_output = fake_llm
P.get_vlm_output = fake_vlm
HOSTS = {"vlm_hostname": "vlmhost:8000", "proposer_llm_hostname": "llmhost:8001", "clip_hostname": "cliphost:8090",
         "eval_llm_hostname": "judgehost:8002"}
HYPS = ["blue car", {"hypothesis": "red car", "source": "proposer"}]

# ---- 1. VLMRanker -------------------------------------------------------------------------------------------------------
vr = R.VLMRanker({"method": "VLMRanker", "model": "Qwen/Qwen3.8-27B", "sort_key": "auroc", "sort_descending": True,
                  **HOSTS}, np.random.default_rng(0))
scores = vr.score_hypothesis("red car", D1, set1=True)
check("VLMRanker.score_hypothesis takes set1 (the base class's signature)", isinstance(scores, list))
check("an answer that is neither yes nor no is left out", len(scores) == N - 1 and set(scores) == {1})
VLM_CALLS.clear()
rows = vr.rerank_hypotheses(list(HYPS), D1, D2)
check("VLMRanker ranks string and dict hypotheses", [r["hypothesis"] for r in rows] == ["red car", "blue car"])
check("...the planted concept scores AUROC 1, the absent one 0.5",
      rows[0]["auroc"] == 1.0 and rows[1]["auroc"] == 0.5)
check("...a dict hypothesis's metadata reaches the scored row", rows[0].get("source") == "proposer")
check("one VisDiff question per image, hypothesis and group",
      len(VLM_CALLS) == 2 * 2 * N and {c["prompt"] for c in VLM_CALLS} == {"Does this image contain red car?",
                                                                            "Does this image contain blue car?"})
check("...with ranker.model at the VLM endpoint",
      {(c["model"], c["hostname"]) for c in VLM_CALLS} == {("Qwen/Qwen3.8-27B", "vlmhost:8000")})
VLM_CALLS.clear()
vr.score_hypothesis("red car and road", D1[1:3], set1=True)
check("VisDiff's question drops 'and '", {c["prompt"] for c in VLM_CALLS} == {"Does this image contain red car road?"})
check("a group without a single yes or no is an error",
      raises(lambda: vr.score_hypothesis("nothing at all", D2, set1=False), "none of the 40 answers"))
check("ranker.max_workers is validated", raises(lambda: R.VLMRanker({"max_workers": 0}, np.random.default_rng(0)), "max_workers"))

# ---- 2. LLMRanker -------------------------------------------------------------------------------------------------------
CAPTIONER = {"model": "Qwen/Qwen3.8-27B", "prompt": "CAPTIONING_PROMPT", "max_tokens": 1024}
check("LLMRanker refuses a missing ranker.captioner",
      raises(lambda: R.LLMRanker({"method": "LLMRanker", "model": "m"}, np.random.default_rng(0)), "ranker.captioner")
      and raises(lambda: R.LLMRanker({"captioner": {"model": "m"}}, np.random.default_rng(0)), "ranker.captioner"))


def llm_ranker(**over):
    args = {"method": "LLMRanker", "model": "Qwen/Qwen3.8-27B", "captioner": CAPTIONER, "sort_key": "auroc",
            "sort_descending": True, "context_mode": "red_bbox", "context_mode_is_benchmark_patch": True, **HOSTS, **over}
    return R.LLMRanker(args, np.random.default_rng(0))


VLM_CALLS.clear(); LLM_CALLS.clear()
d1, d2 = [dict(it) for it in D1], [dict(it) for it in D2]
rows = llm_ranker().rerank_hypotheses(list(HYPS), d1, d2)
check("LLMRanker ranks string and dict hypotheses", [r["hypothesis"] for r in rows] == ["red car", "blue car"]
      and rows[0]["auroc"] == 1.0 and rows[1]["auroc"] == 0.5 and rows[0].get("source") == "proposer")
check("every image is captioned ONCE per rerank, not once per hypothesis", len(VLM_CALLS) == 2 * N)
want = P.caption_requests([dict(it) for it in D1 + D2], CAPTIONER, "red_bbox", True)
got = sorted(VLM_CALLS, key=lambda c: (c["images"][0], int(c["images"][1:].split(".")[0])))
want = sorted(want, key=lambda c: (c["images"][0], int(c["images"][1:].split(".")[0])))
check("...with caption_dataset's requests (the caption-based proposers' prompt, model and decoding)",
      all({k: v for k, v in g.items() if k != "hostname"} == w for g, w in zip(got, want))
      and {c["hostname"] for c in VLM_CALLS} == {"vlmhost:8000"})
check("one LLM question per caption and hypothesis, at the approach's LLM endpoint with ranker.model",
      len(LLM_CALLS) == 2 * 2 * N and {(c["model"], c["hostname"]) for c in LLM_CALLS} == {("Qwen/Qwen3.8-27B", "llmhost:8001")})
check("...VisDiff's prompt on the caption with its line breaks folded",
      R._llm_ranker_prompt("a red car on a road (image a3.jpg)", "red car") in {c["prompt"] for c in LLM_CALLS})
check("the input items are not modified", d1 == D1 and d2 == D2)
VLM_CALLS.clear()
llm_ranker(context_mode_is_benchmark_patch=False).prepare(D1[:2], D2[:2])
full = P.caption_requests([dict(D1[0])], CAPTIONER, "red_bbox", False)[0]["prompt"]
check("context_mode_is_benchmark_patch False captions with the full-image prompt",
      {c["prompt"] for c in VLM_CALLS} == {full} and full != want[0]["prompt"])
check("a group without a single yes or no is an error",
      raises(lambda: llm_ranker().rerank_hypotheses(["nothing at all"], D1[:3], D2[:3]), "none of the 3 answers"))

# ---- 3. main.rank -------------------------------------------------------------------------------------------------------
import main as M  # noqa: E402
from components import difference_modes as DM  # noqa: E402


def run_rank(ranker, patch):
    args = {"ranker": {**ranker, "rng": np.random.default_rng(0)}, "hostnames": dict(HOSTS), "wandb": False, "proposer": {},
            "context_mode": "red_bbox", "context_mode_is_benchmark_patch": patch, DM.MODE_KEY: "single",
            DM.ARM_MODES_KEY: ["single"]}
    return M.rank(args, list(HYPS), D1, D2, ["red car", "empty road"], plots="store")


ranked, _ = run_rank({"method": "VLMRanker", "model": "Qwen/Qwen3.8-27B", "sort_key": "auroc", "sort_descending": True}, True)
check("main.rank runs VLMRanker", ranked == ["red car", "blue car"])
VLM_CALLS.clear()
ranked, _ = run_rank({"method": "LLMRanker", "model": "Qwen/Qwen3.8-27B", "captioner": CAPTIONER, "sort_key": "auroc",
                      "sort_descending": True}, False)
check("main.rank runs LLMRanker", ranked == ["red car", "blue car"])
check("...and hands it the run's context_mode and patch flag",
      {c["prompt"] for c in VLM_CALLS} == {full})

# ---- 4. the sweep driver's server roles ---------------------------------------------------------------------------------
from sweeps import sweep_driver as SD  # noqa: E402

arm = yaml.safe_load(open(os.path.join(REPO, "configs/arms/two_stage_caption_based.yaml")))
with tempfile.TemporaryDirectory() as tmp:
    def roles(method):
        a = dict(arm, ranker={**arm["ranker"], "method": method})
        path = os.path.join(tmp, f"{method}.yaml")
        with open(path, "w") as f:
            yaml.safe_dump(a, f)
        return SD.roles_for(path, "rank")
    check("rank-stage roles: CLIPRanker -> clip, VLMRanker -> vlm, LLMRanker -> vlm + proposer-llm",
          roles("CLIPRanker") == ["clip"] and roles("VLMRanker") == ["vlm"]
          and roles("LLMRanker") == ["vlm", "proposer-llm"] and roles("NullRanker") == [])

print(f"OK {len(PASSED)} checks passed")
