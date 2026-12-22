"""The paper's interpretation tier (several sampled candidate names per neuron + fidelity scoring) on IMAGE embeddings --
the selection-ablation arm selection_ablation/hypothesaes_images_fidelity_scoring.
Run: python tests/test_hypothesaes_image_tier3.py   (CPU only, no server, no model download)

What must hold, by RUNNING propose() in images mode against fakes (embedder, SAE, and get_vlm_output itself):
  * the arm is hypothesaes_images + n_candidate_interpretations: 3 + n_scoring_examples: 200, nothing else;
  * naming: three SAMPLED calls per neuron (greedy off, interpret_temperature 0.7, three consecutive per-request seeds)
    over the SAME 10 + 10 images with the autointerp prompts; the first bullet of each is a candidate;
  * fidelity: every (candidate, image) pair of the neuron's 10 top-activating + 10 silent images (n_scoring_examples 20
    here) is annotated by ONE greedy single-image VLM call with the image-form annotate prompt, 64-token budget, through
    get_vlm_output; upstream's F1 picks the candidate; unparseable answers count as No and are counted;
  * the B-facing neuron is inverted as before; candidates, per-sample bullets, fidelity and the choice are logged;
  * n_scoring_examples: 0 takes the first candidate without annotating; the naming window applies;
  * get_vlm_output's temperature / seed arguments leave every other payload and key untouched.
"""
import os
import sys
import types

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import yaml  # noqa: E402
import hypothesaes.adiff_proposer as AP  # noqa: E402
import components.embedders as KE  # noqa: E402
import components.embedding_cache as KC  # noqa: E402
import serve.utils_vlm as uv  # noqa: E402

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


ARMS = os.path.join(REPO, "configs", "arms")
_arm = lambda s: yaml.safe_load(open(os.path.join(ARMS, f"{s}.yaml")))  # noqa: E731

# ---- 1. the arm ----------------------------------------------------------------------------------------------------
P, T = _arm("hypothesaes_images"), _arm("selection_ablation/hypothesaes_images_fidelity_scoring")
want = {k: (dict(v) if isinstance(v, dict) else v) for k, v in P.items()}
want["proposer"] = {**P["proposer"], "n_candidate_interpretations": 3, "n_scoring_examples": 200}
check("hypothesaes_images_fidelity_scoring == hypothesaes_images + n_candidate_interpretations: 3 + n_scoring_examples: 200", T == want)
check("the arm's models are the parent's: Qwen3.8 names and annotates, DINOv3 ViT-L/16 embeds, NullRanker",
      T["proposer"]["model"] == "Qwen/Qwen3.8-27B" == T["proposer"]["annotator_model"]
      and T["proposer"]["embedding"]["model"] == "dinov3_vitl16" and T["ranker"]["method"] == "NullRanker")

# ---- 2. get_vlm_output's new arguments ------------------------------------------------------------------------------
MVL = "Qwen/Qwen3-VL-30B-A3B-Instruct"
check("vlm_extra_args without temperature / seed sends neither key",
      uv.vlm_extra_args(MVL) == {"max_tokens": 2048, "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}})
ea = uv.vlm_extra_args(MVL, temperature=0.7, sampling_seed=11)
check("...with them the payload carries temperature and seed", ea["temperature"] == 0.7 and ea["seed"] == 11)
check("...temperature with greedy is refused", raises(lambda: uv.vlm_extra_args(MVL, greedy=True, temperature=0.7), "exclusive"))
k0, k1, k2 = (uv.vlm_cache_key(["/x/a.jpg"], "p", MVL, sampling_seed=s) for s in (None, 1, 2))
check("...the cache key tells the seeds apart", len({k0, k1, k2}) == 3 and '"seed": 1' in k1 and "seed" not in k0)

# ---- fakes ----------------------------------------------------------------------------------------------------------
D = 6
NA = NB = 24
A = [{"path": f"/img/a{i}.jpg"} for i in range(NA)]
B = [{"path": f"/img/b{i}.jpg"} for i in range(NB)]


class FakeEmbedder:
    name = "fake"
    cache_id = {"method": "fake"}

    def release(self):
        pass


class FakeCache:
    def __init__(self, enabled=True, store_dtype="float32"):
        pass

    def get_or_compute(self, paths, embedder):
        return types.SimpleNamespace(vectors=np.full((len(paths), D), 2.0, dtype=np.float32))


def planted():
    Z = np.zeros((NA + NB, 4), dtype=np.float32)
    Z[:NA, 0] = np.linspace(1.0, 2.0, NA)        # A-facing
    Z[NA:, 1] = np.linspace(1.0, 2.0, NB)        # B-facing
    Z[:, 2] = 1.0                                # everywhere (p = 1, never selected)
    return Z                                     # 3 dead


class FakeSAE:
    def get_activations(self, X, show_progress=False):
        return planted()


VLM_CALLS = []
UNPARSEABLE_THIRD = True


def fake_get_vlm_output(images, prompt, model, hostname, **kw):
    """The VLM at both seams. Naming (10 + 10 images, a sampling seed): the candidate text names the targets' group and the
    seed. Annotation (one image, PROPERTY in prompt3): candidate k = seed - base answers always Yes (k 0), Yes iff the
    image is in the candidate's group (k 1, the faithful one), or 'Maybe' / No (k 2)."""
    VLM_CALLS.append({"images": list(images), "prompt": prompt, "model": model, **kw})
    grp = "A" if images[0].startswith("/img/a") else "B"
    if str(kw.get("prompt3", "")).startswith('PROPERTY: "'):
        concept = kw["prompt3"].split('"')[1]
        cgrp, tag = concept.split("-concept-s")
        base = min(c["sampling_seed"] for c in VLM_CALLS if "sampling_seed" in c)
        k = int(tag) - base
        if k == 0:
            return "Yes. It always does."
        if k == 1:
            return "Yes. The image shows it." if grp == cgrp else "No. The image does not show it."
        return "Maybe." if UNPARSEABLE_THIRD else "No. Never."
    return f"* {grp}-concept-s{kw['sampling_seed']}\n* alt-{kw['sampling_seed']}"


AP.get_vlm_output = fake_get_vlm_output
AP.train_sae = lambda embeddings, M, K, **kw: FakeSAE()
AP.invert_hypothesis_direction = lambda texts, model, host: ([f"NOT {t}" for t in texts], [{"in": t} for t in texts])
AP.normalize_hypothesis_register = lambda texts, model, host: (list(texts), [{"rewritten": t} for t in texts])
AP.HypotheSAEsProposer.visualize = lambda self, a, b: None
KE.make_embedder = lambda cfg, clip_hostname="localhost": FakeEmbedder()
KC.EmbeddingCache = FakeCache

EMB = {"method": "hf_clip", "model": "fake/clip", "pooling": "projected_cls", "preprocessing": {"resize": "letterbox", "size": 336}}
BASE = {"model": "fake/vlm", "annotator_model": "fake/annotator", "captioner": {"model": "fake/vlm", "prompt": "CAPTIONING_PROMPT"},
        "context_mode": "no_context", "num_hypotheses": 10, "paper_faithful": False, "input_modality": "images", "embedding": EMB,
        "n_candidate_interpretations": 3, "n_scoring_examples": 20,
        "selection": {"method": "fisher_bh", "direction": "marginal", "invert_negatives": True, "num_hypotheses": 10,
                      "rank_by": "p", "gate": False}}


def make(**over):
    return AP.HypotheSAEsProposer({**BASE, **over}, np.random.default_rng(0))


# ---- 3. validation --------------------------------------------------------------------------------------------------
p = make()
check("images + 3 candidates constructs; the annotation budget defaults to 64 tokens", p.image_annotation_max_tokens == 64)
check("n_candidate_interpretations < 1 is refused", raises(lambda: make(n_candidate_interpretations=0), ">= 1"))

# ---- 4. propose() end to end ----------------------------------------------------------------------------------------
VLM_CALLS.clear()
hyps, logs, _ = p.propose(list(A), list(B))
import pandas as _pd  # noqa: E402
import wandb as _wandb  # noqa: E402
_wandb.Table(dataframe=_pd.DataFrame(logs))     # raises on nested fields whose type differs between rows
check("the proposer's logs build a wandb Table: every nested field has the same shape in every row (fidelity = a list of uniform records)",
      all(isinstance(r["image_interpretation"]["fidelity"], list) for r in logs if r["image_interpretation"] and "fidelity" in r["image_interpretation"]))
naming = [c for c in VLM_CALLS if "sampling_seed" in c]
annot = [c for c in VLM_CALLS if "sampling_seed" not in c]
check("two neurons selected, three sampled namings each: greedy off, temperature 0.7, 10 + 10 images, partial on truncation",
      len(naming) == 6 and all(c["greedy"] is False and c["temperature"] == 0.7 and len(c["images"]) == 10 and len(c["images2"]) == 10
                               and c["on_truncation"] == "partial" and c["model"] == "fake/vlm" for c in naming))
by_target = {}
for c in naming:
    by_target.setdefault(tuple(c["images"]), []).append(c)
check("the three candidates of a neuron see the SAME images and carry three consecutive request seeds",
      len(by_target) == 2 and all(len(v) == 3 and len({tuple(x["images2"]) for x in v}) == 1
                                  and sorted(x["sampling_seed"] for x in v) == list(range(min(x["sampling_seed"] for x in v),
                                                                                           min(x["sampling_seed"] for x in v) + 3))
                                  for v in by_target.values()))
check("the naming prompts are the autointerp set",
      all(c["system_prompt"] == p.image_prompts["system_prompt"] and c["prompt"] == p.image_prompts["prompt1"]
          and c["prompt2"] == p.image_prompts["prompt2"] and c["prompt3"] == p.image_prompts["prompt3"] for c in naming))
check("fidelity: 3 candidates x (10 + 10) images per neuron = 120 greedy single-image calls to the annotator model, 64 tokens, partial",
      len(annot) == 120 and all(c["greedy"] is True and c["max_tokens"] == 64 and len(c["images"]) == 1 and c["on_truncation"] == "partial"
                                and c["prompt"] == AP.IMAGE_ANNOTATION_INSTRUCTION and c["model"] == "fake/annotator"
                                and "temperature" not in c for c in annot))
base = min(c["sampling_seed"] for c in naming)
by_neuron = {l["neuron_idx"]: l for l in logs}
check("the candidate with the best F1 (k = 1) wins for both neurons",
      by_neuron[0]["interpretation"] == f"A-concept-s{base + 1}" and by_neuron[1]["interpretation"] == f"B-concept-s{base + 1}")
check("the B-facing neuron is inverted as before", by_neuron[1]["hypothesis"] == f"NOT B-concept-s{base + 1}"
      and sorted(h["hypothesis"] for h in hyps) == sorted([f"A-concept-s{base + 1}", f"NOT B-concept-s{base + 1}"]))
ii = by_neuron[0]["image_interpretation"]
fid = {r["candidate"]: r for r in ii["fidelity"]}      # a list of uniform records (wandb Table typing)
check("the fidelity record: F1 1.0 (k 1), 0.667 (k 0: all Yes), 0.0 (k 2: unparseable -> No); 10 positives + 10 negatives; metric f1",
      abs(fid[f"A-concept-s{base + 1}"]["f1"] - 1.0) < 1e-9 and abs(fid[f"A-concept-s{base}"]["f1"] - 2 / 3) < 1e-9
      and fid[f"A-concept-s{base + 2}"]["f1"] == 0.0 and abs(fid[f"A-concept-s{base}"]["precision"] - 0.5) < 1e-9
      and ii["scoring"] == {"n_positive": 10, "n_negative": 10, "metric": "f1"})
check("...candidates, per-sample bullets, raw outputs and the chosen one are logged",
      ii["candidates"] == [f"A-concept-s{base + k}" for k in range(3)] and ii["samples"] == [[f"A-concept-s{base + k}", f"alt-{base + k}"] for k in range(3)]
      and ii["chosen"] == f"A-concept-s{base + 1}" and ii["raw_output"] == ii["raw_outputs"][1] and len(ii["target_paths"]) == 10)
shown = {c["images"][0] for c in annot if c["prompt3"] == AP.IMAGE_ANNOTATION_QUESTION.format(hypothesis=f"A-concept-s{base + 1}")}
check("neuron 0's scoring images are its 10 top-activating (A) and 10 silent (B) images",
      len(shown) == 20 and sum(s.startswith("/img/a") for s in shown) == 10 and sum(s.startswith("/img/b") for s in shown) == 10
      and all(f"/img/a{i}.jpg" in shown for i in range(NA - 10, NA)))
check("unparseable annotator answers are counted", p._image_fidelity_cost["calls"] == 120 and p._image_fidelity_cost["unparsed"] == 40)
check("per-image native scores still align with the datasets (24 + 24), negated for the inverted neuron",
      all(len(h["scores1"]) == 24 and len(h["scores2"]) == 24 for h in hyps)
      and max(h["scores2"] for h in hyps if h["hypothesis"].startswith("NOT"))[0] <= 0)

# ---- 5. variants -----------------------------------------------------------------------------------------------------
VLM_CALLS.clear()
_, logs0, _ = make(n_scoring_examples=0).propose(list(A), list(B))
check("n_scoring_examples: 0 skips the annotation and takes the first candidate",
      not [c for c in VLM_CALLS if "sampling_seed" not in c] and
      logs0[0]["interpretation"].endswith(f"s{min(c['sampling_seed'] for c in VLM_CALLS)}")
      and logs0[0]["image_interpretation"]["fidelity"] == [] and logs0[0]["image_interpretation"]["scoring"] is None)
VLM_CALLS.clear()
d = make(interpret_temperature=1.0)._image_describer(10, candidate=2, seed=5)
d._call(["/img/a0.jpg"], ["/img/b0.jpg"])
check("interpret_temperature overrides the sampling temperature; the request seed is run seed + candidate",
      VLM_CALLS[-1]["temperature"] == 1.0 and VLM_CALLS[-1]["sampling_seed"] == 7 and VLM_CALLS[-1]["greedy"] is False)
check("without describer_max_tokens the naming request carries no max_tokens", "max_tokens" not in VLM_CALLS[-1])
VLM_CALLS.clear()
pb = make(describer_max_tokens=512)
pb._image_describer(10, candidate=0, seed=5)._call(["/img/a0.jpg"], ["/img/b0.jpg"])
check("describer_max_tokens 512 reaches the sampled naming call and the greedy describer alike",
      VLM_CALLS[-1]["max_tokens"] == 512 and pb._image_describer(10).max_tokens == 512 and make()._image_describer(10).max_tokens is None)
check("describer_max_tokens is validated", raises(lambda: make(describer_max_tokens=0), "describer_max_tokens") and raises(lambda: make(describer_max_tokens="512"), "describer_max_tokens"))
VLM_CALLS.clear()
hyps_w, logs_w, _ = make(downstream={"ranker_method": "NullRanker", "ranker_sort_key": None, "evaluator_method": "LLMEvaluator",
                                     "evaluator_n_hypotheses": 1}).propose(list(A), list(B))
check("under a naming window of 1 only the first neuron is named and scored: 3 naming calls, 60 annotations, one hypothesis",
      len([c for c in VLM_CALLS if "sampling_seed" in c]) == 3 and len([c for c in VLM_CALLS if "sampling_seed" not in c]) == 60
      and len(hyps_w) == 1 and logs_w[0]["naming"]["n_named"] == 1 and [u["neuron_idx"] for u in logs_w[0]["naming"]["unnamed"]] == [1])

print(f"\nOK {len(PASSED)} checks passed")
