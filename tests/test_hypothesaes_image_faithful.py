"""HypotheSAEs METHOD-FAITHFUL on image embeddings: `paper_faithful: true` with `input_modality: images` -- the
published pipeline (native lasso selection, three sampled candidate names per neuron, fidelity scoring, percentile-bin
examples, upstream's interpretation prompt in image form) on images; and the paper's selection-ablation arms that use its
parts (percentile-bin naming examples, fidelity scoring).
Run: python tests/test_hypothesaes_image_faithful.py   (CPU only, no server, no model download)

What must hold, by RUNNING propose() in images mode against fakes (embedder, SAE and get_vlm_output) and upstream's real
selection and sampling functions:
  * the percentile-bins selection-ablation image arm is hypothesaes_images + exactly that key (the fidelity-scoring arm:
    tests/test_hypothesaes_image_tier3.py);
  * paper_faithful in images mode resolves to: native lasso selection, 3 candidates, 200 scoring examples, percentile-bin image
    sampling ((80, 100), (0, 10)), upstream's interpretation prompt in image form; without the flag the defaults are top_zero /
    the autointerp prompt set;
  * the native path selects the A-facing neuron and DROPS the B-facing one (no inversion);
  * each of the 3 sampled namings of a neuron shows its OWN draw: upstream's sample_percentile_bins over the images seeded
    run seed + candidate (high bin = top 20 % of the positive activations, weak bin = bottom decile of them), with upstream's
    prompt in image form (one user turn, no system prompt), upstream's answer grammar, parsed by upstream's parser;
  * fidelity is the image scorer (top-activating vs silent, greedy annotator); the best F1 wins; logs record the form and
    every candidate's images; a cut / empty naming answer fails fast; the percentile regions draw nothing from the run rng;
  * the prompt's text replacements fail loudly if upstream's template changes.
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
from hypothesaes.interpret_neurons import sample_percentile_bins  # noqa: E402
from components.describers import sample_region_images  # noqa: E402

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
check("the submodule under test is this clone's", AP.__file__.startswith(os.path.join(REPO, "external", "HypotheSAEs")))

# ---- 1. the paper arms built on this machinery ---------------------------------------------------------------------------
IMG = _arm("hypothesaes_images")
_rest = lambda a: {k: v for k, v in a.items() if k != "proposer"}  # noqa: E731
for stem, extra in (("selection_ablation/hypothesaes_images_percentile_bins", {"image_example_sampling": "percentile_bins"}),):
    arm = _arm(stem)
    check(f"{stem} == hypothesaes_images + exactly {sorted(extra)}",
          _rest(arm) == _rest(IMG) and arm["proposer"] == {**IMG["proposer"], **extra})
check("...it does not set paper_faithful (it keeps the shared selection block and the autointerp prompt)",
      IMG["proposer"]["paper_faithful"] is False and "selection" in IMG["proposer"])

# ---- fakes --------------------------------------------------------------------------------------------------------------
D = 6
NA = NB = 120
A = [{"path": f"/img/a{i:03d}.jpg"} for i in range(NA)]
B = [{"path": f"/img/b{i:03d}.jpg"} for i in range(NB)]
PATHS = [x["path"] for x in A + B]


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
    Z[:NA, 0] = np.linspace(1.0, 2.0, NA)            # A-facing: every A image, strongly
    Z[NA:NA + 20, 0] = np.linspace(0.05, 0.3, 20)    # ...and 20 B images weakly: the weak bin holds them
    Z[NA:, 1] = np.linspace(1.0, 2.0, NB)            # B-facing
    Z[::2, 2] = 1.0                                  # unrelated to the groups
    return Z                                         # column 3 dead


class FakeSAE:
    def get_activations(self, X, show_progress=False):
        return planted()


VLM_CALLS = []
NAMING_ANSWER = None      # None = the well-formed answer; a string = answer that verbatim


def fake_get_vlm_output(images, prompt, model, hostname, **kw):
    """Naming (2 image lists): upstream's answer format, `- "<group of the first positive>-concept-s<seed>"`. Annotation (one
    image, PROPERTY in prompt3): candidate k = seed - base answers Yes always (k 0), Yes iff the image is in the candidate's
    group (k 1), No always (k 2)."""
    VLM_CALLS.append({"images": list(images), "prompt": prompt, "model": model, **kw})
    grp = "A" if images[0].startswith("/img/a") else "B"
    if str(kw.get("prompt3", "")).startswith('PROPERTY: "'):
        concept = kw["prompt3"].split('"')[1]
        cgrp, tag = concept.split("-concept-s")
        base = min(c["sampling_seed"] for c in VLM_CALLS if c.get("sampling_seed") is not None)
        k = int(tag) - base
        if k == 0:
            return "Yes. It always does."
        if k == 1:
            return "Yes. The image shows it." if grp == cgrp else "No. The image does not show it."
        return "No. Never."
    if NAMING_ANSWER is not None:
        return NAMING_ANSWER
    return f'- "{grp}-concept-s{kw.get("sampling_seed")}"'


AP.get_vlm_output = fake_get_vlm_output
import components.describers as KD  # noqa: E402
KD.get_vlm_output = fake_get_vlm_output     # the greedy (one-candidate) describer calls the describer module's own import
AP.train_sae = lambda embeddings, M, K, **kw: FakeSAE()
AP.invert_hypothesis_direction = lambda texts, model, host: ([f"NOT {t}" for t in texts], [{"in": t} for t in texts])
AP.normalize_hypothesis_register = lambda texts, model, host: (list(texts), [{"rewritten": t} for t in texts])
AP.HypotheSAEsProposer.visualize = lambda self, a, b: None
KE.make_embedder = lambda cfg, clip_hostname="localhost": FakeEmbedder()
KC.EmbeddingCache = FakeCache

EMB = {"method": "hf_clip", "model": "fake/clip", "pooling": "projected_cls", "preprocessing": {"resize": "letterbox", "size": 336}}
FAITHFUL = {"model": "fake/vlm", "annotator_model": "fake/annotator", "captioner": {"model": "fake/vlm", "prompt": "CAPTIONING_PROMPT"},
            "context_mode": "no_context", "num_hypotheses": 20, "paper_faithful": True, "input_modality": "images",
            "embedding": EMB, "sae_cache": False}


def make(**over):
    return AP.HypotheSAEsProposer({**FAITHFUL, **over}, np.random.default_rng(0))


# ---- 2. resolution and refusals ---------------------------------------------------------------------------------------------
p = make()
check("paper_faithful in images mode constructs", p.input_modality == "images")
check("...and resolves the paper's switches: lasso, 3 candidates, 200 scoring examples, percentile bins, upstream prompt",
      p._setting("selection_method", "separation_score", "lasso") == "lasso" and p._setting("n_candidate_interpretations", 1, 3) == 3
      and p._setting("n_scoring_examples", 100, 200) == 200 and p.image_example_sampling == "percentile_bins"
      and p.image_interpretation_prompt == "upstream" and p.image_percentiles == ((80.0, 100.0), (0.0, 10.0)) and p.selection is None)
check("...its naming prompts are upstream's in image form: one user turn, no system prompt",
      p.image_prompts == AP.upstream_image_interpret_prompts("no_context", True) and p.image_prompts["system_prompt"] is None
      and p.image_prompts["prompt1"].startswith("You are a machine learning researcher who has trained a neural network on an image dataset.")
      and p.image_prompts["prompt1"].endswith("POSITIVE SAMPLES:\n----------------")
      and "These images are tight crops around a single object" in p.image_prompts["prompt1"]
      and "NEGATIVE SAMPLES:" in p.image_prompts["prompt2"]
      and 'Please suggest exactly one feature, starting with "-" and surrounded by quotes "".' in p.image_prompts["prompt3"]
      and "caption" not in p.image_prompts["prompt1"].lower() and "text dataset" not in p.image_prompts["prompt1"])
d0 = make(paper_faithful=False, n_candidate_interpretations=3, n_scoring_examples=20,
          selection={"method": "fisher_bh", "direction": "marginal", "invert_negatives": True, "num_hypotheses": 10})
check("without the flag: top_zero sampling and the autointerp prompt set (the defaults)",
      d0.image_example_sampling == "top_zero" and d0.image_interpretation_prompt == "autointerp" and d0.image_percentiles is None
      and d0.image_prompts["system_prompt"].strip().startswith("You are an expert data scientist"))
check("an explicit value beats paper_faithful (top_zero + autointerp on a faithful arm)",
      make(image_example_sampling="top_zero", image_interpretation_prompt="autointerp").image_example_sampling == "top_zero")
check("unknown values are refused", raises(lambda: make(image_example_sampling="random"), "image_example_sampling")
      and raises(lambda: make(image_interpretation_prompt="paper"), "image_interpretation_prompt"))
check("bad percentile bins are refused", raises(lambda: make(high_percentile=[90, 80]), "high_percentile")
      and raises(lambda: make(low_percentile=[0, 10, 20]), "low_percentile"))
check("a changed upstream template fails loudly instead of drifting",
      raises(lambda: AP._replace_once("abc", (("x", "y"),), "t"), "exactly once"))

# ---- 3. propose() end to end ------------------------------------------------------------------------------------------------
VLM_CALLS.clear()
p = make(n_scoring_examples=20)
hyps, logs, _ = p.propose(list(A), list(B))
import pandas as _pd  # noqa: E402
import wandb as _wandb  # noqa: E402
_wandb.Table(dataframe=_pd.DataFrame(logs))
check("the logs build a wandb Table", True)
naming = [c for c in VLM_CALLS if "images2" in c]
annot = [c for c in VLM_CALLS if "images2" not in c]
by_neuron = {l["neuron_idx"]: l for l in logs}
check("native selection: the A-facing neuron is kept, the B-facing one DROPPED (not inverted), no selection summary",
      0 in by_neuron and 1 not in by_neuron and not any(h["hypothesis"].startswith("NOT") for h in hyps)
      and all(l.get("selection_summary") in (None, {}) for l in logs))
n_sel = len(logs)
check("three sampled namings per named neuron: greedy off, temperature 0.7, three consecutive request seeds",
      len(naming) == 3 * n_sel and all(c["greedy"] is False and c["temperature"] == 0.7 for c in naming))
base = min(c["sampling_seed"] for c in naming)
run_seed = base            # the request seed of candidate k is run seed + k, and so is the seed of its draw
acts = planted()
pos = np.flatnonzero(acts[:, 0] > 0)
hi_set = {PATHS[i] for i in pos[acts[pos, 0] >= np.percentile(acts[pos, 0], 80)]}
lo_set = {PATHS[i] for i in pos[acts[pos, 0] <= np.percentile(acts[pos, 0], 10)]}
# neuron 0's three namings: the calls whose positives lie in its high bin (the other selected neuron fires on even indices of
# both groups at one value, so its draws are spread over all of them); calls run in threads, so order them by request seed
c0 = sorted((c for c in naming if set(c["images"]) <= hi_set), key=lambda c: c["sampling_seed"])
check("...with upstream's prompt in image form, no system prompt, upstream's answer grammar",
      all(c["prompt"] == p.image_prompts["prompt1"] and c["prompt2"] == p.image_prompts["prompt2"]
          and c["prompt3"] == p.image_prompts["prompt3"] and c["system_prompt"] is None
          and c["structured_output"] == AP.UPSTREAM_IMAGE_INTERPRET_STRUCTURED_OUTPUT for c in naming))
check("neuron 0 has exactly three namings, one per request seed", [c["sampling_seed"] for c in c0] == [base, base + 1, base + 2])
ok_draw, distinct = True, set()
for k, c in enumerate(c0):
    ex = sample_percentile_bins(texts=list(range(NA + NB)), activations=acts, neuron_idx=0, n_examples=20, high_percentile=(80, 100),
                                low_percentile=(0, 10), random_seed=run_seed + k)
    ok_draw &= c["images"] == [PATHS[i] for i in sorted(ex["positive_texts"])]
    ok_draw &= c["images2"] == [PATHS[i] for i in sorted(ex["negative_texts"])]
    distinct.add((tuple(c["images"]), tuple(c["images2"])))
check("each candidate's images are upstream's sample_percentile_bins draw over the images, seeded run seed + candidate", ok_draw)
check("...so the three candidates see three DIFFERENT draws of 10 + 10 images", len(distinct) == 3
      and all(len(c["images"]) == 10 and len(c["images2"]) == 10 for c in c0))
check("...positives from the top 20 % of the POSITIVE activations, negatives from their bottom decile (weak, not silent)",
      all(set(c["images"]) <= hi_set and set(c["images2"]) <= lo_set for c in c0)
      and all(acts[PATHS.index(x), 0] > 0 for c in c0 for x in c["images2"]))
from hypothesaes.interpret_neurons import sample_top_zero  # noqa: E402
sc = sample_top_zero(texts=PATHS, activations=acts, neuron_idx=0, n_examples=20, random_seed=0)
sc_paths = set(sc["positive_texts"]) | set(sc["negative_texts"])
ann_of = lambda cand: {c["images"][0] for c in annot if c["prompt3"] == AP.IMAGE_ANNOTATION_QUESTION.format(hypothesis=cand)}  # noqa: E731
check("fidelity: the image scorer -- each candidate annotated on the neuron's 10 top-activating + 10 SILENT images (sample_top_zero, "
      "seeded by the neuron index), one greedy single-image call each, image-form annotate prompt",
      len(sc_paths) == 20 and all(acts[PATHS.index(x), 0] == 0 for x in sc["negative_texts"])
      and all(sc_paths <= ann_of(f"A-concept-s{base + k}") for k in range(3))
      and all(c["greedy"] is True and len(c["images"]) == 1 and c["prompt"] == AP.IMAGE_ANNOTATION_INSTRUCTION
              and c["model"] == "fake/annotator" for c in annot))
ii = by_neuron[0]["image_interpretation"]
check("upstream's parser reads the `- \"...\"` answers: the candidates are the bare features",
      ii["candidates"] == [f"A-concept-s{base + k}" for k in range(3)])
check("the candidate with the best F1 (k = 1) wins", by_neuron[0]["interpretation"] == f"A-concept-s{base + 1}"
      and ii["chosen"] == f"A-concept-s{base + 1}")
check("the logs record the form and every candidate's own images",
      ii["example_sampling"] == "percentile_bins" and ii["prompt_form"] == "upstream" and len(ii["candidate_paths"]) == 3
      and [r["target_paths"] for r in ii["candidate_paths"]] == [c["images"] for c in c0])

# ---- 4. variants ----------------------------------------------------------------------------------------------------------
VLM_CALLS.clear()
_, logs1, _ = make(n_candidate_interpretations=1).propose(list(A), list(B))
nm1 = [c for c in VLM_CALLS if "images2" in c]
ex0 = sample_percentile_bins(texts=list(range(NA + NB)), activations=acts, neuron_idx=0, n_examples=20, high_percentile=(80, 100),
                             low_percentile=(0, 10), random_seed=run_seed)
check("one candidate: ONE greedy naming call over the candidate-0 draw, upstream prompt + grammar, no annotation",
      len(nm1) == len(logs1) and all(c["greedy"] is True and c.get("temperature") is None and c["system_prompt"] is None
                                     and c["structured_output"] == AP.UPSTREAM_IMAGE_INTERPRET_STRUCTURED_OUTPUT for c in nm1)
      and nm1[0]["images"] == [PATHS[i] for i in sorted(ex0["positive_texts"])]
      and not [c for c in VLM_CALLS if "images2" not in c] and logs1[0]["interpretation"].startswith("A-concept-s"))
NAMING_ANSWER = ""
check("an empty / cut naming answer yields no interpretation and fails fast",
      raises(lambda: make(n_scoring_examples=20).propose(list(A), list(B)), "yielded no interpretation"))
NAMING_ANSWER = None
regs, _ = make()._image_regions(acts, [0, 2], candidate=1, seed=7)
rng = np.random.default_rng(3)
state = rng.bit_generator.state
for r in regs:
    sample_region_images(r, [{"path": x} for x in PATHS], [{"path": x} for x in PATHS], 10, False, "top_divergence", rng)
check("percentile regions are shown verbatim: the describer draws nothing from the run rng (the naming-window replay stays exact)",
      rng.bit_generator.state == state)

print(f"\nOK {len(PASSED)} checks passed")
