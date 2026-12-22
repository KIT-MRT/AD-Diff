"""HypotheSAEs on image embeddings: `proposer.input_modality: images`.

Run: python tests/test_hypothesaes_image_input.py   (CPU only, no server, no model download)

HypotheSAEs is published on text: caption every image, embed the captions, train an SAE, select neurons, name them from
example CAPTIONS. `input_modality: images` drops the caption step: the SAE trains on image embeddings from one of
components/embedders.py's embedders through the shared emb_img cache, and a selected neuron is named by a VLM from its
top-activating vs silent IMAGES (components/describers.ImageVLMDescriber with the autointerp prompt set). Everything in
between -- (M, K) sizing, SAE training, Fisher/lasso selection, inversion, register normalisation -- is untouched.

What must hold, checked by RUNNING propose() against fakes (embedder, SAE, describer, LLM rewrites):
  * captions mode is unchanged (no image embedder, caption_dataset called);
  * images mode never captions, embeds through the cache seam, L2-normalises in memory, trains the SAE on
    N = |A| + |B| vectors, selects with the shared layer, and names neurons from images -- the target images
    are the top-activating ones, the reference images silent ones, 10 + 10 by default;
  * the B-facing neuron is inverted exactly as in captions mode; per-image native scores still align;
  * refusals: images without an embedding block, a bad modality, a neuron that fires everywhere (unless
    image_reference_fallback: lowest, which is logged);
  * the image arm differs from the caption arm in the modality, embedding and naming-budget keys only.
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
import components.describers as KD  # noqa: E402
from components.data_types import RegionDescription  # noqa: E402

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


# ---- fakes --------------------------------------------------------------------------------------------------
D = 6
A = [{"path": f"/img/a{i}.jpg"} for i in range(8)]
B = [{"path": f"/img/b{i}.jpg"} for i in range(8)]
RAW = {d["path"]: np.full(D, 3.0 * (i + 1), dtype=np.float32) for i, d in enumerate(A + B)}   # norms != 1


class FakeEmbedder:
    name = "fake_clip"
    cache_id = {"method": "fake", "model": "fake/clip"}
    released = 0

    def release(self):
        FakeEmbedder.released += 1


class FakeCache:
    calls = []

    def __init__(self, enabled=True, store_dtype="float32"):
        FakeCache.calls.append({"enabled": enabled, "store_dtype": store_dtype})

    def get_or_compute(self, paths, embedder):
        return types.SimpleNamespace(vectors=np.stack([RAW[p] for p in paths]))


# activations: neuron 0 fires on A only, neuron 1 on B only, neuron 2 on EVERYTHING, neuron 3 dead
def fake_activations(n_a, n_b):
    Z = np.zeros((n_a + n_b, 4), dtype=np.float32)
    Z[:n_a, 0] = np.linspace(1.0, 2.0, n_a)          # A-neuron, graded so "top" is well defined
    Z[n_a:, 1] = np.linspace(1.0, 2.0, n_b)          # B-neuron
    Z[:, 2] = 1.0                                     # fires everywhere: never selectable by Fisher (p = 1)
    return Z


class FakeSAE:
    def get_activations(self, X, show_progress=False):
        return fake_activations(len(A), len(B))


TRAIN_CALLS = []


def fake_train_sae(embeddings, M, K, **kw):
    TRAIN_CALLS.append({"n": embeddings.shape[0], "d": embeddings.shape[1], "M": M, "K": K,
                        "unit_norm": bool(np.allclose(np.linalg.norm(embeddings, axis=1), 1.0))})
    return FakeSAE()


DESCRIBE_CALLS = []


class FakeDescriber:
    name = "fake_image_vlm"

    def __init__(self, cfg, model, vlm_hostname, prompts):
        DESCRIBE_CALLS.append({"cfg": cfg, "model": model, "prompts": set(prompts)})

    def describe(self, regions, dataset1, dataset2, rng):
        out = []
        for r in regions:
            DESCRIBE_CALLS[-1].setdefault("regions", []).append(
                {"id": r.region_id, "target_idx": r.target_idx.tolist(), "reference_idx": r.reference_idx.tolist()})
            out.append(RegionDescription(region_id=r.region_id, hypotheses=[f"concept-{r.region_id}", "alt"],
                                         describer=self.name, target_paths=[dataset1[i]["path"] for i in r.target_idx],
                                         reference_paths=[dataset2[i]["path"] for i in r.reference_idx[:3]],
                                         raw_output="* concept\n* alt"))
        return out


CAPTION_CALLS = []
AP.caption_dataset = lambda *a, **k: CAPTION_CALLS.append(a)
AP.train_sae = fake_train_sae
AP.invert_hypothesis_direction = lambda texts, model, host: ([f"NOT {t}" for t in texts], [{"in": t} for t in texts])
AP.normalize_hypothesis_register = lambda texts, model, host: (list(texts), [{"rewritten": t} for t in texts])
AP.HypotheSAEsProposer.visualize = lambda self, a, b: None
KE.make_embedder = lambda cfg, clip_hostname="localhost": FakeEmbedder()
KC.EmbeddingCache = FakeCache
KD.make_describer = lambda cfg, *, model, vlm_hostname, prompts: FakeDescriber(cfg, model, vlm_hostname, prompts)

BASE = {"model": "fake/vlm", "captioner": {"model": "fake/vlm", "prompt": "CAPTIONING_PROMPT"}, "context_mode": "no_context",
        "num_hypotheses": 10, "paper_faithful": False,
        "selection": {"method": "fisher_bh", "direction": "marginal", "invert_negatives": True, "num_hypotheses": 10,
                      "rank_by": "p", "gate": False}}
EMB = {"method": "hf_clip", "model": "fake/clip", "pooling": "projected_cls", "preprocessing": {"resize": "letterbox", "size": 336}}


def make(**over):
    return AP.HypotheSAEsProposer({**BASE, **over}, np.random.default_rng(0))


# ---- 1. validation ------------------------------------------------------------------------------------------
check("captions mode (default) constructs without an embedding block and without an image embedder", make().image_embedder is None)
check("input_modality is validated", raises(lambda: make(input_modality="pixels"), "captions"))
check("images without an embedding block is refused", raises(lambda: make(input_modality="images"), "embedding block"))
check("images + several candidates constructs (the image fidelity tier, tests/test_hypothesaes_image_tier3.py)",
      make(input_modality="images", embedding=EMB, n_candidate_interpretations=3).image_annotation_max_tokens == 64)
check("images + paper_faithful constructs (the published pipeline on images, tests/test_hypothesaes_image_faithful.py)",
      make(input_modality="images", embedding=EMB, paper_faithful=True).image_example_sampling == "percentile_bins")
check("image_reference_fallback is validated",
      raises(lambda: make(input_modality="images", embedding=EMB, image_reference_fallback="zeros"), "raise' or 'lowest"))
p = make(input_modality="images", embedding=EMB)
check("images mode builds the embedder through components.embedders.make_embedder and the shared cache seam",
      isinstance(p.image_embedder, FakeEmbedder) and FakeCache.calls[-1] == {"enabled": True, "store_dtype": "float32"})
check("default examples per side = n_examples_for_interpretation // 2 = 10 (the text tier's 10 + 10)",
      p.image_examples_per_side == 10 and make(input_modality="images", embedding=EMB, n_examples_for_interpretation=8).image_examples_per_side == 4)
check("the autointerp prompt set: a system prompt + the three VLM user prompts",
      set(p.image_prompts) == {"prompt1", "prompt2", "prompt3", "system_prompt"} and "feature detector" in p.image_prompts["system_prompt"])

# ---- 2. _embed_images ------------------------------------------------------------------------------------------
X, info = p._embed_images(A, B)
check("_embed_images returns one row per image, A then B, in order", X.shape == (16, D))
check("...L2-normalised in memory by default", np.allclose(np.linalg.norm(X, axis=1), 1.0))
check("...while the cache's raw vectors are untouched", float(np.linalg.norm(RAW[A[0]["path"]])) > 1.0)
check("...and the embedder is released after use", FakeEmbedder.released >= 1)
check("...and the info records cache_id, count and the normalisation flag",
      info["embedder_cache_id"] == FakeEmbedder.cache_id and info["n_images"] == 16 and info["l2_normalized"] is True)
p_raw = make(input_modality="images", embedding=EMB, image_embedding_l2_normalize=False)
Xr, _ = p_raw._embed_images(A, B)
check("image_embedding_l2_normalize: false keeps the raw scale", np.allclose(Xr[0], RAW[A[0]["path"]]))
_saved = RAW[A[0]["path"]].copy(); RAW[A[0]["path"]] = np.full(D, np.nan, dtype=np.float32)
check("NaN embeddings are refused", raises(lambda: p._embed_images(A, B), "NaN"))
RAW[A[0]["path"]] = np.zeros(D, dtype=np.float32)
check("a zero-norm embedding is refused when normalising", raises(lambda: p._embed_images(A, B), "zero norm"))
RAW[A[0]["path"]] = _saved

# ---- 3. the whole propose() in images mode -------------------------------------------------------------------
CAPTION_CALLS.clear(); TRAIN_CALLS.clear(); DESCRIBE_CALLS.clear()
hyps, logs, images = p.propose(list(A), list(B))
check("images mode never captions", CAPTION_CALLS == [])
check("the SAE trains on N = |A|+|B| unit-norm vectors of the embedder's width",
      TRAIN_CALLS[-1]["n"] == 16 and TRAIN_CALLS[-1]["d"] == D and TRAIN_CALLS[-1]["unit_norm"])
names = [h["hypothesis"] for h in hyps]
check("the A-neuron and the B-neuron are selected; the everywhere-neuron (p = 1) and the dead one are not",
      sorted(l["neuron_idx"] for l in logs) == [0, 1])
check("the B-facing neuron is inverted exactly as in captions mode", "NOT concept-1" in names and "concept-0" in names)
check("per-image native scores still align with the datasets (8 + 8), negated for the inverted one",
      all(len(h["scores1"]) == 8 and len(h["scores2"]) == 8 for h in hyps)
      and max(h["scores2"] for h in hyps if h["hypothesis"].startswith("NOT"))[0] <= 0)
regs = {r["id"]: r for r in DESCRIBE_CALLS[-1]["regions"]}
check("the A-neuron's target images are its top activators (all in A) and its references are silent images (all in B)",
      all(i < 8 for i in regs[0]["target_idx"]) and all(i >= 8 for i in regs[0]["reference_idx"]) and len(regs[0]["target_idx"]) == 8)
check("the describer is asked for 10 images per side, top-activation targets, 5 candidates, the autointerp prompts",
      DESCRIBE_CALLS[-1]["cfg"]["num_images_per_side"] == 10 and DESCRIBE_CALLS[-1]["cfg"]["target_sampling"] == "top_divergence"
      and DESCRIBE_CALLS[-1]["cfg"]["hypotheses_per_region"] == 5 and DESCRIBE_CALLS[-1]["prompts"] == {"prompt1", "prompt2", "prompt3", "system_prompt"})
check("the first VLM bullet is the interpretation; all candidates and the shown images are logged",
      logs[0]["image_interpretation"]["candidates"] == [f"concept-{logs[0]['neuron_idx']}", "alt"]
      and len(logs[0]["image_interpretation"]["target_paths"]) == 8 and logs[0]["input_modality"] == "images")
check("logs carry the embedding info and n_captions = N (the SAE's training-set size)",
      logs[0]["image_embedding"]["n_images"] == 16 and logs[0]["n_captions"] == 16 and logs[0]["n_reference_fallback"] == 0)

# ---- 4. the everywhere-neuron: refuse by default, opt-in to lowest-activating references ------------------------
Z = fake_activations(8, 8)
check("a neuron with no silent images is refused by default",
      raises(lambda: p._interpret_neurons_from_images(A + B, Z, [2], seed=1), "image_reference_fallback: lowest"))
p_fb = make(input_modality="images", embedding=EMB, image_reference_fallback="lowest")
DESCRIBE_CALLS.clear()
Zg = Z.copy(); Zg[:, 2] = np.linspace(1.0, 2.0, 16)     # fires everywhere, graded
best, log = p_fb._interpret_neurons_from_images(A + B, Zg, [2], seed=1)
r = DESCRIBE_CALLS[-1]["regions"][0]
check("with the opt-in, the references are the LOWEST-activating images and the fallback is logged",
      r["reference_idx"] == list(range(10)) and r["target_idx"] == list(range(6, 16)) and log[2]["reference_fallback"] is True
      and best[2] == "concept-2")

# ---- 5. captions mode is untouched -----------------------------------------------------------------------------
# The text path is driven by fakes at ITS seams: _embed (so nothing touches the repo-local emb cache) and the
# upstream NeuronInterpreter (so no /v1/responses call is attempted).
AP.HypotheSAEsProposer._embed = lambda self, texts: np.stack([np.ones(D, np.float32) * (1 + len(t)) for t in texts])


class FakeInterpreter:
    def __init__(self, **kw):
        pass

    def interpret_neurons(self, texts, activations, neuron_indices, config):
        return {int(n): [f"text-concept-{n}"] for n in neuron_indices}


AP.NeuronInterpreter = FakeInterpreter
for d, i in zip(A + B, range(16)):
    d["caption"] = f"caption {i} {'alpha' if i < 8 else 'beta'}"
CAPTION_CALLS.clear(); TRAIN_CALLS.clear()
hyps_t, logs_t, _ = make().propose(list(A), list(B))
check("captions mode still captions both sets and trains on the caption embeddings",
      len(CAPTION_CALLS) == 2 and TRAIN_CALLS[-1]["n"] == 16 and logs_t[0]["input_modality"] == "captions"
      and logs_t[0]["image_embedding"] is None and logs_t[0]["image_interpretation"] is None)
check("...and names neurons through the upstream text interpreter, B-side inverted as before",
      sorted(h["hypothesis"] for h in hyps_t) == ["NOT text-concept-1", "text-concept-0"])

# ---- 6. the paper arms ---------------------------------------------------------------------------------------------
def flat(d, pfx=""):
    out = {}
    for k, v in d.items():
        out.update(flat(v, f"{pfx}{k}.") if isinstance(v, dict) else {f"{pfx}{k}": v})
    return out


ARMS = os.path.join(REPO, "configs", "arms")
_arm = lambda s: yaml.safe_load(open(os.path.join(ARMS, f"{s}.yaml")))  # noqa: E731
cap, img = _arm("hypothesaes_captions"), _arm("hypothesaes_images")
FC, FI = flat(cap), flat(img)
diff = sorted(k for k in set(FC) | set(FI) if FC.get(k) != FI.get(k) and not k.startswith("proposer.embedding."))
check("hypothesaes_images differs from hypothesaes_captions in the modality, embedding and naming-budget keys only",
      diff == ["proposer.annotation_max_tokens", "proposer.describer_max_tokens", "proposer.embedder_batch_size",
               "proposer.embedder_model", "proposer.embedder_model_kwargs.dtype", "proposer.embedder_processor_kwargs.padding_side",
               "proposer.image_embedding_l2_normalize", "proposer.input_modality", "proposer.max_interpretation_tokens"]
      and FI["proposer.input_modality"] == "images" and FI["proposer.image_embedding_l2_normalize"] is True)
check("hypothesaes_images embeds with DINOv3 ViT-L/16 and its dino.txt head",
      img["proposer"]["embedding"]["method"] == "dinov3_hub" and img["proposer"]["embedding"]["model"] == "dinov3_vitl16"
      and img["proposer"]["embedding"]["dinov3"]["tokens"] == "dinotxt_head")
check("hypothesaes_images keeps the caption arm's selection block and single interpretation",
      img["proposer"]["selection"] == cap["proposer"]["selection"]
      and "n_candidate_interpretations" not in img["proposer"] and img["proposer"]["paper_faithful"] is False)

print(f"\nOK {len(PASSED)} checks passed")
