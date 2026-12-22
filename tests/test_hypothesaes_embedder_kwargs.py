"""HypotheSAEs embedder kwargs: the arm can say HOW the sentence-transformers caption embedder loads.

Run: python tests/test_hypothesaes_embedder_kwargs.py   (CPU only, no server, no model download)

The caption arms embed with Qwen/Qwen3-Embedding-8B, which is 32 GB in float32 and shares its GPU with SAE training, so
it loads in bfloat16, and its model card asks for left padding. Upstream's get_local_embeddings() builds the
SentenceTransformer with (model, device) only, so two optional pass-throughs exist -- `embedder_model_kwargs`,
`embedder_processor_kwargs` -- and the shared `emb` cache key carries them, because the same checkpoint in bf16 does not
return the fp32 vectors.

What must hold, checked by CALLING the code with the real embedder stubbed out:
  * no kwargs -> the cache key is the plain model id, and SentenceTransformer is constructed exactly as upstream does
    (no extra keyword at all);
  * kwargs -> they reach SentenceTransformer, they reach the cache key, and different dtypes give
    different keys while key order inside the dict does not;
  * every caption-tier paper arm names the same embedder (Qwen3-Embedding-8B, bfloat16, left padding, batch 32), so they
    all read the same cache entries.
"""
import inspect
import json
import os
import sys
import types

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import yaml  # noqa: E402

import hypothesaes.embedding as E  # noqa: E402
from hypothesaes.adiff_proposer import HypotheSAEsProposer as P  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


# ---- 1. upstream get_local_embeddings: the two new parameters, and the construction call -----------------
sig = inspect.signature(E.get_local_embeddings)
check("get_local_embeddings has model_kwargs and processor_kwargs, both defaulting to None",
      sig.parameters["model_kwargs"].default is None and sig.parameters["processor_kwargs"].default is None)

CONSTRUCTED = []


class _FakeST:
    def __init__(self, model, device=None, **kw):
        CONSTRUCTED.append((model, kw))

    def encode(self, batch, **kw):
        return np.ones((len(batch), 4), dtype=np.float32)


_real_st = E.SentenceTransformer
E.SentenceTransformer = _FakeST
try:
    out = E.get_local_embeddings(["a", "b"], model="fake/model", show_progress=False, cache_name=None)
    check("no kwargs: SentenceTransformer gets NO extra keyword (upstream's call)",
          CONSTRUCTED[-1] == ("fake/model", {}))
    check("...and embeddings come back for every text", set(out) == {"a", "b"})
    E.get_local_embeddings(["a"], model="fake/model", show_progress=False, cache_name=None,
                           model_kwargs={"dtype": "bfloat16"}, processor_kwargs={"padding_side": "left"})
    check("kwargs reach SentenceTransformer as model_kwargs / processor_kwargs",
          CONSTRUCTED[-1] == ("fake/model", {"model_kwargs": {"dtype": "bfloat16"},
                                             "processor_kwargs": {"padding_side": "left"}}))
    E.get_local_embeddings(["a"], model="fake/model", show_progress=False, cache_name=None,
                           model_kwargs={}, processor_kwargs={})
    check("empty dicts count as 'not given' (no keyword passed)", CONSTRUCTED[-1] == ("fake/model", {}))
finally:
    E.SentenceTransformer = _real_st


# ---- 2. the adapter: kwargs from the arm, and the cache-key variant ------------------------------------------
def stub(**args):
    s = types.SimpleNamespace(); s.args = args
    s._embedder_kwargs = types.MethodType(P._embedder_kwargs, s)
    s._embedder_variant = types.MethodType(P._embedder_variant, s)
    return s


m = "nomic-ai/modernbert-embed-base"
check("no embedder kwargs in the arm -> variant == plain model id",
      stub()._embedder_variant(m) == m)
check("...and the cache key is then the plain one",
      P._shared_cache_key(stub()._embedder_variant(m), "txt") == json.dumps(["hypothesaes-embedding", m, "txt"]))
v_bf16 = stub(embedder_model_kwargs={"dtype": "bfloat16"}, embedder_processor_kwargs={"padding_side": "left"})._embedder_variant("Qwen/Qwen3-Embedding-8B")
v_fp16 = stub(embedder_model_kwargs={"dtype": "float16"}, embedder_processor_kwargs={"padding_side": "left"})._embedder_variant("Qwen/Qwen3-Embedding-8B")
v_none = stub()._embedder_variant("Qwen/Qwen3-Embedding-8B")
check("kwargs change the variant", v_bf16 != v_none and v_bf16.startswith("Qwen/Qwen3-Embedding-8B|"))
check("a different dtype is a different cache variant (bf16 and fp16 vectors are not interchangeable)", v_bf16 != v_fp16)
check("key order inside the kwargs does not matter",
      stub(embedder_processor_kwargs={"padding_side": "left"}, embedder_model_kwargs={"dtype": "bfloat16"})._embedder_variant("Qwen/Qwen3-Embedding-8B") == v_bf16)
mk, pk = stub(embedder_model_kwargs={"dtype": "bfloat16"})._embedder_kwargs()
check("_embedder_kwargs returns copies with {} for the absent one", mk == {"dtype": "bfloat16"} and pk == {})

# the shared-cache path forwards the kwargs to the embedder and stacks the result
import hypothesaes.adiff_proposer as AP  # noqa: E402
import serve.global_vars as GV  # noqa: E402

CALLS = []


def fake_get_local_embeddings(texts, model, batch_size, cache_name, show_progress, model_kwargs=None, processor_kwargs=None, max_tokens_per_batch=None):
    CALLS.append({"model": model, "batch_size": batch_size, "model_kwargs": model_kwargs, "processor_kwargs": processor_kwargs})
    return {t: np.full(8, float(len(t)), dtype=np.float32) for t in texts}


_real_gle, _real_use = AP.get_local_embeddings, GV.USE_CACHE
AP.get_local_embeddings = fake_get_local_embeddings
GV.USE_CACHE = False          # no cache -> every text is a miss -> the embedder is called
try:
    s = stub(embedder_model="Qwen/Qwen3-Embedding-8B", embedder_batch_size=32,
             embedder_model_kwargs={"dtype": "bfloat16"}, embedder_processor_kwargs={"padding_side": "left"})
    s._embed_via_shared_cache = types.MethodType(P._embed_via_shared_cache, s)
    s._shared_cache_key = P._shared_cache_key
    s._stack_embeddings = P._stack_embeddings
    s._embed = types.MethodType(P._embed, s)
    X = s._embed(["dog", "a cat"])
    check("the shared-cache path forwards batch size and both kwargs to the embedder",
          CALLS[-1] == {"model": "Qwen/Qwen3-Embedding-8B", "batch_size": 32,
                        "model_kwargs": {"dtype": "bfloat16"}, "processor_kwargs": {"padding_side": "left"}})
    check("...and stacks one row per caption in order", X.shape == (2, 8) and X[0, 0] == 3.0 and X[1, 0] == 5.0)
finally:
    AP.get_local_embeddings, GV.USE_CACHE = _real_gle, _real_use


# ---- 3. the paper's caption-tier arms: one embedder, one cache population -----------------------------------------------
A = os.path.join(REPO, "configs", "arms")
STEMS = ["hypothesaes_captions"] + [f"{d}/hypothesaes_captions_{v}" for d, vs in (
    ("selection_ablation", ("fisher_test", "lasso_ranked_by_p", "percentile_bins", "fidelity_scoring")),
    ("context_ablation", ("box_coordinates", "full_frame_coordinates", "full_frame_red_box"))) for v in vs]
EMB_KEYS = ("embedder_model", "embedder_batch_size", "embedder_model_kwargs", "embedder_processor_kwargs")
for stem in STEMS:
    pr = yaml.safe_load(open(os.path.join(A, f"{stem}.yaml")))["proposer"]
    check(f"{stem}: Qwen3-Embedding-8B in bfloat16 with left padding, batch size 32",
          {k: pr.get(k) for k in EMB_KEYS} == {"embedder_model": "Qwen/Qwen3-Embedding-8B", "embedder_batch_size": 32,
                                               "embedder_model_kwargs": {"dtype": "bfloat16"},
                                               "embedder_processor_kwargs": {"padding_side": "left"}}
          and pr.get("input_modality", "captions") == "captions")

print(f"\nOK {len(PASSED)} checks passed")
