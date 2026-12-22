"""`proposer.describer_max_tokens`: the completion budget of the image / prototype NAMING calls of the HypotheSAEs image
tier and of ProtoSim (and `description.image_vlm.max_tokens` of the shared describer). None (the default) sends no
max_tokens, so the request is the same as without the key; the paper's image-naming arms set 512.
Run: python tests/test_describer_budget.py   (CPU only, no server, no model download)
"""
import os
import sys

import numpy as np
import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from tests.optional_protosim import AVAILABLE as PROTOSIM_AVAILABLE, skipped as protosim_skipped  # noqa: E402
sys.path.insert(0, os.path.join(REPO, "external", "ProtoSim"))
import components.describers as KD  # noqa: E402
import components.embedders as KE  # noqa: E402
import components.embedding_cache as KC  # noqa: E402
from components.data_types import Region  # noqa: E402
import hypothesaes.adiff_proposer as AP  # noqa: E402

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


def region(rid):
    return Region(region_id=rid, rank=1, target_idx=np.array([0, 1]), reference_idx=np.array([2, 3]),
                  reference_multiplicity=np.ones(2), random_reference_idx=np.zeros(0, dtype=np.int64), score=1.0,
                  score_method="x", per_point_scores=np.array([1.0, 0.5]), cluster_label=rid)


DS = [{"path": f"/img/{i}.jpg"} for i in range(4)]
PROMPTS = {"prompt1": "P1", "prompt2": "P2", "prompt3": "P3", "system_prompt": "S"}
CALLS = []


def fake_vlm(images, prompt, model, hostname, **kw):
    CALLS.append(dict(kw))
    return "* a\n* b"


# ---- 1. the shared describer (components/describers.py) -------------------------------------------------------------
KD.get_vlm_output = fake_vlm
base_cfg = {"method": "image_vlm", "num_images_per_side": 2, "weighted_sampling": False, "target_sampling": "top_divergence",
            "hypotheses_per_region": 5, "image_vlm": {"max_workers": 1}}
d0 = KD.make_describer(base_cfg, model="m", vlm_hostname="h", prompts=PROMPTS)
CALLS.clear(); d0.describe([region(0)], DS, DS, np.random.default_rng(0))
check("no budget: the describer's request carries no max_tokens", d0.max_tokens is None and "max_tokens" not in CALLS[0])
d1 = KD.make_describer({**base_cfg, "image_vlm": {"max_workers": 1, "max_tokens": 512}}, model="m", vlm_hostname="h", prompts=PROMPTS)
CALLS.clear(); d1.describe([region(0)], DS, DS, np.random.default_rng(0))
check("description.image_vlm.max_tokens 512 reaches the VLM call; greedy and partial truncation stay",
      d1.max_tokens == 512 and CALLS[0]["max_tokens"] == 512 and CALLS[0]["greedy"] is True and CALLS[0]["on_truncation"] == "partial")


# ---- 2. HypotheSAEs (images mode) ----------------------------------------------------------------------------------------
class FakeEmbedder:
    name = "fake"
    cache_id = {"method": "fake"}

    def release(self):
        pass


class FakeCache:
    def __init__(self, enabled=True, store_dtype="float32"):
        pass


KE.make_embedder = lambda cfg, clip_hostname="localhost": FakeEmbedder()
KC.EmbeddingCache = FakeCache
AP.get_vlm_output = fake_vlm
EMB = {"method": "hf_clip", "model": "fake/clip", "pooling": "projected_cls", "preprocessing": {"resize": "letterbox", "size": 336}}
BASE = {"model": "fake/vlm", "captioner": {"model": "fake/vlm", "prompt": "CAPTIONING_PROMPT"}, "context_mode": "no_context",
        "num_hypotheses": 10, "paper_faithful": False, "input_modality": "images", "embedding": EMB,
        "selection": {"method": "fisher_bh", "direction": "marginal", "invert_negatives": True, "num_hypotheses": 10, "rank_by": "p", "gate": False}}
mk = lambda **o: AP.HypotheSAEsProposer({**BASE, **o}, np.random.default_rng(0))  # noqa: E731
check("HypotheSAEs: default None, greedy describer without a budget", mk().describer_max_tokens is None and mk()._image_describer(10).max_tokens is None)
hp = mk(describer_max_tokens=512)
CALLS.clear(); hp._image_describer(10, candidate=0, seed=1)._call(["/img/0.jpg"], ["/img/1.jpg"])
check("HypotheSAEs: 512 reaches the greedy describer and the sampled candidate describer's request",
      hp._image_describer(10).max_tokens == 512 and CALLS[-1]["max_tokens"] == 512 and CALLS[-1]["greedy"] is False)
check("HypotheSAEs: the key is validated", raises(lambda: mk(describer_max_tokens=0), "describer_max_tokens") and raises(lambda: mk(describer_max_tokens=True), "describer_max_tokens"))

# ---- 3. ProtoSim ---------------------------------------------------------------------------------------------------------
if PROTOSIM_AVAILABLE:
    import addiff_proposer as PS  # noqa: E402  (external/ProtoSim)
    PS.get_vlm_output = lambda images, prompt, model, host, **kw: (CALLS.append(dict(kw)), "Water droplets")[1]
    ps = PS.ProtoSimProposer.__new__(PS.ProtoSimProposer)
    ps.model, ps.vlm_hostname, ps.crop_max_edge = "m", "h", None
    ps.describer_max_tokens = None
    CALLS.clear(); ps._caption_separate(["/img/0.jpg"])
    check("ProtoSim: without a budget the naming request carries no max_tokens", "max_tokens" not in CALLS[-1] and CALLS[-1]["greedy"] is True)
    ps.describer_max_tokens = 512
    CALLS.clear(); ps._caption_separate(["/img/0.jpg"]); ps._caption_separate(["/img/0.jpg"], ["/img/1.jpg"])
    check("ProtoSim: 512 reaches both separate-crop naming calls", [c["max_tokens"] for c in CALLS] == [512, 512])
    check("ProtoSim: all three naming calls carry the budget (montage one too)", open(os.path.join(REPO, "external", "ProtoSim", "addiff_proposer.py")).read().count("**self._vlm_budget()") == 3)
else:
    protosim_skipped("ProtoSim's naming budget")

# ---- 4. the paper arms that name from images set the budget ----------------------------------------------------------------
for arm in ("hypothesaes_images", "protosim", "protosim_web"):
    with open(os.path.join(REPO, "configs", "arms", f"{arm}.yaml")) as f:
        check(f"configs/arms/{arm}.yaml sets proposer.describer_max_tokens: 512",
              (yaml.safe_load(f).get("proposer") or {}).get("describer_max_tokens") == 512)
print(f"\nOK {len(PASSED)} checks passed")
