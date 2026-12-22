"""ProtoSim propose() with the lazily loaded bank: the prototype-norm report reaches the logs dict.

The bank is loaded inside a get_model() closure only when an activation is not cached, so the logs must read the norms
report through the closure's result (`loaded`), never through a name local to the closure. What must hold: a COLD
propose (misses -> the bank loads once) returns its logs with the norms report and bank_loaded true; a WARM propose of
the same pair (every activation cached) never loads the bank, returns the same hypotheses and logs prototype_norms null
with bank_loaded false. Driven with the paper arm configs/arms/protosim.yaml.
Run: python tests/test_protosim_lazy_norms.py   (CPU only: a throwaway LMDB delta, a fake bank, a fake forward pass,
stubbed VLM / LLM calls)
"""
import os
import sys
import tempfile
from types import SimpleNamespace

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from tests.optional_protosim import skip_without_protosim  # noqa: E402
skip_without_protosim()   # the adapter is not part of this release: nothing to test without external/ProtoSim
sys.path.insert(0, os.path.join(REPO, "external", "ProtoSim"))
os.chdir(REPO)
os.environ.pop("AD_DIFF_CACHE_ROOT", None)
os.environ.pop("AD_DIFF_CACHE_BACKEND", None)
os.environ.pop("AD_DIFF_CACHE_SALT_PROTO_ACT", None)
_TMP = tempfile.mkdtemp(prefix="protosim_lazy_norms_")
os.environ["AD_DIFF_CACHE_DELTA"] = os.path.join(_TMP, "delta")      # before the first cache open: never the repo-local LMDB

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402

import addiff_analysis as AA  # noqa: E402
import addiff_proposer as PS  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


# ---- fixed synthetic input ---------------------------------------------------------------------------------------------------
rng = np.random.default_rng(3)
A, B = [], []
for i in range(8):                      # 8 per side: the arm's min_support is 5
    for side, lst in (("a", A), ("b", B)):
        p = os.path.join(_TMP, f"{side}{i}.png")
        Image.fromarray((rng.random((64, 96, 3)) * 255).astype(np.uint8)).save(p)
        lst.append(p)
K = 8
LOADS, COMPUTED = [], []


def fake_load(checkpoint, num_prototypes, device="cuda"):
    LOADS.append((checkpoint, num_prototypes, device))
    model = SimpleNamespace(protoAT=SimpleNamespace(prototypes=SimpleNamespace(data=torch.ones(K, 16)), num_prototypes=K))
    return model, SimpleNamespace(patch_size=16, output_dir="/data/banks/ad_v06_c_dinov3l")


def fake_forward(net, paths, readout, batch_size, device, num_workers, return_aspects):
    COMPUTED.extend(paths)
    assign = np.zeros((len(paths), 196), dtype=np.int32)
    for r, p in enumerate(paths):           # deterministic per image: A fires prototype 1, B prototype 2, the rest spread
        proto = 1 if os.path.basename(p).startswith("a") else 2
        assign[r, :150] = proto
        assign[r, 150:] = 3 + np.arange(46) % (K - 3)     # the filler fires prototypes 3..7 on both sides, never 1 or 2
    return None, assign, np.full(len(paths), 1.5)


PS.load_protosim = fake_load
AA.compute_activations = fake_forward
PS.get_vlm_output = lambda images, prompt, model, hostname, **kw: f"name {os.path.basename(str(images))[:16]}"
PS.invert_hypothesis_direction = lambda texts, model, host: ([f"not {t}" for t in texts], [{"from": t} for t in texts])
PS.normalize_hypothesis_register = lambda texts, model, host: (list(texts), [])

base = yaml.safe_load(open(os.path.join(REPO, "configs", "arms", "protosim.yaml")))["proposer"]
ckpt = os.path.join(_TMP, "fake_bank.pth")
open(ckpt, "wb").write(b"bank")
args = {**base, "checkpoint": ckpt, "num_prototypes": K, "device": "cpu", "montage_dir": os.path.join(_TMP, "montages"),
        "montage_examples": 3, "cache_activations": True}
ds1, ds2 = [{"path": p} for p in A], [{"path": p} for p in B]


def run():
    return PS.ProtoSimProposer(dict(args), np.random.default_rng(0)).propose(ds1, ds2)


def essence(hyps):
    return [(h["hypothesis"], h["scores1"], h["scores2"], h["prototype"], h["inverted"]) for h in hyps]


# ---- 1. cold: the bank loads once, the logs carry the norms report -----------------------------------------------------------
hyps1, logs1, _ = run()
check("cold: propose() returns (no NameError at the logs dict)", isinstance(logs1, list) and len(logs1) == 1)
check("cold: the bank loaded exactly once, on the first miss", len(LOADS) == 1 and LOADS[0][1] == K)
check("cold: every image went through the forward pass once", sorted(COMPUTED) == sorted(A + B))
check("cold: at least one hypothesis, A-facing (the arm does not invert B-facing prototypes)",
      hyps1 and {h["inverted"] for h in hyps1} == {False} and any(h["prototype"] == 1 for h in hyps1))
check("cold: bank_loaded is true and prototype_norms is the report",
      logs1[0]["bank_loaded"] is True and isinstance(logs1[0]["prototype_norms"], dict)
      and set(logs1[0]["prototype_norms"]) == {"num_prototypes", "norm_min", "norm_median", "norm_p90", "norm_p99", "norm_max", "norm_max_over_median"}
      and logs1[0]["prototype_norms"]["num_prototypes"] == K and logs1[0]["prototype_norms"]["norm_max_over_median"] == 1.0)

# ---- 2. warm: every activation cached, the bank never loads, the same hypotheses ------------------------------------------------
n_loads, n_comp = len(LOADS), len(COMPUTED)
hyps2, logs2, _ = run()
check("warm: no bank load and no forward pass", len(LOADS) == n_loads and len(COMPUTED) == n_comp)
check("warm: the hypotheses, scores, prototypes and directions are identical to the cold run", essence(hyps2) == essence(hyps1))
check("warm: bank_loaded is false and prototype_norms is null (the report needs the bank)",
      logs2[0]["bank_loaded"] is False and logs2[0]["prototype_norms"] is None)
skip = {"prototype_norms", "bank_loaded", "montages"}
check("warm: every other log field equals the cold run's",
      {k: v for k, v in logs2[0].items() if k not in skip} == {k: v for k, v in logs1[0].items() if k not in skip})

# ---- 3. the source: the logs read the closure's result through `loaded`, never the closure-local name --------------------------
src = open(os.path.join(REPO, "external", "ProtoSim", "addiff_proposer.py")).read()
check("source: the logs dict reads loaded.get(\"norms\") and logs bank_loaded",
      '"prototype_norms": loaded.get("norms")' in src and '"bank_loaded": "model" in loaded' in src and '"prototype_norms": norms' not in src)

print(f"OK {len(PASSED)} checks passed")
