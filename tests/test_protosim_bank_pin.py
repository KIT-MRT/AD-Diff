#!/usr/bin/env python
"""A ProtoSim arm declares the corpus its prototype bank was trained on, and the checkpoint must be that bank.

--base-config accepts any checkpoint path, so without a declared corpus a bank trained on one benchmark's images could
describe another's and nothing would notice. The checkpoints carry no purpose-built corpus tag: the only
data-identifying fields are `args.data_path` (often a temporary copy of the corpus that no longer exists) and
`args.output_dir`, whose basename is the bank name (ProtoSim's main.py --output_dir). So the basename is the tag
(external/ProtoSim/addiff_proposer.py _check_bank_corpus); which split a bank may describe is checked separately
(tests/test_protosim_bank_benchmark.py).

Run: python tests/test_protosim_bank_pin.py   (CPU only; the real-checkpoint checks run only where the paper's banks are
at ~/protosim-checkpoints/<bank>/checkpoint.pth, and are reported as SKIPPED otherwise)
"""
import glob
import os
import sys
import types

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from tests.optional_protosim import skip_without_protosim  # noqa: E402
skip_without_protosim()   # the adapter is not part of this release: nothing to test without external/ProtoSim

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


from external.ProtoSim.addiff_proposer import _check_bank_corpus  # noqa: E402


def ck(out_dir):
    return types.SimpleNamespace(output_dir=out_dir)


def refused(declared, ckpt_args, needle=""):
    try:
        _check_bank_corpus(declared, ckpt_args, "/path/to/checkpoint.pth")
        return False
    except ValueError as exc:
        return (needle in str(exc)) if needle else True


AD, WEB = "ad_v06_c_dinov3l", "web_scraped_dinov3l"

# ---- the mismatch this exists to catch --------------------------------------------------------
check("the web bank on an arm that declares the AD bank is REFUSED",
      refused(AD, ck(f"/data/protosim-checkpoints/{WEB}"), "BANK/BENCHMARK MISMATCH"))
check("the AD bank on an arm that declares the web bank is REFUSED",
      refused(WEB, ck(f"/data/protosim-checkpoints/{AD}"), "BANK/BENCHMARK MISMATCH"))
check("the refusal says why nothing else notices",
      refused(AD, ck("/data/x/other_bank"), "--base-config accepts any checkpoint path"))

# ---- the matching cases must pass ---------------------------------------------------------------
for declared, out in ((AD, f"/data/protosim-checkpoints/{AD}"), (WEB, f"/data/protosim-checkpoints/{WEB}/")):
    _check_bank_corpus(declared, ck(out), "/x.pth")
    PASSED.append(f"a matching bank ({declared}) is accepted")
_check_bank_corpus(AD, ck(f"/data/protosim-checkpoints/{AD}_4gpu"), "/x.pth")
PASSED.append("a multi-GPU training directory's _<N>gpu suffix is the same corpus, not a mismatch")
check("but a bank merely ENDING in gpu is not stripped blindly",
      refused(AD, ck("/data/x/something_gpu")))

# ---- the closed-failure rules -------------------------------------------------------------------
check("an arm that declares NO bank_corpus is refused, not waved through",
      refused(None, ck(f"/data/x/{AD}"), "is required for ProtoSim"))
check("a checkpoint with no output_dir is refused -- an unidentifiable bank is a closed failure",
      refused(AD, ck(None), "cannot be identified"))
check("...and so is one with no args at all", refused(AD, None, "cannot be identified"))

# ---- the paper arms declare it, consistently with the path they point at --------------------------
arms = sorted(f for f in glob.glob(os.path.join(REPO, "configs", "arms", "**", "*.yaml"), recursive=True)
              if ((yaml.safe_load(open(f)) or {}).get("proposer") or {}).get("method") == "ProtoSimProposer")
rel = [os.path.relpath(a, os.path.join(REPO, "configs", "arms")) for a in arms]
check(f"the four paper ProtoSim arms exist ({rel})",
      rel == ["protosim.yaml", "protosim_web.yaml", "selection_ablation/protosim_fisher_test.yaml",
              "selection_ablation/protosim_web_fisher_test.yaml"])


def _flat(d, p=""):
    out = {}
    for k, v in d.items():
        out.update(_flat(v, f"{p}{k}.") if isinstance(v, dict) else {f"{p}{k}": v})
    return out


def _arm(stem):
    return _flat(yaml.safe_load(open(os.path.join(REPO, "configs", "arms", f"{stem}.yaml"))))


def _diff(a, b):
    return {k for k in set(a) | set(b) if a.get(k) != b.get(k)}


_ad, _web = _arm("protosim"), _arm("protosim_web")
check("protosim_web differs from protosim ONLY in the bank (checkpoint, bank_corpus, K) and the split's context register",
      _diff(_ad, _web) == {"context_mode", "proposer.bank_corpus", "proposer.checkpoint", "proposer.num_prototypes"}
      and _ad["proposer.num_prototypes"] == 1024 and _web["proposer.num_prototypes"] == 256
      and _ad["context_mode"] == "centered" and _web["context_mode"] == "red_bbox")
check("both crop each prototype's firing regions and show the crops as separate images",
      all(a["proposer.montage_mode"] == "crop" and a["proposer.crop_layout"] == "separate" for a in (_ad, _web)))
for base in ("protosim", "protosim_web"):
    _b, _f = _arm(base), _arm(f"selection_ablation/{base}_fisher_test")
    check(f"{base}_fisher_test differs from {base} ONLY in the selection (lasso + weight -> Fisher + p)",
          _diff(_b, _f) == {"proposer.selection.feature_transform", "proposer.selection.lasso_model",
                            "proposer.selection.method", "proposer.selection.rank_by"}
          and _b["proposer.selection.method"] == "lasso" and _b["proposer.selection.rank_by"] == "weight"
          and _f["proposer.selection.method"] == "fisher_bh" and _f["proposer.selection.rank_by"] == "p")
for a in arms:
    prop = yaml.safe_load(open(a))["proposer"]
    declared = prop.get("bank_corpus")
    ckpt_dir = os.path.basename(os.path.dirname(str(prop["checkpoint"])))
    name = os.path.relpath(a, os.path.join(REPO, "configs", "arms"))
    check(f"{name} declares bank_corpus", declared in (AD, WEB))
    check(f"{name} declares the corpus its checkpoint path names ({declared})", declared == ckpt_dir)
    # and the declaration would actually pass the check against that bank
    _check_bank_corpus(declared, ck(f"/data/protosim-checkpoints/{ckpt_dir}"), "/x.pth")

# ---- the real checkpoints, if the banks have been trained --------------------------------------
for stem in ("protosim", "protosim_web"):
    prop = yaml.safe_load(open(os.path.join(REPO, "configs", "arms", f"{stem}.yaml")))["proposer"]
    real = os.path.expanduser(prop["checkpoint"])
    if not os.path.exists(real):
        print(f"SKIPPED: real-checkpoint check of {stem}.yaml: {prop['checkpoint']} does not exist here")
        continue
    import torch  # noqa: E402
    a = torch.load(real, map_location="cpu", weights_only=False)["args"]
    check(f"{stem}: the REAL checkpoint carries args.output_dir, which is what the tag is read from",
          getattr(a, "output_dir", None) is not None)
    _check_bank_corpus(prop["bank_corpus"], a, real)
    PASSED.append(f"{stem}.yaml's declaration passes against the REAL bank")
    check(f"{stem}.yaml's num_prototypes matches the REAL bank's K", prop["num_prototypes"] == getattr(a, "num_prototypes", None))
    check(f"{stem}: ...and the REAL bank is refused against the other corpus",
          refused(WEB if prop["bank_corpus"] == AD else AD, a, "BANK/BENCHMARK MISMATCH"))

print(f"\nOK {len(PASSED)} checks passed")
