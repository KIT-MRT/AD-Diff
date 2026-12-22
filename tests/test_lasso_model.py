"""selection.lasso_model -- linear (the default) | logistic (HypotheSAEs' model for a binary target) -- in
components/selection.py, the adapters' unknown-key check, and the forwarding in the two adapters that run the shared
selection layer with lasso arms (HypotheSAEs, ProtoSim).

Run: python tests/test_lasso_model.py   (CPU only; needs scikit-learn, and torch for the HypotheSAEs adapter, with
external/HypotheSAEs on PYTHONPATH or installed)
"""
import os
import re
import sys
import tempfile

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (REPO, os.path.join(REPO, "external", "HypotheSAEs")):
    if p not in sys.path:
        sys.path.insert(0, p)
from tests.optional_protosim import AVAILABLE as PROTOSIM_AVAILABLE, skipped as protosim_skipped  # noqa: E402
os.environ.pop("AD_DIFF_CACHE_ROOT", None)
os.environ.pop("AD_DIFF_CACHE_BACKEND", None)
os.environ["AD_DIFF_CACHE_DELTA"] = tempfile.mkdtemp(prefix="lasso_model_cache_")   # a throwaway LMDB, not the repo's cache/
from components.selection import (LASSO_MODELS, SELECTION_KEYS, check_selection_keys, lasso_weights,  # noqa: E402
                                  select_and_rank)

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


def raises(fn, text=""):
    try:
        fn()
    except ValueError as e:
        return text in str(e)
    return False


# ---- 1. validation --------------------------------------------------------------------------------------------
check("LASSO_MODELS is exactly linear | logistic", LASSO_MODELS == ("linear", "logistic"))
xa = np.zeros((40, 3)); xb = np.zeros((40, 3)); xa[:30, 0] = 1; xb[:5, 0] = 1; xa[:20, 1] = 1; xb[:18, 1] = 1
check("an unknown lasso_model is refused", raises(lambda: select_and_rank(xa, xb, 1, method="lasso", lasso_model="probit"),
                                                  "lasso_model"))
check("lasso_model logistic with a non-lasso method is refused (it would be inert)",
      raises(lambda: select_and_rank(xa, xb, 1, method="fisher_bh", lasso_model="logistic"), "applies to method 'lasso' only"))
check("lasso_weights refuses an unknown model", raises(lambda: lasso_weights(xa, xb, 1, model="ridge"), "lasso model"))
check("check_selection_keys: every SELECTION_KEYS key passes",
      check_selection_keys({k: None for k in SELECTION_KEYS}, "T") is None)
check("check_selection_keys: an unknown key is refused, naming it", raises(lambda: check_selection_keys({"lasso_modle": 1}, "T"),
                                                                           "lasso_modle"))
check("check_selection_keys: an adapter's extra key passes when declared",
      check_selection_keys({"top_pos": 5}, "T", extra=("top_pos",)) is None)

# ---- 2. the logistic path -------------------------------------------------------------------------------------
n = 500
xa = np.zeros((n, 3)); xb = np.zeros((n, 3))
xa[:5, 0] = 1                        # rare pure-A
xa[:300, 1] = 1; xb[:75, 1] = 1      # high-coverage 80 %-pure
xa[:250, 2] = 1; xb[:245, 2] = 1     # flat
lin = select_and_rank(xa, xb, num_hypotheses=1, method="lasso", direction="marginal", rank_by="weight")
log = select_and_rank(xa, xb, num_hypotheses=1, method="lasso", direction="marginal", rank_by="weight", lasso_model="logistic")
check("the default is linear and the summary records it", lin["lasso_model"] == "linear")
check("logistic: the summary records it", log["lasso_model"] == "logistic")
check("logistic spends a single slot on the high-coverage candidate (support-sensitive like linear)",
      log["selected"][0]["index"] == 1)
check("a non-lasso method records lasso_model None", select_and_rank(xa, xb, 1)["lasso_model"] is None)
xa2, xb2 = xa.copy(), xb.copy(); xa2[:, 1] *= 100; xb2[:, 1] *= 100
check("logistic selection invariant to feature scaling (standardization)",
      select_and_rank(xa2, xb2, 1, method="lasso", direction="marginal", rank_by="weight",
                      lasso_model="logistic")["selected"][0]["index"] == 1)
w = lasso_weights(xa, xb, target_active=2, model="logistic")
check("logistic active set has at least the target size", int((np.abs(w) > 1e-10).sum()) >= 2)
check("logistic is deterministic (random_state 0)", np.array_equal(w, lasso_weights(xa, xb, target_active=2, model="logistic")))
check("logistic and linear are different fits (not the same weights under another name)",
      not np.allclose(w, lasso_weights(xa, xb, target_active=2, model="linear")))

# ---- 3. faithful to upstream: the same active set as hypothesaes.select_neurons_lasso(classification=True) ---------
from hypothesaes.select_neurons import select_neurons_lasso  # noqa: E402

g = np.random.default_rng(20261123)
m, na, nb = 16, 400, 600
ra = np.linspace(0.70, 0.30, m); rb = np.full(m, 0.30)          # graded effects: neuron 0 strongest, the tail null
A = (g.random((na, m)) < ra) * g.gamma(2.0, 1.0, (na, m))
B = (g.random((nb, m)) < rb) * g.gamma(2.0, 1.0, (nb, m))
y = np.r_[np.ones(na), np.zeros(nb)]
from components.selection import _l1_fitter  # noqa: E402

X = np.vstack([A, B])
fit, _ = _l1_fitter(A, B, "logistic")
same = []
for a in (2.0, 8.0, 30.0, 100.0):                                  # upstream's C = 1/a; ours alpha = a / n, the same fit
    up_idx, up_coef = select_neurons_lasso(X, y, n_select=m, classification=True, alpha=a)
    up = np.zeros(m); up[np.asarray(up_idx)] = up_coef
    ours, _ = fit(a / X.shape[0])
    same.append((a, int((up != 0).sum()), bool(np.array_equal(up != 0, np.abs(ours) > 1e-10)), float(np.max(np.abs(up - ours)))))
check(f"logistic at a fixed penalty IS upstream's binary-target fit: same active set, coefficients within 1e-3 ({same})",
      all(s_[2] and s_[3] < 1e-3 for s_ in same) and len({s_[1] for s_ in same}) > 1)
rule = []
for k in (2, 3, 5):
    up_idx, _ = select_neurons_lasso(X, y, n_select=k, classification=True)
    active = set(np.flatnonzero(np.abs(lasso_weights(A, B, target_active=k, model="logistic")) > 1e-10).tolist())
    rule.append((k, sorted(up_idx), sorted(active)))
check(f"the search rule (sparsest with >= H, 5 % tolerance): >= k active, a superset of upstream's exactly-k set ({rule})",
      all(len(r[2]) >= r[0] and set(r[1]) <= set(r[2]) for r in rule))

# ---- 4. the adapters ------------------------------------------------------------------------------------------
import hypothesaes.adiff_proposer as AP  # noqa: E402

# An editable install of the fork elsewhere would shadow this checkout; this test must exercise THIS clone's adapter.
check(f"HypotheSAEs adapter imported from this clone ({AP.__file__})", os.path.abspath(AP.__file__).startswith(REPO + os.sep))

BASE = {"model": "fake/vlm", "captioner": {"model": "fake/vlm", "prompt": "CAPTIONING_PROMPT"}, "context_mode": "no_context",
        "num_hypotheses": 10, "paper_faithful": False,
        "selection": {"method": "lasso", "direction": "marginal", "invert_negatives": True, "num_hypotheses": 10,
                      "rank_by": "weight", "gate": False, "feature_transform": "raw"}}


def make(**sel):
    return AP.HypotheSAEsProposer({**BASE, "selection": {**BASE["selection"], **sel}}, np.random.default_rng(0))


check("HypotheSAEs: default lasso_model is linear", make().selection["lasso_model"] == "linear")
check("HypotheSAEs: logistic is parsed", make(lasso_model="logistic").selection["lasso_model"] == "logistic")
check("HypotheSAEs: logistic with fisher_bh is refused at construction",
      raises(lambda: make(method="fisher_bh", rank_by="p", lasso_model="logistic"), "lasso_model"))
check("HypotheSAEs: an unknown selection key is refused at construction", raises(lambda: make(lasso_modle="logistic"), "lasso_modle"))

CALL = re.compile(r"select_and_rank\((?:[^()]|\([^()]*\))*\)", re.S)
ADAPTERS = [("HypotheSAEs", "external/HypotheSAEs/hypothesaes/adiff_proposer.py")]
if PROTOSIM_AVAILABLE:
    ADAPTERS.append(("ProtoSim", "external/ProtoSim/addiff_proposer.py"))
else:
    protosim_skipped("ProtoSim's select_and_rank calls")
for name, rel in ADAPTERS:
    src = open(os.path.join(REPO, rel)).read()
    calls = CALL.findall(src)
    check(f"{name}: every select_and_rank call forwards lasso_model (n={len(calls)})",
          calls and all('lasso_model=self.selection["lasso_model"]' in c for c in calls))
    check(f"{name}: the selection block is checked for unknown keys and lasso_model is parsed",
          "check_selection_keys(sel," in src and '"lasso_model": sel.get("lasso_model", "linear")' in src)

print(f"{len(PASSED)} checks passed")
