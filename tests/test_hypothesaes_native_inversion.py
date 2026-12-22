"""`proposer.native_invert_negatives`: on HypotheSAEs' native selection path (no `selection:` block, e.g. paper_faithful),
the B-facing neurons are inverted instead of dropped.
Run: python tests/test_hypothesaes_native_inversion.py   (CPU only, no server, no model download)

What must hold:
  * `_rank_neurons_signed` with the key OFF is the default rule exactly (lasso asked for a 2x superset, positive live
    neurons in signed order, no flags) and with the key ON keeps upstream's own order and both signs (lasso asked for H,
    dead and zero-score neurons out) and flags the negatives;
  * the key is refused together with a `selection:` block;
  * propose() end to end (captions mode, fakes at the seams): with the key ON a B-facing neuron is interpreted,
    textually inverted and its per-image scores negated; with the key OFF it is dropped, as before.
"""
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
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


# ---- 1. _rank_neurons_signed: the default rule with the key off, upstream's selection kept with it on -------------
SELECT_CALLS = []
PLANTED = ([5, 2, 11, 7, 0, 9], [-0.9, 0.8, 0.5, -0.3, 0.2, 0.0])   # upstream's order: |score| descending, signed scores


def fake_select_neurons(activations, target, n_select, method, classification=True):
    SELECT_CALLS.append({"n_select": n_select, "method": method, "n_neurons": activations.shape[1]})
    return list(PLANTED[0]), list(PLANTED[1])


AP.select_neurons = fake_select_neurons
acts = np.ones((16, 12), dtype=np.float32)
acts[:, 11] = 0.0                                   # neuron 11 is DEAD (selected by the fake with a non-zero score anyway)
labels = np.concatenate([np.ones(8), np.zeros(8)])


def stub(invert, paper_faithful=True):
    p = AP.HypotheSAEsProposer.__new__(AP.HypotheSAEsProposer)
    p.args = {"paper_faithful": paper_faithful}
    p.native_invert_negatives = invert
    return p


SELECT_CALLS.clear()
idx_off, sc_off, fl_off = stub(False)._rank_neurons_signed(acts, labels, 4)
check("OFF: lasso is asked for the 2x superset, as before", SELECT_CALLS[-1] == {"n_select": 8, "method": "lasso", "n_neurons": 12})
check("OFF: positive live neurons in signed order, the B-facing and the dead ones dropped, no flags",
      idx_off == [2, 0] and sc_off == [0.8, 0.2] and fl_off == [False, False])

SELECT_CALLS.clear()
idx_on, sc_on, fl_on = stub(True)._rank_neurons_signed(acts, labels, 4)
check("ON: lasso is asked for exactly H (the published step), not a superset", SELECT_CALLS[-1]["n_select"] == 4)
check("ON: upstream's own order and both signs are kept; the dead neuron and the zero score are out; negatives flagged",
      idx_on == [5, 2, 7, 0] and sc_on == [-0.9, 0.8, -0.3, 0.2] and fl_on == [True, False, True, False])

SELECT_CALLS.clear()
stub(True, paper_faithful=False)._rank_neurons_signed(acts, labels, 4)
check("ON with a score-based method (code tier): every neuron is scored, as before",
      SELECT_CALLS[-1] == {"n_select": 12, "method": "separation_score", "n_neurons": 12})

# ---- 2. the key is validated in __init__ ---------------------------------------------------------------------------
BASE = {"model": "fake/vlm", "captioner": {"model": "fake/vlm", "prompt": "CAPTIONING_PROMPT"}, "context_mode": "no_context",
        "num_hypotheses": 20, "paper_faithful": True, "allow_invalid_captions": True}
SEL = {"method": "fisher_bh", "direction": "marginal", "invert_negatives": True, "num_hypotheses": 10, "rank_by": "p", "gate": False}


def make(**over):
    return AP.HypotheSAEsProposer({**BASE, **over}, np.random.default_rng(0))


check("the key defaults to off", make().native_invert_negatives is False)
check("the key is read on the native path", make(native_invert_negatives=True).native_invert_negatives is True)
check("the key is refused together with a selection block (the unified layer has its own switch)",
      raises(lambda: make(native_invert_negatives=True, selection=SEL), "native selection path"))
check("a selection block without the key still constructs", make(selection=SEL).selection is not None)

# ---- 3. propose() end to end, captions mode, native path -----------------------------------------------------------
# Fakes at the seams: caption_dataset (no VLM), _embed (no embedder, no emb cache), train_sae (planted activations),
# select_neurons (planted signs), the upstream NeuronInterpreter and the fidelity pick (no /v1/responses), the two LLM
# rewrites (inversion, register) and the wandb visualisation.
A = [{"path": f"/img/a{i}.jpg", "caption": f"caption a{i} alpha"} for i in range(8)]
B = [{"path": f"/img/b{i}.jpg", "caption": f"caption b{i} beta"} for i in range(8)]
D = 6


def planted_activations():
    Z = np.zeros((16, 4), dtype=np.float32)
    Z[:8, 0] = np.linspace(1.0, 2.0, 8)     # neuron 0: A-facing
    Z[8:, 1] = np.linspace(1.0, 2.0, 8)     # neuron 1: B-facing
    Z[:, 2] = 1.0                           # neuron 2: fires everywhere
    return Z                                # neuron 3: dead


class FakeSAE:
    def get_activations(self, X, show_progress=False):
        return planted_activations()


class FakeInterpreter:
    def __init__(self, **kw):
        pass

    def interpret_neurons(self, texts, activations, neuron_indices, config):
        return {int(n): [f"text-concept-{n}", "alt"] for n in neuron_indices}


INVERT_CALLS = []
AP.caption_dataset = lambda *a, **k: None
AP.HypotheSAEsProposer._embed = lambda self, texts: np.stack([np.ones(D, np.float32) * (1 + len(t)) for t in texts])
AP.train_sae = lambda embeddings, M, K, **kw: FakeSAE()
AP.NeuronInterpreter = FakeInterpreter
AP.HypotheSAEsProposer._pick_best_interpretations = lambda self, interp, texts, acts, interps: {n: c[0] for n, c in interps.items()}
AP.invert_hypothesis_direction = lambda texts, model, host: (INVERT_CALLS.append(list(texts)) or ([f"NOT {t}" for t in texts], [{"in": t} for t in texts]))
AP.normalize_hypothesis_register = lambda texts, model, host: (list(texts), [{"rewritten": t} for t in texts])
AP.HypotheSAEsProposer.visualize = lambda self, a, b: None
PLANTED = ([1, 0, 3, 2], [-0.9, 0.8, 0.4, 0.1])    # upstream's order: the B-facing neuron first, the dead one third

SELECT_CALLS.clear(); INVERT_CALLS.clear()
hyps_on, logs_on, _ = make(native_invert_negatives=True).propose(list(A), list(B))
check("ON: the B-facing neuron is interpreted and inverted, the dead one is out, order = upstream's",
      [h["hypothesis"] for h in hyps_on] == ["NOT text-concept-1", "text-concept-0", "text-concept-2"]
      and INVERT_CALLS == [["text-concept-1"]])
check("ON: the logs flag the inverted neuron and keep its signed selection score",
      [l["inverted"] for l in logs_on] == [True, False, False] and logs_on[0]["selection_score"] == -0.9
      and logs_on[0]["interpretation"] == "text-concept-1" and logs_on[0]["hypothesis"] == "NOT text-concept-1")
check("ON: the inverted neuron's per-image scores are negated, so the A-facing statement scores in its own direction",
      max(hyps_on[0]["scores2"]) < 0 and all(s == 0 for s in hyps_on[0]["scores1"]) and min(hyps_on[1]["scores1"]) > 0)
check("ON: the native path leaves the unified-layer fields (p, q) out", "p" not in hyps_on[0] and "q" not in hyps_on[0])
check("ON: lasso was asked for H = n_select (4 at 16 captions: M = 16, M // 4)", SELECT_CALLS[-1] == {"n_select": 4, "method": "lasso", "n_neurons": 4})

SELECT_CALLS.clear(); INVERT_CALLS.clear()
hyps_off, logs_off, _ = make().propose(list(A), list(B))
check("OFF (the default): the B-facing neuron is dropped, nothing inverted, the rest as before",
      [h["hypothesis"] for h in hyps_off] == ["text-concept-0", "text-concept-2"] and INVERT_CALLS == []
      and [l["inverted"] for l in logs_off] == [False, False])

print(f"\nOK {len(PASSED)} checks passed")
