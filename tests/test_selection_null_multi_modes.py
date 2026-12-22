"""HypotheSAEs and ProtoSim in the null- and multiple-difference modes (components/difference_modes.py).
Multiple differences keep the single-difference selection and ranking. No approach with a statistical test answers "no
difference" during the run: the selection layer logs every screened candidate's p-value with BH / Storey summaries
(null_statistics), and tools/null_eval.py decides after the run.
Run: PYTHONPATH=external/HypotheSAEs python tests/test_selection_null_multi_modes.py   (CPU only, no server, no model)
What must hold:
  * components.difference_modes.selection_no_difference: always False; in null mode a selection without null_statistics is
    refused;
  * HypotheSAEs (captions, the shared selection layer, fisher_bh AND lasso) end to end with planted activations:
    - null mode returns single mode's hypotheses on a clear A-facing neuron AND on a null set (no in-run cut);
    - the selection summary in the logs carries null_statistics: one p per screened candidate, the hypotheses' "p" members of it;
    - multi mode = single mode's selection and order, every selected neuron named (main.py's window of 25);
    - the native selection path (no `selection:` block) refuses null mode;
  * ProtoSim (shared layer, fisher_bh and lasso, the paper arm configs/arms/protosim.yaml) end to end with a fake bank: null
    mode = single mode on both sets, the logs carry null_statistics, every hypothesis carries its selection p, a member of
    the family;
  * the paper arms: every HypotheSAEs / ProtoSim arm of the main table and the selection ablation declares
    [single, null, multi]; the HypotheSAEs ones ranked by the lasso weight carry proposer_modes.null.interpret_limit: all (a
    rule's significant top 5 can reach past the judged window), the others no proposer_modes; the context-ablation arms
    stay single-mode.
"""
import glob
import os
import sys
import tempfile
from types import SimpleNamespace

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from tests.optional_protosim import AVAILABLE as PROTOSIM_AVAILABLE, skipped as protosim_skipped  # noqa: E402
sys.path.insert(0, os.path.join(REPO, "external", "ProtoSim"))
os.chdir(REPO)
for _k in ("AD_DIFF_CACHE_ROOT", "AD_DIFF_CACHE_BACKEND", "AD_DIFF_CACHE_SALT_PROTO_ACT"):
    os.environ.pop(_k, None)
_TMP = tempfile.mkdtemp(prefix="null_multi_modes_")
os.environ["AD_DIFF_CACHE_DELTA"] = os.path.join(_TMP, "delta")      # never the repo-local LMDB
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from components import difference_modes as DM  # noqa: E402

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


DS = {"ranker_method": "NullRanker", "ranker_sort_key": None, "evaluator_method": "LLMEvaluator", "evaluator_n_hypotheses": 5}
DS_NULL = {**DS, "difference_mode": "null"}
DS_MULTI = {**DS, "difference_mode": "multi", "evaluator_n_hypotheses": DM.MULTI_MAX_HYPOTHESES}

# ---- 1. the helper ------------------------------------------------------------------------------------------------------------
NS_OK = {"null_statistics": {"m": 1, "p_values": [0.5]}, "any_significant": False}
check("selection_no_difference: never answers 'no difference', in any mode, whatever any_significant says",
      not DM.selection_no_difference({}, {"any_significant": False}, "x")
      and not DM.selection_no_difference({"downstream": DS_MULTI}, {"any_significant": False}, "x")
      and not DM.selection_no_difference({"downstream": DS_NULL}, NS_OK, "x")
      and not DM.selection_no_difference({"downstream": DS_NULL}, {**NS_OK, "any_significant": True}, "x"))
check("selection_no_difference: null mode without null_statistics is refused",
      raises(lambda: DM.selection_no_difference({"downstream": DS_NULL}, None, "X"), "null_statistics")
      and raises(lambda: DM.selection_no_difference({"downstream": DS_NULL}, {"any_significant": False}, "X"), "null_statistics"))

# ---- 2. HypotheSAEs, captions mode, the shared selection layer --------------------------------------------------------------
import hypothesaes.adiff_proposer as AP  # noqa: E402

N, NEUR = 60, 10
A = [{"path": f"/img/a{i}.jpg", "caption": f"caption a{i}"} for i in range(N)]
B = [{"path": f"/img/b{i}.jpg", "caption": f"caption b{i}"} for i in range(N)]


def planted(signal):
    """Neurons 0..8 fire on every third row of BOTH sides (equal rates: never A-facing); neuron 9 fires on 7 A rows and 4 B
    rows (an A excess, one-sided Fisher p ~0.27: never significant). signal: neuron 0 fires on every A row and no B row."""
    Z = np.zeros((2 * N, NEUR), dtype=np.float32)
    for j in range(9):
        Z[np.arange(2 * N) % 3 == j % 3, j] = 1.0 + 0.1 * j
    Z[:7, 9] = 1.5
    Z[N:N + 4, 9] = 1.5
    if signal:
        Z[:N, 0] = np.linspace(2.0, 3.0, N)
        Z[N:, 0] = 0.0
    return Z


STATE = {"signal": True}
INTERP = []


class FakeSAE:
    def get_activations(self, X, show_progress=False):
        return planted(STATE["signal"])


class FakeInterpreter:
    def __init__(self, **kw):
        pass

    def interpret_neurons(self, texts, activations, neuron_indices, config):
        INTERP.append([int(n) for n in neuron_indices])
        return {int(n): [f"concept-{int(n)}"] for n in neuron_indices}


AP.caption_dataset = lambda *a, **k: None
AP.HypotheSAEsProposer._embed = lambda self, texts: np.ones((len(texts), 6), np.float32)
AP.train_sae = lambda embeddings, M, K, **kw: FakeSAE()
AP.NeuronInterpreter = FakeInterpreter
AP.HypotheSAEsProposer._pick_best_interpretations = lambda self, interp, texts, acts, interps: {n: (c[0] if c else None) for n, c in interps.items()}
AP.invert_hypothesis_direction = lambda texts, model, host: (list(texts), [{} for _ in texts])
AP.normalize_hypothesis_register = lambda texts, model, host: (list(texts), [{"rewritten": t} for t in texts])
AP.HypotheSAEsProposer.visualize = lambda self, a, b: None
AP.HypotheSAEsProposer._check_thinking_toggle = lambda self: None


def hs(method, downstream, signal, selection=True):
    STATE["signal"] = signal
    INTERP.clear()
    args = {"model": "fake/vlm", "captioner": {"model": "fake/vlm", "prompt": "CAPTIONING_PROMPT"}, "context_mode": "no_context",
            "num_hypotheses": 10, "paper_faithful": False, "downstream": downstream}
    if selection:
        args["selection"] = {"method": method, "direction": "marginal", "invert_negatives": False, "num_hypotheses": 10,
                             "rank_by": "weight" if method == "lasso" else "p", "gate": False,
                             **({"lasso_model": "logistic"} if method == "lasso" else {})}
    hyps, logs, _ = AP.HypotheSAEsProposer(args, np.random.default_rng(0)).propose(list(A), list(B))
    return [h["hypothesis"] if isinstance(h, dict) else h for h in hyps], logs, [n for call in INTERP for n in call]


for method in ("fisher_bh", "lasso"):
    h_single, _, _ = hs(method, DS, True)
    h_null, logs_null, _ = hs(method, DS_NULL, True)
    check(f"HypotheSAEs {method}: a clear A-facing neuron -> null mode returns single mode's hypotheses",
          h_single and h_null == h_single and h_single[0] == "concept-0")
    fam = logs_null[0]["selection_summary"]["null_statistics"]
    check(f"HypotheSAEs {method}: the logs carry null_statistics -- one p per screened candidate (fisher, one-sided)",
          fam["m"] == logs_null[0]["selection_summary"]["n_candidates"] == len(fam["p_values"]) and fam["test"] == "fisher"
          and fam["alternative"] == "greater" and fam["min_q_bh"] < 0.05)
    h_nn, logs_nn, named_nn = hs(method, DS_NULL, False)
    h_ns, _, named_ns = hs(method, DS, False)
    check(f"HypotheSAEs {method}: the null set -> null mode returns single mode's list (no in-run cut), no "
          "no_difference_answer", h_nn == h_ns and named_nn == named_ns
          and not any((l or {}).get("no_difference_answer") for l in logs_nn)
          and logs_nn[0]["selection_summary"]["null_statistics"]["min_q_bh"] > 0.05)
    h_multi, _, named_multi = hs(method, DS_MULTI, True)
    h_all, _, named_all = hs(method, {**DS, "evaluator_n_hypotheses": None}, True)
    check(f"HypotheSAEs {method}: multi mode = single mode's selection order, every selected neuron named (window 25)",
          h_multi == h_all and named_multi == named_all and h_multi[:len(h_single)] == h_single[:len(h_multi)])
check("HypotheSAEs: the native selection path (no selection block) refuses null mode",
      raises(lambda: hs("fisher_bh", DS_NULL, True, selection=False), "null_statistics"))

# ---- 3. ProtoSim, the shared selection layer, a fake bank ---------------------------------------------------------------------
if PROTOSIM_AVAILABLE:
    import torch  # noqa: E402
    from PIL import Image  # noqa: E402
    import addiff_analysis as AA  # noqa: E402
    import addiff_proposer as PS  # noqa: E402

    rng = np.random.default_rng(3)
    PA, PB = [], []
    for i in range(12):
        for side, lst in (("a", PA), ("b", PB)):
            p = os.path.join(_TMP, f"{side}{i}.png")
            Image.fromarray((rng.random((64, 96, 3)) * 255).astype(np.uint8)).save(p)
            lst.append(p)
    KP = 8
    PSTATE = {"signal": True}
    CAPTIONS = []


    def fake_load(checkpoint, num_prototypes, device="cuda"):
        model = SimpleNamespace(protoAT=SimpleNamespace(prototypes=SimpleNamespace(data=torch.ones(KP, 16)), num_prototypes=KP))
        return model, SimpleNamespace(patch_size=16, output_dir="/data/banks/ad_v06_c_dinov3l")   # = the base arm's bank_corpus


    def fake_forward(net, paths, readout, batch_size, device, num_workers, return_aspects):
        assign = np.zeros((len(paths), 196), dtype=np.int32)
        for r, p in enumerate(paths):
            a_side = os.path.basename(p).startswith("a")
            i = int(os.path.basename(p)[1:].split(".")[0])
            assign[r, :] = 3 + (np.arange(196) + i) % (KP - 3)        # filler: prototypes 3..7 on both sides alike
            if PSTATE["signal"] and a_side:
                assign[r, :120] = 1                                    # signal: prototype 1 on every A image, never on B
            if (a_side and i < 5) or (not a_side and i < 3):
                assign[r, 120:140] = 2                                 # prototype 2: 5 A vs 3 B images (not significant)
        return None, assign, np.full(len(paths), 1.5)


    PS.load_protosim = fake_load
    AA.compute_activations = fake_forward
    PS.get_vlm_output = lambda images, prompt, model, hostname, **kw: (CAPTIONS.append(1) or f"name {os.path.basename(str(images))[:12]}")
    PS.invert_hypothesis_direction = lambda texts, model, host: (list(texts), [{} for _ in texts])
    PS.normalize_hypothesis_register = lambda texts, model, host: (list(texts), [])
    pbase = yaml.safe_load(open(os.path.join(REPO, "configs", "arms", "protosim.yaml")))["proposer"]
    ckpt = os.path.join(_TMP, "fake_bank.pth")
    open(ckpt, "wb").write(b"bank")


    def ps(method, downstream, signal, full=False):
        PSTATE["signal"] = signal
        CAPTIONS.clear()
        sel = {"method": method, "direction": "marginal", "invert_negatives": False, "num_hypotheses": 5, "min_support": 2,
               "rank_by": "weight" if method == "lasso" else "p", "gate": False, **({"lasso_model": "logistic"} if method == "lasso" else {})}
        args = {**pbase, "checkpoint": ckpt, "num_prototypes": KP, "device": "cpu", "montage_dir": os.path.join(_TMP, f"m-{method}"),
                "montage_examples": 3, "cache_activations": False, "selection": sel, "downstream": downstream}
        hyps, logs, _ = PS.ProtoSimProposer(dict(args), np.random.default_rng(0)).propose([{"path": p} for p in PA], [{"path": p} for p in PB])
        if full:
            return hyps, logs
        return [(h["hypothesis"], h["prototype"]) for h in hyps], logs, len(CAPTIONS)


    for method in ("fisher_bh", "lasso"):
        s_single, _, _ = ps(method, DS, True)
        s_null, _, _ = ps(method, DS_NULL, True)
        check(f"ProtoSim {method}: a clear A-facing prototype -> null mode returns single mode's hypotheses",
              s_single and s_null == s_single and s_single[0][1] == 1)
        n_null, n_logs, n_caps = ps(method, DS_NULL, False)
        n_single, n_single_logs, _ = ps(method, DS, False)
        check(f"ProtoSim {method}: the null set -> null mode = single mode (no in-run cut), no no_difference_answer",
              n_null == n_single and not any((l or {}).get("no_difference_answer") for l in n_logs + n_single_logs))
        hy, lg = ps(method, DS_NULL, True, full=True)
        fams = [l["null_statistics"] for l in lg]
        check(f"ProtoSim {method}: every log row carries the same null_statistics; every hypothesis's p is a member of it",
              fams and all(f == fams[0] for f in fams) and fams[0]["m"] == len(fams[0]["p_values"])
              and all(h["p"] in fams[0]["p_values"] for h in hy))
        s_multi, _, _ = ps(method, DS_MULTI, True)
        check(f"ProtoSim {method}: multi mode = single mode (same prototypes, same order)", s_multi == s_single)
else:
    protosim_skipped('ProtoSim in the null- and multiple-difference modes')

# ---- 4. the paper arms -------------------------------------------------------------------------------------------------------
ARMS = os.path.join(REPO, "configs", "arms")
arms = {os.path.relpath(f, ARMS): yaml.safe_load(open(f)) for f in glob.glob(os.path.join(ARMS, "**", "*.yaml"), recursive=True)}
arms = {k: d for k, d in arms.items() if d["proposer"]["method"] in ("HypotheSAEsProposer", "ProtoSimProposer")}
moded = {k: d for k, d in arms.items() if not k.startswith("context_ablation/")}
ok = True
for k, d in moded.items():
    weight = (d["proposer"].get("selection") or {}).get("rank_by") == "weight" and d["proposer"]["method"] == "HypotheSAEsProposer"
    ok &= d.get("difference_modes") == ["single", "null", "multi"]
    ok &= (d.get("proposer_modes") == {"null": {"interpret_limit": "all"}}) if weight else ("proposer_modes" not in d)
check(f"the {len(moded)} main-table and selection-ablation arms declare [single, null, multi]; the lasso-weight-ranked "
      "HypotheSAEs ones carry proposer_modes.null.interpret_limit: all, the others no proposer_modes block",
      len(moded) == 14 and ok)
ctx = [d for k, d in arms.items() if k.startswith("context_ablation/")]
check(f"the context-ablation arms of these approaches stay single-mode ({len(ctx)} files)",
      len(ctx) == 3 and all("difference_modes" not in d and "proposer_modes" not in d for d in ctx))
print(f"OK {len(PASSED)} checks passed")
