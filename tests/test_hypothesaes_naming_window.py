"""The HypotheSAEs adapter names only the neurons the judge will read (`proposer.interpret_limit`).
Run: python tests/test_hypothesaes_naming_window.py   (CPU only, no server, no model download)

Every HypotheSAEs arm ranks with NullRanker and no sort key, so the order the judge sees IS the selection order, fixed
before any neuron is named; the text decides only the verdict on the first `evaluator.n_hypotheses` and whether two
finished hypotheses collapse under main.py's whitespace dedup (then the next one moves up). Naming every selected
neuron would pay the interpretation and fidelity-scoring stage for neurons nobody reads.

What must hold:
  * the window: `auto` (default) = the judge's window when main.py's `downstream` facts say the order is final
    (NullRanker, no sort key) and a judge window exists, else every neuron; `all`; `judged`; an int; the explicit
    forms are refused under a reordering ranker;
  * captions mode end to end: naming proceeds in selection order, a dedup collision inside the window triggers a
    top-up of exactly one more neuron, naming stops at `window` distinct finished hypotheses; the returned list is a
    PREFIX of the all-at-once list (same strings, same per-image scores); a failed naming still fails fast, or is
    topped up under allow_failed_interpretations; the naming record names the unnamed neurons;
  * image mode: a later round replays the describer's draw stream over the neurons named earlier, so every region
    sees exactly the reference images a single all-at-once call shows it;
  * main.py passes `downstream`.
"""
import os
import sys
import types

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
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


DS_NULL = {"ranker_method": "NullRanker", "ranker_sort_key": None, "evaluator_method": "LLMEvaluator", "evaluator_n_hypotheses": 5}
DS_CLIP = {**DS_NULL, "ranker_method": "CLIPRanker", "ranker_sort_key": "auroc"}
DS_SORTED = {**DS_NULL, "ranker_sort_key": "auroc"}
DS_NOJUDGE = {**DS_NULL, "evaluator_method": "NullEvaluator"}
BASE = {"model": "fake/vlm", "captioner": {"model": "fake/vlm", "prompt": "CAPTIONING_PROMPT"}, "context_mode": "no_context",
        "num_hypotheses": 10, "paper_faithful": False}


def make(**over):
    return AP.HypotheSAEsProposer({**BASE, **over}, np.random.default_rng(0))


# ---- 1. the window ------------------------------------------------------------------------------------------------
check("auto without downstream facts (constructed outside main.propose) names every neuron",
      make().naming_window is None and "every selected neuron" in make().naming_reason)
check("auto under NullRanker without a sort key and with a judge = the judge's window", make(downstream=DS_NULL).naming_window == 5)
check("auto under CLIPRanker names every neuron (the text decides the order there)", make(downstream=DS_CLIP).naming_window is None)
check("auto under NullRanker WITH a sort key names every neuron", make(downstream=DS_SORTED).naming_window is None)
check("auto without a judge names every neuron", make(downstream=DS_NOJUDGE).naming_window is None)
check("interpret_limit: all", make(downstream=DS_NULL, interpret_limit="all").naming_window is None)
check("interpret_limit: judged", make(downstream=DS_NULL, interpret_limit="judged").naming_window == 5)
check("interpret_limit: judged under a reordering ranker is refused", raises(lambda: make(downstream=DS_CLIP, interpret_limit="judged"), "may reorder"))
check("interpret_limit: judged without a judge window is refused", raises(lambda: make(downstream=DS_NOJUDGE, interpret_limit="judged"), "n_hypotheses"))
check("an explicit int", make(downstream=DS_NULL, interpret_limit=3).naming_window == 3)
check("an explicit int under a sort key is refused", raises(lambda: make(downstream=DS_SORTED, interpret_limit=3), "may reorder"))
check("bad values are refused", raises(lambda: make(interpret_limit=0), "interpret_limit") and raises(lambda: make(interpret_limit="five"), "interpret_limit")
      and raises(lambda: make(interpret_limit=True), "interpret_limit"))
check("the dedup key is main.py's: whitespace runs collapsed, ends stripped", AP._whitespace_key("  a   train\n") == "a train")

# ---- 2. captions mode end to end -----------------------------------------------------------------------------------
# Fakes at the seams: caption_dataset, _embed, train_sae (planted activations), select_neurons (planted order), the
# upstream interpreter (records which neurons it is asked about), the fidelity pick, the two LLM rewrites, wandb images.
N = 60                                   # per side: 120 captions -> (M, K) = (32, 4), n_select = min(10, M // 4) = 8
A = [{"path": f"/img/a{i}.jpg", "caption": f"caption a{i} alpha"} for i in range(N)]
B = [{"path": f"/img/b{i}.jpg", "caption": f"caption b{i} beta"} for i in range(N)]
D = 6


def planted_text_activations():
    Z = np.zeros((2 * N, 10), dtype=np.float32)
    for n in range(8):                   # eight A-facing neurons, decreasing strength; 8 and 9 dead
        Z[:N, n] = np.linspace(1.0, 2.0, N) * (8 - n)
    return Z


NA = NB = 16                             # image mode (section 3): 16 + 16 images, 4 neurons
IA = [{"path": f"/img/ia{i}.jpg"} for i in range(NA)]
IB = [{"path": f"/img/ib{i}.jpg"} for i in range(NB)]


def planted_image_activations():
    Z = np.zeros((NA + NB, 4), dtype=np.float32)
    Z[:NA, 0] = np.linspace(1.0, 2.0, NA)
    Z[NA:, 1] = np.linspace(1.0, 2.0, NB)
    Z[:, 2] = 1.0
    return Z


class FakeSAE:
    def __init__(self, n_rows):
        self.n_rows = n_rows

    def get_activations(self, X, show_progress=False):
        return planted_text_activations() if self.n_rows == 2 * N else planted_image_activations()


def fake_select_neurons(activations, target, n_select, method, classification=True):
    idx = list(range(8))[:n_select]
    return idx, [float(8 - i) for i in idx]


INTERP_CALLS = []
NAMES = {n: f"concept-{n}" for n in range(8)}
NAMES[3] = "concept-1"                   # neuron 3 names to the same text as neuron 1: main.py would collapse them
FAIL = set()


class FakeInterpreter:
    def __init__(self, **kw):
        pass

    def interpret_neurons(self, texts, activations, neuron_indices, config):
        INTERP_CALLS.append([int(n) for n in neuron_indices])
        return {int(n): ([] if int(n) in FAIL else [NAMES[int(n)], "alt"]) for n in neuron_indices}


REG_CALLS = []
AP.select_neurons = fake_select_neurons
AP.caption_dataset = lambda *a, **k: None
AP.HypotheSAEsProposer._embed = lambda self, texts: np.ones((len(texts), D), np.float32)
AP.train_sae = lambda embeddings, M, K, **kw: FakeSAE(embeddings.shape[0])
AP.NeuronInterpreter = FakeInterpreter
AP.HypotheSAEsProposer._pick_best_interpretations = lambda self, interp, texts, acts, interps: {n: (c[0] if c else None) for n, c in interps.items()}
AP.invert_hypothesis_direction = lambda texts, model, host: ([f"NOT {t}" for t in texts], [{"in": t} for t in texts])
AP.normalize_hypothesis_register = lambda texts, model, host: (REG_CALLS.append(list(texts)) or (list(texts), [{"rewritten": t} for t in texts]))
AP.HypotheSAEsProposer.visualize = lambda self, a, b: None

INTERP_CALLS.clear(); REG_CALLS.clear()
hyps_w, logs_w, _ = make(downstream=DS_NULL).propose(list(A), list(B))
check("window 5: the first five neurons are named, the collision (neuron 3 -> 'concept-1') tops up ONE more, then naming stops",
      INTERP_CALLS == [[0, 1, 2, 3, 4], [5]])
check("...the returned list is the six named neurons in selection order, the duplicate still in it (main.py dedups)",
      [h["hypothesis"] for h in hyps_w] == ["concept-0", "concept-1", "concept-2", "concept-1", "concept-4", "concept-5"])
nm = logs_w[0]["naming"]
check("...the naming record: window 5, 8 selected, 6 named in 2 rounds, neurons 6 and 7 unnamed with their statistic",
      nm["window"] == 5 and nm["n_selected"] == 8 and nm["n_named"] == 6 and nm["n_rounds"] == 2
      and [u["neuron_idx"] for u in nm["unnamed"]] == [6, 7] and nm["unnamed"][0]["selection_score"] == 2.0 and nm["limit"] == "auto")
check("...register normalisation ran once per round, on that round's names", REG_CALLS == [["concept-0", "concept-1", "concept-2", "concept-1", "concept-4"], ["concept-5"]])
INTERP_CALLS.clear()
hyps_a, logs_a, _ = make().propose(list(A), list(B))
check("no downstream facts: all eight named in one call, one round, window None",
      INTERP_CALLS == [list(range(8))] and len(hyps_a) == 8 and logs_a[0]["naming"]["window"] is None and logs_a[0]["naming"]["n_rounds"] == 1
      and logs_a[0]["naming"]["unnamed"] == [])
check("the windowed result is a PREFIX of the all-at-once result: same strings, same per-image scores, same selection scores",
      [h["hypothesis"] for h in hyps_a[:6]] == [h["hypothesis"] for h in hyps_w]
      and all(h1["scores1"] == h2["scores1"] and h1["scores2"] == h2["scores2"] for h1, h2 in zip(hyps_w, hyps_a))
      and [l["selection_score"] for l in logs_a[:6]] == [l["selection_score"] for l in logs_w])
INTERP_CALLS.clear()
hyps_3, logs_3, _ = make(downstream=DS_NULL, interpret_limit=3).propose(list(A), list(B))
check("interpret_limit: 3 names three distinct neurons and stops", INTERP_CALLS == [[0, 1, 2]] and len(hyps_3) == 3 and logs_3[0]["naming"]["limit"] == "3")
INTERP_CALLS.clear()
hyps_20, _, _ = make(downstream={**DS_NULL, "evaluator_n_hypotheses": 20}).propose(list(A), list(B))
check("a window wider than the selection names everything in one round", INTERP_CALLS == [list(range(8))] and len(hyps_20) == 8)
FAIL.add(2)
check("a failed naming inside the window still fails fast by default",
      raises(lambda: make(downstream=DS_NULL).propose(list(A), list(B)), "Refusing to continue"))
INTERP_CALLS.clear()
hyps_f, logs_f, _ = make(downstream=DS_NULL, allow_failed_interpretations=True).propose(list(A), list(B))
check("under allow_failed_interpretations the failed neuron AND the collision are topped up (two more neurons), the drop is counted",
      INTERP_CALLS == [[0, 1, 2, 3, 4], [5, 6]]
      and [h["hypothesis"] for h in hyps_f] == ["concept-0", "concept-1", "concept-1", "concept-4", "concept-5", "concept-6"]
      and logs_f[0]["n_failed_interpretations"] == 1 and logs_f[0]["naming"]["n_named"] == 7
      and [u["neuron_idx"] for u in logs_f[0]["naming"]["unnamed"]] == [7])
FAIL.clear()

# ---- 3. image mode: the describer's draw stream is replayed across rounds ---------------------------------------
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


DRAWS = []


class SamplingFakeDescriber:
    """Draws exactly as components.describers.ImageVLMDescriber does (sample_region_images, in order, from the rng it is given) and
    records the reference images each region was shown."""

    def __init__(self, cfg):
        self.n = cfg["num_images_per_side"]

    def describe(self, regions, d1, d2, rng):
        out = []
        for r in regions:
            t, ref = KD.sample_region_images(r, d1, d2, self.n, False, "top_divergence", rng)
            DRAWS.append((int(r.region_id), tuple(ref)))
            out.append(RegionDescription(region_id=r.region_id, hypotheses=[f"img-concept-{r.region_id}"], describer="fake",
                                         target_paths=t, reference_paths=ref, raw_output="* x"))
        return out


KD.make_describer = lambda cfg, *, model, vlm_hostname, prompts: SamplingFakeDescriber(cfg)
KE.make_embedder = lambda cfg, clip_hostname="localhost": FakeEmbedder()
KC.EmbeddingCache = FakeCache
EMB = {"method": "hf_clip", "model": "fake/clip", "pooling": "projected_cls", "preprocessing": {"resize": "letterbox", "size": 336}}
SEL = {"method": "fisher_bh", "direction": "marginal", "invert_negatives": True, "num_hypotheses": 10, "rank_by": "p", "gate": False}
pi = make(input_modality="images", embedding=EMB, selection=SEL)
Z = planted_image_activations()
items = IA + IB
DRAWS.clear(); pi._interpret_neurons_from_images(items, Z, [0, 1], seed=7); all_at_once = dict(DRAWS)
DRAWS.clear(); pi._interpret_neurons_from_images(items, Z, [0], seed=7); first = dict(DRAWS)
DRAWS.clear(); pi._interpret_neurons_from_images(items, Z, [1], seed=7, replay=[0]); second = dict(DRAWS)
DRAWS.clear(); pi._interpret_neurons_from_images(items, Z, [1], seed=7); naive = dict(DRAWS)
check("round 1 shows region 0 the reference images a single all-at-once call shows it", first == {0: all_at_once[0]})
check("round 2 WITH the replay shows region 1 exactly what the all-at-once call shows it, and names only region 1",
      second == {1: all_at_once[1]})
check("without the replay the stream restarts and region 1 would see other reference images (the check has teeth)",
      naive[1] != all_at_once[1])
check("the draws are a real sample: 10 of the 16 silent images", len(all_at_once[1]) == 10 and all(p.startswith("/img/ia") for p in all_at_once[1]))
hyps_i, logs_i, _ = make(input_modality="images", embedding=EMB, selection=SEL,
                         downstream={**DS_NULL, "evaluator_n_hypotheses": 1}).propose(list(IA), list(IB))
check("images mode under a window of 1 names the first neuron only and records the other as unnamed with its p",
      len(hyps_i) == 1 and logs_i[0]["naming"]["n_named"] == 1 and [u["neuron_idx"] for u in logs_i[0]["naming"]["unnamed"]] == [1]
      and "p" in logs_i[0]["naming"]["unnamed"][0] and logs_i[0]["image_interpretation"]["candidates"] == [f"img-concept-{logs_i[0]['neuron_idx']}"])

# ---- 4. main.py --------------------------------------------------------------------------------------------------
main_src = open(os.path.join(REPO, "main.py")).read()
check("main.propose passes the ranker method / sort key and the evaluator method / n_hypotheses as proposer.downstream",
      'proposer_args["downstream"]' in main_src and '"ranker_sort_key": (args.get("ranker") or {}).get("sort_key")' in main_src
      and '"evaluator_n_hypotheses": (args.get("evaluator") or {}).get("n_hypotheses")' in main_src)

print(f"\nOK {len(PASSED)} checks passed")
