"""The CLIP ranker's diversity re-ranking in multi mode: h_0 = the plain top-AUROC hypothesis, every later pick maximises
(AUROC - 0.5) * prod_j (1 - cos(h_j, h_c)) over the picked h_j, cos = the raw SigLIP 2 text-text cosine; set only by an arm's
ranker_modes.multi block.

Run: python tests/test_ranker_multi_redundancy.py   (CPU only, no server: fake embeddings)

What must hold:
  * redundancy_greedy_order: the formula, step by step, against an independent loop and a hand-worked example; the first pick is
    the plain top row with weight 1; ties go to the plain order; an identical text gets weight 0; malformed input is refused;
  * CLIPRanker.redundancy_rerank: re-orders rerank_hypotheses()'s rows without a new embedding request, keeps every field of a
    row and adds plain_rank / multi_score / multi_weight; refuses an unknown method, a non-AUROC sort, rows out of AUROC order and
    rows whose texts it did not embed;
  * main.rank: the arm's ranker_modes block applies in multi mode only (single mode ranks as without it, rows identical);
    multi_redundancy outside multi mode, or on a ranker without text embeddings, is refused; ranker_modes is validated like
    proposer_modes (declared modes only, never the ranker's method or model);
  * the two-stage image- and caption-based arms declare [single, "null", multi] with ranker_modes.multi.multi_redundancy =
    text_cosine; their no-diversity-re-ranking variants declare multi only and carry no ranker_modes.
"""
import os
import sys

os.environ.setdefault("WANDB_MODE", "offline")
os.environ.setdefault("WANDB_SILENT", "true")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)
os.environ.pop("AD_DIFF_CACHE_ROOT", None)
os.environ.pop("AD_DIFF_CACHE_BACKEND", None)
import numpy as np  # noqa: E402
import yaml  # noqa: E402

import components.ranker as R  # noqa: E402
from components import difference_modes as DM  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


def same(x, y):
    """Deep equality for rows that carry numpy score vectors (the render spec)."""
    if isinstance(x, dict) and isinstance(y, dict):
        return x.keys() == y.keys() and all(same(x[k], y[k]) for k in x)
    if isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)):
        return len(x) == len(y) and all(same(a, b) for a, b in zip(x, y))
    if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
        return np.array_equal(np.asarray(x), np.asarray(y))
    return x == y or (isinstance(x, float) and isinstance(y, float) and np.isnan(x) and np.isnan(y))


def raises(fn, needle=None):
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        return needle is None or needle in str(e)
    return False


# ---- 1. the greedy order ------------------------------------------------------------------------------------------------------
def reference(a, C):
    """An independent loop over the formula: recompute every remaining candidate's product from scratch."""
    picked, left = [], list(range(len(a)))
    while left:
        def score(c):
            w = 1.0
            for j in picked:
                w *= 1.0 - C[j][c]
            return (a[c] - 0.5) * w
        b = max(left, key=lambda c: (score(c), -c))
        picked.append(b)
        left.remove(b)
    return picked


a = [0.95, 0.93, 0.90, 0.60, 0.40]
C = np.array([[1.0, 0.90, 0.50, 0.30, 0.20],
              [0.90, 1.0, 0.55, 0.30, 0.20],
              [0.50, 0.55, 1.0, 0.30, 0.20],
              [0.30, 0.30, 0.30, 1.0, 0.20],
              [0.20, 0.20, 0.20, 0.20, 1.0]])
order, scores, weights = R.redundancy_greedy_order(a, C)
# by hand: h0 = 0 (0.45). w = 1 - C[0]: 0.10 / 0.50 / 0.70 / 0.80 -> scores 0.043 / 0.200 / 0.070 / -0.080 -> 2.
# w *= 1 - C[2]: 0.045 / 0.49 / 0.64 -> 0.019 / 0.049 / -0.064 -> 3; then 1 (0.43 * 0.045 * 0.7), then 4.
check("the hand-worked example: order 0, 2, 3, 1, 4", order == [0, 2, 3, 1, 4])
check("...and the scores / weights at each pick", np.allclose(scores, [0.45, 0.20, 0.049, 0.43 * 0.045 * 0.7, -0.1 * 0.64 * 0.8 * 0.8])
      and np.allclose(weights, [1.0, 0.5, 0.49, 0.045 * 0.7, 0.64 * 0.8 * 0.8]))
check("the paraphrase of h_0 (row 1, plain rank 2) falls behind a distinct candidate", order.index(1) > order.index(2))
rng = np.random.default_rng(7)
ok = True
for _ in range(200):
    n = int(rng.integers(2, 31))
    aa = np.sort(rng.uniform(0.3, 1.0, n))[::-1]
    E = rng.normal(size=(n, 16)) + 3.0          # anisotropic like SigLIP's text space: every cosine is high
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    o, s, w = R.redundancy_greedy_order(aa, E @ E.T)
    ok &= o == reference(list(aa), (E @ E.T).tolist()) and o[0] == 0 and w[0] == 1.0 and sorted(o) == list(range(n))
check("200 random configs (2-30 candidates): the order equals the independent loop; first pick = plain top, weight 1", ok)
o, _, _ = R.redundancy_greedy_order([0.8, 0.8, 0.8], np.eye(3))
check("ties go to the plain order", o == [0, 1, 2])
o, s, w = R.redundancy_greedy_order([0.9, 0.9, 0.7], np.array([[1, 1, 0.2], [1, 1, 0.2], [0.2, 0.2, 1]], float))
check("an identical text gets weight 0 after its twin: behind every candidate with AUROC > 0.5", o == [0, 2, 1] and w[2] == 0.0)
check("malformed input is refused (shape, NaN)",
      raises(lambda: R.redundancy_greedy_order([0.9, 0.8], np.eye(3)), "cosine matrix")
      and raises(lambda: R.redundancy_greedy_order([0.9, float("nan")], np.eye(2)), "non-finite"))

# ---- 2. CLIPRanker.redundancy_rerank, fake embeddings -------------------------------------------------------------------------
d, n1, n2 = 8, 400, 400
F1 = rng.normal(0, 0.3, size=(n1, d))
F2 = rng.normal(0, 0.3, size=(n2, d))
F1[:, 0] += 1.0                      # concept X on every A image
F1[: n1 // 2, 1] += 1.0              # concept Y on half of the A images
TEXT = {"x objects": np.eye(d)[0], "x things": np.eye(d)[0] + 0.05 * np.eye(d)[7], "y objects": np.eye(d)[1],
        "noise": np.eye(d)[5], "group 1": np.eye(d)[2], "group 2": np.eye(d)[3]}
emb_calls = []


def fake_get_embeddings(inputs, model, modality, hostname, max_workers=1):
    emb_calls.append((modality, len(inputs)))
    if modality == "image":
        return np.stack([F1[int(p[1:])] if p[0] == "a" else F2[int(p[1:])] for p in inputs])
    return np.stack([TEXT[t] for t in inputs])


R.get_embeddings = fake_get_embeddings
ARGS = {"method": "CLIPRanker", "model": "m", "max_num_samples": None, "classify_threshold": 0.3, "sort_key": "auroc",
        "sort_descending": True, "defer_plots": "store"}
ds1 = [{"path": f"a{i}"} for i in range(n1)]
ds2 = [{"path": f"b{i}"} for i in range(n2)]
HYPS = ["noise", "y objects", "x things", "x objects"]
ranker = R.CLIPRanker(dict(ARGS), np.random.default_rng(0))
plain = ranker.rerank_hypotheses(list(HYPS), ds1, ds2)
names = [r["hypothesis"] for r in plain]
check("fixture: the plain order puts the two X paraphrases first, then Y", set(names[:2]) == {"x objects", "x things"}
      and names[2] == "y objects")
n_calls = len(emb_calls)
multi = R.CLIPRanker({**ARGS, R.MULTI_REDUNDANCY_KEY: "text_cosine"}, np.random.default_rng(0))
multi.__dict__.update({k: v for k, v in ranker.__dict__.items() if k.startswith("_")})   # the same prepared embeddings
out = multi.redundancy_rerank(plain)
check("multi order: X, then Y, then the X paraphrase", [r["hypothesis"] for r in out][:3] == [names[0], "y objects", names[1]])
check("no new embedding request", len(emb_calls) == n_calls)
check("every row keeps its own fields and gains plain_rank / multi_score / multi_weight",
      all(same({k: v for k, v in r.items() if k not in ("plain_rank", "multi_score", "multi_weight")}, plain[r["plain_rank"]])
          for r in out) and sorted(r["plain_rank"] for r in out) == list(range(len(plain)))
      and out[0]["multi_weight"] == 1.0 and abs(out[0]["multi_score"] - (plain[0]["auroc"] - 0.5)) < 1e-12)
check("refused: an unknown method, a non-AUROC sort, rows out of AUROC order, rows it did not embed",
      raises(lambda: R.CLIPRanker({**ARGS, R.MULTI_REDUNDANCY_KEY: "sigmoid"}, None).redundancy_rerank(plain), "must be one of")
      and raises(lambda: R.CLIPRanker({**ARGS, "sort_key": "diff", R.MULTI_REDUNDANCY_KEY: "text_cosine"}, None)
                 .redundancy_rerank(plain), "sort_key auroc")
      and raises(lambda: multi.redundancy_rerank(list(reversed(plain))), "descending AUROC")
      and raises(lambda: R.CLIPRanker({**ARGS, R.MULTI_REDUNDANCY_KEY: "text_cosine"}, None).redundancy_rerank(plain),
                 "no text embedding"))

# ---- 3. main.rank --------------------------------------------------------------------------------------------------------------
import main as M  # noqa: E402

BLOCK = {"multi": {R.MULTI_REDUNDANCY_KEY: "text_cosine"}}


def run_rank(mode, ranker_over=None, block=BLOCK, modes=("single", "multi")):
    args = {"ranker": {**ARGS, **(ranker_over or {}), "rng": np.random.default_rng(0)}, "hostnames": {}, "wandb": False,
            "proposer": {}, "context_mode": "no_context", DM.MODE_KEY: mode, DM.ARM_MODES_KEY: list(modes)}
    if block is not None:
        args[DM.RANKER_MODES_KEY] = block
    ranked, deferred = M.rank(args, list(HYPS), ds1, ds2, ["group 1", "group 2"], plots="store")
    return ranked, deferred


r_single, d_single = run_rank("single")
r_plain, d_plain = run_rank("single", block=None, modes=("single",))
check("single mode with the block ranks exactly as without it (same order, identical rows)",
      r_single == r_plain == names and same(d_single.scored_hypotheses, d_plain.scored_hypotheses))
r_multi, d_multi = run_rank("multi")
check("multi mode: main.rank returns the greedy order", r_multi == [r["hypothesis"] for r in out]
      and all("multi_score" in r for r in d_multi.scored_hypotheses))
check("multi mode: the ground-truth rows are scored plainly (no greedy fields)",
      not any("multi_score" in r for r in d_multi.scored_groundtruth))
check("multi_redundancy outside multi mode is refused (set directly in the ranker block)",
      raises(lambda: run_rank("single", {R.MULTI_REDUNDANCY_KEY: "text_cosine"}, block=None), "multi_redundancy"))
check("multi_redundancy on a ranker without text embeddings (NullRanker) is refused",
      raises(lambda: run_rank("multi", {"method": "NullRanker", "sort_key": None}), "text embeddings"))
check("ranker_modes: an undeclared mode, an empty entry and a method / model change are refused",
      raises(lambda: DM.ranker_mode_overrides({DM.RANKER_MODES_KEY: BLOCK, DM.ARM_MODES_KEY: ["single"]}, "multi"), "does not declare")
      and raises(lambda: DM.ranker_mode_overrides({DM.RANKER_MODES_KEY: {"multi": {}}, DM.ARM_MODES_KEY: ["single", "multi"]},
                                                  "multi"), "non-empty")
      and raises(lambda: DM.ranker_mode_overrides({DM.RANKER_MODES_KEY: {"multi": {"method": "NullRanker"}},
                                                   DM.ARM_MODES_KEY: ["single", "multi"]}, "multi"), "changes")
      and raises(lambda: DM.ranker_mode_overrides({DM.RANKER_MODES_KEY: {"multi": {"model": "x"}},
                                                   DM.ARM_MODES_KEY: ["single", "multi"]}, "multi"), "changes"))
check("ranker_modes gives {} in single mode and the block in multi mode",
      DM.ranker_mode_overrides({DM.RANKER_MODES_KEY: BLOCK, DM.ARM_MODES_KEY: ["single", "multi"]}, "single") == {}
      and DM.ranker_mode_overrides({DM.RANKER_MODES_KEY: BLOCK, DM.ARM_MODES_KEY: ["single", "multi"]}, "multi") == BLOCK["multi"])

# ---- 4. the arms ---------------------------------------------------------------------------------------------------------------
ok = True
for stem in ("two_stage_image_based", "two_stage_caption_based"):
    arm = yaml.safe_load(open(os.path.join(REPO, "configs", "arms", stem + ".yaml")))
    ok &= (arm[DM.ARM_MODES_KEY] == ["single", "null", "multi"]
           and {k: v for k, v in arm[DM.RANKER_MODES_KEY].items() if k == "multi"} == BLOCK
           and arm["ranker"]["method"] == "CLIPRanker" and arm["ranker"]["sort_key"] == "auroc" and arm["ranker"]["sort_descending"]
           and R.MULTI_REDUNDANCY_KEY not in arm["ranker"] and "proposer_modes" not in arm)
check("the two-stage image- and caption-based arms declare single, null and multi, with the multi ranker block", ok)

# ---- 5. the multi-difference ablation: the same arms without diversity re-ranking ---------------------------------------------
ok, twin_blocks = True, []
for parent, twin in (("two_stage_image_based", "multi_difference/two_stage_image_based_no_diversity_reranking"),
                     ("two_stage_caption_based", "multi_difference/two_stage_caption_based_no_diversity_reranking")):
    t = yaml.safe_load(open(os.path.join(REPO, "configs", "arms", twin + ".yaml")))
    ok &= (t[DM.ARM_MODES_KEY] == ["multi"] and DM.RANKER_MODES_KEY not in t
           and DM.ranker_mode_overrides(t, "multi") == {} and R.MULTI_REDUNDANCY_KEY not in t["ranker"])
    twin_blocks.append(t.get(DM.RANKER_MODES_KEY))
check("the no-diversity-re-ranking variants declare multi only and carry no ranker_modes: multi mode gets no ranker keys", ok)
r_pm, d_pm = run_rank("multi", block=twin_blocks[0], modes=("multi",))
check("multi mode WITHOUT the block (the no-diversity-re-ranking variants): main.rank returns the plain AUROC order, rows without greedy fields, and it "
      "differs from the greedy order on this fixture",
      r_pm == names and not any("multi_score" in r for r in d_pm.scored_hypotheses) and r_pm != r_multi)
print(f"{len(PASSED)} checks passed")
