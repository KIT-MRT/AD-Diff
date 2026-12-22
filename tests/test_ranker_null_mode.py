"""The CLIP ranker in null mode: no CLIP-ranker arm answers "no difference" during the run. The ranker logs, for every
hypothesis, the one-sided Welch (mean) and Mann-Whitney (AUROC) p-values with BH / Storey / Storey+1 q-values, in every mode;
tools/null_eval.py decides after the run.

Run: python tests/test_ranker_null_mode.py   (CPU only, no server: fake embeddings)

What must hold:
  * main.rank in null mode returns single mode's full ranked list, on a planted concept AND on identical sets (no cut), and its
    rows equal single mode's;
  * every scored row carries p_value_mw_greater (= scipy's one-sided Mann-Whitney) and the six q columns; q_value_greater is
    the BH q-value over the one-sided Welch p; the planted concept has tiny q under every column, identical sets none below 0.3;
  * a ranker.null_fdr_q key (an in-run cut) is refused in every mode;
  * the two-stage image- and caption-based arms declare [single, null, multi] and carry no ranker_modes.null block.
"""
import math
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


def raises(fn, needle=None):
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        return needle is None or needle in str(e)
    return False


def same(x, y):
    if isinstance(x, dict) and isinstance(y, dict):
        return x.keys() == y.keys() and all(same(x[k], y[k]) for k in x)
    if isinstance(x, (list, tuple)) and isinstance(y, (list, tuple)):
        return len(x) == len(y) and all(same(a, b) for a, b in zip(x, y))
    if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
        return np.array_equal(np.asarray(x), np.asarray(y))
    return x == y or (isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y))


# ---- 1. main.rank, fake embeddings -----------------------------------------------------------------------------------------------
rng = np.random.default_rng(3)
dim, n = 8, 300
FEATS = {}
TEXT = {"x objects": np.eye(dim)[0], "y objects": np.eye(dim)[1], "noise": np.eye(dim)[5], "": None,
        "group 1": np.eye(dim)[2], "group 2": np.eye(dim)[3]}


def fake_get_embeddings(inputs, model, modality, hostname, max_workers=1):
    if modality == "image":
        return np.stack([FEATS[p] for p in inputs])
    return np.stack([TEXT[t] for t in inputs])


R.get_embeddings = fake_get_embeddings
base = rng.normal(0, 0.3, size=(2 * n, dim))
for i in range(n):
    FEATS[f"sa{i}"] = base[i] + np.eye(dim)[0]          # signal: concept X on every A image
    FEATS[f"sb{i}"] = base[n + i]
    FEATS[f"na{i}"] = base[i]                            # null: A and B are the SAME images' features
    FEATS[f"nb{i}"] = base[i]
SA, SB = [{"path": f"sa{i}"} for i in range(n)], [{"path": f"sb{i}"} for i in range(n)]
NA, NB = [{"path": f"na{i}"} for i in range(n)], [{"path": f"nb{i}"} for i in range(n)]
HYPS = ["noise", "y objects", "x objects"]
ARGS = {"method": "CLIPRanker", "model": "m", "max_num_samples": None, "classify_threshold": 0.3, "sort_key": "auroc",
        "sort_descending": True}
import main as M  # noqa: E402

from components import null_statistics as NS  # noqa: E402
from scipy.stats import mannwhitneyu  # noqa: E402

BLOCK = {"multi": {R.MULTI_REDUNDANCY_KEY: "text_cosine"}}


def run_rank(mode, ds, ranker_over=None, block=BLOCK, modes=("single", "null", "multi")):
    args = {"ranker": {**ARGS, **(ranker_over or {}), "rng": np.random.default_rng(0)}, "hostnames": {}, "wandb": False,
            "proposer": {}, "context_mode": "no_context", DM.MODE_KEY: mode, DM.ARM_MODES_KEY: list(modes)}
    if block is not None:
        args[DM.RANKER_MODES_KEY] = block
    return M.rank(args, list(HYPS), ds[0], ds[1], ["group 1", "group 2"], plots="store")


s_single, ds_single = run_rank("single", (SA, SB))
s_null, ds_null = run_rank("null", (SA, SB))
check("null mode, a planted A-facing concept -> single mode's ranked list and rows",
      s_null == s_single and len(s_null) == 3 and same(ds_null.scored_hypotheses, ds_single.scored_hypotheses))
n_null, dn_null = run_rank("null", (NA, NB))
check("null mode, identical sets -> still the FULL ranked list (no in-run cut)", sorted(n_null) == sorted(HYPS))
COLS = list(NS.CLIP_Q_COLUMNS.values())
check("every scored row carries p_value_mw_greater and the six q columns",
      all(all(k in r for k in COLS + ["p_value_mw_greater", "p_value_greater"]) for r in ds_null.scored_hypotheses + dn_null.scored_hypotheses))
xr = {r["hypothesis"]: r for r in ds_null.scored_hypotheses}
check("the planted concept: tiny q under every test and correction", all(xr["x objects"][c] < 1e-6 for c in COLS))
SAFE = [c for (t, corr), c in NS.CLIP_Q_COLUMNS.items() if not (t == "welch" and corr == "storey")]
check("identical sets: no q below 0.3 under BH, Storey+1, and Mann-Whitney's plain Storey",
      all(r[c] > 0.3 for r in dn_null.scored_hypotheses for c in SAFE))
check("identical sets, Welch: every p is exactly 0.5, none exceeds lambda, so plain Storey's pi0 = 0 and every q = 0 -- the "
      "estimator's known degenerate case (the +1 variant cannot reach 0); logged as computed",
      all(r["p_value_greater"] == 0.5 and r["q_storey_greater"] == 0.0 for r in dn_null.scored_hypotheses)
      and NS.pi0([0.5, 0.5, 0.5]) == 0.0 and abs(NS.pi0([0.5, 0.5, 0.5], plus_one=True) - 2 / 3) < 1e-12)
ref = [dict(r) for r in ds_null.scored_hypotheses]
R.add_q_values(ref)   # BH over the Welch p
check("q_value_greater is the BH q-value over the one-sided Welch p",
      all(same(a["q_value_greater"], b["q_value_greater"]) for a, b in zip(ref, ds_null.scored_hypotheses)))
emb = {"sa": np.stack([FEATS[d["path"]] for d in SA]), "sb": np.stack([FEATS[d["path"]] for d in SB])}
xa, xb = emb["sa"] @ TEXT["x objects"], emb["sb"] @ TEXT["x objects"]
mw = R.mann_whitney_p_greater(xa, xb)
check("mann_whitney_p_greater = scipy's one-sided Mann-Whitney (auto); NaN for an empty group",
      abs(mw - mannwhitneyu(xa, xb, alternative="greater", method="auto").pvalue) < 1e-15
      and math.isnan(R.mann_whitney_p_greater([], [1.0])))
summ = NS.clip_summaries(ds_null.scored_hypotheses)
check("clip_summaries: both tests, m = 3, planted min q tiny; identical sets min q > 0.3",
      set(summ) == {"welch", "mw"} and all(v["m"] == 3 and v["min_q_bh"] < 1e-6 for v in summ.values())
      and all(v["min_q_bh"] > 0.3 for v in NS.clip_summaries(dn_null.scored_hypotheses).values()))
check("a null_fdr_q key is refused in every mode",
      raises(lambda: run_rank("single", (SA, SB), {R.NULL_FDR_Q_KEY: 0.05}), "not supported")
      and raises(lambda: run_rank("null", (SA, SB), block={"null": {R.NULL_FDR_Q_KEY: 0.05}}), "not supported"))

# ---- 2. the arms -----------------------------------------------------------------------------------------------------------------
ok = True
for stem in ("two_stage_image_based", "two_stage_caption_based"):
    arm = yaml.safe_load(open(os.path.join(REPO, "configs", "arms", stem + ".yaml")))
    ok &= (arm[DM.ARM_MODES_KEY] == ["single", "null", "multi"]
           and arm[DM.RANKER_MODES_KEY] == {"multi": {R.MULTI_REDUNDANCY_KEY: "text_cosine"}}
           and R.NULL_FDR_Q_KEY not in arm["ranker"] and DM.ranker_mode_overrides(arm, "null") == {}
           and DM.ranker_mode_overrides(arm, "single") == {})
check("the two-stage image- and caption-based arms declare [single, null, multi] and no ranker_modes.null block", ok)
print(f"{len(PASSED)} checks passed")
