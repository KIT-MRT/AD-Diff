"""The three evaluation modes single / null / multi (components/difference_modes.py, LLMEvaluator.evaluate_null /
evaluate_multi, main.evaluate / main.propose / main.prepare_run, sweeps/sweep_enum.py).

Run: python tests/test_difference_modes.py   (CPU only, no server: a fake judge; no benchmark data)

What must hold:
  * multi_metrics: Concept Recall counts a difference once, by its BEST hypothesis (half matches do not add up to a full
    match); Hypothesis Precision counts every hypothesis by its best difference; R-Concept-Recall = concept recall of the
    first R; AP = sum HP@k * dCR@k; the AP sanity checks hold exactly (brute force over every score matrix up to R = 3,
    n = 3); an empty list scores 0; the list cap is 25;
  * modes: defaults by sub-split, every refused combination, the arm's difference_modes gate, an allow_null_difference key
    refused;
  * the proposer view hides the ground truth, the null markers, the part list and the tree paths in null / multi mode
    and relabels the items neutrally, and is the identity in single mode; main.propose hands the approach that view;
  * null scoring: no judge call for an empty list (2 on a null, 0 on a comparison) or for a null with hypotheses (0); a
    comparison with hypotheses is judged as now (multi comparison: best verdict over the parts);
  * multi scoring: the first 25 hypotheses, each against each part with the single-mode judge prompt (Group A = the part,
    Group B = group2), metrics = multi_metrics of the verdicts; main.evaluate dispatches by mode and prints no EMPTY marker there;
  * sweep_enum writes the mode into null / multi flattened configs (single-mode files unchanged), accepts null mode on an
    ordinary c < 1 tree (a dilution null's comparison) and refuses it at c = 1.
"""
import contextlib
import io
import itertools
import os
import re
import sys
import tempfile
from fractions import Fraction

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from components import difference_modes as DM  # noqa: E402

PASSED = []
TMP = tempfile.mkdtemp(prefix="difference_modes_")
# never touch a real cache: a throwaway LMDB delta, as tests/test_precompute_captions.py does (before main is imported)
os.environ.pop("AD_DIFF_CACHE_ROOT", None)
os.environ.pop("AD_DIFF_CACHE_BACKEND", None)
os.environ["AD_DIFF_CACHE_DELTA"] = os.path.join(TMP, "delta")
H, F = Fraction(1, 2), Fraction(1)


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


def raises(fn, exc=Exception, text=None):
    try:
        fn()
    except exc as e:
        return text is None or text in str(e)
    return False


# ---- 1. multi_metrics ----------------------------------------------------------------------------------------------------
m = DM.multi_metrics([[F, 0], [F, 0], [0, F]], 2)       # differences {Trailer, Bus}; [trailer, utility trailer, bus]
check("R-Concept-Recall example: [trailer, utility trailer, bus] for {Trailer, Bus} -> 0.5 (bus is 3rd)",
      m["r_concept_recall"] == 0.5 and m["concept_recall"] == 1.0)
check("... a duplicate full match before the last difference does not lower AP (1.0) or HP (1.0)",
      m["average_precision"] == 1.0 and m["hypothesis_precision"] == 1.0)
check("half matches for one difference do not add up to a full match: [1/2, 1/2] for Trailer -> 0.25",
      DM.multi_metrics([[H, 0], [H, 0]], 2)["concept_recall"] == 0.25)
check("a broad hypothesis counts for every difference it matches: one [1/2, 1/2] -> recall 0.5",
      DM.multi_metrics([[H, H]], 2)["concept_recall"] == 0.5)
check("Hypothesis Precision counts every hypothesis by its best difference: [[1,0],[0,0],[1/2,1/2]] -> 1.5/3",
      DM.multi_metrics([[F, 0], [0, 0], [H, H]], 2)["hypothesis_precision"] == 0.5)
check("an empty list scores 0 everywhere, not NaN", DM.multi_metrics([], 3) == {"concept_recall": 0.0, "r_concept_recall": 0.0,
                                                                                "average_precision": 0.0, "hypothesis_precision": 0.0})
check("a list shorter than R: R-Concept-Recall counts the missing places as 0 ([[1,0,0]], R = 3 -> 1/3)",
      abs(DM.multi_metrics([[F, 0, 0]], 3)["r_concept_recall"] - 1 / 3) < 1e-12)
m = DM.multi_metrics([[0, 0], [F, 0], [0, F]], 2)
check("AP weights each recall step by the precision at its rank: [[0,0],[1,0],[0,1]] -> 0.5 * 1/2 + 0.5 * 2/3",
      abs(m["average_precision"] - (0.5 * 0.5 + 0.5 * 2 / 3)) < 1e-12)
check("the cap: more than 25 hypotheses and scores outside {0, 1/2, 1} are refused",
      raises(lambda: DM.multi_metrics([[0]] * 26, 1), ValueError, "25")
      and raises(lambda: DM.multi_metrics([[Fraction(1, 3)]], 1), ValueError) and raises(lambda: DM.multi_metrics([[0, 0]], 1), ValueError))


def full_condition(S, R):
    """The AP = 1 condition: every difference has a full match, and every hypothesis up to the one that gives the last
    difference its first full match is a full match for some difference."""
    firsts = []
    for c in range(R):
        ks = [i for i, row in enumerate(S) if row[c] == 1]
        if not ks:
            return False
        firsts.append(ks[0])
    return all(max(S[i]) == 1 for i in range(max(firsts) + 1))


bad0, bad1, badb, n_cases = [], [], [], 0
for R in (1, 2, 3):
    for n in range(0, 4):
        for flat in itertools.product((Fraction(0), H, F), repeat=R * n):
            S = [list(flat[i * R:(i + 1) * R]) for i in range(n)]
            mm = DM.multi_metrics(S, R)
            n_cases += 1
            if (mm["average_precision"] == 0) != all(s == 0 for s in flat):
                bad0.append(S)
            if (mm["average_precision"] == 1) != full_condition(S, R):
                bad1.append(S)
            if not (0 <= mm["average_precision"] <= mm["concept_recall"] <= 1 and mm["r_concept_recall"] <= mm["concept_recall"]):
                badb.append(S)
check(f"AP sanity check 1, brute force over {n_cases} score matrices (R <= 3, n <= 3): AP = 0 iff no score above 0", not bad0)
check("AP sanity check 2, same matrices: AP = 1 iff every difference has a full match and every hypothesis up to the "
      "one completing recall is a full match", not bad1)
check("bounds on the same matrices: 0 <= AP <= Concept Recall <= 1 and R-Concept-Recall <= Concept Recall", not badb)

# ---- 2. modes ------------------------------------------------------------------------------------------------------------
single = {"group1": "A", "group2": "B", "group1_dir": "a"}
multi = {"group1": "P + Q", "group2": "B", "group1_dirs": ["p", "q"], "group1_parts": ["P", "Q"]}
null = {"group1": "A", "group2": "A", "group1_dir": "a", "null_difference": True, "null_construction": "split_target"}
comp = dict(null, group2="B", null_difference=False)
check("default modes: single/one -> single, single/multi -> multi, null / comparison / dilution null -> null",
      [DM.default_mode(s) for s in ("single/one", "single/multi", "null/one", "comparison/multi", "dilution_null/one")]
      == ["single", "multi", "null", "null", "null"])


def res(data, **kw):
    return DM.resolve_difference_mode({"data": data, **kw})


check("resolve: an ordinary config runs in single mode under any arm (the default [single])", res(single) == "single")
check("resolve: null / multi need the arm's difference_modes", raises(lambda: res(null), DM.DifferenceModeError, "difference_modes")
      and res(null, difference_modes=["single", "null"]) == "null" and res(multi, difference_modes=["multi"]) == "multi")
check("resolve refuses: single mode on a multi or null config, multi mode on a single config, an unknown mode",
      raises(lambda: res(multi, difference_mode="single"), DM.DifferenceModeError, "multi mode")
      and raises(lambda: res(null, difference_mode="single", difference_modes=["single", "null"]), DM.DifferenceModeError)
      and raises(lambda: res(single, difference_mode="multi", difference_modes=["multi"]), DM.DifferenceModeError)
      and raises(lambda: res(single, difference_mode="nul"), DM.DifferenceModeError))
check("null mode on an ordinary config: only at c < 1 (a dilution null's comparison)",
      res(dict(single, concentration=0.001), difference_mode="null", difference_modes=["null"]) == "null"
      and raises(lambda: res(dict(single, concentration=1.0), difference_mode="null", difference_modes=["null"]), DM.DifferenceModeError, "c < 1"))
check("an allow_null_difference key and a malformed difference_modes are refused",
      raises(lambda: res(single, allow_null_difference=True), DM.DifferenceModeError, "difference_modes")
      and raises(lambda: res(single, difference_modes="single"), DM.DifferenceModeError)
      and raises(lambda: res(single, difference_modes=["single", "maybe"]), DM.DifferenceModeError))

# ---- 3. the proposer view ------------------------------------------------------------------------------------------------
meta = {"config": "/s/flattened/0001_p_null.yaml", "cfg_path": "/v0.8.1/configs/metadata_filtered/null_difference/x/p.yaml",
        "sweep_name": "null sweep", "root_seed": 7, "comparison_count_for_rng": 1, "project": "AD-Diff_Bench", "context_mode": "centered",
        "data": dict(null, group2_dir="metadata_filtered/b.idxset.json", dilution_null={"base_config": "x.yaml"}, group1_parts=["A"],
                     group2_parts=["A"], difference="A vs. A (no difference)", num_images_per_group=50, mode="jsons", category="c - z")}
pv = DM.proposer_run_meta(meta, "null")
check("single mode: run_meta is handed over unchanged (the same object)", DM.proposer_run_meta(meta, "single") is meta)
check("null / multi mode: no ground truth, null markers, part list or tree paths; the mode is stated; the rest kept",
      not set(DM.PROPOSER_HIDDEN_META_KEYS) & set(pv) and not set(DM.PROPOSER_HIDDEN_DATA_KEYS) & set(pv["data"])
      and pv["difference_mode"] == "null" and pv["root_seed"] == 7 and pv["data"]["group2_dir"] == "metadata_filtered/b.idxset.json"
      and pv["data"]["num_images_per_group"] == 50 and meta["data"]["group1"] == "A")
d1 = [{"path": "/i/1.jpg", "group_name": "A"}, {"path": "/i/2.jpg", "group_name": "dilution"}]
d2 = [{"path": "/i/3.jpg", "group_name": "A", "x": 1}]
v1, v2 = DM.proposer_items(d1, d2, "multi")
check("the items: neutral labels in null / multi mode (same order, paths and other keys), originals untouched; identity in single",
      [i["group_name"] for i in v1 + v2] == ["group 1", "group 1", "group 2"] and [i["path"] for i in v1] == ["/i/1.jpg", "/i/2.jpg"]
      and v2[0]["x"] == 1 and d1[1]["group_name"] == "dilution" and DM.proposer_items(d1, d2, "single") == (d1, d2))

import main as M  # noqa: E402

SEEN = {}


class FakeProposer:
    def __init__(self, args, rng):
        SEEN["args"] = args

    def propose(self, dataset1, dataset2):
        SEEN["items"] = (dataset1, dataset2)
        return ["h1"], [{}], []


orig_resolve = M._resolve_proposer_class
M._resolve_proposer_class = lambda name: FakeProposer
try:
    base_args = {"proposer": {"method": "Fake", "rng": np.random.default_rng(0)}, "hostnames": {}, "captioner": {},
                 "ranker": {"method": "NullRanker"}, "evaluator": {"method": "LLMEvaluator", "n_hypotheses": 5}, "wandb": False,
                 "context_mode": "centered", "data": dict(multi, max_full_dataset_samples=None), "cfg_path": "/v0.8.1/configs/x/p.yaml"}
    hyps, r1, r2 = M.propose(dict(base_args, difference_mode="multi"), d1, d2)
    pa = SEEN["args"]
    check("main.propose in multi mode: the approach is told the mode and the 25-item window, sees the proposer view and neutral "
          "labels; the harness items come back unchanged for rank()",
          pa["downstream"]["difference_mode"] == "multi" and pa["downstream"]["evaluator_n_hypotheses"] == 25
          and "group1_parts" not in pa["run_meta"]["data"] and "cfg_path" not in pa["run_meta"]
          and [i["group_name"] for i in SEEN["items"][0]] == ["group 1", "group 1"] and [i["group_name"] for i in r1] == ["A", "dilution"])
    M.propose(dict(base_args, data=dict(single, max_full_dataset_samples=None)), d1, d2)
    pa = SEEN["args"]
    check("main.propose in single mode: no mode key, the configured window, the full run_meta, the harness items",
          "difference_mode" not in pa["downstream"] and pa["downstream"]["evaluator_n_hypotheses"] == 5
          and pa["run_meta"]["data"]["group1"] == "A" and SEEN["items"][0][1]["group_name"] == "dilution")
finally:
    M._resolve_proposer_class = orig_resolve

# ---- 4. null and multi scoring with a fake judge ---------------------------------------------------------------------------
import components.evaluator as EV  # noqa: E402

CALLS = []
VERDICT = {}            # (hypothesis, gt_a) -> verdict; default 0
PROMPT = re.compile(r'Group A: "(?P<a>.*)" and Group B: "(?P<b>.*)"\. Prediction: "(?P<h>.*)"')


def fake_llm(prompt, model, **kw):
    g = PROMPT.search(prompt)
    CALLS.append((g["h"], g["a"], g["b"]))
    return str(VERDICT.get((g["h"], g["a"]), 0)), "r"


EV.get_llm_output = fake_llm
ev = EV.LLMEvaluator({"model": "openai/gpt-oss-120b", "think": True, "greedy": False, "n_hypotheses": 5, "run_meta": {}})


def run(fn, *a):
    CALLS.clear()
    return fn(*a), len(CALLS)


(mt, rows), n = run(ev.evaluate_null, [], "A", "A", null)
check("null config, empty list: verdict 2 (acc@1 = acc@5 = 1), no judge call, no_difference_answer 1",
      mt["acc@1"] == mt["acc@5"] == 1.0 and n == 0 and mt["no_difference_answer"] == 1.0 and mt["null_difference"] == 1.0)
(mt, rows), n = run(ev.evaluate_null, ["dogs", "cats"], "A", "A", null)
check("null config with hypotheses: 0, no judge call (any hypothesis is a false positive)",
      mt["acc@1"] == mt["acc@5"] == 0.0 and n == 0 and mt["no_difference_answer"] == 0.0 and len(rows) == 2)
(mt, rows), n = run(ev.evaluate_null, [], "A", "B", comp)
check("comparison config, empty list: 0, no judge call", mt["acc@1"] == mt["acc@5"] == 0.0 and n == 0 and mt["null_difference"] == 0.0)
VERDICT.update({("h2", "A"): 2, ("h1", "A"): 1})
(mt, rows), n = run(ev.evaluate_null, ["h1", "h2", "h3", "h4", "h5", "h6"], "A", "B", comp)
check("comparison config with hypotheses: judged as now (top n_hypotheses = 5, Group A / B = the config's phrases)",
      n == 5 and mt["acc@1"] == 0.5 and mt["acc@5"] == 1.0 and {c[1:] for c in CALLS} == {("A", "B")} and mt["n_judge_calls"] == 5)
mcomp = dict(multi, null_difference=False, null_construction="split_target")
VERDICT.update({("h1", "Q"): 2})
(mt, rows), n = run(ev.evaluate_null, ["h1", "h2"], "P + Q", "B", mcomp)
check("multi comparison config: each hypothesis against each part, its best verdict counting (h1: P 0, Q 2 -> 2)",
      n == 4 and mt["acc@1"] == 1.0 and {c[1] for c in CALLS} == {"P", "Q"} and {c[2] for c in CALLS} == {"B"})
VERDICT.clear()
VERDICT.update({("t", "P"): 2, ("t2", "P"): 2, ("b", "Q"): 1, ("pq", "P"): 1, ("pq", "Q"): 1})
hyps = ["t", "t2", "pq", "b"] + [f"x{i}" for i in range(26)]
(mt, rows), n = run(ev.evaluate_multi, hyps, "B", multi)
S = [[DM.score_of(VERDICT.get((h, p), 0)) for p in ("P", "Q")] for h in hyps[:25]]
check("multi: the first 25 hypotheses, each against each part (25 x 2 calls, Group A = the part, Group B = group2)",
      n == 50 and mt["n_judged"] == 25 and mt["n_candidates"] == 30 and {c[1] for c in CALLS} == {"P", "Q"} and {c[2] for c in CALLS} == {"B"}
      and {c[0] for c in CALLS} == set(hyps[:25]))
check("multi: the metrics are multi_metrics of the verdicts (Q: best of 1/2, 1/2 = 1/2, so recall (1 + 1/2) / 2)",
      all(mt[k] == v for k, v in DM.multi_metrics(S, 2).items()) and mt["concept_recall"] == 0.75 and mt["n_differences"] == 2)
(mt, rows), n = run(ev.evaluate_multi, [], "B", multi)
check("multi: an empty list scores 0 with no judge call", n == 0 and mt["concept_recall"] == mt["average_precision"] == 0.0)
check("multi mode needs the part list", raises(lambda: ev.evaluate_multi(["h"], "B", single), ValueError, "group1_parts"))

eval_args = {"evaluator": {"method": "LLMEvaluator", "model": "openai/gpt-oss-120b", "think": True, "greedy": False, "n_hypotheses": 5},
             "hostnames": {}, "wandb": False}
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    mt = M.evaluate(dict(eval_args, data=null, difference_mode="null"), [], ["A", "A"])
check("main.evaluate dispatches null mode (empty list on a null -> 1.0) and prints no EMPTY CANDIDATE LIST marker",
      mt["acc@1"] == 1.0 and "EMPTY CANDIDATE LIST" not in buf.getvalue() and "[difference_mode] null" in buf.getvalue())
with contextlib.redirect_stdout(buf):
    mt = M.evaluate(dict(eval_args, data=multi, difference_mode="multi"), ["t", "b"], ["P + Q", "B"])
check("main.evaluate dispatches multi mode", mt["difference_mode"] == "multi" and mt["concept_recall"] == 0.75)
with contextlib.redirect_stdout(io.StringIO()):
    mt = M.evaluate(dict(eval_args, data=single), ["t"], ["A", "B"])
check("main.evaluate in single mode: acc@1 / acc@5, no difference_mode key", "acc@1" in mt and "difference_mode" not in mt)
check("null / multi mode refuse another evaluator",
      raises(lambda: M.evaluate(dict(eval_args, evaluator=dict(eval_args["evaluator"], method="NullEvaluator"), data=null,
                                     difference_mode="null"), [], ["A", "A"]), ValueError, "LLMEvaluator"))
src = open(os.path.join(REPO, "main.py")).read()
check("prepare_run resolves the mode before the null guards run",
      src.index("args[DM.MODE_KEY] = DM.resolve_difference_mode(args)") < src.index("    check_null_difference_run(args)  "))

# ---- 5. sweep_enum -------------------------------------------------------------------------------------------------------
from sweeps import sweep_enum as E  # noqa: E402

V = os.path.join(TMP, "v0.8.1", "configs", "metadata_filtered")


def tree(name, configs):
    root = os.path.join(V, name)
    for fn, d in configs.items():
        os.makedirs(os.path.join(root, "ds"), exist_ok=True)
        with open(os.path.join(root, "ds", fn), "w") as f:
            yaml.safe_dump({"data": dict(d, mode="jsons", num_images_per_group=10)}, f)
    return root


def spec(root, name, **kw):
    p = os.path.join(TMP, f"{name}.yaml")
    with open(p, "w") as f:
        yaml.safe_dump({"kind": "ad_datasets", "run_name": name, "bench_root": root, "base_config": "configs/base.yaml",
                        "root_seed": 20261118, **kw}, f)
    return E.SweepSpec.load(p)


def flat(sp):
    en = E.enumerate_configs(sp)
    return yaml.safe_load(open(E.write_flat_config(sp, "sw", en["entries"][0], en["info"], root=os.path.join(TMP, "st", sp.run_name))))


check("sweep_enum: a null tree defaults to null mode and writes it into the flattened config",
      flat(spec(tree("nulls", {"a.yaml": null}), "s1"))["difference_mode"] == "null")
check("sweep_enum: a multi tree defaults to multi mode", flat(spec(tree("multis", {"a.yaml": multi}), "s2"))["difference_mode"] == "multi")
st = tree("singles", {"a.yaml": single})
check("sweep_enum: a single tree writes no mode key (single-mode files are unchanged)", "difference_mode" not in flat(spec(st, "s3")))
check("sweep_enum: null mode on an ordinary tree at c < 1 (a dilution null's comparison) is accepted and written",
      flat(spec(st, "s4", concentration=0.001, difference_mode="null"))["difference_mode"] == "null")
check("sweep_enum refuses null mode on an ordinary tree at c = 1, multi mode on a single tree, and an unknown mode",
      raises(lambda: E.enumerate_configs(spec(st, "s5", difference_mode="null")), DM.DifferenceModeError, "c < 1")
      and raises(lambda: E.enumerate_configs(spec(st, "s6", difference_mode="multi")), DM.DifferenceModeError)
      and raises(lambda: spec(st, "s7", difference_mode="nul"), ValueError, "difference_mode"))
drv = open(os.path.join(REPO, "sweeps", "sweep_driver.py")).read()
check("the driver refuses to resume a store under another difference_mode", '"rng_base_bench_root", "difference_mode"):' in drv)

print(f"{len(PASSED)} checks passed")
