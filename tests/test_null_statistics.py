"""The no-difference statistics every run logs, the rules applied after the run, the judge set they need, and
tools/null_eval.py.

Run: python tests/test_null_statistics.py   (CPU only; numpy, scipy, scikit-learn; no server, no model)

What must hold:
  * components/null_statistics.py against independent references: BH = components.selection.benjamini_hochberg; Storey and
    Storey+1 q-values = a brute-force loop over the definition; pi0 counts p > lambda only, is capped at 1, NaN on an empty
    family; NaN p-values are left out (m = the finite count) and get NaN q; p outside [0, 1] is refused;
  * family_summary / finds_difference / decisions: the smallest q per correction, "<=" at the threshold, thresholds in (0, 1);
  * rule_lists: per rule the rows with finite q <= t in rank order, plus "unfiltered"; judge_indices = the union of every
    rule's first n; rows with only some q columns are refused; rows without q columns have only "unfiltered";
  * family_q_of: a family member's q equals its q within the family (ties share a q); a p outside the family is refused;
  * the selection layer logs null_statistics: the p of every screened candidate in candidate order, one-sided Fisher without
    inversion, two-sided with it, the permutation test under permutation_bh, an empty family when nothing is screened;
  * main._pop_null_statistics takes HypotheSAEs' shared summary and ProtoSim's per-row copies out of the logs exactly once and
    refuses two different families; main._attach_selection_q puts family_q_of's values on the hypothesis dicts;
  * LLMEvaluator.evaluate_null with judge_indices: the judge sees exactly those ranks (always the unfiltered top n),
    verdicts_by_rank holds each, acc@1 / acc@5 stay the unfiltered list's; bad index lists are refused; null configs are
    never judged; main.evaluate passes the union from the scored rows and refuses rows that are not the ranked list;
  * tools/null_eval.py on a fake store: each rule's filtered answer scored by hand (null: empty = correct; comparison: empty
    = 0, else acc@1 / acc@5 from the per-rank verdicts), a store without per-rank verdicts reports only "unfiltered", a rule
    whose top n was not judged is refused; an EMPTY list answers "no difference" under every rule of its sweep (every rule
    counts every config), and a non-empty config whose rules differ from the sweep's is refused;
  * the approach's own test family decides which rules apply (the CLIP family only without one), and NullRanker rows over a
    constant score carry no family (only "unfiltered").
"""
import contextlib
import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)
os.environ.setdefault("WANDB_MODE", "offline")
os.environ.setdefault("WANDB_SILENT", "true")
for _k in ("AD_DIFF_CACHE_ROOT", "AD_DIFF_CACHE_BACKEND"):
    os.environ.pop(_k, None)
os.environ["AD_DIFF_CACHE_DELTA"] = tempfile.mkdtemp(prefix="null_statistics_cache_")   # a throwaway LMDB, not the repo's cache/
import numpy as np  # noqa: E402

from components import null_statistics as NS  # noqa: E402
from components.selection import benjamini_hochberg, select_and_rank  # noqa: E402

PASSED = []
TMP = tempfile.mkdtemp(prefix="null_statistics_")


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


def raises(fn, needle=None):
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        return needle is None or needle in str(e)
    return False


def close(a, b, tol=1e-12):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and bool(np.all((np.isnan(a) & np.isnan(b)) | (np.abs(a - b) <= tol)))


def ref_q(p, pi0):
    """Brute force over the definition: q_i = min over every p_j >= p_i of min(1, pi0 * m * p_j / rank_j)."""
    f = [v for v in p if not math.isnan(v)]
    m, srt = len(f), sorted(f)
    rank = {}
    for k, v in enumerate(srt, 1):
        rank[v] = k                       # ties: the LAST rank of a tied value (BH's step-up)
    out = []
    for v in p:
        if math.isnan(v):
            out.append(float("nan"))
        else:
            out.append(min(min(1.0, pi0 * m * w / rank[w]) for w in srt if w >= v))
    return out


def ref_pi0(p, plus):
    f = [v for v in p if not math.isnan(v)]
    return min(1.0, (sum(v > 0.5 for v in f) + (1 if plus else 0)) / (len(f) * 0.5)) if f else float("nan")


# ---- 1. q-values against independent references -----------------------------------------------------------------------------
rng = np.random.default_rng(11)
ok_bh = ok_st = ok_pi = True
for trial in range(300):
    m = int(rng.integers(1, 40))
    p = list(np.concatenate([rng.uniform(0, 1, m), rng.uniform(0, 1e-3, int(rng.integers(0, 4)))]))
    if trial % 5 == 0:
        p += [p[0], 0.5, 1.0]                       # ties, a value exactly at lambda, p = 1
    if trial % 7 == 0:
        p += [float("nan")]
    a = np.asarray(p)
    fin = np.isfinite(a)
    want_bh = np.full(a.size, np.nan)
    want_bh[fin] = benjamini_hochberg(a[fin])[1]
    ok_bh &= close(NS.q_values(p, "bh"), want_bh, 1e-12) and close(NS.q_values(p, "bh"), ref_q(p, 1.0), 1e-12)
    for plus, corr in ((False, "storey"), (True, "storey1")):
        ok_pi &= close(NS.pi0(p, plus_one=plus), ref_pi0(p, plus))
        ok_st &= close(NS.q_values(p, corr), ref_q(p, ref_pi0(p, plus)), 1e-12)
check("BH q = components.selection.benjamini_hochberg = the brute-force definition (300 random families, ties, NaN)", ok_bh)
check("pi0 = #{p > 0.5} (+1) / (m * 0.5), capped at 1, over the finite p only", ok_pi)
check("Storey and Storey+1 q = the brute-force definition with their pi0", ok_st)
check("p exactly at lambda does not count (pi0 = 0 when no p exceeds 0.5: plain Storey's degenerate case)",
      NS.pi0([0.5, 0.2]) == 0.0 and NS.q_values([0.5, 0.2], "storey").tolist() == [0.0, 0.0] and NS.pi0([0.5, 0.2], plus_one=True) == 1.0)
check("an empty / all-NaN family: pi0 NaN, every q NaN, m = 0, no difference under any rule",
      math.isnan(NS.pi0([])) and math.isnan(NS.pi0([float("nan")])) and NS.q_values([float("nan")], "bh").size == 1
      and NS.family_summary([])["m"] == 0 and not any(NS.decisions({"t": NS.family_summary([])}).values()))
check("p outside [0, 1] and an unknown correction are refused",
      raises(lambda: NS.q_values([1.5], "bh"), "[0, 1]") and raises(lambda: NS.q_values([0.1], "by"), "correction"))

# ---- 2. summaries and decisions --------------------------------------------------------------------------------------------------
s = NS.family_summary([0.001, 0.04, 0.3, 0.9, float("nan")])
check("family_summary: m counts the finite p; min q per correction = min of q_values",
      s["m"] == 4 and all(close(s[f"min_q_{c}"], np.nanmin(NS.q_values([0.001, 0.04, 0.3, 0.9], c))) for c in NS.CORRECTIONS))
check("finds_difference: q exactly at the threshold counts; thresholds outside (0, 1) are refused",
      NS.finds_difference({"min_q_bh": 0.05}, "bh", 0.05) and not NS.finds_difference({"min_q_bh": 0.0500001}, "bh", 0.05)
      and not NS.finds_difference({"min_q_bh": float("nan")}, "bh", 0.25) and raises(lambda: NS.finds_difference(s, "bh", 1.0), "threshold"))
d = NS.decisions({"welch": s, "mw": s})
check("decisions: 2 tests x 3 corrections x 2 thresholds named test/correction/threshold",
      len(d) == 12 and set(d) == set(NS.rule_names(["welch", "mw"])) and "mw/storey1/0.25" in d)

# ---- 3. rule lists and the judge set ------------------------------------------------------------------------------------------
cols = NS.CLIP_Q_COLUMNS


def row(h, qs):
    """qs: {(test, corr): q} for the given columns, every other CLIP column 1.0."""
    return {"hypothesis": h, **{c: qs.get(k, 1.0) for k, c in cols.items()}}


rows = [row("h0", {}), row("h1", {("welch", "bh"): 0.2}), row("h2", {("mw", "storey"): 0.01}),
        row("h3", {("welch", "bh"): 0.04}), row("h4", {}), row("h5", {}), row("h6", {("welch", "bh"): 0.01}),
        row("h7", {("welch", "bh"): float("nan")})]
rl = NS.rule_lists(rows)
check("rule_lists: unfiltered = every row; welch/bh/0.05 = rows 3, 6; welch/bh/0.25 = rows 1, 3, 6; mw/storey/0.05 = row 2; "
      "NaN q never passes", rl[NS.UNFILTERED] == list(range(8)) and rl["welch/bh/0.05"] == [3, 6]
      and rl["welch/bh/0.25"] == [1, 3, 6] and rl["mw/storey/0.05"] == [2] and rl["mw/bh/0.05"] == [] and len(rl) == 13)
check("judge_indices(n=5) = unfiltered 0..4 plus the rules' members beyond it (6); n=2 = 0, 1 plus 2, 3, 6",
      NS.judge_indices(rows, 5) == [0, 1, 2, 3, 4, 6] and NS.judge_indices(rows, 2) == [0, 1, 2, 3, 6])
check("rows with only some q columns are refused; rows without any have only 'unfiltered'",
      raises(lambda: NS.rule_lists([{"hypothesis": "x", "q_value_greater": 0.1}]), "only some")
      and NS.rule_lists([{"hypothesis": "x"}]) == {NS.UNFILTERED: [0]} and NS.judge_indices([{"hypothesis": "x"}], 5) == [0])
sel_rows = [{"hypothesis": f"s{i}", "q_sel_bh": q, "q_sel_storey": q, "q_sel_storey1": q} for i, q in enumerate([0.3, 0.01, 0.2])]
check("selection-based rows: tests 'sel' x 3 corrections x 2 thresholds, plus unfiltered",
      set(NS.rule_lists(sel_rows)) == {NS.UNFILTERED} | set(NS.rule_names(["sel"])) and NS.rule_lists(sel_rows)["sel/bh/0.05"] == [1])
fam = [0.001, 0.02, 0.02, 0.5, 0.8]
fq = NS.family_q_of(fam, [0.02, 0.8, None])
check("family_q_of: a member's q = its q within the family (tied members share it), None -> NaN; a non-member is refused",
      all(close(fq[c][:2], [NS.q_values(fam, c)[1], NS.q_values(fam, c)[4]]) for c in NS.CORRECTIONS)
      and NS.q_values(fam, "bh")[1] == NS.q_values(fam, "bh")[2] and math.isnan(fq["bh"][2])
      and raises(lambda: NS.family_q_of(fam, [0.03]), "not a member"))

# ---- 4. the selection layer's family --------------------------------------------------------------------------------------------
va = rng.poisson(0.5, size=(40, 12)).astype(np.float32)
vb = rng.poisson(0.5, size=(40, 12)).astype(np.float32)
va[:, 0] += 3
for inv, alt in ((False, "greater"), (True, "two-sided")):
    out = select_and_rank(va, vb, num_hypotheses=5, method="fisher_bh", invert_negatives=inv, min_support=1)
    ns_ = out["null_statistics"]
    ps_ = [c["p"] for c in out["all_candidates"]]
    check(f"selection layer (invert_negatives={inv}): null_statistics = the selection p of every screened candidate in "
          f"candidate order, test fisher, alternative {alt}, with its summary",
          ns_["p_values"] == ps_ and ns_["m"] == out["n_candidates"] == len(ps_) and ns_["test"] == "fisher" and ns_["alternative"] == alt
          and close(ns_["min_q_bh"], min(c["q"] for c in out["all_candidates"])))
perm = select_and_rank(va, vb, num_hypotheses=5, method="permutation_bh", n_permutations=200, rng=np.random.default_rng(0), min_support=1)
check("permutation_bh logs test 'permutation'", perm["null_statistics"]["test"] == "permutation")
empty = select_and_rank(np.zeros((5, 3), np.float32), np.zeros((5, 3), np.float32), num_hypotheses=2, method="fisher_bh")
check("nothing screened: an empty family (m = 0, no p-values)",
      empty["null_statistics"]["m"] == 0 and empty["null_statistics"]["p_values"] == [])

# ---- 5. main: the family out of the logs, the q-values onto the hypotheses ------------------------------------------------------
import main as M  # noqa: E402

famd = NS.selection_summary([0.001, 0.3, 0.6], "fisher", "greater")
shared = {"n_candidates": 3, "null_statistics": famd}
hs_logs = [{"neuron_idx": 1, "selection_summary": shared}, {"neuron_idx": 2, "selection_summary": shared}]
got = M._pop_null_statistics(hs_logs)
check("HypotheSAEs-style logs (one summary shared by every row): the family is returned once and gone from every row",
      got == famd and all("null_statistics" not in r["selection_summary"] for r in hs_logs))
ps_logs = [{"prototype": 1, "null_statistics": dict(famd)}, {"prototype": 2, "null_statistics": dict(famd)}]
check("ProtoSim-style logs (a copy per row): returned once, removed from every row",
      M._pop_null_statistics(ps_logs) == famd and all("null_statistics" not in r for r in ps_logs))
check("two different families in one config's logs are refused; no family -> None",
      raises(lambda: M._pop_null_statistics([{"null_statistics": famd}, {"null_statistics": NS.selection_summary([0.2], "fisher", "greater")}]),
             "different") and M._pop_null_statistics([{"x": 1}]) is None and M._pop_null_statistics(None) is None)
hyps = [{"hypothesis": "a", "p": 0.001}, {"hypothesis": "b", "p": 0.6}, "plain string", {"hypothesis": "c"}]
M._attach_selection_q(hyps, famd)
want = NS.family_q_of(famd["p_values"], [0.001, 0.6])
check("_attach_selection_q: the dicts with a p get q_sel_bh / q_sel_storey / q_sel_storey1; others are untouched",
      all(close([hyps[0][col], hyps[1][col]], want[corr]) for (_, corr), col in NS.SEL_Q_COLUMNS.items())
      and "q_sel_bh" not in hyps[3])

# ---- 6. the evaluator's judge set ---------------------------------------------------------------------------------------------
import components.evaluator as EV  # noqa: E402

CALLS, VERDICT = [], {}
PROMPT = re.compile(r'Group A: "(?P<a>.*)" and Group B: "(?P<b>.*)"\. Prediction: "(?P<h>.*)"')


def fake_llm(prompt, model, **kw):
    g = PROMPT.search(prompt)
    CALLS.append(g["h"])
    return str(VERDICT.get(g["h"], 0)), "r"


EV.get_llm_output = fake_llm
ev = EV.LLMEvaluator({"model": "openai/gpt-oss-120b", "think": True, "greedy": False, "n_hypotheses": 5, "run_meta": {}})
null = {"group1": "A", "group2": "A", "group1_dir": "a", "null_difference": True, "null_construction": "split_target"}
comp = dict(null, group2="B", null_difference=False)
H = [f"h{i}" for i in range(8)]
VERDICT.update({"h0": 1, "h6": 2, "h3": 2})
CALLS.clear()
mt, rws = ev.evaluate_null(H, "A", "B", comp, judge_indices=[0, 1, 2, 3, 4, 6])
check("judge_indices: the judge sees exactly those ranks; verdicts_by_rank holds each; acc@1 / acc@5 stay the unfiltered list's",
      sorted(CALLS) == ["h0", "h1", "h2", "h3", "h4", "h6"] and json.loads(mt["verdicts_by_rank"]) == {"0": 1, "1": 0, "2": 0, "3": 2, "4": 0, "6": 2}
      and mt["acc@1"] == 0.5 and mt["acc@5"] == 1.0 and mt["n_judged"] == 6 and [r["rank"] for r in rws] == [0, 1, 2, 3, 4, 6])
CALLS.clear()
mt0, _ = ev.evaluate_null(H, "A", "B", comp)
check("no judge_indices: the unfiltered top 5", sorted(CALLS) == H[:5] and mt0["n_judged"] == 5 and mt0["acc@1"] == 0.5)
check("bad judge_indices are refused: unsorted, out of range, or missing part of the unfiltered top n",
      raises(lambda: ev.evaluate_null(H, "A", "B", comp, judge_indices=[1, 0, 2, 3, 4]), "judge_indices")
      and raises(lambda: ev.evaluate_null(H, "A", "B", comp, judge_indices=[0, 1, 2, 3, 4, 9]), "judge_indices")
      and raises(lambda: ev.evaluate_null(H, "A", "B", comp, judge_indices=[0, 1, 2, 3]), "judge_indices"))
CALLS.clear()
mtn, _ = ev.evaluate_null(H, "A", "A", null, judge_indices=[0, 1, 2, 3, 4, 6])
check("a null config is never judged, whatever the judge set", CALLS == [] and mtn["acc@1"] == 0.0 and mtn["verdicts_by_rank"] == "{}")

SEEN = {}


class FakeEvaluator:
    def __init__(self, args):
        SEEN["args"] = args

    def evaluate_null(self, hyps, a, b, data, judge_indices=None):
        SEEN["idx"] = judge_indices
        return {"acc@1": 0.0, "acc@5": 0.0}, []


orig = M._resolve_class
M._resolve_class = lambda name: FakeEvaluator
try:
    eargs = {"evaluator": {"method": "LLMEvaluator", "n_hypotheses": 5}, "hostnames": {}, "wandb": False, "data": comp,
             "difference_mode": "null"}
    srows = [dict(r, hypothesis=h) for r, h in zip(rows, H)]
    with contextlib.redirect_stdout(io.StringIO()):
        M.evaluate(dict(eargs), H, ["A", "B"], scored_rows=srows)
    check("main.evaluate passes the union of the rules' top n from the scored rows", SEEN["idx"] == NS.judge_indices(srows, 5))
    with contextlib.redirect_stdout(io.StringIO()):
        M.evaluate(dict(eargs), H, ["A", "B"])
    check("main.evaluate without rows passes None (the unfiltered top n)", SEEN["idx"] is None)
    check("main.evaluate refuses rows that are not the ranked list in rank order",
          raises(lambda: M.evaluate(dict(eargs), list(reversed(H)), ["A", "B"], scored_rows=srows), "rank order"))
finally:
    M._resolve_class = orig

# ---- 7. tools/null_eval.py on a fake store --------------------------------------------------------------------------------------
store = os.path.join(TMP, "store")


def put(sweep, idx, rows_, metrics):
    d = os.path.join(store, sweep, "configs", f"{idx:04d}")
    os.makedirs(d, exist_ok=True)
    json.dump({"scored_hypotheses": rows_}, open(os.path.join(d, "rank.json"), "w"))
    json.dump({"metrics": metrics}, open(os.path.join(d, "judge.json"), "w"))
    open(os.path.join(store, sweep, "sweep.json"), "w").write("{}")


def met(null_, vb=None, acc=(0.0, 0.0), nd=0.0):
    m_ = {"difference_mode": "null", "null_difference": 1.0 if null_ else 0.0, "acc@1": acc[0], "acc@5": acc[1],
          "no_difference_answer": nd}
    if vb is not None:
        m_["verdicts_by_rank"] = json.dumps({str(k): v for k, v in vb.items()})
    return m_


R3 = [row("a", {("welch", "bh"): 0.01}), row("b", {}), row("c", {("welch", "bh"): 0.2})]
put("cmp", 0, R3, met(False, {0: 2, 1: 1, 2: 0}))                    # welch/bh/0.05 -> [0]: acc 1; 0.25 -> [0, 2]: acc1 1, acc5 1
R3b = [row("a", {}), row("b", {}), row("c", {("welch", "bh"): 0.2})]
put("cmp", 1, R3b, met(False, {0: 2, 1: 2, 2: 1}))                   # 0.05 -> [] = no difference (0); 0.25 -> [2]: 0.5
put("nul", 0, R3, met(True, {}))                                      # 0.05 / 0.25: answers -> wrong (0); mw rules: empty -> 1
put("old", 0, [{"hypothesis": "x"}], met(False, None, (0.5, 1.0)))   # no verdicts_by_rank
put("emp", 0, R3, met(False, {0: 2, 1: 1, 2: 0}))                    # welch/bh/0.05 -> [0]: acc 1
put("emp", 1, [], met(False, {}))                                     # empty list: no difference under every rule -> 0
put("empn", 0, R3, met(True, {}))                                     # welch/bh/0.05 keeps [a] -> wrong (0)
put("empn", 1, [], met(True, {}))                                     # empty list: correct (1) under every rule
out = subprocess.run([sys.executable, "tools/null_eval.py", "--store", store, "--out", os.path.join(TMP, "res")],
                     capture_output=True, text=True, cwd=REPO)
res = {(r["sweep"], r["rule"]): r for r in json.load(open(os.path.join(TMP, "res.json")))} if out.returncode == 0 else {}
check(f"null_eval runs on the fake store (rc {out.returncode}: {out.stderr[-300:]})", out.returncode == 0)
c05, c25 = res[("cmp", "welch/bh/0.05")], res[("cmp", "welch/bh/0.25")]
check("comparison, welch/bh/0.05: config 0 answers [a] (acc 1), config 1 says no difference (0) -> acc@1 0.5, no-diff share 0.5",
      c05["configs"] == 2 and c05["acc@1"] == 0.5 and c05["no_difference_share"] == 0.5 and c05["acc@5"] == 0.5)
check("comparison, welch/bh/0.25: config 0 [a, c] (acc@1 1, acc@5 1), config 1 [c] (0.5) -> 0.75 / 0.75",
      c25["acc@1"] == 0.75 and c25["acc@5"] == 0.75 and c25["no_difference_share"] == 0.0)
cu = res[("cmp", NS.UNFILTERED)]
check("comparison, unfiltered: acc@1 = (1 + 1) / 2, acc@5 = 1", cu["acc@1"] == 1.0 and cu["acc@5"] == 1.0)
check("null sweep: a rule that keeps a hypothesis is wrong (0), an empty answer is correct (1)",
      res[("nul", "welch/bh/0.05")]["acc@1"] == 0.0 and res[("nul", "mw/bh/0.05")]["acc@1"] == 1.0
      and res[("nul", "mw/bh/0.05")]["no_difference_share"] == 1.0 and res[("nul", "welch/bh/0.05")]["kind"] == "null")
check("a store without per-rank verdicts reports only 'unfiltered', from its own acc@1 / acc@5, marked as such",
      [k for k in res if k[0] == "old"] == [("old", NS.UNFILTERED)] and res[("old", NS.UNFILTERED)]["acc@1"] == 0.5
      and res[("old", NS.UNFILTERED)]["without_verdicts_by_rank"] is True)
e05, en05 = res[("emp", "welch/bh/0.05")], res[("empn", "welch/bh/0.05")]
check("an empty list answers 'no difference' under every rule: every rule counts both configs (comparison 0, null 1)",
      {r["configs"] for k, r in res.items() if k[0] in ("emp", "empn")} == {2}
      and len([k for k in res if k[0] == "emp"]) == 13 and len([k for k in res if k[0] == "empn"]) == 13
      and e05["acc@1"] == 0.5 and e05["no_difference_share"] == 0.5 and e05["acc@5"] == 0.5
      and en05["acc@1"] == 0.5 and en05["no_difference_share"] == 0.5
      and res[("empn", "mw/bh/0.05")]["acc@1"] == 1.0 and res[("emp", NS.UNFILTERED)]["no_difference_share"] == 0.5)
put("mix", 0, R3, met(False, {0: 2, 1: 1, 2: 0}))                    # CLIP rules
put("mix", 1, [{"hypothesis": "s", **{c: 0.01 for c in NS.SEL_Q_COLUMNS.values()}}], met(False, {0: 2}))  # selection rules
mix = subprocess.run([sys.executable, "tools/null_eval.py", "--store", store, "--sweep", "^mix$"], capture_output=True, text=True, cwd=REPO)
check("a non-empty config whose rules differ from the sweep's is refused", mix.returncode != 0 and "differ from the sweep" in mix.stderr)
put("gap", 0, R3, met(False, {0: 2, 1: 0}))                          # rank 2 (in welch/bh/0.25's top) never judged
bad = subprocess.run([sys.executable, "tools/null_eval.py", "--store", store, "--sweep", "^gap$"], capture_output=True, text=True, cwd=REPO)
check("a rule whose top n was not judged is refused", bad.returncode != 0 and "not judged" in bad.stderr)

# ---- 8. the approach's own test family decides; the CLIP family (on every ranker's rows, NullRanker's too) only without one ----
_clip = {c: 0.5 for c in NS.CLIP_Q_COLUMNS.values()}
_sel = {c: 0.01 for c in NS.SEL_Q_COLUMNS.values()}
_feat = {c: 0.01 for c in NS.FEAT_Q_COLUMNS.values()}
check("rows with only the CLIP family -> the CLIP rules (a CLIP ranker)",
      NS.q_columns([{"hypothesis": "a", **_clip}]) == NS.CLIP_Q_COLUMNS)
check("CLIP + selection family (HypotheSAEs / ProtoSim under NullRanker) -> the selection rules",
      NS.q_columns([{"hypothesis": "a", **_clip, **_sel}]) == NS.SEL_Q_COLUMNS
      and set(NS.rule_lists([{"hypothesis": "a", **_clip, **_sel}])) == {NS.UNFILTERED} | {f"sel/{c}/{t:g}" for c in NS.CORRECTIONS for t in NS.THRESHOLDS})
check("CLIP + feature permutation family (the single-stage feature arms under NullRanker) -> featnorm rules only",
      NS.q_columns([{"hypothesis": "a", **_clip, **_feat}]) == NS.FEAT_Q_COLUMNS
      and NS.rule_lists([{"hypothesis": "a", **_clip, **_feat}]) == {NS.UNFILTERED: [0], "featnorm/none/0.05": [0], "featnorm/none/0.25": [0]})
check("two approach families on one row are refused; a partial family still is",
      raises(lambda: NS.q_columns([{"hypothesis": "a", **_sel, **_feat}]), "ambiguous")
      and raises(lambda: NS.q_columns([{"hypothesis": "a", **_clip, "q_sel_bh": 0.1}]), "only some"))

# ---- 9. NullRanker over a constant score (CLIP columns only, score1 == score2, AUROC 0.5) is self-answering ------------------
_dummy = {"score1": 0.0, "score2": 0.0, "auroc": 0.5, "diff": 0.0}
_nr = [{"hypothesis": f"n{i}", **_dummy, **{c: (1.0 if "mw" in c else float("nan")) for c in NS.CLIP_Q_COLUMNS.values()}}
       for i in range(7)]
check("NullRanker dummy-tie rows (CLIP q 1 / NaN, score1 == score2 == 0, AUROC 0.5) -> no family, only 'unfiltered'; "
      "judge set = the unfiltered top n",
      NS.q_columns(_nr) == {} and NS.rule_lists(_nr) == {NS.UNFILTERED: list(range(7))} and NS.judge_indices(_nr, 5) == [0, 1, 2, 3, 4])
_nr_const = [dict(r, score1=0.7, score2=0.7) for r in _nr]
check("a constant proposer-supplied score (score1 == score2 != 0, AUROC 0.5) is self-answering too",
      NS.q_columns(_nr_const) == {})
_clip_ties = [dict(r) for r in _nr]
_clip_ties[3] = dict(_clip_ties[3], score1=0.31, score2=0.29, auroc=0.51)
check("one row whose groups differ (a CLIP ranker) keeps the CLIP family, even with every q = 1 / NaN",
      NS.q_columns(_clip_ties) == NS.CLIP_Q_COLUMNS and len(NS.rule_lists(_clip_ties)) == 13)
check("an approach family still wins over dummy-tie CLIP columns (HypotheSAEs / ProtoSim / feature arms under NullRanker)",
      NS.q_columns([dict(_nr[0], **_sel)]) == NS.SEL_Q_COLUMNS and NS.q_columns([dict(_nr[0], **_feat)]) == NS.FEAT_Q_COLUMNS)
check("rows without score keys keep the CLIP family", NS.q_columns([{"hypothesis": "a", **_clip}]) == NS.CLIP_Q_COLUMNS)
put("ss", 0, _nr[:5], met(False, {0: 2, 1: 0, 2: 1, 3: 0, 4: 0}))   # comparison: unfiltered acc@1 1, acc@5 1
put("ss", 1, [], met(False, {}))                                    # the arm's own NO DIFFERENCE: 0
put("ssn", 0, _nr[:5], met(True, {}))                               # null config, the arm answered a list: wrong (0)
put("ssn", 1, [], met(True, {}))                                    # its own NO DIFFERENCE: correct (1)
ss = subprocess.run([sys.executable, "tools/null_eval.py", "--store", store, "--sweep", "^ssn?$", "--out", os.path.join(TMP, "ss")],
                    capture_output=True, text=True, cwd=REPO)
ssr = {(r["sweep"], r["rule"]): r for r in json.load(open(os.path.join(TMP, "ss.json")))} if ss.returncode == 0 else {}
check(f"null_eval reports a dummy-tie NullRanker sweep under 'unfiltered' only, = the arm's own answers (rc {ss.returncode})",
      sorted(ssr) == [("ss", NS.UNFILTERED), ("ssn", NS.UNFILTERED)]
      and ssr[("ss", NS.UNFILTERED)]["acc@1"] == 0.5 and ssr[("ss", NS.UNFILTERED)]["no_difference_share"] == 0.5
      and ssr[("ssn", NS.UNFILTERED)]["acc@1"] == 0.5 and ssr[("ssn", NS.UNFILTERED)]["no_difference_share"] == 0.5)
print(f"{len(PASSED)} checks passed")
