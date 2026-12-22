"""The no-difference evaluation AFTER the run, for every rule at once (null-mode sweeps of the sweep driver).

usage: python tools/null_eval.py --store STORE_DIR [--store ...] [--sweep REGEX] [--out PREFIX] [--n 5]

A rule is (test, correction, threshold) over the q-value columns a config's scored rows carry (components/null_statistics.py):
the CLIP ranker's Welch and Mann-Whitney tests, or a selection-based approach's family test ("sel"), each with BH / Storey /
Storey+1 at 0.05 and 0.25; the single-stage and full-set feature-based approaches' permutation test on the norm of the
token-averaged embedding difference ("featnorm", one p-value per config, so no correction: featnorm/none/0.05 and /0.25);
plus "unfiltered" (the ranked list as it is). An approach without q-values (the single-stage image- and caption-based
approaches, which answer NO DIFFERENCE themselves) has only "unfiltered", which is then its own answer.

Under a rule a config's answer is its ranked list filtered to the hypotheses with q <= threshold, in rank order; an empty
answer is "no difference":
  null config        correct (score 1 = verdict 2) iff the answer is empty, else 0 -- no judge needed;
  comparison config  0 if the answer is empty, else acc@1 = verdict(first)/2 and acc@5 = max verdict over the first n / 2, from
                     the judge's verdicts_by_rank (the null-mode judge saw the union of every rule's top n, components/evaluator.py).
A config whose list is EMPTY (the approach proposed nothing) answers "no difference" under every rule of its sweep -- the rules
come from the sweep's non-empty configs; a non-empty config whose rules differ from theirs is refused.
Reported per sweep and rule: configs, the share answered "no difference", and (comparison sweeps) mean acc@1 / acc@5.
Fails fast on a judged config whose verdicts do not cover a rule's top n. A store judged without per-rank verdicts (no
verdicts_by_rank) yields only "unfiltered", from the judge's own acc@1 / acc@5, and the sweep is marked so.
"""
import argparse
import json
import os
import re
import sys
from collections import defaultdict

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from components import null_statistics as NS  # noqa: E402


def load(path):
    with open(path) as f:
        return json.load(f)


def config_scores(rows, metrics, n):
    """{rule: (said_no_difference, score_or_acc1, acc5)} for one judged null-mode config."""
    null = float(metrics.get("null_difference", 0.0)) == 1.0
    vb = metrics.get("verdicts_by_rank")
    if vb is None and rows:
        # a store without per-rank verdicts: only the unfiltered answer, from the judge's own metrics
        nd = float(metrics.get("no_difference_answer", 0.0)) == 1.0
        return {NS.UNFILTERED: (nd, float(metrics["acc@1"]), float(metrics["acc@5"]))}, True
    verdicts = {int(k): int(v) for k, v in json.loads(vb or "{}").items()}
    out = {}
    for rule, idx in NS.rule_lists(rows).items():
        if not idx:
            out[rule] = (True, 1.0 if null else 0.0, 1.0 if null else 0.0)
        elif null:
            out[rule] = (False, 0.0, 0.0)
        else:
            top = idx[:n]
            missing = [i for i in top if i not in verdicts]
            if missing:
                raise ValueError(f"rule {rule}: ranks {missing} of its top {n} were not judged (verdicts for {sorted(verdicts)})")
            out[rule] = (False, verdicts[top[0]] / 2, max(verdicts[i] for i in top) / 2)
    return out, False


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--store", action="append", required=True, help="result store directory (repeatable)")
    ap.add_argument("--sweep", default=".*", help="regex on the sweep key")
    ap.add_argument("--n", type=int, default=5, help="the judged window per rule (evaluator.n_hypotheses)")
    ap.add_argument("--out", help="write PREFIX.json and PREFIX.md")
    a = ap.parse_args()
    results = []
    for store in a.store:
        for key in sorted(os.listdir(store)):
            sdir = os.path.join(store, key)
            if not re.search(a.sweep, key) or not os.path.isfile(os.path.join(sdir, "sweep.json")):
                continue
            agg = defaultdict(lambda: {"n": 0, "no_diff": 0, "acc1": 0.0, "acc5": 0.0})
            kinds, n_cfg, n_skip, pre, per_cfg = set(), 0, 0, False, []
            cdir = os.path.join(sdir, "configs")
            for c in sorted(os.listdir(cdir)) if os.path.isdir(cdir) else []:
                jp, rp = os.path.join(cdir, c, "judge.json"), os.path.join(cdir, c, "rank.json")
                if not (os.path.isfile(jp) and os.path.isfile(rp)):
                    n_skip += 1
                    continue
                metrics = load(jp).get("metrics") or {}
                if metrics.get("difference_mode") != "null":
                    n_skip += 1
                    continue
                rows = load(rp).get("scored_hypotheses") or []
                scores, legacy = config_scores(rows, metrics, a.n)
                pre |= legacy
                null = float(metrics.get("null_difference", 0.0)) == 1.0
                kinds.add("null" if null else "comparison")
                n_cfg += 1
                per_cfg.append((c, null, bool(rows), scores))
            if not n_cfg:
                continue
            # An empty list carries no q columns, so config_scores names only "unfiltered" for it; filtered by any rule it is
            # still empty, i.e. "no difference". Score it under every rule of its sweep, or it silently leaves those rules'
            # denominators.
            rules = set().union(*(s.keys() for _, _, nonempty, s in per_cfg if nonempty)) or {NS.UNFILTERED}
            for c, null, nonempty, scores in per_cfg:
                if nonempty and set(scores) != rules:
                    raise ValueError(f"{key} config {c}: rules {sorted(scores)} differ from the sweep's {sorted(rules)}")
                if not nonempty:
                    scores = {r: scores.get(r, (True, 1.0 if null else 0.0, 1.0 if null else 0.0)) for r in rules}
                for rule, (nd, s1, s5) in scores.items():
                    g = agg[rule]
                    g["n"] += 1
                    g["no_diff"] += nd
                    g["acc1"] += s1
                    g["acc5"] += s5
            kind = "/".join(sorted(kinds))
            for rule, g in sorted(agg.items()):
                results.append({"store": os.path.basename(os.path.normpath(store)), "sweep": key, "kind": kind, "rule": rule,
                                "configs": g["n"], "no_difference_share": g["no_diff"] / g["n"],
                                "acc@1": g["acc1"] / g["n"], "acc@5": g["acc5"] / g["n"], "without_verdicts_by_rank": pre,
                                "configs_skipped": n_skip})
    lines = ["| sweep | kind | rule | configs | answered no difference | acc@1 (null: correct) | acc@5 |", "|---|---|---|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r['sweep']}{' (no per-rank verdicts)' if r['without_verdicts_by_rank'] else ''} | {r['kind']} | {r['rule']} | {r['configs']} | "
                     f"{100 * r['no_difference_share']:.1f} % | {r['acc@1']:.3f} | {r['acc@5']:.3f} |")
    print("\n".join(lines))
    if a.out:
        with open(a.out + ".json", "w") as f:
            json.dump(results, f, indent=1)
        with open(a.out + ".md", "w") as f:
            f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
