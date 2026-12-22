"""Mean results per approach from result stores of the sweep driver, with bootstrap confidence intervals.

    python tools/aggregate_results.py --store STORE_DIR [--store ...] [--sweep REGEX] [--judge-label L]
        [--n-boot 10000] [--seed 0] [--resample-seeds] [--allow-incomplete] [--json OUT]

Every sweep in the stores (a <store>/<key>/sweep.json, sweeps/result_store.py) whose key matches --sweep belongs to the
GROUP of its (kind, bench_root, arm, purity, concentration, evaluation mode); the sweeps of one group are its seeds
(their root_seed; two sweeps of one group with the same root_seed are refused). Pass the stores of all seeds of an
approach. One row per group, with the metrics of the judge's verdicts (judge.json; --judge-label: an extra judge's):

  single mode  Acc@1, Acc@5 (a config whose approach returned no hypothesis scores 0)
  multi mode   concept recall (CR), R-concept-recall (R-CR, concept recall of the first R hypotheses for R ground-truth
               differences) and average precision (AP), as components/difference_modes.multi_metrics defines them
  null mode    not aggregated here: the no-difference decision needs a rule (test, correction, threshold); use
               tools/null_eval.py

Each set-pair (config) is first averaged over the group's seeds, then the set-pairs are averaged; the 95 % confidence
interval is a percentile bootstrap over set-pairs (--n-boot resamples, random.Random(--seed), the draws of
tools/table_markers.py). --resample-seeds also resamples the seeds within each drawn set-pair (two-level bootstrap). A
config that is not judged in every seed (skipped for too few images, failed, or not yet run) fails the tool unless
--allow-incomplete, which leaves such set-pairs out of the group and reports how many. Significance markers between the
approaches of a column: tools/table_markers.py.
"""
import argparse
import json
import math
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sweeps.result_store import Store, read_json  # noqa: E402
import table_markers as TM  # noqa: E402

METRICS = {"single": ("acc@1", "acc@5"), "multi": ("concept_recall", "r_concept_recall", "average_precision")}
SHORT = {"acc@1": "Acc@1", "acc@5": "Acc@5", "concept_recall": "CR", "r_concept_recall": "R-CR", "average_precision": "AP"}


def add_store_args(ap: argparse.ArgumentParser) -> None:
    """The store-reading options shared with tools/table_markers.py."""
    ap.add_argument("--store", action="append", required=True, help="result store directory (repeatable)")
    ap.add_argument("--sweep", default=".*", help="regex on the sweep key (default: every sweep)")
    ap.add_argument("--judge-label", default=None, help="read an extra judge's verdicts (judge_<label>.json) instead of the first judge's")
    ap.add_argument("--allow-incomplete", action="store_true", help="leave out set-pairs not judged in every seed instead of failing")
    ap.add_argument("--n-boot", type=int, default=10000, help="bootstrap resamples (default 10000)")
    ap.add_argument("--seed", type=int, default=0, help="seed of the bootstrap generator (default 0)")
    ap.add_argument("--json", default=None, help="also write the results to this JSON file")


def _selected(spec: dict, n: int) -> list:
    """The indices a sweep ran (sweeps/sweep_enum.selected_indices)."""
    if spec.get("indices") is not None:
        return sorted(int(i) for i in spec["indices"])
    if spec.get("limit") is not None:
        return list(range(min(int(spec["limit"]), n)))
    return list(range(n))


def _judge_metrics(store: Store, key: str, index: int, label):
    """(state, metrics) of a config's judge: the first judge, or the extra judge `label` (whose verdicts are in
    judge_<label>.json unless the first judge carries that label)."""
    st = store.status(key, index)
    for stage in ("propose", "rank"):
        if store.stage_state(st, stage) != "done":
            return f"{stage} {store.stage_state(st, stage)}", None
    first = read_json(store.stage_file(key, index, "judge"))
    if label is None or (first is not None and (first.get("judge_label") or (first.get("metrics") or {}).get("judge_label")) == label):
        state, obj = store.stage_state(st, "judge"), first
    else:
        state, obj = store.judge_state(st, label), read_json(store.stage_file(key, index, f"judge_{label}"))
    if state != "done" or obj is None:
        return f"judge {state}", None
    return "done", obj.get("metrics") or {}


def _values(metrics: dict, where: str) -> tuple:
    """(mode, {metric: value}) of one judged config."""
    mode = metrics.get("difference_mode") or "single"
    if mode not in METRICS:
        return mode, None
    out = {}
    for m in METRICS[mode]:
        v = metrics.get(m)
        if isinstance(v, (int, float)) and math.isfinite(v):
            out[m] = float(v)
        elif mode == "single" and metrics.get("n_candidates") == 0:
            out[m] = 0.0                # the approach returned no hypothesis: nothing correct
        else:
            raise SystemExit(f"{where}: {m} = {v!r} with {metrics.get('n_candidates')!r} candidates")
    return mode, out


def column_key(g: dict) -> tuple:
    """Groups with the same column key are approaches compared on the same set-pairs."""
    return g["kind"], g["bench_root"], g["purity"], g["concentration"], g["mode"]


def column_label(g: dict) -> str:
    root = g["bench_root"]
    root = root.split("/configs/", 1)[1] if "/configs/" in root else root
    return f"{root} (purity {g['purity']}, concentration {g['concentration']}, {g['mode']} mode)"


def load_groups(stores, sweep_regex=".*", judge_label=None, allow_incomplete=False) -> list:
    """-> one dict per group (module docstring): kind, bench_root, base_config, approach, purity, concentration, mode, seeds,
    sweeps, metrics, scores {config index: {root_seed: {metric: value}}}, dropped (set-pairs left out), skipped_null."""
    groups, skipped_null = {}, []
    for root in stores:
        if not os.path.isdir(root):
            raise SystemExit(f"--store {root} is not a directory")
        store = Store(root)
        for key in sorted(os.listdir(root)):
            sw = store.load_sweep(key) if re.search(sweep_regex, key) else None
            if sw is None:
                continue
            spec = sw["spec"]
            seed = int(sw["root_seed"])
            cfgs = sw["configs"]
            per_cfg, missing, modes = {}, {}, set()
            for i in _selected(spec, len(cfgs)):
                state, metrics = _judge_metrics(store, key, i, judge_label)
                if metrics is None:
                    missing[i] = state
                    continue
                mode, vals = _values(metrics, f"{root} {key} config {i}")
                modes.add(mode)
                per_cfg[i] = vals
            if len(modes) > 1:
                raise SystemExit(f"{root} {key}: configs judged in several modes {sorted(modes)}")
            mode = modes.pop() if modes else (spec.get("difference_mode") or "single")
            if mode == "null":
                skipped_null.append(f"{root}/{key}")
                continue
            gk = (spec["kind"], spec["bench_root"], spec["base_config"], spec["purity"], spec.get("concentration"), mode)
            g = groups.setdefault(gk, {"kind": spec["kind"], "bench_root": spec["bench_root"], "base_config": spec["base_config"],
                                       "approach": os.path.splitext(os.path.basename(spec["base_config"]))[0],
                                       "purity": spec["purity"], "concentration": spec.get("concentration"), "mode": mode,
                                       "metrics": METRICS[mode], "seeds": [], "sweeps": [], "per_seed": {}, "missing": {},
                                       "configs": None})
            if seed in g["per_seed"]:
                raise SystemExit(f"two sweeps of one approach with root_seed {seed}: {g['sweeps'][g['seeds'].index(seed)]} and "
                                 f"{root}/{key}; select one with --sweep")
            ident = [(c["index"], c.get("cfg_path"), c.get("difficulty")) for c in cfgs]
            if g["configs"] is not None and g["configs"] != ident:
                raise SystemExit(f"{root}/{key}: its configs are not those of the other seeds of {g['approach']} on {g['bench_root']}")
            g["configs"] = ident
            g["seeds"].append(seed)
            g["sweeps"].append(f"{root}/{key}")
            g["per_seed"][seed] = per_cfg
            g["missing"][seed] = missing
    out = []
    for g in groups.values():
        complete = set.intersection(*(set(v) for v in g["per_seed"].values()))
        every = set.union(*(set(v) | set(g["missing"][s]) for s, v in g["per_seed"].items()))
        if complete != every and not allow_incomplete:
            lines = [f"  root_seed {s}: {len(m)} config(s) not judged, e.g. {sorted(m.items())[:3]}" for s, m in g["missing"].items() if m]
            raise SystemExit(f"{g['approach']} on {g['bench_root']}: {len(every - complete)} of {len(every)} set-pairs are not judged in "
                             f"every seed (pass --allow-incomplete to leave them out):\n" + "\n".join(lines))
        if not complete:
            raise SystemExit(f"{g['approach']} on {g['bench_root']}: no set-pair is judged in every seed")
        g["scores"] = {i: {s: g["per_seed"][s][i] for s in sorted(g["per_seed"])} for i in sorted(complete)}
        g["dropped"] = len(every - complete)
        g["seeds"] = sorted(g["seeds"])
        g["skipped_null"] = skipped_null
        for k in ("per_seed", "missing", "configs"):
            del g[k]
        out.append(g)
    if skipped_null:
        print(f"note: {len(skipped_null)} null-mode sweep(s) skipped (use tools/null_eval.py): {', '.join(skipped_null[:5])}"
              + (" ..." if len(skipped_null) > 5 else ""), file=sys.stderr)
    return sorted(out, key=lambda g: (column_label(g), g["approach"]))


def summarise(g: dict, n_boot: int, seed: int, resample_seeds: bool) -> dict:
    """Per metric: the mean over set-pairs of the per-set-pair seed means, and its 95 % bootstrap CI."""
    res = {}
    for m in g["metrics"]:
        per_cfg = [[g["scores"][i][s][m] for s in sorted(g["scores"][i])] for i in sorted(g["scores"])]
        if resample_seeds:
            mu, lo, hi = TM.boot_ci_two_level(per_cfg, n_boot, seed)
        else:
            mu, lo, hi = TM.boot_ci([TM.mean(v) for v in per_cfg], n_boot, seed)
        res[m] = {"mean": mu, "ci_lo": lo, "ci_hi": hi}
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    add_store_args(ap)
    ap.add_argument("--resample-seeds", action="store_true", help="two-level bootstrap: set-pairs, then seeds within a set-pair")
    a = ap.parse_args(argv)
    groups = load_groups(a.store, a.sweep, judge_label=a.judge_label, allow_incomplete=a.allow_incomplete)
    if not groups:
        raise SystemExit("no single- or multi-mode sweep found in the stores")
    rows, lines = [], []
    for mode in ("single", "multi"):
        gs = [g for g in groups if g["mode"] == mode]
        if not gs:
            continue
        ms = METRICS[mode]
        lines += [f"\n### {mode} mode", "", "| approach | split | seeds | set-pairs | " + " | ".join(f"{SHORT[m]} [95 % CI]" for m in ms) + " |",
                  "|---|---|---|---|" + "---|" * len(ms)]
        for g in gs:
            res = summarise(g, a.n_boot, a.seed, a.resample_seeds)
            n_txt = f"{len(g['scores'])}" + (f" ({g['dropped']} left out)" if g["dropped"] else "")
            lines.append(f"| {g['approach']} | {column_label(g)} | {len(g['seeds'])} | {n_txt} | "
                         + " | ".join(f"{res[m]['mean']:.3f} [{res[m]['ci_lo']:.3f}, {res[m]['ci_hi']:.3f}]" for m in ms) + " |")
            rows.append({k: g[k] for k in ("approach", "base_config", "kind", "bench_root", "purity", "concentration", "mode",
                                            "seeds", "sweeps", "dropped")} | {"set_pairs": len(g["scores"]), "results": res})
    print("\n".join(lines))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
