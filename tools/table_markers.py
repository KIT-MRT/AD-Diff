"""Significance markers for result tables, and the bootstrap statistics behind them and behind tools/aggregate_results.py.

Per table column and metric: the reference is the approach with the highest mean (or a named one); every other approach is
tested against it with a two-sided PAIRED BOOTSTRAP test over set-pairs (configs); the p-values are Holm-adjusted within the
column; the reference is marked "best", an approach whose adjusted p >= alpha gets a dagger ("not significantly different
from the best approach in the column").

Unit and pairing: a set-pair's difference is its mean over the seeds BOTH approaches have of (score A - score B) (seed k of
A with seed k of B); the bootstrap resamples set-pairs (10,000 draws, random.Random(0)). The p-value inverts that percentile
interval: p = min(1, 2 * min((#{m* <= 0} + 1), (#{m* >= 0} + 1)) / (n + 1)) over the bootstrap means m*; it is < 0.05
exactly when the 95 % percentile CI excludes 0 (up to the +1). Equal per-set-pair scores everywhere give p = 1.

Input of column(): {approach: {config_ident: {seed: score}}}; every approach must hold the same configs (fail fast) and at
least one seed in common with the reference. Mean = the mean over configs of each config's seed mean. Ties for the best
mean: the first in `order` is the reference (the tie then gets p = 1 if identical per config).

    python tools/table_markers.py --store STORE_DIR [--store ...] [--sweep REGEX] [--metric acc@1] [--reference ARM_NAME]
        [--alpha 0.05] [--n-boot 10000] [--judge-label L] [--allow-incomplete] [--json OUT]

reads the stores as tools/aggregate_results.py does; a column is every approach (arm) swept on the same benchmark tree
with the same purity, concentration and evaluation mode. Library functions: stdlib only.
"""
import argparse
import itertools
import json
import random
import sys

ALPHA = 0.05
DAGGER = "†"


class MarkerError(Exception):
    pass


def mean(xs):
    return sum(xs) / len(xs)


def holm(ps):
    """Holm-adjusted p-values, in the input order: sorted ascending p_(1)..p_(m), adjusted p_(j) = max over l <= j of
    min(1, (m - l + 1) * p_(l))."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run, m = [0.0] * len(ps), 0.0, len(ps)
    for j, i in enumerate(order):
        run = max(run, min(1.0, (m - j) * ps[i]))
        out[i] = run
    return out


def boot_means(d, n=10000, seed=0):
    """The n bootstrap means of the values d (resampled with replacement, random.Random(seed)), sorted ascending."""
    if not d:
        raise MarkerError("no configs")
    r = random.Random(seed)
    k = len(d)
    return sorted(sum(r.choices(d, k=k)) / k for _ in range(n))


def percentile_ci(ms):
    """The 95 % percentile interval of sorted bootstrap means."""
    n = len(ms)
    return ms[int(0.025 * n)], ms[min(n - 1, int(0.975 * n))]


def boot_ci(d, n=10000, seed=0):
    """(mean, CI lo, CI hi) of the values d: 95 % percentile bootstrap over the values (the draws of paired_boot)."""
    lo, hi = percentile_ci(boot_means(d, n, seed))
    return mean(d), lo, hi


def boot_ci_two_level(per_cfg, n=10000, seed=0):
    """(mean, CI lo, CI hi) from a TWO-LEVEL bootstrap: resample configs with replacement, and within each drawn config its
    seeds with replacement; the estimate is the mean over configs of the per-config seed means. per_cfg: one list of
    per-seed values per config. Exact: a config with s seeds is replaced by the s**s equally likely means of a seed
    resample, so one draw from that expanded list (weighted 1 / s**s, so every config has weight 1) is one config-then-seeds
    draw."""
    if not per_cfg:
        raise MarkerError("no configs")
    vals, w = [], []
    for v in per_cfg:
        combos = [sum(t) / len(t) for t in itertools.product(v, repeat=len(v))]
        vals += combos
        w += [1.0 / len(combos)] * len(combos)
    r = random.Random(seed)
    k = len(per_cfg)
    cw, acc = [], 0.0
    for x in w:
        acc += x
        cw.append(acc)
    ms = sorted(sum(r.choices(vals, cum_weights=cw, k=k)) / k for _ in range(n))
    lo, hi = percentile_ci(ms)
    return mean([mean(v) for v in per_cfg]), lo, hi


def paired_boot(d, n=10000, seed=0):
    """(mean, CI lo, CI hi, p, bootstrap SE) of the per-config differences d: percentile bootstrap over configs and the
    two-sided p-value that inverts it."""
    ms = boot_means(d, n, seed)
    le = sum(1 for m in ms if m <= 0)
    ge = sum(1 for m in ms if m >= 0)
    p = min(1.0, 2 * min(le + 1, ge + 1) / (n + 1))
    mu = sum(ms) / n
    se = (sum((m - mu) ** 2 for m in ms) / (n - 1)) ** 0.5
    lo, hi = percentile_ci(ms)
    return mean(d), lo, hi, p, se


def config_means(per_cfg):
    """{ident: mean over its seeds (in seed order)}, in sorted ident order (sums do not depend on dict order)"""
    return {c: mean([per_cfg[c][s] for s in sorted(per_cfg[c])]) for c in sorted(per_cfg)}


def column(per_row, order, reference=None, n=10000, seed=0, alpha=ALPHA):
    """Markers of one column and metric. per_row: {approach: {ident: {seed: score}}}; order: the table's row order (every key of
    per_row once). -> {approach: dict(accuracy, n_configs, n_seeds, reference, diff, diff_lo, diff_hi, p_raw, p_holm, se, marker)}
    with marker "best" (the reference), DAGGER or ""."""
    if sorted(order) != sorted(per_row) or len(set(order)) != len(order):
        raise MarkerError(f"order {order} is not the rows {sorted(per_row)}")
    idents = {a: set(v) for a, v in per_row.items()}
    ref_ids = idents[order[0]]
    for a in order[1:]:
        if idents[a] != ref_ids:
            raise MarkerError(f"{a} and {order[0]} hold different configs ({len(idents[a] ^ ref_ids)} differ)")
    acc = {a: mean(list(config_means(per_row[a]).values())) for a in order}
    if reference is None:
        best = max(acc.values())
        reference = next(a for a in order if acc[a] == best)
    elif reference not in per_row:
        raise MarkerError(f"reference {reference!r} is not a row")
    others = [a for a in order if a != reference]
    res = {}
    for a in others:
        d = []
        for c in sorted(ref_ids):
            xa, xr = per_row[a][c], per_row[reference][c]
            common = sorted(set(xa) & set(xr))
            if not common:
                raise MarkerError(f"{a} vs {reference}, config {c}: no seed in common ({sorted(xa)} vs {sorted(xr)})")
            d.append(mean([xa[s] - xr[s] for s in common]))
        m, lo, hi, p, se = paired_boot(d, n, seed)
        res[a] = dict(diff=m, diff_lo=lo, diff_hi=hi, p_raw=p, se=se)
    adj = holm([res[a]["p_raw"] for a in others])
    out = {}
    for a in order:
        base = dict(accuracy=acc[a], n_configs=len(ref_ids), n_seeds=max(len(v) for v in per_row[a].values()), reference=reference)
        if a == reference:
            out[a] = dict(base, diff=0.0, diff_lo=0.0, diff_hi=0.0, p_raw=None, p_holm=None, se=0.0, marker="best")
        else:
            ph = adj[others.index(a)]
            out[a] = dict(base, **res[a], p_holm=ph, marker=DAGGER if ph >= alpha else "")
    return out


def main(argv=None):
    import os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import aggregate_results as AR
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    AR.add_store_args(ap)
    ap.add_argument("--metric", default="acc@1", help="acc@1 | acc@5 (single mode), concept_recall | r_concept_recall | "
                    "average_precision (multi mode)")
    ap.add_argument("--reference", default=None, help="the reference approach (arm file name without .yaml); default: the best")
    ap.add_argument("--alpha", type=float, default=ALPHA)
    a = ap.parse_args(argv)
    groups = AR.load_groups(a.store, a.sweep, judge_label=a.judge_label, allow_incomplete=a.allow_incomplete)
    columns = {}
    for g in groups:
        if a.metric in g["metrics"]:
            columns.setdefault(AR.column_key(g), []).append(g)
    if not columns:
        raise SystemExit(f"no sweep in the stores reports {a.metric}")
    results, lines = [], []
    for ck, gs in sorted(columns.items(), key=lambda kv: str(kv[0])):
        names = [g["approach"] for g in gs]
        if len(set(names)) != len(names):
            raise SystemExit(f"column {AR.column_label(gs[0])}: two groups with one approach name {sorted(names)}")
        per_row = {g["approach"]: {i: {s: v[a.metric] for s, v in by_seed.items()} for i, by_seed in g["scores"].items()} for g in gs}
        order = sorted(per_row)
        if len(order) < 2:
            continue
        if a.reference is not None and a.reference not in per_row:
            raise SystemExit(f"column {AR.column_label(gs[0])}: the reference {a.reference!r} is not among its approaches {order}")
        try:
            res = column(per_row, order, reference=a.reference, n=a.n_boot, seed=a.seed, alpha=a.alpha)
        except MarkerError as e:
            raise SystemExit(f"column {AR.column_label(gs[0])}: {e}")
        lines += [f"\n### {AR.column_label(gs[0])} -- {a.metric}", "",
                  "| approach | seeds | set-pairs | mean | difference to the reference [95 % CI] | p | p (Holm) | marker |",
                  "|---|---|---|---|---|---|---|---|"]
        for name in order:
            r = res[name]
            p = "" if r["p_raw"] is None else f"{r['p_raw']:.4f}"
            ph = "" if r["p_holm"] is None else f"{r['p_holm']:.4f}"
            lines.append(f"| {name} | {r['n_seeds']} | {r['n_configs']} | {r['accuracy']:.3f} | {r['diff']:+.3f} "
                         f"[{r['diff_lo']:+.3f}, {r['diff_hi']:+.3f}] | {p} | {ph} | {r['marker']} |")
            results.append(dict(r, column=AR.column_label(gs[0]), metric=a.metric, approach=name))
    print("\n".join(lines))
    print(f"\nmarker: best = the reference; {DAGGER} = not significantly different from it (two-sided paired bootstrap over "
          f"set-pairs, {a.n_boot} resamples, Holm-adjusted within the column, alpha = {a.alpha})")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
