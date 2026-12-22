"""AD-Diff Bench sub-splits of a config (multiple differences; no difference: null / comparison / dilution null), in ONE place.

Reporting rule: the null and comparison sub-splits are always reported separately, never averaged with another
sub-split. A sweep is the unit every table averages over, so
a sweep whose configs span two sub-splits would mix them in every mean it produces: refuse_mixed_sub_splits stops
it at enumeration (sweeps/sweep_enum.py, and the two sequential sweep scripts). This module only names the sub-split.

sub_split(data_block) -> "<construction>/<shape>":
  construction  single (an ordinary config: the single- and multiple-differences configs),
                null (split_target, null_difference: true), comparison (split_target, null_difference: false),
                dilution_null (dilution_replay)
  shape         one (data.group1_dir, or a web / csv item) or multi (data.group1_dirs)
e.g. "single/one" for a single-difference config, "single/multi" for multiple differences, "null/multi", "dilution_null/one".
"""
from typing import Dict, Iterable, Optional, Tuple

CONSTRUCTIONS = ("single", "null", "comparison", "dilution_null")
SHAPES = ("one", "multi")


def sub_split(data_block: Optional[Dict]) -> str:
    """The sub-split of a config's (or a web item's forwarded) data block. Fails on a null field without its partner,
    an unknown construction, or a dilution null that says it is not a null; main.null_construction checks the rest
    of the fields when the config is loaded."""
    d = data_block or {}
    shape = "multi" if "group1_dirs" in d else "one"
    nc, nd = d.get("null_construction"), d.get("null_difference")
    if nc is None:
        if nd is not None or "dilution_null" in d:
            raise ValueError(f"data.null_difference / data.dilution_null without data.null_construction ({nd!r})")
        return f"single/{shape}"
    if not isinstance(nd, bool):
        raise ValueError(f"data.null_construction={nc!r} needs data.null_difference true or false, got {nd!r}")
    if nc == "split_target":
        return f"{'null' if nd else 'comparison'}/{shape}"
    if nc == "dilution_replay":
        if nd is not True:
            raise ValueError("data.null_construction=dilution_replay is a null difference: data.null_difference must be true")
        return f"dilution_null/{shape}"
    raise ValueError(f"data.null_construction={nc!r}: one of split_target, dilution_replay")


def refuse_mixed_sub_splits(items: Iterable[Tuple[str, Optional[Dict]]], where: str) -> Optional[str]:
    """`items` = (label, data block) per config of one sweep. Returns the sweep's one sub-split (None for no items);
    raises ValueError naming each sub-split's count and an example when there is more than one."""
    seen: Dict[str, list] = {}
    for label, d in items:
        seen.setdefault(sub_split(d), []).append(label)
    if len(seen) > 1:
        raise ValueError(f"{where} spans {len(seen)} AD-Diff-Bench sub-splits ("
                         + "; ".join(f"{s}: {len(v)}, e.g. {v[0]}" for s, v in sorted(seen.items()))
                         + "). Every mean over a sweep would mix them, and the null and comparison sub-splits are reported "
                           "separately, never averaged with another: sweep each on its own bench_root.")
    return next(iter(seen), None)
