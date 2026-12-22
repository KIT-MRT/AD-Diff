"""The three evaluation modes of AD-Diff Bench: single, null and multi difference.

  single  the annotation-filtered single-difference trees, CLIP-filtered, web. Evaluation and approaches unchanged.
  null    the no-difference sub-splits and their comparisons, incl. the dilution nulls, whose comparison is the
          base c < 1 config itself (so the mode is a SWEEP setting, not derivable from the config alone). An empty
          hypothesis list says "no difference": no judge call; 2 on a null config, 0 on a comparison config. A null
          config with hypotheses scores 0, no judge call. A comparison config with hypotheses is judged as in single
          mode; on a multi-difference comparison each hypothesis is judged against each part and the best verdict counts.
          Only the single-stage approaches answer "no difference" during the run (their own NO DIFFERENCE answer); every approach with a statistical test returns its single-mode list and logs
          the test's p-values with BH / Storey summaries (components/null_statistics.py), so every comparison config is
          judged, and tools/null_eval.py applies each rule (test x correction x threshold) after the run.
  multi   the multiple-differences sub-split. The approach returns a ranked list, one hypothesis per difference, without
          knowing how many there are; the first MULTI_MAX_HYPOTHESES are judged, each against every part with today's
          prompt (gt_a = the part, gt_b = group2). Verdict 2 -> 1, 1 -> 0.5. multi_metrics() computes the metrics.

The mode reaches the approach as proposer_args["difference_mode"]; in null and multi mode it sees proposer_run_meta()'s data:
no ground-truth phrases, no null markers, no part list, no path naming the tree or pair, and neutral group labels on the
images, so neither "is this a null?" nor "how many differences?" can be read from what the harness hands it.

An arm declares the modes its approach implements as the top-level `difference_modes` (default [single]); a run in any
other mode is refused (resolve_difference_mode): until an arm declares null or multi mode, nothing runs in them.
"""
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

from components.sub_splits import sub_split

MODES = ("single", "null", "multi")
MODE_KEY = "difference_mode"          # top-level key of a (flattened) run config; set by the sweep spec
ARM_MODES_KEY = "difference_modes"    # top-level key of an arm config: the modes the approach implements
MULTI_MAX_HYPOTHESES = 25             # the multi-mode list is capped at 25 per config
NEUTRAL_LABELS = ("group 1", "group 2")

# What the approach must not see in null / multi mode. data keys: the ground truth and the construction. Top-level keys
# of run_meta: paths and names that spell out the tree (null_difference/ vs null_comparison/) or the pair.
PROPOSER_HIDDEN_DATA_KEYS = ("group1", "group2", "difference", "group1_parts", "group2_parts", "null_difference",
                             "null_construction", "dilution_null", "group1_dirs", "num_images_per_subset", "category")
PROPOSER_HIDDEN_META_KEYS = ("config", "cfg_path", "sweep_name")


class DifferenceModeError(ValueError):
    """A run in a mode its config or its arm does not support."""


def default_mode(sub: str) -> str:
    """The mode a config runs in when the sweep names none: its sub-split's (components.sub_splits)."""
    if sub == "single/one":
        return "single"
    if sub == "single/multi":
        return "multi"
    return "null"


def check_mode(mode: str, sub: str, concentration: float, where: str = "this config") -> None:
    """Refuse a mode the config's sub-split does not define. Null mode also takes an ordinary config at c < 1: that is
    the comparison of a dilution null."""
    if mode not in MODES:
        raise DifferenceModeError(f"{where}: difference_mode must be one of {MODES}, got {mode!r}")
    construction = sub.split("/")[0]
    if mode == "single" and sub != "single/one":
        raise DifferenceModeError(f"{where} ({sub}) cannot run in single mode: "
                                  + ("a multi-difference config runs in multi mode" if sub == "single/multi"
                                     else "a null / comparison config runs in null mode"))
    if mode == "multi" and sub != "single/multi":
        raise DifferenceModeError(f"{where} ({sub}) cannot run in multi mode: only the multi-difference sub-split does")
    if mode == "null" and construction == "single" and not float(concentration) < 1.0:
        raise DifferenceModeError(f"{where} ({sub}, c = {concentration}) cannot run in null mode: an ordinary config is a "
                                  "null-mode comparison only at c < 1, as a dilution null's comparison; at c = 1 the "
                                  "comparison sub-split is null_comparison/")


def resolve_difference_mode(args: Dict) -> str:
    """The run's mode: args[MODE_KEY] (the sweep spec writes it into the flattened config), else the sub-split's default.
    Checked against the config's sub-split and against the arm's declared modes (args[ARM_MODES_KEY], default
    [single]). Refuses the retired allow_null_difference key, which difference_modes replaces."""
    if "allow_null_difference" in args:
        raise DifferenceModeError("allow_null_difference is replaced by the arm's difference_modes (e.g. [single, null]); "
                                  "see components/difference_modes.py")
    if MODE_KEY in args and args[MODE_KEY] is None:
        raise DifferenceModeError(f"{MODE_KEY} is YAML null: a bare `null` is YAML's null value, not the mode -- write {MODE_KEY}: \"null\"")
    d = args.get("data") or {}
    sub = sub_split(d)
    mode = args.get(MODE_KEY)
    mode = default_mode(sub) if mode is None else mode
    check_mode(mode, sub, d.get("concentration", 1.0))
    arm_modes = args.get(ARM_MODES_KEY, ["single"])
    if not isinstance(arm_modes, (list, tuple)) or not arm_modes or any(m not in MODES for m in arm_modes):
        raise DifferenceModeError(f"{ARM_MODES_KEY} must be a non-empty list of {MODES}, got {arm_modes!r}")
    if mode not in arm_modes:
        raise DifferenceModeError(f"this run is in {mode} mode ({sub}), but the arm declares {ARM_MODES_KEY} = {list(arm_modes)}: "
                                  f"its approach has no {mode}-mode behaviour (an approach that ignores the mode would "
                                  + ("never answer 'no difference'" if mode == "null" else "rank for one difference")
                                  + ", and the run would be scored as if it had one)")
    proposer_mode_overrides(args, mode)       # a malformed proposer_modes block fails here, before any work
    ranker_mode_overrides(args, mode)         # the same for ranker_modes
    return mode


PROPOSER_MODES_KEY = "proposer_modes"   # top-level arm key: {null: {proposer keys}, multi: {proposer keys}}
FIXED_PROPOSER_KEYS = ("method", "model")   # a mode changes how the approach is asked, never which approach it is
RANKER_MODES_KEY = "ranker_modes"       # top-level arm key: {null: {ranker keys}, multi: {ranker keys}}
FIXED_RANKER_KEYS = ("method", "model")     # a mode changes how the ranker orders the list, never which ranker or model ranks


def _mode_overrides(args: Dict, mode: str, block_key: str, fixed_keys: Tuple[str, ...], section: str) -> Dict:
    block = args.get(block_key)
    if block is None:
        return {}
    if not isinstance(block, dict) or not block or set(block) - {"null", "multi"}:
        raise DifferenceModeError(f"{block_key} must map null and / or multi to {section} keys, got {block!r}")
    declared = args.get(ARM_MODES_KEY, ["single"])
    for m, keys in block.items():
        if m not in declared:
            raise DifferenceModeError(f"{block_key}.{m}: the arm does not declare {m} mode in {ARM_MODES_KEY} ({declared})")
        if not isinstance(keys, dict) or not keys:
            raise DifferenceModeError(f"{block_key}.{m} must be a non-empty mapping of {section} keys, got {keys!r}")
        fixed = sorted(set(keys) & set(fixed_keys))
        if fixed:
            raise DifferenceModeError(f"{block_key}.{m} changes {fixed}: a mode may change how the approach is asked, not which "
                                      "approach runs")
    return dict(block.get(mode) or {}) if mode != "single" else {}


def proposer_mode_overrides(args: Dict, mode: str) -> Dict:
    """The proposer keys an arm replaces in null / multi mode, from its top-level `proposer_modes` block ({} in single
    mode, or for an arm without the block). Refused: a block for a mode other than null / multi or one the arm does not declare in difference_modes, an empty or non-dict
    entry, and an entry that changes the proposer's method or model."""
    return _mode_overrides(args, mode, PROPOSER_MODES_KEY, FIXED_PROPOSER_KEYS, "proposer")


def ranker_mode_overrides(args: Dict, mode: str) -> Dict:
    """The ranker keys an arm replaces in null / multi mode, from its top-level `ranker_modes` block -- the same rules as
    proposer_modes (only declared modes; never the ranker's method or model). The CLIP-ranker arms' multi mode sets ranker.multi_redundancy here (components/ranker.py)."""
    return _mode_overrides(args, mode, RANKER_MODES_KEY, FIXED_RANKER_KEYS, "ranker")


def proposer_mode(proposer_args: Dict) -> str:
    """The mode a proposer runs in, from what main.propose hands it (proposer_args["downstream"][MODE_KEY]; absent = single)."""
    return (proposer_args.get("downstream") or {}).get(MODE_KEY, "single")


def selection_no_difference(proposer_args: Dict, selection_summary: Optional[Dict], approach: str) -> bool:
    """The null-mode hook of the approaches built on the shared selection layer (HypotheSAEs, ProtoSim). No approach decides
    "no difference" during the run: the selection layer logs its full p-vector and BH / Storey summaries (null_statistics,
    components/null_statistics.py), the approach returns its single-mode list, and tools/null_eval.py applies every rule
    afterwards. So this is always False; in null mode it refuses a selection that logs no null statistics (e.g. a native
    selection path), whose run could not be evaluated."""
    if proposer_mode(proposer_args) != "null":
        return False
    if not selection_summary or "null_statistics" not in selection_summary:
        raise DifferenceModeError(f"{approach}: null mode needs the selection layer's null_statistics (the p-values the "
                                  "post-hoc null evaluation decides on; a `selection:` block); this run's selection reports none")
    return False


def proposer_run_meta(run_meta: Dict, mode: str) -> Dict:
    """The run_meta an approach sees: unchanged in single mode; without PROPOSER_HIDDEN_* in null and multi mode."""
    if mode == "single":
        return run_meta
    out = {k: v for k, v in run_meta.items() if k not in PROPOSER_HIDDEN_META_KEYS}
    out["data"] = {k: v for k, v in (run_meta.get("data") or {}).items() if k not in PROPOSER_HIDDEN_DATA_KEYS}
    out[MODE_KEY] = mode
    return out


def proposer_items(dataset1: List[Dict], dataset2: List[Dict], mode: str) -> Tuple[List[Dict], List[Dict]]:
    """The image items an approach sees: unchanged in single mode; in null and multi mode copies whose group_name is
    NEUTRAL_LABELS (the harness labels items with the ground-truth phrase, "dilution" for dilution images -- equal
    phrases on both sides would mark a null, all-"dilution" groups a dilution null, " + " the number of parts). Same
    order and paths, so per-image scores stay aligned."""
    if mode == "single":
        return dataset1, dataset2
    return ([dict(it, group_name=NEUTRAL_LABELS[0]) for it in dataset1],
            [dict(it, group_name=NEUTRAL_LABELS[1]) for it in dataset2])


def is_null(data: Dict) -> bool:
    """Ground truth of a null-mode run: True for a null-difference config, False for a comparison or ordinary config."""
    return (data or {}).get("null_difference") is True


def gt_parts(data: Dict) -> Optional[List[str]]:
    """The ground-truth differences of a multi-difference config (data.group1_parts, one per sub-target), else None."""
    parts = (data or {}).get("group1_parts")
    if parts is None:
        if "group1_dirs" in (data or {}):
            raise DifferenceModeError("a multi-difference config (data.group1_dirs) without data.group1_parts")
        return None
    if not isinstance(parts, list) or len(parts) < 2 or not all(isinstance(p, str) and p.strip() for p in parts):
        raise DifferenceModeError(f"data.group1_parts must list at least 2 phrases, got {parts!r}")
    if "group1_dirs" in data and len(data["group1_dirs"]) != len(parts):
        raise DifferenceModeError(f"data.group1_parts names {len(parts)} parts, data.group1_dirs {len(data['group1_dirs'])}")
    return parts


def score_of(verdict: int) -> Fraction:
    """A judge verdict as a match: 2 -> 1, 1 -> 1/2, 0 -> 0 (as acc@1 / acc@5 count it)."""
    if verdict not in (0, 1, 2):
        raise ValueError(f"judge verdict must be 0, 1 or 2, got {verdict!r}")
    return Fraction(verdict, 2)


def multi_metrics(S: Sequence[Sequence[Fraction]], R: int) -> Dict[str, float]:
    """The multi-difference metrics for one config. S[i][c] = the match score of the i-th hypothesis
    of the ranked list (at most MULTI_MAX_HYPOTHESES) for ground-truth difference c, in {0, 1/2, 1}; R = number of
    ground-truth differences. With
        CR@k = (1/R) * sum_c max_{i<k} S[i][c]      Concept Recall: a difference counts once, by its best hypothesis
        HP@k = (1/k) * sum_{i<k} max_c S[i][c]      Hypothesis Precision: every hypothesis counts, by its best difference
    returns
        concept_recall        CR@n over the whole list (n = its length)
        r_concept_recall      CR@R: concept recall of the first R hypotheses (concept level, not HP@R);
                              a list shorter than R counts its missing places as 0
        average_precision     sum_{k=1..n} HP@k * (CR@k - CR@(k-1)): AP with concept recall as recall and hypothesis
                              precision as precision. 0 iff no hypothesis scores above 0 for any difference; 1 iff every
                              difference has a full match and every hypothesis up to the one that completes recall is a
                              full match for some difference (sanity checks in tests/test_difference_modes.py)
        hypothesis_precision  HP@n, a diagnostic (0 for an empty list)
    An empty list scores 0 everywhere (it found nothing), not NaN. Exact arithmetic (Fractions), floats on return."""
    if R < 1:
        raise ValueError(f"R must be >= 1, got {R}")
    if len(S) > MULTI_MAX_HYPOTHESES:
        raise ValueError(f"{len(S)} hypotheses: the multi-mode list is capped at {MULTI_MAX_HYPOTHESES}")
    best = [Fraction(0)] * R
    hp_sum, cr_prev, ap = Fraction(0), Fraction(0), Fraction(0)
    cr_at: List[Fraction] = []
    for k, row in enumerate(S, start=1):
        if len(row) != R:
            raise ValueError(f"hypothesis {k} has {len(row)} scores for {R} differences")
        for c, s in enumerate(row):
            if s not in (0, Fraction(1, 2), 1):
                raise ValueError(f"score {s!r} is not 0, 1/2 or 1")
            best[c] = max(best[c], Fraction(s))
        cr = sum(best) / R
        hp_sum += max(Fraction(s) for s in row)
        ap += (hp_sum / k) * (cr - cr_prev)
        cr_prev = cr
        cr_at.append(cr)
    n = len(S)
    return {
        "concept_recall": float(cr_at[-1]) if n else 0.0,
        "r_concept_recall": float(cr_at[min(R, n) - 1]) if n else 0.0,
        "average_precision": float(ap),
        "hypothesis_precision": float(hp_sum / n) if n else 0.0,
    }
