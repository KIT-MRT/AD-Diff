# file modified from original Apache-2.0 licensed code from https://github.com/Understanding-Visual-Datasets/VisDiff
# see LICENSE and NOTICE files in the root directory for details

import logging
from typing import Dict, List, Optional, Tuple, Set
import os
import glob
import importlib
import json
import pathlib
import sys
import time

import click
import pandas as pd
from omegaconf import OmegaConf
from tqdm import tqdm
from numpy import random

import wandb
from components.evaluator import (
    LLMEvaluator, NullEvaluator, ExportEvaluator, EvaluatorEvaluator, EMPTY_CANDIDATE_MARKER,
)
from components.proposer import (
    LLMProposer,
    VLMProposer,
    VLMMultipleImageProposer,
    NullProposer,
    SamplingProposer,
)


# --- optional baselines: unavailable is not the same as broken --------------------------------
# Every baseline proposer below is optional -- its package may simply not be installed in this
# environment, and an environment that never runs it must still run everything else. Two failure
# modes, deliberately treated differently:
#
#   ImportError      the code is ABSENT (optional dep not installed). Normal here; stay silent.
#   anything else    the code is PRESENT and BROKEN (a bad default argument, an unresolvable asset
#                    root, a typo). Abnormal; say so once, loudly, naming the baseline.
#
# Either way the exception is recorded and re-raised WITH ITS ORIGINAL TRACEBACK if a config
# actually asks for one of that baseline's classes (`_resolve_proposer_class`). That is fail-fast
# moved to the point of use, not tolerance -- nothing runs on a degraded path, and the error a user
# sees names the real cause instead of a bare NameError from the eval() dispatch. Catching only
# ImportError would let one broken optional baseline (e.g. one raising at import time) break
# `import main` for every other method.
_UNAVAILABLE_PROPOSERS: dict = {}


def _record_unavailable(exc: BaseException, *names: str) -> None:
    for n in names:
        _UNAVAILABLE_PROPOSERS[n] = exc
    if not isinstance(exc, ImportError):
        print(f"WARNING: {'/'.join(names)} could not be registered: {type(exc).__name__}: {exc}\n"
              f"         This is a BROKEN module, not a missing optional dependency. Every other "
              f"method still runs; any config naming one of these classes will fail with this "
              f"error.", file=sys.stderr)


def check_truncated_list_keep_first(proposer_args: Dict, proposer_cls) -> None:
    """Only VLMMultipleImageProposer implements `truncated_list_keep_first`. On any other
    proposer the key would be read by nobody, and a copied config would believe it had a truncation
    policy it does not have -- so refuse it there rather than ignore it."""
    if (proposer_args.get("truncated_list_keep_first") is not None
            and not issubclass(proposer_cls, VLMMultipleImageProposer)):
        raise ValueError(
            f"proposer.truncated_list_keep_first is implemented by VLMMultipleImageProposer only; "
            f"proposer.method={proposer_args.get('method')!r} would ignore it. Remove the key.")


def check_presence_penalty(proposer_args: Dict, proposer_cls) -> None:
    """`proposer.presence_penalty` is read by the hypothesis call of VLMMultipleImageProposer and LLMProposer only. A
    proposer whose get_hypotheses is not one of those two would ignore it while the config claims a penalty, so refuse it."""
    if proposer_args.get("presence_penalty") is None:
        return
    if getattr(proposer_cls, "get_hypotheses", None) not in (VLMMultipleImageProposer.get_hypotheses, LLMProposer.get_hypotheses):
        raise ValueError(
            f"proposer.presence_penalty is implemented by the hypothesis calls of VLMMultipleImageProposer and LLMProposer only; "
            f"proposer.method={proposer_args.get('method')!r} would ignore it. Remove the key.")


def _resolve_class(name: str):
    """A component class by name: a name from this module's namespace (every `method:` value in configs/arms) or a
    dotted `package.module.Class` path (the sweep driver's CPU test fakes, tests/sweepfakes.py). No other lookup."""
    if "." in name:
        module, _, cls = name.rpartition(".")
        return getattr(importlib.import_module(module), cls)
    return eval(name)


def _resolve_proposer_class(name: str):
    """The proposer class `name` refers to, or a loud error explaining why it is not there."""
    try:
        return _resolve_class(name)
    except NameError:
        exc = _UNAVAILABLE_PROPOSERS.get(name)
        if exc is None:
            raise
        raise RuntimeError(
            f"proposer.method={name!r} is registered in main.py but its module failed to import: "
            f"{type(exc).__name__}: {exc}") from exc


def resolve_components(args: Dict):
    """(proposer class, ranker class, evaluator class) named by a run's args, None for a block or method that is not
    set -- or the error the run itself would raise: a RuntimeError naming the import failure of a registered but broken
    module, a NameError for an unknown name. No model is loaded and no server is called: every baseline's module was
    imported, or recorded as unavailable, at `import main`. For pre-flight checks, so that a missing module (e.g. an
    uninitialised submodule) fails before any GPU starts. A dependency an adapter imports lazily (inside propose or a
    model loader) is not seen here."""
    def method(block):
        return ((args.get(block) or {}).get("method")) or None
    p, r, e = method("proposer"), method("ranker"), method("evaluator")
    return (_resolve_proposer_class(p) if p else None, _resolve_class(r) if r else None, _resolve_class(e) if e else None)


try:
    from components.proposer import VLMQwenFeatureEmbedsProposer   # the feature-based proposer (sampled rounds)
except Exception as exc:
    _record_unavailable(exc, "VLMQwenFeatureEmbedsProposer")

try:
    from components.proposer import VLMQwenFeatureFullSetProposer   # the same feature arithmetic over every image of both sets
except Exception as exc:
    _record_unavailable(exc, "VLMQwenFeatureFullSetProposer")

try:
    # Lives inside the installed hypothesaes package itself (external/HypotheSAEs/hypothesaes/
    # adiff_proposer.py), not at the submodule root -- pyproject.toml's packages=["hypothesaes"]
    # means the editable install only exposes that package, so this import must resolve through it
    # rather than through sys.path[0]/repo-root-relative namespace resolution, which would only
    # work when the entry point happens to be invoked from the repo root (main.py directly), and
    # silently not when imported from elsewhere (e.g. a sweep script).
    from hypothesaes.adiff_proposer import HypotheSAEsProposer
except Exception as exc:
    _record_unavailable(exc, "HypotheSAEsProposer")

try:
    # external/ProtoSim/addiff_proposer.py, imported as a namespace package rather than through an
    # editable install: unlike HypotheSAEs, ProtoSim has no setup.py/pyproject.toml (it's a flat
    # research repo), so it can't be pip-installed. This resolves as long as the repo root is on
    # sys.path (`python main.py` from the repo root, or an entry point that puts the repo root on
    # sys.path before importing main, as sweeps/ and tools/ do).
    from external.ProtoSim.addiff_proposer import ProtoSimProposer
except Exception as exc:
    _record_unavailable(exc, "ProtoSimProposer")

from components import patch_views as PV
from components import difference_modes as DM
from components import index_sets as IS
from serve import dir_listing
from components.ranker import CLIPRanker, LLMRanker, VLMRanker, NullRanker
from components.ranker import MULTI_REDUNDANCY_KEY, NULL_FDR_Q_KEY
from components import null_statistics as NS

class TooFewImagesError(Exception):
    pass

class MissingImagesError(Exception):
    pass


class NullDifferenceRunError(Exception):
    """A null-difference config (data.null_difference: true) run outside null mode, or a dilution null run that the
    sweep did not pair with its base run."""


# The no-difference sub-splits of AD-Diff Bench: data.null_construction.
NULL_CONSTRUCTIONS = ("split_target", "dilution_replay")


def null_construction(data_args: Dict) -> Optional[str]:
    """data.null_construction of a no-difference config, after checking the fields it needs; None for every other
    config. Fail fast on any combination the benchmark does not define:
      split_target     null (data.null_difference: true) or its comparison (false): c = 1, no dilution set, purity 1;
                       jsons (single: data.num_images_drawn; multi: data.num_images_per_subset) or csv (the web split)
      dilution_replay  data.null_difference: true, the key data.dilution_null.base_config, c = data.min_concentration < 1,
                       purity 1, jsons
    """
    nc = data_args.get("null_construction")
    nd = data_args.get("null_difference")
    if nc is None:
        if nd or "dilution_null" in data_args:
            raise ValueError("data.null_difference / data.dilution_null need data.null_construction "
                             f"({' or '.join(NULL_CONSTRUCTIONS)})")
        return None
    if nc not in NULL_CONSTRUCTIONS:
        raise ValueError(f"data.null_construction={nc!r}: one of {NULL_CONSTRUCTIONS}")
    if not isinstance(nd, bool):
        raise ValueError(f"data.null_construction={nc!r} needs data.null_difference true or false, got {nd!r}")
    if float(data_args.get("purity", 1.0)) != 1.0:
        raise ValueError(f"data.null_construction={nc!r} is defined for purity 1 only (got {data_args.get('purity')}): "
                         "a swap between two samples of one set, or of a base run's groups, measures nothing")
    mode = str(data_args.get("mode", "")).lower()
    c = float(data_args.get("concentration", 1.0))
    if nc == "split_target":
        if c != 1.0 or data_args.get("dilution_dataset"):
            raise ValueError(f"data.null_construction=split_target has no dilution: concentration {c}, dilution_dataset "
                             f"{data_args.get('dilution_dataset')!r}")
        if "json" in mode:
            key = "num_images_per_subset" if "group1_dirs" in data_args else "num_images_drawn"
            n = data_args.get(key)
            if not isinstance(n, int) or isinstance(n, bool) or n < 2:
                raise ValueError(f"data.null_construction=split_target needs data.{key} (the target draw that is split), got {n!r}")
        elif "csv" not in mode:
            raise ValueError(f"data.null_construction=split_target is defined for jsons and csv mode, not {data_args.get('mode')!r}")
        if nd and data_args.get("group1") != data_args.get("group2"):
            raise ValueError(f"a null-difference config names its one target on both sides: data.group1 "
                             f"{data_args.get('group1')!r} != data.group2 {data_args.get('group2')!r}")
    else:
        if nd is not True:
            raise ValueError("data.null_construction=dilution_replay is a null difference: data.null_difference must be true")
        dn = data_args.get("dilution_null") or {}
        key = dn.get("base_config")
        if not isinstance(key, str) or not key.endswith(".yaml"):
            raise ValueError(f"data.null_construction=dilution_replay needs the key data.dilution_null.base_config, got {key!r}")
        unknown = set(dn) - {"base_config", "reuse_reference_draw"}
        if unknown or not isinstance(dn.get("reuse_reference_draw", False), bool):
            raise ValueError(f"data.dilution_null: keys base_config and the bool reuse_reference_draw only, got {dn!r}")
        if "json" not in mode:
            raise ValueError(f"data.null_construction=dilution_replay is defined for jsons mode, not {data_args.get('mode')!r}")
        cmin = data_args.get("min_concentration")
        if not (c < 1.0 and cmin is not None and c == float(cmin)):
            raise ValueError(f"data.null_construction=dilution_replay replays its base config at the base's concentration: "
                             f"concentration {c}, data.min_concentration {cmin!r}")
    return nc


def check_null_difference_run(args: Dict) -> None:
    """Run-level guards for the no-difference sub-splits (prepare_run; data tools that call load_data directly skip
    them on purpose).
    - A null-difference config runs only in null mode (difference_mode: null; components/difference_modes.py), which
      needs an arm that lists "null" in its difference_modes: an approach that can answer "no difference" with an empty
      list, scored without the judge. Without this guard every proposer and judge would treat "Trailer vs. Trailer" as
      an ordinary pair and score it, silently.
    - A dilution null pairs with its base run only when the sweep resolved its seed (sweeps/sweep_enum.py): the
      flattened config's `rng_base` = {bench_root, base_config, index}, with base_config = the config's
      data.dilution_null.base_config and index = its comparison_count_for_rng. A standalone run would pair with nothing."""
    d = args.get("data") or {}
    nc = null_construction(d)
    if nc is None:
        return
    if d.get("null_difference") and args.get(DM.MODE_KEY) != "null":
        raise NullDifferenceRunError(
            "this is a null-difference config (data.null_difference: true): it runs only in null mode (difference_mode: null, "
            "under an arm whose difference_modes include 'null'), where an empty hypothesis list is the no-difference answer; "
            "otherwise every hypothesis would be scored against a difference that does not exist "
            f"(difference_mode here: {args.get(DM.MODE_KEY)!r}; components/difference_modes.py)")
    if nc == "dilution_replay":
        rb = args.get("rng_base") or {}
        key = d["dilution_null"]["base_config"]
        if rb.get("base_config") != key or not isinstance(rb.get("index"), int) or rb.get("index") != args.get("comparison_count_for_rng"):
            raise NullDifferenceRunError(
                f"dilution null config (base {key}) without its base run's seed: the sweep must resolve it from the base "
                f"sweep's bench_root (rng_base = {rb!r}, comparison_count_for_rng = {args.get('comparison_count_for_rng')!r}; "
                "the sweep driver resolves it, docs/sweep_driver.md)")


repo_root = os.path.dirname(os.path.realpath(__file__))
with open(os.path.join(repo_root, "data_dir.json"), "r") as f:
    json_data = json.load(f)
data_dir = json_data["ad_data_dir"]
config_dir = json_data["config_dir"]
if not data_dir:
    data_dir = os.path.join(repo_root, "data", "ad-datasets")
else:
    data_dir = os.path.expanduser(data_dir)
if not config_dir:
    config_dir = os.path.join(repo_root, "configs")
else:
    config_dir = os.path.expanduser(config_dir)

def abs_path(p, type="data"):
    if type == "config":
        base_dir = config_dir
    elif type == "data":
        base_dir = data_dir
    else:
        raise ValueError(f"Unknown type {type} for abs_path")
    if os.path.isabs(p):
        return p
    return os.path.abspath(os.path.join(base_dir, p))

DEFAULT_BASE_CONFIG = "configs/base.yaml"


def load_config(config: str, base_config: str = DEFAULT_BASE_CONFIG) -> Dict:
    # base_config REPLACES configs/base.yaml rather than overlaying on top of it, which is what makes
    # per-method "arm" files safe: the proposer blocks of two different methods share almost no keys,
    # so merging one on top of the other would leave the previous method's stray keys in the config
    # (harmless for the proposer class, which reads only what it asks for, but silently wrong in the
    # wandb-logged config and in anything that inspects it). One file, one complete algorithm spec.
    if not os.path.exists(base_config):
        raise FileNotFoundError(
            f"base config not found: {base_config} (cwd {os.getcwd()}). Pass --base-config with a "
            f"path relative to the repo root, or omit it to use {DEFAULT_BASE_CONFIG}."
        )
    base_cfg = OmegaConf.load(base_config)
    user_cfg = OmegaConf.load(config)
    # Track whether context_mode was set explicitly in *this* config file, as opposed to merely
    # inherited from configs/base.yaml's default, so resolve_context_mode() below can tell the two
    # apart (a config-specific value should be cross-checked against the config path; the global
    # default should only be used as a last resort when the path is not informative).
    context_mode_explicit_in_yaml = "context_mode" in OmegaConf.to_container(user_cfg)
    final_cfg = OmegaConf.merge(base_cfg, user_cfg)
    args = OmegaConf.to_container(final_cfg)
    args["config"] = config
    # Logged to wandb so every run records which algorithm/arm config produced it -- with several
    # arms sweeping the same benchmark configs concurrently, the per-run config is otherwise the
    # only thing distinguishing them, and it is not obvious from the run name.
    args["base_config"] = base_config
    args["_context_mode_explicit_in_yaml"] = context_mode_explicit_in_yaml
    return args


def init_wandb(args: Dict, cfg_path: str) -> None:
    sweep_name = args.get("sweep_name", None)
    sweep_name = None if sweep_name is None else sweep_name[:128]  # wandb group name max length is 128 chars
    # `or "None"` rather than a .get() default: the CLIP-filtered configs set
    # `dilution_dataset: null` EXPLICITLY, so the key exists and .get's default never fires.
    dilution_dataset = args["data"].get("dilution_dataset") or "None"
    dilution_dataset = os.path.splitext(os.path.basename(dilution_dataset))[0].replace("_train","").replace("_val","").replace("_test","").replace("_patches","")
    category = args["data"].get("category")
    if category is None:
        # Benchmark configs don't set data.category themselves; sweeps/sweep_ad_datasets.py derives
        # it from the two directory levels above the config when generating per-run configs. Fall
        # back to the same derivation here so direct `main.py --config ...` runs on the original,
        # non-sweep-generated benchmark configs don't require this to be set manually.
        try:
            category = f"{pathlib.Path(cfg_path).parents[1].stem} - {pathlib.Path(cfg_path).parents[0].stem}"
        except IndexError:
            category = f'{args["data"]["group1"]} - {args["data"]["group2"]}'
    os.environ['WANDB_INIT_TIMEOUT'] = '36000'  # 10 hours
    wandb.init(
        project=args["project"],
        name=f'{args["data"].get("difference", args["data"]["group1"].replace(" ", "_")+"-"+args["data"]["group2"].replace(" ", "_"))} (p{args["data"].get("purity", 1)}/c{args["data"].get("concentration", 1)}+{dilution_dataset})',
        group=sweep_name,
        job_type=f'{category}'[:64], # wandb job_type max length is 64 chars
        notes=f'{args["data"]["group1"]} - {args["data"]["group2"]} (p{args["data"].get("purity", 1)}/c{args["data"].get("concentration", 1)}) of {sweep_name if sweep_name is not None else "single run"}',
        config=args,
        settings=wandb.Settings(init_timeout=36000,
                                login_timeout=36000,
                                summary_timeout=36000),
    )


# The original three (v0.1) plus the registers of the v0.8.1 patch variants (components/patch_views.py): centered_red_bbox
# and clipped complete the
# 2x2 of enlarged crops, the bbox_coords_* ones give the proposer the object's box as coordinates (views only).
CONTEXT_MODES = PV.CONTEXT_MODES

def infer_context_mode_from_path(path: str) -> str | None:
    """Infer context_mode from a benchmark config (or data) path, based on the AD-Diff Bench
    directory naming convention (see data/extract_image_patches.py and the splits under
    configs/metadata_filtered and configs/clip_filtered):
      - .../patches_no_padding/...             -> no_context (raw bounding-box crop, un-enlarged)
      - .../patches_with_padding/...bbox.../... -> red_bbox   (enlarged crop, bounding box drawn)
      - .../patches_with_padding/... (no bbox) -> centered   (enlarged crop, object centered, no annotation)
    Returns None if the path does not follow this convention (e.g. web-scraped split, custom
    datasets), in which case context_mode must come from the config or --context-mode instead.
    """
    if not path:
        return None
    # Resolve the path FIRST. This is a substring test, and AD-Diff Bench's own compatibility symlinks
    # (splits_with_ground_truth/concentration_0_125 -> patches_no_padding/concentration_0_125) hide the
    # convention token from the path AS TYPED. Inferring None there would silently fall back to the arm's
    # default context_mode, and prepare_run would set context_mode_is_benchmark_patch False, serving the
    # web split's "full_image" prompt register to a run over object-centred crops. os.path.realpath only
    # ever reveals the convention token, never invents one.
    path = os.path.realpath(path) if os.path.exists(path) else path
    if "patches_with_padding" in path:
        # v0.8.1 has two variant directories that the rule below would misread; they are matched EXACTLY (the whole
        # directory name right below patches_with_padding/), so no v0.1 path changes its result -- the old rule
        # still decides every other name, including the '..._thickness2_backup' and CLIP-filtered ones.
        after = path.split("patches_with_padding" + os.sep, 1)[1].split(os.sep, 1)[0] if ("patches_with_padding" + os.sep) in path else ""
        if after == "pad0-5_color0-0-0_bbox255-0-0_thickness5":
            return "centered_red_bbox"     # enlarged, centred with black fill, red box painted
        if after == "pad0-5_clip":
            return "clipped"               # enlarged, clipped at the frame border, no box
        return "red_bbox" if "bbox" in path else "centered"
    if "patches_no_padding" in path:
        return "no_context"
    return None


def resolve_context_mode(cli_context_mode: str | None, context_mode_explicit_in_yaml: bool, default_context_mode: str, cfg_path: str) -> str:
    """Resolve the effective context_mode for a run.

    context_mode controls how the image patches are described to the proposer VLM in the prompt
    (whether/how patches were enlarged around the bounding box, and whether the bounding box was
    painted into the patch). This must match how the patches were *actually* prepared on disk,
    which for the benchmark's own configs is encoded in the config's path (see
    infer_context_mode_from_path). Cross-checking against the path rules out the user error of a
    context_mode that silently disagrees with the actual data.

    Priority: --context-mode CLI flag > context_mode set explicitly in the config file > inferred
    from cfg_path > context_mode default from configs/base.yaml (only used when the path does not
    follow the benchmark's naming convention, e.g. custom datasets).
    """
    inferred = infer_context_mode_from_path(cfg_path)
    explicit = cli_context_mode if cli_context_mode is not None else (default_context_mode if context_mode_explicit_in_yaml else None)

    if explicit is not None:
        if explicit not in CONTEXT_MODES:
            raise ValueError(f"Invalid context_mode: {explicit}, must be one of {CONTEXT_MODES}")
        if inferred is not None and inferred != explicit:
            raise ValueError(
                f"context_mode is set to '{explicit}' but the config path '{cfg_path}' encodes '{inferred}' "
                "based on the AD-Diff Bench directory naming convention (patches_no_padding -> no_context, "
                "patches_with_padding/*bbox* -> red_bbox, patches_with_padding/* -> centered; since v0.8.1: "
                "patches_with_padding/pad0-5_color0-0-0_bbox255-0-0_thickness5 -> centered_red_bbox, "
                "patches_with_padding/pad0-5_clip -> clipped). context_mode "
                "controls how the image patches are described to the proposer VLM in the prompt, and must "
                "match how the patches were actually prepared on disk. Fix context_mode (or --context-mode) "
                "to match, or double-check that --config/cfg_path points at the data you intend."
            )
        return explicit
    if inferred is not None:
        return inferred
    return default_context_mode


BENCHMARK_STAMP_REL = os.path.join("metadata_filtered", "splits_with_ground_truth", "BENCHMARK.json")


def stamped_benchmark_root(data_root: str) -> str | None:
    """The config_root the data root's stamp was generated against, or None.

    check_benchmark_version compares only the version STRING, so two DIFFERENT trees both stamped
    with the same version are indistinguishable to it -- and for CLIP-filtered configs, which declare
    no benchmark_version, it cannot fire at all. The stamp's `config_root`, the absolute config tree
    it was generated with, is comparable against the config actually being run, also for
    CLIP-filtered configs. (The stamp's spec_sha256 is not: the configs carry no such hash.)
    """
    try:
        with open(os.path.join(data_root, BENCHMARK_STAMP_REL)) as f:
            r = json.load(f).get("config_root")
        return None if not r else os.path.realpath(str(r))
    except (FileNotFoundError, NotADirectoryError, PermissionError, json.JSONDecodeError):
        return None


def check_benchmark_tree_pairing(args: Dict, data_root: str, cfg_path: str) -> None:
    """Refuse a config from one AD-Diff Bench tree run against another AD-Diff Bench tree's data root.

    Scoped like check_benchmark_version: it keys on the CONFIG'S OWN data paths (metadata_filtered/ or
    clip_filtered/), so it stays silent on datasets the stamp does not describe (the web split, custom
    datasets with configs outside the stamped tree).
    """
    d = args.get("data") or {}
    describes = any(
        isinstance(d.get(k), str) and d[k].startswith(("metadata_filtered/", "clip_filtered/"))
        for k in ("group1_dir", "group2_dir", "dilution_dataset"))
    if not describes:
        return          # a dataset this stamp says nothing about (e.g. the web split)
    want = stamped_benchmark_root(data_root)
    if not want or not cfg_path:
        return          # unstamped data root (v0.1), or no config path to check -- nothing to compare
    got = os.path.realpath(cfg_path)
    if got == want or got.startswith(want + os.sep):
        return
    raise ValueError(
        f"benchmark tree mismatch: this config is not part of the tree its data root was generated "
        f"with.\n  config    : {got}\n  data root : {data_root}\n"
        f"  the data root's stamp was generated against config_root: {want}\n"
        f"Two trees can carry the SAME benchmark_version, and CLIP-filtered configs declare no "
        f"version at all, so neither the version check nor reads_annotation can see this. Point "
        f"--bench-root / --config at {want} (data_dir.json's config_dir already resolves there).\n"
        f"If the benchmark tree has moved, that stamped config_root is stale rather than wrong: "
        f"regenerate the stamp or repoint data_dir.json."
    )


def stamped_benchmark_version(data_root: str) -> str | None:
    """The benchmark_version in a data root's BENCHMARK.json stamp (written by the benchmark construction), or None.

    None means an unstamped tree: AD-Diff Bench v0.1 carries no stamp.
    """
    try:
        with open(os.path.join(data_root, BENCHMARK_STAMP_REL)) as f:
            v = json.load(f).get("benchmark_version")
        return None if v is None else str(v).strip()
    except (FileNotFoundError, NotADirectoryError, PermissionError, json.JSONDecodeError):
        return None


def check_benchmark_version(args: Dict, data_root: str, cfg_path: str) -> None:
    """ABORT when a config's benchmark_version does not match the data root it will actually read.

    This is a fail-fast guard in the sense of the repo's error-handling policy, and it is deliberately
    an abort rather than a warning: a v0.8.1 config on a v0.1 data root does not produce a slightly
    worse number, it produces a number whose nominal CONCENTRATION means something else. The v0.1
    target manifests are capped samples of their predicate, leaving the uncapped remainder of the
    concept in the reference and dilution pools, so a run at nominal c compares "concept at ~c + r"
    against "concept at ~r".
    Reporting that as a c = 0.001 result is worse than not running it, and a warning in a long sweep
    log is not a control.

    BOTH directions are enforced, because the sweeps do not resolve --bench-root through config_dir
    (sweeps/sweep_ad_datasets.py globs it as a plain path, and abs_path(type="config") is unused), so
    switching ad_data_dir alone leaves a stale --bench-root pointing at the OLD config tree while the
    data root is new. That combination -- v0.1 configs on a newer data root -- is the "accidentally
    used the old benchmark" case, and it is the one worth aborting hardest on.

    The reverse check is scoped to configs that actually read the annotation-filtered tree, so the
    web split (csv mode, no group dirs) and the CLIP-filtered tree are unaffected.
    """
    declared = args.get("benchmark_version")
    stamped = stamped_benchmark_version(data_root)
    print(f"[benchmark] config declares {declared if declared is not None else '<none (v0.1)>'} | "
          f"data root {data_root} stamped {stamped if stamped is not None else '<none (v0.1)>'}")
    if declared is None:
        d = args.get("data") or {}
        reads_annotation = any(
            isinstance(d.get(k), str) and d[k].startswith("metadata_filtered/")
            for k in ("group1_dir", "group2_dir", "dilution_dataset"))
        if reads_annotation and stamped is not None:
            raise ValueError(
                f"benchmark_version mismatch: config '{cfg_path}' declares NO benchmark_version -- it "
                f"is a v0.1 annotation-filtered config -- but the data root it will "
                f"read is stamped {stamped!r}.\n  data root: {data_root}\n"
                f"This is the stale --bench-root case: ad_data_dir was switched to v{stamped} while "
                f"the config tree was not. Point --bench-root at the v{stamped} config tree. The old "
                f"benchmark is deprecated; running it by accident is the failure this abort exists to "
                f"prevent."
            )
        return
    declared = str(declared).strip()
    if stamped is None:
        raise ValueError(
            f"benchmark_version mismatch: config '{cfg_path}' declares benchmark_version "
            f"{declared!r}, but the data root it will read has no version stamp:\n"
            f"  data root: {data_root}\n"
            f"  expected : {os.path.join(data_root, BENCHMARK_STAMP_REL)}\n"
            f"That is a v{declared} config tree pointed at a v0.1 data root, whose "
            f"reference and dilution pools still contain the target concept -- so this run's nominal "
            f"concentration would not mean what it says. Point ad_data_dir in data_dir.json at a "
            f"v{declared} data root, or run the v0.1 configs deliberately."
        )
    if stamped != declared:
        raise ValueError(
            f"benchmark_version mismatch: config '{cfg_path}' declares {declared!r} but the data root "
            f"is stamped {stamped!r}.\n  data root: {data_root}\n"
            f"Config tree and data tree must be the same benchmark version."
        )


def _load_data_csv(data_args: Dict) -> Tuple[List[Dict], List[Dict], List[str]]:
    if data_args.get("concentration", 1) != 1:
        raise ValueError("concentration parameter is not supported for csv mode")
    if data_args.get("balance_strata", False):
        raise ValueError("data.balance_strata needs manifests with strata (json mode); not supported for csv mode")
    df = pd.read_csv(f"{data_args['root']}/{data_args['name']}.csv")

    if data_args["subset"]:
        old_len = len(df)
        df = df[df["subset"] == data_args["subset"]]
        print(
            f"Taking {data_args['subset']} subset (dataset size reduced from {old_len} to {len(df)})"
        )

    # A side is (difference, group_name), not group_name alone: in the web-scraped split's AD-Diff_Bench.csv ten group names are
    # reused across 2-4 pairs ("Bus", "Sedan car", "SUV", "Traffic light", ...), so a name-only filter would
    # UNION every occurrence and load an oversized side for 26 of the 180 web-scraped pairs. `difference` is a
    # column of the CSV and is written into every generated config (sweeps/sweep_pairedimagesets.py).
    # tests/test_load_data_csv.py asserts the key's uniqueness over the whole CSV.
    #
    # Gated on the CSV's SCHEMA, not on the config: a CSV without a `difference` column is one comparison
    # per file, where group_name alone is unique.
    if "difference" in df.columns:
        if "difference" not in data_args:
            raise ValueError(
                f"data.difference is required for {data_args['name']}.csv, which has a "
                "'difference' column: group_name alone does not identify a side there, because "
                "ten group names are reused across 2-4 pairs. Selecting on the name alone loads "
                "an oversized side for 26 of the 180 pairs. sweeps/sweep_pairedimagesets.py "
                "writes data.difference into every config it generates; regenerate a config "
                "without it. This raises rather than falling back to a name-only selection."
            )
        same_pair = df["difference"] == data_args["difference"]
        dataset1 = df[same_pair & (df["group_name"] == data_args["group1"])].to_dict("records")
        dataset2 = df[same_pair & (df["group_name"] == data_args["group2"])].to_dict("records")
    else:
        # A CSV with no "difference" column has no pair axis: the whole file is one comparison,
        # group_name is already unique within it, and there is no second key to select on. This is
        # a different schema, not a tolerated bad state.
        dataset1 = df[df["group_name"] == data_args["group1"]].to_dict("records")
        dataset2 = df[df["group_name"] == data_args["group2"]].to_dict("records")

    for key, side in (("group1", dataset1), ("group2", dataset2)):
        if not side:
            raise ValueError(
                f"no rows in {data_args['name']}.csv for data.{key}="
                f"{data_args[key]!r}"
                + (f" with data.difference={data_args['difference']!r}"
                   if "difference" in df.columns else "")
                + ". The config names a side this CSV does not contain."
            )

    group_names = [data_args["group1"], data_args["group2"]]
    return dataset1, dataset2, group_names, [], []

def _load_data_dirs(data_args: Dict) -> Tuple[List[Dict], List[Dict], List[str]]:
    if data_args.get("concentration", 1) != 1:
        raise ValueError("concentration parameter is not supported for dir mode")
    if data_args.get("balance_strata", False):
        raise ValueError("data.balance_strata needs manifests with strata (json mode); not supported for dir mode")
    dir1 = abs_path(data_args["group1_dir"])
    dir2 = abs_path(data_args["group2_dir"])
    dataset_group_num_images_to_sample = data_args["num_images_per_group"]
    if not os.path.exists(dir1) or not os.path.exists(dir2):
        raise ValueError(f"One of the specified directories does not exist: {dir1}, {dir2}, resolving to absolute paths: {os.path.abspath(dir1)}, {os.path.abspath(dir2)}")

    image_paths1 = glob.glob(os.path.join(dir1, "*.jpg"))
    image_paths2 = glob.glob(os.path.join(dir2, "*.jpg"))
    if len(image_paths1) < dataset_group_num_images_to_sample or len(image_paths2) < dataset_group_num_images_to_sample:
        raise TooFewImagesError(f"Not enough images in one of the directories to sample {dataset_group_num_images_to_sample} images. Dir1 has {len(image_paths1)} images, Dir2 has {len(image_paths2)} images.")
    group_names = [data_args["group1"], data_args["group2"]]
    dataset1 = [{"path": path, "group_name": data_args["group1"]} for path in random.choice(image_paths1, size=dataset_group_num_images_to_sample, replace=False)]
    dataset2 = [{"path": path, "group_name": data_args["group2"]} for path in random.choice(image_paths2, size=dataset_group_num_images_to_sample, replace=False)]
    return dataset1, dataset2, group_names, [], []

def _sample(rng: random.Generator, image_paths: List[str] | Set[str], num_samples: int) -> List[str]:
    if len(image_paths) < num_samples:
        raise TooFewImagesError(f"Not enough images to sample {num_samples} images. Only {len(image_paths)} images available. First few images: {sorted(image_paths)[:5]}")
    # sorted(), not list(): image_paths is frequently a set here (built by set comprehension over
    # the patch manifest, then reduced by remove_overlaps_*/dilution set differences upstream), and
    # Python randomizes string hashing per process, so list(some_set_of_str) iterates in a different
    # order every run. rng.choice() then indexes deterministically into a nondeterministically
    # ordered sequence -- root_seed looked correct (the derived RNG state matches run to run) while
    # silently selecting different images every time. sorted() is a canonical, process-independent
    # order; this is more robust than setting PYTHONHASHSEED, which depends on how the process
    # launched and wouldn't help anyone invoking main.py normally.
    return rng.choice(sorted(image_paths), size=num_samples, replace=False).tolist()

def _balanced_allocation(cap: Dict[str, int], weight: Dict[str, int], n: int) -> Dict[str, int]:
    """How many images per stratum each side gets when both sides must have the SAME stratum mix (data.balance_strata).

    Proportional to `weight` (the stratum's pooled size, |A_s| + |B_s|), never more than `cap` (min(|A_s|, |B_s|)):
    largest-remainder (Hamilton) rounding of the shares -- floors first, then one image each to the largest remainders
    (ties: larger stratum, then name) -- and what a full stratum cannot take is shared out again among the others the
    same way. No RNG -- the allocation is a pure function of the two manifests, so it is identical for every seed.
    Raises TooFewImagesError when the strata together cannot supply n."""
    alloc = {s: 0 for s in cap}
    remaining = n
    active = sorted(s for s in cap if cap[s] > 0)
    while remaining > 0 and active:
        total = sum(weight[s] for s in active)
        quota = {s: remaining * weight[s] / total for s in active}
        give = {s: min(int(quota[s]), cap[s] - alloc[s]) for s in active}
        left = remaining - sum(give.values())
        for s in sorted(active, key=lambda s: (-(quota[s] - int(quota[s])), -weight[s], s)):
            if left == 0:
                break
            if alloc[s] + give[s] < cap[s]:
                give[s] += 1
                left -= 1
        for s, g in give.items():
            alloc[s] += g
            remaining -= g
        active = [s for s in active if alloc[s] < cap[s]]
    if remaining > 0:
        raise TooFewImagesError(f"data.balance_strata: the strata present on both sides can supply only "
                                f"{n - remaining} of {n} images per side (per-stratum capacity {dict(sorted(cap.items()))})")
    return alloc


def _sample_balanced(rng: random.Generator, paths1: Set[str], paths2: Set[str], stratum1: Dict[str, str],
                     stratum2: Dict[str, str], num_samples: int) -> Tuple[List[str], List[str]]:
    """Opt-in (data.balance_strata): draw num_samples from each side with the SAME number of images per stratum.

    For pairs whose sides are one node split by a per-frame value (weather, road condition, road type, light): the
    node mixes classes, and that mix itself shifts with the value (fewer cyclists in the rain), which would be a true but
    unintended difference. A stratum is the manifest entry's `stratum` (the generator writes leaf node + occupancy).
    Strata present on only one side are never drawn (logged). Per stratum the draw is _sample()'s, A's strata first,
    then B's, both in sorted stratum order -- deterministic for a seed."""
    common, by1, by2, alloc = _balanced_plan(paths1, paths2, stratum1, stratum2, num_samples)
    sampled1 = [p for s in common if alloc[s] for p in _sample(rng, by1[s], alloc[s])]
    sampled2 = [p for s in common if alloc[s] for p in _sample(rng, by2[s], alloc[s])]
    logging.info(f"data.balance_strata: {num_samples} per side over {sum(1 for s in common if alloc[s])} strata "
                 f"({', '.join(f'{s} {alloc[s]}' for s in common if alloc[s])})")
    return sampled1, sampled2


def _balanced_plan(paths1: Set[str], paths2: Set[str], stratum1: Dict[str, str], stratum2: Dict[str, str],
                   num_samples: int) -> Tuple[List[str], Dict[str, Set[str]], Dict[str, Set[str]], Dict[str, int]]:
    """_sample_balanced's strata and per-stratum allocation, no RNG: (common strata in sorted order, A's and B's paths
    per stratum, images per stratum and side). Shared with the split_target draw (no-difference sub-splits) of a balanced config."""
    by1: Dict[str, Set[str]] = {}
    by2: Dict[str, Set[str]] = {}
    for p in paths1:
        by1.setdefault(stratum1[p], set()).add(p)
    for p in paths2:
        by2.setdefault(stratum2[p], set()).add(p)
    common = sorted(set(by1) & set(by2))
    only = sorted(set(by1) ^ set(by2))
    if only:
        logging.info(f"data.balance_strata: {len(only)} strata on one side only, never drawn: "
                     f"{sum(len(by1.get(s, ())) + len(by2.get(s, ())) for s in only)} images ({only[:10]})")
    cap = {s: min(len(by1[s]), len(by2[s])) for s in common}
    weight = {s: len(by1[s]) + len(by2[s]) for s in common}
    return common, by1, by2, _balanced_allocation(cap, weight, num_samples)


def _strata(dataset: Dict, label: str) -> Dict[str, str]:
    """patchpath -> stratum of a manifest; every entry must have one (data.balance_strata fails fast otherwise)."""
    missing = [item["patchpath"] for item in dataset["patches"] if not item.get("stratum")]
    if missing:
        raise ValueError(f"data.balance_strata is set, but {len(missing)} entries of {label}'s manifest have no "
                         f"'stratum' (e.g. {missing[:3]}) -- only manifests written for stratum-balanced pairs have it")
    return {item["patchpath"]: item["stratum"] for item in dataset["patches"]}


def _sample_list(rng: random.Generator, seq: List[Dict], num_samples: int) -> List[Dict]:
    if len(seq) < num_samples:
        raise TooFewImagesError(f"Not enough items to sample {num_samples}. Only {len(seq)} available.")
    idx = rng.choice(len(seq), size=num_samples, replace=False).tolist()
    return [seq[i] for i in idx]

_DIR_LISTING_CACHE: Dict[str, Optional[Tuple[Set[str], Set[str]]]] = {}


def _existing_paths(paths: Set[str]) -> Set[str]:
    """The subset of `paths` that exists on disk, by DIRECTORY LISTING rather than per-path stat.

    Same answer as `{p for p in paths if os.path.exists(abs_path(p))}`, at a fraction of the metadata
    cost on a shared parallel filesystem: every patch of a set lives in a single directory, and one
    os.listdir of a 136,850-patch directory took 0.35 s against ~212 s for 136,850 cold stats.

    The win is per directory, not per path: a listing reads the whole directory whether 62 names or
    136,850 are wanted, so for a tiny subset of a huge directory per-path stats would be faster. That
    case does not occur in a pair: a config reads group1_dir, group2_dir and dilution_dataset, and in
    the annotation-filtered split the last two ARE the full pool, in the same directory as the first;
    the listing cache below lets one listing serve all three.

    Symlinks are the one place a listing and a stat can disagree -- os.path.exists FOLLOWS a link, so
    a broken one is False, while its name still appears in the listing. scandir gives the entry type
    from the directory read itself (d_type), so non-symlinks are settled for free and only symlinked
    entries cost a stat. Benchmark patches are regular files, so in practice that is zero stats; the
    branch exists so the answer is identical rather than merely usually identical.
    """
    by_dir: Dict[str, list] = {}
    for p in paths:
        by_dir.setdefault(os.path.dirname(p), []).append(p)
    existing: Set[str] = set()
    for rel_dir, group in by_dir.items():
        names = _dir_contents(abs_path(rel_dir))
        if names is None:                      # directory missing entirely -> every path under it is
            continue                           # missing, which is what os.path.exists would say
        plain, links = names
        for p in group:
            base = os.path.basename(p)
            if base in plain:
                existing.add(p)
            elif base in links and os.path.exists(abs_path(p)):
                existing.add(p)                # a symlink: settle it the expensive way
    return existing


def _dir_contents(abs_dir: str) -> Optional[Tuple[Set[str], Set[str]]]:
    """(names that are not symlinks, names that are) for one directory, or None if it does not exist.

    Cached for the process: a pair reads the same directory for its reference and dilution pools when
    both draw from one manifest. The listing itself is serve.dir_listing's, shared with fast_realpath's
    symlink check (one listing per directory per process, and per node with AD_DIFF_DIRLIST_CACHE set).
    """
    hit = _DIR_LISTING_CACHE.get(abs_dir, False)
    if hit is not False:
        return hit
    try:
        result: Optional[Tuple[Set[str], Set[str]]] = dir_listing.listing(abs_dir)
    except (FileNotFoundError, NotADirectoryError, PermissionError):
        result = None
    _DIR_LISTING_CACHE[abs_dir] = result
    return result


def _filter_existing_paths(paths: Set[str], label: str, ignore_missing_images: bool = False) -> Set[str]:
    # An incomplete patch extraction leaves the JSON manifest listing far more patches than actually
    # exist on disk. Without this filter, _sample()'s sufficiency check
    # compares against the manifest count, not reality, so a config can silently sample paths that
    # don't exist -- each proposer's own image-loading code then fails (or, worse, silently
    # tolerates the read error, e.g. a retry-on-transient-I/O-error path that can't distinguish a
    # permanently-missing file from a flaky one) well downstream and per-image, with no single clear
    # error pointing at the real cause: a mismatched manifest.
    #
    # Missing files are a real data-integrity problem, not something to silently paper over by
    # default: unless the caller explicitly opts in via ignore_missing_images (--ignore-missing-images),
    # this raises rather than continuing on a subsample the config never asked for. A log line alone
    # is easy to miss, especially in a long sweep's output, and would otherwise let a benchmark run
    # silently complete on a fraction of the intended data.
    existing = _existing_paths(paths)
    missing = len(paths) - len(existing)
    if missing:
        message = (
            f"{label}: {missing}/{len(paths)} patch files listed in the manifest are missing on disk "
            f"({100 * missing / len(paths):.0f}%) -- likely an incomplete extraction."
        )
        if not ignore_missing_images:
            raise MissingImagesError(
                f"{message} Refusing to continue on a partial dataset. Pass --ignore-missing-images "
                f"to sample only from the {len(existing)} files that actually exist instead."
            )
        logging.warning(f"{message} Sampling only from the {len(existing)} that actually exist.")
    return existing


def _require_csv_images_exist(dataset1: List[Dict], dataset2: List[Dict], data_args: Dict) -> Tuple[List[Dict], List[Dict]]:
    """csv mode's counterpart to _filter_existing_paths: every image a side names must be on disk.

    Without it a csv-mode run (e.g. the web-scraped split) would hand its paths straight to the
    proposer, where a missing file surfaces per image, well downstream, as a read error a
    retry-on-transient-I/O path cannot tell from a flaky filesystem.

    RESOLUTION MUST MATCH THE CONSUMERS, NOT abs_path(). Every consumer opens a csv record's `path`
    AS-IS (components/proposer.py: `Image.open(item["path"])`), so a relative path is relative to the
    WORKING DIRECTORY -- and AD-Diff_Bench.csv's paths are relative
    (`data/pairedimagesets/AD-Diff_Bench/easy/0_1/0.jpg`). _existing_paths() above resolves through
    abs_path(), i.e. against data_dir.json's `ad_data_dir`, and would report every row missing. So
    this shares _dir_contents() -- the one-listing-per-directory mechanism -- and resolves with
    os.path.abspath instead.

    It lives here and not inside _load_data_csv on purpose: tests/test_load_data_csv.py extracts that
    function from this file's AST and runs it with nothing but pandas in scope, so it must stay a pure
    selector. Draws nothing from the RNG; with every file present it returns its inputs unchanged.
    """
    ignore = bool(data_args.get("ignore_missing_images", False))
    csv_file = f"{data_args.get('root')}/{data_args.get('name')}.csv"
    kept = []
    for key, side in (("group1", dataset1), ("group2", dataset2)):
        by_dir: Dict[str, list] = {}
        for rec in side:
            by_dir.setdefault(os.path.dirname(str(rec["path"])), []).append(rec)
        missing = []
        for rel_dir, recs in by_dir.items():
            names = _dir_contents(os.path.abspath(rel_dir))
            for rec in recs:
                p = str(rec["path"])
                base = os.path.basename(p)
                if names is not None and (base in names[0] or (base in names[1] and os.path.exists(p))):
                    continue
                missing.append(p)
        if missing:
            message = (
                f"{csv_file}, data.{key}={data_args.get(key)!r}: {len(missing)}/{len(side)} image files "
                f"named by the CSV are missing on disk ({100 * len(missing) / len(side):.0f}%), e.g. "
                f"{missing[:3]}. A relative path is resolved against the working directory "
                f"({os.getcwd()}), exactly as every proposer opens it."
            )
            if not ignore:
                raise MissingImagesError(
                    f"{message} Refusing to continue on a partial side. Pass --ignore-missing-images to "
                    f"run on the {len(side) - len(missing)} that exist instead."
                )
            logging.warning(f"{message} Continuing on the {len(side) - len(missing)} that exist.")
            gone = set(missing)
            side = [rec for rec in side if str(rec["path"]) not in gone]
        kept.append(side)
    return kept[0], kept[1]


def _read_set(json_path: str, label: str, patch_variant: Optional[str], ignore_missing_images: bool) -> Tuple[Dict, Set[str]]:
    """(manifest, patchpaths that exist on disk) of one set of a jsons-mode config: a patch manifest, or an
    AD-Diff Bench index set (components/index_sets.py, `*.idxset.json`), whose patchpaths follow from its object
    numbers and data.patch_variant -- exactly the paths a full manifest of that variant lists, so everything downstream
    (overlap removal, sampling, strata) is unchanged. An index set without data.patch_variant raises."""
    if IS.is_index_set_rel(json_path):
        if not patch_variant:
            raise ValueError(f"{label}: {json_path} is an index set, which names no images by itself -- the config must "
                             f"declare data.patch_variant")
        manifest = {"patches": IS.entries(IS.load(json_path), patch_variant)}
    else:
        with open(json_path, "r") as f:
            manifest = json.load(f)
    return manifest, _filter_existing_paths({item["patchpath"] for item in manifest["patches"]}, label, ignore_missing_images)


def _load_data_jsons(data_args: Dict) -> Tuple[List[Dict], List[Dict], List[str]]:
    group1_json = abs_path(data_args['group1_dir'])
    group2_json = abs_path(data_args['group2_dir'])
    dilution_dataset_json = abs_path(data_args['dilution_dataset']) if data_args.get('dilution_dataset') else None
    if not os.path.exists(group1_json) or not os.path.exists(group2_json) or (dilution_dataset_json is not None and not os.path.exists(dilution_dataset_json)):
        raise ValueError(f"One of the specified json files does not exist: {group1_json}, {group2_json}, {dilution_dataset_json}, resolving to absolute paths: {os.path.abspath(group1_json)}, {os.path.abspath(group2_json)}, {os.path.abspath(dilution_dataset_json) if dilution_dataset_json is not None else 'N/A'}")
    num_images_per_group = data_args["num_images_per_group"]
    ignore_missing_images = data_args.get("ignore_missing_images", False)
    patch_variant = data_args.get("patch_variant")
    dataset1, image_paths1 = _read_set(group1_json, data_args["group1"], patch_variant, ignore_missing_images)
    dataset2, image_paths2 = _read_set(group2_json, data_args["group2"], patch_variant, ignore_missing_images)

    if data_args["remove_overlaps_A"]:
        image_paths1_no_overlap = image_paths1 - image_paths2
    if data_args["remove_overlaps_B"]:
        image_paths2_no_overlap = image_paths2 - image_paths1
    if data_args["remove_overlaps_A"] or data_args["remove_overlaps_B"]:
        logging.info(f"Removed overlapping images between groups, new sizes: Group1: {len(image_paths1_no_overlap) if data_args['remove_overlaps_A'] else len(image_paths1)}, Group2: {len(image_paths2_no_overlap) if data_args['remove_overlaps_B'] else len(image_paths2)}")

    # For desired concentration c (0 < c <= 1), the number of dilution images to add per group is:
    # x = N * (1/c - 1), where N is num_images_per_group.
    concentration = data_args.get("concentration", 1.0)
    assert 0.0 < concentration <= 1.0, "concentration must be in (0.0, 1.0]"
    if concentration < 1.0:
        dilution_dataset, image_paths_dilution = _read_set(dilution_dataset_json, "dilution set", patch_variant, ignore_missing_images)
        if data_args["remove_overlaps_dilution_A"]:
            image_paths_dilution -= image_paths1
        if data_args["remove_overlaps_dilution_B"]:
            image_paths_dilution -= image_paths2
        if data_args["remove_overlaps_dilution_A"] or data_args["remove_overlaps_dilution_B"]:
            logging.info(f"Removed overlapping images from dilution dataset, new size: {len(image_paths_dilution)}")

    if data_args.get("null_construction") == "split_target":
        return _split_target_jsons(data_args, dataset1, dataset2,
                                   image_paths1_no_overlap if data_args["remove_overlaps_A"] else image_paths1,
                                   image_paths2_no_overlap if data_args["remove_overlaps_B"] else image_paths2)
    if data_args.get("balance_strata", False):
        # opt-in, default off: both sides drawn with the same per-stratum counts (_sample_balanced); without the flag
        # each side is one plain _sample() draw (below)
        image_paths1_sampled, image_paths2_sampled = _sample_balanced(
            data_args["rng"], image_paths1_no_overlap if data_args["remove_overlaps_A"] else image_paths1,
            image_paths2_no_overlap if data_args["remove_overlaps_B"] else image_paths2,
            _strata(dataset1, data_args["group1"]), _strata(dataset2, data_args["group2"]), num_images_per_group)
    else:
        image_paths1_sampled = _sample(data_args["rng"], image_paths1_no_overlap if data_args["remove_overlaps_A"] else image_paths1, num_images_per_group)
        image_paths2_sampled = _sample(data_args["rng"], image_paths2_no_overlap if data_args["remove_overlaps_B"] else image_paths2, num_images_per_group)
    dataset1 = [{"path": abs_path(path), "group_name": data_args["group1"]} for path in image_paths1_sampled]
    dataset2 = [{"path": abs_path(path), "group_name": data_args["group2"]} for path in image_paths2_sampled]

    if concentration < 1.0:
        # Number of dilution images to add per group to achieve target concentration
        dilution_images_per_group = int(round(num_images_per_group * (1.0 / concentration - 1.0)))
        # sample dilution images for each group, avoiding duplicate images: no dilution image is one of the run's sampled
        # concept images, of EITHER side, and the two sides' dilution draws are disjoint. Otherwise, whenever B lies in the
        # dilution pool (B is the dilution set in most annotation-filtered configs), group 1's dilution would hold about
        # (1-c)/2 of B's sampled images -- the same images in both groups. A's and B's own draws are untouched (keeping
        # those apart is the configs' remove_overlaps_* job).
        concept_sampled = set(image_paths1_sampled) | set(image_paths2_sampled)
        image_paths_dilution1 = image_paths_dilution - concept_sampled
        image_paths_dilution_sampled1 = _sample(data_args["rng"], image_paths_dilution1, dilution_images_per_group)

        image_paths_dilution2 = (image_paths_dilution - concept_sampled) - set(image_paths_dilution_sampled1)
        image_paths_dilution_sampled2 = _sample(data_args["rng"], image_paths_dilution2, dilution_images_per_group)
        _record_for_replay(data_args, image_paths_dilution, image_paths1_sampled, image_paths2_sampled,
                           image_paths_dilution_sampled1, image_paths_dilution_sampled2)
    else:
        image_paths_dilution_sampled1 = []
        image_paths_dilution_sampled2 = []

    group_names = [data_args["group1"], data_args["group2"]]
    return dataset1, dataset2, group_names, image_paths_dilution_sampled1, image_paths_dilution_sampled2

def _split_target_jsons(data_args: Dict, manifest1: Dict, manifest2: Dict, pool1: Set[str], pool2: Set[str]):
    """split_target (no-difference sub-splits), single-difference and CLIP-filtered. The target draw is the
    base's: S = _sample(A, N) with N = data.num_images_drawn (balanced configs: A's per-stratum draws of
    _sample_balanced). Group 1 = the first half of S (per stratum: the first floor(a_s / 2)). Group 2 = the second half
    for the null (data.null_difference: true), else the same number from B (per stratum for balanced configs) for the
    comparison. Group 1 is drawn before anything that differs between the two, so it is identical for the same seed.
    data.num_images_per_group must be the resulting group size."""
    rng, N, null = data_args["rng"], data_args["num_images_drawn"], data_args["null_difference"]
    if data_args.get("balance_strata", False):
        common, by1, by2, alloc = _balanced_plan(pool1, pool2, _strata(manifest1, data_args["group1"]),
                                                 _strata(manifest2, data_args["group2"]), N)
        draws = [(s, _sample(rng, by1[s], alloc[s])) for s in common if alloc[s]]
        half = {s: len(d) // 2 for s, d in draws}
        group1 = [p for s, d in draws for p in d[:half[s]]]
        if null:
            group2 = [p for s, d in draws for p in d[half[s]:2 * half[s]]]
        else:
            group2 = [p for s, _ in draws if half[s] for p in _sample(rng, by2[s], half[s])]
    else:
        drawn = _sample(rng, pool1, N)
        h = N // 2
        group1 = drawn[:h]
        group2 = drawn[h:2 * h] if null else _sample(rng, pool2, h)
    if len(group1) != data_args["num_images_per_group"] or len(group2) != len(group1):
        raise ValueError(f"data.null_construction=split_target: groups of {len(group1)} / {len(group2)} images from a draw of "
                         f"{N}, but data.num_images_per_group is {data_args['num_images_per_group']}")
    dataset1 = [{"path": abs_path(p), "group_name": data_args["group1"]} for p in group1]
    dataset2 = [{"path": abs_path(p), "group_name": data_args["group2"]} for p in group2]
    return dataset1, dataset2, [data_args["group1"], data_args["group2"]], [], []


def _split_target_rows(data_args: Dict, rows1: List[Dict], rows2: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
    """split_target (no-difference sub-splits), the web split (csv mode). set1's rows, all of them as the
    selector returns them, permuted with the data stream: group 1 = the first half; group 2 = the second half for the
    null (data.group2 = data.group1, so rows2 are the same rows) or as many of set2's rows for the comparison. Kept out
    of _load_data_csv, which stays a pure selector (tests/test_load_data_csv.py runs it with pandas alone)."""
    rows = _sample_list(data_args["rng"], rows1, len(rows1))
    h = len(rows) // 2
    return rows[:h], (rows[h:2 * h] if data_args["null_difference"] else _sample_list(data_args["rng"], rows2, h))


def _record_for_replay(data_args: Dict, pool: Set[str], target: List[str], reference: List[str], dilution1: List[str],
                       dilution2: List[str]) -> None:
    """dilution_replay (diluted no-difference sub-split): what a jsons loader drew at c < 1 -- its dilution pool, its target and reference draws and its
    two dilution draws -- for _replace_concept_images (load_data passes the dict; every other run passes none, so
    nothing changes for it)."""
    record = data_args.get("_replay")
    if record is not None:
        record.update(pool=set(pool), target=set(target), reference=set(reference), dilution=set(dilution1) | set(dilution2))


def _replace_concept_images(data_args: Dict, dataset1: List[Dict], dataset2: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
    """dilution_replay (diluted no-difference sub-split): the base run's final groups, as load_data built them for this
    seed, with every concept image replaced IN PLACE by a new image of the dilution pool. The new images exclude every
    image the base run drew -- its target and dilution draws, and its reference draw unless the config sets
    data.dilution_null.reuse_reference_draw (for a pair whose pool is too small otherwise) -- the two
    sides' are disjoint, and group 1's are drawn first. Dilution images keep their positions, so the proposer's stream
    picks the same ones as in the base run."""
    record = data_args["_replay"]
    if "pool" not in record:
        raise ValueError("data.null_construction=dilution_replay: the loader drew no dilution images to replay")
    excluded = record["target"] | record["dilution"]
    if not data_args["dilution_null"].get("reuse_reference_draw", False):
        excluded = excluded | record["reference"]
    pool = record["pool"] - excluded
    out = []
    for dataset in (dataset1, dataset2):
        slots = [i for i, item in enumerate(dataset) if item["group_name"] != "dilution"]
        new = _sample(data_args["rng"], pool, len(slots))
        pool = pool - set(new)
        dataset = list(dataset)
        for i, p in zip(slots, new):
            dataset[i] = {"path": abs_path(p), "group_name": "dilution"}
        out.append(dataset)
    return out[0], out[1]


def _load_data_jsons_multi(data_args: Dict) -> Tuple[List[Dict], List[Dict], List[str], List[str], List[str]]:
    """jsons mode with data.group1_dirs: a config of the multiple-differences sub-split. Group 1 is k sub-target sets: n = data.num_images_per_subset
    images are drawn from each, so group 1 has N = k * n concept images, and group 2 draws N =
    data.num_images_per_group from group2_dir.

    The concentration is PER SUB-TARGET: each sub-target makes up c of its group, so each group gets
    n_D = round(n / c) - N dilution images. The single-difference rule, round(N * (1/c - 1)), would make the k
    sub-targets TOGETHER c. The dilution draws follow _load_data_jsons: no dilution image is a sampled concept image of
    either side, and the two sides' draws are disjoint.

    Fails fast on:
    - fewer than 2 sub-target sets, or sets that share images;
    - N != k * n;
    - data.group1_dir set as well (a reader that does not know group1_dirs must fail, not silently draw N from one
      pool);
    - data.balance_strata, which is not defined here.

    RNG order: the k sub-target draws in config order, group 2, one permutation of group 1 (so the sub-targets'
    images are interleaved, not in blocks), then the two dilution draws."""
    subs = data_args["group1_dirs"]
    if "group1_dir" in data_args:
        raise ValueError("a config sets data.group1_dir or data.group1_dirs (multi-difference), not both")
    if not isinstance(subs, list) or len(subs) < 2 or not all(isinstance(p, str) for p in subs):
        raise ValueError(f"data.group1_dirs must list at least 2 sub-target sets, got {subs!r}")
    if data_args.get("balance_strata"):
        raise ValueError("data.balance_strata is not defined for multi-difference configs (data.group1_dirs)")
    k, n, N = len(subs), data_args.get("num_images_per_subset"), data_args["num_images_per_group"]
    split = data_args.get("null_construction") == "split_target"   # each sub-target's draw of n is split in half
    if not isinstance(n, int) or isinstance(n, bool) or n < 1 or N != k * (n // 2 if split else n):
        raise ValueError(f"data.num_images_per_group ({N}) must be k * data.num_images_per_subset (k = {k}, n = {n!r})"
                         + (", halved per sub-target for data.null_construction=split_target" if split else ""))
    group2_json = abs_path(data_args["group2_dir"])
    dilution_json = abs_path(data_args["dilution_dataset"]) if data_args.get("dilution_dataset") else None
    sub_jsons = [abs_path(p) for p in subs]
    missing = [p for p in sub_jsons + [group2_json] + ([dilution_json] if dilution_json else []) if not os.path.exists(p)]
    if missing:
        raise ValueError(f"multi-difference config: these sets do not exist: {missing}")
    ignore_missing_images = data_args.get("ignore_missing_images", False)
    patch_variant = data_args.get("patch_variant")
    subsets = [_read_set(p, f"{data_args['group1']} (sub-target {i + 1}/{k})", patch_variant, ignore_missing_images)[1]
               for i, p in enumerate(sub_jsons)]
    for i in range(k):
        for j in range(i + 1, k):
            if subsets[i] & subsets[j]:
                raise ValueError(f"sub-target sets {subs[i]} and {subs[j]} share {len(subsets[i] & subsets[j])} images")
    image_paths1 = set().union(*subsets)
    _, image_paths2 = _read_set(group2_json, data_args["group2"], patch_variant, ignore_missing_images)
    if data_args["remove_overlaps_A"]:
        subsets = [s - image_paths2 for s in subsets]
    if data_args["remove_overlaps_B"]:
        image_paths2 = image_paths2 - image_paths1
    concentration = data_args.get("concentration", 1.0)
    assert 0.0 < concentration <= 1.0, "concentration must be in (0.0, 1.0]"
    if concentration < 1.0:
        _, image_paths_dilution = _read_set(dilution_json, "dilution set", patch_variant, ignore_missing_images)
        if data_args["remove_overlaps_dilution_A"]:
            image_paths_dilution -= image_paths1
        if data_args["remove_overlaps_dilution_B"]:
            image_paths_dilution -= image_paths2

    if split:
        # split_target: the base's draws of n per sub-target; group 1 = the first
        # n // 2 of each, permuted BEFORE group 2 is drawn, so null and comparison share group 1 (order included);
        # group 2 = the next n // 2 of each (null) or N from B (comparison)
        h = n // 2
        draws = [_sample(data_args["rng"], s, n) for s in subsets]
        group1 = data_args["rng"].permutation([p for d in draws for p in d[:h]]).tolist()
        if data_args["null_difference"]:
            group2 = data_args["rng"].permutation([p for d in draws for p in d[h:2 * h]]).tolist()
        else:
            group2 = _sample(data_args["rng"], image_paths2, N)
        return ([{"path": abs_path(p), "group_name": data_args["group1"]} for p in group1],
                [{"path": abs_path(p), "group_name": data_args["group2"]} for p in group2],
                [data_args["group1"], data_args["group2"]], [], [])
    sampled1 = []
    for s in subsets:
        sampled1 += _sample(data_args["rng"], s, n)
    sampled2 = _sample(data_args["rng"], image_paths2, N)
    sampled1 = data_args["rng"].permutation(sampled1).tolist()
    dataset1 = [{"path": abs_path(p), "group_name": data_args["group1"]} for p in sampled1]
    dataset2 = [{"path": abs_path(p), "group_name": data_args["group2"]} for p in sampled2]

    dilution1, dilution2 = [], []
    if concentration < 1.0:
        n_dilution = int(round(n / concentration)) - N
        if n_dilution < 0:
            raise ValueError(f"c = {concentration}: {k} sub-targets of {n} images cannot each make up c of a group")
        concept_sampled = set(sampled1) | set(sampled2)
        pool1 = image_paths_dilution - concept_sampled
        dilution1 = _sample(data_args["rng"], pool1, n_dilution)
        dilution2 = _sample(data_args["rng"], pool1 - set(dilution1), n_dilution)
        _record_for_replay(data_args, image_paths_dilution, sampled1, sampled2, dilution1, dilution2)
    return dataset1, dataset2, [data_args["group1"], data_args["group2"]], dilution1, dilution2


def load_data(args: Dict) -> Tuple[List[Dict], List[Dict], List[str]]:
    data_args = args["data"] | {"context_mode": args.get("context_mode", "no_context"), "ignore_missing_images": args.get("ignore_missing_images", False)}
    multi = "group1_dirs" in data_args          # a multiple-differences config (_load_data_jsons_multi)
    nc = null_construction(data_args)           # the no-difference sub-splits; None for every other config
    if nc is None and data_args.get("group1") is not None and data_args.get("group1") == data_args.get("group2"):
        # A null-difference config names its one target on both sides. Without data.null_construction -- e.g. a
        # web null item swept by a sweep that does not forward the jsonl's null_* keys -- it would load the SAME images
        # twice (csv mode) or label an ordinary pair as no difference, and run silently.
        raise ValueError(f"data.group1 == data.group2 == {data_args['group1']!r} without data.null_construction: a "
                         "null-difference config whose null fields did not arrive")
    if nc == "dilution_replay":
        data_args["_replay"] = {}               # the jsons loaders record their dilution pool and draws here
    csv_args_set = ("root" in data_args and "name" in data_args)
    dir_args_set = ("group1_dir" in data_args and "group2_dir" in data_args and "num_images_per_group" in data_args)
    json_args_set = ("group1" in data_args and "group2" in data_args and "num_images_per_group" in data_args and ("group1_dir" in data_args or multi) and "group2_dir" in data_args)
    if multi and "json" not in data_args["mode"].lower():
        raise ValueError("data.group1_dirs (multi-difference) needs data.mode jsons")

    if "csv" in data_args["mode"].lower():
        if not csv_args_set:
            raise ValueError("For csv mode, data.root and data.name must be set in the config")
        dataset1, dataset2, group_names, dilution_paths1, dilution_paths2 = _load_data_csv(data_args)
        # fail fast on a side whose images are not on disk, as jsons mode does
        dataset1, dataset2 = _require_csv_images_exist(dataset1, dataset2, data_args)
        if nc == "split_target":
            dataset1, dataset2 = _split_target_rows(data_args, dataset1, dataset2)
    elif "dir" in data_args["mode"].lower():
        if not dir_args_set:
            raise ValueError("For dirs mode, data.group1_dir, data.group2_dir, and data.num_images_per_group must be set in the config")
        dataset1, dataset2, group_names, dilution_paths1, dilution_paths2 = _load_data_dirs(data_args)
    elif "json" in data_args["mode"].lower():
        if not json_args_set:
            raise ValueError("For jsons mode, data.group1, data.group2, data.num_images_per_group, data.group1_dir, and data.group2_dir must be set in the config")
        # If using dilution (concentration < 1), require dilution_dataset to be set
        if data_args.get("concentration", 1.0) < 1.0 and "dilution_dataset" not in data_args:
            raise ValueError("For jsons mode with concentration < 1, data.dilution_dataset must be set in the config")
        dataset1, dataset2, group_names, dilution_paths1, dilution_paths2 = (_load_data_jsons_multi if multi else _load_data_jsons)(data_args)
    else:
        raise ValueError("data.mode must be one of 'csv', 'dirs' or 'jsons'")

    # 0% purity in the original VisDiff paper corresponds to purity=0.5 here
    assert 0.5 <= data_args["purity"] <= 1, "Purity must be between 0.5 and 1; 0.5 means completely random groups and no shift, 1 means pure groups"
    if multi and float(data_args["purity"]) != 1.0:
        raise ValueError(f"data.purity={data_args['purity']} is not defined for multi-difference configs (data.group1_dirs): "
                         f"a swap would move sub-target images into group 2 and change each sub-target's concentration")
    if data_args["purity"] < 1:
        logging.info(f"Purity is set to {data_args['purity']}. Swapping groups.")
        min_size = min(len(dataset1), len(dataset2))
        dataset1 = _sample_list(data_args["rng"], dataset1, min_size)
        dataset2 = _sample_list(data_args["rng"], dataset2, min_size)
        n_swap = int((1 - data_args["purity"]) * min_size)
        orig1, orig2 = dataset1, dataset2
        dataset1 = orig1[n_swap:] + orig2[:n_swap]
        dataset2 = orig2[n_swap:] + orig1[:n_swap]
    if dilution_paths1 or dilution_paths2:
        c = float(data_args.get('concentration', 1.0))
        logging.info(f"Adding dilution images to datasets: {len(dilution_paths1)} to group 1, {len(dilution_paths2)} to group 2; target concentration c={c}")
        dilution_dataset1 = [{"path": abs_path(path), "group_name": "dilution"} for path in dilution_paths1]
        dilution_dataset2 = [{"path": abs_path(path), "group_name": "dilution"} for path in dilution_paths2]

        if c >= 1.0:
            logging.info("Concentration >= 1.0, skipping dilution mixing.")
        elif multi:
            # Multi-difference configs: _load_data_jsons_multi drew exactly n per sub-target, N for group 2, and
            # n_D = round(n / c) - N dilution images per group, so each SUB-TARGET makes up c of its group. The re-mix
            # below keeps a WHOLE group's concept share at c, which would cut the concept images to about c * |group|
            # (k = 5, n = 50, c = 0.001: 250 -> 49). So: merge and shuffle only.
            dataset1 = data_args['rng'].permutation(dataset1 + dilution_dataset1).tolist()
            dataset2 = data_args['rng'].permutation(dataset2 + dilution_dataset2).tolist()
        else:
            N1, N2 = len(dataset1), len(dataset2)
            M1, M2 = len(dilution_dataset1), len(dilution_dataset2)

            # Compute the maximum feasible final size per group preserving target concentration c
            # S_i <= floor(N_i / c) and S_i <= floor(M_i / (1-c))
            def max_final_size(N, M, c):
                if c <= 0 or c >= 1:
                    return N  # degenerate cases already handled outside
                return max(0, min(int(N / c), int(M / (1.0 - c))))

            S1_max = max_final_size(N1, M1, c)
            S2_max = max_final_size(N2, M2, c)
            final_size = min(S1_max, S2_max)

            if final_size <= 0:
                logging.warning(
                    f"Unable to achieve target concentration c={c} due to insufficient dilution images (M1={M1}, M2={M2}). "
                    f"Resulting datasets may be empty; downstream TooFewImagesError may occur."
                )

            # Compute per-group keeps given final_size
            base1_keep = min(N1, int(final_size * c))
            dil1_keep = min(M1, max(0, final_size - base1_keep))
            base2_keep = min(N2, int(final_size * c))
            dil2_keep = min(M2, max(0, final_size - base2_keep))

            # Sample accordingly (preserve dict structure)
            if base1_keep > 0:
                dataset1 = _sample_list(data_args['rng'], dataset1, base1_keep)
            else:
                dataset1 = []
            if dil1_keep > 0:
                dilution_dataset1 = _sample_list(data_args['rng'], dilution_dataset1, dil1_keep)
            else:
                dilution_dataset1 = []

            if base2_keep > 0:
                dataset2 = _sample_list(data_args['rng'], dataset2, base2_keep)
            else:
                dataset2 = []
            if dil2_keep > 0:
                dilution_dataset2 = _sample_list(data_args['rng'], dilution_dataset2, dil2_keep)
            else:
                dilution_dataset2 = []

            # Merge and shuffle
            dataset1 = (dataset1 + dilution_dataset1)
            dataset2 = (dataset2 + dilution_dataset2)
            if dataset1:
                dataset1 = data_args['rng'].permutation(dataset1).tolist()
            if dataset2:
                dataset2 = data_args['rng'].permutation(dataset2).tolist()
    if nc == "dilution_replay":
        dataset1, dataset2 = _replace_concept_images(data_args, dataset1, dataset2)
    logging.info(f"Final loaded dataset sizes: Group 1: {len(dataset1)}, Group 2: {len(dataset2)}")
    if len(dataset1) < 5 or len(dataset2) < 5:
        raise TooFewImagesError(f"Not enough images in one of the datasets. Dataset 1 has {len(dataset1)} images, Dataset 2 has {len(dataset2)} images.")
    return dataset1, dataset2, group_names



def _pop_null_statistics(logs) -> Optional[Dict]:
    """The selection layer's null statistics (components/null_statistics.py: the full p-vector of the
    config's screened candidates plus its BH / Storey summaries), which HypotheSAEs repeats inside every log row's
    selection_summary and ProtoSim on every log row. Taken OUT of the rows -- the logs table would otherwise carry the p-vector
    once per hypothesis -- and returned once. Every copy must be the same family; None when no row carries one."""
    found = []
    for row in logs or []:
        if not isinstance(row, dict):
            continue
        if "null_statistics" in row:
            found.append(row.pop("null_statistics"))
        ss = row.get("selection_summary")
        if isinstance(ss, dict) and "null_statistics" in ss:
            found.append(ss.pop("null_statistics"))
    found = [f for f in found if f is not None]
    if not found:
        return None
    first = json.dumps(found[0], sort_keys=True, default=str)
    if any(json.dumps(f, sort_keys=True, default=str) != first for f in found[1:]):
        raise ValueError("the proposer's log rows carry different null_statistics families for one config")
    return found[0]


def _attach_selection_q(hypotheses: List, family: Dict) -> None:
    """Each hypothesis dict that carries its selection p ("p", a member of the family) gets its q-value within the family
    under every correction (null_statistics.SEL_Q_COLUMNS); NullRanker carries them into the scored rows, where the post-hoc
    null evaluation and the null-mode judge set read them."""
    dicts = [h for h in hypotheses if isinstance(h, dict) and "p" in h]
    if not dicts:
        return
    q = NS.family_q_of(family["p_values"], [h["p"] for h in dicts])
    for (_, corr), col in NS.SEL_Q_COLUMNS.items():
        for h, v in zip(dicts, q[corr]):
            h[col] = v


def _logs_table(rows):
    """The proposers' per-hypothesis logs as a wandb Table. wandb types a dataframe column by its first rows, and a nested
    dict whose KEYS differ between rows makes the Table constructor raise, which would abort the config. On such a typing
    error the nested cells are logged as JSON text instead (same content, no numbers lost) and the run goes on, with a
    warning naming the error."""
    df = pd.DataFrame(rows)
    try:
        return wandb.Table(dataframe=df)
    except (TypeError, ValueError) as e:
        logging.warning(f"wandb Table typing refused the logs ({str(e)[:300]}); nested cells are logged as JSON text instead")
        df = df.copy()
        for col in df.columns:
            if df[col].map(lambda v: isinstance(v, (dict, list))).any():
                df[col] = df[col].map(lambda v: json.dumps(v, default=str) if isinstance(v, (dict, list)) else v)
        return wandb.Table(dataframe=df)

class _StageTimer:
    """Wall-clock per pipeline stage, to stdout and (when wandb is on) the run summary.

    Stage names are stable so runs are comparable: load / propose / rank / evaluate / plots, the last being
    the residual wait for the per-hypothesis distribution figures, which rank() renders in a background
    thread, and the logging of the two scored tables.
    """

    def __init__(self):
        self.t0 = time.perf_counter()
        self.seconds = {}

    def stage(self, name: str):
        now = time.perf_counter()
        self.seconds[name] = now - self.t0
        self.t0 = now
        logging.info("STAGE %s: %.1f s", name, self.seconds[name])
        return self.seconds[name]

    def finish(self, args: Dict, n1: int, n2: int):
        total = sum(self.seconds.values())
        per_image = total / max(n1 + n2, 1)
        summary = {f"seconds/{k}": v for k, v in self.seconds.items()}
        summary |= {"seconds/total": total, "seconds/per_image": per_image,
                    "n_images/group1": n1, "n_images/group2": n2}
        logging.info("STAGE TOTAL: %.1f s over %d images (%.3f s/image) | %s",
                     total, n1 + n2, per_image,
                     " ".join(f"{k}={v:.1f}s" for k, v in self.seconds.items()))
        if args.get("wandb"):
            wandb.summary.update(summary)
        return summary


def _cap_dataset(dataset: List[Dict], max_samples: int | None, rng: random.Generator) -> List[Dict]:
    # max_samples=None means "no cap" (data.max_full_dataset_samples: null) -- used by full-dataset
    # methods whose whole point is to see every image (VLMQwenFeatureFullSetProposer). Returns without
    # consuming any RNG draw, exactly like the len(dataset) <= max_samples branch below.
    if max_samples is None:
        return dataset
    # Permutation-then-slice, not an independent rng.choice(max_samples): the full permutation
    # depends only on len(dataset) and the rng's state, not on max_samples, so two calls with the
    # same dataset/rng but *different* max_samples (e.g. a future per-baseline N) yield nested
    # subsets -- the smaller is a strict prefix of the larger -- rather than two independently-drawn,
    # non-overlapping-by-chance samples. That nesting is what makes per-baseline N safe to introduce
    # later without losing cross-baseline comparability, and it's free today even at one shared N.
    if len(dataset) <= max_samples:
        return dataset
    order = rng.permutation(len(dataset))
    return [dataset[i] for i in order[:max_samples]]


def _normalize_hypothesis_whitespace(text: str) -> str:
    # Collapse every run of whitespace (spaces, tabs, newlines) to one space and strip the ends.
    # Whitespace carries no meaning in a natural-language hypothesis, but it is not inert further
    # down the pipeline: SigLIP's tokenizer treats trailing spaces as tokens, so "hatchbacks  " and
    # "hatchbacks" get *different* embeddings and therefore different AUROCs (0.866 vs 0.851 on the
    # kitti Car/Van pair) -- which is also why normalizing only the dedup key would be a half fix.
    # The normalized text is what gets ranked, judged and logged.
    return " ".join(text.split())


def _deduplicate_hypotheses(hypotheses: List) -> List:
    # Duplicates (whether from a multi-round proposer proposing the same caption twice, or distinct
    # neurons/prototypes interpreting to identical text) waste an evaluated candidate slot and inflate
    # n_candidates without adding real diversity: acc@5 over 5 slots where 2 are copies of each other
    # is really acc@4. Applied uniformly to every proposer's output, so "how are duplicates handled" is
    # answered the same way for every method being compared. Keeps first occurrence, preserving
    # whatever order the proposer/ranker gave.
    #
    # Matching is on whitespace-normalized text, not the raw string ("hatchbacks  " and "hatchbacks" are
    # one candidate). Dicts are shallow-copied rather than mutated so a proposer that kept a reference to
    # what it returned (e.g. alongside its own native scores) does not see its own objects rewritten.
    seen = set()
    deduplicated = []
    for hypothesis in hypotheses:
        is_str = isinstance(hypothesis, str)
        text = _normalize_hypothesis_whitespace(hypothesis if is_str else hypothesis["hypothesis"])
        if text in seen:
            continue
        seen.add(text)
        deduplicated.append(text if is_str else {**hypothesis, "hypothesis": text})
    return deduplicated


def _run_meta(args: Dict) -> Dict:
    """Run-level metadata shared by propose() and evaluate(). Plain JSON-able values only -- the
    data block minus its RNG."""
    return {
        "config": args.get("config"), "base_config": args.get("base_config"), "cfg_path": args.get("cfg_path"),
        "root_seed": args.get("root_seed"), "comparison_count_for_rng": args.get("comparison_count_for_rng"),
        "project": args.get("project"), "sweep_name": args.get("sweep_name"), "context_mode": args.get("context_mode"),
        "data": {k: v for k, v in args["data"].items() if k != "rng"},
        # Patch-variant views: only when a view is active (a run without one carries no stage_views key)
        **({"stage_views": args["stage_views"]} if args.get("stage_views") else {}),
    }


def propose(args: Dict, dataset1: List[Dict], dataset2: List[Dict]) -> Tuple[List[str], List[Dict], List[Dict]]:
    proposer_args = args["proposer"] | args["hostnames"] | {"context_mode": args.get("context_mode", "no_context"), "context_mode_is_benchmark_patch": args.get("context_mode_is_benchmark_patch", True)}
    if args.get("stage_views"):
        # Patch-variant views: the proposer is shown its view of the sampled objects, in its own prompt register. Only here, before
        # anything below draws from the proposer's RNG; every draw is by position, so the objects are unchanged.
        view = args["stage_views"]["proposer"]
        proposer_args["context_mode"] = view["context_mode"]
        proposer_args["context_mode_is_benchmark_patch"] = True
        if view["bbox_coordinates"]:
            proposer_args["bbox_coordinates"] = view["bbox_coordinates"]
        if view.get("paint_bbox"):
            proposer_args["paint_bbox"] = True      # the proposer paints the object's box into every image it sends
        dataset1, dataset2 = apply_stage_views(args, dataset1, dataset2)
    proposer_args["captioner"] = args["captioner"]
    # Run-level metadata for proposers that persist per-run artefacts or check which benchmark split they run on
    # (which config/seed/draw the data belongs to). Plain JSON-able values only -- the data block minus its RNG.
    proposer_args["run_meta"] = _run_meta(args)
    # What happens to the hypotheses downstream, for proposers whose per-candidate NAMING is the expensive stage
    # (HypotheSAEs names each selected neuron with VLM/LLM calls): under NullRanker without a sort key the proposer's
    # order is final and only the judge's window (evaluator.n_hypotheses) needs text. Read-only facts about this run.
    proposer_args["downstream"] = {
        "ranker_method": (args.get("ranker") or {}).get("method"),
        "ranker_sort_key": (args.get("ranker") or {}).get("sort_key"),
        "evaluator_method": (args.get("evaluator") or {}).get("method"),
        "evaluator_n_hypotheses": (args.get("evaluator") or {}).get("n_hypotheses"),
    }
    # The evaluation mode (components/difference_modes.py). Single mode adds no key (an approach reads its absence as
    # single). In null and multi mode the approach is told the mode (downstream: the key every adapter accepts, so no
    # strict adapter refuses a new one), multi mode's judged window is the 25-item cap, and run_meta is the proposer
    # view: no ground truth, no null markers, no part list.
    difference_mode = args.get(DM.MODE_KEY, "single")
    # The arm's own proposer keys for this mode (top-level proposer_modes; e.g. the single-stage arms' null / multi prompts and
    # grammars) replace the proposer block's. {} in single mode.
    proposer_args.update(DM.proposer_mode_overrides(args, difference_mode))
    if difference_mode != "single":
        proposer_args["downstream"][DM.MODE_KEY] = difference_mode
        if difference_mode == "multi":
            proposer_args["downstream"]["evaluator_n_hypotheses"] = DM.MULTI_MAX_HYPOTHESES
        proposer_args["run_meta"] = DM.proposer_run_meta(proposer_args["run_meta"], difference_mode)

    proposer_cls = _resolve_proposer_class(proposer_args["method"])
    check_truncated_list_keep_first(proposer_args, proposer_cls)
    check_presence_penalty(proposer_args, proposer_cls)
    if not issubclass(proposer_cls, SamplingProposer):
        # Proposers that need the *full* dataset (rather than SamplingProposer's own small per-round
        # subsets, e.g. HypotheSAEs, which trains over A vs B directly) get a shared, deterministic cap
        # here -- applied once, uniformly, so that different full-dataset proposers run as separate
        # sweeps over the same benchmark configs see identical capped subsets. It must run before
        # anything -- including the proposer's own __init__ -- consumes a draw from
        # `proposer_args["rng"]`, so the result depends only on the run's RNG seed and the dataset size,
        # never on which full-dataset proposer is configured (hence issubclass on the class, before
        # construction). Read from `data`, not `proposer`: it is a property of the comparison, not of any
        # one proposer. SamplingProposer subclasses are left untouched: capping their input would change
        # which images their own small per-round samples are drawn from.
        # dataset1/dataset2 are reassigned to the capped versions and returned below alongside the
        # hypotheses -- rank() must score against the exact images the proposer saw, or per-image
        # scores a proposer attaches (e.g. NullRanker-style native scores) would be misaligned.
        # None (YAML null) = no cap, see _cap_dataset(); the default matches configs/base.yaml.
        max_full_dataset_samples = args["data"].get("max_full_dataset_samples", 1000)
        dataset1 = _cap_dataset(dataset1, max_full_dataset_samples, proposer_args["rng"])
        dataset2 = _cap_dataset(dataset2, max_full_dataset_samples, proposer_args["rng"])
    proposer = proposer_cls(proposer_args, proposer_args["rng"])
    # null / multi mode: the approach sees neutral group labels (DM.proposer_items); dataset1 / dataset2 themselves stay the
    # harness's items and are returned below for rank() (same order and paths, so per-image scores stay aligned)
    proposer_view1, proposer_view2 = DM.proposer_items(dataset1, dataset2, difference_mode)
    hypotheses, logs, images = proposer.propose(proposer_view1, proposer_view2)
    # A selection-based approach's null statistics, logged ONCE per run (not per log row), and every hypothesis's q-value
    # within its candidate family on the hypothesis itself -- in every mode; nothing is decided here.
    null_family = _pop_null_statistics(logs)
    if null_family is not None:
        _attach_selection_q(hypotheses, null_family)
        print(f"[selection] null statistics ({null_family.get('test')}, {null_family.get('alternative')}): m={null_family['m']} "
              f"pi0={null_family['pi0_storey']:.2f}/{null_family['pi0_storey1']:.2f} min q bh={null_family['min_q_bh']:.3g} "
              f"storey={null_family['min_q_storey']:.3g} storey1={null_family['min_q_storey1']:.3g}", flush=True)
        if args["wandb"]:
            wandb.summary["null_stats/sel/family_json"] = json.dumps(null_family)
            for k, v in null_family.items():
                if k != "p_values":
                    wandb.summary[f"null_stats/sel/{k}"] = v
    hypotheses = _deduplicate_hypotheses(hypotheses)
    if args["wandb"]:
        wandb.log({"logs": _logs_table(logs)})
        # Panel keys carry the configured group names, not dataset[0]["group_name"]: under dilution the
        # dataset is shuffled after mixing and dilution items carry group_name "dilution", while the
        # images are the proposer's per-round samples of the whole group.
        name1 = args["data"].get("group1") or dataset1[0]["group_name"]
        name2 = args["data"].get("group2") or dataset2[0]["group_name"]
        for i in range(len(images)):
            wandb.log(
                {
                    f"group 1 images ({name1})": images[i]["images_group_1"],
                    f"group 2 images ({name2})": images[i]["images_group_2"],
                }
            )
    return hypotheses, dataset1, dataset2


class DeferredRankTables:
    """The "scored hypotheses" and "scored groundtruth" wandb tables of rank(), logged later.

    Their 'distribution' column holds the per-hypothesis figures, which rank() renders in a background thread
    (components.ranker, defer_plots). flush() waits for them and logs both tables; main() calls it after the
    judge, so the figures overlap the evaluate stage instead of extending the rank stage. Everything else rank()
    produces (the ranked list, the top_k summary fields) is available immediately. Fail-fast is kept: a figure
    that failed to render raises here, and a run that dies in the judge never logs the tables.
    """

    def __init__(self, scored_hypotheses: List[dict], scored_groundtruth: List[dict], log_to_wandb: bool):
        self.scored_hypotheses = scored_hypotheses
        self.scored_groundtruth = scored_groundtruth
        self.log_to_wandb = log_to_wandb
        self.flushed = False

    def flush(self) -> None:
        from components.ranker import resolve_distribution_plots
        resolve_distribution_plots(self.scored_hypotheses)
        resolve_distribution_plots(self.scored_groundtruth)
        if self.log_to_wandb:
            wandb.log({"scored hypotheses": wandb.Table(dataframe=pd.DataFrame(self.scored_hypotheses))})
            wandb.log({"scored groundtruth": wandb.Table(dataframe=pd.DataFrame(self.scored_groundtruth))})
        self.flushed = True


def rank(
    args: Dict,
    hypotheses: List[str],
    dataset1: List[Dict],
    dataset2: List[Dict],
    group_names: List[str],
    plots: str = "thread",
) -> Tuple[List[str], DeferredRankTables]:
    """`plots`: "thread" renders the figures on the ranker's background thread (the sequential run, flushed after the
    judge); "store" draws nothing and leaves the score vectors on the rows for the sweep driver's render stage."""
    # context_mode and context_mode_is_benchmark_patch: for a ranker that captions the images (LLMRanker), as for the proposer
    ranker_args = args["ranker"] | args["hostnames"] | {"context_mode": args.get("context_mode", "no_context"),
                                                        "context_mode_is_benchmark_patch": args.get("context_mode_is_benchmark_patch", True)}
    # The arm's ranker keys for this run's mode (ranker_modes; {} in single mode). ranker.multi_redundancy is a multi-mode
    # key: set anywhere else (or on a ranker without the greedy re-ranking) it is refused.
    difference_mode = args.get(DM.MODE_KEY, "single")
    ranker_args.update(DM.ranker_mode_overrides(args, difference_mode))
    redundancy = ranker_args.get(MULTI_REDUNDANCY_KEY)
    if redundancy is not None and difference_mode != "multi":
        raise ValueError(f"ranker.{MULTI_REDUNDANCY_KEY}={redundancy!r} is set in {difference_mode} mode: it re-orders the list for "
                         f"multiple differences only -- set it in the arm's {DM.RANKER_MODES_KEY}.multi block")
    # The "no difference" decision is made after the run (tools/null_eval.py), never by a q-value cut during it
    if NULL_FDR_Q_KEY in ranker_args:
        raise ValueError(f"ranker.{NULL_FDR_Q_KEY} is not supported: no arm answers 'no difference' during the run; the ranker "
                         "logs BH and Storey q-values of its Welch and Mann-Whitney tests and tools/null_eval.py decides after the "
                         f"run -- remove the key from the arm's {DM.RANKER_MODES_KEY}.null block")
    # Patch-variant views: the items arrive as the proposer's view (propose() returned them, here or through the sweep driver's result
    # store); the ranker gets its own view of the same objects, in the same order. Mixed states are refused.
    carries_views = any(PV.ITEM_RANKER_PATH in it for it in list(dataset1) + list(dataset2))
    if args.get("stage_views"):
        ranker_args["context_mode"] = args["stage_views"]["ranker"]["context_mode"]
        ranker_args["context_mode_is_benchmark_patch"] = True
        dataset1, dataset2 = PV.ranker_view_items(dataset1), PV.ranker_view_items(dataset2)
    elif carries_views:
        raise ValueError("the datasets carry stage views but this run's config has none (views:) -- they were proposed "
                         "under a different config")

    # A truncated proposer output is tolerable ONLY when something downstream re-sorts the
    # candidates. NullRanker does not -- it preserves the model's own order, so that order IS the
    # ranking and a cut list is directly wrong, not merely shorter. Refuse the combination rather
    # than let an arm inherit `allow_truncated` from a copied config.
    #
    # Scope: this key governs the HYPOTHESIS LIST only. components/proposer.py maps it to
    # get_vlm_output's on_truncation="partial". Captions are not an arm's choice: caption_dataset
    # always passes on_truncation="drop", so a runaway caption is discarded rather than kept.
    if args.get("proposer", {}).get("allow_truncated") and ranker_args["method"] == "NullRanker":
        raise ValueError(
            "proposer.allow_truncated=True is not allowed with ranker.method=NullRanker: "
            "NullRanker preserves the proposer's own ordering, so a truncated hypothesis list "
            "silently becomes a wrong ranking rather than a shorter one. Use a ranker that "
            "re-sorts (e.g. CLIPRanker), or leave allow_truncated unset and fix the runaway."
        )
    # The distribution figures are rendered off the critical path and the two scored tables are logged by
    # DeferredRankTables.flush() after the judge -- see that class. Nothing between here and there reads them.
    ranker_args["defer_plots"] = "store" if plots == "store" else True
    ranker = _resolve_class(ranker_args["method"])(ranker_args, ranker_args["rng"])

    scored_hypotheses = ranker.rerank_hypotheses(hypotheses, dataset1, dataset2)
    if redundancy is not None:   # multi mode only (checked above); before the ground-truth call replaces the text embeddings
        if not hasattr(ranker, "redundancy_rerank"):
            raise ValueError(f"ranker.{MULTI_REDUNDANCY_KEY} needs a ranker with text embeddings (CLIPRanker), got {ranker_args['method']}")
        scored_hypotheses = ranker.redundancy_rerank(scored_hypotheses)
    if args["wandb"]:
        for i in range(min(5, len(scored_hypotheses))):
            wandb.summary[f"top_{i + 1}_difference"] = scored_hypotheses[i].get(
                "hypothesis", "no hypothesis"
            ).replace('"', "")
            wandb.summary[f"top_{i + 1}_score"] = scored_hypotheses[i].get("auroc", "no auroc")

    scored_groundtruth = ranker.rerank_hypotheses(
        group_names,
        dataset1,
        dataset2,
    )
    deferred = DeferredRankTables(scored_hypotheses, scored_groundtruth, log_to_wandb=bool(args["wandb"]))
    ranked = [hypothesis["hypothesis"] for hypothesis in scored_hypotheses]
    # Every CLIP-ranker run logs its null statistics -- per test (Welch on the mean, Mann-Whitney) the number
    # of hypotheses, both Storey pi0 estimates and the smallest BH / Storey / Storey+1 q -- in EVERY mode; the per-hypothesis p- and
    # q-values are on the scored rows (rank.json). Nothing is cut: tools/null_eval.py decides "no difference" after the run.
    if ranker_args["method"] == "CLIPRanker":
        summaries = NS.clip_summaries(scored_hypotheses)
        if summaries is not None:
            print("[ranker] null statistics: " + "; ".join(
                f"{t}: m={s['m']} pi0={s['pi0_storey']:.2f}/{s['pi0_storey1']:.2f} min q bh={s['min_q_bh']:.3g} "
                f"storey={s['min_q_storey']:.3g} storey1={s['min_q_storey1']:.3g}" for t, s in summaries.items()), flush=True)
            if args["wandb"]:
                for t, s in summaries.items():
                    for k, v in s.items():
                        wandb.summary[f"null_stats/{t}/{k}"] = v
    return ranked, deferred


def evaluate(args: Dict, ranked_hypotheses: List[str], group_names: List[str], manual_labels = None,
             scored_rows: Optional[List[Dict]] = None) -> Dict:
    evaluator_args = args["evaluator"] | args["hostnames"] | {"context_mode": args.get("context_mode", "no_context")}
    # Evaluators may read `data` (the ground truth); proposers must not -- the asymmetry is deliberate.
    evaluator_args["run_meta"] = _run_meta(args)

    evaluator = _resolve_class(evaluator_args["method"])(evaluator_args)
    difference_mode = args.get(DM.MODE_KEY, "single")
    if difference_mode != "single":
        # null / multi mode (components/difference_modes.py): the LLM judge with the mode's scoring. An
        # empty list is an ANSWER here ("no difference" / "found nothing"), scored, never NaN, so the EMPTY CANDIDATE LIST
        # marker below (which means "every metric NaN") is not printed.
        if evaluator_args["method"] != "LLMEvaluator" or manual_labels is not None:
            raise ValueError(f"difference_mode {difference_mode!r} is defined for evaluator.method LLMEvaluator only (got "
                             f"{evaluator_args['method']!r}{', with manual labels' if manual_labels is not None else ''})")
        if difference_mode == "null":
            # On a comparison config the judge sees the union of every rule's significant top n (and the unfiltered top n),
            # read from the ranker's scored rows (rank order = ranked_hypotheses); rows without q-values (a self-answering
            # approach) or no rows: the unfiltered top n.
            judge_idx = None
            if scored_rows is not None:
                if [r.get("hypothesis") for r in scored_rows] != list(ranked_hypotheses):
                    raise ValueError("null mode: the scored rows are not the ranked hypotheses in rank order")
                judge_idx = NS.judge_indices(scored_rows, evaluator_args["n_hypotheses"])
            metrics, evaluated_hypotheses = evaluator.evaluate_null(ranked_hypotheses, group_names[0], group_names[1], args["data"],
                                                                    judge_indices=judge_idx)
        else:
            metrics, evaluated_hypotheses = evaluator.evaluate_multi(ranked_hypotheses, group_names[1], args["data"])
        if len(ranked_hypotheses) == 0:
            print(f"[difference_mode] {difference_mode}: empty hypothesis list, scored "
                  + ("as the no-difference answer" if difference_mode == "null" else "0 (nothing found)"))
    else:
        evaluate_args = (
            ranked_hypotheses,
            group_names[0],
            group_names[1],
        )
        if manual_labels is not None:
            evaluate_args = evaluate_args + (manual_labels,)
        metrics, evaluated_hypotheses = evaluator.evaluate(*evaluate_args)
        if len(ranked_hypotheses) == 0:
            # Printed here, once per run, so a log scan can count the runs with an empty list.
            print(EMPTY_CANDIDATE_MARKER)

    if args["wandb"] and evaluator_args["method"] != "NullEvaluator":
        table_evaluated_hypotheses = wandb.Table(
            dataframe=pd.DataFrame(evaluated_hypotheses)
        )
        wandb.log({"evaluated hypotheses": table_evaluated_hypotheses})
        wandb.log(metrics)
    return metrics


def prepare_run(config: str, base_config: str, hostnames: Dict, context_mode: Optional[str] = None,
                ignore_missing_images: bool = False, accumulation_file_path: Optional[str] = None,
                trust_store: bool = False) -> Tuple[Dict, str]:
    """Everything main() does before wandb and the data: the merged config, context mode, the benchmark checks,
    the hostnames and the evaluator preflight. Shared with the sweep driver's worker (sweeps/sweep_worker.py), which
    runs the stages below in its own process, possibly one stage per job. Returns (args, cfg_path)."""
    args = load_config(config, base_config)
    # cfg_path is the path that encodes how this config's image patches were actually prepared on
    # disk (see resolve_context_mode). Sweep scripts set data["cfg_path"] explicitly to the original
    # (pre-flattening) benchmark config path; for a direct `main.py --config ...` run, the --config
    # path itself already carries this information, so it's used as the default.
    cfg_path = args.get("cfg_path") or config
    args["context_mode"] = resolve_context_mode(context_mode, args.pop("_context_mode_explicit_in_yaml"), args["context_mode"], cfg_path)
    # Before any work: the config tree and the data tree must be the same benchmark version.
    # A judge-only job on a machine that holds the repo and the result store but not the benchmark tree trusts the
    # store (the driver sets AD_DIFF_TRUST_STORE=1 for its workers under --trust-store); both checks need the tree.
    trusted = trust_store or os.environ.get("AD_DIFF_TRUST_STORE") == "1"
    if not trusted:
        check_benchmark_version(args, data_dir, cfg_path)
    if not trusted:
        check_benchmark_tree_pairing(args, data_dir, cfg_path)
    # Whether cfg_path matches the benchmark's own patch-extraction naming convention (see
    # infer_context_mode_from_path) -- i.e. whether we structurally *know* this run's images are
    # the benchmark's own object-centered crops, as opposed to context_mode merely being asserted.
    # Used to pick CAPTIONING_PROMPT's "full_image" vs. "<context_mode>_patch" entry.
    args["context_mode_is_benchmark_patch"] = infer_context_mode_from_path(cfg_path) is not None
    check_patch_variant(args, cfg_path)
    # the evaluation mode: checked against the config's sub-split and the arm's difference_modes
    args[DM.MODE_KEY] = DM.resolve_difference_mode(args)
    check_null_difference_run(args)          # no-difference configs: null mode only, the dilution null's seed
    resolve_stage_views(args)
    args["ignore_missing_images"] = ignore_missing_images
    args["hostnames"] = dict(hostnames)
    if accumulation_file_path is not None:
        args["evaluator"]["stats_accumulation_file_path"] = accumulation_file_path
    # Resolve the evaluator class (and run its optional `preflight(args)` classmethod, which none of the
    # evaluators here defines) BEFORE wandb, the RNG spawn and load_data: a typo'd class name should cost
    # zero seconds of proposer budget and create no wandb run.
    preflight = getattr(_resolve_class(args["evaluator"]["method"]), "preflight", None)
    if preflight is not None:
        preflight(args)
    return args, cfg_path


def check_patch_variant(args: Dict, cfg_path: str) -> None:
    """The variant a config declares (data.patch_variant) must be the one its manifests and its directory say.

    The manifests are checked by patch_views.config_patch_variant; the directory through context_mode, which
    resolve_context_mode inferred from the config path -- a config that declares a variant whose prompt register is
    not the one its directory encodes was copied or generated wrongly, and would describe its patches wrongly to the
    proposer. No-op for configs without data.patch_variant (v0.1 trees, web, the three v0.1 CLIP-filtered trees)."""
    own = PV.config_patch_variant(args.get("data") or {})
    if own is None:
        return
    want = PV.variant(own).context_mode
    if args.get("context_mode") != want:
        raise ValueError(f"config {cfg_path} declares data.patch_variant={own!r} (prompt register {want!r}), but its "
                         f"context_mode resolved to {args.get('context_mode')!r} (from its path or an explicit setting)")


def resolve_stage_views(args: Dict) -> None:
    """Patch-variant views: `views.proposer` / `views.ranker` of the arm config -> args["stage_views"].

    A view shows one stage another variant of exactly the objects the run sampled from its own config
    (components/patch_views.py): the ranker can embed, say, centred patches without a painted box while the proposer
    is shown the red-box patches -- a contrastive model cannot read a painted box, a generative one can -- and the
    proposer can be given the full frame or an unmarked crop plus the object's bounding box as coordinates.
    Sampling is untouched (load_data samples the config's own manifests exactly as without views); propose() swaps
    each sampled item for its view, rank() for the ranker's, both by object identity, never by position.

    Fail-fast on everything a view cannot mean: a config without data.patch_variant, a ranker view under NullRanker (it never looks at
    an image), coordinates for a proposer whose prompts have no place for one box per image. Absent or all-default
    views leave args untouched (no key is added)."""
    views = args.get("views")
    if not views:
        return
    if not isinstance(views, dict) or set(views) - set(PV.STAGES):
        raise ValueError(f"views must be a mapping with keys from {PV.STAGES}, got {views!r}")
    data = args.get("data") or {}
    if "json" not in str(data.get("mode", "")).lower():
        raise ValueError(f"views need a jsons-mode config with data.patch_variant (annotation-filtered, or a CLIP-filtered tree of "
                         f"v0.8.1); data.mode is {data.get('mode')!r}")
    own = PV.config_patch_variant(data)
    sv = {st: PV.resolve_stage_view(st, views.get(st), own) for st in PV.STAGES}
    if all(v.is_default for v in sv.values()):
        return
    if not sv["ranker"].is_default and args.get("ranker", {}).get("method") == "NullRanker":
        raise ValueError("views.ranker is set, but ranker.method is NullRanker, which never looks at an image -- a "
                         "ranker view is meaningful only for a ranker that scores images (two-stage arms)")
    if sv["proposer"].bbox_coordinates and args.get("proposer", {}).get("method") not in PV.COORDINATE_PROPOSERS:
        raise ValueError(f"views.proposer.bbox_coordinates: proposer {args.get('proposer', {}).get('method')!r} cannot "
                         f"take one box per image; supported: {PV.COORDINATE_PROPOSERS}")
    if sv["proposer"].paint_bbox and args.get("proposer", {}).get("method") not in PV.PAINT_PROPOSERS:
        raise ValueError(f"views.proposer.paint_bbox: proposer {args.get('proposer', {}).get('method')!r} cannot paint one box "
                         f"per image; supported: {PV.PAINT_PROPOSERS}")
    # "paint_bbox" only when set, so the recorded metadata of every unpainted view keeps its shape.
    args["stage_views"] = {st: {"patch_variant": v.patch_variant, "bbox_coordinates": v.bbox_coordinates,
                                "context_mode": v.context_mode, "is_default": v.is_default,
                                **({"paint_bbox": True} if v.paint_bbox else {})} for st, v in sv.items()}
    print(f"[views] config's own patches: {own} ({args.get('context_mode')}); "
          + "; ".join(f"{st}: {d['patch_variant']}" + (f" + bbox coordinates ({d['bbox_coordinates']})" if d["bbox_coordinates"] else "")
                      + (" + painted bbox" if d.get("paint_bbox") else "")
                      + f" -> {d['context_mode']}" + (" (own)" if d["is_default"] else "") for st, d in args["stage_views"].items()),
          flush=True)


def apply_stage_views(args: Dict, dataset1: List[Dict], dataset2: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
    """load_data()'s items -> the proposer's view (each item also carrying the ranker's), see resolve_stage_views."""
    sv = args["stage_views"]
    data = args["data"]
    own = data["patch_variant"]
    root = os.path.abspath(data_dir)
    prop, rnk = sv["proposer"], sv["ranker"]
    needs_bbox = bool(prop["bbox_coordinates"]) or bool(prop.get("paint_bbox"))   # the box in the text, or painted in
    prop_res = (PV.ViewResolver(root, data, prop["patch_variant"])
                if prop["patch_variant"] != own or needs_bbox else None)
    rank_res = PV.ViewResolver(root, data, rnk["patch_variant"]) if rnk["patch_variant"] != own else None
    out = [PV.stage_view_items(d, root, needs_bbox, prop_res, rank_res) for d in (dataset1, dataset2)]
    for name, d in zip(("group 1", "group 2"), out):
        if d:
            it = d[0]
            print(f"[views] {name}: {len(d)} items, e.g. {it[PV.ITEM_OBJECT]} -> proposer {os.path.relpath(it['path'], root)}"
                  + (f" bbox {it[PV.ITEM_BBOX]} in {it[PV.ITEM_IMAGE_SIZE]}" if PV.ITEM_BBOX in it else "")
                  + f", ranker {os.path.relpath(it[PV.ITEM_RANKER_PATH], root)}", flush=True)
    return out[0], out[1]


def seed_rngs(args: Dict) -> None:
    """The four per-stage generators (proposer, ranker, evaluator, data) from the config's seed. Each stage uses
    only its own, so a process that runs one stage (sweeps/sweep_worker.py, phased mode) reproduces the sequential
    run by calling this and nothing else. Guarantees proper statistically independent runs, see
    https://numpy.org/doc/2.1/reference/random/parallel.html#sequence-of-integer-seeds"""
    seed_sequence = random.SeedSequence() if args.get("root_seed", None) is None else random.SeedSequence([args.get("comparison_count_for_rng", 0), args["root_seed"]])
    args["proposer"]["rng"], args["ranker"]["rng"], args["evaluator"]["rng"], args["data"]["rng"] = [random.Generator(random.Philox(s)) for s in seed_sequence.spawn(4)]


@click.command()
@click.option("--config", help="config file")
@click.option("--base-config", default=DEFAULT_BASE_CONFIG, show_default=True, help="Algorithm/'arm' config that the --config file is merged on top of, replacing configs/base.yaml. Use it to run several methods against the same benchmark configs from one checkout (e.g. configs/arms/single_stage_image_based.yaml) instead of editing configs/base.yaml in place or keeping one clone per method. The file must be a COMPLETE base config, not a fragment.")
@click.option("--clip-hostname", default="localhost", help="CLIP server hostname")
@click.option("--vlm-hostname", default="localhost", help="VLM server hostname")
@click.option("--proposer-llm-hostname", default="localhost", help="LLM for proposer server hostname")
@click.option("--eval-llm-hostname", default="localhost", help="LLM for evaluator server hostname")
@click.option("--accumulation-file-path", default=None, help="File path to accumulate stats across multiple runs, requires import_ranked_hypotheses_file to be set in config to load labeled hypotheses")
@click.option("--context-mode", default=None, help="Override context_mode, one of 'no_context', 'red_bbox', 'centered' (and, for the v0.8.1 patch variants, 'centered_red_bbox', 'clipped'). Usually not needed: for configs under configs/metadata_filtered or configs/clip_filtered, context_mode is inferred automatically from the config path (see infer_context_mode_from_path) and cross-checked against this override if both are given.")
@click.option("--ignore-missing-images", is_flag=True, default=False, help="By default, a jsons-mode manifest listing patch files that don't exist on disk (e.g. an incomplete extraction) raises MissingImagesError rather than silently continuing on a partial dataset. Pass this flag to instead warn and sample only from the files that actually exist.")
def main(config, base_config, clip_hostname, vlm_hostname, proposer_llm_hostname, eval_llm_hostname, accumulation_file_path, context_mode, ignore_missing_images):
    timer = _StageTimer()
    logging.info("Loading config...")
    args, cfg_path = prepare_run(config, base_config,
                                 hostnames={"clip_hostname": clip_hostname, "vlm_hostname": vlm_hostname,
                                            "proposer_llm_hostname": proposer_llm_hostname, "eval_llm_hostname": eval_llm_hostname},
                                 context_mode=context_mode, ignore_missing_images=ignore_missing_images,
                                 accumulation_file_path=accumulation_file_path)

    if args["wandb"]:
        init_wandb(args, cfg_path)

    seed_rngs(args)

    # print(args)

    logging.info("Loading data...")
    try:
        dataset1, dataset2, group_names = load_data(args)
    except TooFewImagesError as e:
        logging.error(f"TooFewImagesError: {e}")
        sys.exit(3)
    except MissingImagesError as e:
        logging.error(f"MissingImagesError: {e}")
        sys.exit(4)
    # print(dataset1, dataset2, group_names)

    timer.stage("load")
    logging.info("Proposing hypotheses...")
    # propose() may return dataset1/dataset2 capped down from what load_data() produced (for
    # proposers that aren't a SamplingProposer) -- use *these*, not the pre-capping originals, so
    # rank() always scores against exactly the images the proposer actually saw.
    hypotheses, dataset1, dataset2 = propose(args, dataset1, dataset2)
    # print(hypotheses)

    timer.stage("propose")

    deferred_tables = None
    if accumulation_file_path is None:
        logging.info("Ranking hypotheses...")
        ranked_hypotheses, deferred_tables = rank(args, hypotheses, dataset1, dataset2, group_names)
        manual_labels = None
        # print(ranked_hypotheses)
    else:
        with open(args["import_ranked_hypotheses_file"], "r") as f:
            filtered_entries = [l for l in (json.loads(line) for line in f) if l["group_a"] == group_names[0] and l["group_b"] == group_names[1]]
            ranked_hypotheses = [entry["hypothesis"] for entry in filtered_entries]
            manual_labels = [entry.get("manual_label", None) for entry in filtered_entries]
            if all(l is None for l in manual_labels):
                print("no labeled hypotheses in image set pair, exiting")
                sys.exit(1)

    timer.stage("rank")

    logging.info("Evaluating hypotheses...")
    metrics = evaluate(args, ranked_hypotheses, group_names, manual_labels=manual_labels,
                       scored_rows=deferred_tables.scored_hypotheses if deferred_tables is not None else None)
    timer.stage("evaluate")
    if deferred_tables is not None:
        deferred_tables.flush()   # waits for the figures still rendering, then logs the two scored tables
    timer.stage("plots")
    timer.finish(args, len(dataset1), len(dataset2))
    # print(metrics)


if __name__ == "__main__":
    main()
