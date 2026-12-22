"""Sweep specs and config enumeration for the sweep driver (sweeps/sweep_driver.py).

Produces the SAME ordered config list, the same `comparison_count_for_rng` index (= seed), the same flattened per-run
YAML files (same file names, same content) and the same wandb group names as the sequential scripts
sweeps/sweep_ad_datasets.py and sweeps/sweep_pairedimagesets.py. Keep the three in step.

Paths in a spec: a relative `bench_root` or `rng_base_bench_root` of an `ad_datasets` spec is relative to the benchmark
config directory (data_dir.json's `config_dir`; null = <repo>/configs, as main.py resolves it); a relative `bench_root`
of a `pairedimagesets` spec is relative to the repository root (e.g. data/pairedimagesets/AD-Diff_Bench). Absolute
paths are used as they are.
"""
from __future__ import annotations

import dataclasses
import datetime
import glob
import json
import os
import pathlib
import random as rnd
import re
import string
from typing import Sequence, Dict, List, Optional, Tuple

import yaml

from components import difference_modes as DM
from components.sub_splits import refuse_mixed_sub_splits

KINDS = ("ad_datasets", "pairedimagesets")
_KEY_BAD = re.compile(r"[^A-Za-z0-9._=+-]")
REPO = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))

#: Optional keys of a web-split jsonl line that are forwarded into the generated `data:` block: the no-difference
#: sub-splits' fields. Without them a null item would arrive as an
#: ordinary pair naming one set twice, and a comparison item as its base item.
FORWARDED_LINE_KEYS = ("null_difference", "null_construction")

#: Line keys that are known and deliberately NOT forwarded: the ones the sweep reads itself (set1 / set2 / difference /
#: category) and release metadata no run reads (image lists and URLs, the null items' provenance null_of). Any other key
#: is refused by check_line_keys, so a field a later benchmark release adds cannot be dropped on the way to main.py.
UNFORWARDED_LINE_KEYS = ("set1", "set2", "difference", "category", "null_of",
                         "set1_images", "set2_images", "set1_images_url", "set2_images_url", "set1_pages_url", "set2_pages_url")


def benchmark_config_dir() -> str:
    """data_dir.json's `config_dir` as main.py resolves it: null -> <repo>/configs, `~` expanded. A relative value is
    taken relative to the repository root, the working directory of the driver and of every main.py run."""
    with open(os.path.join(REPO, "data_dir.json")) as f:
        cd = json.load(f)["config_dir"]
    if not cd:
        return os.path.join(REPO, "configs")
    cd = os.path.expanduser(cd)
    return cd if os.path.isabs(cd) else os.path.join(REPO, cd)


def resolve_bench_path(kind: str, path: Optional[str]) -> Optional[str]:
    """A spec's bench_root / rng_base_bench_root as the sweep uses it (module docstring). An absolute path is returned
    unchanged; a relative `ad_datasets` path is joined to benchmark_config_dir(); a relative `pairedimagesets` path stays
    relative to the repository root (the driver runs there)."""
    if path is None or os.path.isabs(path):
        return path
    if kind == "ad_datasets":
        return os.path.normpath(os.path.join(benchmark_config_dir(), path))
    return path


def check_line_keys(items: Sequence[Tuple[str, Dict]]) -> None:
    """Refuse a web-split benchmark whose lines carry a key that is neither forwarded nor known to be unforwarded.
    `items` = one (label, jsonl item) per line. Raises naming the first offending lines."""
    known = set(FORWARDED_LINE_KEYS) | set(UNFORWARDED_LINE_KEYS)
    bad = [(label, sorted(set(item) - known)) for label, item in items if set(item) - known]
    if bad:
        raise ValueError(f"{len(bad)} benchmark line(s) carry keys this sweep neither forwards to main.py nor knows to ignore "
                         f"(sweeps/sweep_enum.py FORWARDED_LINE_KEYS / UNFORWARDED_LINE_KEYS); dropping them could run "
                         f"another benchmark than the one written (e.g. a no-difference item as an ordinary pair): "
                         + "; ".join(f"{label}: {keys}" for label, keys in bad[:5]) + (" ..." if len(bad) > 5 else ""))


def deep_merge(base: Optional[Dict], override: Optional[Dict]) -> Dict:
    """`override` wins at every depth; mappings merge, everything else is replaced (what OmegaConf.merge does to these
    shapes, i.e. what main.load_config does to an arm and a run config)."""
    out = dict(base or {})
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_override(path: Optional[str]) -> Optional[Dict]:
    """The driver's `--evaluator-override <yaml>` (an extra judge): an evaluator block, optionally wrapped in a top-level
    `evaluator:` key, that REPLACES the per-run `evaluator:` block; the arm's evaluator keys still merge underneath."""
    if not path:
        return None
    if not os.path.exists(path):
        raise SystemExit(f"--evaluator-override {path}: file not found (cwd {os.getcwd()})")
    with open(path) as f:
        blob = yaml.safe_load(f) or {}
    if isinstance(blob, dict) and set(blob) == {"evaluator"}:
        blob = blob["evaluator"]
    if not isinstance(blob, dict) or "method" not in blob:
        raise SystemExit(f"--evaluator-override {path}: expected an evaluator block with a `method:` "
                         f"key (optionally wrapped in a top-level `evaluator:`), got {blob!r}")
    print(f"Applying evaluator override: {path} -> method={blob.get('method')}")
    return blob


@dataclasses.dataclass
class SweepSpec:
    kind: str
    run_name: str
    bench_root: str
    base_config: str
    root_seed: int
    purity: float = 1.0
    concentration: float = 1.0                 # ad_datasets only
    project_name: Optional[str] = None         # ad_datasets: wandb project; pairedimagesets: the benchmark (csv) name
    context_mode: Optional[str] = None         # pairedimagesets: "no_context" (what the script passes to main.py)
    key: Optional[str] = None                  # store directory; default slug(run_name)
    expected: Optional[int] = None             # declared config count, checked against the enumeration
    no_abort_on_skipped: bool = False
    ignore_missing_images: bool = False
    indices: Optional[List[int]] = None        # run only these indices of the FULL sorted enumeration (same seeds)
    limit: Optional[int] = None                # run only the first `limit` indices (ignored when `indices` is set)
    rng_base_bench_root: Optional[str] = None  # ad_datasets dilution nulls only: the base sweep's bench_root
    difference_mode: Optional[str] = None      # single | null | multi (components/difference_modes.py); default: the sub-split's
    spec_path: Optional[str] = None

    @classmethod
    def load(cls, path: str, check_data: bool = True) -> "SweepSpec":
        """`check_data=False` (the driver's --trust-store): the benchmark csv need not exist on this machine."""
        d = yaml.safe_load(open(path)) or {}
        if "difference_mode" in d and d["difference_mode"] is None:
            raise ValueError(f'{path}: difference_mode is YAML null -- a bare `null` is YAML\'s null value, not the mode; write difference_mode: "null"')
        unknown = set(d) - {f.name for f in dataclasses.fields(cls)}
        if unknown:
            raise ValueError(f"{path}: unknown sweep spec keys {sorted(unknown)}")
        spec = cls(spec_path=path, **d)
        if spec.kind not in KINDS:
            raise ValueError(f"{path}: kind must be one of {KINDS}, got {spec.kind!r}")
        for f in ("run_name", "bench_root", "base_config", "root_seed"):
            if getattr(spec, f) in (None, ""):
                raise ValueError(f"{path}: sweep spec needs `{f}`")
        if int(spec.root_seed) < 1000:
            raise ValueError("entropy should be a large integer")   # the scripts' rule
        spec.root_seed = int(spec.root_seed)
        if spec.project_name is None:
            spec.project_name = "ad_datasets" if spec.kind == "ad_datasets" else "AD-Diff_Bench"
        if spec.kind == "pairedimagesets" and spec.context_mode is None:
            spec.context_mode = "no_context"
        if not os.path.exists(spec.base_config):
            raise FileNotFoundError(f"base config not found: {spec.base_config} (cwd {os.getcwd()})")
        if spec.kind == "pairedimagesets" and check_data:
            # A web-split run reads f"{data.root}/{data.name}.csv" (main.load_data) with data.root from the arm and
            # data.name = project_name: checked here, so the driver refuses the spec before any config runs.
            data = (yaml.safe_load(open(spec.base_config)) or {}).get("data") or {}
            csv_path = f"{data.get('root')}/{spec.project_name}.csv"   # exactly how main.load_data builds it
            if data.get("root") is None or not os.path.exists(csv_path):
                raise FileNotFoundError(
                    f"{path}: a pairedimagesets run reads <data.root of the arm>/<project_name>.csv and {csv_path} does not "
                    f"exist (base config {spec.base_config}, cwd {os.getcwd()}). project_name names the benchmark csv: the "
                    f"default 'AD-Diff_Bench' with data.root ./data/pairedimagesets/ reads data/pairedimagesets/AD-Diff_Bench.csv.")
        if spec.indices is not None:
            spec.indices = sorted({int(i) for i in spec.indices})
            if not spec.indices or spec.indices[0] < 0:
                raise ValueError(f"{path}: `indices` must be a non-empty list of non-negative ints")
        if spec.limit is not None and int(spec.limit) <= 0:
            raise ValueError(f"{path}: `limit` must be a positive int")
        if spec.difference_mode is not None and spec.difference_mode not in DM.MODES:
            raise ValueError(f"{path}: difference_mode must be one of {DM.MODES}, got {spec.difference_mode!r}")
        if spec.rng_base_bench_root is not None and (spec.kind != "ad_datasets" or not isinstance(spec.rng_base_bench_root, str)
                                                     or not spec.rng_base_bench_root):
            raise ValueError(f"{path}: `rng_base_bench_root` is a path, for an ad_datasets sweep of dilution nulls only "
                             f"(got {spec.rng_base_bench_root!r}, kind {spec.kind})")
        spec.bench_root = resolve_bench_path(spec.kind, spec.bench_root)
        spec.rng_base_bench_root = resolve_bench_path(spec.kind, spec.rng_base_bench_root)
        return spec


def selected_indices(spec: SweepSpec, n_configs: int) -> List[int]:
    """The indices this spec runs: `indices`, else the first `limit`, else all. Indices are positions in the FULL
    sorted enumeration, so a selected config keeps the seed it has in a full sweep (comparability with past runs)."""
    if spec.indices is not None:
        bad = [i for i in spec.indices if i >= n_configs]
        if bad:
            raise ValueError(f"sweep {spec.run_name!r}: indices {bad} are beyond the {n_configs} enumerated configs")
        return list(spec.indices)
    if spec.limit is not None:
        return list(range(min(int(spec.limit), n_configs)))
    return list(range(n_configs))


def slug(name: str) -> str:
    """A store key: [A-Za-z0-9][A-Za-z0-9._=+-]*."""
    s = _KEY_BAD.sub("-", name.strip())
    s = re.sub(r"-{2,}", "-", s).strip("-").lstrip("._=+")
    if not s:
        raise ValueError(f"cannot derive a key from {name!r}")
    return s


def sweep_key(spec: SweepSpec) -> str:
    key = spec.key or slug(spec.run_name)
    if slug(key) != key or "/" in key:
        raise ValueError(f"sweep key {key!r} must match [A-Za-z0-9][A-Za-z0-9._=+-]*")
    return key


def new_sweep_name(spec: SweepSpec) -> str:
    """The wandb group name, formed exactly as the scripts form it on a fresh start."""
    run_name = spec.run_name
    ts = datetime.datetime.now().strftime("%y_%m_%d-%H_%M_%S")
    if spec.kind == "ad_datasets":
        if run_name is not None and len(run_name) > 107:
            run_name = run_name[-107:]
        return f"{run_name}_{ts}-{''.join(rnd.choices(string.ascii_lowercase + string.ascii_uppercase + string.digits, k=2))}"
    if run_name is not None and len(run_name) > 118:
        raise ValueError("run_name must be at most 118 characters to fit within wandb group name limit (so that the timestamp can be appended)")
    return f"{run_name}_{ts}"


def start_lines(spec: SweepSpec, sweep_name: str, continuing_from: Optional[int]) -> List[str]:
    """The sweep's start lines, worded as the scripts word them."""
    if continuing_from is not None:
        if spec.kind == "ad_datasets":
            return [f'Continuing sweep "{sweep_name}" from index {continuing_from} over {spec.bench_root} with purity {spec.purity} and concentration {spec.concentration}']
        return [f'Continuing sweep "{sweep_name}" from index {continuing_from} over {spec.bench_root} with purity {spec.purity}']
    return [f'Starting sweep "{sweep_name}" over {spec.bench_root} with purity {spec.purity}',
            f"Using root seed: {spec.root_seed}. To reproduce this run, set root_seed to this value."]


# ---- enumeration ---------------------------------------------------------------------------------------------------
def _ad_yaml_list(bench_root: str):
    """-> (number of YAMLs found, the sorted YAMLs deduplicated by real path): an ad_datasets sweep's order, whose
    position is each config's comparison_count_for_rng (sweep_ad_datasets.py's order; keep the two in step)."""
    yaml_list = glob.glob(f"{bench_root}/**/*.yaml", recursive=True)
    seen, deduped = set(), []
    for y in sorted(yaml_list):
        real = os.path.realpath(y)
        if real not in seen:
            seen.add(real)
            deduped.append(y)
    return len(yaml_list), deduped


# Dilution nulls (docs/sweep_driver.md): the data keys in which a dilution null may
# differ from its base config -- its null fields and the phrases. Every other data key must be equal.
DILUTION_NULL_OWN_KEYS = ("null_difference", "null_construction", "dilution_null",
                          "group1", "group2", "group1_parts", "group2_parts", "difference")


def _configs_dir(bench_root: str) -> str:
    """The benchmark config directory a dilution null names its base config relative to: benchmark_config_dir() when the
    bench root lies under it, else the nearest `configs/` directory above the bench root."""
    p = os.path.abspath(bench_root)
    cd = os.path.abspath(benchmark_config_dir())
    if p == cd or p.startswith(cd + os.sep):
        return cd
    while os.path.basename(p) != "configs":
        parent = os.path.dirname(p)
        if parent == p:
            raise ValueError(f"rng_base_bench_root {bench_root!r} lies neither under the benchmark config directory {cd} nor "
                             "under any `configs/` directory: a dilution null names its base config relative to the "
                             "benchmark version's configs/")
        p = parent
    return p


def _resolve_rng_base(spec: SweepSpec, deduped: List[str], loaded: Dict[str, Dict], entries: List[Dict]) -> None:
    """Seed each dilution null with its base run's position (docs/sweep_driver.md).

    A dilution null (data.dilution_null.base_config = its base config, relative to the benchmark config directory)
    replays its base run, so it must draw with the base run's seed: comparison_count_for_rng = the base config's position
    in the enumeration of `rng_base_bench_root`, the base sweep's bench_root (the base sweep's root_seed is the spec's to
    match). Sets entry["rng_index"] and entry["rng_base"] = {bench_root, base_config, index}, which write_flat_config
    writes as comparison_count_for_rng and the top-level marker main.check_null_difference_run requires. The entry's own
    index still names its flattened file, wandb group and store entry.

    Fails fast when: a dilution-null tree has no rng_base_bench_root, or a spec names one for configs without the key;
    a tree mixes dilution nulls with other configs; a base config is not in the base enumeration; two nulls name one
    base; a null's data block differs from its base's in anything but DILUTION_NULL_OWN_KEYS."""
    keyed = {cfg: (loaded[cfg].get("data") or {}).get("dilution_null") for cfg in deduped}
    n_keyed = sum(v is not None for v in keyed.values())
    if n_keyed == 0:
        if spec.rng_base_bench_root is not None:
            raise ValueError(f"sweep {spec.run_name!r}: rng_base_bench_root is set, but no config under {spec.bench_root} is a "
                             "dilution null (data.dilution_null); drop the key or fix the bench_root")
        return
    if n_keyed != len(deduped):
        raise ValueError(f"sweep {spec.run_name!r}: {n_keyed} of the {len(deduped)} configs under {spec.bench_root} are dilution "
                         "nulls (data.dilution_null): sweep a dilution-null tree on its own, it is seeded by its base sweep")
    if spec.rng_base_bench_root is None:
        raise ValueError(f"sweep {spec.run_name!r}: the configs under {spec.bench_root} are dilution nulls, which draw with their "
                         "base run's seed; the spec must name the base sweep's bench_root as rng_base_bench_root "
                         "(docs/sweep_driver.md)")
    base_root = spec.rng_base_bench_root
    if not os.path.isdir(base_root):
        raise FileNotFoundError(f"sweep {spec.run_name!r}: rng_base_bench_root {base_root} does not exist")
    cdir = _configs_dir(base_root)
    _, base_list = _ad_yaml_list(base_root)
    pos: Dict[str, List[int]] = {}
    for i, y in enumerate(base_list):
        pos.setdefault(os.path.relpath(os.path.abspath(y), cdir), []).append(i)
    used: Dict[str, str] = {}
    for e, cfg in zip(entries, deduped):
        dn = keyed[cfg]
        key = dn.get("base_config") if isinstance(dn, dict) else None
        if not isinstance(key, str) or not key.endswith(".yaml"):
            raise ValueError(f"{cfg}: data.dilution_null.base_config must name the base config (.yaml), got {key!r}")
        hits = pos.get(os.path.normpath(key), [])
        if len(hits) != 1:
            raise ValueError(f"{cfg}: its base config {key} is {'not' if not hits else f'{len(hits)} times'} in the enumeration "
                             f"of rng_base_bench_root {base_root} (relative to {cdir})")
        if os.path.normpath(key) in used:
            raise ValueError(f"{cfg} and {used[os.path.normpath(key)]} name the same base config {key}")
        used[os.path.normpath(key)] = cfg
        base_data = (yaml.safe_load(open(base_list[hits[0]])) or {}).get("data") or {}
        own = loaded[cfg].get("data") or {}
        differ = sorted(k for k in set(base_data) | set(own) if k not in DILUTION_NULL_OWN_KEYS and base_data.get(k) != own.get(k))
        if differ:
            raise ValueError(f"{cfg}: its data block differs from its base config {base_list[hits[0]]} in {differ}; a dilution null "
                             f"replays its base run and may differ only in {list(DILUTION_NULL_OWN_KEYS)}")
        e["rng_index"] = hits[0]
        e["rng_base"] = {"bench_root": base_root, "base_config": key, "index": hits[0]}


def _resolve_mode(spec: SweepSpec, sub: Optional[str], concentration) -> str:
    """The sweep's evaluation mode: the spec's difference_mode, else its sub-split's default; checked against the
    sub-split (components/difference_modes.check_mode: e.g. null mode on an ordinary tree only at c < 1, as the
    dilution nulls' comparison). The arm's support is checked per run by main.prepare_run."""
    if sub is None:
        return spec.difference_mode or "single"
    mode = spec.difference_mode or DM.default_mode(sub)
    DM.check_mode(mode, sub, concentration, where=f"sweep {spec.run_name!r} ({spec.bench_root})")
    return mode


def enumerate_configs(spec: SweepSpec) -> Dict:
    """-> {"entries": [{index, cfg_path, item, difficulty}], "info": {...}} in the scripts' order. A dilution null's entry
    also carries rng_index / rng_base (_resolve_rng_base)."""
    if not os.path.isdir(spec.bench_root):
        raise FileNotFoundError(f"sweep {spec.run_name!r}: bench_root {spec.bench_root} is not a directory (cwd {os.getcwd()}; a "
                                "relative ad_datasets bench_root is relative to the benchmark config directory "
                                f"{benchmark_config_dir()}, a relative pairedimagesets one to the repository root)")
    if spec.kind == "ad_datasets":
        n_found, deduped = _ad_yaml_list(spec.bench_root)
        loaded = {cfg: (yaml.safe_load(open(cfg)) or {}) for cfg in deduped}
        versions = sorted({str(loaded[cfg].get("benchmark_version", "<none (v0.1)>")) for cfg in deduped})
        entries = [{"index": i, "cfg_path": cfg, "item": None, "difficulty": None} for i, cfg in enumerate(deduped)]
        sub = refuse_mixed_sub_splits([(cfg, loaded[cfg].get("data")) for cfg in deduped], f"sweep {spec.run_name!r} ({spec.bench_root})")
        mode = _resolve_mode(spec, sub, spec.concentration)
        _resolve_rng_base(spec, deduped, loaded, entries)
        info = {"n_dupes": n_found - len(deduped), "benchmark_versions": versions, "loaded": loaded, "sub_split": sub,
                "difference_mode": mode}
    else:
        parts = {name: [json.loads(line) for line in open(f"{spec.bench_root}/{name}.jsonl")] for name in ("easy", "medium", "hard")}
        data = parts["easy"] + parts["medium"] + parts["hard"]
        check_line_keys([(f"{spec.bench_root} line {idx}", item) for idx, item in enumerate(data)])
        sub = refuse_mixed_sub_splits([(f"{spec.bench_root} line {idx}", {k: item[k] for k in FORWARDED_LINE_KEYS if k in item})
                                       for idx, item in enumerate(data)], f"sweep {spec.run_name!r} ({spec.bench_root})")
        n_e, n_m = len(parts["easy"]), len(parts["medium"])
        entries = [{"index": idx, "cfg_path": None, "item": item, "difficulty": "easy" if idx < n_e else "medium" if idx < n_e + n_m else "hard"}
                   for idx, item in enumerate(data)]
        mode = _resolve_mode(spec, sub, 1.0)
        info = {"counts": {k: len(v) for k, v in parts.items()}, "sub_split": sub, "difference_mode": mode}
    if spec.expected is not None and len(entries) != int(spec.expected):
        raise ValueError(f"sweep {spec.run_name!r}: enumerated {len(entries)} configs but the spec declares expected: {spec.expected} "
                         "(`expected` is the size of the FULL enumeration; `indices`/`limit` select within it and do not change it)")
    return {"entries": entries, "info": info}


def flat_config_dir(spec: SweepSpec, root: Optional[str] = None) -> str:
    """The scripts' directory `configs/sweep_...` (relative to the repo), or with `root` the driver's
    `<root>/flattened/<same basename>`: one directory per sweep key, so two sweeps with the same arm, seed, purity and
    concentration never overwrite each other's files (in the shared scripts' directory the newer sweep rewrites them with
    its own sweep_name, and a resumed older sweep then runs under the wrong wandb group)."""
    d = _scripts_flat_config_dir(spec)
    return d if root is None else os.path.join(root, "flattened", os.path.basename(d))


def _scripts_flat_config_dir(spec: SweepSpec) -> str:
    if spec.kind == "ad_datasets":
        d = f"configs/sweep_{spec.project_name.replace(' ', '_')}_purity{spec.purity}_concentration{spec.concentration}_rootseed{spec.root_seed}"
        if spec.base_config != "configs/base.yaml":
            d += f"_arm-{pathlib.Path(spec.base_config).stem}"
        return d
    d = f"configs/sweep_{spec.project_name.replace(' ', '_').replace('/', '-')}_purity{spec.purity}_rootseed{spec.root_seed}"
    if spec.base_config != "configs/base.yaml":
        d += f"_arm-{os.path.splitext(os.path.basename(spec.base_config))[0]}"
    return d


def flat_config_basename(index: int, cfg_path: str, purity, concentration) -> str:
    """The flattened per-run file name of an ad_datasets config: `<index:04d>_<stem>_purity<p>_concentration<c>.yaml`.

    The index prefix is needed because a bench tree repeats file stems across subdirectories (e.g. kitti/Car/black_car.yaml
    and waymo/vehicle/black_car.yaml): the driver flattens every config up front, so without it the last file written
    would win and other configs would run its data. The index is the enumeration index (= comparison_count_for_rng, the
    seed), unique by construction, and the same for the script and the driver."""
    return f"{int(index):04d}_{pathlib.Path(cfg_path).stem}_purity{purity}_concentration{concentration}.yaml"


def check_unique_cfg_files(configs: Sequence[Dict], where: str) -> None:
    """Refuse a sweep whose flattened config paths are not unique. `configs` are sweep.json entries
    ({index, cfg_path, cfg_file, ...}); `where` names the sweep in the error."""
    by_file: Dict[str, List[Dict]] = {}
    for c in configs:
        by_file.setdefault(os.path.abspath(c["cfg_file"]), []).append(c)
    dupes = {f: cs for f, cs in by_file.items() if len(cs) > 1}
    if not dupes:
        return
    lines = [f"  {os.path.basename(f)}: configs " + ", ".join(f"{c['index']} ({c.get('cfg_path')})" for c in cs) for f, cs in sorted(dupes.items())]
    n_bad = sum(len(cs) for cs in dupes.values())
    raise ValueError(f"{where}: {n_bad} configs share {len(dupes)} flattened config file(s) -- the configs of one file ran (or would run) the "
                     f"data of the LAST one written, not their own. A store whose flattened configs collide cannot be resumed: its "
                     f"results for these configs are wrong; re-run the sweep under a new key.\n" + "\n".join(lines))


def write_flat_config(spec: SweepSpec, sweep_name: str, entry: Dict, info: Dict, root: Optional[str] = None) -> str:
    """Write the per-run config for `entry` exactly as the script does (same content, same file name); returns its path
    (relative to cwd, or under `root`, see flat_config_dir)."""
    cfg_dir = flat_config_dir(spec, root)
    os.makedirs(cfg_dir, exist_ok=True)
    if spec.kind == "ad_datasets":
        cfg = entry["cfg_path"]
        cfg_file = f"{cfg_dir}/{flat_config_basename(entry['index'], cfg, spec.purity, spec.concentration)}"
        with open(cfg, "r") as original_f:
            cfg_data = yaml.safe_load(original_f)
        cfg_data["data"]["purity"] = spec.purity
        cfg_data["data"]["concentration"] = spec.concentration
        cfg_data["data"]["category"] = f"{pathlib.Path(cfg).parents[1].stem} - {pathlib.Path(cfg).parents[0].stem}"
        cfg_data["project"] = spec.project_name
        cfg_data["root_seed"] = spec.root_seed
        # the seed: the entry's position, or for a dilution null its base run's (_resolve_rng_base)
        cfg_data["comparison_count_for_rng"] = entry.get("rng_index", entry["index"])
        if "rng_base" in entry:
            cfg_data["rng_base"] = dict(entry["rng_base"])    # the marker main.check_null_difference_run requires
        cfg_data["sweep_name"] = sweep_name
        cfg_data["cfg_path"] = cfg
        if info.get("difference_mode", "single") != "single":
            cfg_data[DM.MODE_KEY] = info["difference_mode"]    # null / multi mode; single-mode files are unchanged
        with open(cfg_file, "w") as f:
            yaml.dump(cfg_data, f)
        return cfg_file
    item, idx = entry["item"], entry["index"]
    cfg_data = {"project": spec.project_name, "root_seed": spec.root_seed, "comparison_count_for_rng": idx, "sweep_name": sweep_name,
                "data": {"name": spec.project_name, "group1": item["set1"], "group2": item["set2"], "difference": item["difference"],
                         "category": item.get("category", "No category"), "purity": spec.purity,
                         **{k: item[k] for k in FORWARDED_LINE_KEYS if k in item}}}
    if info.get("difference_mode", "single") != "single":
        cfg_data[DM.MODE_KEY] = info["difference_mode"]        # null mode (the web null / comparison items)
    cfg_file = f"{cfg_dir}/{idx}_{entry['difficulty']}.yaml"
    with open(cfg_file, "w") as f:
        yaml.safe_dump(cfg_data, f, sort_keys=False, default_flow_style=False, width=10**6)
    return cfg_file


def main_py_args(spec: SweepSpec, cfg_file: str) -> Dict:
    """The main.py arguments the script would pass for this config (hostnames come from the driver)."""
    return {"config": cfg_file, "base_config": spec.base_config, "context_mode": spec.context_mode,
            "ignore_missing_images": bool(spec.ignore_missing_images)}
