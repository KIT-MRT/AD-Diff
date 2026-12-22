# file modified from original Apache-2.0 licensed code from https://github.com/Understanding-Visual-Datasets/VisDiff
# see LICENSE and NOTICE files in the root directory for details

import json
import os
import secrets
import datetime
import glob
import pathlib
import string
import sys
import random as rnd

import click
from numpy import random
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
from components.sub_splits import refuse_mixed_sub_splits

repo_root = os.path.join(os.path.dirname(os.path.realpath(__file__)), "..")
with open(os.path.join(repo_root, "data_dir.json"), "r") as f:
    json_data = json.load(f)
sweep_validity_warnings_log = json_data["sweep_validity_warnings_log"]
if not sweep_validity_warnings_log:   # null: the default file at the repository root (ignored by git)
    sweep_validity_warnings_log = os.path.join(os.path.realpath(repo_root), "sweep_validity_warnings.log")
else:
    sweep_validity_warnings_log = os.path.expanduser(sweep_validity_warnings_log)


def refuse_dilution_nulls(configs, bench_root):
    """Dilution nulls (the diluted no-difference sub-split) draw with their BASE run's seed, which only the sweep driver
    resolves (sweeps/sweep_enum.py, rng_base_bench_root; docs/sweep_driver.md). Here each would get
    its own position as the seed, and main.check_null_difference_run would refuse every run: refuse the tree up front."""
    dilution_nulls = [y for y in configs if "dilution_null" in ((yaml.safe_load(open(y)) or {}).get("data") or {})]
    if dilution_nulls:
        raise SystemExit(f"{len(dilution_nulls)} config(s) under {bench_root} are dilution nulls "
                         f"(data.dilution_null, e.g. {dilution_nulls[0]}): they pair with their base run's seed, which only "
                         "the sweep driver resolves (a sweep spec with rng_base_bench_root). Run them with sweeps/sweep_driver.py.")


@click.command()
@click.option("--root-seed", type=int, help="root seed for the random number generators, no seed will pull system entropy")
@click.option("--purity", default=1.0, type=float)
@click.option("--concentration", default=1.0, type=float, help="Concentration of the main groups vs dilution images, 1.0 means no dilution images. Configs with a dilution dataset with too few images will be skipped if the concentration is too low.")
@click.option("--clip-hostname", default="localhost", help="CLIP server hostname")
@click.option("--vlm-hostname", default="localhost", help="VLM server hostname")
@click.option("--proposer-llm-hostname", default="localhost", help="LLM for proposer server hostname")
@click.option("--eval-llm-hostname", default="localhost", help="LLM for evaluator server hostname")
@click.option("--no-abort-on-skipped", is_flag=True, default=False, help="Do not abort the sweep if a run is skipped")
@click.option("--ignore-missing-images", is_flag=True, default=False, help="By default, a config whose manifest lists patch files missing on disk (e.g. an incomplete extraction) aborts the sweep, same as main.py's own default for a single run. Pass this flag to instead log it to the sweep validity log and skip just that one config, continuing the sweep.")
@click.option("--bench-root", default="configs/metadata_filtered/splits_with_ground_truth", help="Root directory for Benchmark configs, set this to subdir to run a subset of the benchmark")
@click.option("--run-name", type=str, help="Name of this sweep, prefix for wandb group name")
@click.option("--continue-from-index", type=int, default=None, help="Index to continue the sweep from, skipping all prior indices")
@click.option("--sweep-name", type=str, default=None, help="Name of the sweep to continue from, to match wandb group name")
@click.option("--project-name", type=str, default="ad_datasets", help="Name of the project to set in the config files for this sweep")
@click.option("--base-config", type=str, default="configs/base.yaml", show_default=True, help="Algorithm/'arm' config passed through to main.py --base-config, replacing configs/base.yaml for every run of this sweep (one of the arm files under configs/arms/).")
def main(root_seed: int, purity: float, concentration: float, clip_hostname: str, vlm_hostname: str, proposer_llm_hostname: str, eval_llm_hostname: str, no_abort_on_skipped: bool, ignore_missing_images: bool, bench_root: str, run_name: str, continue_from_index: int, sweep_name: str, project_name: str, base_config: str):
    if not os.path.exists(base_config):
        # Fail before the first run rather than identically on all N of them (fail-fast policy).
        raise FileNotFoundError(f"base config not found: {base_config} (cwd {os.getcwd()})")
    if continue_from_index is not None:
        if sweep_name is None:
            raise ValueError("sweep_name must be provided when continue_from_index is set")
        print(f"Continuing sweep \"{sweep_name}\" from index {continue_from_index} over {bench_root} with purity {purity} and concentration {concentration}")
        if root_seed is None:
            raise ValueError("root_seed must be provided when continue_from_index is set")
        start_index = continue_from_index
    else:
        if sweep_name is not None:
            raise ValueError("sweep_name should not be provided when not continuing from an index. Set run_name instead.")
        if run_name is not None and len(run_name) > 107:
            run_name = run_name[-107:]
            print(f"WARNING: run_name is too long, truncating to last 107 characters: {run_name}")
        sweep_name = f"{run_name}_{datetime.datetime.now().strftime('%y_%m_%d-%H_%M_%S')}-{''.join(rnd.choices(string.ascii_lowercase + string.ascii_uppercase + string.digits, k=2))}"
        print(f"Starting sweep \"{sweep_name}\" over {bench_root} with purity {purity}")
        if root_seed is None:
            root_seed = secrets.randbits(128)
        else:
            if root_seed < 1000:
                raise ValueError("entropy should be a large integer")
            print(f"WARNING: Using provided root seed: {root_seed}. Prefer to not set root_seed to pull from OS unless you intend to reproduce a previous run.")
        start_index = 0

    print(f"Using root seed: {root_seed}. To reproduce this run, set root_seed to this value.")

    yaml_list = glob.glob(f"{bench_root}/**/*.yaml", recursive=True)
    # Deduplicated by REAL path: AD-Diff Bench carries compatibility symlinks (e.g. splits_with_ground_truth/
    # concentration_0_125 -> patches_no_padding/concentration_0_125), so a bench-root at a parent directory can reach
    # the same config file by two paths, and running it twice would re-weight that pair in every mean over the sweep.
    # Sorted first and filtered in that order, so the run ORDER (and with it comparison_count_for_rng, the seed) is the
    # sorted order of the paths. (No bare `continue` in this file: every skipped config is recorded in the validity log.)
    seen, deduped = set(), []
    for y in sorted(yaml_list):
        real = os.path.realpath(y)
        if real not in seen:
            seen.add(real)
            deduped.append(y)
    n_dupes = len(yaml_list) - len(deduped)
    data = deduped
    refuse_dilution_nulls(data, bench_root)
    # one AD-Diff Bench sub-split per sweep (components/sub_splits.py; sweep_enum does the same)
    refuse_mixed_sub_splits([(y, (yaml.safe_load(open(y)) or {}).get("data")) for y in data], f"sweep over {bench_root}")
    print(f"Found {len(data)} config files to run."
          + (f"  ({n_dupes} duplicate path(s) dropped: the bench-root reaches the same config file "
             f"through AD-Diff Bench's compatibility symlinks. Running them twice would re-weight "
             f"those pairs in every mean over this sweep.)" if n_dupes else ""))

    # Benchmark version(s) of the swept configs. Every annotation-filtered config of v0.8.1 carries `benchmark_version`;
    # configs without it come from a v0.1 tree, whose reference/dilution pools still contain the uncapped remainder of
    # the target concept, so a diluted sweep over such
    # a tree does not measure what its nominal concentration says. Recorded in the summary and in each run's wandb
    # config (the flattened config keeps the key), warned about here -- not aborted, so older versions can still be
    # swept deliberately.
    loaded = {cfg: (yaml.safe_load(open(cfg)) or {}) for cfg in data}
    benchmark_versions = sorted({str(loaded[cfg].get("benchmark_version", "<none (v0.1)>")) for cfg in data})
    print(f"Benchmark version(s) of the swept configs: {benchmark_versions}")
    if "<none (v0.1)>" in benchmark_versions and concentration < 1.0:
        print("WARNING: sweeping configs WITHOUT a benchmark_version (a v0.1 annotation-filtered tree) at concentration < 1: "
              "the reference/dilution pools of these configs are contaminated with the target concept. "
              "Use a v0.8.1 tree.")

    with open(f"sweep_{project_name.replace(' ', '_')}_summary_{sweep_name.replace(' ', '_').replace('/', '-').replace(',', '-')}.txt", "w") as summary_f:
        summary_f.write(f"Sweep Name: {sweep_name}\n")
        summary_f.write(f"Root Seed: {root_seed}\n")
        summary_f.write(f"Purity: {purity}\n")
        summary_f.write(f"Concentration: {concentration}\n")
        summary_f.write(f"Benchmark Root: {bench_root}\n")
        summary_f.write(f"Benchmark Version(s): {', '.join(benchmark_versions)}\n")
        summary_f.write(f"Configs:\n")
        for cfg in data:
            summary_f.write(f"{cfg}\n")

    for i, cfg in enumerate(data[start_index:], start=start_index):
        # `i/N` with N = the COUNT and i 0-based ("179/180" is the last config)
        print(f"Running config {i}/{len(data)}: {cfg}")
        cfg_dir = f"configs/sweep_{project_name.replace(' ', '_')}_purity{purity}_concentration{concentration}_rootseed{root_seed}"
        if base_config != "configs/base.yaml":
            # Two arms sweeping the same bench-root with the same purity/concentration/root_seed from one checkout would
            # otherwise generate the SAME flattened config path and overwrite each other's file between write and use.
            # Suffix only when a non-default arm is in play, so the default arm's directory name is unchanged.
            cfg_dir += f"_arm-{pathlib.Path(base_config).stem}"
        if not os.path.exists(cfg_dir):
            os.makedirs(cfg_dir)
        # index-prefixed, the same name the driver writes (sweeps/sweep_enum.py flat_config_basename): bench trees repeat
        # file stems across subdirectories
        cfg_file = f"{cfg_dir}/{int(i):04d}_{pathlib.Path(cfg).stem}_purity{purity}_concentration{concentration}.yaml"
        with open(cfg_file, "w") as f:
            with open(cfg, "r") as original_f:
                cfg_data = yaml.safe_load(original_f)
                cfg_data["data"]["purity"] = purity
                cfg_data["data"]["concentration"] = concentration
                cfg_data["data"]["category"] = f"{pathlib.Path(cfg).parents[1].stem} - {pathlib.Path(cfg).parents[0].stem}"
                cfg_data["project"] = project_name
                cfg_data["root_seed"] = root_seed
                cfg_data["comparison_count_for_rng"] = i
                cfg_data["sweep_name"] = sweep_name
                cfg_data["cfg_path"] = cfg
                yaml.dump(cfg_data, f)


        cmd = (f"python main.py --config {cfg_file} --base-config {base_config}"
               f" --clip-hostname {clip_hostname} --vlm-hostname {vlm_hostname}"
               f" --proposer-llm-hostname {proposer_llm_hostname} --eval-llm-hostname {eval_llm_hostname}")
        print(cmd)
        status_code = os.system(cmd)
        if os.WIFEXITED(status_code):
            exit_code = os.WEXITSTATUS(status_code)
            if exit_code == 1:
                if no_abort_on_skipped:
                    with open(sweep_validity_warnings_log, "a") as log_f:
                        log_f.write(f"WARNING: {sweep_name}: FLAG: run for config {cfg_file} (original config {cfg}, run number{i}) was skipped due to general error, continuing sweep as per flag.\n")
                    print(f"Sweep {sweep_name}: Run for config {cfg_file} (original config {cfg}, run number{i}) was skipped, continuing sweep as per flag.")
                    continue
                print(f"Sweep {sweep_name}: Run for config {cfg_file} (original config {cfg}, run number{i}) signaled to stop sweep.")
                break
            elif exit_code == 2:
                if no_abort_on_skipped:
                    with open(sweep_validity_warnings_log, "a") as log_f:
                        log_f.write(f"WARNING: {sweep_name}: CLI-ARGUMENT-ERROR: run for config {cfg_file} (original config {cfg}, run number{i}) was skipped due to invalid command line arguments, continuing sweep as per flag.\n")
                    continue
                print(f"Sweep {sweep_name}: Run for config {cfg_file} (original config {cfg}, run number{i}) signaled to stop sweep due to invalid dataset.")
                break
            elif exit_code == 3:
                with open(sweep_validity_warnings_log, "a") as log_f:
                    log_f.write(f"ERROR:   {sweep_name}: INSUFFICIENT-IMAGES: run for config {cfg_file} (original config {cfg}, run number{i}) was skipped due to insufficient images given concentration {concentration}, continuing sweep.\n")
                print(f"Sweep {sweep_name}: Run for config {cfg_file} (original config {cfg}, run number{i}) signaled to skip run due to insufficient images. Continuing sweep.")
            elif exit_code == 4:
                # MissingImagesError: this config's manifest lists patch files that don't exist on disk (an incomplete
                # extraction). Unlike INSUFFICIENT-IMAGES above, this does NOT continue by default -- missing images are
                # a data-integrity problem, surfaced loudly as main.py does for a single run. Only --ignore-missing-images
                # downgrades it to a per-config skip.
                if ignore_missing_images:
                    with open(sweep_validity_warnings_log, "a") as log_f:
                        log_f.write(f"WARNING: {sweep_name}: FLAG: MISSING-IMAGES: run for config {cfg_file} (original config {cfg}, run number{i}) was skipped because manifest patch files are missing on disk (incomplete extraction), continuing sweep as per flag.\n")
                    print(f"Sweep {sweep_name}: Run for config {cfg_file} (original config {cfg}, run number{i}) was skipped due to missing image files, continuing sweep as per flag.")
                    continue
                print(f"Sweep {sweep_name}: Run for config {cfg_file} (original config {cfg}, run number{i}) signaled to stop sweep due to missing image files.")
                break
            elif exit_code != 0:
                print(f"Sweep {sweep_name}: Run for config {cfg_file} (original config {cfg}, run number{i}) failed with exit code {exit_code}. Stopping sweep.")
                break
        else:
            print(f"Sweep {sweep_name}: Run for config {cfg_file} (original config {cfg}, run number{i}) terminated abnormally. Stopping sweep.")
            break

if __name__ == "__main__":
    main()
