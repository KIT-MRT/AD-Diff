# The sweep driver

`sweeps/sweep_driver.py` runs benchmark sweeps: every set-pair (config) of an AD-Diff Bench split, for one or more
approaches ("arms", `configs/arms/*.yaml`), through the pipeline stages propose, rank, render and judge. It produces the
same configs, seeds and flattened per-run files as the simple sequential scripts `sweeps/sweep_ad_datasets.py` and
`sweeps/sweep_pairedimagesets.py`, which start `python main.py` once per config. Unlike them, the driver

- keeps worker processes alive (models and caches are loaded once per worker, not once per config) and runs several
  workers and several sweeps at once;
- writes every stage's output to a **result store** on disk, so an interrupted sweep resumes where it stopped and a
  stage can be re-run without re-running the ones before it;
- publishes one Weights & Biases (wandb) run per judged config from the store;
- runs the **no-difference** sub-splits (null mode), the **multi-difference** sub-split (multi mode) and the dilution
  nulls, whose seeds come from their base sweep. All numbers of the paper were produced with it.

Run all commands from the repository root.

## Quick start

1. Start the servers (see "Model servers" in `README.md`): the proposer's vision-language model (VLM), the judge
   (gpt-oss-120b) and SigLIP 2 for the ranker, plus one SigLIP 2 replica for text requests only, started with
   `--max-num-seqs 1` (see "Servers" below).
2. Write a sweep spec (below), e.g. `my_sweep.yaml`.
3. Run it:

```bash
python -u sweeps/sweep_driver.py --store results/store --sweep my_sweep.yaml \
    --vlm-endpoints localhost:8000 --llm-endpoints localhost:8001 \
    --clip-endpoints localhost:8090 --clip-text-endpoints localhost:8091 \
    --workers 4
```

4. Read the results: `python tools/aggregate_results.py --store results/store` (single and multi mode) or
   `python tools/null_eval.py --store results/store` (null mode).

Several `--sweep` options run several sweeps in one process; a worker whose sweep has no work left moves to the sweep
with the most work queued. `--needs` is a dry run: per sweep and stage it prints how many configs have work left and
which servers (`vlm`, `proposer-llm`, `clip`, `llm`) that work needs, then exits.

## Sweep specs

A spec is a small YAML file; the paper's specs are under `sweeps/specs/`.

```yaml
kind: ad_datasets            # ad_datasets (annotation- and CLIP-filtered splits) | pairedimagesets (web-scraped split)
key: img-ann-c1-s1           # store directory of this sweep (default: derived from run_name); [A-Za-z0-9._=+-]
run_name: image-based annotation-filtered c=1 seed 1   # prefix of the wandb group name
project_name: AD-Diff_Bench  # wandb project (pairedimagesets: also the benchmark csv's name, see below)
bench_root: metadata_filtered/splits_with_ground_truth/patches_with_padding/pad0-5_color0-0-0/concentration_1_0
base_config: configs/arms/<arm>.yaml   # the approach; replaces configs/base.yaml for every run
purity: 1.0
concentration: 1.0           # ad_datasets only: c < 1 dilutes both sets (configs with too few images are skipped)
root_seed: 20261118          # a large integer; with the config's index it fixes every random draw of a run
expected: 279                # optional: the number of configs the bench root must enumerate (checked)
difference_mode: single      # optional: single | null | multi; default: the sub-split's (write "null" in quotes)
indices: [0, 5, 9]           # optional: run only these positions of the full enumeration (seeds unchanged)
```

Further optional keys: `limit` (run only the first N configs), `rng_base_bench_root` (dilution nulls, below),
`no_abort_on_skipped` / `ignore_missing_images` (the sequential scripts' flags of the same names) and `context_mode`
(pairedimagesets; default `no_context`). An unknown key is an error. `project_name` defaults to `ad_datasets` for an
`ad_datasets` spec and to `AD-Diff_Bench` for a `pairedimagesets` spec.

**Paths.** A relative `bench_root` or `rng_base_bench_root` of an `ad_datasets` spec is relative to the benchmark config
directory, `config_dir` in `data_dir.json` (null means `<repo>/configs`, as `main.py` resolves it), e.g.
`metadata_filtered/...`, `clip_filtered/patches_with_padding/pad0-5_color0-0-0_aligned`,
`clip_filtered_null/null_difference/...` or `metadata_filtered/dilution_null/single/...`. A relative `bench_root` of a
`pairedimagesets` spec is relative to the repository root: `data/pairedimagesets/AD-Diff_Bench`, or its no-difference
sub-splits `data/pairedimagesets/AD-Diff_Bench/null_difference` and `.../null_comparison`. Absolute paths are used
as they are. `base_config` is relative to the repository root.

**Enumeration.** An `ad_datasets` sweep runs every `*.yaml` below `bench_root`, sorted and deduplicated by real path;
a config's position in that list is its `comparison_count_for_rng`, which seeds it together with `root_seed`. A
`pairedimagesets` sweep runs the lines of `easy.jsonl`, `medium.jsonl` and `hard.jsonl` in `bench_root`, in that order.
Each line needs `set1`, `set2` and `difference` (optionally `category`); the no-difference sub-splits add
`null_difference` and `null_construction`. The images are not read from the jsonl: `main.py` selects them in the csv
`<data.root>/<project_name>.csv` by `difference` and `group_name` (= `set1` / `set2`), where `data.root` comes from the
arm; with `data.root: ./data/pairedimagesets/` and the default project name this is
`data/pairedimagesets/AD-Diff_Bench.csv`. A line key the driver neither forwards nor knows is an error, so a benchmark
field cannot be dropped silently.

**One sub-split per sweep.** The null and comparison sub-splits are reported separately and never averaged with
another sub-split, so a bench root that spans two sub-splits is refused. **Dilution nulls** (no-difference configs built
by replacing the concept images of a diluted base run) must draw with their base run's seed: their spec names the base
sweep's bench root as `rng_base_bench_root` and uses the base sweep's `root_seed`; the driver then seeds each null with
its base config's position.

## Stages, modes and resuming

A config runs through `propose` -> `rank` -> `render` and `judge` (both after rank, independent of each other); its
wandb run is published once all four are done. `--stages` selects a subset (in this order). `render` only draws the
score-distribution figures for wandb; by default two CPU render workers (`--render-workers`) draw them while the other
stages go on.

- `--mode resident` (default): a worker runs all requested stages of a config, then takes the next config.
- `--mode phased`: every config of a sweep finishes a stage before the next stage starts (e.g. to run each stage with
  only the servers it needs, in separate jobs: `--stages propose`, then `--stages rank`, ...).

Re-running the same command with the same `--store` resumes: stages that are done are skipped, stages left `running`
by a killed process run again, `failed` ones only with `--retry-failed`. The store remembers the spec; a resume whose
spec differs in `root_seed`, `base_config`, `bench_root`, `kind`, `purity`, `concentration`, `rng_base_bench_root` or
`difference_mode` is refused (use another `key`). SIGTERM, SIGINT or SIGUSR1 stop the driver gracefully: in-flight
stages finish, no new work is taken (e.g. `timeout -s USR1 23h python -u sweeps/sweep_driver.py ...` for a time budget).

A config skipped for too few images (low concentration) is recorded in the sweep validity log
(`sweep_validity_warnings_log` in `data_dir.json`, or `$AD_DIFF_SWEEP_VALIDITY_LOG`; with `null`, the default, it is
`sweep_validity_warnings.log` at the repository root); any other failure stops that sweep
unless `--no-abort-on-skipped`, which records it there too. Read the log after every sweep: a line there means the sweep
covers fewer set-pairs than its bench root. The driver ends with one line per sweep,
`=== DRIVER SUMMARY sweep="..." expected=N proposed=... ranked=... rendered=... judged=... published=... skipped=... failed=...`.

**Extra judges.** `--stages judge --judge-label L [--evaluator-override judge.yaml]` judges the ranked hypotheses of
every config again under the label `L` (the override's evaluator block replaces the per-run one; the arm's evaluator keys
merge underneath). The verdicts are stored in `judge_L.json` and published into the existing wandb run under `judge/L/`.
`--trust-store` lets such a judge-only job, or a `--publish only` job, run without the benchmark tree, from the store
alone.

## The result store

```
<store>/<key>/sweep.json                       the spec, the wandb group name, configs [{index, cfg_path, cfg_file, difficulty}]
<store>/<key>/flattened/...                    the flattened per-run configs (what main.py reads)
<store>/<key>/configs/<index:04d>/status.json  state of each stage and of the publication (written by the driver only)
                                  propose.json  the sampled sets as the proposer saw them, the hypotheses
                                  rank.json     the ranked hypotheses and their scored rows (with the null-mode q-values)
                                  rank_scores.npz, render.json, judge.json (metrics, verdicts), judge_<label>.json
                                  events_<stage>.jsonl, media/<stage>/   the recorded wandb calls and images
```

Every file is written atomically. `AD_DIFF_RECORD_MEDIA=tar` packs each stage's images into one tar file (for file
systems with file-count quotas); `off` stores none (results are unaffected; the wandb runs have no pictures).

## Publishing to wandb

`--publish live` (default) publishes each config as soon as it is complete, `--publish off` only fills the store, and
`--publish only` publishes what the store holds and runs nothing (e.g. after a run without network access; `WANDB_MODE`
is passed on). A config's wandb run has a fixed id, so publishing again resumes the same run instead of creating a
second one. The group name is `run_name` plus a timestamp, as in the sequential scripts.

## Servers and workers

`--vlm-endpoints`, `--llm-endpoints` (the judge) and `--clip-endpoints` (SigLIP 2) take `host[:port][,host[:port]...]`;
`none` (default) means no server of that role, and a stage that needs one fails loudly. With several replicas, worker
slot `i` uses replica `i mod n` of each role. The proposer's text LLM (caption-based, HypotheSAEs and ProtoSim
approaches) is served by the VLM replicas unless `--proposer-llm-endpoints` names other hosts (on the VLM's port).
`--clip-text-endpoints` names SigLIP 2 replicas that receive ONLY text requests; start them with `--max-num-seqs 1`.
They are required with the CLIP ranker: text embeddings batched together with image requests on one server can come
back wrong, so in a driver run the embedding client refuses to send texts to an image replica. `--inflight-vlm`,
`--inflight-llm` and `--inflight-clip` cap the requests in flight per role over all workers (0 = no cap).

Workers: `--client-gpus 0,1` gives each worker one GPU (`0+1,2+3`: two GPUs each; `none`: CPU only), `--workers-per-gpu`
or `--workers` set their number and `--threads-per-worker` their thread budget. Approaches that only call servers need
no GPU in the worker; HypotheSAEs and ProtoSim run their embedders (and HypotheSAEs its sparse-autoencoder training)
in the worker and need one there.

**Caching.** Every model call is cached (`serve/cache_backends.py`): with nothing set, in a local LMDB under `cache/`;
with `AD_DIFF_CACHE_BACKEND=valkey`, in a Valkey server that you host in its own process with
`python -m serve.cache_backends host`; the driver and its workers connect to it.

## Evaluating a sweep

`tools/aggregate_results.py --store DIR [--store ...]` groups the sweeps of the stores by approach, benchmark tree,
purity, concentration and mode; the sweeps of a group are its seeds (different `root_seed`). Per group it prints Acc@1
and Acc@5 (single mode), or concept recall (CR), R-concept-recall (R-CR: concept recall of the first R hypotheses, R =
the number of ground-truth differences) and average precision (AP) (multi mode). Each set-pair is averaged over the
seeds first, then over the set-pairs; the 95 % confidence interval is a percentile bootstrap over set-pairs (10,000
resamples; `--n-boot`, `--seed`; `--resample-seeds` for a two-level bootstrap over set-pairs and their seeds; `--json OUT`).
Groups with set-pairs that are not judged in every seed are refused unless `--allow-incomplete`.

`tools/table_markers.py --store DIR ... --metric acc@1` compares the approaches run on the same set-pairs: in each column
(benchmark tree, purity, concentration, mode) the best approach against every other one, with a two-sided paired
bootstrap test over set-pairs and Holm-adjusted p-values (a dagger marks "not significantly different from the best").

`tools/null_eval.py --store DIR ...` evaluates null-mode sweeps (the no-difference and comparison sub-splits and the
dilution nulls). The approaches always return their ranked list, with p- and q-values per hypothesis; the decision
"no difference" is made afterwards, for every rule at once (test x multiple-testing correction x threshold, plus
"unfiltered"): under a rule the answer is the list filtered to its significant hypotheses, and an empty answer means
"no difference". Per sweep and rule it reports the share of configs answered "no difference" and, on comparison
configs, Acc@1 and Acc@5 of the filtered lists.
