"""Worker process of the sweep driver: runs main.py's stages for ONE sweep (one arm), one config at a time.

Started by sweeps/sweep_driver.py with its environment set (CUDA_VISIBLE_DEVICES, thread caps, AD_DIFF_INFLIGHT_*,
AD_DIFF_VLLM_PORT / AD_DIFF_CLIP_PORT, the SigLIP 2 text replicas). Tasks arrive on stdin, one JSON per line; results
leave through the pipe in --result-fd (stdout stays what main.py prints):

    {"task": "run", "index": 17, "run_id": "ab12cd34", "stages": ["propose", "rank", "judge"]}
    {"task": "run", "index": 17, "run_id": "ab12cd34", "stages": ["render"]}                      (a render worker)
    {"task": "run", "index": 17, "run_id": "ab12cd34", "stages": ["judge"], "judge_label": "x", "evaluator_override": "ov.yaml"}  (an extra judge)
    -> {"index": 17, "stage": "propose", "state": "running"}
       {"index": 17, "stage": "propose", "state": "done", "seconds": {"load": 1.2, "propose": 12.3}}
       {"index": 17, "stage": "rank", "state": "failed", "exit_kind": 1, "error": "..."}      (then the task ends)
       {"index": 17, "task_done": true}
    {"task": "exit"}

exit_kind mirrors main.py's exit codes: 1 general error, 3 insufficient images (skipped), 4 missing images. A stage
runs with the wandb recorder installed (sweeps/wandb_recorder.py); its outputs go to the result store at the stage
boundary (sweeps/result_store.py). Each stage re-derives args from the flattened config and re-seeds the four
per-stage generators (main.seed_rngs), which is what makes a stage run here identical to the sequential main.py run.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--store", required=True)
    ap.add_argument("--sweep-key", required=True)
    ap.add_argument("--hostnames", required=True, help="JSON: clip_hostname, vlm_hostname, proposer_llm_hostname, eval_llm_hostname")
    ap.add_argument("--result-fd", type=int, required=True, help="results go to this pipe, tasks come on stdin")
    a = ap.parse_args(argv)
    out = os.fdopen(a.result_fd, "w")
    tasks_in = sys.stdin

    def emit(obj):
        out.write(json.dumps(obj) + "\n")
        out.flush()

    sys.path.insert(0, REPO)
    os.chdir(REPO)
    import main as M  # noqa: E402  (heavy: torch, transformers -- paid once per worker, not per config)
    import numpy as np  # noqa: E402
    import pandas as pd  # noqa: E402
    import wandb  # noqa: E402
    import yaml  # noqa: E402
    from components.ranker import RENDER_SPEC_KEY  # noqa: E402
    from sweeps.result_store import Store  # noqa: E402
    from sweeps.wandb_recorder import Recorder  # noqa: E402

    store = Store(a.store)
    sweep = store.load_sweep(a.sweep_key)
    if sweep is None:
        emit({"worker": "fatal", "error": f"no sweep {a.sweep_key} in {a.store}"})
        return 2
    spec = sweep["spec"]
    hostnames = json.loads(a.hostnames)
    key = a.sweep_key
    trust_store = os.environ.get("AD_DIFF_TRUST_STORE") == "1"   # judge / publish jobs without the benchmark tree

    def split_render(rows: list) -> tuple:
        """Rows for rank.json (no figure inputs) and their render specs."""
        out_rows, specs = [], []
        for row in rows:
            row = dict(row)
            specs.append(row.pop(RENDER_SPEC_KEY, None))
            row.pop("distribution", None)
            out_rows.append(row)
        return out_rows, specs

    def extra_judge_args(args: dict, label: str, override_path: str | None) -> dict:
        """An extra judge: the override REPLACES the per-run evaluator block and merges over the ARM's; the label must
        agree with the block's own."""
        from sweeps.sweep_enum import deep_merge, load_override
        if override_path:
            arm_block = (yaml.safe_load(open(spec["base_config"])) or {}).get("evaluator") or {}
            args["evaluator"] = deep_merge(arm_block, load_override(override_path))
        declared = args["evaluator"].get("judge_label")
        if declared is not None and declared != label:
            raise ValueError(f"--judge-label {label!r} but the evaluator block says judge_label={declared!r}; they must agree")
        args["evaluator"]["judge_label"] = label
        return args

    def run_stage(stage: str, index: int, run_id: str, task: dict) -> dict:
        cfg = sweep["configs"][index]
        args, cfg_path = M.prepare_run(cfg["cfg_file"], spec["base_config"], hostnames, context_mode=spec.get("context_mode"),
                                       ignore_missing_images=bool(spec.get("ignore_missing_images", False)), trust_store=trust_store)
        cfg_dir = store.config_dir(key, index)
        label = task.get("judge_label") if stage == "judge" else None
        if label:
            args = extra_judge_args(args, label, task.get("evaluator_override"))
        rec_stage = f"judge_{label}" if label else stage
        with Recorder(cfg_dir, rec_stage, run_id):
            if stage == "propose":
                if args["wandb"]:
                    M.init_wandb(args, cfg_path)
                M.seed_rngs(args)
                t0 = time.perf_counter()
                d1, d2, gn = M.load_data(args)
                t1 = time.perf_counter()
                hyps, d1, d2 = M.propose(args, d1, d2)
                t2 = time.perf_counter()
                seconds = {"load": t1 - t0, "propose": t2 - t1}
                store.save_stage_output(key, index, "propose", {"dataset1": d1, "dataset2": d2, "group_names": gn, "hypotheses": hyps,
                                                                "n_images": [len(d1), len(d2)], "seconds": seconds})
                return seconds
            if stage == "rank":
                # No figure is drawn here. The scored rows go to rank.json without their figures, the per-image score
                # vectors behind them to rank_scores.npz; the render stage (separate worker processes) draws the figures
                # and logs the two tables. The top_k summary fields rank() writes are recorded in this stage's events.
                M.seed_rngs(args)
                p = store.load_stage_output(key, index, "propose")
                t0 = time.perf_counter()
                ranked, deferred = M.rank(args, p["hypotheses"], p["dataset1"], p["dataset2"], p["group_names"], plots="store")
                seconds = {"rank": time.perf_counter() - t0}
                rows_h, specs_h = split_render(deferred.scored_hypotheses)
                rows_g, specs_g = split_render(deferred.scored_groundtruth)
                arrays = {}
                for prefix, specs in (("h", specs_h), ("g", specs_g)):
                    for i, sp in enumerate(specs):
                        if sp is not None:
                            arrays[f"{prefix}{i}_1"] = np.asarray(sp["scores1"], dtype=np.float32)
                            arrays[f"{prefix}{i}_2"] = np.asarray(sp["scores2"], dtype=np.float32)
                np.savez_compressed(os.path.join(cfg_dir, "rank_scores.npz"), **arrays)
                first = next((sp for sp in specs_h + specs_g if sp is not None), None)
                render = {"hypotheses": [sp["hypothesis"] if sp else None for sp in specs_h],
                          "groundtruth": [sp["hypothesis"] if sp else None for sp in specs_g],
                          # the full sizes behind a figure drawn from quantile points (None = every point)
                          "sampled_from_h": [sp.get("sampled_from") if sp else None for sp in specs_h],
                          "sampled_from_g": [sp.get("sampled_from") if sp else None for sp in specs_g],
                          "expect_singular": bool(first["expect_singular"]) if first else False,
                          "score_desc": first["score_desc"] if first else "", "score_label": first["score_label"] if first else "",
                          "log_to_wandb": bool(deferred.log_to_wandb)}
                store.save_stage_output(key, index, "rank", {"ranked_hypotheses": ranked, "scored_hypotheses": rows_h,
                                                             "scored_groundtruth": rows_g, "render": render, "seconds": seconds})
                return seconds
            if stage == "render":
                r = store.load_stage_output(key, index, "rank")
                if "scored_hypotheses" not in r:
                    # an older store layout: its rank stage drew the figures and logged the tables itself
                    seconds = {"plots": 0.0}
                    store.save_stage_output(key, index, "render", {"legacy": True, "n_figures": 0, "seconds": seconds})
                    return seconds
                from components.ranker import render_distribution_image
                t0 = time.perf_counter()
                arrays = np.load(os.path.join(cfg_dir, "rank_scores.npz"))
                meta = r["render"]
                tables = {}
                n_figures = 0
                for name, prefix, rows, texts, sampled in (("scored hypotheses", "h", r["scored_hypotheses"], meta["hypotheses"], meta.get("sampled_from_h")),
                                                           ("scored groundtruth", "g", r["scored_groundtruth"], meta["groundtruth"], meta.get("sampled_from_g"))):
                    out_rows = []
                    for i, row in enumerate(rows):
                        row = dict(row)
                        k1, k2 = f"{prefix}{i}_1", f"{prefix}{i}_2"
                        if k1 in arrays:
                            row["distribution"] = render_distribution_image(
                                {"scores1": arrays[k1], "scores2": arrays[k2], "hypothesis": texts[i], "expect_singular": meta["expect_singular"],
                                 "score_desc": meta["score_desc"], "score_label": meta["score_label"],
                                 "sampled_from": (sampled[i] if sampled else None)})
                            n_figures += 1
                        out_rows.append(row)
                    tables[name] = out_rows
                if meta.get("log_to_wandb", True) and args["wandb"]:
                    for name, out_rows in tables.items():
                        wandb.log({name: wandb.Table(dataframe=pd.DataFrame(out_rows))})
                seconds = {"plots": time.perf_counter() - t0}
                store.save_stage_output(key, index, "render", {"n_figures": n_figures, "seconds": seconds})
                return seconds
            if stage == "judge":
                M.seed_rngs(args)
                p = store.load_stage_output(key, index, "propose")
                r = store.load_stage_output(key, index, "rank")
                t0 = time.perf_counter()
                metrics = M.evaluate(args, r["ranked_hypotheses"], p["group_names"],
                                     scored_rows=r.get("scored_hypotheses"))   # the null-mode judge set reads their q-values
                seconds = {"evaluate": time.perf_counter() - t0}
                store.save_stage_output(key, index, rec_stage, {"metrics": metrics, "seconds": seconds,
                                                                "judge_label": label or metrics.get("judge_label")})
                return seconds
            raise ValueError(f"unknown stage {stage!r}")

    emit({"worker": "ready", "pid": os.getpid()})
    for line in tasks_in:
        line = line.strip()
        if not line:
            continue
        task = json.loads(line)
        if task.get("task") == "exit":
            break
        index, run_id = int(task["index"]), task["run_id"]
        label = task.get("judge_label")
        for stage in task["stages"]:
            ev = {"index": index, "stage": stage}
            if stage == "judge" and label:
                ev["label"] = label
            emit({**ev, "state": "running"})
            try:
                seconds = run_stage(stage, index, run_id, task)
                emit({**ev, "state": "done", "seconds": seconds})
            except M.TooFewImagesError as e:
                emit({**ev, "state": "skipped", "exit_kind": 3, "error": str(e)})
                break
            except M.MissingImagesError as e:
                emit({**ev, "state": "failed", "exit_kind": 4, "error": str(e)})
                break
            except Exception as e:  # noqa: BLE001 -- reported to the driver, which decides abort vs continue
                emit({**ev, "state": "failed", "exit_kind": 1,
                      "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-4000:]})
                break
        emit({"index": index, "task_done": True})
    return 0


if __name__ == "__main__":
    sys.exit(main())
