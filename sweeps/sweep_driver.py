"""Sweep driver: runs whole benchmark sweeps from one persistent process, with worker processes, a result store and
live publishing to Weights & Biases (wandb). User guide: docs/sweep_driver.md.

    python -u sweeps/sweep_driver.py --store <dir> --sweep spec.yaml [--sweep ...] \
        [--mode resident|phased] [--stages propose,rank,render,judge] \
        [--vlm-endpoints h[:p][,...]] [--llm-endpoints ...] [--clip-endpoints ...] [--clip-text-endpoints ...] \
        [--proposer-llm-endpoints ...] [--inflight-vlm N] [--inflight-llm N] [--inflight-clip N] \
        [--client-gpus 0,1|0+1,2+3|none] [--workers-per-gpu K] [--workers N] [--threads-per-worker T] \
        [--publish live|off|only] [--retry-failed] [--needs] \
        [--judge-label L [--evaluator-override ov.yaml]] [--trust-store]

Replaces `python main.py` per config (sweeps/sweep_ad_datasets.py, sweep_pairedimagesets.py): the configs, their
indices (= seeds), the flattened per-run files and the wandb group names are the same (sweeps/sweep_enum.py). Each
worker (sweeps/sweep_worker.py) serves ONE sweep, i.e. one arm, for its lifetime; a worker SLOT moves between sweeps:
when a worker has nothing to take from its sweep it is stopped and the slot goes to the sweep that needs hands most.
The driver owns status.json in the result store (sweeps/result_store.py). With the Valkey cache backend, the Valkey
server is hosted separately (`python -m serve.cache_backends host`); the driver and its workers only connect to it.
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import math
import os
import queue
import signal
import subprocess
import sys
import threading
import time
from typing import Dict, List, Optional, Sequence

from omegaconf import OmegaConf

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from serve.endpoints import parse_endpoints  # noqa: E402
from sweeps import sweep_enum as E  # noqa: E402
from sweeps.publish import Publisher, publish_pending  # noqa: E402
from sweeps.result_store import STAGE_DEPS, STAGES, Store  # noqa: E402

DEFAULT_PORTS = {"vlm": "8000", "llm": "8000", "clip": "8090", "proposer_llm": "8000"}
PROPOSER_LLM_METHODS = ("LLMProposer", "HypotheSAEsProposer", "ProtoSimProposer")
LLM_EVALUATORS = ("LLMEvaluator", "EvaluatorEvaluator")
MAX_RESTARTS = 3
EOF_GRACE = 60.0       # how long the main loop waits for the exit events of workers it stopped before leaving anyway


_LOG_LOCK = threading.Lock()


def log(msg: str) -> None:
    """One line per call, never interleaved: the reader and publisher threads log too, and print() writes the text and
    the newline separately, so two threads' lines could land on one."""
    line = msg if msg.endswith("\n") else msg + "\n"
    with _LOG_LOCK:
        sys.stdout.write(line)
        sys.stdout.flush()


def validity_log_path() -> str:
    p = os.environ.get("AD_DIFF_SWEEP_VALIDITY_LOG")
    if p is None:
        with open(os.path.join(REPO, "data_dir.json")) as f:
            p = json.load(f).get("sweep_validity_warnings_log")
    # null: the default file at the repository root (ignored by git), the same file the sweep scripts write
    return os.path.expanduser(p) if p else os.path.join(REPO, "sweep_validity_warnings.log")


def _needs_llm(block) -> bool:
    """True if an evaluator block names an LLM evaluator, at the top level or in a nested block."""
    if isinstance(block, dict):
        return block.get("method") in LLM_EVALUATORS or any(_needs_llm(v) for v in block.values())
    if isinstance(block, list):
        return any(_needs_llm(v) for v in block)
    return False


def effective_config(base_config: str, cfg_file: Optional[str] = None) -> dict:
    """What main.load_config(cfg_file, base_config) resolves: the arm with the flattened config merged on top."""
    def _abs(p):
        return p if os.path.isabs(p) else os.path.join(REPO, p)
    merged = OmegaConf.load(_abs(base_config))
    if cfg_file:
        merged = OmegaConf.merge(merged, OmegaConf.load(_abs(cfg_file)))
    return OmegaConf.to_container(merged)


def roles_for(base_config: str, stage: str, cfg_files: Sequence[str] = (), evaluator_override: Optional[str] = None) -> List[str]:
    """Server roles a stage needs: the union over the EFFECTIVE configs of `cfg_files` (arm + flattened config), or the
    arm alone when none is given. `evaluator_override` (an extra judge) replaces the per-run evaluator block over the
    arm's, as the worker does. The render stage needs no server."""
    if stage == "render":
        return []
    override_block = E.load_override(evaluator_override) if evaluator_override else None
    roles = set()
    for cfg in (list(cfg_files) or [None]):
        c = effective_config(base_config, cfg)
        if override_block is not None:
            arm_block = effective_config(base_config).get("evaluator") or {}
            c["evaluator"] = E.deep_merge(arm_block, override_block)
        pm = (c.get("proposer") or {}).get("method")
        rm = (c.get("ranker") or {}).get("method")
        if stage == "propose":
            from serve.utils_claude import is_claude_model
            if is_claude_model((c.get("proposer") or {}).get("model")):
                # A Claude proposer reads its answers from the cache, filled beforehand by tools/claude_batch.py; no server
                # is asked for them. Only the caption-based arm still needs the VLM, for its captions (its captioner is the
                # served Qwen model, whose server identity validates the caption entries); the image-based arm needs nothing.
                if pm in PROPOSER_LLM_METHODS:
                    roles.add("vlm")
            elif pm != "NullProposer":
                roles.add("vlm")
                if pm in PROPOSER_LLM_METHODS:
                    roles.add("proposer-llm")
        elif stage == "rank":
            if rm == "CLIPRanker":
                roles.add("clip")
            elif rm == "VLMRanker":
                roles.add("vlm")
            elif rm == "LLMRanker":   # the captioner on the VLM, the yes/no question to the approach's LLM
                roles.update(("vlm", "proposer-llm"))
        elif stage == "judge":
            if _needs_llm(c.get("evaluator")):
                roles.add("llm")
        else:
            raise ValueError(stage)
    return [r for r in ("vlm", "proposer-llm", "clip", "llm") if r in roles]


def cuda_visible(gpu: Optional[str]) -> str:
    """CUDA_VISIBLE_DEVICES of a worker: nothing without a GPU, the GPU id, or the ids of a `a+b` group as a comma list
    (`--client-gpus 0+1,2+3` gives each of two workers two GPUs)."""
    return "" if gpu is None else str(gpu).replace("+", ",")


@dataclasses.dataclass
class SweepRun:
    key: str
    spec: E.SweepSpec
    sweep: Dict
    tasks: collections.deque = dataclasses.field(default_factory=collections.deque)
    inflight: int = 0
    aborted: bool = False
    phase: int = -1           # phased mode: index into the requested stages
    stopped_early: bool = False
    selected: List[int] = dataclasses.field(default_factory=list)   # indices this job runs (spec indices/limit or all)
    render_tasks: collections.deque = dataclasses.field(default_factory=collections.deque)   # the render side channel
    render_inflight: int = 0
    render_queued: set = dataclasses.field(default_factory=set)
    main_drained: bool = False     # the main chain has no more work (then the render workers may stop when idle)

    @property
    def n(self) -> int:
        return len(self.sweep["configs"])

    @property
    def name(self) -> str:
        return self.sweep["sweep_name"]


class Worker:
    def __init__(self, driver: "Driver", wid: int, run: SweepRun, gpu: Optional[str], slot: int, render: bool = False):
        self.driver, self.wid, self.run, self.gpu, self.slot = driver, wid, run, gpu, slot
        self.render = render        # a render worker takes only render tasks (CPU, no server)
        self.proc: Optional[subprocess.Popen] = None
        self.task: Optional[Dict] = None
        self.ready = False
        self.restarts = 0
        self.released = False       # stopped by the driver because its sweep had nothing for it (not a crash)
        self.eof_seen = False       # its exit event has been handled (the slot was offered to another sweep)

    def build_env(self) -> tuple:
        """The worker's environment and its --hostnames."""
        d = self.driver
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = cuda_visible(self.gpu)
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
            env[var] = str(d.args.threads_per_worker)
        env.setdefault("WANDB_SILENT", "true")
        if d.args.trust_store:
            env["AD_DIFF_TRUST_STORE"] = "1"      # the worker skips the benchmark-tree checks
        n_workers = max(d.n_workers, 1)
        for role in ("vlm", "llm", "clip"):
            budget = getattr(d.args, f"inflight_{role}")
            if budget:
                env[f"AD_DIFF_INFLIGHT_{role.upper()}"] = str(max(1, math.ceil(budget / n_workers)))
        ep = d.endpoints_for(self.slot)
        env["AD_DIFF_VLLM_PORT"] = ep["vlm"][1]
        env["AD_DIFF_CLIP_PORT"] = ep["clip"][1]
        # every clip replica (for the embedding client's retries), the text replica(s), the per-worker text in-flight cap
        if (d.args.clip_endpoints or "none").lower() != "none":
            env["AD_DIFF_CLIP_ENDPOINTS_ALL"] = ",".join(f"{h}:{p}" for h, p in d.endpoints["clip"])
        if d.args.clip_text_endpoints and d.args.clip_text_endpoints.lower() != "none":
            env["AD_DIFF_CLIP_TEXT_ENDPOINTS"] = ",".join(f"{h}:{p}" for h, p in parse_endpoints(d.args.clip_text_endpoints, DEFAULT_PORTS["clip"]))
        env["AD_DIFF_CLIP_TEXT_INFLIGHT"] = str(max(1, d.args.clip_text_inflight))
        hostnames = {"vlm_hostname": ep["vlm"][0], "proposer_llm_hostname": ep["proposer_llm"][0],
                     "eval_llm_hostname": f"{ep['llm'][0]}:{ep['llm'][1]}", "clip_hostname": f"{ep['clip'][0]}:{ep['clip'][1]}"}
        return env, hostnames

    def start(self) -> None:
        d = self.driver
        env, hostnames = self.build_env()
        ep = d.endpoints_for(self.slot)
        r, w = os.pipe()
        cmd = [sys.executable, "-u", "-m", "sweeps.sweep_worker", "--store", d.store.root, "--sweep-key", self.run.key,
               "--hostnames", json.dumps(hostnames), "--result-fd", str(w)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, pass_fds=(w,), env=env, cwd=REPO, text=True, bufsize=1)
        os.close(w)
        self.ready = False
        threading.Thread(target=self._reader, args=(r,), name=f"worker-{self.wid}-reader", daemon=True).start()
        log(f"[driver] {'render worker' if self.render else 'worker'} {self.wid} started for sweep \"{self.run.name}\" (pid {self.proc.pid}, gpu {self.gpu if self.gpu is not None else 'none'}, "
            f"vlm {ep['vlm'][0]}:{ep['vlm'][1]}, llm {ep['llm'][0]}:{ep['llm'][1]}, clip {ep['clip'][0]}:{ep['clip'][1]})")

    def _reader(self, fd: int) -> None:
        with os.fdopen(fd) as f:
            for line in f:
                try:
                    self.driver.events.put((self.wid, json.loads(line)))
                except json.JSONDecodeError:
                    self.driver.events.put((self.wid, {"worker": "garbage", "line": line[:200]}))
        self.driver.events.put((self.wid, {"worker": "eof"}))

    def send(self, task: Dict) -> None:
        self.task = task
        self.proc.stdin.write(json.dumps(task) + "\n")
        self.proc.stdin.flush()

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self, timeout: float = 30.0) -> None:
        if self.proc is None:
            return
        try:
            if self.alive:
                self.proc.stdin.write(json.dumps({"task": "exit"}) + "\n")
                self.proc.stdin.flush()
            self.proc.wait(timeout=timeout)
        except Exception:  # noqa: BLE001
            self.proc.kill()
            try:
                self.proc.wait(timeout=10)
            except Exception:  # noqa: BLE001
                pass


class Driver:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.store = Store(args.store)
        self.stages = [s.strip() for s in args.stages.split(",") if s.strip()]
        bad = [s for s in self.stages if s not in STAGES]
        if bad or [s for s in STAGES if s in self.stages] != self.stages:
            raise SystemExit(f"--stages must be a subset of {','.join(STAGES)} in that order, got {args.stages!r}")
        # With render workers, render is a side channel fed by finished rank stages and run by separate CPU processes;
        # without them (--render-workers 0) it is an ordinary stage of the chain / phase sequence.
        self.render_side = "render" in self.stages and args.render_workers > 0
        self.chain_stages = [s for s in self.stages if not (s == "render" and self.render_side)]
        # An extra judge runs under its own label (--judge-label, optionally --evaluator-override) and only judges.
        self.extra_label = args.judge_label
        if self.extra_label and self.stages != ["judge"]:
            raise SystemExit(f"--judge-label runs the judge only: use --stages judge (got {args.stages!r})")
        if args.evaluator_override and not self.extra_label:
            raise SystemExit("--evaluator-override needs --judge-label (an extra judge's verdicts live under its label)")
        self.runs: List[SweepRun] = []
        self.events: "queue.Queue" = queue.Queue()
        self.workers: Dict[int, Worker] = {}
        self.stop_flag = False
        self.stop_reason = ""
        self.job = os.environ.get("SLURM_JOB_ID", "")
        self.endpoints = {role: parse_endpoints(getattr(args, f"{role}_endpoints") or "none", DEFAULT_PORTS[role])
                          for role in ("vlm", "llm", "clip")}
        self.endpoints["proposer_llm"] = (parse_endpoints(args.proposer_llm_endpoints, DEFAULT_PORTS["proposer_llm"])
                                          if args.proposer_llm_endpoints else self.endpoints["vlm"])
        gpus = [] if (args.client_gpus or "none").lower() == "none" else [g.strip() for g in args.client_gpus.split(",") if g.strip()]
        self.gpus: List[Optional[str]] = gpus or [None]
        # Worker SLOTS: each keeps its GPU (group) across restarts and hand-overs (_start_worker(wid, run, w.slot)).
        n_slots = args.workers or (len(gpus) * args.workers_per_gpu if gpus else args.workers_per_gpu)
        self.slot_gpus: List[Optional[str]] = [self.gpus[i % len(self.gpus)] for i in range(n_slots)]
        self.n_workers = len(self.slot_gpus)
        self.validity_log = validity_log_path()
        self.exit_code = 0

    # ---- endpoints per worker slot ------------------------------------------------------------------------------------
    def endpoints_for(self, slot: int) -> Dict:
        """One replica per role per worker slot (slot modulo the number of replicas)."""
        return {role: lst[slot % len(lst)] for role, lst in self.endpoints.items()}

    # ---- sweeps -----------------------------------------------------------------------------------------------------
    def prepare(self) -> None:
        here = os.getcwd()
        os.chdir(REPO)   # spec and base_config paths are repo-relative; the flattened configs go to <store>/<key>/flattened/
        seen_keys: Dict[str, str] = {}
        try:
            for path in self.args.sweep:
                spec = E.SweepSpec.load(path, check_data=not self.args.trust_store)
                key = E.sweep_key(spec)
                if key in seen_keys:
                    raise SystemExit(f"--sweep {path}: key {key!r} is already used by --sweep {seen_keys[key]} in this job; "
                                     f"two sweeps need two keys (a resume of one sweep is one --sweep)")
                seen_keys[key] = path
                existing = self.store.load_sweep(key)
                if self.args.trust_store:
                    # A judge-only or publish-only job on a machine without the benchmark tree: the store is complete.
                    # Relocate the flattened configs if the store moved; no enumeration, no version check.
                    if existing is None:
                        raise SystemExit(f"--trust-store: sweep {key} is not in the store {self.store.root}")
                    sweep = existing
                    moved = 0
                    for c in sweep["configs"]:
                        if not os.path.exists(c["cfg_file"]):
                            here_path = os.path.join(self.store.sweep_dir(key), "flattened", os.path.basename(os.path.dirname(c["cfg_file"])),
                                                     os.path.basename(c["cfg_file"]))
                            if not os.path.exists(here_path):
                                raise SystemExit(f"--trust-store: flattened config missing for config {c['index']}: {c['cfg_file']} (nor {here_path})")
                            c["cfg_file"] = here_path
                            moved += 1
                    if moved:
                        self.store.save_sweep(key, sweep)
                        log(f"[driver] sweep {key}: {moved} flattened config path(s) relocated under {self.store.sweep_dir(key)} (store moved?)")
                    try:
                        E.check_unique_cfg_files(sweep["configs"], f"sweep {key} (store)")
                    except ValueError as e:
                        raise SystemExit(str(e))
                    selected = E.selected_indices(spec, len(sweep["configs"]))
                    log(f"Trusting the store for sweep \"{sweep['sweep_name']}\": {len(sweep['configs'])} configs, {len(selected)} selected")
                    sweep["_selected"] = selected
                    self.runs.append(SweepRun(key=key, spec=spec, sweep=sweep, selected=selected))
                    continue
                enum = E.enumerate_configs(spec)
                if existing is None:
                    sweep_name = E.new_sweep_name(spec)
                    for ln in E.start_lines(spec, sweep_name, None):
                        log(ln)
                    configs = []
                    for e in enum["entries"]:
                        cfg_file = E.write_flat_config(spec, sweep_name, e, enum["info"], root=self.store.sweep_dir(key))
                        configs.append({"index": e["index"], "cfg_path": e["cfg_path"], "cfg_file": cfg_file, "difficulty": e["difficulty"]})
                    try:
                        E.check_unique_cfg_files(configs, f"sweep {key}")   # unique by construction; a guard, not a hope
                    except ValueError as e:
                        raise SystemExit(str(e))
                    spec_dict = {k: v for k, v in dataclasses.asdict(spec).items() if k != "spec_path"}
                    sweep = self.store.init_sweep(key, spec_dict, sweep_name, configs)
                else:
                    sweep = existing
                    for f in ("root_seed", "base_config", "bench_root", "kind", "purity", "concentration", "rng_base_bench_root", "difference_mode"):
                        if str(sweep["spec"].get(f)) != str(getattr(spec, f)):
                            raise SystemExit(f"sweep {key}: the store was created with {f}={sweep['spec'].get(f)!r}, the spec says {getattr(spec, f)!r}; "
                                             f"use another key for a different sweep")
                    if len(sweep["configs"]) != len(enum["entries"]):
                        raise SystemExit(f"sweep {key}: the store holds {len(sweep['configs'])} configs, the bench-root now enumerates {len(enum['entries'])}")
                    try:
                        E.check_unique_cfg_files(sweep["configs"], f"sweep {key} (store)")   # a store with collisions must not resume
                    except ValueError as e:
                        raise SystemExit(str(e))
                    # a store that was moved (or copied for a --needs dry run) keeps the old absolute cfg_file paths in
                    # sweep.json: rewrite the flattened configs under THIS store and record where they are now, for
                    # roles_for (--needs) and the workers, which read cfg_file from sweep.json
                    moved = 0
                    for e, c in zip(enum["entries"], sweep["configs"]):
                        if not os.path.exists(c["cfg_file"]):
                            c["cfg_file"] = E.write_flat_config(spec, sweep["sweep_name"], e, enum["info"], root=self.store.sweep_dir(key))
                            moved += 1
                    if moved:
                        self.store.save_sweep(key, sweep)
                        log(f"[driver] sweep {key}: {moved} flattened config(s) rewritten under {self.store.sweep_dir(key)} (store moved?)")
                    sel = E.selected_indices(spec, len(sweep["configs"]))
                    pending_first = min([i for s in self.stages for i in self.store.pending(key, s, len(sweep["configs"]), self.args.retry_failed, indices=sel)] or [sel[0]])
                    for ln in E.start_lines(spec, sweep["sweep_name"], pending_first):
                        log(ln)
                    log(f"Using root seed: {spec.root_seed}. To reproduce this run, set root_seed to this value.")
                info = enum["info"]
                if info.get("n_dupes"):
                    log(f"  ({info['n_dupes']} duplicate path(s) dropped: the bench-root reaches the same config file through compatibility symlinks)")
                log(f"Found {len(sweep['configs'])} config files to run.")
                selected = E.selected_indices(spec, len(sweep["configs"]))
                if len(selected) != len(sweep["configs"]):
                    log(f"Selected {len(selected)} of {len(sweep['configs'])} configs (indices {selected[:12]}{'...' if len(selected) > 12 else ''}); "
                        f"indices and seeds are those of the full enumeration")
                sweep["_selected"] = selected
                self.runs.append(SweepRun(key=key, spec=spec, sweep=sweep, selected=selected))
        finally:
            os.chdir(here)

    # ---- --needs ----------------------------------------------------------------------------------------------------
    def _pending(self, run: SweepRun, stage: str) -> List[int]:
        """Configs with work left for `stage` in this job: an extra judge's label or the stage itself."""
        if stage == "judge" and self.extra_label:
            return self.store.pending_judge(run.key, self.extra_label, run.n, self.args.retry_failed, indices=run.selected)
        return self.store.remaining(run.key, stage, run.n, self.args.retry_failed, indices=run.selected)

    def print_needs(self) -> None:
        """Dry run: per sweep and stage, how many configs have work left and which servers that work needs."""
        agg = {s: {"pending": 0, "roles": set()} for s in self.stages}
        for run in self.runs:
            for s in self.stages:
                pending = self._pending(run, s)
                n = len(pending)
                # always: `pending` says whether there is work, `roles` what it needs -- from the effective configs of
                # the pending configs (all selected ones when nothing is pending, so the roles never read as "none" for
                # a finished stage that did need a server)
                cfg_files = [run.sweep["configs"][i]["cfg_file"] for i in (pending or run.selected)]
                roles = roles_for(run.spec.base_config, s, cfg_files, evaluator_override=self.args.evaluator_override)
                label = f" label={self.extra_label}" if (s == "judge" and self.extra_label) else ""
                log(f"=== NEEDS-SWEEP key={run.key} stage={s}{label} pending={n} roles={','.join(roles) or 'none'}")
                agg[s]["pending"] += n
                agg[s]["roles"].update(roles)
        for s in self.stages:
            log(f"=== NEEDS stage={s} pending={agg[s]['pending']} roles={','.join(sorted(agg[s]['roles'])) or 'none'}")

    # ---- task building ----------------------------------------------------------------------------------------------
    def _extra_judge_task(self, index: int) -> Dict:
        return {"index": index, "stages": ["judge"], "judge_label": self.extra_label, "evaluator_override": self.args.evaluator_override}

    def _resident_tasks(self, run: SweepRun) -> collections.deque:
        tasks = collections.deque()
        if self.extra_label:
            for i in self.store.pending_judge(run.key, self.extra_label, run.n, self.args.retry_failed, indices=run.selected):
                tasks.append(self._extra_judge_task(i))
            return tasks
        for i in run.selected:
            st = self.store.status(run.key, i)
            needed = []
            for s in self.chain_stages:
                state = self.store.stage_state(st, s)
                if state == "skipped":
                    break
                dep = STAGE_DEPS[s]
                dep_ok = dep is None or dep in needed or self.store.stage_state(st, dep) == "done"
                if (state in ("pending", "running") or (self.args.retry_failed and state == "failed")) and dep_ok:
                    needed.append(s)      # a stage whose dependency this task runs first, or already done
            if needed:
                tasks.append({"index": i, "stages": needed})
        return tasks

    def _phase_tasks(self, run: SweepRun, stage: str) -> collections.deque:
        if stage == "judge" and self.extra_label:
            return collections.deque(self._extra_judge_task(i) for i in
                                     self.store.pending_judge(run.key, self.extra_label, run.n, self.args.retry_failed, indices=run.selected))
        return collections.deque({"index": i, "stages": [stage]} for i in self.store.pending(run.key, stage, run.n, self.args.retry_failed, indices=run.selected))

    def _queue_render(self, run: SweepRun, index: int) -> None:
        """A finished rank stage (or one found done at start) feeds the render side channel once."""
        if index not in run.render_queued:
            run.render_queued.add(index)
            run.render_tasks.append({"index": index, "stages": ["render"]})

    def _refill(self, run: SweepRun) -> bool:
        """Next batch of tasks for a sweep; False when the sweep has no more work (or is aborted/stopped)."""
        if run.aborted or self.stop_flag:
            return False
        if self.args.mode == "resident":
            if run.phase >= 0:
                return False
            run.phase = 0
            run.tasks = self._resident_tasks(run)
            return bool(run.tasks)
        while run.phase + 1 < len(self.chain_stages):
            run.phase += 1
            run.tasks = self._phase_tasks(run, self.chain_stages[run.phase])
            log(f"[driver] sweep \"{run.name}\": phase {self.chain_stages[run.phase]}, {len(run.tasks)} config(s) pending")
            if run.tasks:
                return True
        return False

    # ---- worker placement ---------------------------------------------------------------------------------------------
    # A freed slot goes to the sweep with the fewest workers of its kind among those with queued tasks; an idle worker
    # at its sweep's phase barrier leaves for a sweep with queued work; the main loop ends only once every worker's exit
    # event (where slots move) has been handled.
    def _workers_on(self, run: SweepRun, render: bool) -> int:
        return sum(1 for w in self.workers.values() if w.alive and w.render == render and w.run is run)

    def _main_drained(self, run: SweepRun) -> bool:
        """Nothing queued, nothing in flight and no next phase (or aborted, or stopping): the main chain of `run` is over for
        this job. The probe loads the next phase when one can start, so a sweep without a worker has its tasks ready."""
        if not run.main_drained and not run.tasks and not run.inflight and not self._refill(run):
            run.main_drained = True
        return run.main_drained

    def _takers(self, render: bool, exclude: Optional[SweepRun] = None) -> List[SweepRun]:
        """Where a free slot should go, best first: the sweeps with queued tasks of the worker's kind, the one with the fewest
        workers of that kind on it first, then the most queued tasks, then list order. A render worker with no figure
        queued anywhere is kept on a sweep whose main chain can still produce one."""
        runs = [r for r in self.runs if r is not exclude]
        if render:
            cands = [r for r in runs if r.render_tasks] or [r for r in runs if not self._main_drained(r)]
            return sorted(cands, key=lambda r: (self._workers_on(r, True), -len(r.render_tasks)))
        cands = []
        for r in runs:
            if not r.tasks:
                self._main_drained(r)           # loads the next phase if one can start now
            if r.tasks:
                cands.append(r)
        return sorted(cands, key=lambda r: (self._workers_on(r, False), -len(r.tasks)))

    def _work_elsewhere(self, run: SweepRun, render: bool) -> Optional[SweepRun]:
        """A sweep other than `run` with more queued tasks of this kind than workers on it: an idle worker leaves for it
        instead of waiting at its own sweep's barrier."""
        for r in self._takers(render, exclude=run):
            if len(r.render_tasks if render else r.tasks) > self._workers_on(r, render):
                return r
        return None

    # ---- run --------------------------------------------------------------------------------------------------------
    def _install_signals(self) -> None:
        def handler(signum, frame):
            self.stop_flag = True
            self.stop_reason = f"signal {signum}"
            log(f"[driver] stop requested by signal {signum}: finishing in-flight stages, taking no new work")
        for sig in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, handler)

    def _marker(self, run: SweepRun, index: int, stage: str) -> None:
        cfg = run.sweep["configs"][index]
        if stage == "propose":
            log(f"Running config {index}/{run.n}: {cfg['cfg_file']}")
        else:
            log(f"Resuming config {index}/{run.n} stage={stage}: {cfg['cfg_file']}")

    def _validity(self, line: str) -> None:
        with open(self.validity_log, "a") as f:
            f.write(line if line.endswith("\n") else line + "\n")

    def _on_failure(self, run: SweepRun, index: int, stage: str, ev: Dict) -> None:
        cfg = run.sweep["configs"][index]
        kind = ev.get("exit_kind")
        where = f"config {cfg['cfg_file']} (original config {cfg['cfg_path']}, run number{index})"
        if ev["state"] == "skipped":      # exit 3: insufficient images -> skip and continue, as the scripts do
            self.store.set_stage(run.key, index, stage, "skipped", exit_kind=kind, error=ev.get("error"), finished=time.time())
            self._validity(f"ERROR:   {run.name}: INSUFFICIENT-IMAGES: run for {where} was skipped due to insufficient images given "
                           f"concentration {run.spec.concentration}, continuing sweep.")
            log(f"Sweep {run.name}: Run for {where} signaled to skip run due to insufficient images. Continuing sweep.")
            return
        self.store.set_stage(run.key, index, stage, "failed", exit_kind=kind, error=ev.get("error"), traceback=ev.get("traceback"), finished=time.time())
        log(f"[driver] stage {stage} of config {index} FAILED ({ev.get('error', '?')[:300]})")
        if run.spec.no_abort_on_skipped or self.args.no_abort_on_skipped:
            self._validity(f"WARNING: {run.name}: FLAG: run for {where} was skipped due to general error, continuing sweep as per flag.")
            log(f"Sweep {run.name}: Run for {where} was skipped, continuing sweep as per flag.")
            return
        run.aborted = True
        run.tasks.clear()
        self.exit_code = 1
        log(f"Sweep {run.name}: Run for {where} signaled to stop sweep.")

    def _check_stranded(self) -> None:
        """Queued work with no main worker alive and none about to restart (every start failed or crashed MAX_RESTARTS
        times): stop with exit 1 instead of waiting forever for figures from tasks nobody would take."""
        if self.stop_flag:
            return
        mains = [w for w in self.workers.values() if not w.render]
        if any(w.alive for w in mains) or any(w.proc is not None and not w.eof_seen for w in mains):
            return
        stranded = [r for r in self.runs if r.tasks and not r.aborted]
        if mains and stranded:
            self.stop_flag = True
            self.stop_reason = "no worker left for queued tasks"
            self.exit_code = 1
            log(f"[driver] stop: no worker left for {sum(len(r.tasks) for r in stranded)} queued task(s) of "
                + ", ".join(f'"{r.name}"' for r in stranded) + " (every worker start failed); exit 1")

    def _start_worker(self, wid: int, run: SweepRun, slot: int, render: bool = False) -> Worker:
        if render:
            w = Worker(self, wid, run, None, slot, render=True)          # render workers: CPU only
        else:
            w = Worker(self, wid, run, self.slot_gpus[slot], slot)
        w.start()
        self.workers[wid] = w
        return w

    def _on_judge_label_failure(self, run: SweepRun, index: int, ev: Dict) -> None:
        """An extra judge's failure: recorded under its label; the sweep stops unless the no-abort flag is set."""
        cfg = run.sweep["configs"][index]
        self.store.set_judge(run.key, index, self.extra_label, "failed", exit_kind=ev.get("exit_kind"), error=ev.get("error"),
                             traceback=ev.get("traceback"), finished=time.time())
        log(f"[driver] judge {self.extra_label} of config {index} FAILED ({ev.get('error', '?')[:300]})")
        if run.spec.no_abort_on_skipped or self.args.no_abort_on_skipped:
            self._validity(f"WARNING: {run.name}: FLAG: judge {self.extra_label} for config {cfg['cfg_file']} failed, continuing sweep as per flag.")
            return
        run.aborted = True
        run.tasks.clear()
        self.exit_code = 1
        log(f"Sweep {run.name}: judge {self.extra_label} for config {cfg['cfg_file']} (run number{index}) signaled to stop sweep.")

    def run(self) -> int:
        self._install_signals()
        mode = self.args.publish
        publisher = None
        if mode == "live":
            publisher = Publisher(self.store, [r.sweep for r in self.runs], mode=os.environ.get("WANDB_MODE") or None, log=log)
            publisher.start()
        active = [r for r in self.runs if self._refill(r)]
        # the render side channel starts with every config whose rank is done and render is not
        if self.render_side:
            for run in self.runs:
                for i in self.store.pending(run.key, "render", run.n, self.args.retry_failed, indices=run.selected):
                    self._queue_render(run, i)
        render_active = [r for r in self.runs if r.render_tasks or r in active] if self.render_side else []
        if not active and not any(r.render_tasks for r in self.runs):
            log("[driver] nothing to do: every requested stage is done")
        # workers: round-robin over the sweeps with work; a worker serves one sweep, its SLOT moves to the sweep that needs
        # hands most once it has nothing to take (release() below, _takers)
        next_wid = 0
        for slot in range(self.n_workers):
            if not active:
                break
            run = active[slot % len(active)]
            self._start_worker(next_wid, run, slot)
            next_wid += 1
        for k in range(self.args.render_workers if self.render_side else 0):
            if not render_active:
                break
            run = render_active[k % len(render_active)]
            self._start_worker(next_wid, run, k, render=True)
            next_wid += 1
        for run in self.runs:
            if run not in active:
                run.main_drained = True

        def release(w: Worker, why: str) -> None:
            """Stop an idle worker; its exit event, handled below, hands its slot to the sweep that needs it most."""
            w.released = True
            log(f"[driver] {'render worker' if w.render else 'worker'} {w.wid} leaves sweep \"{w.run.name}\": {why}")
            w.stop()

        def dispatch(w: Worker) -> bool:
            run = w.run
            if w.task is not None or not w.ready:
                return False
            if self.stop_flag:
                w.stop()
                return False
            if w.render:
                if run.render_tasks:
                    t = run.render_tasks.popleft()
                    t["task"] = "run"
                    t["run_id"] = self.store.ensure_run_id(run.key, t["index"])
                    run.render_inflight += 1
                    w.send(t)
                    return True
                other = self._work_elsewhere(run, render=True)
                if other is not None:
                    release(w, f"no figure to draw here, {len(other.render_tasks)} queued for \"{other.name}\"")
                elif all(self._main_drained(r) for r in self.runs) and not any(r.render_tasks for r in self.runs):
                    release(w, "no sweep can produce a figure any more")
                return False            # otherwise a rank in flight somewhere may still queue a figure
            if not run.tasks:
                if self._main_drained(run):         # nothing queued, nothing in flight, no next phase (or aborted)
                    release(w, "sweep drained")
                    return False
                if not run.tasks:                   # the phase barrier: this phase's in-flight tasks end before the next starts
                    other = self._work_elsewhere(run, render=False)
                    if other is not None:
                        release(w, f"idle at the phase barrier, {len(other.tasks)} task(s) queued for \"{other.name}\"")
                    return False
            t = run.tasks.popleft()
            t["task"] = "run"
            t["run_id"] = self.store.ensure_run_id(run.key, t["index"])
            run.inflight += 1
            w.send(t)
            return True

        none_alive_since: Optional[float] = None
        while True:
            for w in list(self.workers.values()):
                if w.alive:
                    dispatch(w)
            live = [w for w in self.workers.values() if w.alive]
            self._check_stranded()
            if not live:
                # the exits of the workers dispatch() just stopped are still in the event queue, and the eof handler
                # below is where a slot moves to another sweep: leave only once every exit has been handled
                unseen = [w.wid for w in self.workers.values() if w.proc is not None and not w.eof_seen]
                if not unseen:
                    break
                if none_alive_since is None:
                    none_alive_since = time.monotonic()
                if time.monotonic() - none_alive_since > EOF_GRACE:
                    log(f"[driver] WARNING: no worker alive and the exit of worker(s) {unseen} not seen within {EOF_GRACE:.0f} s; leaving")
                    break
            else:
                none_alive_since = None
            try:
                wid, ev = self.events.get(timeout=1.0)
            except queue.Empty:
                continue
            w = self.workers.get(wid)
            if w is None:
                continue
            run = w.run
            if "worker" in ev:
                if ev["worker"] == "ready":
                    w.ready = True
                elif ev["worker"] == "eof":
                    rc = w.proc.poll()
                    w.eof_seen = True
                    if w.task is not None:   # died mid-task
                        idx = w.task["index"]
                        stage = next((s for s in w.task["stages"] if self.store.stage_state(self.store.status(run.key, idx), s) == "running"), w.task["stages"][0])
                        crash = {"state": "failed", "exit_kind": "crash", "error": f"worker {wid} died (rc {rc}) during {stage}"}
                        if w.task.get("judge_label"):
                            self._on_judge_label_failure(run, idx, crash)
                        else:
                            self._on_failure(run, idx, stage, crash)
                        if w.render:
                            run.render_inflight -= 1
                        else:
                            run.inflight -= 1
                        w.task = None
                    w.ready = False
                    log(f"[driver] {'render worker' if w.render else 'worker'} {wid} exited (rc {rc}{', released' if w.released else ''})")
                    has_work = (run.render_tasks or run.render_inflight) if w.render else (run.tasks or run.inflight)
                    if not w.released and has_work and w.restarts < MAX_RESTARTS and not self.stop_flag and not run.aborted:
                        nw = self._start_worker(wid, run, w.slot, render=w.render)      # a crash: the same sweep again
                        nw.restarts = w.restarts + 1
                    elif not self.stop_flag:
                        # the slot goes to the sweep that needs hands most (_takers); a worker that crashed out of a
                        # sweep with work left is not sent back to it
                        takers = self._takers(w.render, exclude=run if (has_work and not w.released) else None)
                        if takers:
                            self._start_worker(wid, takers[0], w.slot, render=w.render)
                elif ev["worker"] == "fatal":
                    log(f"[driver] worker {wid} fatal: {ev.get('error')}")
                    self.exit_code = 1
                continue
            idx, stage = ev["index"], ev.get("stage")
            if ev.get("task_done"):
                w.task = None
                if w.render:
                    run.render_inflight -= 1
                else:
                    run.inflight -= 1
                continue                # dispatch() refills or stops this worker on the next loop
            label = ev.get("label")
            if label:                   # an extra judge: its own bookkeeping under the label
                if ev["state"] == "running":
                    self.store.set_judge(run.key, idx, label, "running", started=time.time(), worker=wid, job=self.job)
                    log(f"Resuming config {idx}/{run.n} stage=judge:{label}: {run.sweep['configs'][idx]['cfg_file']}")
                elif ev["state"] == "done":
                    self.store.set_judge(run.key, idx, label, "done", seconds=ev.get("seconds"), finished=time.time())
                    log(f"[driver] config {idx}/{run.n} judge {label} done ({' '.join(f'{k}={v:.1f}s' for k, v in (ev.get('seconds') or {}).items())})")
                else:
                    self._on_judge_label_failure(run, idx, ev)
                continue
            if ev["state"] == "running":
                self.store.set_stage(run.key, idx, stage, "running", started=time.time(), worker=wid, job=self.job)
                self._marker(run, idx, stage)
            elif ev["state"] == "done":
                self.store.set_stage(run.key, idx, stage, "done", seconds=ev.get("seconds"), finished=time.time())
                secs = ev.get("seconds") or {}
                log(f"[driver] config {idx}/{run.n} {stage} done ({' '.join(f'{k}={v:.1f}s' for k, v in secs.items())})")
                if stage == "rank" and self.render_side and not self.stop_flag:
                    self._queue_render(run, idx)
            else:
                self._on_failure(run, idx, stage, ev)
        # ---- end
        stoppers = [threading.Thread(target=w.stop, name=f"stop-{w.wid}") for w in self.workers.values()]
        for t in stoppers:
            t.start()
        for t in stoppers:
            t.join()
        if publisher is not None:
            publisher.stop_event.set()
            publisher.join()
            if publisher.error:
                self.exit_code = 1
        for run in self.runs:
            left = run.tasks or run.render_tasks
            if not left:
                if self.extra_label:
                    left = bool(self.store.pending_judge(run.key, self.extra_label, run.n, indices=run.selected))
                else:
                    left = any(self.store.pending(run.key, s, run.n, indices=run.selected) for s in self.stages)
            if self.stop_flag and left:
                run.stopped_early = True
        self.summary()
        return self.exit_code

    def summary(self) -> None:
        for run in self.runs:
            c = self.store.counts(run.key, run.n, indices=run.selected)
            failed = sum(c[s]["failed"] for s in STAGES)
            skipped = c["propose"]["skipped"]
            if c["publish"]["failed"]:
                self.exit_code = max(self.exit_code, 1)
            log(f'=== DRIVER SUMMARY sweep="{run.name}" expected={len(run.selected)} proposed={c["propose"]["done"]} ranked={c["rank"]["done"]} '
                f'rendered={c["render"]["done"]} judged={c["judge"]["done"]} published={c["publish"]["done"]} skipped={skipped} failed={failed} '
                f'stopped_early={1 if run.stopped_early else 0}')
            if self.extra_label:
                states = [self.store.judge_state(self.store.status(run.key, i), self.extra_label) for i in run.selected]
                published = sum(1 for i in run.selected if self.extra_label in (self.store.status(run.key, i)["publish"].get("labels") or []))
                log(f'=== DRIVER JUDGE sweep="{run.name}" label={self.extra_label} done={states.count("done")} failed={states.count("failed")} '
                    f'pending={sum(1 for x in states if x in ("pending", "running"))} published={published}')


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", required=True, help="result store directory (created if absent; one sub-directory per sweep key)")
    ap.add_argument("--sweep", action="append", required=True, help="sweep spec YAML (repeatable; path relative to the repository root)")
    ap.add_argument("--mode", choices=("resident", "phased"), default="resident",
                    help="resident = a worker runs a config's stages one after the other; phased = every config of a sweep "
                         "finishes a stage before the next stage starts")
    ap.add_argument("--stages", default=",".join(STAGES), help=f"subset of {','.join(STAGES)}, in that order")
    ap.add_argument("--vlm-endpoints", default="none", help="host[:port][,...]; 'none' = no VLM server (a stage needing it fails loudly)")
    ap.add_argument("--llm-endpoints", default="none", help="the judge's server(s); 'none' = absent")
    ap.add_argument("--clip-endpoints", default="none", help="SigLIP 2 server(s); 'none' = absent")
    ap.add_argument("--clip-text-endpoints", default=None, help="SigLIP 2 replica(s) that take ONLY text requests (start them with "
                    "--max-num-seqs 1 so nothing is batched); unset = texts go to --clip-endpoints")
    ap.add_argument("--clip-text-inflight", type=int, default=1, help="text requests in flight per worker (default 1)")
    ap.add_argument("--proposer-llm-endpoints", default=None, help="default: the VLM endpoints (the proposer LLM is served by the VLM replicas)")
    ap.add_argument("--inflight-vlm", type=int, default=0, help="requests in flight to the VLM servers over all workers (0 = no cap)")
    ap.add_argument("--inflight-llm", type=int, default=0, help="the same for the judge's servers")
    ap.add_argument("--inflight-clip", type=int, default=0, help="the same for the SigLIP 2 servers")
    ap.add_argument("--client-gpus", default="none", help="comma list of GPU ids for the workers, or none; `a+b` is a GROUP of GPUs for one "
                    "worker, e.g. 0+1,2+3 = two workers with two GPUs each")
    ap.add_argument("--workers-per-gpu", type=int, default=1)
    ap.add_argument("--workers", type=int, default=None, help="total workers (overrides --workers-per-gpu x number of GPUs)")
    ap.add_argument("--threads-per-worker", type=int, default=4)
    ap.add_argument("--publish", choices=("live", "off", "only"), default="live",
                    help="live = publish each judged config to wandb while the sweep runs; off = store only; only = publish "
                         "what the store holds, run nothing")
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--no-abort-on-skipped", action="store_true")
    ap.add_argument("--needs", action="store_true", help="dry run: print pending counts and server roles per stage, then exit")
    ap.add_argument("--render-workers", type=int, default=2, help="CPU worker processes that draw the figures of finished rank stages "
                    "while the chain goes on (0: render runs inline as an ordinary stage)")
    ap.add_argument("--judge-label", default=None, help="run an EXTRA judge under this label (--stages judge); its verdicts are "
                    "published into the config's existing run under judge/<label>/")
    ap.add_argument("--evaluator-override", default=None, help="with --judge-label: a YAML whose evaluator block replaces the per-run one")
    ap.add_argument("--trust-store", action="store_true", help="no enumeration, no benchmark-tree checks: the store is complete "
                    "(judge or publish jobs on a machine without the benchmark)")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    d = Driver(args)
    d.prepare()
    if args.needs:
        d.print_needs()
        return 0
    if args.publish == "only":
        n = publish_pending(d.store, [r.sweep for r in d.runs], mode=os.environ.get("WANDB_MODE") or None, log=log, retry_failed=args.retry_failed)
        log(f"[driver] publish only: {n} run(s) published")
        d.summary()
        return d.exit_code
    return d.run()


if __name__ == "__main__":
    sys.exit(main())
