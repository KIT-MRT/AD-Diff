"""The sweep driver's result store: one directory per sweep and config, stage outputs at stage boundaries.

    <store>/<key>/sweep.json                       spec, sweep_name (wandb group), configs[{index, cfg_path, cfg_file, difficulty}]
    <store>/<key>/configs/<index:04d>/status.json  {run_id, stages: {propose|rank|render|judge: {state, ...}}, judges: {label: {...}},
                                                    publish: {state, labels, ...}}
                                     propose.json  datasets (as the proposer saw them), group_names, hypotheses, seconds
                                     rank.json     ranked_hypotheses, scored_hypotheses / scored_groundtruth rows (no figures),
                                                   render (figure labels), seconds (rank)
                                     rank_scores.npz  the per-image score vectors behind the rows (float32), for the render stage
                                     render.json   seconds (plots), n_figures -- the figures live in events_render / media/render
                                     judge.json    metrics, seconds (the first judge); judge_<label>.json for extra judges
                                     events_<stage>.jsonl, media/<stage>/   (sweeps/wandb_recorder.py; stage judge_<label> for extra judges)

status.json is written by the DRIVER only (workers report over their pipe); stage outputs and events are written by
the worker that runs the stage. Every write is temp-file + os.replace. States: pending | running | done | skipped |
failed. A config skipped at propose (too few images) is skipped at every later stage too.
"""
from __future__ import annotations

import dataclasses
import json
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional

import numpy as np

STAGES = ("propose", "rank", "render", "judge")
# What a stage needs before it can run: render and judge both follow rank and are independent of each
# other, so the figures render on separate worker processes while the judge runs; publish needs all four.
STAGE_DEPS = {"propose": None, "rank": "propose", "render": "rank", "judge": "rank"}
MAIN_STAGES = ("propose", "rank", "judge")   # the chain one worker runs for a config in resident mode; render is a side channel
STATES = ("pending", "running", "done", "skipped", "failed")


class _Encoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if dataclasses.is_dataclass(o):
            return dataclasses.asdict(o)
        if isinstance(o, (set, frozenset)):
            return sorted(o)
        raise TypeError(f"result store cannot serialise {type(o).__name__}: {o!r:.80}")


def write_json(path: str, obj: Any) -> None:
    tmp = f"{path}.tmp.{os.getpid()}.{threading.get_ident()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, cls=_Encoder)
    os.replace(tmp, path)


def read_json(path: str, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        return default


def _fresh_status(index: int) -> Dict:
    # `judges`: extra judges by label: {label: {state, ...}}; the first judge is `stages.judge` and keeps the unprefixed
    # metrics of the run. `publish.labels`: judge labels whose verdicts the run already carries.
    return {"index": index, "run_id": None, "stages": {s: {"state": "pending"} for s in STAGES}, "judges": {},
            "publish": {"state": "pending", "labels": []}}


class Store:
    def __init__(self, root: str):
        self.root = os.path.abspath(root)
        self._lock = threading.RLock()
        os.makedirs(self.root, exist_ok=True)

    # ---- paths ------------------------------------------------------------------------------------------------------
    def sweep_dir(self, key: str) -> str:
        return os.path.join(self.root, key)

    def config_dir(self, key: str, index: int) -> str:
        return os.path.join(self.root, key, "configs", f"{index:04d}")

    def stage_file(self, key: str, index: int, stage: str) -> str:
        return os.path.join(self.config_dir(key, index), f"{stage}.json")

    # ---- sweep level ------------------------------------------------------------------------------------------------
    def load_sweep(self, key: str) -> Optional[Dict]:
        return read_json(os.path.join(self.sweep_dir(key), "sweep.json"))

    def init_sweep(self, key: str, spec: Dict, sweep_name: str, configs: List[Dict]) -> Dict:
        os.makedirs(self.sweep_dir(key), exist_ok=True)
        sweep = {"key": key, "kind": spec["kind"], "spec": spec, "sweep_name": sweep_name, "root_seed": spec["root_seed"],
                 "configs": configs, "created": time.time()}
        write_json(os.path.join(self.sweep_dir(key), "sweep.json"), sweep)
        return sweep

    def save_sweep(self, key: str, sweep: Dict) -> None:
        """Re-write sweep.json (the driver updates `cfg_file` paths after the store was moved); keys starting with
        '_' are in-memory only (`_selected`)."""
        write_json(os.path.join(self.sweep_dir(key), "sweep.json"), {k: v for k, v in sweep.items() if not k.startswith("_")})

    # ---- config level -----------------------------------------------------------------------------------------------
    def status(self, key: str, index: int) -> Dict:
        return read_json(os.path.join(self.config_dir(key, index), "status.json")) or _fresh_status(index)

    def update(self, key: str, index: int, fn: Callable[[Dict], None]) -> Dict:
        with self._lock:
            st = self.status(key, index)
            fn(st)
            os.makedirs(self.config_dir(key, index), exist_ok=True)
            write_json(os.path.join(self.config_dir(key, index), "status.json"), st)
            return st

    def set_stage(self, key: str, index: int, stage: str, state: str, **fields) -> Dict:
        assert stage in STAGES and state in STATES, (stage, state)

        def fn(st):
            entry = st["stages"].setdefault(stage, {})
            entry.update(fields)
            entry["state"] = state
            if state == "skipped":  # a config skipped at one stage has nothing to run later
                for later in STAGES[STAGES.index(stage) + 1:]:
                    st["stages"][later] = {"state": "skipped", "reason": f"skipped at {stage}"}
        return self.update(key, index, fn)

    def set_publish(self, key: str, index: int, state: str, **fields) -> Dict:
        def fn(st):
            st["publish"].update(fields)
            st["publish"]["state"] = state
        return self.update(key, index, fn)

    # ---- extra judges by label ---------------------------------------------------------------------------------------
    @staticmethod
    def judge_state(st: Dict, label: str) -> str:
        return (st.get("judges") or {}).get(label, {}).get("state", "pending")

    def set_judge(self, key: str, index: int, label: str, state: str, **fields) -> Dict:
        assert state in STATES, state

        def fn(st):
            entry = st.setdefault("judges", {}).setdefault(label, {})
            entry.update(fields)
            entry["state"] = state
        return self.update(key, index, fn)

    def pending_judge(self, key: str, label: str, n_configs: int, retry_failed: bool = False, indices: Optional[List[int]] = None) -> List[int]:
        """Configs whose extra judge `label` still has to run: rank done, label pending/running (or failed with retry)."""
        out = []
        for i in self._idx(n_configs, indices):
            st = self.status(key, i)
            s = self.judge_state(st, label)
            if (s in ("pending", "running") or (retry_failed and s == "failed")) and self.stage_state(st, "rank") == "done":
                out.append(i)
        return out

    def add_published_label(self, key: str, index: int, label: str, **fields) -> Dict:
        """An extra judge's verdicts were published into the run: the label joins publish.labels, and the session's
        summary (as replay() returned it) is kept under publish.updates[label]."""
        def fn(st):
            labels = st["publish"].setdefault("labels", [])
            if label not in labels:
                labels.append(label)
            st["publish"].setdefault("updates", {})[label] = dict(fields)
        return self.update(key, index, fn)

    def update_publishable(self, key: str, n_configs: int, indices: Optional[List[int]] = None) -> List[tuple]:
        """(index, label) pairs whose extra judge is done but not yet published into the config's run (publish done)."""
        out = []
        for i in self._idx(n_configs, indices):
            st = self.status(key, i)
            if st["publish"].get("state") != "done":
                continue
            done_labels = st["publish"].get("labels") or []
            for label, entry in (st.get("judges") or {}).items():
                if entry.get("state") == "done" and label not in done_labels:
                    out.append((i, label))
        return out

    def ensure_run_id(self, key: str, index: int) -> str:
        from sweeps.wandb_recorder import new_run_id

        def fn(st):
            if not st.get("run_id"):
                st["run_id"] = new_run_id()
        return self.update(key, index, fn)["run_id"]

    def save_stage_output(self, key: str, index: int, stage: str, obj: Dict) -> None:
        os.makedirs(self.config_dir(key, index), exist_ok=True)
        write_json(self.stage_file(key, index, stage), obj)

    def load_stage_output(self, key: str, index: int, stage: str) -> Dict:
        obj = read_json(self.stage_file(key, index, stage))
        if obj is None:
            raise FileNotFoundError(f"{self.stage_file(key, index, stage)}: stage output missing (stage {stage} of config {index} not done?)")
        return obj

    # ---- queries ----------------------------------------------------------------------------------------------------
    def stage_state(self, st: Dict, stage: str) -> str:
        return st["stages"].get(stage, {}).get("state", "pending")

    @staticmethod
    def _idx(n_configs, indices):
        return list(range(n_configs)) if indices is None else list(indices)

    def pending(self, key: str, stage: str, n_configs: int, retry_failed: bool = False, indices: Optional[List[int]] = None) -> List[int]:
        """Configs whose `stage` still has to run: pending, or running (left by a dead job), or failed with
        --retry-failed; and whose dependency (STAGE_DEPS) is done. `indices` restricts the configs considered."""
        out = []
        prev = STAGE_DEPS[stage]
        for i in self._idx(n_configs, indices):
            st = self.status(key, i)
            s = self.stage_state(st, stage)
            if s in ("pending", "running") or (retry_failed and s == "failed"):
                if prev is None or self.stage_state(st, prev) == "done":
                    out.append(i)
        return out

    def remaining(self, key: str, stage: str, n_configs: int, retry_failed: bool = False, indices: Optional[List[int]] = None) -> List[int]:
        """Configs for which `stage` is still to do, whatever the state of the earlier stages (phase planning)."""
        out = []
        for i in self._idx(n_configs, indices):
            s = self.stage_state(self.status(key, i), stage)
            if s in ("pending", "running") or (retry_failed and s == "failed"):
                out.append(i)
        return out

    def publishable(self, key: str, n_configs: int, retry_failed: bool = False, indices: Optional[List[int]] = None) -> List[int]:
        out = []
        for i in self._idx(n_configs, indices):
            st = self.status(key, i)
            if all(self.stage_state(st, s) == "done" for s in STAGES) and (
                    st["publish"]["state"] in ("pending", "running") or (retry_failed and st["publish"]["state"] == "failed")):
                out.append(i)
        return out

    def counts(self, key: str, n_configs: int, indices: Optional[List[int]] = None) -> Dict:
        c = {s: {st: 0 for st in STATES} for s in STAGES}
        c["publish"] = {st: 0 for st in STATES}
        for i in self._idx(n_configs, indices):
            st = self.status(key, i)
            for s in STAGES:
                c[s][self.stage_state(st, s)] += 1
            c["publish"][st["publish"].get("state", "pending")] += 1
        return c
