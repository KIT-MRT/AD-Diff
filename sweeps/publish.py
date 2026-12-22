"""Live publisher: one wandb run per judged config, replayed from the store's recorded events.

Also the `--publish only` path of the driver. A run is created once (fixed id from status.json); re-publishing a
config resumes that run instead of creating a twin. The run's summary gets the stage seconds in the shape
main._StageTimer.finish() writes (seconds/load ... seconds/total, seconds/per_image, n_images/group1|2).
"""
from __future__ import annotations

import threading
import time
import traceback
from typing import Callable, Dict, List, Optional

from sweeps.result_store import STAGES, Store
from sweeps.wandb_recorder import replay


def stage_summary(store: Store, key: str, index: int) -> Dict:
    secs: Dict[str, float] = {}
    n1 = n2 = 0
    for stage in STAGES:
        obj = store.load_stage_output(key, index, stage)
        secs.update(obj.get("seconds", {}))
        if stage == "propose":
            n1, n2 = obj.get("n_images", [0, 0])
    total = sum(secs.values())
    out = {f"seconds/{k}": v for k, v in secs.items()}
    out.update({"seconds/total": total, "seconds/per_image": total / max(n1 + n2, 1), "n_images/group1": n1, "n_images/group2": n2})
    return out


def _plain_summary(summary: Dict) -> Dict:
    """The run summary's scalar entries (numbers, strings, bools, lists of those): what the store records of a
    publish, so a store is self-describing without wandb (offline sessions keep the summary only in their .wandb log)."""
    def ok(v):
        return v is None or isinstance(v, (bool, int, float, str)) or (isinstance(v, list) and all(ok(x) for x in v))
    return {k: v for k, v in summary.items() if not k.startswith("_") and ok(v)}


def judge_label_of(store: Store, key: str, index: int) -> Optional[str]:
    """The first judge's label, from judge.json (None in a store written without labels)."""
    obj = store.load_stage_output(key, index, "judge")
    return obj.get("judge_label") or (obj.get("metrics") or {}).get("judge_label")


def publish_config(store: Store, key: str, index: int, mode: Optional[str] = None) -> Dict:
    st = store.status(key, index)
    if not st.get("run_id"):
        raise RuntimeError(f"config {index} of {key} has no run id")
    store.set_publish(key, index, "running", started=time.time())
    label = judge_label_of(store, key, index)
    extra = stage_summary(store, key, index)
    extra["judge_labels"] = [label] if label else []
    # the first judge keeps the unprefixed metrics of the run and is ALSO mirrored under judge/<label>/
    res = replay(store.config_dir(key, index), list(STAGES), st["run_id"], mode=mode, extra_summary=extra,
                 mirror={"judge": f"judge/{label}"} if label else None)
    store.set_publish(key, index, "done", run_id=res["run_id"], finished=time.time(), acc1=res["summary"].get("acc@1"),
                      labels=[label] if label else [], summary=_plain_summary(res["summary"]))
    return res


def publish_update(store: Store, key: str, index: int, label: str, mode: Optional[str] = None) -> Dict:
    """An extra judge's verdicts into the config's EXISTING run: only the judge_<label> events, every key under
    judge/<label>/, the summary's judge_labels extended. No new run, no re-logging of the other stages."""
    st = store.status(key, index)
    labels = sorted(set((st["publish"].get("labels") or []) + [label]))
    res = replay(store.config_dir(key, index), [f"judge_{label}"], st["run_id"], mode=mode,
                 extra_summary={"judge_labels": labels}, prefix={f"judge_{label}": f"judge/{label}"}, init_stages=list(STAGES))
    store.add_published_label(key, index, label, finished=time.time(), summary=_plain_summary(res["summary"]))
    return res


def publish_pending(store: Store, sweeps: List[Dict], mode: Optional[str] = None, log: Callable[[str], None] = print,
                    retry_failed: bool = False) -> int:
    n = 0
    for sw in sweeps:
        key, n_cfg = sw["key"], len(sw["configs"])
        for i in store.publishable(key, n_cfg, retry_failed=retry_failed, indices=sw.get("_selected")):
            try:
                res = publish_config(store, key, i, mode=mode)
                log(f"Published config {i}/{n_cfg} of sweep \"{sw['sweep_name']}\" as run {res['run_id']}")
                n += 1
            except Exception as e:  # noqa: BLE001 -- recorded on the config; the driver's exit code reports it
                store.set_publish(key, i, "failed", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-3000:])
                log(f"PUBLISH FAILED for config {i}/{n_cfg} of sweep \"{sw['sweep_name']}\": {type(e).__name__}: {e}")
        for i, label in store.update_publishable(key, n_cfg, indices=sw.get("_selected")):
            try:
                res = publish_update(store, key, i, label, mode=mode)
                log(f"Published judge {label} of config {i}/{n_cfg} of sweep \"{sw['sweep_name']}\" into run {res['run_id']}")
                n += 1
            except Exception as e:  # noqa: BLE001
                store.set_judge(key, i, label, "failed", error=f"publish: {type(e).__name__}: {e}", traceback=traceback.format_exc()[-3000:])
                log(f"PUBLISH FAILED for judge {label} of config {i}/{n_cfg} of sweep \"{sw['sweep_name']}\": {type(e).__name__}: {e}")
    return n


class Publisher(threading.Thread):
    """Polls the store and publishes judged configs while the workers run."""

    def __init__(self, store: Store, sweeps: List[Dict], mode: Optional[str] = None, period: float = 5.0, log=print):
        super().__init__(name="publisher", daemon=True)
        self.store, self.sweeps, self.mode, self.period, self.log = store, sweeps, mode, period, log
        self.stop_event = threading.Event()
        self.published = 0
        self.error: Optional[str] = None

    def run(self):
        while not self.stop_event.is_set():
            try:
                self.published += publish_pending(self.store, self.sweeps, mode=self.mode, log=self.log)
            except Exception as e:  # noqa: BLE001
                self.error = f"{type(e).__name__}: {e}"
                self.log(f"PUBLISHER ERROR: {self.error}")
            self.stop_event.wait(self.period)
        # final drain
        try:
            self.published += publish_pending(self.store, self.sweeps, mode=self.mode, log=self.log)
        except Exception as e:  # noqa: BLE001
            self.error = f"{type(e).__name__}: {e}"
