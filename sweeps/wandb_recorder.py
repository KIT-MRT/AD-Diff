"""Record the wandb calls a pipeline stage makes, and replay them into a real run later.

The sweep driver runs `main.py`'s stages in worker processes, possibly in different jobs (phased mode), and creates
the wandb run only when a config is judged (live publishing from the result store). `main.py`, the components and
the baseline adapters (HypotheSAEs, ProtoSim) call the `wandb` MODULE directly -- `wandb.init`, `wandb.log`,
`wandb.summary[...]`, `wandb.config.update`, `wandb.run.id` -- so instead of threading a logger through every adapter,
a Recorder replaces those module attributes for the duration of a stage and writes what it sees to the config's store
directory:

    <config_dir>/events_<stage>.jsonl   one JSON object per call, in order: {"kind": "init"|"log"|"config"|"summary"|"finish", ...}
    <config_dir>/media/<stage>/...      the files behind wandb.Image objects (PNG/JPEG), referenced from the events

AD_DIFF_RECORD_MEDIA selects how the images are stored (for file systems with file-count quotas):
  loose (default)  the layout above;
  tar              the image files of a stage go into ONE file, `<config_dir>/media-<stage>.tar`, whose members are exactly
                   the loose paths (`media/<stage>/NNNN.jpg`, same bytes); the events are unchanged.
                   `cd <config_dir> && tar -xf media-<stage>.tar` restores the loose layout, and `replay()` extracts a
                   member on demand;
  off              no image is stored at all: each recorded image becomes a placeholder {"__wandb__": "Image", "path": null,
                   "caption": ..., "dropped": "AD_DIFF_RECORD_MEDIA=off"} in the events (the image is still validated, so a
                   broken one still fails), and replay() leaves it out: an image list loses it, a key holding only
                   dropped images is not logged, a table cell becomes None. Results, hypotheses, scores and verdicts are
                   unaffected; only the published run's pictures are missing.

`wandb.Image` and `wandb.Table` stay the real classes (they are plain containers until logged); their contents are
serialised at log time and rebuilt by `replay()`. The run id is drawn once per config (`new_run_id`) and handed to
every stage's Recorder, so `wandb.run.id` is the same in every phase and equals the id of the published run.

Unsupported value types raise at record time (fail fast): a stage that logs something this module cannot rebuild must
be noticed in a test, not discovered as a silently empty run.
"""
from __future__ import annotations

import io
import json
import os
import secrets
import shutil
import tarfile
import time
from typing import Any, Dict, List, Optional

import numpy as np
import wandb

_ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789"
_PATCHED = ("init", "log", "summary", "config", "run", "finish")


def new_run_id() -> str:
    """8 lowercase alphanumerics, the shape wandb draws itself."""
    return "".join(secrets.choice(_ALPHABET) for _ in range(8))


# ---- recorded objects -------------------------------------------------------------------------------------------
class _RecSummary(dict):
    """`wandb.summary`: final-state semantics (a dict); every write is also an event so the order is on record."""

    def __init__(self, rec: "Recorder"):
        super().__init__()
        self._rec = rec

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        self._rec._event("summary", data=self._rec._serialise({key: value}, f"summary[{key}]"))

    def update(self, other=None, **kw):
        d = dict(other or {}, **kw)
        super().update(d)
        self._rec._event("summary", data=self._rec._serialise(d, "summary.update"))


class _RecConfig(dict):
    """`wandb.config`: the run config as init() received it, plus later updates."""

    def __init__(self, rec: "Recorder"):
        super().__init__()
        self._rec = rec

    def __setitem__(self, key, value):
        super().__setitem__(key, value)
        self._rec._event("config", data=self._rec._serialise({key: value}, f"config[{key}]"))

    def update(self, other=None, allow_val_change=None, **kw):
        d = dict(other or {}, **kw)
        super().update(d)
        self._rec._event("config", data=self._rec._serialise(d, "config.update"))

    def __getattr__(self, name):  # wandb.config.key access
        try:
            return self[name]
        except KeyError as e:
            raise AttributeError(name) from e


class _RecRun:
    """`wandb.run`: the attributes the stages read."""

    def __init__(self, rec: "Recorder"):
        self._rec = rec
        self.id = rec.run_id
        self.summary = rec.summary
        self.config = rec.config
        self.dir = rec.media_dir
        self.name = None
        self.project = None
        self.group = None
        self.job_type = None
        self.notes = None
        self.entity = None
        self.url = None

    def log(self, data, step=None, commit=None):
        self._rec.log(data, step=step, commit=commit)

    def finish(self, *a, **k):
        self._rec.finish()


class Recorder:
    def __init__(self, config_dir: str, stage: str, run_id: str):
        self.config_dir = config_dir
        self.stage = stage
        self.run_id = run_id
        self.events_path = os.path.join(config_dir, f"events_{stage}.jsonl")
        self.media_dir = os.path.join(config_dir, "media", stage)
        self.summary = _RecSummary(self)
        self.config = _RecConfig(self)
        self.run = _RecRun(self)
        self._n_media = 0
        self._saved: Optional[dict] = None
        self._fh = None
        self.media_mode = media_mode()
        global _ANNOUNCED
        if self.media_mode == "tar" and not _ANNOUNCED:   # one line per process, so a job log shows the mode took effect
            print("[recorder] media=tar: media/<stage>/ of each config goes into media-<stage>.tar", flush=True)
            _ANNOUNCED = True
        if self.media_mode == "off" and not _ANNOUNCED:
            print("[recorder] media=off: images are NOT stored (placeholders in the events)", flush=True)
            _ANNOUNCED = True
        self.media_tar_path = os.path.join(config_dir, f"media-{stage}.tar")
        self._tar: Optional[tarfile.TarFile] = None

    # ---- install / uninstall --------------------------------------------------------------------------------------
    def install(self) -> "Recorder":
        """Replace the wandb module surface; a re-run of this stage starts from an empty record."""
        if self._saved is not None:
            raise RuntimeError("Recorder already installed")
        os.makedirs(self.config_dir, exist_ok=True)
        if os.path.isdir(self.media_dir):
            shutil.rmtree(self.media_dir)
        if os.path.exists(self.media_tar_path):
            os.remove(self.media_tar_path)
        if self.media_mode == "loose":
            os.makedirs(self.media_dir, exist_ok=True)
        # In tar mode neither media/<stage>/ nor the tar exists until a stage records its first image (opened in
        # _save_image): a stage without images costs no file at all. Nothing in the pipeline writes into wandb.run.dir,
        # so the absent directory is never needed; a writer would fail loudly, not silently.
        self._fh = open(self.events_path, "w")
        self._saved = {name: getattr(wandb, name) for name in _PATCHED}
        wandb.init = self.init
        wandb.log = self.log
        wandb.summary = self.summary
        wandb.config = self.config
        wandb.run = self.run
        wandb.finish = self.finish
        return self

    def uninstall(self) -> None:
        if self._saved is None:
            return
        for name, value in self._saved.items():
            setattr(wandb, name, value)
        self._saved = None
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        if self._tar is not None:
            self._tar.close()
            self._tar = None

    def __enter__(self):
        return self.install()

    def __exit__(self, *exc):
        self.uninstall()

    # ---- the wandb surface --------------------------------------------------------------------------------------
    def init(self, **kwargs):
        kw = {k: v for k, v in kwargs.items() if k != "settings"}
        if "config" in kw:
            dict.update(self.config, kw["config"])  # no event: part of init
            kw["config"] = self._serialise(kw["config"], "init.config")
        self._event("init", kwargs=kw, run_id=self.run_id)
        for attr in ("name", "project", "group", "job_type", "notes", "entity"):
            setattr(self.run, attr, kw.get(attr))
        return self.run

    def log(self, data: Dict[str, Any], step=None, commit=None):
        if not isinstance(data, dict):
            raise TypeError(f"wandb.log expects a dict, got {type(data).__name__}")
        self._event("log", data=self._serialise(data, "log"), step=step, commit=commit)

    def finish(self, *a, **k):
        self._event("finish")

    # ---- serialisation --------------------------------------------------------------------------------------------
    def _event(self, kind: str, **fields):
        if self._fh is None:
            raise RuntimeError("Recorder not installed")
        rec = {"kind": kind, "stage": self.stage}
        rec.update(fields)
        self._fh.write(json.dumps(rec) + "\n")
        self._fh.flush()

    def _save_image(self, im: "wandb.Image", where: str) -> dict:
        self._n_media += 1
        caption = getattr(im, "_caption", None)
        ext = "jpg" if (getattr(im, "_file_type", None) or getattr(im, "format", None) or "png") in ("jpg", "jpeg") else "png"
        name = f"{self._n_media:04d}.{ext}"
        dst = os.path.join(self.media_dir, name)
        rel = os.path.join("media", self.stage, name)
        pil = getattr(im, "image", None)
        src = getattr(im, "_path", None)
        if pil is None and not (src and os.path.exists(src)):
            raise TypeError(f"{where}: wandb.Image without pixel data or file path cannot be recorded")
        if self.media_mode == "off":     # validated, not stored
            return {"__wandb__": "Image", "path": None, "caption": caption, "dropped": "AD_DIFF_RECORD_MEDIA=off"}
        if self.media_mode == "tar" and self._tar is None:
            self._tar = tarfile.open(self.media_tar_path, "w")   # opened on the stage's first image
        if self._tar is None:
            if pil is not None:
                pil.save(dst)
            else:
                shutil.copyfile(src, dst)
        else:
            if pil is not None:
                buf = io.BytesIO()
                pil.save(buf, format="JPEG" if ext == "jpg" else "PNG")   # what pil.save(dst) picks from the suffix
                data = buf.getvalue()
            else:
                with open(src, "rb") as f:
                    data = f.read()
            info = tarfile.TarInfo(rel)
            info.size = len(data)
            info.mtime = int(time.time())
            info.mode = 0o644
            self._tar.addfile(info, io.BytesIO(data))
        return {"__wandb__": "Image", "path": rel, "caption": caption}

    def _serialise(self, value: Any, where: str) -> Any:
        if value is None or isinstance(value, (bool, int, str)):
            return value
        if isinstance(value, float):
            return value  # NaN/inf survive json.dumps (Python extension) and json.loads
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.floating,)):
            return float(value)
        if isinstance(value, np.bool_):
            return bool(value)
        if isinstance(value, np.ndarray):
            return self._serialise(value.tolist(), where)
        if isinstance(value, wandb.Image):
            return self._save_image(value, where)
        if isinstance(value, wandb.Table):
            return {"__wandb__": "Table", "columns": list(value.columns),
                    "data": [[self._serialise(c, f"{where}.table") for c in row] for row in value.data]}
        if isinstance(value, dict):
            return {str(k): self._serialise(v, f"{where}.{k}") for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._serialise(v, where) for v in value]
        try:
            import pandas as pd
            if isinstance(value, pd.DataFrame):
                return {"__wandb__": "Table", "columns": list(map(str, value.columns)),
                        "data": [[self._serialise(c, f"{where}.df") for c in row] for row in value.itertuples(index=False)]}
        except ImportError:
            pass
        raise TypeError(f"{where}: cannot record a {type(value).__name__} for wandb (add a serialiser if a stage must log it)")


# ---- replay -------------------------------------------------------------------------------------------------------
def read_events(config_dir: str, stages: List[str]) -> List[dict]:
    events: List[dict] = []
    for stage in stages:
        p = os.path.join(config_dir, f"events_{stage}.jsonl")
        if os.path.exists(p):
            with open(p) as f:
                events.extend(json.loads(line) for line in f if line.strip())
    return events


_ANNOUNCED = False


def media_mode() -> str:
    """AD_DIFF_RECORD_MEDIA = loose (default, unset) | tar | off; anything else fails loudly."""
    m = os.environ.get("AD_DIFF_RECORD_MEDIA") or "loose"
    if m not in ("loose", "tar", "off"):
        raise ValueError(f"AD_DIFF_RECORD_MEDIA={m!r} (loose | tar | off)")
    return m


def _media_file(config_dir: str, rel: str) -> str:
    """The file behind a recorded image. When the stage has a media-<stage>.tar, the TAR is the record and
    its member is extracted over any loose file at that path. The recorder removes a stage's loose media when it re-runs
    the stage, so a loose file beside a tar can only come from restoring an OLDER pack of an earlier attempt, and would
    show the wrong image under the same name. Without a tar the loose file is the record."""
    path = os.path.join(config_dir, rel)
    parts = rel.split("/")
    tar_path = os.path.join(config_dir, f"media-{parts[1]}.tar") if len(parts) == 3 and parts[0] == "media" else None
    if tar_path is None or not os.path.exists(tar_path):
        if os.path.exists(path):
            return path
    if tar_path is not None:
        if os.path.exists(tar_path):
            with tarfile.open(tar_path) as t:
                member = t.getmember(rel)   # KeyError if the tar lacks it: fail loudly, never an empty image
                if not member.isfile() or os.path.isabs(member.name) or ".." in member.name.split("/"):
                    raise ValueError(f"{tar_path}: unsafe or non-file member {member.name!r}")
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with t.extractfile(member) as src, open(path, "wb") as dst:
                    shutil.copyfileobj(src, dst)
            return path
    raise FileNotFoundError(f"recorded image {rel} is missing in {config_dir} (no loose file, no media tar)")


_DROPPED = object()   # a recorded image that was not stored (AD_DIFF_RECORD_MEDIA=off)


def _deserialise(value: Any, config_dir: str) -> Any:
    if isinstance(value, dict):
        tag = value.get("__wandb__")
        if tag == "Image":
            if value.get("path") is None and value.get("dropped"):
                return _DROPPED
            return wandb.Image(_media_file(config_dir, value["path"]), caption=value.get("caption"))
        if tag == "Table":
            return wandb.Table(columns=value["columns"], data=[[None if (x := _deserialise(c, config_dir)) is _DROPPED else x
                                                                for c in row] for row in value["data"]])
        out = {}
        for k, v in value.items():
            x = _deserialise(v, config_dir)
            if x is _DROPPED or (isinstance(v, list) and v and isinstance(x, list) and not x):
                continue          # a key that held only dropped images is not logged
            out[k] = x
        return out
    if isinstance(value, list):
        return [x for x in (_deserialise(v, config_dir) for v in value) if x is not _DROPPED]
    return value


def _prefixed(data: dict, prefix: str) -> dict:
    return {f"{prefix}/{k}": v for k, v in data.items()}


def replay(config_dir: str, stages: List[str], run_id: str, mode: Optional[str] = None,
           extra_summary: Optional[dict] = None, extra_config: Optional[dict] = None,
           prefix: Optional[Dict[str, str]] = None, mirror: Optional[Dict[str, str]] = None,
           init_stages: Optional[List[str]] = None) -> dict:
    """Create (or resume) the wandb run for one config from its recorded events; returns {"run_id", "summary", "config"}
    (the run's final summary and config as plain dicts, read before finish: offline wandb writes files/*.json asynchronously).

    `mode` overrides WANDB_MODE (offline sites). Init kwargs come from the first recorded init in `init_stages` (default:
    `stages`; project, name, group, job_type, notes, config); the id is fixed so a repeated publish resumes the same run
    instead of making a twin. `prefix` {stage: "judge/<label>"} logs that stage's keys under the prefix only (an extra
    judge); `mirror` {stage: prefix} logs them plainly AND under the prefix (the first judge, so every judge is
    addressable as judge/<label>/...). Tables are renamed the same way.
    """
    prefix, mirror = prefix or {}, mirror or {}
    inits = [e for e in read_events(config_dir, init_stages or stages) if e["kind"] == "init"]
    if not inits:
        raise RuntimeError(f"{config_dir}: no recorded wandb.init in stages {init_stages or stages}; nothing to publish")
    events = read_events(config_dir, stages)
    kw = dict(inits[0]["kwargs"])
    kw["config"] = _deserialise(kw.get("config") or {}, config_dir)
    if extra_config:
        kw["config"].update(extra_config)
    os.environ.setdefault("WANDB_INIT_TIMEOUT", "36000")
    run = wandb.init(id=run_id, resume="allow", mode=mode,
                     settings=wandb.Settings(init_timeout=36000, login_timeout=36000, summary_timeout=36000), **kw)
    try:
        for e in events:
            kind, stage = e["kind"], e.get("stage")
            if kind not in ("log", "config", "summary"):
                continue
            data = _deserialise(e["data"], config_dir)
            variants = []
            if stage in prefix:
                variants.append(_prefixed(data, prefix[stage]))
            elif stage in mirror:
                variants.extend([data, _prefixed(data, mirror[stage])])
            else:
                variants.append(data)
            for d in variants:
                if kind == "log":
                    run.log(d)
                elif kind == "config":
                    run.config.update(d, allow_val_change=True)
                else:
                    run.summary.update(d)
        if extra_summary:
            run.summary.update(extra_summary)
        summary = dict(run.summary._as_dict())
        config = dict(run.config.as_dict())
    finally:
        run.finish()
    return {"run_id": run.id, "summary": summary, "config": config}
