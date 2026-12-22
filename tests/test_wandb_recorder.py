"""sweeps/wandb_recorder.py: a stage's wandb calls are recorded to the store and replayed into a real run; the media
modes of AD_DIFF_RECORD_MEDIA (loose files, one tar per stage, off).

Run: python tests/test_wandb_recorder.py   (CPU only, wandb offline)
"""
import json
import os
import sys
import tempfile

os.environ.setdefault("WANDB_MODE", "offline")
os.environ.setdefault("WANDB_SILENT", "true")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import wandb  # noqa: E402
from PIL import Image  # noqa: E402

from sweeps import wandb_recorder as R  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


base = tempfile.mkdtemp(prefix="adiff-recorder-")
cfg_dir = os.path.join(base, "0003")
rid = R.new_run_id()
check("run ids are 8 lowercase alphanumerics", len(rid) == 8 and rid.isalnum() and rid == rid.lower())
orig = {n: getattr(wandb, n) for n in ("init", "log", "summary", "config", "run", "finish")}

# ---- 1. record a propose-like stage --------------------------------------------------------------------------------
with R.Recorder(cfg_dir, "propose", rid) as rec:
    run = wandb.init(project="p", name="n (p1.0/c1.0+None)", group="g", job_type="jt", notes="notes",
                     config={"data": {"group1": "a", "n": np.int64(3)}, "proposer": {"method": "X"}},
                     settings=wandb.Settings(init_timeout=1))
    check("wandb.init returns a run stub carrying the fixed id and the init fields", run is wandb.run and run.id == rid and run.project == "p" and run.group == "g")
    check("wandb.config holds the init config", wandb.config["proposer"]["method"] == "X" and wandb.config.proposer["method"] == "X")
    im1 = wandb.Image(Image.new("RGB", (6, 6), (10, 20, 30)), caption="cap", file_type="jpg")
    wandb.log({"logs": wandb.Table(dataframe=pd.DataFrame([{"round": 0, "hyp": "h0", "score": np.float32(0.5)}]))})
    wandb.log({"group 1 images (a)": [im1, wandb.Image(Image.new("RGB", (4, 4), (0, 0, 0)))], "group 2 images (b)": []})
    wandb.summary["val_acc"] = 0.75
    wandb.summary.update({"n_images/group1": 10, "nan_field": float("nan")})
    wandb.config.update({"export_id": rid}, allow_val_change=True)
    wandb.run.summary["via_run"] = 1
    try:
        wandb.log({"bad": object()}); raised = False
    except TypeError:
        raised = True
    check("an unserialisable value raises at record time (fail fast)", raised)
check("uninstall restores the real wandb module surface", all(getattr(wandb, n) is orig[n] for n in orig))
ev = [json.loads(l) for l in open(os.path.join(cfg_dir, "events_propose.jsonl"))]
check("events are recorded in order with the stage tag", [e["kind"] for e in ev] == ["init", "log", "log", "summary", "summary", "config", "summary"] and all(e["stage"] == "propose" for e in ev))
check("the init config is serialised (numpy -> python)", ev[0]["kwargs"]["config"]["data"]["n"] == 3 and "settings" not in ev[0]["kwargs"])
media = sorted(os.listdir(os.path.join(cfg_dir, "media", "propose")))
check("images are saved under media/<stage> with their caption and file type", media == ["0001.jpg", "0002.png"] and ev[2]["data"]["group 1 images (a)"][0]["caption"] == "cap")
check("tables keep columns and rows", ev[1]["data"]["logs"]["__wandb__"] == "Table" and ev[1]["data"]["logs"]["columns"] == ["round", "hyp", "score"] and ev[1]["data"]["logs"]["data"][0][2] == 0.5)

# ---- 2. a rank-like stage in a second recorder (phase in another process) re-uses the id -------------------------------
with R.Recorder(cfg_dir, "rank", rid):
    check("the second stage sees the same run id", wandb.run.id == rid)
    from components.ranker import plot_distributions
    wandb.log({"scored hypotheses": wandb.Table(dataframe=pd.DataFrame([{"hypothesis": "h0", "auroc": 0.6, "distribution": wandb.Image(plot_distributions([0.1, 0.2], [0.0, 0.1], "h0"))}]))})
    wandb.summary["top_1_difference"] = "h0"
# a re-run of a stage starts from an empty record
with R.Recorder(cfg_dir, "rank", rid):
    wandb.log({"scored hypotheses": wandb.Table(columns=["hypothesis"], data=[["h0"]])})
    wandb.summary["top_1_difference"] = "h0"
check("re-running a stage replaces its events and media", len(R.read_events(cfg_dir, ["rank"])) == 2 and os.listdir(os.path.join(cfg_dir, "media", "rank")) == [])

# ---- 3. replay into an offline run -----------------------------------------------------------------------------------
os.environ["WANDB_DIR"] = base
with R.Recorder(cfg_dir, "judge", rid):
    wandb.log({"evaluated hypotheses": wandb.Table(columns=["hypothesis", "score"], data=[["h0", 1.0]])})
    wandb.log({"acc@1": 1.0, "acc@N": 0.5})
    wandb.summary.update({"seconds/evaluate": 2.0})
out = R.replay(cfg_dir, ["propose", "rank", "judge"], rid, mode="offline", extra_summary={"seconds/total": 9.0})
check("replay returns the fixed run id", out["run_id"] == rid)
summ = out["summary"]
run_dirs = [d for d in os.listdir(os.path.join(base, "wandb")) if d.endswith("-" + rid)]
check("exactly one local run dir carries the id", len(run_dirs) == 1)
check("summary fields from every stage and the extra summary are in the published run",
      summ["val_acc"] == 0.75 and summ["top_1_difference"] == "h0" and summ["seconds/evaluate"] == 2.0 and summ["seconds/total"] == 9.0 and summ["via_run"] == 1 and summ["acc@1"] == 1.0)
check("logged tables and image lists reach the run", summ["logs"]["_type"] == "table-file" and summ["scored hypotheses"]["_type"] == "table-file" and summ["group 1 images (a)"]["_type"] == "images/separated")
cfg = out["config"]
check("the run config carries the init config and the later config update", cfg["proposer"]["method"] == "X" and cfg["export_id"] == rid)
mdir = os.path.join(base, "wandb", run_dirs[0], "files", "media")
check("images and tables were re-uploaded into the run", os.path.isdir(os.path.join(mdir, "images")) and os.path.isdir(os.path.join(mdir, "table")))
# ---- 4. AD_DIFF_RECORD_MEDIA=tar -- one tar per stage, the same bytes, replay restores on demand -----------------
import tarfile  # noqa: E402


def record_images(cdir):
    with R.Recorder(cdir, "propose", rid):
        wandb.init(project="p", name="n", config={"proposer": {"method": "X"}})
        wandb.log({"g1": [wandb.Image(Image.new("RGB", (6, 6), (10, 20, 30)), caption="cap", file_type="jpg"),
                          wandb.Image(Image.new("RGB", (4, 4), (1, 2, 3)))]})


loose_dir, tar_dir = os.path.join(base, "loose", "0007"), os.path.join(base, "tar", "0007")
os.environ.pop("AD_DIFF_RECORD_MEDIA", None)
record_images(loose_dir)
os.environ["AD_DIFF_RECORD_MEDIA"] = "tar"
record_images(tar_dir)
tar_path = os.path.join(tar_dir, "media-propose.tar")
with tarfile.open(tar_path) as t:
    members = {m.name: t.extractfile(m).read() for m in t.getmembers()}
loose = {f"media/propose/{n}": open(os.path.join(loose_dir, "media", "propose", n), "rb").read()
         for n in sorted(os.listdir(os.path.join(loose_dir, "media", "propose")))}
check("tar mode: one media-<stage>.tar, no media/ directory at all, members named exactly like the loose files",
      os.path.isfile(tar_path) and not os.path.exists(os.path.join(tar_dir, "media")) and set(members) == set(loose)
      and set(members) == {"media/propose/0001.jpg", "media/propose/0002.png"})
check("tar mode: every member has the loose file's bytes (JPEG and PNG)", all(members[k] == loose[k] for k in loose))
check("the events are identical in both modes",
      R.read_events(tar_dir, ["propose"]) == R.read_events(loose_dir, ["propose"]))
check("no media-<stage>.tar in loose mode", not os.path.exists(os.path.join(loose_dir, "media-propose.tar")))
with R.Recorder(tar_dir, "propose", rid):   # a re-run of the stage without images: the old tar goes, no new one
    wandb.log({"x": 1})
check("re-running a stage drops its old tar; a stage with no image creates neither a tar nor media/",
      not os.path.exists(tar_path) and not os.path.exists(os.path.join(tar_dir, "media")))
record_images(tar_dir)
os.makedirs(os.path.join(tar_dir, "media", "propose"))
with open(os.path.join(tar_dir, "media", "propose", "0001.jpg"), "wb") as f:   # a stale loose file from an older pack
    f.write(b"stale bytes of an earlier attempt")
p1 = R._media_file(tar_dir, "media/propose/0001.jpg")
check("replay's loader takes the TAR's member over a stale loose file, restoring it with the tar's bytes",
      p1 == os.path.join(tar_dir, "media", "propose", "0001.jpg") and open(p1, "rb").read() == loose["media/propose/0001.jpg"])
try:
    R._media_file(tar_dir, "media/propose/0009.png")
    check("a member the tar lacks fails loudly", False)
except KeyError:
    check("a member the tar lacks fails loudly", True)
try:
    R._media_file(os.path.join(base, "nowhere"), "media/propose/0001.jpg")
    check("no loose file and no tar fails loudly", False)
except FileNotFoundError:
    check("no loose file and no tar fails loudly", True)
out_t = R.replay(tar_dir, ["propose"], rid, mode="offline")
check("a tar-mode config replays into an offline run", out_t["run_id"] == rid)
os.environ["AD_DIFF_RECORD_MEDIA"] = "zip"
try:
    R.Recorder(os.path.join(base, "bad"), "propose", rid)
    check("an unknown AD_DIFF_RECORD_MEDIA value is refused", False)
except ValueError:
    check("an unknown AD_DIFF_RECORD_MEDIA value is refused", True)
os.environ.pop("AD_DIFF_RECORD_MEDIA", None)

# ---- 5. AD_DIFF_RECORD_MEDIA=off -- images validated, not stored; replay leaves them out ------------------------------
off_dir = os.path.join(base, "off", "0007")
os.environ["AD_DIFF_RECORD_MEDIA"] = "off"
with R.Recorder(off_dir, "propose", rid):
    wandb.init(project="p", name="n", config={"proposer": {"method": "X"}})
    wandb.log({"g1": [wandb.Image(Image.new("RGB", (6, 6), (10, 20, 30)), caption="cap", file_type="jpg"),
                      wandb.Image(Image.new("RGB", (4, 4), (1, 2, 3)))],
               "mixed": ["text", wandb.Image(Image.new("RGB", (4, 4), (9, 9, 9)))],
               "tab": wandb.Table(columns=["hyp", "img"], data=[["a red car", wandb.Image(Image.new("RGB", (4, 4), (5, 5, 5)))]]),
               "score": 0.5})
ev_off = R.read_events(off_dir, ["propose"])
g1 = ev_off[1]["data"]["g1"]
check("off mode: no media/ directory and no tar; the events hold placeholders with the captions",
      not os.path.exists(os.path.join(off_dir, "media")) and not os.path.exists(os.path.join(off_dir, "media-propose.tar"))
      and [x["path"] for x in g1] == [None, None] and g1[0]["caption"] == "cap" and all(x.get("dropped") for x in g1))
import types  # noqa: E402
_rec = R.Recorder(os.path.join(base, "off-bad"), "propose", rid)
try:
    _rec._save_image(types.SimpleNamespace(image=None, _path=None), "x")   # an image with neither pixels nor a file
    check("off mode still refuses an image without pixels or path", False)
except TypeError:
    check("off mode still refuses an image without pixels or path", True)
d = R._deserialise(ev_off[1]["data"], off_dir)
check("replay: a key of only dropped images is left out, a mixed list keeps its other items, a table cell becomes None",
      "g1" not in d and d["mixed"] == ["text"] and d["score"] == 0.5 and d["tab"].data[0] == ["a red car", None])
out_o = R.replay(off_dir, ["propose"], rid, mode="offline")
check("an off-mode config replays into an offline run without the image key", out_o["run_id"] == rid
      and "g1" not in out_o["summary"] and out_o["summary"].get("score") == 0.5)
os.environ.pop("AD_DIFF_RECORD_MEDIA", None)

print(f"{len(PASSED)} checks passed")
