"""sweeps/sweep_driver.py end to end on the fake fixture of tests/sweepfakes.py: resident and phased modes, render
workers, resume, failures, publish off / only, --needs, extra judges, --trust-store, GPU groups, same-named configs and
more sweeps than workers.

Run: python tests/test_sweep_driver.py   (CPU only, no server, wandb offline; several minutes: every driver invocation
imports main.py in each worker)
"""
import glob
import os
import shutil
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
tmp = tempfile.mkdtemp(prefix="adiff-driver-")
# every process (this one, the drivers, their workers) caches into a throwaway LMDB delta; set before the first import
# that opens a cache
for _v in ("AD_DIFF_CACHE_ROOT", "AD_DIFF_CACHE_BACKEND", "AD_DIFF_CACHE_BASE"):
    os.environ.pop(_v, None)
os.environ["AD_DIFF_CACHE_DELTA"] = os.path.join(tmp, "cache-delta")
import yaml  # noqa: E402

from sweeps.result_store import STAGES, Store  # noqa: E402
from tests.sweepfakes import make_fixture  # noqa: E402

PASSED = []
PY = sys.executable


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


fx = make_fixture(os.path.join(tmp, "bench"), n_pairs=3, n_per_side=6)
BASE_ENV = {k: v for k, v in os.environ.items() if not k.startswith(("WANDB", "AD_DIFF"))}
BASE_ENV.update(WANDB_MODE="offline", WANDB_SILENT="true", WANDB_DIR=os.path.join(tmp, "wandb"), AD_DIFF_SWEEP_VALIDITY_LOG=os.path.join(tmp, "validity.log"),
                AD_DIFF_CACHE_DELTA=os.environ["AD_DIFF_CACHE_DELTA"], PYTHONPATH=REPO)
os.makedirs(BASE_ENV["WANDB_DIR"])


def spec(name, key, **extra):
    p = os.path.join(tmp, f"{key}.yaml")
    yaml.safe_dump({"kind": "ad_datasets", "run_name": name, "key": key, "bench_root": fx["bench_root"], "base_config": fx["arm"], "purity": 1.0,
                    "concentration": 1.0, "root_seed": 20260822, "project_name": "fake_project", "expected": 3, **extra}, open(p, "w"))
    return p


def drive(store, specs, *extra, env=None, timeout=900):
    cmd = [PY, "-u", os.path.join(REPO, "sweeps", "sweep_driver.py"), "--store", store] + sum([["--sweep", s] for s in specs], []) + ["--workers", "2", "--client-gpus", "none"] + list(extra)
    out = subprocess.run(cmd, cwd=REPO, env=dict(BASE_ENV, **(env or {})), capture_output=True, text=True, timeout=timeout)
    return out.returncode, out.stdout, out.stderr


def states(store, key, n=3):
    st = Store(store)
    return {i: {s: st.stage_state(st.status(key, i), s) for s in STAGES} | {"publish": st.status(key, i)["publish"]["state"]} for i in range(n)}


def outputs(store, key, n=3):
    st = Store(store)
    return {i: {"hyps": [h["hypothesis"] for h in st.load_stage_output(key, i, "propose")["hypotheses"]],
                "ranked": st.load_stage_output(key, i, "rank")["ranked_hypotheses"],
                "metrics": st.load_stage_output(key, i, "judge")["metrics"]} for i in range(n)}


def wandb_runs():
    return sorted(d for d in os.listdir(os.path.join(BASE_ENV["WANDB_DIR"], "wandb")) if d.startswith("offline-run-"))


# ---- 1. resident mode, live publishing -----------------------------------------------------------------------------------
S1 = os.path.join(tmp, "store1"); sp1 = spec("fake arm resident", "fake-resident")
rc, out, err = drive(S1, [sp1], "--mode", "resident")
lines = out.splitlines()
check("resident: exit 0", rc == 0)
check("resident: start lines, root seed and count printed", any(l.startswith('Starting sweep "fake arm resident_') for l in lines) and any(l.startswith("Using root seed: 20260822") for l in lines) and "Found 3 config files to run." in lines)
check("resident: one 'Running config i/3' line per config", sorted(l.split(":")[0] for l in lines if l.startswith("Running config")) == ["Running config 0/3", "Running config 1/3", "Running config 2/3"])
st1 = states(S1, "fake-resident")
check("resident: every stage done and every config published", all(v[s] == "done" for v in st1.values() for s in STAGES) and all(v["publish"] == "done" for v in st1.values()))
summ = [l for l in lines if l.startswith("=== DRIVER SUMMARY")]
check("resident: the summary line reports 3 judged, 3 published, 0 failed", len(summ) == 1 and "expected=3 proposed=3 ranked=3 rendered=3 judged=3 published=3 skipped=0 failed=0 stopped_early=0" in summ[0])
runs1 = wandb_runs()
check("resident: three offline wandb runs, ids from the store", len(runs1) == 3 and all(any(r.endswith("-" + Store(S1).status("fake-resident", i)["run_id"]) for r in runs1) for i in range(3)))
cfg_files1 = [c["cfg_file"] for c in Store(S1).load_sweep("fake-resident")["configs"]]
check("resident: the flattened configs live under <store>/<key>/flattened/sweep_..., not in the repo's configs/",
      all(f.startswith(os.path.join(S1, "fake-resident", "flattened", "sweep_fake_project_")) and os.path.exists(f) for f in cfg_files1)
      and not glob.glob(os.path.join(REPO, "configs", "sweep_fake_project_*")))
rc_dup, _, err_dup = drive(os.path.join(tmp, "store-dup"), [sp1, sp1])
check("two --sweep specs with the same key in one job are refused before any work", rc_dup != 0 and "already used by --sweep" in err_dup)
o1 = outputs(S1, "fake-resident")
check("resident: outputs carry seeded hypotheses and acc@1 = 1", all(o["metrics"]["acc@1"] == 1.0 and "seed=" in o["hyps"][0] for o in o1.values()))
# ---- the figures are drawn by separate render workers, not in the rank stage ------------------------------------------
_cd0 = Store(S1).config_dir("fake-resident", 0)
_rank0 = Store(S1).load_stage_output("fake-resident", 0, "rank")
check("rank.json carries the scored rows without figures and no plot seconds; the score vectors sit in rank_scores.npz",
      len(_rank0["scored_hypotheses"]) == 3 and all("distribution" not in r and "_render" not in r for r in _rank0["scored_hypotheses"])
      and "plots" not in _rank0["seconds"] and os.path.exists(os.path.join(_cd0, "rank_scores.npz")) and len(_rank0["render"]["hypotheses"]) == 3)
_render0 = Store(S1).load_stage_output("fake-resident", 0, "render")
check("render.json: one figure per scored row of both tables, plot seconds recorded",
      _render0["n_figures"] == 3 + len(_rank0["scored_groundtruth"]) and "plots" in _render0["seconds"])
check("the render stage's events hold the two tables with image cells, and the rank stage's events none",
      sum(1 for l in open(os.path.join(_cd0, "events_render.jsonl")) if '"scored hypotheses"' in l or '"scored groundtruth"' in l) == 2
      and len(glob.glob(os.path.join(_cd0, "media", "render", "*.png"))) == _render0["n_figures"]
      and not any('"scored hypotheses"' in l for l in open(os.path.join(_cd0, "events_rank.jsonl"))))
check("render workers ran as separate processes (logged as such) and the top_k summary stays in the rank stage",
      any("render worker" in l and "started" in l for l in lines) and any('"top_1_difference"' in l for l in open(os.path.join(_cd0, "events_rank.jsonl"))))

# ---- 2. phased mode: three invocations == resident -----------------------------------------------------------------------
S2 = os.path.join(tmp, "store2"); sp2 = spec("fake arm resident", "fake-phased")   # same run_name/seed: same seeds per index
rcs, outs = [], []
for stage in STAGES:
    rc, out, err = drive(S2, [sp2], "--mode", "phased", "--stages", stage, "--publish", "live" if stage == "judge" else "off")
    rcs.append(rc); outs.append(out)
check("phased: each phase exits 0 (propose, rank, render, judge)", rcs == [0, 0, 0, 0])
check("phased: the render phase on its own runs on render workers and renders every config",
      any("render worker" in l for l in outs[2].splitlines()) and all(v["render"] == "done" for v in states(S2, "fake-phased").values()))
check("phased: 'Running config' only in the propose phase; later phases print 'Resuming config ... stage='",
      sum(1 for l in outs[0].splitlines() if l.startswith("Running config")) == 3 and not any(l.startswith("Running config") for l in outs[1] + outs[2]) and sum(1 for l in outs[1].splitlines() if l.startswith("Resuming config") and "stage=rank" in l) == 3)
check("phased: later phases print 'Continuing sweep' from index 0", any(l.startswith('Continuing sweep "fake arm resident_') and "from index 0" in l for l in outs[1].splitlines()))
st2 = states(S2, "fake-phased")
check("phased: all stages done, all published after the judge phase", all(v[s] == "done" for v in st2.values() for s in STAGES) and all(v["publish"] == "done" for v in st2.values()))
o2 = outputs(S2, "fake-phased")
check("phased == resident: same hypotheses, same ranking, same metrics per index", all(o1[i] == o2[i] for i in range(3)))
check("phased: the judge phase's summary line reports 3 judged and 3 published",
      any("judged=3 published=3 skipped=0 failed=0" in l for l in outs[3].splitlines() if l.startswith("=== DRIVER SUMMARY")))
check("phased: the NEEDS dry run reports nothing pending afterwards", all("pending=0" in l for l in drive(S2, [sp2], "--needs")[1].splitlines() if l.startswith("=== NEEDS stage=")))

# ---- 3. --needs on a fresh store ------------------------------------------------------------------------------------------
S3 = os.path.join(tmp, "store3"); sp3 = spec("fake arm needs", "fake-needs")
rc, out, err = drive(S3, [sp3], "--needs")
needs = [l for l in out.splitlines() if l.startswith("=== NEEDS stage=")]
check("--needs: one line per stage with pending counts and roles from the arm (fake arm: vlm / none / none)",
      rc == 0 and needs == ["=== NEEDS stage=propose pending=3 roles=vlm", "=== NEEDS stage=rank pending=3 roles=none",
                            "=== NEEDS stage=render pending=3 roles=none", "=== NEEDS stage=judge pending=3 roles=none"])
check("--needs ran nothing", all(v["propose"] == "pending" for v in states(S3, "fake-needs").values()))
check("--needs: one NEEDS-SWEEP line per sweep and stage", sum(1 for l in out.splitlines() if l.startswith("=== NEEDS-SWEEP key=fake-needs stage=")) == len(STAGES)
      and any(l.startswith("=== NEEDS-SWEEP key=fake-needs stage=propose ") and "pending=3 roles=vlm" in l for l in out.splitlines()))
# judge roles come from the EFFECTIVE evaluator (the arm's, or an extra judge's --evaluator-override), not from the arm alone
arm_llm = os.path.join(tmp, "arm_llm.yaml")
arm_cfg = yaml.safe_load(open(fx["arm"])); arm_cfg["evaluator"] = {"method": "LLMEvaluator", "model": "openai/gpt-oss-120b", "n_hypotheses": 5}
yaml.safe_dump(arm_cfg, open(arm_llm, "w"))
ov_fake = os.path.join(tmp, "override_fake.yaml"); yaml.safe_dump({"evaluator": {"method": "tests.sweepfakes.FakeEvaluator", "n_hypotheses": 5}}, open(ov_fake, "w"))


def judge_roles(store, sp, *extra):
    rc, out, err = drive(store, [sp], "--needs", *extra)
    lines = [l for l in out.splitlines() if l.startswith("=== NEEDS stage=judge")]
    return (rc, lines[0] if lines else err[-300:])


check("--needs: an arm with the gpt-oss judge needs llm", judge_roles(os.path.join(tmp, "store3b"), spec("llm arm", "fake-needs-llm", base_config=arm_llm)) == (0, "=== NEEDS stage=judge pending=3 roles=llm"))
# (nothing is pending for the extra judge on this fresh store -- it takes configs whose rank stage is done -- but the
# roles are still those of its evaluator block)
check("--needs: an extra judge whose --evaluator-override names no LLM evaluator needs no llm on the same arm",
      judge_roles(os.path.join(tmp, "store3b"), spec("llm arm", "fake-needs-llm", base_config=arm_llm),
                  "--stages", "judge", "--judge-label", "fake", "--evaluator-override", ov_fake) == (0, "=== NEEDS stage=judge pending=0 roles=none"))

# ---- 4. publish off, then publish only ------------------------------------------------------------------------------------
n_before = len(wandb_runs())
rc, out, err = drive(S3, [sp3], "--publish", "off")
check("publish off: judged but not published", rc == 0 and all(v["judge"] == "done" and v["publish"] == "pending" for v in states(S3, "fake-needs").values()) and len(wandb_runs()) == n_before)
rc, out, err = drive(S3, [sp3], "--publish", "only")
check("publish only: three runs created, status published", rc == 0 and "publish only: 3 run(s) published" in out and all(v["publish"] == "done" for v in states(S3, "fake-needs").values()) and len(wandb_runs()) == n_before + 3)

# ---- 5. a failing config: abort by default, continue with the flag ---------------------------------------------------------
S5 = os.path.join(tmp, "store5"); sp5 = spec("fake arm fail", "fake-fail")
rc, out, err = drive(S5, [sp5], "--workers", "1", env={"AD_DIFF_FAKE_FAIL_ON": "p1__"})
st5 = states(S5, "fake-fail")
check("failure: exit 1, the failing config's propose is 'failed', the sweep stops (config 2 never starts)",
      rc == 1 and st5[1]["propose"] == "failed" and st5[0]["judge"] == "done" and st5[2]["propose"] == "pending")
check("failure: the sweep scripts' abort sentence is printed", any("run number1) signaled to stop sweep." in l for l in out.splitlines()))
check("failure: the summary reports failed=1", any("rendered=1 judged=1 published=1 skipped=0 failed=1" in l for l in out.splitlines() if l.startswith("=== DRIVER SUMMARY")))
rc, out, err = drive(S5, [sp5], "--workers", "1", "--retry-failed", "--no-abort-on-skipped", env={"AD_DIFF_FAKE_FAIL_ON": "p1__"})
st5 = states(S5, "fake-fail")
check("no-abort + retry: exit 0, config 1 failed again, config 2 ran to the end", rc == 0 and st5[1]["propose"] == "failed" and st5[2]["judge"] == "done" and st5[2]["publish"] == "done")
check("no-abort: the validity log carries the FLAG line", "FLAG: run for config" in open(BASE_ENV["AD_DIFF_SWEEP_VALIDITY_LOG"]).read())
rc, out, err = drive(S5, [sp5], "--workers", "1", "--retry-failed")
check("retry without the fault: the failed config recovers and publishes", rc == 0 and all(v["publish"] == "done" for v in states(S5, "fake-fail").values()))

# ---- 5b. a subset of the enumeration keeps the full-list indices and seeds ------------------------------------------------
S6 = os.path.join(tmp, "store6"); sp6 = os.path.join(tmp, "fake-subset.yaml")
yaml.safe_dump({"kind": "ad_datasets", "run_name": "fake arm resident", "key": "fake-subset", "bench_root": fx["bench_root"], "base_config": fx["arm"],
                "purity": 1.0, "concentration": 1.0, "root_seed": 20260822, "project_name": "fake_project", "indices": [2, 0]}, open(sp6, "w"))
rc, out, err = drive(S6, [sp6], "--workers", "1")
st6 = {i: Store(S6).stage_state(Store(S6).status("fake-subset", i), "judge") for i in range(3)}
check("subset: only the selected indices ran, in the full enumeration's numbering", rc == 0 and st6 == {0: "done", 1: "pending", 2: "done"}
      and any("Selected 2 of 3 configs" in l for l in out.splitlines()) and any("expected=2 proposed=2 ranked=2 rendered=2 judged=2 published=2" in l for l in out.splitlines()))
o6 = {i: Store(S6).load_stage_output("fake-subset", i, "propose")["hypotheses"] for i in (0, 2)}
check("subset: a selected config reproduces the full run's output for that index (same seed)", [h["hypothesis"] for h in o6[2]] == o1[2]["hyps"] and [h["hypothesis"] for h in o6[0]] == o1[0]["hyps"])

# ---- 5c. a moved store: sweep.json keeps absolute cfg_file paths; the resume branch must rewrite them ------------------
S7 = os.path.join(tmp, "moved", "store7"); os.makedirs(os.path.dirname(S7)); shutil.move(S2, S7)   # a MOVE: the recorded paths are gone
os.remove(os.path.join(Store(S7).config_dir("fake-phased", 1), "status.json"))   # config 1 is to run again from propose
flat7 = sorted(glob.glob(os.path.join(S7, "fake-phased", "flattened", "sweep_fake_project_*", "*.yaml")))
flat7_before = {f: open(f).read() for f in flat7}
rc, out, err = drive(S7, [sp2], "--needs")
needs7 = [l for l in out.splitlines() if l.startswith("=== NEEDS stage=")]
sweep7 = Store(S7).load_sweep("fake-phased")
check("moved store: --needs works (1 pending) and sweep.json now names cfg_files under the new location",
      rc == 0 and needs7[:1] == ["=== NEEDS stage=propose pending=1 roles=vlm"] and "_selected" not in sweep7
      and sorted(c["cfg_file"] for c in sweep7["configs"]) == flat7 and any("3 flattened config(s) rewritten under" in l for l in out.splitlines()))
check("moved store: the rewritten flattened configs are byte-identical to the moved ones", {f: open(f).read() for f in flat7} == flat7_before)
rc, out, err = drive(S7, [sp2], "--workers", "1", "--publish", "off")
check("moved store: the worker runs the pending config from the rewritten cfg_file and reproduces the original output; nothing rewritten twice",
      rc == 0 and outputs(S7, "fake-phased")[1] == o2[1] and any(l == "Running config 1/3: " + sweep7["configs"][1]["cfg_file"] for l in out.splitlines())
      and not any("rewritten under" in l for l in out.splitlines()))

# ---- 6. the sequential main.py path gives the same ranking as the driver for index 0 ----------------------------------------
os.environ.update(WANDB_MODE="offline", WANDB_SILENT="true", WANDB_DIR=os.path.join(tmp, "wandb_seq")); os.makedirs(os.environ["WANDB_DIR"])
import wandb  # noqa: E402
import main as M  # noqa: E402
cfg_file = Store(S1).load_sweep("fake-resident")["configs"][0]["cfg_file"]
here = os.getcwd(); os.chdir(REPO)
try:
    M.main.callback(config=cfg_file, base_config=fx["arm"], clip_hostname="h", vlm_hostname="h", proposer_llm_hostname="h", eval_llm_hostname="h",
                    accumulation_file_path=None, context_mode=None, ignore_missing_images=False)
    seq = dict(wandb.run.summary._as_dict()); wandb.finish()
finally:
    os.chdir(here)
check("sequential main.py on the driver's flattened config ranks the same hypothesis first", seq["top_1_difference"].replace('"', "") == o1[0]["ranked"][0].replace('"', "") and seq["acc@1"] == o1[0]["metrics"]["acc@1"])
# ---- 7. inline rendering, an extra judge, --trust-store ------------------------------------------------------------------
S8 = os.path.join(tmp, "store8"); sp8 = spec("fake arm inline", "fake-inline")
rc, out, err = drive(S8, [sp8], "--render-workers", "0")
check("--render-workers 0: render is an ordinary stage of the chain, no render worker, everything published",
      rc == 0 and not any("render worker" in l for l in out.splitlines()) and all(v["render"] == "done" and v["publish"] == "done" for v in states(S8, "fake-inline").values())
      and any("rendered=3 judged=3 published=3" in l for l in out.splitlines()))

# an EXTRA judge: its own label, its own files, published into the existing runs under judge/<label>/
ov_alt = os.path.join(tmp, "override_alt.yaml")
yaml.safe_dump({"evaluator": {"method": "tests.sweepfakes.FakeEvaluator", "n_hypotheses": 1, "judge_label": "alt"}}, open(ov_alt, "w"))
# offline wandb writes one directory per init, so a RESUMED run adds a directory with the SAME id; "no new run" = no new id
ids_before = {d.rsplit("-", 1)[1] for d in wandb_runs()}
rc, out, err = drive(S1, [sp1], "--stages", "judge", "--judge-label", "alt", "--evaluator-override", ov_alt)
st_alt = {i: Store(S1).status("fake-resident", i) for i in range(3)}
check("extra judge: exit 0, judged under its label for every config, nothing re-run, no new wandb run id",
      rc == 0 and all(st["judges"]["alt"]["state"] == "done" and st["stages"]["judge"]["state"] == "done" for st in st_alt.values())
      and {d.rsplit("-", 1)[1] for d in wandb_runs()} == ids_before and any('label=alt done=3 failed=0 pending=0 published=3' in l for l in out.splitlines()))
check("extra judge: its own stage files and events, the first judge's untouched",
      all(os.path.exists(os.path.join(Store(S1).config_dir("fake-resident", i), f)) for i in range(3) for f in ("judge_alt.json", "events_judge_alt.jsonl", "judge.json"))
      and Store(S1).load_stage_output("fake-resident", 0, "judge_alt")["judge_label"] == "alt")
check("extra judge: published into the existing run, label recorded", all("alt" in st["publish"]["labels"] for st in st_alt.values()))


# offline wandb writes no wandb-summary.json, so what each publish session wrote is read from the store's record of it
_pub0 = st_alt[0]["publish"]
check("extra judge: the resumed session wrote judge/alt/acc@1 and judge_labels into the run (recorded in publish.updates); the first session's unprefixed acc@1 stands",
      _pub0["updates"]["alt"]["summary"].get("judge/alt/acc@1") == 1.0 and _pub0["updates"]["alt"]["summary"].get("judge/alt/n_candidates") == 3
      and _pub0["updates"]["alt"]["summary"].get("judge_labels") == ["alt"] and _pub0["summary"].get("acc@1") == 1.0 and "judge/alt/acc@1" not in _pub0["summary"]
      and _pub0["summary"].get("top_1_difference"))
check("extra judge: NEEDS reports the label and the pending count",
      "=== NEEDS stage=judge pending=0 roles=none" in drive(S1, [sp1], "--stages", "judge", "--judge-label", "alt", "--evaluator-override", ov_alt, "--needs")[1])
ov_bad = os.path.join(tmp, "override_bad.yaml")
yaml.safe_dump({"evaluator": {"method": "tests.sweepfakes.FakeEvaluator", "judge_label": "other"}}, open(ov_bad, "w"))
rc, out, err = drive(S8, [sp8], "--stages", "judge", "--judge-label", "alt3", "--evaluator-override", ov_bad)
check("extra judge: a label that disagrees with the evaluator block's judge_label fails the config (fail fast)",
      rc == 1 and "must agree" in out + err and Store(S8).status("fake-inline", 0)["judges"]["alt3"]["state"] == "failed")
rc, out, err = drive(S1, [sp1], "--stages", "propose,judge", "--judge-label", "x")
check("extra judge: --judge-label needs --stages judge", rc != 0 and "runs the judge only" in err)

# --trust-store: a judge job without the benchmark tree, on a moved copy of the store
S9 = os.path.join(tmp, "moved9", "store9"); os.makedirs(os.path.dirname(S9)); shutil.copytree(S1, S9)
_sw9 = Store(S9).load_sweep("fake-resident")        # as on another machine: the recorded paths are the origin's and do not exist
for _c in _sw9["configs"]:
    _c["cfg_file"] = _c["cfg_file"].replace(S1, "/elsewhere/no-such-store")
Store(S9).save_sweep("fake-resident", _sw9)
sp9 = os.path.join(tmp, "spec_nobench.yaml")
yaml.safe_dump({"kind": "ad_datasets", "run_name": "fake arm resident", "key": "fake-resident", "bench_root": os.path.join(tmp, "no-such-bench"),
                "base_config": fx["arm"], "purity": 1.0, "concentration": 1.0, "root_seed": 20260822, "project_name": "fake_project"}, open(sp9, "w"))
ov_alt2 = os.path.join(tmp, "override_alt2.yaml")
yaml.safe_dump({"evaluator": {"method": "tests.sweepfakes.FakeEvaluator", "n_hypotheses": 2, "judge_label": "alt2"}}, open(ov_alt2, "w"))
rc, out, err = drive(S9, [sp9], "--stages", "judge", "--judge-label", "alt2", "--evaluator-override", ov_alt2)
check("without --trust-store a missing bench_root fails before any work", rc != 0)
# a judge-only job elsewhere: no benchmark tree, no wandb network (publish off)
rc, out, err = drive(S9, [sp9], "--trust-store", "--stages", "judge", "--judge-label", "alt2", "--evaluator-override", ov_alt2, "--publish", "off")
check("--trust-store: the judge job runs from the store alone (no bench_root, flattened configs relocated, no version check)",
      rc == 0 and any("relocated under" in l for l in out.splitlines()) and all(Store(S9).status("fake-resident", i)["judges"]["alt2"]["state"] == "done" for i in range(3))
      and "alt2" not in Store(S9).status("fake-resident", 0)["publish"]["labels"])

rc, out, err = drive(S9, [sp9], "--trust-store", "--publish", "only")
_pub9 = Store(S9).status("fake-resident", 0)["publish"]
check("publish only afterwards publishes the extra judge alt2 into the existing runs",
      rc == 0 and "alt2" in _pub9["labels"] and _pub9["updates"]["alt2"]["summary"].get("judge/alt2/n_candidates") == 3
      and _pub9["updates"]["alt2"]["summary"].get("judge_labels") == ["alt", "alt2"])

# ---- 8. GPU groups for the workers (`--client-gpus 0+1,2+3`: one worker, two GPUs) -------------------------------------
S8g = os.path.join(tmp, "store8g"); sp8g = spec("fake arm gpu groups", "fake-gpus")
envout = os.path.join(tmp, "fake_env_out.txt")
rc, out, err = drive(S8g, [sp8g], "--client-gpus", "0+1,2+3", "--workers-per-gpu", "1", "--stages", "propose", "--publish", "off",
                     env={"AD_DIFF_FAKE_ENV_OUT": envout})
seen = sorted({l.split("CUDA_VISIBLE_DEVICES=")[1].strip() for l in open(envout)}) if os.path.exists(envout) else []
check("GPU groups: two workers started with gpu 0+1 and gpu 2+3, every config proposed",
      rc == 0 and "gpu 0+1," in out and "gpu 2+3," in out and all(v["propose"] == "done" for v in states(S8g, "fake-gpus").values()))
# which worker takes which config depends on who is ready first (on a loaded login node one worker can take all three),
# so the check is on the VALUES seen, not on both workers having worked
check("GPU groups: the workers saw CUDA_VISIBLE_DEVICES 0,1 / 2,3 (a comma list, so a 60 GB model can spread over the pair)",
      bool(seen) and set(seen) <= {"'0,1'", "'2,3'"})

# ---- 9. same-named configs in different subdirectories are flattened to distinct files and run their own data ----------
fxc = make_fixture(os.path.join(tmp, "bench_collide"), n_pairs=3, n_per_side=6, collide=True)
check("collide fixture: three configs, all named same.yaml", [os.path.basename(c) for c in fxc["configs"]] == ["same.yaml"] * 3)
S9 = os.path.join(tmp, "store9c")
sp9 = os.path.join(tmp, "spec9c.yaml")
yaml.safe_dump({"kind": "ad_datasets", "run_name": "fake collide", "key": "fake-collide", "bench_root": fxc["bench_root"], "base_config": fxc["arm"],
                "purity": 1.0, "concentration": 1.0, "root_seed": 20260822, "project_name": "fake_project", "expected": 3}, open(sp9, "w"))
rc, out, err = drive(S9, [sp9], "--stages", "propose", "--publish", "off")
sw9 = Store(S9).load_sweep("fake-collide")
names9 = [os.path.basename(c["cfg_file"]) for c in sw9["configs"]]
check("collide: three distinct index-prefixed flattened files for three same-named configs",
      rc == 0 and names9 == ["0000_same_purity1.0_concentration1.0.yaml", "0001_same_purity1.0_concentration1.0.yaml", "0002_same_purity1.0_concentration1.0.yaml"])
check("collide: each flattened file carries ITS config's cfg_path and data",
      all(yaml.safe_load(open(c["cfg_file"]))["cfg_path"] == c["cfg_path"] and yaml.safe_load(open(c["cfg_file"]))["data"]["name"] == f"p{i}__cat{i}a--cat{i}b"
          for i, c in enumerate(sw9["configs"])))
hyps9 = {i: Store(S9).load_stage_output("fake-collide", i, "propose")["hypotheses"][0]["hypothesis"] for i in range(3)}
check("collide: every config proposed from its OWN data (the first hypothesis names its own group)", all(hyps9[i].startswith(f"cat{i}a ") for i in range(3)))
# a store whose sweep.json maps two configs to one flattened file (same.yaml collapsed) is refused on resume
sw9["configs"][1]["cfg_file"] = sw9["configs"][0]["cfg_file"]
Store(S9).save_sweep("fake-collide", sw9)
rc, out, err = drive(S9, [sp9], "--needs")
check("collide: a store whose sweep.json has colliding cfg_file paths is refused, naming the configs",
      rc != 0 and "2 configs share 1 flattened config file(s)" in (out + err) and "configs 0 (" in (out + err) and "re-run the sweep under a new key" in (out + err))

# ---- 10. the driver and its workers never launch a Valkey server ---------------------------------------------------------
# With the valkey backend, a state directory without a server and a fake valkey-server binary that only leaves a marker:
# --needs and a propose phase run (the cache degrades to uncached) and nothing is launched.
S10 = os.path.join(tmp, "store10"); sp10 = spec("fake arm connect", "fake-connect")
vk_state = os.path.join(tmp, "valkey10"); os.makedirs(vk_state)
vk_marker = os.path.join(tmp, "launched10.marker")
vk_bin = os.path.join(tmp, "fake-valkey-server")
open(vk_bin, "w").write(f"#!/bin/bash\necho \"$@\" > {vk_marker}\nsleep 2\n"); os.chmod(vk_bin, 0o755)
VK_ENV = dict(AD_DIFF_CACHE_BACKEND="valkey", AD_DIFF_CACHE_VALKEY_STATE=vk_state, AD_DIFF_VALKEY_BIN=vk_bin,
              AD_DIFF_CACHE_VALKEY_PORT="17333", AD_DIFF_CACHE_STARTUP_WAIT="3")
rc, out, err = drive(S10, [sp10], "--needs", env=VK_ENV)
check("valkey backend without a server: --needs exits 0 and launches nothing", rc == 0 and not os.path.exists(vk_marker))
rc, out, err = drive(S10, [sp10], "--stages", "propose", "--publish", "off", env=VK_ENV)
check("valkey backend without a server: the propose phase runs every config and launches nothing",
      rc == 0 and all(v["propose"] == "done" for v in states(S10, "fake-connect").values()) and not os.path.exists(vk_marker))

# ---- 11. more sweeps than workers ---------------------------------------------------------------------------------------------
# (a) one worker slot over three sweeps: when a sweep drains, its worker stops and the slot must move to the next sweep
# (a driver that left the main loop before handling that worker's exit would never propose sweeps b and c).
S11 = os.path.join(tmp, "store11"); sps11 = [spec(f"fake arm many {k}", f"fake-many-{k}") for k in "abc"]
rc, out, err = drive(S11, sps11, "--workers", "1", "--render-workers", "1")
lines11 = out.splitlines()
st11 = {k: states(S11, f"fake-many-{k}") for k in "abc"}
check("more sweeps than workers (a): one worker, one render worker, three sweeps: every config of every sweep runs to publish",
      rc == 0 and all(v[s] == "done" for st in st11.values() for v in st.values() for s in STAGES) and all(v["publish"] == "done" for st in st11.values() for v in st.values())
      and sum(1 for l in lines11 if l.startswith("=== DRIVER SUMMARY") and "expected=3 proposed=3 ranked=3 rendered=3 judged=3 published=3 skipped=0 failed=0" in l) == 3)
started11 = [l.split('for sweep "')[1].split('"')[0] for l in lines11 if l.startswith('[driver] worker 0 started for sweep "')]
check("more sweeps than workers (a): the one slot served the sweeps one after the other (worker 0 started for a, then b, then c) and left each as drained",
      [n.split("_")[0] for n in started11] == [f"fake arm many {k}" for k in "abc"] and sum(1 for l in lines11 if l.startswith("[driver] worker 0 leaves sweep") and l.endswith(": sweep drained")) == 3)
check("more sweeps than workers (a): the render worker followed the figures from sweep to sweep and left when no sweep could produce one",
      sum(1 for l in lines11 if l.startswith("[driver] render worker 1 started for sweep")) >= 3
      and any(l.startswith("[driver] render worker 1 leaves sweep") and "no figure to draw here" in l for l in lines11)
      and any(l.endswith(": no sweep can produce a figure any more") for l in lines11))
check("more sweeps than workers (a): every worker exit was handled before the driver left (as many 'exited' as 'started' lines)",
      sum(1 for l in lines11 if " started for sweep " in l) == sum(1 for l in lines11 if " exited (rc " in l) > 0)
# (b) a worker idle at its sweep's phase barrier leaves for a sweep with more queued tasks than workers: 3 workers over a quick
# sweep (3 configs x 2 s; two workers, so one finds the queue empty while the other runs the last config) and a slow one
# (4 configs x 15 s; one worker). The slot moves while the slow sweep still has tasks queued.
fxq = make_fixture(os.path.join(tmp, "bench_quick"), n_pairs=3, n_per_side=6)
fxs = make_fixture(os.path.join(tmp, "bench_slow"), n_pairs=4, n_per_side=6)
S12 = os.path.join(tmp, "store12")
sp12q = spec("fake arm quick", "fake-quick", bench_root=fxq["bench_root"], base_config=fxq["arm"])
sp12s = spec("fake arm slow", "fake-slow", bench_root=fxs["bench_root"], base_config=fxs["arm"], expected=4)
rc, out, err = drive(S12, [sp12q, sp12s], "--workers", "3", "--stages", "propose", "--publish", "off", env={"AD_DIFF_FAKE_SLEEP": "bench_quick=2,bench_slow=15"})
lines12 = out.splitlines()
rel12 = [l for l in lines12 if l.startswith("[driver] worker") and 'leaves sweep "fake arm quick' in l and "idle at the phase barrier" in l and 'queued for "fake arm slow' in l]
check("more sweeps than workers (b): a worker idle at the quick sweep's barrier left for the slow sweep's queue",
      rc == 0 and len(rel12) >= 1)
wid12 = rel12[0].split("worker ")[1].split(" ")[0] if rel12 else "?"
check("more sweeps than workers (b): ...and was started on the slow sweep",
      any(l.startswith(f'[driver] worker {wid12} started for sweep "fake arm slow') for l in lines12[lines12.index(rel12[0]):]) if rel12 else False)
check("more sweeps than workers (b): both sweeps proposed completely (3 + 4 configs over 3 workers), nothing failed",
      all(v["propose"] == "done" for v in states(S12, "fake-quick").values()) and all(v["propose"] == "done" for v in states(S12, "fake-slow", n=4).values())
      and any("expected=4 proposed=4" in l for l in lines12 if l.startswith("=== DRIVER SUMMARY")))

print(f"{len(PASSED)} checks passed")
