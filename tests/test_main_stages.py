"""main.py's stage functions (prepare_run / seed_rngs / load_data / propose / rank / evaluate), dotted-path components,
and the CLI path, driven end to end on the fake fixture of tests/sweepfakes.py.

Run: python tests/test_main_stages.py   (CPU only, no server, wandb offline)
"""
import os
import sys
import tempfile

os.environ.setdefault("WANDB_MODE", "offline")
os.environ.setdefault("WANDB_SILENT", "true")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
tmp = tempfile.mkdtemp(prefix="adiff-stages-")
os.environ["WANDB_DIR"] = tmp
os.environ["AD_DIFF_CACHE_ROOT"] = os.path.join(tmp, "cache"); os.makedirs(os.path.join(tmp, "cache", "base"), exist_ok=True)

import wandb  # noqa: E402
import main as M  # noqa: E402
from sweeps.wandb_recorder import Recorder, new_run_id, read_events  # noqa: E402
from tests.sweepfakes import FakeProposer, flat_config, make_fixture  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


fx = make_fixture(os.path.join(tmp, "bench"), n_pairs=2, n_per_side=24)
HOSTS = dict(clip_hostname="h", vlm_hostname="h", proposer_llm_hostname="h", eval_llm_hostname="h")
check("_resolve_class: dotted path and module name", M._resolve_class("tests.sweepfakes.FakeProposer") is FakeProposer and M._resolve_class("NullRanker").__name__ == "NullRanker")

# ---- 1. the CLI path, end to end on the fixture ------------------------------------------------------------------
flat0 = flat_config(tmp, fx["configs"][0], fx["arm"], index=0)
M.main.callback(config=flat0, base_config=fx["arm"], accumulation_file_path=None, context_mode=None, ignore_missing_images=False, **HOSTS)
summ = dict(wandb.run.summary._as_dict()); run_id_cli = wandb.run.id; wandb.finish()
check("CLI run: judge metrics, stage seconds and top-k fields reach the summary",
      summ["acc@1"] == 1.0 and summ["n_candidates"] == 3 and all(f"seconds/{k}" in summ for k in ("load", "propose", "rank", "evaluate", "plots", "total")) and summ["top_1_difference"].startswith("cat0a h0"))
check("CLI run: tables logged (logs, scored hypotheses, scored groundtruth, evaluated hypotheses)",
      all(summ[k]["_type"] == "table-file" for k in ("logs", "scored hypotheses", "scored groundtruth", "evaluated hypotheses")))

# ---- 2. the stage functions, one stage at a time, under the recorder ----------------------------------------------
def run_stage_chain(flat, stages=("propose", "rank", "judge"), run_id=None, store=None):
    run_id = run_id or new_run_id(); store = store or tempfile.mkdtemp(prefix="adiff-st-", dir=tmp)
    out = {}
    args, cfg_path = M.prepare_run(flat, fx["arm"], HOSTS)
    with Recorder(store, "propose", run_id):
        M.init_wandb(args, cfg_path)
        M.seed_rngs(args)
        d1, d2, gn = M.load_data(args)
        hyps, d1, d2 = M.propose(args, d1, d2)
    out.update(hyps=hyps, d1=d1, d2=d2, gn=gn)
    # a NEW args object for the next stage, as a phase process would have
    args2, _ = M.prepare_run(flat, fx["arm"], HOSTS)
    with Recorder(store, "rank", run_id):
        M.seed_rngs(args2)
        ranked, deferred = M.rank(args2, hyps, d1, d2, gn)
        deferred.flush()
    args3, _ = M.prepare_run(flat, fx["arm"], HOSTS)
    with Recorder(store, "judge", run_id):
        M.seed_rngs(args3)
        metrics = M.evaluate(args3, ranked, gn)
    out.update(ranked=ranked, metrics=metrics, store=store, run_id=run_id)
    return out

a = run_stage_chain(flat0); b = run_stage_chain(flat0)
check("stage chain is deterministic for the same config (same seed -> same hypothesis text incl. the RNG draw)",
      [h["hypothesis"] for h in a["hyps"]] == [h["hypothesis"] for h in b["hyps"]] and a["ranked"] == b["ranked"] and a["metrics"]["acc@1"] == 1.0)
flat1 = flat_config(tmp, fx["configs"][0], fx["arm"], index=1)
c = run_stage_chain(flat1)
check("a different comparison index changes the proposer's draw", c["hyps"][0]["hypothesis"] != a["hyps"][0]["hypothesis"])
check("seed_rngs is idempotent per args object and per-stage generators are independent",
      (lambda x: (M.seed_rngs(x), x["ranker"]["rng"].random()))(M.prepare_run(flat0, fx["arm"], HOSTS)[0])[1] == (lambda x: (M.seed_rngs(x), x["proposer"]["rng"].random(), x["ranker"]["rng"].random()))(M.prepare_run(flat0, fx["arm"], HOSTS)[0])[2])
ev = read_events(a["store"], ["propose", "rank", "judge"])
kinds = [(e["stage"], e["kind"]) for e in ev]
check("the recorder saw init + logs/images in propose, the two scored tables in rank, the evaluated table + metrics in judge",
      ("propose", "init") in kinds and sum(1 for s, k in kinds if s == "propose" and k == "log") >= 2 and sum(1 for s, k in kinds if s == "rank" and k == "log") == 2 and sum(1 for s, k in kinds if s == "judge" and k == "log") == 2)
check("the sequential CLI run and the staged chain agree on the ranking", summ["top_1_difference"].replace('"', "") == a["ranked"][0].replace('"', ""))
print(f"{len(PASSED)} checks passed")
