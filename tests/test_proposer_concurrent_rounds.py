"""The proposer's concurrent rounds (SamplingProposer, proposer.max_workers).

Run: python tests/test_proposer_concurrent_rounds.py   (CPU only, no server, no wandb)

SamplingProposer.propose draws every round's sample first (round order, the config's generator), runs the rounds'
get_hypotheses calls on a thread pool (proposer.max_workers, default num_rounds, 1 = sequential) and consumes the
results in round order. Pinned here: the draws and outputs equal the sequential loop's, the rounds really overlap,
max_workers caps and refuses bad values, a local-model proposer stays sequential, a failing round propagates, and
the real VLMMultipleImageProposer puts its three VLM calls in flight at once.
"""
import os
import sys
import tempfile
import threading
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.pop("AD_DIFF_CACHE_ROOT", None)
os.environ.pop("AD_DIFF_CACHE_BACKEND", None)
os.environ["AD_DIFF_CACHE_DELTA"] = tempfile.mkdtemp(prefix="proposer_concurrent_rounds_cache_")   # a throwaway LMDB, not the repo's cache/
import yaml  # noqa: E402
from numpy import random  # noqa: E402
from PIL import Image  # noqa: E402

import components.proposer as P  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


def raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False


# tiny real images: SamplingProposer.visualize opens them for wandb.Image
_tmp = tempfile.mkdtemp(prefix="adiff-proposer-rounds-")
for g in ("a", "b"):
    os.makedirs(os.path.join(_tmp, g))
    for i in range(30):
        Image.new("RGB", (8, 8), (i, 0, 0)).save(os.path.join(_tmp, g, f"{i}.jpg"))
ds1 = [{"path": os.path.join(_tmp, "a", f"{i}.jpg")} for i in range(30)]
ds2 = [{"path": os.path.join(_tmp, "b", f"{i}.jpg")} for i in range(30)]
ARGS = {"num_rounds": 3, "num_samples": 5}
MAIN = threading.current_thread().name


class Echo(P.SamplingProposer):
    """get_hypotheses sleeps and names the round by its first sampled path; records when and on which thread it ran."""
    delay = 0.3

    def __init__(self, args, rng):
        super().__init__(args, rng=rng)
        self.calls = []

    def get_hypotheses(self, s1, s2):
        t0 = time.perf_counter()
        time.sleep(self.delay)
        self.calls.append((t0, time.perf_counter(), threading.current_thread().name))
        return [f"{os.path.basename(s1[0]['path'])}|{os.path.basename(s2[0]['path'])}"], {"first": s1[0]["path"]}

    def visualize(self, s1, s2):
        return {"images_group_1": [s1[0]["path"]], "images_group_2": [s2[0]["path"]]}


def timed(prop):
    t = time.perf_counter()
    out = prop.propose(ds1, ds2)
    return out, time.perf_counter() - t


# ---- the sequential loop is the reference ----------------------------------------------------------------------
seq = Echo({**ARGS, "max_workers": 1}, random.default_rng(0))
(h_seq, l_seq, i_seq), dt_seq = timed(seq)
check("max_workers 1: the three rounds run one after another on the calling thread",
      dt_seq >= 0.85 and len(h_seq) == 3 and {c[2] for c in seq.calls} == {MAIN})
check("...three distinct samples, one hypothesis each, logs and images per round", len(set(h_seq)) == 3 and len(l_seq) == 3 and len(i_seq) == 3)

con = Echo(ARGS, random.default_rng(0))
(h_con, l_con, i_con), dt_con = timed(con)
check("default (num_rounds in flight): three 0.3 s rounds finish in well under 0.9 s", dt_con < 0.6)
check("...on the pool's threads, one per round", len({c[2] for c in con.calls}) == 3 and all("propose" in c[2] for c in con.calls))
check("...every round started before the first one finished", max(c[0] for c in con.calls) < min(c[1] for c in con.calls))
check("same draws, same order: hypotheses, logs and images equal the sequential run's", h_con == h_seq and l_con == l_seq and i_con == i_seq)

two = Echo({**ARGS, "max_workers": 2}, random.default_rng(0))
(h_two, _, _), dt_two = timed(two)
check("max_workers 2: two rounds in flight, the third after them (about 0.6 s), same results", 0.55 <= dt_two < 0.85 and h_two == h_seq)

one = Echo({**ARGS, "num_rounds": 1}, random.default_rng(0))
(h_one, _, _), _ = timed(one)
check("num_rounds 1: no pool, the round runs on the calling thread", one.calls[0][2] == MAIN and len(h_one) == 1)

for bad in (0, -1, True, "3", 2.0):
    check(f"max_workers={bad!r} is refused", raises(lambda: Echo({**ARGS, "max_workers": bad}, random.default_rng(0)).propose(ds1, ds2)))


class Local(Echo):
    concurrent_rounds = False


check("concurrent_rounds False: the default is sequential", Local(ARGS, random.default_rng(0)).round_workers() == 1)
check("...and max_workers > 1 is refused", raises(lambda: Local({**ARGS, "max_workers": 2}, random.default_rng(0)).round_workers()))


class Boom(Echo):
    delay = 0.05

    def get_hypotheses(self, s1, s2):
        if s1[0]["path"] == self._boom_on:
            raise RuntimeError("stub: this round failed")
        return super().get_hypotheses(s1, s2)


boom = Boom(ARGS, random.default_rng(0))
boom._boom_on = l_seq[1]["first"]      # the second round's draw (same generator, same draws)
check("a failing round propagates its error out of propose()", raises(lambda: boom.propose(ds1, ds2), RuntimeError))

# ---- the shipped arms carry no cap: rounds in flight = num_rounds ---------------------------------------------------
for arm, n in (("two_stage_image_based", 3), ("two_stage_caption_based", 3), ("single_stage_image_based", 1)):
    a = yaml.safe_load(open(os.path.join(REPO, "configs", "arms", f"{arm}.yaml")))["proposer"]
    check(f"{arm}: no max_workers key, num_rounds {n}", a.get("max_workers") is None and a["num_rounds"] == n)

# ---- the real image-based proposer with a stubbed VLM: three calls in flight at once ---------------------------------
_threads = []


def _stub_vlm(*a, **kw):
    _threads.append(threading.current_thread().name)
    time.sleep(0.25)
    return "* a\n* b"


P.get_vlm_output = _stub_vlm
_ib = yaml.safe_load(open(os.path.join(REPO, "configs", "arms", "two_stage_image_based.yaml")))["proposer"]
prop = P.VLMMultipleImageProposer({**_ib, "context_mode": "no_context"}, random.default_rng(0))
(hyps, logs, imgs), dt = timed(prop)
check("VLMMultipleImageProposer: the three rounds' VLM calls run concurrently (3 x 0.25 s in under 0.5 s)",
      dt < 0.5 and len(_threads) == 3 and len(set(_threads)) == 3)
check("...hypotheses in round order, three logs with the full output, three image sets",
      hyps == ["a", "b"] * 3 and len(logs) == 3 and all(l["output"] == "* a\n* b" and l["truncated"] is False for l in logs) and len(imgs) == 3)

print(f"\nAll {len(PASSED)} checks passed.")
