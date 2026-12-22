"""The CLIP ranker's concurrent embedding requests (ranker.max_workers).

Run: python tests/test_ranker_concurrency.py   (CPU only, no server)

Pinned: CLIPRanker embeds the images of both sets and every hypothesis text with `ranker.max_workers` in flight
(images in prepare(), texts in prepare_hypotheses(), one call each), score_hypothesis makes no request, the scores
are the plain cosine similarities of those vectors, an empty hypothesis is never sent, bad max_workers values are
refused; and get_vllm_embeddings really overlaps its per-input tasks, keeps the input order, requests a duplicate
once, and serves cache hits from inside the pool.
"""
import os
import sys
import tempfile
import threading
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

_SCRATCH = tempfile.mkdtemp(prefix="adiff-ranker-concurrency-")
os.environ["AD_DIFF_CACHE_ROOT"] = _SCRATCH
os.makedirs(os.path.join(_SCRATCH, "base"), exist_ok=True)

import numpy as np  # noqa: E402

import components.ranker as R  # noqa: E402
import serve.utils_clip as C  # noqa: E402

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


# ---- 1. the ranker: one pooled call per set of images, one for all texts, none while scoring ------------------------
CALLS = []


def vec(s):
    rng = np.random.default_rng(abs(hash(s)) % (2**31))
    return rng.random(6)


def fake_get_embeddings(inputs, model, modality, hostname, max_workers=1):
    CALLS.append({"modality": modality, "inputs": list(inputs), "max_workers": max_workers, "thread": threading.current_thread().name})
    return np.stack([vec(i) for i in inputs])


R.get_embeddings = fake_get_embeddings
d1 = [{"path": f"/a/{i}.jpg", "group_name": "A"} for i in range(10)]
d2 = [{"path": f"/b/{i}.jpg", "group_name": "B"} for i in range(10)]
HYPS = ["red cars", "", "bicycles", "red cars", "people"]      # one empty, one duplicate
ARGS = {"method": "CLIPRanker", "model": "fake-siglip", "clip_hostname": "nowhere", "classify_threshold": 0.0,
        "sort_key": "auroc", "sort_descending": True, "max_num_samples": None}
ranker = R.CLIPRanker(ARGS, np.random.default_rng(0))
scored = ranker.rerank_hypotheses(list(HYPS), list(d1), list(d2))
img_calls = [c for c in CALLS if c["modality"] == "image"]
txt_calls = [c for c in CALLS if c["modality"] == "text"]
check("default max_workers is 8 and reaches every call", ranker.max_workers == 8 and all(c["max_workers"] == 8 for c in CALLS))
check("images: one call per set", len(img_calls) == 2 and [len(c["inputs"]) for c in img_calls] == [10, 10])
check("texts: ONE call with every non-empty hypothesis, duplicates once, in first-occurrence order",
      len(txt_calls) == 1 and txt_calls[0]["inputs"] == ["red cars", "bicycles", "people"])
check("every hypothesis scored, the empty one as uninformative (AUROC 0.5) without a request",
      len(scored) == 5 and [r["auroc"] for r in scored if r["hypothesis"] == ""] == [0.5])


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))


row = next(r for r in scored if r["hypothesis"] == "bicycles")
exp1 = np.mean([cosine(vec(d["path"]), vec("bicycles")) for d in d1])
check("scores are the cosine similarities of the pre-embedded vectors (score1 for 'bicycles')", abs(row["score1"] - exp1) < 1e-9)
n_before = len(CALLS)
s_direct = ranker.score_hypothesis("bicycles", d1, set1=True)
check("score_hypothesis after prepare_hypotheses: a dictionary lookup, no request", len(CALLS) == n_before and len(s_direct) == 10)
s_new = ranker.score_hypothesis("a text never prepared", d1, set1=True)
check("...a text that was not prepared falls back to one request", len(CALLS) == n_before + 1 and CALLS[-1]["inputs"] == ["a text never prepared"])

one = R.CLIPRanker({**ARGS, "max_workers": 1}, np.random.default_rng(0))
CALLS.clear(); one.rerank_hypotheses(list(HYPS), list(d1), list(d2))
check("max_workers 1 is passed through (one request at a time)", all(c["max_workers"] == 1 for c in CALLS) and len(CALLS) == 3)
for bad in (0, -2, True, "8", 2.5):
    check(f"ranker.max_workers={bad!r} is refused", raises(lambda: R.CLIPRanker({**ARGS, "max_workers": bad}, np.random.default_rng(0))))
check("NullRanker is untouched by the hook (no-op prepare_hypotheses)",
      len(R.NullRanker({"method": "NullRanker", "classify_threshold": 0.0}, np.random.default_rng(0)).rerank_hypotheses(
          [{"hypothesis": "x", "scores1": [1.0, 0.0], "scores2": [0.0, 1.0]}], d1[:2], d2[:2])) == 1)

# ---- 2. get_vllm_embeddings: the pool overlaps, keeps order, requests a duplicate once ---------------------------------
POSTS = []


class _Data:
    def __init__(self, emb):
        self.embedding = emb


class _Answer:
    def __init__(self, emb):
        self.data = [_Data(emb)]


class _Client:
    delay = 0.1

    def post(self, path, cast_to=None, body=None):
        text = body["messages"][0]["content"][0]["text"]
        POSTS.append((text, threading.current_thread().name, time.perf_counter()))
        time.sleep(self.delay)
        return _Answer([float(len(text)), 1.0])


C.get_openai_client = lambda key, base_url: _Client()
C.get_server_version = lambda host, port: "0.11.0"
C.get_server_fingerprint = lambda *a, **k: "fp"
inputs = ["t0", "t1", "t2", "t3", "t1", "t4", "t5", "t6"]      # t1 twice

os.environ.pop(C.TEXT_INFLIGHT_ENV, None)
C.get_vllm_embeddings(inputs[:4], "m", "text", "localhost", "8001", cache_role=None, max_workers=4)
check(f"texts: one request in flight by default ({C.TEXT_INFLIGHT_ENV} unset), whatever max_workers",
      len(POSTS) == 4 and all(b[2] - a[2] >= 0.09 for a, b in zip(POSTS, POSTS[1:])))
POSTS.clear()
os.environ[C.TEXT_INFLIGHT_ENV] = "4"
t = time.perf_counter()
out = C.get_vllm_embeddings(inputs, "m", "text", "localhost", "8001", cache_role=None, max_workers=4)
dt = time.perf_counter() - t
os.environ.pop(C.TEXT_INFLIGHT_ENV)
check(f"uncached, {C.TEXT_INFLIGHT_ENV}=4 and max_workers 4: 7 unique inputs in about two rounds of 0.1 s, well under the "
      f"0.7 s of a serial loop ({dt:.2f} s)", dt < 0.6 and len(POSTS) == 7)
check("...on the pool's threads", all("clip" in p[1] for p in POSTS) and len({p[1] for p in POSTS}) == 4)
check("...rows in input order, the duplicate served from the same request", out.shape == (8, 2) and [r[0] for r in out] == [2.0] * 8 and (out[1] == out[4]).all())
POSTS.clear()
t = time.perf_counter()
C.get_vllm_embeddings(inputs[:4], "m", "text", "localhost", "8001", cache_role=None, max_workers=1)
check("max_workers 1: serial, on the calling thread", time.perf_counter() - t >= 0.38 and {p[1] for p in POSTS} == {threading.current_thread().name})

# ---- 3. cache hits from inside the pool ----------------------------------------------------------------------------
POSTS.clear()
first = C.get_vllm_embeddings(["c0", "c1", "c2"], "m", "text", "localhost", "8001", cache_role="clip", max_workers=3)
check("cached role: three misses requested, three entries written", len(POSTS) == 3 and first.shape == (3, 2))
POSTS.clear()
second = C.get_vllm_embeddings(["c2", "c0", "new", "c1"], "m", "text", "localhost", "8001", cache_role="clip", max_workers=3)
check("...a mixed call requests only the miss, hits come back from the pool in input order",
      [p[0] for p in POSTS] == ["new"] and second.shape == (4, 2) and (second[0] == first[2]).all() and (second[1] == first[0]).all() and (second[3] == first[1]).all())

print(f"\nAll {len(PASSED)} checks passed.")
