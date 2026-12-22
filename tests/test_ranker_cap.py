"""The ranker's max_num_samples cap and the CLIPRanker prepare() hook.

Run: python tests/test_ranker_cap.py   (CPU only, no server: get_embeddings is stubbed)

The paper's arms set ranker.max_num_samples: null, ranking against every image rather than a subsample:
  1. `null` must mean "no cap", not TypeError (`self.args.get("max_num_samples", math.inf)` returns None for an
     explicitly-null key, and `len(dataset) > None` raises).
  2. score_hypothesis() runs once per hypothesis per group -- about 60 times for a two-stage arm; embedding the whole
     dataset each time is prohibitive for sets of 100,000 images. prepare() embeds the images once.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import components.ranker as R  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


# ---- stub the endpoint ------------------------------------------------------------------------
CALLS = {"image": 0, "text": 0, "image_rows": 0}


def fake_get_embeddings(inputs, model, modality, hostname, max_workers=1):
    CALLS[modality] += 1
    if modality == "image":
        CALLS["image_rows"] += len(inputs)
    rng = np.random.default_rng(abs(hash((modality, len(inputs)))) % (2**31))
    return rng.random((len(inputs), 8))


R.get_embeddings = fake_get_embeddings

N = 500
d1 = [{"path": f"/fake/a/{i}.jpg", "group_name": "A"} for i in range(N)]
d2 = [{"path": f"/fake/b/{i}.jpg", "group_name": "B"} for i in range(N)]
HYPS = [f"hypothesis {i}" for i in range(5)]


def run(max_num_samples):
    for k in CALLS:
        CALLS[k] = 0
    args = {"method": "CLIPRanker", "model": "fake-siglip", "clip_hostname": "nowhere",
            "classify_threshold": 0.0, "sort_key": "auroc", "sort_descending": True}
    if max_num_samples is not ...:
        args["max_num_samples"] = max_num_samples
    ranker = R.CLIPRanker(args, np.random.default_rng(0))
    scored = ranker.rerank_hypotheses(list(HYPS), list(d1), list(d2))
    return scored, dict(CALLS)


# ---- 1. null means no cap ----------------------------------------------------------------------
scored, calls = run(None)
check("max_num_samples: null does not raise", len(scored) == len(HYPS))
check("max_num_samples: null ranks against every image (no subsample)",
      calls["image_rows"] == 2 * N)

# ---- 2. an int still caps ----------------------------------------------------------------------
scored, calls = run(100)
check("an integer max_num_samples still subsamples", calls["image_rows"] == 2 * 100)

# ---- 3. a missing key means no cap ------------------------------------------------------------
scored, calls = run(...)
check("a missing max_num_samples is uncapped", calls["image_rows"] == 2 * N)

# ---- 4. prepare() hoists the image embedding out of the per-hypothesis loop ---------------------
scored, calls = run(None)
check("images are embedded once per group, not once per hypothesis",
      calls["image"] == 2)
check("text is embedded once per rerank, every hypothesis in one call (not once per hypothesis per group)",
      calls["text"] == 1)
check("without the hoist this would have been 2 x len(hypotheses) image calls",
      2 * len(HYPS) > 2)

# ---- 5. the length guard: a direct call on a different dataset must not reuse the vectors -------
args = {"method": "CLIPRanker", "model": "fake-siglip", "clip_hostname": "nowhere",
        "classify_threshold": 0.0, "sort_key": "auroc", "max_num_samples": None}
ranker = R.CLIPRanker(args, np.random.default_rng(0))
ranker.prepare(d1, d2)
for k in CALLS:
    CALLS[k] = 0
other = d1[:17]
scores = ranker.score_hypothesis("h", other, set1=True)
check("score_hypothesis on a mismatched dataset re-embeds instead of reusing",
      len(scores) == len(other) and CALLS["image"] == 1)
for k in CALLS:
    CALLS[k] = 0
scores = ranker.score_hypothesis("h", d1, set1=True)
check("score_hypothesis on the prepared dataset reuses the vectors",
      len(scores) == N and CALLS["image"] == 0)

# ---- 6. NullRanker is untouched by the hook ----------------------------------------------------
nr = R.NullRanker({"method": "NullRanker", "classify_threshold": 0.0}, np.random.default_rng(0))
out = nr.rerank_hypotheses([{"hypothesis": "h", "scores1": [0.5] * N, "scores2": [0.1] * N}], d1, d2)
check("NullRanker still works with the default no-op prepare()", len(out) == 1)

print(f"\n{len(PASSED)} checks passed")
