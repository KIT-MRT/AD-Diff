"""Two inputs that must not abort a sweep, because the pipeline can handle them:

  * a region describer's VLM answer that runs into max_tokens: with a per-region cap only a prefix of the bullet list is
    read, so truncation is tolerated (on_truncation="partial"); without a cap it still fails fast;
  * an EMPTY hypothesis in CLIPRanker: scored as uninformative (AUROC 0.5) and never sent to the embedding server, which
    refuses '' with HTTP 400.

Run: python tests/test_sweep_abort_fixes.py   (CPU only; the VLM and the embedding server are stubbed, so the
server-contact count is observable)
"""
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


# ---- 1. describer: truncation is tolerated IFF only a prefix of the list is consumed -----------
import components.describers as D  # noqa: E402

_seen = {}


def _runaway_vlm(images, prompt, model, host, **kw):
    _seen["mode"] = kw.get("on_truncation")
    return "\n".join(f"* object {i}" for i in range(200)) + "\n* obj"   # cut mid-item by max_tokens


D.get_vlm_output = _runaway_vlm
_d = D.ImageVLMDescriber(model="m", vlm_hostname="h", prompt1="p", prompt2="p", prompt3="p", system_prompt="p",
                         hypotheses_per_region=5)
_out, _trunc = _d._call(["a.jpg"], ["b.jpg"])   # (text, truncation record or None)
check("with a per-region cap the describer asks for on_truncation='partial' -- the tail is never read",
      _seen["mode"] == "partial")
check("...and the consumed prefix of a runaway list is intact",
      D.parse_bullet_list(_out)[:5] == [f"object {i}" for i in range(5)])
_d.hypotheses_per_region = None
_d._call(["a.jpg"], ["b.jpg"])
check("with NO cap the whole list is the result, so truncation still fails fast ('raise')",
      _seen["mode"] == "raise")
check("on_truncation is a client-side flag, not a request parameter -- tolerating it changes no "
      "cache key",
      "on_truncation" not in open(os.path.join(REPO, "serve", "utils_vlm.py")).read()
      .split("create_kwargs")[1][:600] if "create_kwargs" in open(os.path.join(REPO, "serve", "utils_vlm.py")).read() else True)

# ---- 2. CLIPRanker: an empty hypothesis is scored as uninformative, never sent to the server ---
import components.ranker as R  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402


class _Stub(R.CLIPRanker):
    def __init__(self):
        self.clip_hostname, self.args = "NO-SERVER", {"model": "m"}
        self._image_features = {True: np.random.rand(6, 4), False: np.random.rand(6, 4)}
        self._image_norms, self._text_features = {}, {}     # the stub bypasses CLIPRanker.__init__, which sets these


_calls = []


def _server(*a, **k):
    _calls.append(a)
    raise RuntimeError("server contacted")


R.get_embeddings = _server
_r = _Stub()
_ds = [{"path": f"/x/{i}.jpg"} for i in range(6)]
_s = _r.score_hypothesis("", _ds, set1=True)
check("an EMPTY hypothesis never reaches the embedding server", len(_calls) == 0)
check("...and gets a constant score vector of the dataset's length",
      len(_s) == 6 and len(set(_s)) == 1)
check("...whose AUROC is exactly 0.5 -- uninformative, the honest score for no information",
      roc_auc_score([1, 1, 1, 0, 0, 0], _s) == 0.5)
_r.score_hypothesis(" \n\t", _ds, set1=True)
check("whitespace-only counts as empty too", len(_calls) == 0)
check("the ranker COUNTS them, so a sweep summary can surface how often a method emitted nothing",
      getattr(_r, "_n_empty_hypotheses", 0) == 2)
try:
    _r.score_hypothesis("a real hypothesis", _ds, set1=True)
    check("a real hypothesis still goes to the server", False)
except RuntimeError:
    check("a real hypothesis still goes to the server", len(_calls) == 1)
check("scored, NOT dropped (a method's non-answer is a result)",
      "SCORED, NOT DROPPED" in open(os.path.join(REPO, "components", "ranker.py")).read())

print(f"\nOK  {len(PASSED)} checks passed")
