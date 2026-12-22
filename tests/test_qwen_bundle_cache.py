"""components.qwen_features.get_bundle loads a QwenVLBundle (the Qwen3.8 vision tower of the feature-based proposers) once per
process and constructor arguments: a proposer is built per config, and one process serves many configs.
Run: python tests/test_qwen_bundle_cache.py   (CPU only, seconds: QwenVLBundle is replaced by a stub, no model is loaded)
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.chdir(REPO)

import components.qwen_features as Q  # noqa: E402

FAILS, N = [], [0]


def check(name, cond):
    N[0] += 1
    print(("ok   " if cond else "FAIL ") + name)
    if not cond:
        FAILS.append(name)


built = []


class StubBundle:
    def __init__(self, model_id, **kw):
        built.append((model_id, kw))
        self.model_id, self.kw = model_id, kw
        self.visual = object()

    def release(self):
        self.visual = None


Q.QwenVLBundle = StubBundle
Q._BUNDLES.clear()
KW = dict(device="cuda", torch_dtype="bfloat16", local_files_only=True)

a = Q.get_bundle("m", **KW)
b = Q.get_bundle("m", **KW)
check("the same model and arguments: loaded once, the same object", a is b and len(built) == 1)
check("the bundle is built with exactly the given arguments", built[0] == ("m", KW))
c = Q.get_bundle("m", **dict(KW, device="cuda:1"))
d = Q.get_bundle("other", **KW)
e = Q.get_bundle("m", **dict(KW, torch_dtype="float32"))
check("a different device, model or dtype is its own bundle", len({id(x) for x in (a, c, d, e)}) == 4 and len(built) == 4)
check("the argument order does not matter",
      Q.get_bundle("m", local_files_only=True, torch_dtype="bfloat16", device="cuda") is a and len(built) == 4)
a.release()
a2 = Q.get_bundle("m", **KW)
check("a released bundle is rebuilt, once", a2 is not a and len(built) == 5 and a2.visual is not None)
check("...and then reused", Q.get_bundle("m", **KW) is a2 and len(built) == 5)

if FAILS:
    print(f"\nFAILED: {len(FAILS)} of {N[0]} checks")
    sys.exit(1)
print(f"\nOK {N[0]} checks passed")
