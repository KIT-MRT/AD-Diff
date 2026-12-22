"""main.resolve_components(args) -> the run's (proposer, ranker, evaluator) classes, or the run's own error, without
loading a model.

Run: python tests/test_resolve_components.py   (CPU only, no server; external/HypotheSAEs importable, e.g. on PYTHONPATH;
the ProtoSim arms need external/ProtoSim with its dino submodule checked out)
What must hold:
  * names from main's namespace and dotted paths (the test fakes) resolve to the classes a run would use;
  * a block or method that is not set gives None;
  * a registered proposer whose module failed to import raises the same RuntimeError a run raises, naming the cause;
  * an unknown proposer / ranker / evaluator name raises NameError;
  * every arm under configs/arms resolves in this checkout (each one's proposer, ranker and evaluator).
"""
import glob
import os
import sys

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from tests.optional_protosim import AVAILABLE as PROTOSIM_AVAILABLE, skipped as protosim_skipped  # noqa: E402
os.chdir(REPO)
PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


def raises(fn, exc, needle=""):
    try:
        fn()
    except exc as e:
        return needle in str(e)
    return False


import main as M  # noqa: E402
from components.proposer import VLMMultipleImageProposer  # noqa: E402
from components.ranker import CLIPRanker, NullRanker  # noqa: E402

p, r, e = M.resolve_components({"proposer": {"method": "VLMMultipleImageProposer"}, "ranker": {"method": "CLIPRanker"},
                                "evaluator": {"method": "LLMEvaluator"}})
check("names from main's namespace resolve to the classes a run uses",
      p is VLMMultipleImageProposer and r is CLIPRanker and e is M.LLMEvaluator)
# a dotted path (as the sweep driver's test fakes are named: tests.sweepfakes.FakeProposer)
p, r, e = M.resolve_components({"proposer": {"method": "components.proposer.VLMMultipleImageProposer"},
                                "ranker": {"method": "components.ranker.NullRanker"}, "evaluator": {"method": "LLMEvaluator"}})
check("dotted paths resolve", p is VLMMultipleImageProposer and r is NullRanker and e is M.LLMEvaluator)
check("unset blocks / methods give None", M.resolve_components({"proposer": {"method": "VLMMultipleImageProposer"}})[1:] == (None, None)
      and M.resolve_components({"proposer": {"method": "VLMMultipleImageProposer"}, "ranker": {}, "evaluator": None})[1:] == (None, None))
M._UNAVAILABLE_PROPOSERS["BrokenTestProposer"] = ModuleNotFoundError("No module named 'vision_transformer'")
check("a registered proposer whose module failed to import raises the run's RuntimeError, naming the cause",
      raises(lambda: M.resolve_components({"proposer": {"method": "BrokenTestProposer"}}), RuntimeError,
             "registered in main.py but its module failed to import: ModuleNotFoundError: No module named 'vision_transformer'"))
del M._UNAVAILABLE_PROPOSERS["BrokenTestProposer"]
check("an unknown proposer, ranker or evaluator name raises NameError",
      raises(lambda: M.resolve_components({"proposer": {"method": "NoSuchProposer"}}), NameError)
      and raises(lambda: M.resolve_components({"proposer": {"method": "VLMMultipleImageProposer"}, "ranker": {"method": "NoSuchRanker"}}), NameError)
      and raises(lambda: M.resolve_components({"proposer": {"method": "VLMMultipleImageProposer"}, "evaluator": {"method": "NoSuchEval"}}), NameError))
bad, n, protosim_refused = [], 0, []
paths = sorted(glob.glob(os.path.join(REPO, "configs", "arms", "**", "*.yaml"), recursive=True))
for path in paths:
    arm = yaml.safe_load(open(path)) or {}
    if not (arm.get("proposer") or {}).get("method"):
        continue
    n += 1
    if arm["proposer"]["method"] == "ProtoSimProposer" and not PROTOSIM_AVAILABLE:
        # the adapter is not part of this release: the arm must be refused, naming the missing module
        protosim_refused.append(raises(lambda: M.resolve_components(arm), RuntimeError, "proposer.method='ProtoSimProposer' is registered in main.py but its module failed to import"))
        continue
    try:
        M.resolve_components(arm)
    except Exception as ex:  # noqa: BLE001 -- collect every arm, then fail with each named
        bad.append((os.path.relpath(path, REPO), f"{type(ex).__name__}: {str(ex)[:140]}"))
for b in bad:
    print("  ", b)
check(f"every arm under configs/arms names a proposer and resolves ({n} arms; unavailable here: {sorted(M._UNAVAILABLE_PROPOSERS)})",
      n == len(paths) > 0 and bad == [])
if not PROTOSIM_AVAILABLE:
    check(f"without external/ProtoSim the {len(protosim_refused)} ProtoSim arms are refused, naming the missing adapter",
          len(protosim_refused) == 4 and all(protosim_refused))
    protosim_skipped("resolving the ProtoSim arms")
print(f"{len(PASSED)} checks passed")
