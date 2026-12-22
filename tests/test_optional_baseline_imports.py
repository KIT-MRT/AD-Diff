#!/usr/bin/env python
"""One baseline being broken must not stop every other method from running.

Run: python tests/test_optional_baseline_imports.py   (CPU only, no server)

main.py imports the optional baselines (the feature-based proposers, HypotheSAEs, ProtoSim) under a guard. A baseline
whose import fails is recorded instead of breaking `import main` for every method, and the ORIGINAL exception is
re-raised if and when a config actually asks for that baseline's class. An ImportError (an optional dependency not
installed) is recorded silently; any other exception (present but broken code) also warns.
"""
import io
import os
import sys
import tempfile
from contextlib import redirect_stderr

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.pop("AD_DIFF_CACHE_ROOT", None)
os.environ.pop("AD_DIFF_CACHE_BACKEND", None)
os.environ["AD_DIFF_CACHE_DELTA"] = tempfile.mkdtemp(prefix="optional_baseline_imports_cache_")   # a throwaway LMDB, not the repo's cache/

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


# ---- 1. main.py imports, and every method resolves ---------------------------------------------
import main  # noqa: E402

METHODS = ("VLMMultipleImageProposer", "LLMProposer", "VLMQwenFeatureEmbedsProposer", "VLMQwenFeatureFullSetProposer",
           "HypotheSAEsProposer", "ProtoSimProposer")
for m in METHODS:
    try:
        cls = main._resolve_proposer_class(m)
        check(f"{m} resolves", cls.__name__ == m)
    except RuntimeError as exc:
        # acceptable ONLY if the baseline is genuinely absent in this env -- but then the error must
        # carry the real cause rather than a bare NameError.
        check(f"{m} unavailable, but reports the real cause", exc.__cause__ is not None)

# ---- 2. the recorded-failure machinery itself -------------------------------------------------
# The registry is empty when nothing is broken, so exercise it directly: an empty registry would
# otherwise make every assertion above pass without testing the path that matters.
boom = RuntimeError("simulated: checkpoint unreadable")
main._record_unavailable(boom, "FakeBrokenProposer")
check("a broken baseline is recorded", main._UNAVAILABLE_PROPOSERS["FakeBrokenProposer"] is boom)
try:
    main._resolve_proposer_class("FakeBrokenProposer")
    check("asking for a broken baseline raises", False)
except RuntimeError as exc:
    check("asking for a broken baseline raises", True)
    check("the ORIGINAL exception is chained, not swallowed", exc.__cause__ is boom)
    check("the message names the method and the real cause",
          "FakeBrokenProposer" in str(exc) and "checkpoint unreadable" in str(exc))

# a name that was never registered must still behave like a plain typo
try:
    main._resolve_proposer_class("NoSuchProposerAnywhere")
    check("an unregistered name still raises NameError", False)
except NameError:
    check("an unregistered name still raises NameError", True)
except RuntimeError:
    check("an unregistered name still raises NameError", False)

# ---- 3. absent != broken -----------------------------------------------------------------------

err = io.StringIO()
with redirect_stderr(err):
    main._record_unavailable(ImportError("no module named 'thing'"), "AbsentProposer")
check("an ImportError is silent -- an optional dep simply is not installed", err.getvalue() == "")
check("but it is still recorded, so asking for it explains why",
      main._UNAVAILABLE_PROPOSERS["AbsentProposer"].__class__ is ImportError)

err = io.StringIO()
with redirect_stderr(err):
    main._record_unavailable(ValueError("module is broken"), "BrokenProposer")
check("a non-ImportError WARNS, naming the baseline", "BrokenProposer" in err.getvalue())
check("and says it is broken rather than missing", "BROKEN" in err.getvalue())

print(f"\nOK  {len(PASSED)} checks passed")
