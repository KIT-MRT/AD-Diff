"""The ProtoSim adapter (external/ProtoSim, a git submodule) is not part of this release.

Its tests, and the ProtoSim sections of shared tests, run only where the adapter is checked out (with its dino submodule);
without it they print a SKIPPED line instead.
"""
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROTOSIM_DIR = os.path.join(REPO, "external", "ProtoSim")
AVAILABLE = os.path.isfile(os.path.join(PROTOSIM_DIR, "addiff_proposer.py"))
REASON = "the ProtoSim adapter (external/ProtoSim) is not checked out; it is not part of this release"


def skip_without_protosim() -> None:
    """For a file that tests nothing but ProtoSim: without the adapter, say so and end the file as a pass of 0 checks."""
    if not AVAILABLE:
        print(f"SKIPPED: {REASON}")
        print("OK 0 checks passed")
        raise SystemExit(0)


def skipped(section: str) -> None:
    """For a ProtoSim section of a shared test that the missing adapter skips."""
    print(f"SKIPPED: {section}: {REASON}")
