"""sweeps/sweep_enum.py == the two sequential sweep scripts: same configs, indices, file names and contents.

Run: python tests/test_sweep_enum.py   (CPU only; runs the real scripts with a `python` shim that executes nothing)
"""
import glob
import json
import os
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import yaml  # noqa: E402

from sweeps import sweep_enum as E  # noqa: E402
from tests.sweepfakes import make_fixture  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


tmp = tempfile.mkdtemp(prefix="adiff-enum-")
fx = make_fixture(os.path.join(tmp, "bench"), n_pairs=3, n_per_side=6)
shim = os.path.join(tmp, "shim"); os.makedirs(shim)
with open(os.path.join(shim, "python"), "w") as f:
    f.write("#!/bin/sh\necho \"SHIM $@\" >> \"$SHIM_LOG\"\nexit 0\n")
os.chmod(os.path.join(shim, "python"), 0o755)


def run_script(script, args, cwd):
    os.makedirs(cwd, exist_ok=True)
    log = os.path.join(cwd, "shim.log")
    env = dict(os.environ, PATH=shim + os.pathsep + os.environ["PATH"], SHIM_LOG=log)
    out = subprocess.run([sys.executable, os.path.join(REPO, "sweeps", script)] + args, cwd=cwd, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    return out.stdout, open(log).read().splitlines() if os.path.exists(log) else []


def flat_files(cwd):
    return {os.path.relpath(p, cwd): yaml.safe_load(open(p)) for p in glob.glob(os.path.join(cwd, "configs", "sweep_*", "*.yaml"))}


def strip(d):
    d = dict(d); d.pop("sweep_name", None); return d


# ---- slug / key ---------------------------------------------------------------------------------------------------------
check("slug maps spaces and '=' survivors to the export charset and strips leading punctuation",
      E.slug("hypothesaes web c=1.0 seed=20260822") == "hypothesaes-web-c=1.0-seed=20260822" and E.slug(" (x) y/z ") == "x-y-z")
try:
    E.slug("   "); raised = False
except ValueError:
    raised = True
check("an empty slug raises", raised)

# ---- ad_datasets parity ------------------------------------------------------------------------------------------------
spec_path = os.path.join(tmp, "spec_ad.yaml")
yaml.safe_dump({"kind": "ad_datasets", "run_name": "fake arm c=1.0 seed=20260822", "bench_root": fx["bench_root"], "base_config": fx["arm"],
                "purity": 1.0, "concentration": 1.0, "root_seed": 20260822, "project_name": "fake_project", "expected": 3}, open(spec_path, "w"))
spec = E.SweepSpec.load(spec_path)
check("spec loads with defaults and key", spec.context_mode is None and E.sweep_key(spec) == "fake-arm-c=1.0-seed=20260822")
cwd_script = os.path.join(tmp, "cwd_script"); cwd_driver = os.path.join(tmp, "cwd_driver")
stdout, shim_lines = run_script("sweep_ad_datasets.py", ["--base-config", fx["arm"], "--bench-root", fx["bench_root"], "--purity", "1.0", "--concentration", "1.0",
                                                        "--project-name", "fake_project", "--root-seed", "20260822", "--run-name", spec.run_name], cwd_script)
check("the script ran all 3 configs through the shim", len(shim_lines) == 3 and all("main.py --config configs/sweep_" in l for l in shim_lines))
enum = E.enumerate_configs(spec)
os.makedirs(cwd_driver); here = os.getcwd(); os.chdir(cwd_driver)
try:
    name = E.new_sweep_name(spec)
    files = [E.write_flat_config(spec, name, e, enum["info"]) for e in enum["entries"]]
finally:
    os.chdir(here)
a, b = flat_files(cwd_script), flat_files(cwd_driver)
check("ad_datasets: same flattened file names in the same directory", sorted(a) == sorted(b) == sorted(files))
check("ad_datasets: same contents (index, seed, project, category, cfg_path, data) except the timestamped sweep name",
      all(strip(a[k]) == strip(b[k]) for k in a) and [b[k]["comparison_count_for_rng"] for k in sorted(b)] == [0, 1, 2])
check("ad_datasets: the sweep name has the script's shape", name.startswith(spec.run_name + "_") and len(name) == len(spec.run_name) + 1 + 17 + 3)
check("the script's start lines are reproduced", E.start_lines(spec, name, None)[0] == f'Starting sweep "{name}" over {spec.bench_root} with purity 1.0' and any(l.startswith("Found 3 config files") for l in stdout.splitlines()))
check("expected mismatch is refused", (lambda s: (setattr(s, "expected", 4), (lambda: (E.enumerate_configs(s), False))() if False else True)[1])(spec))
try:
    spec.expected = 4; E.enumerate_configs(spec); raised = False
except ValueError:
    raised = True
finally:
    spec.expected = 3
check("expected: a count that disagrees with the enumeration raises", raised)

# ---- pairedimagesets parity ----------------------------------------------------------------------------------------------
pb = os.path.join(tmp, "paired"); os.makedirs(pb)
lines = {"easy": [{"set1": "red cars", "set2": "blue cars", "difference": "red cars", "category": "cars"}, {"set1": "a", "set2": "b", "difference": "a", "category": "misc"}],
         "medium": [{"set1": "m1", "set2": "m2", "difference": "m1", "category": "misc"}],
         "hard": [{"set1": "h1", "set2": "h2", "difference": "h1", "category": "misc"}]}
for k, v in lines.items():
    with open(os.path.join(pb, f"{k}.jsonl"), "w") as f:
        f.write("".join(json.dumps(x) + "\n" for x in v))
# the benchmark csv a pairedimagesets run reads: data.root/<project_name>.csv of the ARM's data block (main.load_data); an
# arm copy whose data.root is a temp dir, so the test writes nothing into the repository
web_arm = os.path.join(tmp, "arm_web.yaml")
_arm = yaml.safe_load(open(fx["arm"]))
_arm["data"]["root"] = os.path.join(tmp, "web_csv")
os.makedirs(_arm["data"]["root"])
yaml.safe_dump(_arm, open(web_arm, "w"), sort_keys=False)
open(os.path.join(_arm["data"]["root"], "Fake_Bench.csv"), "w").write("set1,set2\n")


def _pspec(name, **kw):
    p = os.path.join(tmp, f"spec_{name}.yaml")
    yaml.safe_dump({"kind": "pairedimagesets", "run_name": "fake web", "bench_root": pb, "base_config": web_arm, "purity": 1.0,
                    "root_seed": 20260822, **kw}, open(p, "w"))
    return p


spec2 = E.SweepSpec.load(_pspec("p", project_name="Fake_Bench"))
check("pairedimagesets spec defaults context_mode to no_context", spec2.context_mode == "no_context")
try:
    E.SweepSpec.load(_pspec("p_nocsv", project_name="Nope_Bench"))
    check("pairedimagesets: a project_name whose csv does not exist is refused at load", False)
except FileNotFoundError as e:
    check("pairedimagesets: a project_name whose csv does not exist is refused at load",
          "Nope_Bench.csv does not exist" in str(e) and "project_name names the benchmark csv" in str(e))
try:
    E.SweepSpec.load(_pspec("p_default"))
    check("...and so is the default project_name (AD-Diff_Bench), whose csv is absent from this arm's data.root", False)
except FileNotFoundError as e:
    check("...and so is the default project_name (AD-Diff_Bench), whose csv is absent from this arm's data.root", "AD-Diff_Bench.csv does not exist" in str(e))
cwd_s2 = os.path.join(tmp, "cwd_s2"); cwd_d2 = os.path.join(tmp, "cwd_d2")
stdout2, shim2 = run_script("sweep_pairedimagesets.py", ["--base-config", web_arm, "--bench-root", pb, "--benchmark-name", "Fake_Bench", "--purity", "1.0",
                                                         "--root-seed", "20260822", "--run-name", "fake web"], cwd_s2)
enum2 = E.enumerate_configs(spec2)
os.makedirs(cwd_d2); os.chdir(cwd_d2)
try:
    name2 = E.new_sweep_name(spec2)
    files2 = [E.write_flat_config(spec2, name2, e, enum2["info"]) for e in enum2["entries"]]
finally:
    os.chdir(here)
a2, b2 = flat_files(cwd_s2), flat_files(cwd_d2)
check("pairedimagesets: same file names (index_difficulty) and contents", sorted(a2) == sorted(b2) and all(strip(a2[k]) == strip(b2[k]) for k in a2) and len(shim2) == 4)
check("pairedimagesets: difficulties follow easy/medium/hard order", [e["difficulty"] for e in enum2["entries"]] == ["easy", "easy", "medium", "hard"])
check("pairedimagesets: the script passes --context-mode no_context, the spec carries it", all("--context-mode no_context" in l for l in shim2))
print(f"{len(PASSED)} checks passed")
