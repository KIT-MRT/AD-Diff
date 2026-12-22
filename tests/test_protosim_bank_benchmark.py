"""A ProtoSim prototype bank runs only on the benchmark split it was trained for, unless explicitly overridden.
external/ProtoSim/addiff_proposer.py run_benchmark / check_bank_benchmark, called in ProtoSimProposer.__init__.
Run: python tests/test_protosim_bank_benchmark.py   (CPU only, no model, no server)

_check_bank_corpus only proves the checkpoint IS the bank the arm declares; nothing else would notice a bank trained on
one split's images describing another split. What must hold, as a full matrix (one case per benchmark split, including
the ones that must stay silent):
  * run_benchmark classifies each config's own data block: manifests / index sets / multi-difference group1_dirs under
    metadata_filtered/ -> ad_annotation; clip_filtered/ -> ad_clip; csv + AD-Diff_Bench -> ad_web; anything else -> None;
  * every bank x benchmark: accepted exactly where BANK_BENCHMARKS lists it, refused elsewhere and on an unrecognisable
    run, with the override key named in the message;
  * proposer.allow_bank_benchmark_mismatch: true runs it anyway, recorded (overridden) and printed; a non-bool is refused;
  * no run_meta (a direct construction) is not checked and says so; a trailing _<N>gpu suffix of the bank directory is
    tolerated;
  * an unlisted bank is refused everywhere; every paper ProtoSim arm passes on its own split, through the constructor.
"""
import contextlib
import glob
import io
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from tests.optional_protosim import skip_without_protosim  # noqa: E402
skip_without_protosim()   # the adapter is not part of this release: nothing to test without external/ProtoSim
sys.path.insert(0, os.path.join(REPO, "external", "ProtoSim"))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

import external.ProtoSim.addiff_proposer as AP  # noqa: E402

PASSED = []


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


def raises(fn, needle=""):
    try:
        fn()
    except ValueError as e:
        return needle in str(e)
    return False


RUNS = {
    "ad_annotation": [
        {"project": "AD-Diff_Bench", "data": {"mode": "jsons", "group1_dir": "metadata_filtered/index_sets/zod/890ed0bbd405c3f9.idxset.json",
                                              "group2_dir": "metadata_filtered/index_sets/zod/f904e8933e06a9eb.idxset.json"}},   # index sets
        {"project": "AD-Diff_Bench", "data": {"mode": "jsons", "group1_dir": "metadata_filtered/splits_with_ground_truth/x/a.json",
                                              "group2_dir": "extracted_patches/kitti/train/Car/b.json"}},                     # manifests
        {"project": "AD-Diff_Bench", "data": {"mode": "jsons", "group1_dirs": ["metadata_filtered/index_sets/zod/a.idxset.json"],
                                              "group2_dir": "metadata_filtered/index_sets/zod/b.idxset.json"}},               # multi-difference
    ],
    "ad_clip": [{"project": "AD-Diff_Bench", "data": {"mode": "jsons",
                 "group1_dir": "clip_filtered/kitti/train/Car/images_pad0-5_clip_bbox255-0-0_th5/black_car/x.json",
                 "group2_dir": "extracted_patches/kitti/train/Car/kitti_train_Car_patches_pad0-5_clip_bbox255-0-0_th5.json"}}],
    "ad_web": [{"project": "AD-Diff_Bench", "data": {"mode": "csv", "name": "AD-Diff_Bench", "group1": "x", "group2": "y"}}],
    None: [{"project": "Something", "data": {"mode": "jsons", "group1_dir": "elsewhere/a.json"}},
           {"project": "Other", "data": {"mode": "csv", "name": "Other"}}],
}

# ---- 1. classification ---------------------------------------------------------------------------------------------------
check("run_benchmark classifies every split's data block (annotation: index sets / manifests / multi-difference; CLIP; web) "
      "and returns None for anything else",
      all(AP.run_benchmark(rm) == want for want, rms in RUNS.items() for rm in rms) and AP.run_benchmark(None) is None)

# ---- 2. the matrix -----------------------------------------------------------------------------------------------------------
bad = []
with contextlib.redirect_stdout(io.StringIO()):
    for bank, allowed in AP.BANK_BENCHMARKS.items():
        for bench, rms in RUNS.items():
            for rm in rms:
                if bench in allowed:
                    rec = AP.check_bank_benchmark(bank, rm, False)
                    if not (rec["ok"] and not rec["overridden"] and rec["benchmark"] == bench):
                        bad.append((bank, bench, "not accepted"))
                elif not raises(lambda: AP.check_bank_benchmark(bank, rm, False), "BANK/BENCHMARK MISMATCH"):
                    bad.append((bank, bench, "not refused"))
check(f"every bank x benchmark ({len(AP.BANK_BENCHMARKS)} x {len(RUNS)}): accepted exactly where listed, refused elsewhere "
      f"and on an unrecognisable run", bad == [])
check("the listed pins: the AD bank (DINOv3-L ad_v06_c_dinov3l) -> annotation + CLIP; the web bank (DINOv3-L "
      "web_scraped_dinov3l) -> web",
      AP.BANK_BENCHMARKS == {"ad_v06_c_dinov3l": ("ad_annotation", "ad_clip"), "web_scraped_dinov3l": ("ad_web",)})
ann, web = RUNS["ad_annotation"][0], RUNS["ad_web"][0]
check("the AD bank on the web split (and the web bank on an annotation index set) is refused, naming the override key",
      raises(lambda: AP.check_bank_benchmark("ad_v06_c_dinov3l", web, False), "allow_bank_benchmark_mismatch: true")
      and raises(lambda: AP.check_bank_benchmark("web_scraped_dinov3l", ann, False), "allow_bank_benchmark_mismatch: true"))

# ---- 3. override, no run_meta, suffix, unlisted ---------------------------------------------------------------------------------
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    rec = AP.check_bank_benchmark("web_scraped_dinov3l", ann, True)
check("the override runs it anyway: recorded as overridden (not ok) and printed as a WARNING with the reason",
      rec["overridden"] and not rec["ok"] and rec["benchmark"] == "ad_annotation" and "WARNING -- OVERRIDDEN" in buf.getvalue())
check("no run_meta (a direct construction, not a run): not checked, and the record says so",
      AP.check_bank_benchmark("web_scraped_dinov3l", None, False) == {"checked": False,
                                                                     "reason": "no run_meta: not a benchmark run through main.propose"})
with contextlib.redirect_stdout(io.StringIO()):
    check("a multi-GPU training directory suffix is the same bank (ad_v06_c_dinov3l_4gpu on the annotation split)",
          AP.check_bank_benchmark("ad_v06_c_dinov3l_4gpu", ann, False)["ok"])
check("an UNLISTED bank is refused everywhere until it is listed",
      all(raises(lambda rm=rm: AP.check_bank_benchmark("ad_v06_c", rm, False), "not listed in BANK_BENCHMARKS")
          for rms in RUNS.values() for rm in rms)
      and raises(lambda: AP.check_bank_benchmark(None, ann, False), "not listed"))

# ---- 4. through the constructor, every paper arm on its own split -------------------------------------------------------------
SPLIT_OF = {"ad_v06_c_dinov3l": RUNS["ad_annotation"] + RUNS["ad_clip"], "web_scraped_dinov3l": RUNS["ad_web"]}
WRONG_OF = {"ad_v06_c_dinov3l": web, "web_scraped_dinov3l": ann}
arms = sorted(f for f in glob.glob(os.path.join(REPO, "configs", "arms", "**", "*.yaml"), recursive=True)
              if ((yaml.safe_load(open(f)) or {}).get("proposer") or {}).get("method") == "ProtoSimProposer")
ok, refused_wrong = [], []
with contextlib.redirect_stdout(io.StringIO()):
    for f in arms:
        pa = dict(yaml.safe_load(open(f))["proposer"])
        for rm in SPLIT_OF[pa["bank_corpus"]]:
            p = AP.ProtoSimProposer({**pa, "run_meta": rm, "context_mode": "no_context"}, np.random.default_rng(0))
            ok.append(p.bank_benchmark["ok"])
        refused_wrong.append(raises(lambda pa=pa: AP.ProtoSimProposer(
            {**pa, "run_meta": WRONG_OF[pa["bank_corpus"]], "context_mode": "no_context"}, np.random.default_rng(0)),
            "BANK/BENCHMARK MISMATCH"))
check(f"every paper ProtoSim arm ({len(arms)} files: main table + selection ablation, both banks) is accepted on its own "
      f"split through ProtoSimProposer.__init__ ...", len(arms) == 4 and all(ok))
check("... and refused on the other bank's split, at construction", all(refused_wrong))
pa = dict(yaml.safe_load(open(os.path.join(REPO, "configs", "arms", "protosim_web.yaml")))["proposer"])
with contextlib.redirect_stdout(io.StringIO()):
    p = AP.ProtoSimProposer({**pa, "run_meta": ann, "context_mode": "no_context", "allow_bank_benchmark_mismatch": True},
                            np.random.default_rng(0))
check("the web arm on an annotation config runs with the override, which the proposer keeps for its log row",
      p.bank_benchmark["overridden"] is True)
check("a non-bool override is refused",
      raises(lambda: AP.ProtoSimProposer({**pa, "run_meta": ann, "context_mode": "no_context", "allow_bank_benchmark_mismatch": "yes"},
                                         np.random.default_rng(0)), "must be true or false"))
src = open(os.path.join(REPO, "external", "ProtoSim", "addiff_proposer.py")).read()
check("the record goes into the propose log row", '"bank_benchmark": self.bank_benchmark' in src)

print(f"\nOK {len(PASSED)} checks passed")
