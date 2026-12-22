"""ProtoSim crop_layout: separate -- each prototype's firing-region crops reach the VLM as separate images at native
resolution instead of 128 px tiles of one montage -- and the montage layout, which stays available.
What this pins (CPU, synthetic images, stubbed VLM and bank):
  * CROP_PROMPT lives in components/prompts.py with ProtoSim's EXACT bytes (sha256), and the adapter's module-level name
    is an alias of it -- it is inside every caption request;
  * build_montage renders BYTE-IDENTICAL PNGs (recorded sha256) for all four (crop|marked) x (one|both grids) combinations;
  * build_crops uses the SAME top images as the montage, and each crop's box is _tile's 224-space box mapped back
    through the stretch (x * W / 224, y * H / 224, floor/ceil), on non-square images and several masks; concurrent
    writers never expose a partial PNG;
  * separate + marked is refused at __init__; _caption_separate sends a LIST of crops with CROP_PROMPT_SEPARATE (or the
    two-group prompts), greedy, crop_max_edge as max_image_edge; propose() refuses a bank whose patch_size != 16.
Run: python tests/test_protosim_separate_crops.py   (CPU only, no server)
"""
import hashlib
import math
import glob
import os
import sys
import tempfile
import types

import numpy as np
import yaml
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from tests.optional_protosim import skip_without_protosim  # noqa: E402
skip_without_protosim()   # the adapter is not part of this release: nothing to test without external/ProtoSim
sys.path.insert(0, os.path.join(ROOT, "external", "ProtoSim"))
import external.ProtoSim.addiff_proposer as ap  # noqa: E402
from components import prompts  # noqa: E402

failures = []
checks = 0


def check(name, cond):
    global checks
    checks += 1
    if not cond:
        failures.append(name)
        print("FAIL:", name)


def raises(fn, text):
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        return text in str(e)
    return False


# ---- the prompt ------------------------------------------------------------------------------------------
check("CROP_PROMPT keeps ProtoSim's exact bytes after the move",
      hashlib.sha256(prompts.CROP_PROMPT.encode()).hexdigest() == "255a753c2c12b73560889edece54eea091745fe18b24d4d7df6bf0948400849d")
check("the adapter's CROP_PROMPT is an alias of the shared constant", ap.CROP_PROMPT is prompts.CROP_PROMPT)
check("CROP_PROMPT_SEPARATE differs only in its first clause",
      prompts.CROP_PROMPT.replace("Each tile is", "Each of the following images is") == prompts.CROP_PROMPT_SEPARATE)

# ---- fixed synthetic input, identical to the one the baseline hashes were recorded with -----------------------
BASELINE = {("crop", False): "da60230ede8df0e0d1fcdd23f6b1187e99f3fc4c4096c8b066e768f2a0064b0f",
            ("crop", True): "83960cb56db5557f4aace4e18afe6e10e488b8ca10f87932407397bc567d481c",
            ("marked", False): "5aac91e6144a236b6b18480014aef248acc90abd4e9fc9ff81bb24a0a637c85b",
            ("marked", True): "a25e29a850c4f190d1781c22a20ab723de4741d7973d8421812e92cda25b0e2d"}
with tempfile.TemporaryDirectory() as td:
    rng = np.random.default_rng(7)
    paths = []
    for i, (w, h) in enumerate([(300, 120), (120, 300), (224, 224), (640, 480)]):
        arr = (rng.random((h, w, 3)) * 255).astype(np.uint8)
        p = os.path.join(td, f"src{i}.png"); Image.fromarray(arr).save(p); paths.append(p)
    assign = rng.integers(0, 6, size=(4, 196)); counts = np.stack([np.bincount(a, minlength=6) for a in assign])
    for (mode, both), want in BASELINE.items():
        d = os.path.join(td, f"{mode}_{int(both)}"); os.makedirs(d)
        m = ap.build_montage(d, paths, counts, assign, 2, n_examples=3, mode=mode, margin=1, bank_key="k",
                             **({"paths_b": paths[::-1], "counts_b": counts[::-1], "assign_b": assign[::-1]} if both else {}))
        check(f"montage ({mode}, both_grids={both}) is byte-identical to the recorded rendering",
              hashlib.sha256(open(m, "rb").read()).hexdigest() == want)

    # ---- build_crops: same images, _tile's box mapped back to the original --------------------------------------
    for proto in range(6):
        for margin in (0, 1, 2):
            cdir = os.path.join(td, f"crops_{proto}_{margin}")
            crops, boxes = ap.build_crops(cdir, paths, counts, assign, proto, n_examples=3, margin=margin, bank_key="k")
            top = ap.top_examples(counts, proto, 3)
            ok = len(crops) == len(top)
            for i, b, cp in zip(top, boxes, crops):
                W, H = Image.open(paths[i]).size
                mask = (assign[i] == proto).reshape(14, 14)
                ys, xs = np.where(mask)
                y0, y1 = max(0, ys.min() - margin), min(13, ys.max() + margin)
                x0, x1 = max(0, xs.min() - margin), min(13, xs.max() + margin)
                b224 = (x0 * 16, y0 * 16, (x1 + 1) * 16, (y1 + 1) * 16)            # _tile's crop box, verbatim
                want = (max(0, math.floor(b224[0] * W / 224)), max(0, math.floor(b224[1] * H / 224)),
                        min(W, math.ceil(b224[2] * W / 224)), min(H, math.ceil(b224[3] * H / 224)))
                ok &= tuple(b) == want and Image.open(cp).size == (b[2] - b[0], b[3] - b[1])
            check(f"build_crops (prototype {proto}, margin {margin}): the montage's images, _tile's box in original pixels", ok)
    crops, _ = ap.build_crops(os.path.join(td, "cc"), paths, counts, assign, 2, n_examples=3, margin=1, bank_key="k")
    mt = [os.path.getmtime(c) for c in crops]
    crops2, _ = ap.build_crops(os.path.join(td, "cc"), paths, counts, assign, 2, n_examples=3, margin=1, bank_key="k")
    check("build_crops: content-addressed, not rewritten on a second call", crops == crops2 and mt == [os.path.getmtime(c) for c in crops2])
    crops3, _ = ap.build_crops(os.path.join(td, "cc"), paths, counts, assign, 2, n_examples=3, margin=1, bank_key="other")
    check("build_crops: a different bank_key gives different files (which tokens fired can change)", set(crops3).isdisjoint(crops))
    check("build_crops: a prototype that fired nowhere gives no crops",
          ap.build_crops(os.path.join(td, "cz"), paths, np.zeros_like(counts), assign, 2) == ([], []))

    # ---- concurrent writers of the same content-addressed crops / montage never expose a partial PNG ------------
    import threading
    from concurrent.futures import ThreadPoolExecutor
    rdir = os.path.join(td, "race"); os.makedirs(rdir)
    big = []
    for i in range(6):   # large sources, so a PNG takes long enough to write for a reader to catch it mid-write
        arr = (np.random.default_rng(100 + i).random((1600, 1600, 3)) * 255).astype(np.uint8)
        p = os.path.join(td, f"big{i}.png"); Image.fromarray(arr).save(p); big.append(p)
    assign_b = np.random.default_rng(11).integers(0, 3, size=(6, 196))
    counts_b = np.stack([np.bincount(a, minlength=3) for a in assign_b])
    stop, bad, seen = threading.Event(), [], set()

    def reader():
        while not stop.is_set():
            for f in os.listdir(rdir):
                if f.startswith("crop_") and f.endswith(".png"):
                    try:
                        with Image.open(os.path.join(rdir, f)) as im:
                            im.load()
                        seen.add(f)
                    except Exception as e:   # a partial PNG: the VLM client would fail with "cannot identify image file"
                        bad.append((f, type(e).__name__))

    rt = threading.Thread(target=reader); rt.start()
    with ThreadPoolExecutor(8) as ex:
        outs = list(ex.map(lambda _: ap.build_crops(rdir, big, counts_b, assign_b, 1, n_examples=6, margin=1, bank_key="r")[0],
                           range(16)))
    stop.set(); rt.join()
    check(f"16 concurrent build_crops of the same crops: every file a reader saw was a complete PNG "
          f"({len(seen)} seen, {len(bad)} partial)", not bad and len(seen) > 0)
    check("... every call returned the same paths, and no temporary file is left behind",
          all(o == outs[0] for o in outs) and not [f for f in os.listdir(rdir) if ".tmp" in f])   # temp names: <name>.tmp-<host>-<pid>-<thread>
    first = outs[0][0]; m0 = os.path.getmtime(first)
    ap._save_atomic(Image.new("RGB", (4, 4)), first)
    check("_save_atomic keeps an existing complete file (no replace, mtime unchanged)",
          os.path.getmtime(first) == m0 and Image.open(first).size != (4, 4))
    check("_save_atomic writes through components.atomic_files.write_once (first writer wins, host in the temp name)",
          "write_once(path, lambda tmp: im.save(tmp" in open(ap.__file__).read())

    # ---- the proposer: refusals, the separate caption call, the patch-size guard --------------------------------
    base = yaml.safe_load(open(os.path.join(ROOT, "configs", "arms", "protosim.yaml")))["proposer"]
    base = {**base, "checkpoint": os.path.join(td, "fake.pth"), "montage_dir": os.path.join(td, "m"),
            "cache_activations": False}   # propose() reaches the activation cache before the bank check; keep the repo-local LMDB untouched
    mk = lambda **kw: ap.ProtoSimProposer({**base, **kw}, np.random.default_rng(0))  # noqa: E731
    check("protosim.yaml pins crop_layout: separate", mk().crop_layout == "separate")
    _nokey = {k: v for k, v in base.items() if k != "crop_layout"}
    check("with no crop_layout key, crop mode defaults to SEPARATE",
          ap.ProtoSimProposer(_nokey, np.random.default_rng(0)).crop_layout == "separate")
    check("with no crop_layout key, marked mode defaults to montage (not a refusal)",
          ap.ProtoSimProposer({**_nokey, "montage_mode": "marked"}, np.random.default_rng(0)).crop_layout == "montage")
    check("crop_layout: montage is still accepted under montage_mode: crop", mk(crop_layout="montage").crop_layout == "montage")
    _arms = sorted(f for f in glob.glob(os.path.join(ROOT, "configs", "arms", "**", "*.yaml"), recursive=True)
                   if ((yaml.safe_load(open(f)) or {}).get("proposer") or {}).get("method") == "ProtoSimProposer")
    check(f"every paper ProtoSim arm pins crop_layout: separate under montage_mode: crop ({len(_arms)} arms)",
          len(_arms) == 4 and all(yaml.safe_load(open(a))["proposer"].get("crop_layout") == "separate"
                                  and yaml.safe_load(open(a))["proposer"].get("montage_mode") == "crop" for a in _arms))
    check("separate + montage_mode: marked is refused", raises(lambda: mk(crop_layout="separate", montage_mode="marked"), "montage_mode: crop"))
    check("separate + both_grids is accepted (two groups of separate crops)", mk(crop_layout="separate", both_grids=True).both_grids is True)
    check("an unknown crop_layout is refused", raises(lambda: mk(crop_layout="grid"), "crop_layout must be one of"))
    prop = mk(crop_layout="separate", crop_max_edge=512)
    seen = []
    ap.get_vlm_output = lambda images, prompt, model, host, **kw: (seen.append((images, prompt, kw)), "* **red bricks**\nmore")[1]
    name = prop._caption_separate(crops)
    check("separate: a LIST of crop images, CROP_PROMPT_SEPARATE, greedy, max_image_edge passed",
          seen and seen[0][0] == crops and seen[0][1] == prompts.CROP_PROMPT_SEPARATE
          and seen[0][2].get("greedy") is True and seen[0][2].get("max_image_edge") == 512)
    check("separate: the same caption cleanup as the montage path", name == "red bricks")
    # separate + both_grids: Group A crops, B's firing crops as Group B, the comparative response prompt
    propb = mk(crop_layout="separate", both_grids=True)
    crops_b, _ = ap.build_crops(os.path.join(td, "cb"), paths[::-1], counts[::-1], assign[::-1], 2, n_examples=3, margin=1, bank_key="k")
    seen.clear()
    propb._caption_separate(crops, crops_b)
    kw = seen[0][2]
    check("separate+both_grids: Group A crops, then B's crops as images2",
          seen[0][0] == crops and kw.get("images2") == crops_b and len(crops_b) >= 1)
    check("separate+both_grids: CROP_GROUP_A / CROP_GROUP_B / CROP_GROUPS_RESPONSE prompts, greedy, native resolution",
          seen[0][1] == prompts.CROP_GROUP_A_PROMPT and kw.get("prompt2") == prompts.CROP_GROUP_B_PROMPT
          and kw.get("prompt3") == prompts.CROP_GROUPS_RESPONSE_PROMPT
          and kw.get("greedy") is True and kw.get("max_image_edge") is None)
    seen.clear()
    propb._caption_separate(crops)
    check("separate, one group, even with both_grids set: the single-group prompt (e.g. an inverted prototype)",
          seen[0][1] == prompts.CROP_PROMPT_SEPARATE and "images2" not in seen[0][2])
    ap.load_protosim = lambda *a, **k: (object(), types.SimpleNamespace(patch_size=8))
    # The bank loads lazily, on the first activation-cache miss; the cache key stats the checkpoint before that, so the
    # file has to exist for propose() to get as far as the refusal.
    if not os.path.exists(prop.checkpoint):
        os.makedirs(os.path.dirname(prop.checkpoint) or ".", exist_ok=True)
        open(prop.checkpoint, "wb").close()
    check("propose() refuses a bank whose patch_size is not 16 (at the first activation miss, where the bank loads)",
          raises(lambda: prop.propose([{"path": p} for p in paths[:2]], [{"path": p} for p in paths[2:]]), "patch_size"))

print(f"OK {checks} checks passed" if not failures else f"{len(failures)} of {checks} checks FAILED")
sys.exit(1 if failures else 0)
