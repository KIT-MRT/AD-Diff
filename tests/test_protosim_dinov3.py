"""ProtoSim on a frozen DINOv3 ViT-L/16 (external/ProtoSim: protosim.py, addiff_analysis.py, main.py, protosim_utils.py)
and the bank corpus sampler (tools/make_protosim_bank_corpus.py).
Run: AD_DIFF_DINOV3_DIR=<dir> python tests/test_protosim_dinov3.py   (CPU only; <dir> holds Meta's DINOv3 checkout as
repo/, the real ViT-L is built WITHOUT its weights; without the variable the DINOv3 sections are reported as SKIPPED)

What must hold:
  * the student's backbone stochastic depth: uniform / linear per-block rates; in train mode only the blocks train
    (two calls differ, and only because of stochastic depth), RoPE never rescales; the teacher is deterministic; eval
    mode equals the same weights without it; on by default in main.py for the student only;
  * ProtosimDINOv3 on a tiny DINOv3 ViT: only the prototypes and the final block train, gradients reach them and never the
    backbone; output CLS (B, D) at 224 and 96 px (multi-crop); return_attn (B, K, 1 + 4 + 196); num_prefix_tokens 5
    (ViT-S: 1); the backbone stays in eval mode under model.train() -- and in train mode it WOULD give other tokens
    (DINOv3's RoPE coordinate augmentation), so the guard is real;
  * the real pvit_dinov3_large builds (architecture only): width 1024, 24 blocks, 4 registers, ~304 M frozen backbone
    parameters, final block and K x 1024 prototypes trainable; pretrained=True with no weights file fails;
  * analysis: compute_activations drops CLS + registers (196 patch tokens per image, equal to a manual argmax over tokens
    5:); for ViT-S its counts are upstream calc_stats' instance_counts minus exactly the CLS token's count;
    load_protosim builds the checkpoint's arch (pvit_dinov3_large without weights; no args -> pvit_small; unknown arch
    refused) and loads its state; resolve_dinov3_dir has no built-in default;
  * main.py: --arch pvit_dinov3_large, --dinov3_dir, --data_list parse; pvit_small stays the default;
  * PathListPool: absolute paths in file order; refuses empty, relative and duplicate lists;
  * the corpus sampler on a synthetic index-set tree: population = union of every referenced index set; proportional /
    equal (water-filling) / quota quotas exact; seeded and reproducible; paths via index_sets.patchpath under
    --data-root; set manifests (benchmark versions before 0.6) refused; the summary carries the list's sha256.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from tests.optional_protosim import skip_without_protosim  # noqa: E402
skip_without_protosim()   # the adapter is not part of this release: nothing to test without external/ProtoSim
PS_DIR = os.path.join(REPO, "external", "ProtoSim")
sys.path.insert(0, PS_DIR)
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

torch.set_num_threads(1)
import protosim  # noqa: E402
import addiff_analysis as AA  # noqa: E402
from protosim_utils import PathListPool  # noqa: E402

PASSED = []
TMP = tempfile.mkdtemp(prefix="adiff-protosim-d3-")


def check(name, cond):
    assert cond, f"FAIL: {name}"
    PASSED.append(name)


def raises(fn, exc=Exception, needle=""):
    try:
        fn()
    except exc as e:
        return needle in str(e)
    return False


def dinov3_checks(D3):
    """Every check that needs Meta's DINOv3 checkout (the real ViT-L only as architecture, no weights)."""
    protosim._dinov3_backbones(D3)
    from dinov3.models.vision_transformer import DinoVisionTransformer

    def tiny_backbone(seed=0):
        torch.manual_seed(seed)
        bb = DinoVisionTransformer(img_size=224, patch_size=16, embed_dim=32, depth=2, num_heads=2, ffn_ratio=4, qkv_bias=True,
                                   layerscale_init=1e-5, norm_layer="layernormbf16", ffn_layer="mlp", n_storage_tokens=4,
                                   mask_k_bias=True, pos_embed_rope_base=100, pos_embed_rope_normalize_coords="separate",
                                   pos_embed_rope_rescale_coords=2, pos_embed_rope_dtype="fp32")
        bb.init_weights()
        return bb

    # ---- 1. the wrapper on a tiny DINOv3 ------------------------------------------------------------------------------------------
    m = protosim.ProtosimDINOv3(tiny_backbone(), num_prototypes=16, drop_path_rate=0.1)
    trainable = sorted({n.split(".")[0] for n, p in m.named_parameters() if p.requires_grad})
    check("only ProtoSim's own parts train (prototypes + final block); the DINOv3 backbone is frozen",
          trainable == ["final_block", "protoAT"] and not any(p.requires_grad for p in m.backbone.parameters()))
    m.train()
    x224, x96 = torch.randn(2, 3, 224, 224), torch.randn(3, 3, 96, 96)
    out = m(x224)
    check("forward: the CLS token (B, D) at 224 px and at 96 px (DINO's local crops; RoPE takes any grid)",
          tuple(out.shape) == (2, 32) and tuple(m(x96).shape) == (3, 32))
    out.pow(2).sum().backward()
    check("gradients reach the prototypes and the final block, never the backbone",
          m.protoAT.prototypes.grad is not None and all(p.grad is not None for p in m.final_block.parameters())
          and all(p.grad is None for p in m.backbone.parameters()))
    with torch.no_grad():
        att = m(x224, return_attn=True)
        feats = m.features(x224)
    check("return_attn: (B, K, 1 + 4 registers + 196 patches); features (B, 201, D); num_prefix_tokens 5, ViT-S 1",
          tuple(att.shape) == (2, 16, 201) and tuple(feats.shape) == (2, 201, 32) and m.num_prefix_tokens == 5
          and protosim.ProtosimTransformer.num_prefix_tokens == 1)
    with torch.no_grad():
        m.train()
        f1, f2 = m.features(x224), m.features(x224)
        m.backbone.train()                      # what the guard prevents: DINOv3's train-mode RoPE augmentation
        f3 = m.backbone.forward_features(x224)["x_norm_patchtokens"]
        f4 = m.backbone.forward_features(x224)["x_norm_patchtokens"]
        m.train()
    check("model.train() keeps the backbone in eval mode: the same crop gives the same tokens twice ...",
          not m.backbone.training and torch.equal(f1, f2))
    check("... while a backbone in train mode would NOT (RoPE coordinate jitter) -- the guard is not vacuous", not torch.equal(f3, f4))

    # ---- 1b. the student's backbone stochastic depth ------------------------------------------------------------------------------
    import copy  # noqa: E402
    sd_bb = tiny_backbone(seed=3)
    plain = protosim.ProtosimDINOv3(copy.deepcopy(sd_bb), num_prototypes=16)
    stud = protosim.ProtosimDINOv3(copy.deepcopy(sd_bb), num_prototypes=16, backbone_drop_path_rate=0.5, backbone_drop_path_schedule="uniform")
    plain.load_state_dict(stud.state_dict())
    lin = protosim.ProtosimDINOv3(copy.deepcopy(sd_bb), num_prototypes=16, backbone_drop_path_rate=0.5)   # default: the ramp
    check("per-block rates: the default is the ramp 0..rate (DINO v1's rule, ViT-S's); uniform = the rate in every block",
          [b.sample_drop_ratio for b in stud.backbone.blocks] == [0.5, 0.5] == stud.backbone_drop_path
          and [round(b.sample_drop_ratio, 6) for b in lin.backbone.blocks] == [0.0, 0.5]
          and raises(lambda: protosim.ProtosimDINOv3(tiny_backbone(), 16, backbone_drop_path_rate=0.1, backbone_drop_path_schedule="cosine"),
                     ValueError, "uniform | linear")
          and raises(lambda: protosim.ProtosimDINOv3(tiny_backbone(), 16, backbone_drop_path_rate=1.0), ValueError, "[0, 1)"))
    xb = torch.randn(8, 3, 224, 224)
    stud.train()
    with torch.no_grad():
        torch.manual_seed(1)
        s1 = stud.features(xb)
        torch.manual_seed(2)
        s2 = stud.features(xb)
        r1, r2 = stud.backbone.rope_embed(H=14, W=14), stud.backbone.rope_embed(H=14, W=14)
    check("student in train mode: only the blocks train (stochastic depth active: two calls differ); RoPE, patch embedding and "
          "norm stay in eval mode, so positions are never rescaled",
          all(b.training for b in stud.backbone.blocks) and not stud.backbone.training and not stud.backbone.rope_embed.training
          and not stud.backbone.patch_embed.training and not torch.equal(s1, s2)
          and all(torch.equal(a, b) for a, b in zip(r1, r2)))
    for b in stud.backbone.blocks:
        b.sample_drop_ratio = 0.0
    with torch.no_grad():
        torch.manual_seed(1)
        s3 = stud.features(xb)
        torch.manual_seed(2)
        s4 = stud.features(xb)
    for b in stud.backbone.blocks:
        b.sample_drop_ratio = 0.5
    check("... and that difference is stochastic depth alone: with the blocks' rate set to 0 in the same train mode, two calls agree",
          torch.equal(s3, s4))
    plain.train()
    with torch.no_grad():
        p1, p2 = plain.features(xb), plain.features(xb)
        stud.eval()
        plain.eval()
        e1, e2, e3 = stud.features(xb), stud.features(xb), plain.features(xb)
    check("the teacher (no backbone rate) is deterministic in train mode; in eval mode (analysis) the student drops nothing: "
          "identical to the same weights without stochastic depth",
          torch.equal(p1, p2) and not any(b.training for b in plain.backbone.blocks) and torch.equal(e1, e2) and torch.equal(e1, e3))
    stud.train()
    out = stud(xb[:4])
    out.pow(2).sum().backward()
    check("with backbone stochastic depth, gradients still reach only the prototypes and the final block",
          stud.protoAT.prototypes.grad is not None and all(p.grad is None for p in stud.backbone.parameters()))

    # ---- 2. the real ViT-L, architecture only ---------------------------------------------------------------------------------------
    big = protosim.pvit_dinov3_large(num_prototypes=1024, pretrained=False)
    n_bb = sum(p.numel() for p in big.backbone.parameters())
    check(f"pvit_dinov3_large: width 1024, 24 blocks, 4 registers, {n_bb / 1e6:.0f} M frozen backbone parameters; "
          f"final block + 1024 x 1024 prototypes trainable",
          big.embed_dim == 1024 and len(big.backbone.blocks) == 24 and big.num_prefix_tokens == 5 and 290e6 < n_bb < 320e6
          and tuple(big.protoAT.prototypes.shape) == (1024, 1024)
          and sorted({n.split(".")[0] for n, p in big.named_parameters() if p.requires_grad}) == ["final_block", "protoAT"]
          and big.provenance["backbone"] == "dinov3_vitl16" and big.provenance["repo_commit"] not in (None, ""))
    bigs = protosim.pvit_dinov3_large(num_prototypes=8, pretrained=False, backbone_drop_path_rate=0.1, backbone_drop_path_schedule="uniform")
    bigl = protosim.pvit_dinov3_large(num_prototypes=8, pretrained=False, backbone_drop_path_rate=0.1)
    check("the real ViT-L: no backbone drop path by default (analysis); the default rule is the ramp 0..0.1 over 24 blocks "
          "(mean 0.05: ~2.4 of 48 residual branches per image); uniform = 0.1 in all 24",
          big.backbone_drop_path == [0.0] * 24 and bigs.backbone_drop_path == [0.1] * 24
          and abs(bigl.backbone_drop_path[0]) < 1e-9 and abs(bigl.backbone_drop_path[-1] - 0.1) < 1e-6 and len(bigl.backbone_drop_path) == 24
          and abs(2 * sum(bigl.backbone_drop_path) - 2.4) < 1e-5)
    del big, bigs, bigl
    nowt = os.path.join(TMP, "d3-no-weights")
    os.makedirs(os.path.join(nowt, "weights"))
    os.symlink(os.path.join(D3, "repo"), os.path.join(nowt, "repo"))
    check("pretrained=True without the weights file fails (never a random backbone)",
          raises(lambda: protosim.pvit_dinov3_large(pretrained=True, dinov3_dir=nowt), FileNotFoundError, "random backbone"))
    check("a missing checkout fails", raises(lambda: protosim.pvit_dinov3_large(pretrained=False, dinov3_dir=TMP), FileNotFoundError))


    # ---- 3a. analysis on DINOv3 ------------------------------------------------------------------------------------------
    m.eval()
    for readout in AA.READOUTS:
        counts, assign = AA.compute_activations(m, paths, readout=readout, batch_size=2, device="cpu", num_workers=0)
        with torch.no_grad():
            imgs = torch.stack([AA.analysis_transform()(Image.open(p).convert("RGB")) for p in paths])
            if readout == AA.DOT:
                sim = m(imgs, return_attn=True)
            else:
                sim = torch.nn.functional.normalize(m.protoAT.prototypes.data.float(), dim=1) @ \
                    torch.nn.functional.normalize(m.features(imgs).float(), dim=-1).transpose(-2, -1)
            manual = sim.argmax(dim=1)[:, 5:].numpy()
        check(f"compute_activations ({readout}): 196 patch tokens per image = a manual argmax over tokens 5: (CLS + 4 registers "
              f"dropped), counts sum to 196",
              assign.shape == (5, 196) and np.array_equal(assign, manual) and (counts.sum(1) == 196).all())
    bad = protosim.ProtosimDINOv3(tiny_backbone(), num_prototypes=16)
    bad.num_prefix_tokens = 1
    check("a model that names the wrong prefix count is refused (200 tokens, not 196)",
          raises(lambda: AA.compute_activations(bad, paths[:1], batch_size=1, device="cpu", num_workers=0), RuntimeError, "196"))

    calls = []
    real_factory = protosim.pvit_dinov3_large

    def fake_factory(**kw):
        calls.append(kw)
        return protosim.ProtosimDINOv3(tiny_backbone(seed=5), num_prototypes=kw["num_prototypes"])

    ck = os.path.join(TMP, "bank", "checkpoint.pth")
    os.makedirs(os.path.dirname(ck), exist_ok=True)
    state = {"module.backbone." + k: v for k, v in m.state_dict().items()}
    torch.save({"student": state, "teacher": state, "args": argparse.Namespace(arch="pvit_dinov3_large", dinov3_dir="/somewhere",
                                                                                output_dir="/x/ad_v06_c_dinov3l")}, ck)
    protosim.pvit_dinov3_large = fake_factory
    saved = os.environ.pop("AD_DIFF_DINOV3_DIR", None)
    try:
        loaded, ck_args = AA.load_protosim(ck, 16, device="cpu")
        os.environ["AD_DIFF_DINOV3_DIR"] = "/local/dinov3"
        AA.load_protosim(ck, 16, device="cpu")
    finally:
        protosim.pvit_dinov3_large = real_factory
        os.environ.pop("AD_DIFF_DINOV3_DIR", None)
        if saved is not None:
            os.environ["AD_DIFF_DINOV3_DIR"] = saved
    with torch.no_grad():
        same = torch.equal(loaded(x224, return_attn=True), m(x224, return_attn=True))
    want = {"num_prototypes": 16, "patch_size": 16, "pretrained": False}
    check("load_protosim builds the checkpoint's arch (pvit_dinov3_large, pretrained=False, its recorded dinov3_dir) and loads "
          "its state; $AD_DIFF_DINOV3_DIR wins over the recorded directory",
          calls == [{**want, "dinov3_dir": "/somewhere"}, {**want, "dinov3_dir": "/local/dinov3"}] and same
          and ck_args.arch == "pvit_dinov3_large")


# ---- 3. analysis (ViT-S) and checkpoint loading ---------------------------------------------------------------------
paths = []
rng = np.random.default_rng(0)
for k in range(5):
    p = os.path.join(TMP, f"img{k}.jpg")
    Image.fromarray(rng.integers(0, 255, (60 + 7 * k, 40, 3), dtype=np.uint8)).save(p)
    paths.append(p)
D3 = os.environ.get("AD_DIFF_DINOV3_DIR")
if D3 and os.path.isdir(os.path.join(D3, "repo", "dinov3")):
    check("resolve_dinov3_dir reads $AD_DIFF_DINOV3_DIR", protosim.resolve_dinov3_dir() == D3)
    dinov3_checks(D3)
else:
    print("SKIPPED: the DINOv3 sections (wrapper, stochastic depth, ViT-L architecture, DINOv3 analysis): "
          "set $AD_DIFF_DINOV3_DIR to a directory holding Meta's DINOv3 checkout as repo/")
_saved = os.environ.pop("AD_DIFF_DINOV3_DIR", None)
check("without an argument or $AD_DIFF_DINOV3_DIR, resolve_dinov3_dir fails naming the variable (no built-in default)",
      raises(lambda: protosim.resolve_dinov3_dir(None), FileNotFoundError, "AD_DIFF_DINOV3_DIR")
      and protosim.resolve_dinov3_dir("/explicit/dir") == "/explicit/dir")
if _saved is not None:
    os.environ["AD_DIFF_DINOV3_DIR"] = _saved
vs = protosim.pvit_small(num_prototypes=16).eval()
counts_s, assign_s = AA.compute_activations(vs, paths, readout=AA.DOT, batch_size=2, device="cpu", num_workers=0)
with torch.no_grad():
    imgs = torch.stack([AA.analysis_transform()(Image.open(p).convert("RGB")) for p in paths])
    tok = vs(imgs, return_attn=True).argmax(dim=1).numpy()             # (n, 197): calc_stats' per-token argmax
upstream = np.stack([np.bincount(r, minlength=16) for r in tok])       # calc_stats' instance_counts: all 197 tokens
cls_hot = np.eye(16, dtype=np.int64)[tok[:, 0]]                        # the CLS token's one count per image
check("ViT-S: the per-token assignments are calc_stats' (patch tokens 1:), and our counts are upstream's instance_counts "
      "minus exactly the CLS token's one count per image (rows sum to 196, upstream's to 197)",
      np.array_equal(assign_s, tok[:, 1:]) and (counts_s.sum(1) == 196).all() and (upstream.sum(1) == 197).all()
      and np.array_equal(upstream - counts_s, cls_hot))
os.makedirs(os.path.join(TMP, "bank"), exist_ok=True)
ck2 = os.path.join(TMP, "bank", "noargs.pth")
vs = protosim.pvit_small(num_prototypes=16)
torch.save({"student": {"module.backbone." + k: v for k, v in vs.state_dict().items()}}, ck2)
check("a checkpoint without args is pvit_small, as before", isinstance(AA.load_protosim(ck2, 16, device="cpu")[0],
                                                                       protosim.ProtosimTransformer))
ck3 = os.path.join(TMP, "bank", "unknown.pth")
torch.save({"student": {"module.backbone." + k: v for k, v in vs.state_dict().items()},
            "args": argparse.Namespace(arch="pvit_huge")}, ck3)
check("an unknown arch is refused", raises(lambda: AA.load_protosim(ck3, 16, device="cpu"), ValueError, "pvit_huge"))

# ---- 4. main.py's parser --------------------------------------------------------------------------------------------------------
cwd = os.getcwd()
os.chdir(PS_DIR)
try:
    sys.modules.pop("main", None)
    import main as PM
    assert os.path.realpath(PM.__file__) == os.path.realpath(os.path.join(PS_DIR, "main.py")), PM.__file__
    pa = PM.get_args_parser()
    a1 = pa.parse_args(["--arch", "pvit_dinov3_large", "--dinov3_dir", "/d", "--data_list", "/l.txt"])
    a2 = pa.parse_args(["--dinov3_backbone_drop_path", "False", "--dinov3_drop_path_schedule", "uniform"])
    a0 = pa.parse_args([])
finally:
    os.chdir(cwd)
check("main.py: --arch pvit_dinov3_large, --dinov3_dir, --data_list parse; pvit_small stays the default",
      a1.arch == "pvit_dinov3_large" and a1.dinov3_dir == "/d" and a1.data_list == "/l.txt" and a0.arch == "pvit_small"
      and a0.data_list is None)
src = open(os.path.join(PS_DIR, "main.py")).read()
check("main.py skips DINO v1's --pretrained_backbone for the DINOv3 arch and records the backbone provenance",
      "if args.arch != 'pvit_dinov3_large':\n        utils.restart_from_checkpoint(args.pretrained_backbone" in src
      and "args.backbone_provenance = student.provenance" in src)
check("main.py: the student's backbone drop path is ON by default at --drop_path_rate (0.1) with the ramp; it can be "
      "switched off or to uniform; only the student gets it (the teacher's constructor has no backbone rate)",
      a0.dinov3_backbone_drop_path is True and a0.dinov3_drop_path_schedule == "linear" and a0.drop_path_rate == 0.1
      and a2.dinov3_backbone_drop_path is False and a2.dinov3_drop_path_schedule == "uniform"
      and "backbone_drop_path_rate=args.drop_path_rate if args.dinov3_backbone_drop_path else 0.0" in src
      and src.count("backbone_drop_path_rate=") == 1)

# ---- 5. PathListPool -------------------------------------------------------------------------------------------------------------
def listfile(name, lines):
    p = os.path.join(TMP, name)
    open(p, "w").write("".join(l + "\n" for l in lines))
    return p


pl = PathListPool(listfile("ok.txt", [paths[2], paths[0]]))
check("PathListPool: absolute paths in file order, items like ImageFolderPool", pl.samples == [paths[2], paths[0]] and len(pl) == 2
      and pl[0][1] == 0)
check("PathListPool refuses an empty list, relative paths and duplicates",
      raises(lambda: PathListPool(listfile("e.txt", [])), ValueError, "no image paths")
      and raises(lambda: PathListPool(listfile("r.txt", ["a/b.jpg"])), ValueError, "relative")
      and raises(lambda: PathListPool(listfile("d.txt", [paths[0], paths[0]])), ValueError, "duplicate"))

# ---- 6. the corpus sampler ---------------------------------------------------------------------------------------------------------
from components import index_sets as IS  # noqa: E402

root = os.path.join(TMP, "bench")
cfgs = os.path.join(root, "configs", "metadata_filtered", "x", "pad0-5_color0-0-0")
ad = os.path.join(root, "ad-datasets")
os.makedirs(cfgs)
sets = {"kitti/a": ("kitti", {"Car": range(0, 30)}), "kitti/b": ("kitti", {"Car": range(20, 40), "Van": range(0, 5)}),
        "nuimages/a": ("nuimages", {"vehicle": range(0, 300)}), "zod/a": ("zod", {"Vehicle": range(0, 2000)}),
        "zod/b": ("zod", {"PoleObject": range(0, 1000)})}
for name, (ds, by) in sets.items():
    p = os.path.join(ad, "metadata_filtered", "index_sets", f"{name}.idxset.json")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(IS.build(ds, {c: list(r) for c, r in by.items()}), open(p, "w"))
import yaml  # noqa: E402
yaml.safe_dump({"data": {"group1_dir": "metadata_filtered/index_sets/kitti/a.idxset.json",
                         "group2_dir": "metadata_filtered/index_sets/kitti/b.idxset.json"}}, open(os.path.join(cfgs, "k.yaml"), "w"))
yaml.safe_dump({"data": {"group1_dir": "metadata_filtered/index_sets/zod/a.idxset.json", "group2_dir": "metadata_filtered/index_sets/zod/b.idxset.json",
                         "dilution_dataset": "metadata_filtered/index_sets/nuimages/a.idxset.json"}}, open(os.path.join(cfgs, "z.yaml"), "w"))
TOOL = os.path.join(REPO, "tools", "make_protosim_bank_corpus.py")


def corpus(*extra, out="c.txt"):
    o = os.path.join(TMP, out)
    r = subprocess.run([sys.executable, TOOL, "--bench-root", cfgs, "--data-root", "/data/bench/ad-datasets", "--seed", "7",
                        "--out", o, *extra], capture_output=True, text=True)
    return r, o


import importlib.util  # noqa: E402
spec = importlib.util.spec_from_file_location("mkcorpus", TOOL)
MK = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MK)
sizes = {"kitti": 45, "nuimages": 300, "zod": 3000}
check("population = the union of every referenced index set (kitti a+b overlap counted once: 40 Car + 5 Van)",
      {ds: len(v) for ds, v in MK.population(MK.config_refs([cfgs])[0], ad).items()} == sizes)
check("proportional: largest-remainder quotas ~ pool size, summing to the total",
      MK.allocate(sizes, 669, "proportional") == {"kitti": 9, "nuimages": 60, "zod": 600})
check("equal: water-filling -- a dataset below its share gives all of it, the rest is split among the others",
      MK.allocate(sizes, 900, "equal") == {"kitti": 45, "nuimages": 300, "zod": 555}
      and MK.allocate(sizes, 120, "equal") == {"kitti": 40, "nuimages": 40, "zod": 40})
check("quota: exact, every dataset named, within its pool, summing to the total; a bad quota is refused",
      MK.allocate(sizes, 100, "quota", {"kitti": 10, "nuimages": 40, "zod": 50}) == {"kitti": 10, "nuimages": 40, "zod": 50}
      and raises(lambda: MK.allocate(sizes, 100, "quota", {"kitti": 50, "zod": 50}), ValueError, "every dataset")
      and raises(lambda: MK.allocate(sizes, 100, "quota", {"kitti": 46, "nuimages": 4, "zod": 50}), ValueError, "outside")
      and raises(lambda: MK.allocate(sizes, 4000, "equal"), ValueError, "exceeds the pool"))
r1, o1 = corpus("--total", "900", "--allocation", "equal")
r2, o2 = corpus("--total", "900", "--allocation", "equal", out="c2.txt")
r3, o3 = corpus("--total", "900", "--allocation", "equal", "--seed", "8", out="c3.txt")
lines = [l.strip() for l in open(o1)]
summ = json.load(open(o1 + ".json"))
check("the tool: 900 sorted distinct paths, all of kitti and nuimages, 555 of zod",
      r1.returncode == 0 and len(lines) == len(set(lines)) == 900 and lines == sorted(lines)
      and sum("/kitti/" in l for l in lines) == 45 and sum("/nuimages/" in l for l in lines) == 300
      and sum("/zod/" in l for l in lines) == 555)
check("paths = --data-root + index_sets.patchpath in the C variant",
      os.path.join("/data/bench/ad-datasets", IS.patchpath("kitti", "Van", 3, "pad0-5_c0-0-0")) in lines)
check("reproducible: the same seed gives the identical list, another seed another one (--seed after the defaults wins)",
      open(o1).read() == open(o2).read() and open(o1).read() != open(o3).read())
check("the summary: allocation, per-dataset pool / quota / classes, the list's sha256",
      summ["allocation"] == "equal" and summ["datasets"]["zod"] == {"pool": 3000, "quota": 555,
                                                                    "classes": summ["datasets"]["zod"]["classes"]}
      and sum(summ["datasets"]["zod"]["classes"].values()) == 555
      and summ["sha256"] == hashlib.sha256(open(o1, "rb").read()).hexdigest())
yaml.safe_dump({"data": {"group1_dir": "metadata_filtered/splits/x.json", "group2_dir": "metadata_filtered/index_sets/zod/b.idxset.json"}},
               open(os.path.join(cfgs, "old.yaml"), "w"))
r4, _ = corpus("--total", "10", "--allocation", "equal", out="c4.txt")
check("a set-manifest reference (benchmark versions before 0.6) is refused", r4.returncode != 0 and "not index sets" in r4.stderr)

print(f"\nOK {len(PASSED)} checks passed")
