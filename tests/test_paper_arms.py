"""The paper's approach configs ("arms", configs/arms/): every arm exists, loads, and has the settings that define it.

Run: python tests/test_paper_arms.py   (CPU only; no server, no model weights, no benchmark data)

What must hold:
  * configs/arms/ holds exactly the paper's 47 arms (+ README.md), and the README names every file;
  * configs/base.yaml has exactly the settings of configs/arms/two_stage_image_based.yaml;
  * every arm shares the header, the web-scraped default data block and the gpt-oss-120b judge; full-set approaches hand
    every image to their proposer (data.max_full_dataset_samples null), the sampling ones cap it at 1000;
  * five root approaches (two-stage image- and feature-based, single-stage image-based, HypotheSAEs on captions, ProtoSim)
    have exactly the settings pinned below; every other arm is its parent with exactly the listed changes, so each
    ablation changes only what it says;
  * every arm: classes that resolve in main.py, prompt names that exist in components/prompts.py, mode blocks only for
    declared modes, Qwen3.8-27B wherever a Qwen model writes the text a proposer reads (proposer, annotator, captioner of
    caption-reading arms), the SigLIP 2 giant model wherever CLIPRanker ranks;
  * proposer.max_image_edge is what serve.utils_vlm.max_image_edge_for gives for the arm's images per request at
    Qwen3.8's served context of 262,144 tokens;
  * the context-ablation views resolve on the C tree (pad0-5_c0-0-0) to the registers the paper describes; a coordinate
    view is refused on a csv-mode config, a ranker view under NullRanker;
  * the server roles of every stage (sweeps.sweep_driver.roles_for);
  * the DINOv3 embedder of hypothesaes_images is built from its block without loading weights and asks for
    embedding.dinov3.dir or $AD_DIFF_DINOV3_DIR when it needs the files.
"""
import atexit
import copy
import glob
import os
import shutil
import sys
import tempfile

from omegaconf import OmegaConf

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from tests.optional_protosim import AVAILABLE as PROTOSIM_AVAILABLE, skipped as protosim_skipped  # noqa: E402
os.chdir(REPO)
os.environ.pop("AD_DIFF_DINOV3_DIR", None)
# every cache the imports open is a throwaway LMDB delta (no base, no Valkey), removed at exit
for _k in ("AD_DIFF_CACHE_ROOT", "AD_DIFF_CACHE_BACKEND", "AD_DIFF_CACHE_BASE", "AD_DIFF_CACHE_VALKEY_STATE"):
    os.environ.pop(_k, None)
_CACHE_TMP = tempfile.mkdtemp(prefix="paper-arms-cache-")
os.environ["AD_DIFF_CACHE_DELTA"] = _CACHE_TMP
atexit.register(shutil.rmtree, _CACHE_TMP, ignore_errors=True)

import main as M  # noqa: E402
from components import difference_modes as DM  # noqa: E402
from components import prompts as PR  # noqa: E402
from components.embedders import DINOv3HubEmbedder, make_embedder  # noqa: E402
from serve.utils_vlm import max_image_edge_for  # noqa: E402
from sweeps.sweep_driver import roles_for  # noqa: E402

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


ARMS_DIR = os.path.join(REPO, "configs", "arms")
Q38, QVL = "Qwen/Qwen3.8-27B", "Qwen/Qwen3-VL-30B-A3B-Instruct"
SIGLIP2 = "google/siglip2-giant-opt-patch16-384"
QWEN38_CONTEXT = 262144   # max_model_len the Qwen3.8 server is started with


def load(name):
    """An arm as main.load_config reads it (OmegaConf, then a plain container)."""
    return OmegaConf.to_container(OmegaConf.load(os.path.join(ARMS_DIR, name + ".yaml")))


def flat(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict) and v:
            out.update(flat(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


ABSENT = object()   # in a change list: the key (and everything below it) is removed


def apply(parent, changes):
    """The flattened parent with `changes` applied: {dotted key: new value (a dict is a whole new block) | ABSENT}."""
    out = flat(parent)
    for k, v in changes.items():
        for old in [x for x in out if x == k or x.startswith(k + ".")]:
            del out[old]
        if v is ABSENT:
            continue
        if isinstance(v, dict) and v:
            out.update(flat(v, k + "."))
        else:
            out[k] = v
    return out


# ---- inventory -------------------------------------------------------------------------------------------------------
MAIN = ["two_stage_image_based", "two_stage_caption_based", "two_stage_feature_based", "single_stage_image_based",
        "single_stage_caption_based", "single_stage_feature_based", "full_set_feature_based", "protosim", "protosim_web",
        "hypothesaes_captions", "hypothesaes_images"]
MULTI = [f"multi_difference/two_stage_{p}_based_no_diversity_reranking" for p in ("image", "caption")]
SELECTION = ([f"selection_ablation/{a}_fisher_test" for a in ("hypothesaes_captions", "hypothesaes_images", "protosim", "protosim_web")]
             + [f"selection_ablation/hypothesaes_{m}_{v}" for m in ("captions", "images")
                for v in ("lasso_ranked_by_p", "percentile_bins", "fidelity_scoring")])
CONTEXT = ([f"context_ablation/two_stage_{p}_based_long_prompt{r}" for p in ("image", "caption")
            for r in ("", "_ranker_tight_crop", "_ranker_red_box")]
           + [f"context_ablation/two_stage_feature_based_ranker_{r}" for r in ("tight_crop", "red_box")]
           + [f"context_ablation/{a}_{v}" for a in ("single_stage_image_based", "single_stage_caption_based", "hypothesaes_captions")
              for v in ("box_coordinates", "full_frame_coordinates", "full_frame_red_box")])
PROPRIETARY = [f"proprietary_models/{a}" for a in (
    "claude_sonnet_5_5_single_stage_image_based", "claude_sonnet_5_5_single_stage_caption_based",
    "claude_haiku_5_5_single_stage_caption_based", "claude_sonnet_5_5_single_stage_caption_based_800_captions",
    "single_stage_caption_based_340_captions", "single_stage_caption_based_800_captions_yarn",
    "single_stage_caption_based_1250_captions_yarn")]
EXPECTED = MAIN + MULTI + SELECTION + CONTEXT + PROPRIETARY

on_disk = sorted(os.path.relpath(p, ARMS_DIR)[:-5] for p in glob.glob(os.path.join(ARMS_DIR, "**", "*.yaml"), recursive=True))
check("configs/arms/ holds exactly the paper's 47 arms", len(EXPECTED) == 47 and on_disk == sorted(EXPECTED))
check("configs/arms/ holds no other file but README.md",
      sorted(os.path.relpath(p, ARMS_DIR) for p in glob.glob(os.path.join(ARMS_DIR, "**", "*"), recursive=True)
             if os.path.isfile(p) and not p.endswith(".yaml")) == ["README.md"])
readme = open(os.path.join(ARMS_DIR, "README.md"), encoding="utf-8").read()
check("the arms README names every main-results arm file", all(f"`{a}.yaml`" in readme for a in MAIN))
check("the arms README names every ablation and proprietary-model directory",
      all(f"`{d}/`" in readme for d in ("multi_difference", "selection_ablation", "context_ablation", "proprietary_models")))
ARM = {a: load(a) for a in EXPECTED}

# ---- configs/base.yaml ---------------------------------------------------------------------------------------------------
check("configs/base.yaml loads to exactly configs/arms/two_stage_image_based.yaml",
      OmegaConf.to_container(OmegaConf.load(os.path.join(REPO, "configs", "base.yaml"))) == ARM["two_stage_image_based"]
      and M.DEFAULT_BASE_CONFIG == "configs/base.yaml")

# ---- shared blocks ---------------------------------------------------------------------------------------------------------
JUDGE = {"method": "LLMEvaluator", "model": "openai/gpt-oss-120b", "n_hypotheses": 5, "think": True, "greedy": False}
DATA = {"mode": "csv", "root": "./data/pairedimagesets/", "name": "Data", "group1": "A", "group2": "B", "purity": 1.0,
        "subset": False}
FULL_SET = ("HypotheSAEsProposer", "ProtoSimProposer", "VLMQwenFeatureFullSetProposer")
check("every arm: project AD-Diff_Bench, wandb on", all(a["project"] == "AD-Diff_Bench" and a["wandb"] is True for a in ARM.values()))
check("every arm: the gpt-oss-120b judge (5 hypotheses, thinking, sampled)", all(a["evaluator"] == JUDGE for a in ARM.values()))
check("every arm: the default data block (a benchmark config replaces it)",
      all({k: v for k, v in a["data"].items() if k != "max_full_dataset_samples"} == DATA for a in ARM.values()))
check("full-set approaches see every image (max_full_dataset_samples null), sampling approaches at most 1000 per set",
      all(a["data"]["max_full_dataset_samples"] == (None if a["proposer"]["method"] in FULL_SET else 1000) for a in ARM.values()))
check("top-level keys are the documented ones",
      all(set(a) <= {"project", "wandb", "data", "context_mode", "captioner", "proposer", "ranker", "evaluator", "views",
                     DM.ARM_MODES_KEY, DM.PROPOSER_MODES_KEY, DM.RANKER_MODES_KEY} for a in ARM.values()))

# ---- the five roots, pinned completely (header, data block and judge checked above) -----------------------------------
ROOTS = {
    "two_stage_image_based": {
        "data": {"max_full_dataset_samples": 1000},
        "context_mode": "red_bbox",
        "captioner": {"model": QVL, "prompt": "CAPTIONING_PROMPT"},   # not read by the image-based proposer
        "proposer": {"truncated_list_keep_first": 10, "max_tokens": 512, "structured_output": {"bullets": 10},
                     "method": "VLMMultipleImageProposer", "max_image_edge": 2560, "model": Q38, "num_rounds": 3,
                     "num_samples": 20, "sampling_method": "random", "prompt1": "VLM_USER_PROMPT_GROUP_1",
                     "prompt2": "VLM_USER_PROMPT_GROUP_2", "prompt3": "VLM_USER_PROMPT_RESPONSE_SHORT",
                     "system_prompt": "VLM_SYSTEM_PROMPT_SHORT", "presence_penalty": 0.0},
        "ranker": {"method": "CLIPRanker", "model": SIGLIP2, "max_num_samples": None, "classify_threshold": 0.3,
                   "sort_key": "auroc", "sort_descending": True},
        "difference_modes": ["single", "null", "multi"],
        "ranker_modes": {"multi": {"multi_redundancy": "text_cosine"}},
    },
    "two_stage_feature_based": {
        "data": {"max_full_dataset_samples": 1000},
        "context_mode": "red_bbox",
        "captioner": {"model": Q38, "prompt": "CAPTIONING_PROMPT"},
        "proposer": {"method": "VLMQwenFeatureEmbedsProposer", "model": Q38, "num_rounds": 3, "num_samples": 20,
                     "sampling_method": "random", "num_hypotheses": 10, "prompt": "FEATURE_PROMPT",
                     "feature_preprocessing": {"size": 256, "resize": "center_crop"}, "vision_device": "cuda",
                     "vision_dtype": "bfloat16", "max_tokens": 128},
        "ranker": {"method": "CLIPRanker", "model": SIGLIP2, "max_num_samples": None, "classify_threshold": 0.3,
                   "sort_key": "auroc", "sort_descending": True},
        "difference_modes": ["single", "null", "multi"],
        "ranker_modes": {"multi": {"multi_redundancy": "text_cosine"}},
    },
    "single_stage_image_based": {
        "data": {"max_full_dataset_samples": 1000},
        "context_mode": "red_bbox",
        "captioner": {"model": QVL, "prompt": "CAPTIONING_PROMPT"},   # not read by the image-based proposer
        "proposer": {"method": "VLMMultipleImageProposer", "max_image_edge": 1120, "model": Q38, "num_rounds": 1,
                     "num_samples": 100, "sampling_method": "random", "prompt1": "VLM_USER_PROMPT_GROUP_1",
                     "prompt2": "VLM_USER_PROMPT_GROUP_2", "prompt3": "VLM_USER_PROMPT_RESPONSE",
                     "system_prompt": "VLM_SYSTEM_PROMPT_ZEROSHOT", "truncated_list_keep_first": 5, "max_tokens": 512,
                     "structured_output": {"bullets": 5}},
        "ranker": {"method": "NullRanker", "classify_threshold": 0.0},
        "difference_modes": ["single", "null", "multi"],
        "proposer_modes": {
            "null": {"system_prompt": "VLM_SYSTEM_PROMPT_ZEROSHOT_NULL", "prompt3": "VLM_USER_PROMPT_RESPONSE_NULL",
                     "structured_output": {"bullets": 5, "alternative": "NO DIFFERENCE"},
                     "no_difference_answer": "NO DIFFERENCE"},
            "multi": {"system_prompt": "VLM_SYSTEM_PROMPT_ZEROSHOT_MULTI", "prompt3": "VLM_USER_PROMPT_RESPONSE_MULTI",
                      "structured_output": {"bullets": 25, "min_bullets": 2}, "max_tokens": 1536,
                      "truncated_list_keep_first": 25}},
    },
    "hypothesaes_captions": {
        "data": {"max_full_dataset_samples": None},
        "context_mode": "red_bbox",
        "captioner": {"max_tokens": 1024, "model": Q38, "prompt": "CAPTIONING_PROMPT"},
        "proposer": {"max_interpretation_tokens": 256, "annotation_max_tokens": 128, "method": "HypotheSAEsProposer",
                     "model": Q38, "annotator_model": Q38, "embedder_model": "Qwen/Qwen3-Embedding-8B",
                     "embedder_batch_size": 32, "embedder_model_kwargs": {"dtype": "bfloat16"},
                     "embedder_processor_kwargs": {"padding_side": "left"}, "num_hypotheses": 10,
                     "paper_faithful": False, "allow_invalid_captions": True,
                     "selection": {"method": "lasso", "lasso_model": "logistic", "feature_transform": "raw",
                                   "direction": "marginal", "invert_negatives": False, "num_hypotheses": 10,
                                   "rank_by": "weight", "gate": False},
                     "sae_batch_size": 512, "dead_neuron_threshold_steps": 256},
        "ranker": {"method": "NullRanker", "classify_threshold": 0.0},
        "difference_modes": ["single", "null", "multi"],
        "proposer_modes": {"null": {"interpret_limit": "all"}},
    },
    "protosim": {
        "data": {"max_full_dataset_samples": None},
        "context_mode": "centered",
        "captioner": {"model": Q38, "prompt": "CAPTIONING_PROMPT"},
        "proposer": {"describer_max_tokens": 512, "method": "ProtoSimProposer",
                     "checkpoint": "~/protosim-checkpoints/ad_v06_c_dinov3l/checkpoint.pth", "bank_corpus": "ad_v06_c_dinov3l",
                     "num_prototypes": 1024, "cache_activations": True, "readout": "dot", "model": Q38, "min_support": 5,
                     "fdr_q": 0.05, "montage_mode": "crop", "montage_examples": 10, "montage_dir": "$TMPDIR/protosim_montages",
                     "both_grids": False, "crop_layout": "separate", "annotation_max_enrichment": 2.0, "batch_size": 64,
                     "device": "cuda",
                     "selection": {"method": "lasso", "lasso_model": "logistic", "feature_transform": "log1p",
                                   "direction": "marginal", "invert_negatives": False, "num_hypotheses": 10,
                                   "rank_by": "weight", "gate": False}},
        "ranker": {"method": "NullRanker", "classify_threshold": 0.0},
        "difference_modes": ["single", "null", "multi"],
    },
}
for name, want in ROOTS.items():
    got = {k: v for k, v in ARM[name].items() if k not in ("project", "wandb", "evaluator")}
    got["data"] = {"max_full_dataset_samples": got["data"]["max_full_dataset_samples"]}
    check(f"{name}: exactly the pinned settings", got == want)

# ---- every other arm = its parent with exactly these changes --------------------------------------------------------
NO_MODES = {"difference_modes": ABSENT, "proposer_modes": ABSENT, "ranker_modes": ABSENT}   # single mode only
FISHER = {"proposer.selection.method": "fisher_bh", "proposer.selection.rank_by": "p",
          "proposer.selection.lasso_model": ABSENT, "proposer.selection.feature_transform": ABSENT}
FIDELITY = {"proposer.n_candidate_interpretations": 3, "proposer.n_scoring_examples": 200}
VIEW_CC = {"views": {"proposer": {"patch_variant": "pad0-5_c0-0-0", "bbox_coordinates": "rel1000"}}}
VIEW_F = {"views": {"proposer": {"patch_variant": "full_image", "bbox_coordinates": "rel1000"}}}
VIEW_FB = {"views": {"proposer": {"patch_variant": "full_image", "paint_bbox": True}}}
VIEW_RN = {"views": {"ranker": {"patch_variant": "nopad"}}}
VIEW_RCR = {"views": {"ranker": {"patch_variant": "pad0-5_c0-0-0_bbox255-0-0_th5"}}}
CLAUDE = {"proposer.greedy": False, "proposer.max_tokens": ABSENT, "proposer.structured_output": ABSENT,
          "difference_modes": ["single"], "proposer_modes": ABSENT}
SPARSE = "CLIP_FRIENDLY_ZEROSHOT_SPARSE"
DERIVED = {
    # main results
    "two_stage_caption_based": ("two_stage_image_based", {
        "captioner.model": Q38, "proposer.method": "LLMProposer", "proposer.prompt": "CLIP_FRIENDLY_SHORT",
        "proposer.prompt1": ABSENT, "proposer.prompt2": ABSENT, "proposer.prompt3": ABSENT, "proposer.system_prompt": ABSENT,
        "proposer.max_image_edge": ABSENT, "proposer.max_tokens": ABSENT, "proposer.structured_output": ABSENT,
        "proposer.truncated_list_keep_first": ABSENT}),
    "single_stage_caption_based": ("two_stage_caption_based", {
        "proposer.num_rounds": 1, "proposer.num_samples": 100, "proposer.prompt": "CLIP_FRIENDLY_ZEROSHOT",
        "proposer.greedy": True, "proposer.max_tokens": 512, "proposer.structured_output": {"bullets": 5},
        "proposer.presence_penalty": ABSENT,
        "ranker": {"method": "NullRanker", "classify_threshold": 0.0}, "ranker_modes": ABSENT,
        "proposer_modes": {
            "null": {"prompt": "CLIP_FRIENDLY_ZEROSHOT_NULL", "structured_output": {"bullets": 5, "alternative": "NO DIFFERENCE"},
                     "no_difference_answer": "NO DIFFERENCE"},
            "multi": {"prompt": "CLIP_FRIENDLY_ZEROSHOT_MULTI", "structured_output": {"bullets": 25, "min_bullets": 2},
                      "max_tokens": 1536}}}),
    "single_stage_feature_based": ("two_stage_feature_based", {
        "proposer.num_rounds": 1, "proposer.num_samples": 100, "proposer.num_hypotheses": 1, "proposer.greedy": True,
        "proposer.renormalize": "to_group_means",
        "ranker": {"method": "NullRanker", "classify_threshold": 0.0}, "ranker_modes": ABSENT,
        "difference_modes": ["single", "null"], "proposer_modes": {"null": {"null_permutations": 1000}}}),
    "full_set_feature_based": ("single_stage_feature_based", {
        "proposer.method": "VLMQwenFeatureFullSetProposer", "proposer.token_pooling": "none",
        "proposer.num_rounds": ABSENT, "proposer.num_samples": ABSENT, "proposer.sampling_method": ABSENT,
        "data.max_full_dataset_samples": None}),
    "protosim_web": ("protosim", {
        "context_mode": "red_bbox", "proposer.bank_corpus": "web_scraped_dinov3l", "proposer.num_prototypes": 256,
        "proposer.checkpoint": "~/protosim-checkpoints/web_scraped_dinov3l/checkpoint.pth"}),
    "hypothesaes_images": ("hypothesaes_captions", {
        "proposer.input_modality": "images", "proposer.image_embedding_l2_normalize": True, "proposer.describer_max_tokens": 512,
        "proposer.embedding": {"method": "dinov3_hub", "model": "dinov3_vitl16", "revision": None, "pooling": "cls",
                               "dinov3": {"dir": None, "tokens": "dinotxt_head"},
                               "preprocessing": {"resize": "letterbox", "size": 224, "pad_fill": "mean"},
                               "batch_size": 128, "num_workers": 8, "device": "cuda", "dtype": "bfloat16", "vision_only": True,
                               "endpoint": {"hostname": None, "port": 8091, "max_workers": 64, "mm_processor_kwargs": {}}},
        "proposer.embedder_model": "nomic-ai/modernbert-embed-base", "proposer.embedder_batch_size": ABSENT,
        "proposer.embedder_model_kwargs": ABSENT, "proposer.embedder_processor_kwargs": ABSENT,
        "proposer.max_interpretation_tokens": ABSENT, "proposer.annotation_max_tokens": ABSENT}),
    # multiple differences without the diversity re-ranking
    MULTI[0]: ("two_stage_image_based", {"difference_modes": ["multi"], "ranker_modes": ABSENT}),
    MULTI[1]: ("two_stage_caption_based", {"difference_modes": ["multi"], "ranker_modes": ABSENT}),
    # selection ablation
    "selection_ablation/hypothesaes_captions_fisher_test": ("hypothesaes_captions", {**FISHER, "proposer_modes": ABSENT}),
    "selection_ablation/hypothesaes_images_fisher_test": ("hypothesaes_images", {**FISHER, "proposer_modes": ABSENT}),
    "selection_ablation/protosim_fisher_test": ("protosim", FISHER),
    "selection_ablation/protosim_web_fisher_test": ("protosim_web", FISHER),
    "selection_ablation/hypothesaes_captions_lasso_ranked_by_p": ("hypothesaes_captions", {"proposer.selection.rank_by": "p",
                                                                                           "proposer_modes": ABSENT}),
    "selection_ablation/hypothesaes_images_lasso_ranked_by_p": ("hypothesaes_images", {"proposer.selection.rank_by": "p",
                                                                                       "proposer_modes": ABSENT}),
    "selection_ablation/hypothesaes_captions_percentile_bins": ("hypothesaes_captions",
                                                                {"proposer.caption_example_sampling": "percentile_bins"}),
    "selection_ablation/hypothesaes_images_percentile_bins": ("hypothesaes_images",
                                                              {"proposer.image_example_sampling": "percentile_bins"}),
    "selection_ablation/hypothesaes_captions_fidelity_scoring": ("hypothesaes_captions", FIDELITY),
    "selection_ablation/hypothesaes_images_fidelity_scoring": ("hypothesaes_images", FIDELITY),
    # context ablation: the long-prompt two-stage references (cell C) and their ranker views (N, CR)
    "context_ablation/two_stage_image_based_long_prompt": ("two_stage_image_based", {
        **NO_MODES, "proposer.system_prompt": "VLM_SYSTEM_PROMPT", "proposer.prompt3": "VLM_USER_PROMPT_RESPONSE",
        "proposer.presence_penalty": ABSENT}),
    "context_ablation/two_stage_caption_based_long_prompt": ("two_stage_caption_based", {
        **NO_MODES, "proposer.prompt": "CLIP_FRIENDLY", "proposer.presence_penalty": ABSENT}),
    "context_ablation/two_stage_image_based_long_prompt_ranker_tight_crop": ("context_ablation/two_stage_image_based_long_prompt", VIEW_RN),
    "context_ablation/two_stage_image_based_long_prompt_ranker_red_box": ("context_ablation/two_stage_image_based_long_prompt", VIEW_RCR),
    "context_ablation/two_stage_caption_based_long_prompt_ranker_tight_crop": ("context_ablation/two_stage_caption_based_long_prompt", VIEW_RN),
    "context_ablation/two_stage_caption_based_long_prompt_ranker_red_box": ("context_ablation/two_stage_caption_based_long_prompt", VIEW_RCR),
    "context_ablation/two_stage_feature_based_ranker_tight_crop": ("two_stage_feature_based", {**NO_MODES, **VIEW_RN}),
    "context_ablation/two_stage_feature_based_ranker_red_box": ("two_stage_feature_based", {**NO_MODES, **VIEW_RCR}),
    # proprietary models and more captions per set
    "proprietary_models/claude_sonnet_5_5_single_stage_image_based": ("single_stage_image_based", {
        **CLAUDE, "proposer.model": "claude-sonnet-5-5", "proposer.max_image_edge": ABSENT,
        "proposer.truncated_list_keep_first": ABSENT,
        "proposer.claude": {"max_tokens": 1024, "thinking": "off", "effort": None,
                            "image_resize": {"short_side": 200, "long_side": 400}}}),
    "proprietary_models/claude_sonnet_5_5_single_stage_caption_based": ("single_stage_caption_based", {
        **CLAUDE, "proposer.model": "claude-sonnet-5-5",
        "proposer.claude": {"max_tokens": 1024, "thinking": "off", "effort": None, "image_resize": None}}),
    "proprietary_models/claude_haiku_5_5_single_stage_caption_based": (
        "proprietary_models/claude_sonnet_5_5_single_stage_caption_based", {"proposer.model": "claude-haiku-5-5"}),
    "proprietary_models/claude_sonnet_5_5_single_stage_caption_based_800_captions": (
        "proprietary_models/claude_sonnet_5_5_single_stage_caption_based", {"proposer.num_samples": 800, "proposer.prompt": SPARSE}),
}
for n, mml in ((340, 262144), (800, 655360), (1250, 1000000)):
    yarn = "" if mml == QWEN38_CONTEXT else "_yarn"
    DERIVED[f"proprietary_models/single_stage_caption_based_{n}_captions{yarn}"] = ("single_stage_caption_based", {
        "proposer.num_samples": n, "proposer.prompt": SPARSE, "proposer.server_max_model_len": mml,
        "difference_modes": ["single"], "proposer_modes": ABSENT})
for parent in ("single_stage_image_based", "single_stage_caption_based", "hypothesaes_captions"):
    for variant, view in (("box_coordinates", VIEW_CC), ("full_frame_coordinates", VIEW_F), ("full_frame_red_box", VIEW_FB)):
        DERIVED[f"context_ablation/{parent}_{variant}"] = (parent, {"difference_modes": ABSENT, "proposer_modes": ABSENT, **view})

check("every arm is either a pinned root or derived from another arm", sorted(set(ROOTS) | set(DERIVED)) == sorted(EXPECTED)
      and not set(ROOTS) & set(DERIVED))
for name, (parent, changes) in DERIVED.items():
    got, want = flat(ARM[name]), apply(ARM[parent], changes)
    diff = sorted(k for k in set(got) | set(want) if got.get(k, ABSENT) != want.get(k, ABSENT))
    if diff:
        print(f"  {name}: differs from {parent} + changes in {diff}")
    check(f"{name} = {parent} with exactly the listed changes", not diff)

# ---- invariants over every arm ----------------------------------------------------------------------------------------
resolved = {}
# Without the ProtoSim adapter (not part of this release) its arms must be refused, naming the module that is missing.
PROTOSIM_ARMS = [n for n, a in ARM.items() if a["proposer"]["method"] == "ProtoSimProposer"]
for name, a in ARM.items():
    if name in PROTOSIM_ARMS and not PROTOSIM_AVAILABLE:
        continue
    p, r, e = M.resolve_components(a)
    resolved[name] = (p.__name__, r.__name__, e.__name__)
check("every arm's proposer, ranker and evaluator classes resolve in main.py, under their method names",
      len(resolved) == len(ARM) - (0 if PROTOSIM_AVAILABLE else len(PROTOSIM_ARMS))
      and all(resolved[n] == (ARM[n]["proposer"]["method"], ARM[n]["ranker"]["method"], ARM[n]["evaluator"]["method"]) for n in resolved))
if not PROTOSIM_AVAILABLE:
    check(f"without external/ProtoSim the {len(PROTOSIM_ARMS)} ProtoSim arms are refused, naming the missing adapter",
          len(PROTOSIM_ARMS) == 4 and all(raises(lambda a=ARM[n]: M.resolve_components(a), RuntimeError, "proposer.method='ProtoSimProposer' is registered in main.py but its module failed to import")
                                          for n in PROTOSIM_ARMS))
    protosim_skipped("resolving the ProtoSim arms' classes")
PROMPT_KEYS = ("prompt", "prompt1", "prompt2", "prompt3", "system_prompt")


def prompt_names(a):
    blocks = [a["proposer"]] + list((a.get(DM.PROPOSER_MODES_KEY) or {}).values())
    return [b[k] for b in blocks for k in PROMPT_KEYS if k in b] + [a["captioner"]["prompt"]]


missing = sorted({(n, p) for n, a in ARM.items() for p in prompt_names(a) if not hasattr(PR, p)})
check("every prompt name an arm uses exists in components/prompts.py", missing == [])
mode_errors = []
for name, a in ARM.items():
    modes = a.get(DM.ARM_MODES_KEY, ["single"])
    try:
        assert set(modes) <= set(DM.MODES) and modes
        for m in modes:
            DM.proposer_mode_overrides(a, m)
            DM.ranker_mode_overrides(a, m)
    except Exception as ex:  # noqa: BLE001 -- collected below
        mode_errors.append(f"{name}: {ex!r}")
check("every arm declares known modes, and its proposer_modes / ranker_modes blocks are valid for them", mode_errors == [])
check("single-mode-only arms: the ablations of the context, the Claude arms and the long-caption arms",
      sorted(n for n, a in ARM.items() if a.get(DM.ARM_MODES_KEY, ["single"]) == ["single"])
      == sorted([n for n in CONTEXT] + PROPRIETARY))
check("the main-results arms implement all three modes, except the single-stage and full-set feature-based ones (no multi mode)",
      all(ARM[n][DM.ARM_MODES_KEY] == (["single", "null"] if n in ("single_stage_feature_based", "full_set_feature_based") else ["single", "null", "multi"])
          for n in MAIN))

CAPTION_READERS = [n for n, a in ARM.items() if a["proposer"]["method"] == "LLMProposer"
                   or (a["proposer"]["method"] == "HypotheSAEsProposer" and a["proposer"].get("input_modality") != "images")]
check("Qwen3.8-27B is the proposer model of every non-Claude arm, and the annotator where there is one",
      all(a["proposer"]["model"] == Q38 for n, a in ARM.items() if not a["proposer"]["model"].startswith("claude-"))
      and all(a["proposer"].get("annotator_model", Q38) == Q38 for a in ARM.values()))
check("Qwen3.8-27B writes the captions of every caption-reading arm (Claude caption arms included)",
      all(ARM[n]["captioner"]["model"] == Q38 for n in CAPTION_READERS))
check("Qwen3-VL appears only as the unread captioner of image-based arms",
      all(a["proposer"]["method"] == "VLMMultipleImageProposer" for a in ARM.values() if a["captioner"]["model"] == QVL)
      and not any(QVL in str(v) for a in ARM.values() for k, v in flat(a).items() if k != "captioner.model"))
check("the Claude arms: Sonnet 5.5 or Haiku 5.5, single-stage (NullRanker), sampled",
      sorted(n for n, a in ARM.items() if a["proposer"]["model"].startswith("claude-"))
      == sorted(PROPRIETARY[:4])
      and all(ARM[n]["proposer"]["model"] in ("claude-sonnet-5-5", "claude-haiku-5-5") and ARM[n]["ranker"]["method"] == "NullRanker"
              and ARM[n]["proposer"]["greedy"] is False for n in PROPRIETARY[:4]))
check("CLIPRanker always ranks with SigLIP 2 giant over every image (max_num_samples null) by AUROC",
      all(a["ranker"] == ROOTS["two_stage_image_based"]["ranker"] for a in ARM.values() if a["ranker"]["method"] == "CLIPRanker"))
check("every other arm is single-stage: NullRanker with classify_threshold 0",
      all(a["ranker"] == {"method": "NullRanker", "classify_threshold": 0.0} for a in ARM.values() if a["ranker"]["method"] != "CLIPRanker"))
check("the two-stage arms use the diversity re-ranking in multi mode, except the multiple-differences comparison arms",
      all((a.get(DM.RANKER_MODES_KEY) == {"multi": {"multi_redundancy": "text_cosine"}})
          == ("multi" in a.get(DM.ARM_MODES_KEY, ["single"]) and n not in MULTI)
          for n, a in ARM.items() if a["ranker"]["method"] == "CLIPRanker"))
check("a list-asking Qwen proposer with structured output keeps as many hypotheses as it asks for",
      all(a["proposer"]["truncated_list_keep_first"] == a["proposer"]["structured_output"]["bullets"]
          for a in ARM.values() if a["proposer"]["method"] == "VLMMultipleImageProposer" and "structured_output" in a["proposer"]))

# ---- image caps: proposer.max_image_edge = the rule for the arm's request ----------------------------------------------
TEXT = 4096   # prompts and labels; a coordinate view adds about 32 tokens per image


def rule(a):
    p = a["proposer"]
    n = 2 * p["num_samples"]   # VLMMultipleImageProposer sends both sets in one request
    coords = bool(((a.get("views") or {}).get("proposer") or {}).get("bbox_coordinates"))
    return max_image_edge_for(QWEN38_CONTEXT, n, p.get("max_tokens", 2048), TEXT + (32 * n if coords else 0))


capped = {n: a for n, a in ARM.items() if "max_image_edge" in a["proposer"]}
check("every Qwen image-based arm caps its images, and only those",
      sorted(capped) == sorted(n for n, a in ARM.items() if a["proposer"]["method"] == "VLMMultipleImageProposer"
                               and a["proposer"]["model"] == Q38))
check("two-stage (2 x 20 images) 2560 px, single-stage (2 x 100 images) 1120 px", {a["proposer"]["max_image_edge"] for a in capped.values()} == {2560, 1120}
      and all(a["proposer"]["max_image_edge"] == (2560 if a["proposer"]["num_samples"] == 20 else 1120) for a in capped.values()))
for n, a in capped.items():
    check(f"{n}: max_image_edge {a['proposer']['max_image_edge']} is the rule's cap for {2 * a['proposer']['num_samples']} images",
          rule(a) == a["proposer"]["max_image_edge"])
for L, n_img, mt, e in ((QWEN38_CONTEXT, 40, 512, 2560), (QWEN38_CONTEXT, 200, 512, 1120)):
    check(f"rule: {n_img} square images of {e} px plus {mt} completion tokens fit {L:,}, {e + 32} px would not",
          max_image_edge_for(L, n_img, mt) == e and n_img * ((e // 32) ** 2 + 2) + mt + TEXT <= L
          < n_img * (((e + 32) // 32) ** 2 + 2) + mt + TEXT)
check("rule: a coordinate view's extra text leaves the single-stage cap at 1120",
      max_image_edge_for(QWEN38_CONTEXT, 200, 512, TEXT + 32 * 200) == 1120)
check("rule: refuses a request no image fits", raises(lambda: max_image_edge_for(128000, 100000, 512), ValueError))

# ---- views: the context-ablation cells on the C tree ----------------------------------------------------------------
REGISTERS = {   # arm -> (proposer register, ranker register) on the C tree
    "context_ablation/two_stage_image_based_long_prompt_ranker_tight_crop": ("centered", "no_context"),
    "context_ablation/two_stage_image_based_long_prompt_ranker_red_box": ("centered", "centered_red_bbox"),
    "context_ablation/two_stage_caption_based_long_prompt_ranker_tight_crop": ("centered", "no_context"),
    "context_ablation/two_stage_caption_based_long_prompt_ranker_red_box": ("centered", "centered_red_bbox"),
    "context_ablation/two_stage_feature_based_ranker_tight_crop": ("centered", "no_context"),
    "context_ablation/two_stage_feature_based_ranker_red_box": ("centered", "centered_red_bbox"),
}
for parent in ("single_stage_image_based", "single_stage_caption_based", "hypothesaes_captions"):
    REGISTERS[f"context_ablation/{parent}_box_coordinates"] = ("bbox_coords_centered", "centered")
    REGISTERS[f"context_ablation/{parent}_full_frame_coordinates"] = ("bbox_coords_full_image", "centered")
    REGISTERS[f"context_ablation/{parent}_full_frame_red_box"] = ("red_bbox_full_image", "centered")
check("the arms with a views block are exactly the context-ablation view cells",
      sorted(n for n, a in ARM.items() if a.get("views")) == sorted(REGISTERS))
for n, (want_p, want_r) in REGISTERS.items():
    args = copy.deepcopy(ARM[n])
    args["data"] = {"mode": "jsons", "patch_variant": "pad0-5_c0-0-0"}
    M.resolve_stage_views(args)
    sv = args.get("stage_views") or {}
    check(f"{n}: on the C tree the proposer reads {want_p}, the ranker {want_r}",
          (sv.get("proposer", {}).get("context_mode"), sv.get("ranker", {}).get("context_mode")) == (want_p, want_r))
bad = copy.deepcopy(ARM["context_ablation/single_stage_image_based_full_frame_coordinates"])
bad["data"] = {"mode": "csv"}
check("a coordinate view is refused on a csv-mode (web-scraped) config", raises(lambda: M.resolve_stage_views(bad), ValueError, "jsons"))
bad = copy.deepcopy(ARM["single_stage_image_based"])
bad["views"] = VIEW_RN["views"]
bad["data"] = {"mode": "jsons", "patch_variant": "pad0-5_c0-0-0"}
check("a ranker view under NullRanker is refused", raises(lambda: M.resolve_stage_views(bad), ValueError, "NullRanker"))

# ---- server roles per stage -------------------------------------------------------------------------------------------
def roles(n):
    path = os.path.join("configs", "arms", n + ".yaml")
    return tuple(tuple(roles_for(path, st)) for st in ("propose", "rank", "judge"))


want_roles = {}
for n, a in ARM.items():
    pm, claude = a["proposer"]["method"], a["proposer"]["model"].startswith("claude-")
    if claude:
        propose = ("vlm",) if pm == "LLMProposer" else ()   # answers come from the Batches API cache; captions from Qwen3.8
    else:
        propose = ("vlm", "proposer-llm") if pm in ("LLMProposer", "HypotheSAEsProposer", "ProtoSimProposer") else ("vlm",)
    want_roles[n] = (propose, ("clip",) if a["ranker"]["method"] == "CLIPRanker" else (), ("llm",))
check("roles: every arm's propose / rank / judge stage asks for the expected servers",
      all(roles(n) == want_roles[n] for n in ARM))
check("roles: the Claude image-based arm needs no proposer server, the Claude caption arms only the captioner",
      roles(PROPRIETARY[0])[0] == () and all(roles(n)[0] == ("vlm",) for n in PROPRIETARY[1:4]))

# ---- the DINOv3 embedder of hypothesaes_images (constructor only) -----------------------------------------------------
emb = make_embedder(dict(ARM["hypothesaes_images"]["proposer"]["embedding"]))
check("hypothesaes_images: make_embedder -> DINOv3HubEmbedder(dinov3_vitl16, dino.txt head tokens, CLS pooling, letterbox 224)",
      isinstance(emb, DINOv3HubEmbedder) and emb.model_id == "dinov3_vitl16" and emb.tokens == "dinotxt_head"
      and emb.pooling == "cls" and emb.width == 1024 and emb.spec.size == 224 and emb.spec.resize == "letterbox")
check("without embedding.dinov3.dir or $AD_DIFF_DINOV3_DIR the embedder asks for them when it needs its files",
      raises(lambda: emb.cache_id, FileNotFoundError, "AD_DIFF_DINOV3_DIR"))

print(f"OK  {len(PASSED)} checks passed")
