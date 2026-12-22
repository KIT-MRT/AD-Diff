# file modified from original Apache-2.0 licensed code from https://github.com/Understanding-Visual-Datasets/VisDiff
# see LICENSE and NOTICE files in the root directory for details

import hashlib
import logging
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union
from abc import ABC, abstractmethod

import pandas as pd
import wandb
import numpy as np
from numpy import random
from PIL import Image

from serve.utils_general import get_context_prompt, save_data_diff_image
from serve.utils_llm import get_llm_output
from serve.utils_vlm import get_vlm_output, _downscaled_size, presence_penalty_override
from serve.utils_claude import is_claude_model, claude_options, get_claude_output
from components.prompts import INVERSION_PROMPT, REGISTER_NORMALIZATION_PROMPT, IMAGE_BBOX_LABEL, CAPTION_BBOX_LABEL
from components import patch_views as PV
from components import null_statistics as NS   # the feature proposers' null-mode test


def item_bbox_text(item: Dict, fmt: str, max_image_edge: int | None = None) -> str:
    """The bounding box a coordinate view (components/patch_views.py, main.py) attached to a dataset item, written in
    `fmt`. Raises if the item carries none -- a coordinate prompt without its box would describe a random object."""
    if PV.ITEM_BBOX not in item or PV.ITEM_IMAGE_SIZE not in item:
        raise ValueError(f"coordinate context mode, but item {item.get('path')} carries no bounding box -- the "
                         f"proposer's view must set views.proposer.bbox_coordinates (main.py attaches the boxes)")
    size = item[PV.ITEM_IMAGE_SIZE]
    sent = None
    if fmt == "pixels" and max_image_edge is not None:
        sent = _downscaled_size(tuple(size), max_image_edge) or tuple(size)   # what get_image_base64 will send
    return PV.format_bbox(item[PV.ITEM_BBOX], size, fmt, sent)

try:   # availability probe for the feature-based proposers (components/qwen_features.py)
    import torch
    import torchvision.transforms as T
    from torchvision.transforms.functional import InterpolationMode
except ImportError:
    print(
        "Warning: torch or torchvision not found. The feature-based proposers (VLMQwenFeatureEmbedsProposer, "
        "VLMQwenFeatureFullSetProposer) will not work without these dependencies."
    )
    torch_available = False
else:
    torch_available = True

try:
    from transformers import AutoProcessor, AutoModelForImageTextToText  # availability probe, as above
except ImportError:
    print(
        "Warning: transformers not found. The feature-based proposers (VLMQwenFeatureEmbedsProposer, "
        "VLMQwenFeatureFullSetProposer) will not work without this dependency."
    )
    transformers_available = False
else:
    transformers_available = True

class Proposer(ABC):
    """
    Proposer is responsible for proposing hypotheses about the differences between two datasets.
    Inherit from this abstract base class if you want to implement a proposer that does not follow the two-stage approach (propose hypotheses on subsample, then rank on full dataset). If you want to implement a two-stage proposer, inherit from SamplingProposer instead.
    """

    def __init__(self, args: Dict, rng: random.Generator):
        self.args = args
        self.rng = rng


    @abstractmethod
    def propose(
        self, dataset1: List[Dict], dataset2: List[Dict]
    ) -> Tuple[List[str], List[Dict], List[Dict]]:
        """
        Proposer is responsible for proposing hypotheses about the differences between two datasets.
        The visualize method can be used to return any images to be logged in wandb.

        Override this method to implement your proposal logic (if you don't want to use a two-stage approach, otherwise inherit from SamplingProposer). You can use the get_vlm_output and get_llm_output functions from serve/utils_vlm.py and serve/utils_llm.py to get outputs from VLMs and LLMs respectively.

        Args:
            dataset1: List of samples from dataset 1, where each sample is a dictionary with at least a "path" key pointing to an image file.
            dataset2: List of samples from dataset 2, where each sample is a dictionary with at least a "path" key pointing to an image file.

        Returns:
            hypotheses: A list of strings, where each string is a hypothesis about the differences between the two datasets.
            logs: A list of dictionaries, where each dictionary contains any relevant logs for the corresponding hypothesis. This can include prompts, model outputs, or any other information you want to log to wandb.
            images: A list of dictionaries, where each dictionary contains a key "images_group_1" mapping to a list of wandb.Image objects for dataset 1, and a key "images_group_2" mapping to a list of wandb.Image objects for dataset 2. This can be used to log images to wandb for visualization.
        """
        raise NotImplementedError

    def visualize(
        self, sampled_dataset1: List[Dict], sampled_dataset2: List[Dict]
    ) -> Dict:
        """
        Given two sampled datasets, return a dictionary of images to log to wandb.
        The returned dictionary should have the format:
        {
            "images_group_1": [wandb.Image, wandb.Image, ...],
            "images_group_2": [wandb.Image, wandb.Image, ...],
        }
        where the lists of wandb.Image objects correspond to the images in the sampled datasets.

        Args:
            sampled_dataset1: List of samples from dataset 1, where each sample is a dictionary with at least a "path" key pointing to an image file.
            sampled_dataset2: List of samples from dataset 2, where each sample is a dictionary with at least a "path" key pointing to an image file.

        Returns:
            A dictionary with keys "images_group_1" and "images_group_2", where the values are lists of wandb.Image objects corresponding to the images in the sampled datasets.
        """

        # file_type="jpg": wandb.Image defaults to PNG, close to the worst case for photographic content
        # (about 6.6x larger than JPEG q85 at 224x224, with no visible difference). An encoding change only:
        # same images, same count, same 224x224. Media volume is what fills a wandb storage quota.
        _JPEG = dict(file_type="jpg")
        images1 = [
            wandb.Image(
                Image.open(item["path"]).convert("RGB").resize((224, 224)),
                caption=item.get("caption", ""), **_JPEG,
            )
            for item in sampled_dataset1
        ]
        images2 = [
            wandb.Image(
                Image.open(item["path"]).convert("RGB").resize((224, 224)),
                caption=item.get("caption", ""), **_JPEG,
            )
            for item in sampled_dataset2
        ]
        images = {"images_group_1": images1, "images_group_2": images2}
        return images

PROPOSER_MAX_WORKERS_KEY = "max_workers"   # rounds in flight per config; default num_rounds, 1 = sequential
def _caption_max_workers() -> int:
    """AD_DIFF_CAPTION_MAX_WORKERS overrides the 64 for a whole process tree (the driver and its workers read the same
    environment). Concurrency only: the caption requests, their keys and their order in the dataset are unchanged."""
    raw = os.environ.get("AD_DIFF_CAPTION_MAX_WORKERS")
    if raw is None or raw == "":
        return 64
    try:
        n = int(raw)
    except ValueError:
        raise ValueError(f"AD_DIFF_CAPTION_MAX_WORKERS={raw!r} is not an integer") from None
    if n < 1:
        raise ValueError(f"AD_DIFF_CAPTION_MAX_WORKERS={raw!r} must be >= 1")
    return n


CAPTION_MAX_WORKERS = _caption_max_workers()   # caption requests in flight per caption_dataset() call (one thread per image)
CAPTION_MAX_TOKENS = 8192  # completion budget of every caption of a model without an entry below. The VLM cache key is the
                           # request payload, so two max_tokens values are two caption populations that never share a hit:
                           # one budget per model, no per-arm budgets (see caption_plan()).
# Per-model caption budgets, keyed by a model-name substring. Qwen3.8 can run away under a loose budget; 1024 tokens keeps
# every observed caption (a caption cut at the budget is DROPPED, see caption_request()) and bounds a runaway.
CAPTION_MAX_TOKENS_BY_MODEL = {"qwen3.8": 1024}


def caption_max_tokens_for(model: str) -> int:
    """The one caption budget of `model`: its CAPTION_MAX_TOKENS_BY_MODEL entry, else CAPTION_MAX_TOKENS."""
    m = str(model).lower()
    for needle, budget in CAPTION_MAX_TOKENS_BY_MODEL.items():
        if needle in m:
            return budget
    return CAPTION_MAX_TOKENS


# Completion budgets of the two other LLM steps of the caption-based proposers, per model like the caption budget: the
# caption proposer's hypothesis list (a 10-item list is well under 200 tokens; 512 bounds a runaway) and the two rewrites
# (invert_hypothesis_direction, normalize_hypothesis_register: one short phrase). None = the LLM path's own default (no
# max_tokens in the request). An explicit `proposer.max_tokens` wins for the list, as it does for the image proposer.
LIST_MAX_TOKENS_BY_MODEL = {"qwen3.8": 512}
REWRITE_MAX_TOKENS_BY_MODEL = {"qwen3.8": 256}


def _budget_for(model: str, table: dict):
    m = str(model).lower()
    for needle, budget in table.items():
        if needle in m:
            return budget
    return None


def list_max_tokens_for(model: str):
    """The caption proposer's list budget for `model`; None = the LLM path's default."""
    return _budget_for(model, LIST_MAX_TOKENS_BY_MODEL)


def rewrite_max_tokens_for(model: str):
    """The budget of the two hypothesis rewrites for `model`; None = the LLM path's default."""
    return _budget_for(model, REWRITE_MAX_TOKENS_BY_MODEL)


def _llm_budget_kwargs(budget):
    """{} without a budget (no max_tokens in the request), else {"max_tokens": budget}."""
    return {} if budget is None else {"max_tokens": int(budget)}


def claude_setup(args: Dict, refused: Sequence[str]) -> Optional[Dict]:
    """The validated `proposer.claude` block when the arm names a Claude model (serve/utils_claude.py),
    else None (and then the block must be absent). The Claude path cannot honour a server-side grammar, an image cap of the vLLM
    path, a presence penalty, greedy decoding (Sonnet 5.5 rejects non-default sampling parameters), coordinate or painted views,
    so an arm that sets one of `refused` is refused here rather than silently run without it; `greedy` must be stated false."""
    if not is_claude_model(args.get("model")):
        if "claude" in args:
            raise ValueError(f"proposer.claude is set but proposer.model {args.get('model')!r} is not a Claude model")
        return None
    opts = claude_options(args.get("claude"))
    bad = sorted(k for k in refused if args.get(k) not in (None, False))
    if bad:
        raise ValueError(f"a Claude proposer cannot honour proposer keys {bad}; remove them")
    if args.get("greedy", True) is not False:
        raise ValueError("a Claude proposer samples (Sonnet 5.5 rejects non-default temperature): set proposer.greedy: false")
    if args.get("thinking"):
        raise ValueError("a Claude proposer's thinking is proposer.claude.thinking, not proposer.thinking")
    return opts


_CLAUDE_REFUSED = ("structured_output", "max_image_edge", "presence_penalty", "max_tokens", "bbox_coordinates", "paint_bbox",
                   "allow_truncated")


def presence_penalty_kwargs(args: Dict) -> Dict:
    """The hypothesis call's `presence_penalty` from the arm's proposer block -- {} without the key (no presence_penalty in the
    request), else {"presence_penalty": p}, which replaces the model entry's penalty (Qwen3.8 1.5)
    on THIS call only. Read by VLMMultipleImageProposer and LLMProposer for their hypothesis list; the captioner (caption_dataset,
    caption_request) never sees it, so the captions keep their own sampling. main.check_presence_penalty refuses it elsewhere."""
    pp = presence_penalty_override(args.get("presence_penalty"))
    return {} if pp is None else {"presence_penalty": pp}


class SamplingProposer(Proposer):
    """
    SamplingProposer is a Proposer that follows a two-stage approach: first it samples a subset of the datasets, then it proposes hypotheses based on the sampled subsets. The proposed hypotheses can then be ranked on the full datasets by a Ranker.
    """
    # The rounds' get_hypotheses calls run concurrently, so one process keeps num_rounds proposer requests in
    # flight at the VLM instead of one. Set False in a subclass whose get_hypotheses runs a LOCAL model: a torch
    # model is not safe to call from several threads at once.
    concurrent_rounds = True

    def __init__(self, args: Dict, rng: random.Generator):
        self.args = args
        self.vlm_hostname = args.get("vlm_hostname", "localhost")
        self.rng = rng
        print(f"Initialized proposer with VLM hostname: {self.vlm_hostname}")

    def round_workers(self) -> int:
        """Rounds in flight per config: `proposer.max_workers`, default num_rounds (all rounds at once), 1 = a
        sequential loop. Refused above 1 on a proposer that runs a local model."""
        rounds = max(1, int(self.args["num_rounds"]))
        n = self.args.get(PROPOSER_MAX_WORKERS_KEY)
        if n is None:
            return rounds if self.concurrent_rounds else 1
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError(f"proposer.{PROPOSER_MAX_WORKERS_KEY} must be a positive int, got {n!r}")
        if n > 1 and not self.concurrent_rounds:
            raise ValueError(f"proposer.{PROPOSER_MAX_WORKERS_KEY}={n}: {type(self).__name__} runs a local model in "
                             f"get_hypotheses and cannot run its rounds concurrently; set 1 or leave it unset")
        return min(n, rounds)

    def propose(
        self, dataset1: List[Dict], dataset2: List[Dict]
    ) -> Tuple[List[str], List[Dict], List[Dict]]:
        """
        Given two datasets, return a list of hypotheses
        """
        # (1) every round's sample is drawn first, in round order, from this config's generator -- the same draws
        # in the same order as a sequential loop, because get_hypotheses consumes no RNG, so the sampled images,
        # the request payloads and the cache keys do not depend on the concurrency; (2) the rounds' get_hypotheses
        # calls run concurrently on a thread pool (the serving layer is thread-safe); (3) the results are consumed
        # in round order, so hypotheses, logs and images are exactly a sequential run's.
        samples = []
        for i in range(self.args["num_rounds"]):
            sample_size = min(self.args["num_samples"], len(dataset1), len(dataset2))
            if sample_size < self.args["num_samples"]:
                print(
                    f"Warning: sample size {sample_size} is less than requested {self.args['num_samples']} for datasets with first member {dataset1[0]} and {dataset2[0]}"
                )
            sampled_dataset1 = self.sample(dataset1, sample_size)
            sampled_dataset2 = self.sample(dataset2, sample_size)
            samples.append((sampled_dataset1, sampled_dataset2))
        workers = self.round_workers()
        if workers <= 1 or len(samples) <= 1:
            results = [self.get_hypotheses(s1, s2) for s1, s2 in samples]
        else:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="propose") as ex:
                futures = [ex.submit(self.get_hypotheses, s1, s2) for s1, s2 in samples]
                try:
                    results = [f.result() for f in futures]     # round order; the first failure propagates
                except BaseException:
                    for f in futures:
                        f.cancel()
                    raise
        all_hypotheses = []
        all_logs = []
        all_images = []
        for (sampled_dataset1, sampled_dataset2), (hypotheses, logs) in zip(samples, results):
            images = self.visualize(sampled_dataset1, sampled_dataset2)
            all_hypotheses += hypotheses
            all_logs.append(logs)
            all_images.append(images)
        return all_hypotheses, all_logs, all_images

    @abstractmethod
    def get_hypotheses(
        self, sampled_dataset1: List[Dict], sampled_dataset2: List[Dict]
    ) -> Tuple[List[str], Dict]:
        """
        Given two sampled datasets, return a list of hypotheses about the differences between the two datasets, and any relevant logs.
        The logs can include any information you want to log to wandb, such as prompts, model outputs, or any other relevant information.

        Override this method to implement your hypothesis generation logic. You can use the get_vlm_output and get_llm_output functions from serve/utils_vlm.py and serve/utils_llm.py to get outputs from VLMs and LLMs respectively.

        Args:
            sampled_dataset1: List of samples from dataset 1, where each sample is a dictionary with at least a "path" key pointing to an image file.
            sampled_dataset2: List of samples from dataset 2, where each sample is a dictionary with at least a "path" key pointing to an image file.

        Returns:
            hypotheses: A list of strings, where each string is a hypothesis about the differences between the two datasets.
            logs: A dictionary containing any relevant logs for the generated hypotheses. This can include prompts, model outputs, or any other information you want to log to wandb.
        """
        raise NotImplementedError

    def sample(self, dataset: List[Dict], n: int) -> List[Dict]:
        indices = self.rng.choice(len(dataset), n, replace=False)
        return [dataset[i] for i in indices]


def caption_plan(captioner_args: Dict, context_mode: str, is_benchmark_patch: bool = True, bbox_coordinates: str | None = None,
                 paint_bbox: bool = False) -> Dict:
    """The one request shape every caption under these settings has -- {"prompt", "model", "caption_max_tokens", "per_item_bbox",
    "bbox_coordinates"} -- resolved and validated once per caption_dataset() call. Also the entry point of
    tools/precompute_captions.py, which fills the caption cache ahead of the sweeps with exactly these requests
    (caption_request -> serve.utils_vlm.vlm_request_key). Raises on a per-arm budget and on a {bbox} placeholder."""
    prompt = get_context_prompt(captioner_args["prompt"], context_mode, is_benchmark_patch, bbox_coordinates=bbox_coordinates)
    # Coordinate registers (patch-variant views): the image's box goes in a text right BEFORE the image
    # (prompts.CAPTION_BBOX_LABEL) and the shared caption prompt AFTER it -- the shape of the many-image requests
    # (IMAGE_BBOX_LABEL before each image, the question after). With the box inside the prompt, Qwen3.8 grounded the
    # object far less reliably, so a caption prompt never carries the box. Every other register sends the one shared
    # prompt as the only text.
    per_item_bbox = context_mode in PV.COORDINATE_CONTEXT_MODES
    if "{bbox}" in prompt:
        raise ValueError(f"captioning prompt {captioner_args['prompt']} [{context_mode}] carries a {{bbox}} placeholder; "
                         f"the box is sent as a text before the image (prompts.CAPTION_BBOX_LABEL), never inside the prompt")
    model = captioner_args["model"]
    # max_tokens: ONE value per captioning model (caption_max_tokens_for). The cache key is the request payload, so a
    # per-arm budget would split the captions into populations that never share a hit, and a caption between two
    # budgets would be dropped in one arm and kept in another. An unset key means the model's budget; a different
    # explicit value is refused rather than honoured.
    caption_max_tokens = captioner_args.get("max_tokens")
    model_budget = caption_max_tokens_for(captioner_args["model"])   # per model (8192 by default, 1024 for Qwen3.8)
    if caption_max_tokens is None:
        caption_max_tokens = model_budget
    elif isinstance(caption_max_tokens, bool) or int(caption_max_tokens) != model_budget:
        raise ValueError(f"captioner.max_tokens={caption_max_tokens!r}: every caption-based arm captions with {captioner_args['model']} "
                         f"at max_tokens={model_budget} (components.proposer.caption_max_tokens_for) so that all arms share "
                         f"one caption population per model and see byte-identical captions; remove the key or set {model_budget}")
    # The painted full frame (register red_bbox_full_image, views.proposer.paint_bbox): the client paints the object's box
    # into each image before captioning it, exactly as VLMMultipleImageProposer.image_paints does (the paper's colour and
    # thickness), keyed in the request. The key "per_item_paint" appears only for that register.
    per_item_paint = context_mode in PV.PAINT_CONTEXT_MODES
    if per_item_paint != bool(paint_bbox):
        raise ValueError(f"caption register {context_mode!r} with paint_bbox={paint_bbox!r}: the painted register needs the painted "
                         f"view (views.proposer.paint_bbox) and only it may paint")
    plan = {"prompt": prompt, "model": model, "caption_max_tokens": caption_max_tokens, "per_item_bbox": per_item_bbox,
            "bbox_coordinates": bbox_coordinates}
    if per_item_paint:
        plan["per_item_paint"] = True
    return plan


def item_paint_spec(item: Dict) -> Dict:
    """The paint spec of one item -- its box in the image's native pixels, the paper's red, thickness 5."""
    if PV.ITEM_BBOX not in item:
        raise ValueError(f"paint_bbox, but item {item.get('path')} carries no bounding box -- main.py attaches the boxes for a "
                         f"painted view (views.proposer.paint_bbox)")
    return {"bbox": [int(v) for v in item[PV.ITEM_BBOX]], "color": list(PV.PAINT_BBOX_COLOR), "thickness": PV.PAINT_BBOX_THICKNESS}


def caption_request(item: Dict, plan: Dict) -> Dict:
    """get_vlm_output's arguments for ONE caption of `item` under `plan` (caption_plan): the request every caption-based arm sends
    for this image, hence its cache key (serve.utils_vlm.vlm_request_key(**caption_request(item, plan))). caption_dataset sends
    exactly this; tools/precompute_captions.py asks for its key and sends it ahead of the sweeps."""
    # greedy: one caption per image and no best-of-N selection downstream, so sampling would add decoding noise, not
    # diversity -- and every caption-based proposer must caption identically, cold cache included, so that a
    # captioning difference cannot confound the comparison between methods.
    # on_truncation="drop": a runaway caption is discarded, not kept as partial text. Without any tolerance one
    # degenerate patch aborts a whole sweep, and keeping the partial text hands very long captions to the caption
    # embedders (a batch pads to its longest text). Every caption consumer treats "" as a missing caption. Hardcoded,
    # not an arm setting: a per-arm truncation policy would hand two arms different text for the same image.
    # Coordinate registers: [label, image, instruction] -- `prompt` (the text before the image) is the box label and the
    # caption instruction follows the image as `prompt3`. Every other register: the shared prompt as the only text.
    prompt, model, caption_max_tokens = plan["prompt"], plan["model"], plan["caption_max_tokens"]
    lead, after = prompt, {}
    if plan["per_item_bbox"]:
        lead, after = CAPTION_BBOX_LABEL.format(bbox=item_bbox_text(item, plan["bbox_coordinates"])), {"prompt3": prompt}
    if plan.get("per_item_paint"):
        after["image_paints"] = [item_paint_spec(item)]   # the one image of the request, painted (keyed as #paint=...)
    return dict(images=item["path"], prompt=lead, model=model, greedy=True, max_tokens=caption_max_tokens, on_truncation="drop", **after)


def caption_requests(dataset: List[Dict], captioner_args: Dict, context_mode: str, is_benchmark_patch: bool = True,
                     bbox_coordinates: str | None = None, paint_bbox: bool = False) -> List[Dict]:
    """caption_request for every item of `dataset`, in order: what caption_dataset(dataset, ...) would send."""
    plan = caption_plan(captioner_args, context_mode, is_benchmark_patch, bbox_coordinates, paint_bbox)
    return [caption_request(item, plan) for item in dataset]


def caption_dataset(dataset: List[Dict], captioner_args: Dict, context_mode: str, vlm_hostname: str, is_benchmark_patch: bool = True,
                    bbox_coordinates: str | None = None, paint_bbox: bool = False) -> List[Dict]:
    """
    Caption every item in dataset in place (sets item["caption"]), via the same VLM call
    (prompt/model/context_mode) LLMProposer.captioning() below uses. Shared as a standalone
    function so that any other proposer needing image->text captions (e.g. a baseline whose own
    algorithm operates on text) captions identically -- otherwise a difference in prompt/model
    between proposers would confound the benchmark comparison with a captioning difference rather
    than a hypothesis-generation-algorithm difference, and would fragment get_vlm_output's
    cache into populations that no longer share hits.

    Runs concurrently (threaded, I/O-bound HTTP calls to the vLLM server): serial captioning is
    tolerable at benchmark-pair scale but dominates everything else under heavy dilution (union
    sizes up to ~100k images at concentration=0.001).

    is_benchmark_patch selects between CAPTIONING_PROMPT's "<context_mode>_patch" (default, for the
    benchmark's own object-centered crops) and its "full_image" entry (for anything else, e.g. the
    web-scraped split) -- see get_context_prompt(). Defaults to True (the patch prompts).
    """
    plan = caption_plan(captioner_args, context_mode, is_benchmark_patch, bbox_coordinates, paint_bbox)

    def _caption_one(item: Dict) -> str:
        req = caption_request(item, plan)      # ONE request builder for every caption (its key: vlm_request_key(**req))
        return get_vlm_output(req.pop("images"), req.pop("prompt"), req.pop("model"), vlm_hostname, **req)

    with ThreadPoolExecutor(max_workers=CAPTION_MAX_WORKERS) as executor:
        captions = list(executor.map(_caption_one, dataset))
    for item, caption in zip(dataset, captions):
        item["caption"] = caption
    return dataset

def invert_hypothesis_direction(hypotheses: List[str], model: str, llm_hostname: str,
                                max_tokens: int | None = None) -> Tuple[List[str], List[Dict]]:
    """Rewrite B-facing hypotheses into A-facing form ("children" -> "adults"; fallback
    "fewer bicycles"), for proposers that select candidates sign-agnostically and mark the
    B-facing ones for inversion (components.selection with invert_negatives=true).

    The prompt prefers a complementary-positive phrasing (an actual opposite category) and only
    falls back to explicit reduced-presence phrasing ("fewer X" / "no X") when no complement
    exists -- because SigLIP-style text encoders cannot represent negation, so a "fewer X"
    hypothesis embeds close to "X" and would be scored *inverted* by CLIPRanker (see the warning
    at invert_negatives in configs/base.yaml; under NullRanker the caller should ship inverted
    hypotheses with negated native scores, which is exact and needs no text-side care).

    This is deliberately a separate step from normalize_hypothesis_register(): inversion
    *intentionally* changes content words, which the register guard exists to forbid. Runs
    greedily; a refused/degenerate rewrite falls back to the deterministic "fewer {hypothesis}"
    form rather than shipping a still-B-facing string. Returns (rewritten, audit_log) with one
    {"original", "inverted", "used_fallback"} entry per hypothesis.
    """
    inverted = []
    audit_log = []
    for hypothesis in hypotheses:
        prompt = INVERSION_PROMPT.format(hypothesis=hypothesis)
        output, _ = get_llm_output(prompt, model, vllm_hostname=llm_hostname, greedy=True,
                                   **_llm_budget_kwargs(rewrite_max_tokens_for(model) if max_tokens is None else max_tokens))
        rewritten = (output or "").strip().strip('"')
        used_fallback = (
            not rewritten
            or "\n" in rewritten
            or len(rewritten) > 3 * max(len(hypothesis), 1)
            # An unchanged string is a failed inversion: shipping it would present a B-facing
            # hypothesis as A-facing, which is worse than the clumsy-but-correct fallback.
            or rewritten.strip().lower() == hypothesis.strip().lower()
        )
        if used_fallback:
            rewritten = f"fewer {hypothesis}"
        inverted.append(rewritten)
        audit_log.append({"original": hypothesis, "inverted": rewritten, "used_fallback": used_fallback})
    return inverted, audit_log


def normalize_hypothesis_register(hypotheses: List[str], model: str, llm_hostname: str,
                                  max_tokens: int | None = None) -> Tuple[List[str], List[Dict]]:
    """
    Rewrite each hypothesis into AD-Diff's own caption register (bare noun-phrase captions, not
    propositional "mentions X" / "presence of X" phrasing -- see CLIP_FRIENDLY / VLM_SYSTEM_PROMPT's
    INCORRECT->CORRECTED examples in components/prompts.py) via a single, content-preserving LLM
    rewrite per hypothesis.

    This exists because CLIPRanker scores hypotheses by SigLIP2 text-image cosine similarity, and
    AD-Diff's own proposers have been prompt-engineered against that scoring the whole life of the
    project (hence the format-correction examples baked into their prompts); a method whose native
    output register differs (e.g. HypotheSAEs' feature interpretations) would otherwise be penalized
    by CLIPRanker for phrasing rather than for content. Only ever call this on a method's *finished*
    hypotheses -- never feed the rewritten text back into the method's own internal
    optimization/validation loop, since that loop may itself depend on the original phrasing.

    Returns (rewritten_hypotheses, audit_log), where audit_log has one {"original", "rewritten"}
    entry per hypothesis so a rewrite that added/dropped content (rather than just reworded it) can
    be spot-checked.
    """
    rewritten = []
    audit_log = []
    for hypothesis in hypotheses:
        prompt = REGISTER_NORMALIZATION_PROMPT.format(hypothesis=hypothesis)
        # greedy=True: this is a normalization step, not a generation step -- it should not inject
        # its own sampling noise on top of the method's own variance, since it's the last thing to
        # touch the string before ranking and judging.
        output, _ = get_llm_output(prompt, model, vllm_hostname=llm_hostname, greedy=True,
                                   **_llm_budget_kwargs(rewrite_max_tokens_for(model) if max_tokens is None else max_tokens))
        rewritten_hypothesis = output.strip().strip('"')
        # LLM output is an untrusted boundary here: fall back to the original hypothesis rather
        # than risk a refusal, an added preamble, or a multi-line response silently becoming the
        # hypothesis and corrupting a benchmark number.
        if (
            not rewritten_hypothesis
            or "\n" in rewritten_hypothesis
            or len(rewritten_hypothesis) > 3 * max(len(hypothesis), 1)
            or _content_words_changed(hypothesis, rewritten_hypothesis)
        ):
            rewritten_hypothesis = hypothesis
        rewritten.append(rewritten_hypothesis)
        audit_log.append({"original": hypothesis, "rewritten": rewritten_hypothesis})
    return rewritten, audit_log


# Words the rewrite is explicitly instructed to strip (see REGISTER_NORMALIZATION_PROMPT's own
# INCORRECT->CORRECTED examples: "mentions X" -> "X", "presence of X" -> "X", "the feature relates
# to X" -> "X") -- i.e. propositional scaffolding *about* the statement, never a content word.
# Deliberately narrow: a greedy rewrite can drop a real qualifier ("truck with visible cargo" -> "truck
# with cargo") or quantifier ("group of pedestrians" -> "pedestrians") even when told not to -- neither
# "visible" nor "group" belongs on this list, so dropping either triggers the fallback instead of
# silently changing meaning.
_REGISTER_NORMALIZATION_STRIP_WORDS = frozenset({
    "a", "an", "the", "this", "that", "these", "those", "of", "to",
    "presence", "mentions", "mention", "mentioning",
    "relates", "relate", "related",
    "feature", "features", "involving", "involves",
    "images", "image", "photo", "photos", "photograph", "photographs", "picture", "pictures",
    # Caption-describing-itself verbs: the same propositional scaffolding as "mentions"/"relates" above.
    "describes", "describe", "describing",
    "depicts", "depict", "depicting",
    "shows", "show", "showing",
    "contains", "contain", "containing",
    "includes", "include", "including",
    # Predicate-style scaffolding verbs ("notes presence of ...", "uses precise spatial relationships ...").
    "notes", "note", "noting",
    "references", "reference", "referencing",
    "uses", "use", "using",
    "provides", "provide", "providing",
})


def _content_words(text: str) -> set:
    return {w for w in re.findall(r"[a-z0-9']+", text.lower()) if w not in _REGISTER_NORMALIZATION_STRIP_WORDS}


def _content_words_changed(original: str, rewritten: str) -> bool:
    # Checked in both directions: a *dropped* content word makes a hypothesis vaguer (partial-credit
    # judge penalty, biasing scores down); an *added* one can fabricate specificity the method never
    # proposed (biasing scores up on content this pipeline invented, not the baseline) -- the more
    # dangerous direction for a harness whose whole purpose is comparing baselines against each
    # other. Exact-string set comparison means a bare inflection change (e.g. "pedestrians" vs
    # "pedestrian") registers as both a drop and an addition and falls back unnecessarily; that's the
    # safe failure (keeps the original), not worth adding stemming to avoid.
    return _content_words(original) != _content_words(rewritten)


_SERVER_CHECKED = set()   # (hostname spec, model, max_model_len) verified in this process


def server_max_model_len(args: Dict) -> Optional[int]:
    """An arm's proposer.server_max_model_len -- the context its PROPOSER server must report (the Qwen3.8 max-caption arms:
    655,360 / 1,000,000 under YaRN, 262,144 native) -- validated, or None when the arm names none."""
    want = args.get("server_max_model_len")
    if want is not None and (isinstance(want, bool) or not isinstance(want, int) or want <= 0):
        raise ValueError(f"proposer.server_max_model_len must be a positive integer, got {want!r}")
    return want


def check_proposer_server(args: Dict, hostname: str) -> None:
    """Refuse a proposer server whose /v1/models max_model_len differs from proposer.server_max_model_len, on EVERY replica of
    the hostname spec -- an 800-per-set arm sent to the 1M YaRN server (another factor) or to the native one, or the native arm sent
    to a YaRN server, would otherwise run on another model setting without a trace (the YaRN factor itself is not reported by the
    server; each arm's max_model_len names one). A server that does not answer /v1/models is refused too (cannot be checked)."""
    want = server_max_model_len(args)
    if want is None or (hostname, args["model"], want) in _SERVER_CHECKED:
        return
    from serve.endpoints import parse_endpoints
    from serve.global_vars import VLLM_PORT
    from serve.utils_general import get_model_info
    for host, port in parse_endpoints(hostname, VLLM_PORT):
        got = get_model_info(host, port, args["model"]).get("max_model_len")
        if got != want:
            raise ValueError(f"proposer.server_max_model_len is {want}, but the proposer server {host}:{port} serves {args['model']} "
                             f"with max_model_len {got!r}: this arm needs its own proposer server (--proposer-llm-endpoints)")
    _SERVER_CHECKED.add((hostname, args["model"], want))


class LLMProposer(SamplingProposer):
    def __init__(self, args: Dict, rng: random.Generator):
        super().__init__(args, rng=rng)
        self.prompt = get_context_prompt(args["prompt"], self.args["context_mode"],
                                         self.args.get("context_mode_is_benchmark_patch", True))
        self.llm_hostname = args.get("proposer_llm_hostname", "localhost")
        self.no_difference = null_mode_sentinel(self.args)   # null mode only
        presence_penalty_kwargs(self.args)   # a bad proposer.presence_penalty fails here, before any call
        self.claude = claude_setup(self.args, _CLAUDE_REFUSED)   # None unless the model is a Claude model
        if server_max_model_len(self.args) is not None and self.claude is not None:   # a vLLM server's setting
            raise ValueError("proposer.server_max_model_len names a vLLM proposer server; a Claude proposer has none")
        print(f"Initialized proposer with LLM hostname: {self.llm_hostname}")

    def captioning(self, dataset: List[Dict]):
        caption_dataset(dataset, self.args["captioner"], self.args["context_mode"], self.vlm_hostname, self.args.get("context_mode_is_benchmark_patch", True),
                        bbox_coordinates=self.args.get("bbox_coordinates"), paint_bbox=bool(self.args.get("paint_bbox", False)))

    def get_hypotheses(
        self, sampled_dataset1: List[Dict], sampled_dataset2: List[Dict]
    ) -> Tuple[List[str], Dict]:
        if self.claude is None:
            check_proposer_server(self.args, self.llm_hostname)   # before any caption is read
        self.captioning(sampled_dataset1)
        self.captioning(sampled_dataset2)
        captions1 = [
            f"Group A: {item['caption']}".replace("\n", " ").strip()
            for item in sampled_dataset1
        ]
        captions2 = [
            f"Group B: {item['caption']}".replace("\n", " ").strip()
            for item in sampled_dataset2
        ]
        caption_concat = "\n".join(captions1 + captions2)
        prompt = self.prompt.format(text=caption_concat)
        if self.claude is not None:
            # the same prompt as the one text block of one user turn (LLMProposer sends no system prompt)
            output = get_claude_output(self.args["model"], None, [("text", prompt)], self.claude,
                                       meta={"proposer": "LLMProposer", "n_captions": [len(captions1), len(captions2)]})
            hypotheses = [line.replace("* ", "") for line in output.splitlines()]
            return hypotheses, {"prompt": prompt, "output": output}
        output, _ = get_llm_output(
            prompt, self.args["model"], vllm_hostname=self.llm_hostname,
            # Default False (sampled decoding). An arm whose emission order IS the ranking (NullRanker without a
            # sort_key) can set it True, so that sampling noise does not perturb Acc@1 directly. Same key
            # VLMMultipleImageProposer reads.
            greedy=self.args.get("greedy", False),
            # the list's budget -- the arm's own `max_tokens` (as the image proposer reads it) or the model's default
            # (512 on Qwen3.8, none elsewhere)
            **_llm_budget_kwargs(self.args.get("max_tokens", list_max_tokens_for(self.args["model"]))),
            # the list's grammar (e.g. {bullets: 5}); absent = no structured_output in the request
            **({"structured_output": self.args["structured_output"]} if self.args.get("structured_output") is not None else {}),
            **presence_penalty_kwargs(self.args),   # {} without proposer.presence_penalty
        )
        said_none = is_no_difference_answer(output, self.no_difference)
        hypotheses = [] if said_none else [line.replace("* ", "") for line in output.splitlines()]
        logs = {"prompt": prompt, "output": output}
        if self.no_difference is not None:
            logs["no_difference_answer"] = said_none     # null mode only
        return hypotheses, logs


class VLMProposer(SamplingProposer):
    """
    Concatenate images and ask VLM to find differences
    """

    def __init__(self, args: Dict, rng: random.Generator):
        super().__init__(args, rng=rng)
        self.prompt = get_context_prompt(args["prompt"], self.args["context_mode"],
                                         self.args.get("context_mode_is_benchmark_patch", True))

    def get_hypotheses(
        self, sampled_dataset1: List[Dict], sampled_dataset2: List[Dict]
    ) -> Tuple[List[str], Dict]:
        assert len(sampled_dataset1) == len(sampled_dataset2), (
            "Groups must be of equal size"
        )
        assert len(sampled_dataset1) <= 20, "Groups must be smaller than 20"
        filenames = [item["path"] for item in sampled_dataset1 + sampled_dataset2]
        save_name = hashlib.sha256(json.dumps(filenames).encode()).hexdigest()

        image_path = f"cache/images/{save_name}.png"
        os.makedirs(os.path.dirname(image_path), exist_ok=True)
        save_data_diff_image(sampled_dataset1, sampled_dataset2, image_path)
        # greedy: this call parses ~10 hypotheses from a single completion with no best-of-N
        # selection anywhere downstream, so sampling only buys decoding noise, not candidate
        # diversity -- round-to-round diversity already comes from SamplingProposer drawing a
        # different (seeded) image sample each round, which greedy decoding doesn't affect. A
        # greedy-vs-sampled comparison on the same images returned 10/10 distinct hypotheses either way.
        output = get_vlm_output(
            image_path, self.prompt, self.args["model"], self.vlm_hostname, greedy=True
        )
        output = output.replace("</s>", " ").strip()  # remove </s> token for llava
        hypotheses = [line.replace("* ", "") for line in output.splitlines()]
        logs = {"image": image_path, "prompt": self.prompt, "output": output}
        return hypotheses, logs


def null_mode_sentinel(args: Dict) -> str | None:
    """`no_difference_answer` -- the sentence a null-mode answer may be instead of a list
    (prompts.NO_DIFFERENCE_ANSWER), which the proposer returns as an EMPTY hypothesis list, the no-difference answer the
    null-mode judge scores (components/difference_modes.py). Set by an arm's proposer_modes.null; refused in any other mode,
    where an empty list means "found nothing" and is scored as such."""
    s = args.get("no_difference_answer")
    if s is None:
        return None
    mode = (args.get("downstream") or {}).get("difference_mode", "single")
    if mode != "null":
        raise ValueError(f"proposer.no_difference_answer is a null-mode key (proposer_modes.null), but this run is in {mode} mode")
    if not isinstance(s, str) or not s.strip():
        raise ValueError(f"proposer.no_difference_answer must be a non-empty string, got {s!r}")
    return s


def is_no_difference_answer(output: str, sentinel: str | None) -> bool:
    """True when a null-mode answer is the no-difference answer: exactly the sentinel, or a bullet list whose every item is
    exactly the sentinel (e.g. "* NO DIFFERENCE" five times, which the null grammar allows as five bullets). An answer that
    mixes the sentinel with anything else (a concept bullet, a prefix) is refused rather than parsed: it is neither a list of
    differences nor the no-difference answer."""
    if sentinel is None:
        return False
    text = output.strip()
    if text == sentinel:
        return True
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines and all(line.startswith("* ") and line[2:].strip() == sentinel for line in lines):
        return True
    if sentinel in output:
        raise ValueError(f"the answer mixes the no-difference answer {sentinel!r} with other text: {output[:300]!r}")
    return False


def keep_first_complete_hypotheses(output: str, n: int) -> List[str]:
    """The first `n` hypotheses of a TRUNCATED hypothesis list.

    Parsed exactly as the untruncated path parses a list (one hypothesis per line, "* " stripped),
    with two differences that only make sense for a cut list:
      * the LAST line is dropped unconditionally -- the token cap cut through it, so it is incomplete
        by construction. Every earlier line ended with a newline the model wrote, so it is complete.
      * blank lines are skipped when counting to n: a blank line is not a hypothesis, and counting it
        would hand one of the n slots to nothing.
    Fewer than n complete lines yields fewer than n hypotheses (possibly none -- a runaway inside the
    very first item); that side then scores what it scores, like any short list.
    """
    complete = output.splitlines()[:-1]
    hypotheses = [line.replace("* ", "") for line in complete]
    return [h for h in hypotheses if h.strip()][:n]


class VLMMultipleImageProposer(SamplingProposer):
    """
    Provide multiple images to VLM and ask to find differences
    """

    def __init__(self, args: Dict, rng: random.Generator):
        super().__init__(args, rng=rng)
        # `truncated_list_keep_first: <n>`: when the VLM's hypothesis list is TRUNCATED (finish_reason
        # 'length', a runaway), keep its first n complete hypotheses as the answer instead of aborting the
        # run. Default None = off = fail fast ("raise"). For the single-stage arms (NullRanker) the model's
        # order IS the ranking, so `allow_truncated`'s "keep everything and let the ranker re-sort" is
        # refused by main.py, but the FIRST n items of a cut list are the model's own top-n in its own
        # order (a runaway typically starts with a good list and only then collapses into repetition).
        # n should be the count the prompt asks for (VLM_SYSTEM_PROMPT_ZEROSHOT: 5; VLM_SYSTEM_PROMPT: 10,
        # for the two-stage arms, where keeping a whole runaway would hand CLIPRanker hundreds of
        # candidates). Inert on every output that is not truncated.
        keep = self.args.get("truncated_list_keep_first")
        if keep is not None:
            if isinstance(keep, bool) or not isinstance(keep, int) or keep < 1:
                raise ValueError(f"proposer.truncated_list_keep_first must be a positive int, got {keep!r}")
            if self.args.get("allow_truncated", False):
                raise ValueError(
                    "proposer.truncated_list_keep_first and proposer.allow_truncated are two different "
                    "policies for a truncated list (keep the first n / keep all and re-rank); set one.")
        is_benchmark_patch = self.args.get("context_mode_is_benchmark_patch", True)
        # Coordinate registers (patch-variant views): the object of every image is given by a box in the text right before it
        # (prompts.IMAGE_BBOX_LABEL), in the view's format. None everywhere else.
        self.bbox_coordinates = self.args.get("bbox_coordinates") if self.args["context_mode"] in PV.COORDINATE_CONTEXT_MODES else None
        if self.args["context_mode"] in PV.COORDINATE_CONTEXT_MODES and self.bbox_coordinates is None:
            raise ValueError(f"context mode {self.args['context_mode']!r} needs proposer bbox_coordinates (views.proposer)")
        # Painted views: the client paints the object's box into every image (get_image_base64), the paper's red box, keyed
        # in the request (`#paint=...`). False everywhere else.
        self.paint_bbox = bool(self.args.get("paint_bbox")) if self.args["context_mode"] in PV.PAINT_CONTEXT_MODES else False
        if self.args["context_mode"] in PV.PAINT_CONTEXT_MODES and not self.paint_bbox:
            raise ValueError(f"context mode {self.args['context_mode']!r} needs proposer paint_bbox (views.proposer)")
        bc = self.bbox_coordinates
        self.no_difference = null_mode_sentinel(self.args)   # null mode only
        presence_penalty_kwargs(self.args)   # a bad proposer.presence_penalty fails here, before any call
        self.claude = claude_setup(self.args, _CLAUDE_REFUSED + ("truncated_list_keep_first",))   # None unless Claude
        if self.claude is not None and (self.bbox_coordinates is not None or self.paint_bbox):
            raise ValueError("a Claude proposer supports no coordinate or painted views")
        self.prompt1 = get_context_prompt(args["prompt1"], self.args["context_mode"], is_benchmark_patch, bbox_coordinates=bc)
        self.prompt2 = get_context_prompt(args["prompt2"], self.args["context_mode"], is_benchmark_patch, bbox_coordinates=bc)
        self.prompt3 = get_context_prompt(args["prompt3"], self.args["context_mode"], is_benchmark_patch, bbox_coordinates=bc)
        self.system_prompt = get_context_prompt(
            args["system_prompt"], self.args["context_mode"], is_benchmark_patch, bbox_coordinates=bc
        )

    def image_labels(self, items: List[Dict], group: str) -> List[str] | None:
        if self.bbox_coordinates is None:
            return None
        return [IMAGE_BBOX_LABEL.format(group=group, index=k + 1,
                                        bbox=item_bbox_text(item, self.bbox_coordinates, self.args.get("max_image_edge")))
                for k, item in enumerate(items)]

    def image_paints(self, items: List[Dict]) -> List[Dict] | None:
        """One paint spec per image (the object's box in the image's native pixels, the paper's colour and thickness);
        None for every unpainted view."""
        if not self.paint_bbox:
            return None
        for item in items:
            if PV.ITEM_BBOX not in item:
                raise ValueError(f"paint_bbox, but item {item.get('path')} carries no bounding box -- main.py attaches the boxes "
                                 f"for a painted view (views.proposer.paint_bbox)")
        return [{"bbox": [int(v) for v in item[PV.ITEM_BBOX]], "color": list(PV.PAINT_BBOX_COLOR), "thickness": PV.PAINT_BBOX_THICKNESS}
                for item in items]

    def get_hypotheses(
        self, sampled_dataset1: List[Dict], sampled_dataset2: List[Dict]
    ) -> Tuple[List[str], Dict]:
        image_paths1 = [item["path"] for item in sampled_dataset1]
        image_paths2 = [item["path"] for item in sampled_dataset2]

        # greedy: same reasoning as VLMProposer above -- one completion, no best-of-N selection,
        # round-to-round diversity comes from the seeded per-round image sample, not decoding.
        # Overridable for reasoning models, which degenerate when decoded greedily (the same reason
        # get_llm_output refuses greedy+think).
        #
        # max_image_edge: None = images sent as stored. Set it to bound the tokens per image (see
        # get_image_base64) -- without it a fixed image count has no bounded token cost.
        if self.claude is not None:
            # vlm_messages' order -- system prompt; prompt1, Group A's images, prompt2, Group B's images, prompt3 -- as one user
            # turn of the Messages API, the images downscaled by proposer.claude.image_resize
            parts = ([("text", self.prompt1)] + [("image", p) for p in image_paths1] + [("text", self.prompt2)]
                     + [("image", p) for p in image_paths2] + ([("text", self.prompt3)] if self.prompt3 else []))
            output = get_claude_output(self.args["model"], self.system_prompt, parts, self.claude,
                                       meta={"proposer": "VLMMultipleImageProposer", "n_images": [len(image_paths1), len(image_paths2)]})
            hypotheses = [line.replace("* ", "") for line in output.splitlines()]
            return hypotheses, {"images1": image_paths1, "images2": image_paths2, "prompt1": self.prompt1, "prompt2": self.prompt2,
                                "output": output, "truncated": False, "truncated_kept": None, "truncated_target": None}
        keep_first = self.args.get("truncated_list_keep_first")
        truncations: List[Dict] = []
        labels1, labels2 = self.image_labels(sampled_dataset1, "A"), self.image_labels(sampled_dataset2, "B")
        paints1, paints2 = self.image_paints(sampled_dataset1), self.image_paints(sampled_dataset2)
        output = get_vlm_output(
            image_paths1,
            self.prompt1,
            self.args["model"],
            self.vlm_hostname,
            images2=image_paths2,
            prompt2=self.prompt2,
            system_prompt=self.system_prompt,
            prompt3=self.prompt3,
            greedy=self.args.get("greedy", True),
            thinking=self.args.get("thinking", False),
            max_image_edge=self.args.get("max_image_edge"),
            max_tokens=self.args.get("max_tokens"),
            structured_output=self.args.get("structured_output"),   # None = no grammar in the request
            # on_truncation: "partial" (allow_truncated) is safe only because a real ranker re-sorts the
            # candidates: a runaway puts the good hypotheses FIRST and the synonym cycling last, and under
            # CLIPRanker the survivors are re-ranked by AUROC over the full image sets, so truncation costs a
            # smaller candidate pool rather than a wrong order. Under NullRanker the model's order IS the
            # answer -- main.py refuses that combination. truncated_list_keep_first also needs the partial
            # text: it keeps a prefix of it.
            on_truncation="partial" if (self.args.get("allow_truncated", False)
                                        or keep_first is not None) else "raise",
            truncation_sink=truncations,
            image_texts=labels1,
            image_texts2=labels2,
            image_paints=paints1,   # None for every unpainted view
            image_paints2=paints2,
            **presence_penalty_kwargs(self.args),   # {} without proposer.presence_penalty
        )
        truncated_kept = None
        said_none = is_no_difference_answer(output, self.no_difference)   # the null-mode no-difference answer -> []
        if said_none:
            hypotheses = []
        elif truncations and keep_first is not None:
            hypotheses = keep_first_complete_hypotheses(output, keep_first)
            truncated_kept = len(hypotheses)
            print(f"[proposer] truncated hypothesis list ({truncations[-1]['chars']} chars, "
                  f"finish_reason={truncations[-1]['finish_reason']!r}) -> kept the first "
                  f"{len(hypotheses)} complete hypotheses (truncated_list_keep_first={keep_first}): "
                  f"{hypotheses}")
            if len(hypotheses) < keep_first:
                # The runaway began BEFORE the list reached the n items the prompt asks for (a loop
                # inside the first items, or one item that never ends), so this round contributes
                # fewer candidates than every other round. Logged as a WARNING with a fixed marker
                # that a log scan can count; the line above only says how many were kept.
                head = output[:220].replace("\n", " / ")
                tail = output[-220:].replace("\n", " / ")
                logging.warning(
                    f"TRUNCATED HYPOTHESIS LIST SHORT OF TARGET: kept {len(hypotheses)} of the {keep_first} "
                    f"hypotheses asked for (truncated_list_keep_first={keep_first}); the runaway began before "
                    f"the list was complete ({truncations[-1]['chars']} chars, "
                    f"finish_reason={truncations[-1]['finish_reason']!r}, "
                    f"max_tokens={self.args.get('max_tokens')}). This round contributes "
                    f"{len(hypotheses)} candidate(s). HEAD: {head!r} TAIL: {tail!r}"
                )
        else:
            hypotheses = [line.replace("* ", "") for line in output.splitlines()]
        logs = {
            "images1": image_paths1,
            "images2": image_paths2,
            "prompt1": self.prompt1,
            "prompt2": self.prompt2,
            "output": output,
            "truncated": bool(truncations),
            "truncated_kept": truncated_kept,       # hypotheses kept from a truncated list (None: not truncated / no cap)
            "truncated_target": keep_first,         # the arm's truncated_list_keep_first (None: no cap)
        }
        if labels1 is not None:
            logs["image_texts1"], logs["image_texts2"] = labels1, labels2
        if self.no_difference is not None:
            logs["no_difference_answer"] = said_none     # null mode only
        return hypotheses, logs


if torch_available and transformers_available:
    from components.qwen_features import QwenVisualFeatureExtractor, checkpoint_revision, get_bundle, square_transform

    # `token_pooling`: "none" = the difference of the groups' mean token GRIDS (the only form). The key is part of the
    # full-set proposer's cache-key reference and logs.
    FEATURE_TOKEN_POOLINGS = ("none",)
    FEATURE_RENORMALIZE = ("none", "to_group_means")

    class _QwenFeatureEmbedsCore:
        """What VLMQwenFeatureEmbedsProposer (sampled rounds) and VLMQwenFeatureFullSetProposer (whole sets) share: the
        checkpoint checks, the vision tower, the difference renormalisation, the concurrent served decodes and the null test."""

        def _setup(self, args: Dict) -> None:
            import threading
            from huggingface_hub import hf_hub_download
            from transformers import AutoConfig
            from serve.utils_vlm import vlm_model_supported
            cls = type(self).__name__
            self.model = args["model"]                                   # the served model the decodes go to
            if not vlm_model_supported(self.model):
                raise ValueError(f"{cls}: {self.model!r} is not a VLM this repo can drive")
            self.feature_model = args.get("feature_model", self.model)   # the checkpoint whose vision tower makes the features
            pre = dict(args.get("feature_preprocessing") or {})
            unknown = set(pre) - {"size", "resize"}
            if unknown:
                raise ValueError(f"proposer.feature_preprocessing: unknown keys {sorted(unknown)} (size, resize)")
            self.size, self.resize = int(pre.get("size", 256)), str(pre.get("resize", "center_crop"))
            square_transform(self.size, self.resize)                     # validates `resize`
            cfg = AutoConfig.from_pretrained(self.feature_model, local_files_only=True)
            vc = cfg.vision_config
            if getattr(vc, "deepstack_visual_indexes", None):
                raise ValueError(
                    f"{cls}: {self.feature_model} has deepstack levels {vc.deepstack_visual_indexes}; vLLM's "
                    f"image_embeds then expects them concatenated to the merged tokens, which this proposer does not compute. "
                    f"Use a checkpoint without deepstack (Qwen3.8).")
            patch, merge = int(vc.patch_size), int(vc.spatial_merge_size)
            if self.size % (patch * merge):
                raise ValueError(f"proposer.feature_preprocessing.size {self.size} must be a multiple of patch x merge = {patch * merge}")
            pp = json.load(open(hf_hub_download(self.feature_model, "preprocessor_config.json", local_files_only=True)))
            lo, hi = (pp.get("size") or {}).get("shortest_edge"), (pp.get("size") or {}).get("longest_edge")
            if (lo is not None and self.size ** 2 < lo) or (hi is not None and self.size ** 2 > hi):
                raise ValueError(f"proposer.feature_preprocessing.size {self.size}: {self.size ** 2} pixels is outside the processor's "
                                 f"[{lo}, {hi}] (the server would resize such an image; the features would be off its distribution)")
            g = self.size // patch
            self.grid_thw = (1, g, g)
            self.n_tokens = g * g // (merge * merge)
            self.hidden = int(vc.out_hidden_size)
            self.revision = checkpoint_revision(self.feature_model)
            self.vision_device = str(args.get("vision_device", "cuda"))
            self.vision_dtype = str(args.get("vision_dtype", "bfloat16"))
            if not isinstance(getattr(torch, self.vision_dtype, None), torch.dtype):
                raise ValueError(f"proposer.vision_dtype {self.vision_dtype!r} is not a torch dtype")
            self.vision_batch_size = int(args.get("vision_batch_size", 40))
            self.max_tokens = int(args.get("max_tokens", 128))           # max new tokens per decode
            self.n_decodes = int(args["num_hypotheses"])
            self.decode_workers = max(1, int(args.get("decode_workers", self.n_decodes)))
            if self.n_decodes < 1 or self.max_tokens < 1 or self.vision_batch_size < 1:
                raise ValueError("num_hypotheses, max_tokens and vision_batch_size must be >= 1")
            self.token_pooling = str(args.get("token_pooling", "none"))
            if self.token_pooling not in FEATURE_TOKEN_POOLINGS:
                raise ValueError(f"proposer.token_pooling must be one of {FEATURE_TOKEN_POOLINGS}, got {self.token_pooling!r}")
            # `to_group_means` scales the difference (one factor per tensor: direction and the relative token norms kept) so
            # its mean token norm equals the mean of the two group means' mean token norms -- the magnitude of the averaged
            # images themselves. `none` (default) sends the difference as computed.
            self.renormalize = str(args.get("renormalize", "none"))
            if self.renormalize not in FEATURE_RENORMALIZE:
                raise ValueError(f"proposer.renormalize must be one of {FEATURE_RENORMALIZE}, got {self.renormalize!r}")
            # `greedy: true` decodes each tensor ONCE by argmax (get_vlm_output greedy: temperature 0 / top_p 0.1 / top_k 1,
            # Qwen3.8's presence penalty kept; no seed) instead of num_hypotheses sampled decodes. A second greedy decode
            # would repeat the first, so num_hypotheses must be 1. Default false: num_hypotheses sampled decodes.
            self.greedy = args.get("greedy", False)
            if not isinstance(self.greedy, bool):
                raise ValueError(f"proposer.greedy must be true or false, got {self.greedy!r}")
            if self.greedy and self.n_decodes != 1:
                raise ValueError(f"proposer.greedy: true decodes once (a second greedy decode repeats the first): "
                                 f"num_hypotheses must be 1, got {self.n_decodes}")
            self.prompt = get_context_prompt(args["prompt"], self.args["context_mode"],
                                             self.args.get("context_mode_is_benchmark_patch", True))
            # `null_permutations` (a null-mode key, set by the arm's proposer_modes.null) runs the feature proposers' null test
            # after the decode -- the norm of the token-averaged difference of the images this proposer used against that many
            # label permutations (components.null_statistics.mean_difference_norm_test); its p goes on every hypothesis as
            # q_featnorm, for tools/null_eval.py. Unset: no test.
            self.null_permutations = args.get("null_permutations")
            if self.null_permutations is not None:
                mode = (args.get("downstream") or {}).get("difference_mode", "single")
                if mode != "null":
                    raise ValueError(f"proposer.null_permutations is a null-mode key (proposer_modes.null), but this run is in "
                                     f"{mode} mode")
                if isinstance(self.null_permutations, bool) or not isinstance(self.null_permutations, int) or self.null_permutations < 1:
                    raise ValueError(f"proposer.null_permutations must be a positive integer, got {self.null_permutations!r}")
            self._extractor = None
            self._load_lock = threading.Lock()
            self._feature_lock = threading.Lock()

        def extractor(self):
            """The process's vision tower (components.qwen_features.get_bundle), loaded on the first MISS only."""
            with self._load_lock:
                if self._extractor is None:
                    bundle = get_bundle(self.feature_model, device=self.vision_device, torch_dtype=self.vision_dtype,
                                        local_files_only=True)
                    self._extractor = QwenVisualFeatureExtractor(bundle, transform=square_transform(self.size, self.resize),
                                                                 batch_size=self.vision_batch_size, num_workers=0)
                return self._extractor

        def recipe(self) -> Dict:
            """The descriptor fields that fix how one image becomes features (part of the decodes' cache keys)."""
            return {"feature_model": self.feature_model, "revision": self.revision, "vision_dtype": self.vision_dtype,
                    "preprocessing": {"size": self.size, "resize": self.resize, "normalize": "qwen"},
                    "grid_thw": list(self.grid_thw)}

        def _check_grid(self, shape) -> None:
            if tuple(shape) != (self.n_tokens, self.hidden):
                raise RuntimeError(f"{type(self).__name__}: features {tuple(shape)}, expected ({self.n_tokens}, {self.hidden}) "
                                   f"for a {self.size}x{self.size} image -- the extractor and the grid disagree")

        def _grid_stats(self, fa, fb, d, out) -> Dict:
            return {"tokens": int(d.shape[0]), "hidden": int(d.shape[1]),
                    "norm_mean_a": float(fa.norm()), "norm_mean_b": float(fb.norm()), "norm_difference": float(d.norm()),
                    "token_norm_a": float(fa.norm(dim=-1).mean()), "token_norm_b": float(fb.norm(dim=-1).mean()),
                    "token_norm_difference": float(d.norm(dim=-1).mean()),
                    "sha256": hashlib.sha256(out.float().numpy().tobytes()).hexdigest()[:16]}

        def _renorm(self, d, target, current):
            """(`d` scaled by target / current, the stats that adds) when renormalize is on; (`d` itself, {}) otherwise."""
            if self.renormalize == "none":
                return d, {}
            target, current = float(target), float(current)
            if not current > 0:
                raise ValueError(f"{type(self).__name__}: the difference is zero (the two sets' means are identical); "
                                 f"renormalize {self.renormalize!r} has no direction to scale")
            scale = target / current
            return d * scale, {"renormalize": self.renormalize, "renorm_target": target, "renorm_scale": scale}

        def _decode_all(self, item, base_seed: int):
            """num_hypotheses sampled decodes of `item` + the prompt, concurrent, seeds base_seed + i -> (answers, sink, seeds)."""
            sink: List[dict] = []
            seeds = [None] if self.greedy else [base_seed + i for i in range(self.n_decodes)]   # greedy has no seed

            def decode(seed):
                kw = {"greedy": True} if self.greedy else {"sampling_seed": seed}
                return get_vlm_output([item], None, self.model, self.vlm_hostname, prompt3=self.prompt,
                                      max_tokens=self.max_tokens, on_truncation="drop", truncation_sink=sink, **kw)

            with ThreadPoolExecutor(max_workers=min(self.decode_workers, self.n_decodes), thread_name_prefix="feat-decode") as ex:
                outs = list(ex.map(decode, seeds))
            answers = [str(o).strip() for o in outs if o and str(o).strip()]
            return answers, sink, seeds

        def _null_tested(self, answers: List[str], memo: Dict, p1: List[str], p2: List[str], seed: int):
            """(hypotheses, the test record or None). With null_permutations set, the token averages of p1 + p2 -- from the
            difference computation of this call when it ran (a decode miss), else streamed through the tower now (a decode hit
            computes no feature) -- go through the permutation test, and every answer becomes a hypothesis dict carrying the
            config's p as p_featnorm / q_featnorm (one test per config: q = p). Without it: the answers unchanged."""
            if self.null_permutations is None:
                return answers, None
            tm = memo.get("token_means")
            source = "difference"
            if tm is None:
                ext = self.extractor()
                with self._feature_lock:
                    tm = ext.token_means(list(p1) + list(p2))
                source = "tower"
            if tm.shape != (len(p1) + len(p2), self.hidden):
                raise RuntimeError(f"{type(self).__name__}: token averages {tm.shape}, expected ({len(p1) + len(p2)}, {self.hidden})")
            test = NS.mean_difference_norm_test(tm, len(p1), self.null_permutations, seed)
            test["token_means_from"] = source
            col = NS.FEAT_Q_COLUMNS[("featnorm", "none")]
            return [{"hypothesis": a, "p_featnorm": test["p_value"], col: test["p_value"]} for a in answers], test

    class VLMQwenFeatureEmbedsProposer(_QwenFeatureEmbedsCore, SamplingProposer):
        """The feature-based proposer ("feature-space arithmetic") in the feature space of a SERVED Qwen VLM (Qwen3.8-27B),
        cached and concurrent.

        The mean visual-token grid of the sampled group A minus that of group B, placed in the image-token slots of a chat
        prompt and decoded `num_hypotheses` times by sampling (or once greedily, `greedy: true`):
          * features: the checkpoint's OWN vision tower loaded alone (components.qwen_features, ~0.46 B params for
            Qwen3.8, no deepstack levels: its merged tokens are exactly what the LM reads in the image slots), on the
            local GPU, at a fixed `feature_preprocessing.size` so every image has the same grid; the model's own
            normalisation;
          * decoding: the VLM SERVER, one chat request per decode with the difference as an `image_embeds` part
            (serve.utils_vlm.ImageEmbeds; vLLM --enable-mm-embeds) and the prompt after it, an [image, text] template.
            vLLM places the tokens' M-RoPE positions from the grid, as for an image. The decodes of a round go out
            concurrently, rounds too, each with a per-request seed derived from the round's sampled images (no run-rng
            draw: the sampled images are exactly every SamplingProposer's under the same seed);
          * caching: every decode is a normal VLM-cache entry keyed by the request with the difference REFERENCED by
            its inputs (the sorted resolved image paths of both groups, the checkpoint revision, dtype, preprocessing,
            grid) instead of its bytes, and the source images' mtime + size checked on every hit. A hit computes no
            feature and loads no model; the tower is loaded on the first miss of a process and kept.
        The prompt is resolved by NAME (get_context_prompt), e.g. `prompt: FEATURE_PROMPT`."""

        MECHANISM = "qwen_visual_tokens_mean_a_minus_mean_b"
        MECHANISM_VERSION = 1

        def __init__(self, args: Dict, rng: random.Generator):
            SamplingProposer.__init__(self, args, rng=rng)
            self._setup(args)

        def descriptor(self, paths1: List[str], paths2: List[str]) -> Dict:
            """What determines the difference tensor: the cache-key reference of the round's ImageEmbeds."""
            d = {"mechanism": self.MECHANISM, "version": self.MECHANISM_VERSION, **self.recipe(),
                 "group_a": list(paths1), "group_b": list(paths2)}
            if self.renormalize != "none":
                d["renormalize"] = self.renormalize              # absent for `none`
            return d

        def difference(self, paths1: List[str], paths2: List[str], sink: Optional[Dict] = None):
            """(mean_A - mean_B as a (tokens, hidden) tensor in vision_dtype, stats). Means in float32, in sorted-path order.
            `sink["token_means"]` receives the images' token averages ((n, H) float32) for the null test."""
            ext = self.extractor()
            with self._feature_lock:
                f = ext.features(list(paths1) + list(paths2))        # (n, T, H) float32
            self._check_grid(f.shape[1:])
            if sink is not None:
                sink["token_means"] = f.mean(dim=1).numpy().astype(np.float32)
            fa, fb = f[:len(paths1)].mean(dim=0), f[len(paths1):].mean(dim=0)
            d0 = fa - fb
            d, extra = self._renorm(d0, (fa.norm(dim=-1).mean() + fb.norm(dim=-1).mean()) / 2, d0.norm(dim=-1).mean())
            out = d.to(getattr(torch, self.vision_dtype))
            return out, {**self._grid_stats(fa, fb, d0, out), **extra}

        def get_hypotheses(self, sampled_dataset1: List[Dict], sampled_dataset2: List[Dict]) -> Tuple[List[str], Dict]:
            import threading
            from serve.utils_general import fast_realpath
            from serve.utils_vlm import ImageEmbeds
            p1 = sorted(fast_realpath(s["path"]) for s in sampled_dataset1)
            p2 = sorted(fast_realpath(s["path"]) for s in sampled_dataset2)
            ref = json.dumps(self.descriptor(p1, p2), sort_keys=True)
            ref_sha = hashlib.sha256(ref.encode()).hexdigest()
            base_seed = int(ref_sha[:8], 16) % (2 ** 31 - 1 - self.n_decodes)
            memo, lock = {}, threading.Lock()
            compute = self.difference

            def tensor():
                with lock:
                    if "t" not in memo:
                        memo["t"], memo["stats"] = compute(p1, p2, sink=memo if self.null_permutations is not None else None)
                    return memo["t"]

            item = ImageEmbeds(ref, p1 + p2, self.grid_thw, tensor)
            answers, sink, seeds = self._decode_all(item, base_seed)
            hypotheses, test = self._null_tested(answers, memo, p1, p2, base_seed)   # answers unchanged without the key
            memo.pop("token_means", None)
            logs = {"output": answers, "n_requested": self.n_decodes, "n_dropped": self.n_decodes - len(answers),
                    "n_truncated": len(sink), "sampling_seeds": seeds, "embeds_ref_sha256": ref_sha[:16],
                    "features_computed": "t" in memo, "feature_stats": json.dumps(memo.get("stats") or {}, sort_keys=True)}
            if test is not None:
                logs["null_test"] = json.dumps(test, sort_keys=True)
            return hypotheses, logs

    class VLMQwenFeatureFullSetProposer(_QwenFeatureEmbedsCore, Proposer):
        """VLMQwenFeatureEmbedsProposer's feature arithmetic over EVERY image of both sets -- no sampling, no rounds.

        mean token grid of ALL of A minus that of ALL of B (the tower streamed batch by batch, sums in float64: one batch of
        grids in memory whatever the set size), sent once as an `image_embeds` part with the prompt (e.g. FEATURE_PROMPT)
        and decoded `num_hypotheses` times by sampling, concurrently (or once greedily, `greedy: true`).

        A full-dataset proposer (not a SamplingProposer): main.py's shared `data.max_full_dataset_samples` cap applies (the
        arms set null: every image), and the ranker scores the same sets. No run-rng draw.

        Caching: the decodes are VLM-cache entries keyed by a COMPACT reference -- the recipe, each group's size and the
        sha256 of its sorted resolved paths, and the sha256 of every source image's (path, whole-second mtime, size) -- with
        no per-entry source list (thousands of paths would be recorded and stat-ed in every entry): an image regenerated in
        place changes the reference, so the request is a miss. Per-request seeds come from the reference WITHOUT the stats
        digest (the paths and recipe), so a copy of the images with other mtimes decodes with the same seeds."""

        MECHANISM = "qwen_visual_tokens_fullset_mean_a_minus_mean_b"
        MECHANISM_VERSION = 1
        _SAMPLING_KEYS = ("num_rounds", "num_samples", "sampling_method", "max_workers")

        def __init__(self, args: Dict, rng: random.Generator):
            Proposer.__init__(self, args, rng)
            present = [k for k in self._SAMPLING_KEYS if args.get(k) is not None]
            if present:
                raise ValueError(f"VLMQwenFeatureFullSetProposer uses every image, once: proposer.{present} would be read by "
                                 f"nobody (it has no rounds or samples). Remove the key(s).")
            self.vlm_hostname = args.get("vlm_hostname", "localhost")
            self._setup(args)

        def references(self, p1: List[str], p2: List[str]):
            """(the reference string, its sha256, the seed sha256) for sorted resolved path lists (duplicates kept)."""
            from serve.utils_general import get_image_stats_parallel
            uniq = sorted(set(p1) | set(p2))
            st = get_image_stats_parallel(uniq)
            sources = hashlib.sha256("".join(f"{p}\t{int(st[p][0]) // 10 ** 9}\t{int(st[p][1])}\n" for p in uniq).encode()).hexdigest()
            core = {"mechanism": self.MECHANISM, "version": self.MECHANISM_VERSION, **self.recipe(), "token_pooling": self.token_pooling,
                    **({"renormalize": self.renormalize} if self.renormalize != "none" else {}),
                    "group_a": {"n": len(p1), "paths_sha256": hashlib.sha256("\n".join(p1).encode()).hexdigest()},
                    "group_b": {"n": len(p2), "paths_sha256": hashlib.sha256("\n".join(p2).encode()).hexdigest()}}
            seed_sha = hashlib.sha256(json.dumps(core, sort_keys=True).encode()).hexdigest()
            ref = json.dumps({**core, "sources_sha256": sources}, sort_keys=True)
            return ref, hashlib.sha256(ref.encode()).hexdigest(), seed_sha

        def difference(self, paths1: List[str], paths2: List[str], sink: Optional[Dict] = None):
            """(mean over ALL of A minus mean over ALL of B as (tokens, hidden) in vision_dtype, stats); float64 sums, streamed.
            `sink["token_means"]` receives every image's token average ((n, H) float32, ~4 GB at 200,000 images)."""
            ext = self.extractor()
            parts_a, parts_b = ([], []) if sink is not None else (None, None)
            kw_a, kw_b = ({"token_means": parts_a}, {"token_means": parts_b}) if sink is not None else ({}, {})   # null test only
            with self._feature_lock:
                sa, na = ext.feature_sum(paths1, **kw_a)
                sb, nb = ext.feature_sum(paths2, **kw_b)
            self._check_grid(sa.shape)
            if sink is not None:
                tm, row = np.empty((na + nb, self.hidden), dtype=np.float32), 0
                for parts in (parts_a, parts_b):
                    while parts:
                        b = parts.pop(0)
                        tm[row:row + b.shape[0]] = b
                        row += b.shape[0]
                if row != na + nb:
                    raise RuntimeError(f"{type(self).__name__}: {row} token averages for {na + nb} images")
                sink["token_means"] = tm
            fa, fb = sa / na, sb / nb
            d0 = (fa - fb).float()                   # subtracted in float64
            fa, fb = fa.float(), fb.float()
            d, extra = self._renorm(d0, (fa.norm(dim=-1).mean() + fb.norm(dim=-1).mean()) / 2, d0.norm(dim=-1).mean())
            out = d.to(getattr(torch, self.vision_dtype))
            return out, {**self._grid_stats(fa, fb, d0, out), **extra}

        def propose(self, dataset1: List[Dict], dataset2: List[Dict]) -> Tuple[List[str], List[Dict], List[Dict]]:
            import threading
            from serve.utils_general import fast_realpath
            from serve.utils_vlm import ImageEmbeds
            p1 = sorted(fast_realpath(s["path"]) for s in dataset1)
            p2 = sorted(fast_realpath(s["path"]) for s in dataset2)
            if not p1 or not p2:
                raise ValueError(f"VLMQwenFeatureFullSetProposer: an empty set ({len(p1)} / {len(p2)} images)")
            ref, ref_sha, seed_sha = self.references(p1, p2)
            base_seed = int(seed_sha[:8], 16) % (2 ** 31 - 1 - self.n_decodes)
            memo, lock = {}, threading.Lock()
            compute = self.difference

            def tensor():
                with lock:
                    if "t" not in memo:
                        memo["t"], memo["stats"] = compute(p1, p2, sink=memo if self.null_permutations is not None else None)
                    return memo["t"]

            item = ImageEmbeds(ref, [], self.grid_thw, tensor)       # no per-entry sources: the reference pins their stats
            answers, sink, seeds = self._decode_all(item, base_seed)
            hypotheses, test = self._null_tested(answers, memo, p1, p2, base_seed)   # answers unchanged without the key
            memo.pop("token_means", None)
            log = {"output": answers, "n_requested": self.n_decodes, "n_dropped": self.n_decodes - len(answers),
                   "n_truncated": len(sink), "sampling_seeds": seeds, "embeds_ref_sha256": ref_sha[:16],
                   "n_images": [len(p1), len(p2)], "token_pooling": self.token_pooling, "renormalize": self.renormalize,
                   "greedy": self.greedy,
                   "features_computed": "t" in memo, "feature_stats": json.dumps(memo.get("stats") or {}, sort_keys=True)}
            if test is not None:
                log["null_test"] = json.dumps(test, sort_keys=True)
            return hypotheses, [log], []          # no image panels: the input is the whole sets

else:
    print("Skipping definition of the feature-based proposers since torch or transformers is not available.")


class NullProposer(SamplingProposer):
    def __init__(self, args: Dict, rng: random.Generator):
        args["num_rounds"] = 0
        super().__init__(args, rng=rng)

    def get_hypotheses(
        self, sampled_dataset1: List[Dict], sampled_dataset2: List[Dict]
    ) -> Tuple[List[str], Dict]:
        return ["No hypothesis"], {}

