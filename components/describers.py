"""Describe image regions in natural language with a VLM (used by the HypotheSAEs image tier to name a neuron).

A Region (components/data_types.py) is a ranked set of target images with a pool of reference images (for a
HypotheSAEs neuron: its top-activating images and the images on which it does not fire).

Describers (`description.method`):
  image_vlm           sample `num_images_per_side` target images of the region and reference images from the
                      region's reference pool (weighted by multiplicity or uniform; plus the region's extra random
                      references), and make ONE call to the VLM -- serve.utils_vlm.get_vlm_output(images1, prompt1,
                      ..., images2=, prompt2=, system_prompt=, prompt3=, greedy=True) with the same prompt arguments as
                      VLMMultipleImageProposer.

RNG discipline: every sample is drawn from the run rng on SORTED candidates (region.target_idx is sorted), before any
threaded VLM call, so results are reproducible.

reference_override: the caller may pass {region_id: reference indices}; those are shown INSTEAD of a sample of the
region's reference pool (no rng draw for that side; the region's extra random references are still appended).
"""
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from components.registry import DESCRIBERS
from components.data_types import Region, RegionDescription

# Imported at module level like components/proposer.py does (opens the VLM cache at import when
# USE_CACHE); tests monkeypatch `components.describers.get_vlm_output`.
from serve.utils_vlm import get_vlm_output  # noqa: E402

_TARGET_SAMPLING = ("random", "top_divergence")


def parse_bullet_list(output: str, truncated: bool = False) -> List[str]:
    """Mirror VLMMultipleImageProposer's parsing (`line.replace("* ", "")`) but drop blank lines.

    truncated=True (the VLM was cut at max_tokens): the LAST line is dropped unconditionally first, as
    components/proposer.py keep_first_complete_hypotheses() does -- the token cap cut through it, so it
    is incomplete by construction ("* c cut mi"); every earlier line ended with a newline the model wrote.
    Inert on untruncated output."""
    out = []
    lines = (output or "").splitlines()
    for line in (lines[:-1] if truncated else lines):
        text = line.replace("* ", "").strip()
        if text:
            out.append(text)
    return out


def sample_region_images(region: Region, dataset1: Sequence[dict], dataset2: Sequence[dict], num_per_side: int,
                         weighted: bool, target_sampling: str, rng: np.random.Generator,
                         reference_override: Optional[np.ndarray] = None) -> Tuple[List[str], List[str]]:
    """Paths of the target / reference images to show for `region` (deterministic given rng). `reference_override`:
    the reference indices to show instead of a sample of the region's nearest references (see module docstring)."""
    if target_sampling not in _TARGET_SAMPLING:
        raise ValueError(f"description.target_sampling must be one of {_TARGET_SAMPLING}, got {target_sampling!r}")
    tidx = np.asarray(region.target_idx, dtype=np.int64)          # sorted
    n_t = min(int(num_per_side), tidx.shape[0])
    if n_t == tidx.shape[0]:
        chosen_t = tidx
    elif target_sampling == "top_divergence":
        order = np.argsort(-np.asarray(region.per_point_scores), kind="stable")
        chosen_t = np.sort(tidx[order[:n_t]])
    else:
        chosen_t = np.sort(rng.choice(tidx, size=n_t, replace=False))
    ridx = np.asarray(region.reference_idx, dtype=np.int64)       # sorted unique
    n_r = min(int(num_per_side), ridx.shape[0])
    if reference_override is not None:
        chosen_r = np.asarray(reference_override, dtype=np.int64)
    elif n_r == ridx.shape[0]:
        chosen_r = ridx
    elif weighted:
        w = np.asarray(region.reference_multiplicity, dtype=np.float64)
        chosen_r = np.sort(rng.choice(ridx, size=n_r, replace=False, p=w / w.sum()))
    else:
        chosen_r = np.sort(rng.choice(ridx, size=n_r, replace=False))
    extra = np.asarray(region.random_reference_idx, dtype=np.int64)
    ref_all = np.concatenate([chosen_r, extra]) if extra.shape[0] else chosen_r
    return [dataset1[i]["path"] for i in chosen_t], [dataset2[i]["path"] for i in ref_all]


class RegionDescriber:
    name = "abstract"

    def describe(self, regions: List[Region], dataset1: Sequence[dict], dataset2: Sequence[dict],
                 rng: np.random.Generator, reference_override: Optional[Dict[int, np.ndarray]] = None) -> List[RegionDescription]:
        raise NotImplementedError


@DESCRIBERS.register("image_vlm")
class ImageVLMDescriber(RegionDescriber):
    name = "image_vlm"

    def __init__(self, model: str, vlm_hostname: str, prompt1: str, prompt2: str, prompt3: str, system_prompt: str,
                 num_images_per_side: int = 20, weighted_sampling: bool = True, target_sampling: str = "random",
                 max_workers: int = 8, hypotheses_per_region: Optional[int] = None, max_tokens: Optional[int] = None,
                 structured_output="auto"):
        self.model, self.vlm_hostname = model, vlm_hostname
        # The completion budget of the naming call. None = the model's default (no max_tokens in the request); a five-bullet
        # answer is under 50 tokens at the 99th percentile, so a budget such as 512 only bounds runaways.
        self.max_tokens = None if max_tokens is None else int(max_tokens)
        self.prompt1, self.prompt2, self.prompt3, self.system_prompt = prompt1, prompt2, prompt3, system_prompt
        self.num_images_per_side = int(num_images_per_side)
        self.weighted_sampling, self.target_sampling = bool(weighted_sampling), target_sampling
        self.max_workers = max(1, int(max_workers))
        self.hypotheses_per_region = hypotheses_per_region
        # The answer is constrained to a bullet list of 1..hypotheses_per_region lines (serve/utils_vlm.structured_output_regex
        # with min_bullets), enforced by the server's structured decoding. Why: a greedy answer can run away past the budget,
        # and a partial answer is used but, by the truncation policy, NOT cached, so every rerun would regenerate it and the
        # name could change. Under the grammar the generation ends with the last allowed line. The regex is part of the
        # request payload and so of the cache key. "auto" (the default) = {"bullets": hypotheses_per_region, "min_bullets": 1};
        # None = unconstrained; a dict = passed verbatim (a {"regex": ...} or a bullets spec). No cap on
        # hypotheses_per_region -> no grammar.
        if structured_output == "auto":
            structured_output = {"bullets": int(hypotheses_per_region), "min_bullets": 1} if hypotheses_per_region else None
        self.structured_output = structured_output

    def grammar_kwargs(self) -> dict:
        """{} when unconstrained (no structured_output in the request), else {"structured_output": spec}."""
        return {} if self.structured_output is None else {"structured_output": self.structured_output}

    def _call(self, images1: List[str], images2: List[str]) -> Tuple[str, Optional[dict]]:
        """The VLM's text and, when it was cut at max_tokens under "partial", the truncation record."""
        # TRUNCATION IS TOLERABLE IFF ONLY A PREFIX OF THE OUTPUT IS CONSUMED. describe() takes
        # parse_bullet_list(out)[:hypotheses_per_region], so when that cap is set the tail of the
        # output is never read and a cut there cannot change a result (the line the cut went through
        # is dropped, see parse_bullet_list); raising there would abort a sweep over a tail that is
        # discarded anyway. Without the cap the whole list is the result and a cut list is a wrong
        # list, so "raise" stays. on_truncation is a client-side handling flag, not part of the
        # request payload, so it changes no cache key.
        mode = "partial" if self.hypotheses_per_region else "raise"
        sink: List[dict] = []
        out = get_vlm_output(images1, self.prompt1, self.model, self.vlm_hostname, images2=images2, prompt2=self.prompt2,
                             system_prompt=self.system_prompt, prompt3=self.prompt3, greedy=True,
                             on_truncation=mode, truncation_sink=sink, **self.budget_kwargs(), **self.grammar_kwargs())
        return out, (sink[-1] if sink else None)

    def budget_kwargs(self) -> dict:
        """{} when no budget is set (no max_tokens in the request), else {"max_tokens": n}."""
        return {} if self.max_tokens is None else {"max_tokens": self.max_tokens}

    def describe(self, regions, dataset1, dataset2, rng, reference_override=None):
        # 1) all sampling first, sequentially, from the run rng (deterministic); 2) VLM calls in threads.
        jobs = [(r, *sample_region_images(r, dataset1, dataset2, self.num_images_per_side, self.weighted_sampling,
                                          self.target_sampling, rng,
                                          None if reference_override is None else reference_override[r.region_id])) for r in regions]
        with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            outputs = list(ex.map(lambda j: self._call(j[1], j[2]), jobs))
        descs = []
        for (r, t_paths, r_paths), (out, trunc) in zip(jobs, outputs):
            hyps = parse_bullet_list(out, truncated=trunc is not None)
            if self.hypotheses_per_region:
                n = int(self.hypotheses_per_region)
                hyps = hyps[:n]
                if trunc is not None and len(hyps) < n:
                    # The runaway began before the list reached the n items the prompt asks for, so
                    # this region contributes fewer candidates than the others. Same marker as the
                    # proposer's (components/proposer.py), so a log scan counts both.
                    logging.warning(
                        f"TRUNCATED HYPOTHESIS LIST SHORT OF TARGET: region {r.region_id}: kept {len(hyps)} of the {n} "
                        f"hypotheses asked for (hypotheses_per_region={n}); the runaway began before the list was "
                        f"complete ({trunc['chars']} chars, finish_reason={trunc['finish_reason']!r}). "
                        f"HEAD: {out[:220].replace(chr(10), ' / ')!r} TAIL: {out[-220:].replace(chr(10), ' / ')!r}"
                    )
            descs.append(RegionDescription(region_id=r.region_id, hypotheses=hyps, describer=self.name, target_paths=t_paths,
                                           reference_paths=r_paths, raw_output=out,
                                           prompt_info={"system_prompt": self.system_prompt, "prompt1": self.prompt1,
                                                        "prompt2": self.prompt2, "prompt3": self.prompt3, "model": self.model}))
        return descs


def make_describer(description_cfg: dict, *, model: str, vlm_hostname: str, prompts: dict) -> RegionDescriber:
    """`prompts` = resolved prompt strings {prompt1, prompt2, prompt3, system_prompt}. Only `image_vlm` is registered."""
    cfg = dict(description_cfg)
    method = cfg.get("method", "image_vlm")
    cls = DESCRIBERS.get(method)
    common = dict(num_images_per_side=cfg.get("num_images_per_side", 20), weighted_sampling=cfg.get("weighted_sampling", True),
                  target_sampling=cfg.get("target_sampling", "random"), hypotheses_per_region=cfg.get("hypotheses_per_region", 5))
    iv = dict(cfg.get("image_vlm") or {})
    return cls(model=model, vlm_hostname=vlm_hostname, prompt1=prompts["prompt1"], prompt2=prompts["prompt2"],
               prompt3=prompts["prompt3"], system_prompt=prompts["system_prompt"], max_workers=iv.get("max_workers", 8),
               max_tokens=iv.get("max_tokens"), structured_output=iv.get("structured_output", "auto"), **common)
