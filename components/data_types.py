"""Data structures of the per-image embedding cache (components/embedding_cache.py) and the region describers
(components/describers.py).

Conventions: all vectors are float32 numpy arrays, rows aligned with the *input order* of the image list; indices are
int64.
"""
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np


@dataclass
class EmbeddingResult:
    vectors: np.ndarray            # (N, d) float32, row i <-> ids[i] (input order, duplicates repeated)
    ids: List[str]                 # absolute image paths
    embedder_id: dict              # ImageEmbedder.cache_id -- everything that determines the numbers
    n_cache_hits: int = 0
    n_computed: int = 0
    n_stale_recomputed: int = 0


@dataclass
class Region:
    """A ranked set of target images with a pool of reference images to contrast them with (for a HypotheSAEs neuron:
    its top-activating images and the images on which it does not fire)."""
    region_id: int
    rank: int                      # 1 = highest score
    target_idx: np.ndarray         # sorted int64 into the target image list
    reference_idx: np.ndarray      # sorted unique int64 into the reference image list
    reference_multiplicity: np.ndarray  # same length as reference_idx: sampling weight of each reference image
    random_reference_idx: np.ndarray    # extra reference images always shown (disjoint), possibly empty
    score: float
    score_method: str
    per_point_scores: np.ndarray   # a score per target image (same order as target_idx), for target_sampling top_divergence
    cluster_label: int             # the caller's own label of the region (e.g. the neuron index)


@dataclass
class RegionDescription:
    region_id: int
    hypotheses: List[str]          # importance order as produced by the describer
    describer: str
    target_paths: List[str]        # images actually shown / used
    reference_paths: List[str]
    raw_output: Optional[str] = None
    prompt_info: dict = field(default_factory=dict)
