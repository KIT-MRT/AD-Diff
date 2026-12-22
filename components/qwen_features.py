"""Qwen visual-token features for the feature-based proposers (components/proposer.py: VLMQwenFeatureEmbedsProposer,
VLMQwenFeatureFullSetProposer).

    bundle = get_bundle("Qwen/Qwen3.8-27B", device="cuda", torch_dtype="bfloat16", local_files_only=True)
    ext = QwenVisualFeatureExtractor(bundle, transform=square_transform(256, "center_crop"))
    feats = ext.features(paths)              # (B, T, H) per-image post-merger visual tokens
    total, n = ext.feature_sum(paths)        # (T, H) float64 sum over the images, streamed batch by batch
    means = ext.token_means(paths)           # (B, H) float32 = mean over the T tokens -> one vector per image

What "visual features" means here: the vision tower's `pooler_output`, i.e. its output after the patch merger -- the
exact tensors the language model consumes for the image placeholder tokens (hidden size = LM hidden size). That is
what makes feature arithmetic + `image_embeds` decoding possible. The decoding itself runs on the VLM server.

Vision-only loading: instantiate the checkpoint's vision model class from `config.vision_config` and load only the
`model.visual.*` tensors from the safetensors shard(s) named in the checkpoint index (strict) -- ~0.46 B parameters for
Qwen3.8 instead of the whole model, so the features can be computed next to the vLLM containers.

Preprocessing: fixed-size images (square_transform) so every image yields the same T and the per-image token grids can
be averaged; the processor normalises with the model's own image mean/std.
"""
import json
import logging
import threading
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Union

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoConfig, AutoProcessor


def square_transform(size: int, resize: str = "center_crop", fill=(128, 128, 128)) -> Callable[[Image.Image], Image.Image]:
    """A fixed `size` x `size` image, so every image yields the same visual-token grid and grids can be averaged.
    `center_crop`: shorter side to `size` (bicubic), centre crop.
    `letterbox`: the longer side to `size` (bicubic), centred on a `fill` canvas (128 grey = 0 under Qwen's 0.5/0.5
    normalisation), so the whole object stays in view."""
    size = int(size)
    if resize == "center_crop":
        return T.Compose([T.Resize(size, interpolation=InterpolationMode.BICUBIC), T.CenterCrop((size, size))])
    if resize != "letterbox":
        raise ValueError(f"resize must be center_crop or letterbox, got {resize!r}")

    def _letterbox(im: Image.Image) -> Image.Image:
        w, h = im.size
        s = size / max(w, h)
        nw, nh = max(1, round(w * s)), max(1, round(h * s))
        canvas = Image.new("RGB", (size, size), tuple(int(c) for c in fill))
        canvas.paste(im.resize((nw, nh), Image.BICUBIC), ((size - nw) // 2, (size - nh) // 2))
        return canvas
    return _letterbox


def checkpoint_revision(model_id: str, revision: Optional[str] = None, local_files_only: bool = True) -> str:
    """The commit hash of the checkpoint snapshot `model_id` resolves to (the directory name of the cached snapshot),
    so a cache key names the exact weights its features came from."""
    from huggingface_hub import hf_hub_download
    cfg = hf_hub_download(model_id, "config.json", revision=revision, local_files_only=local_files_only)
    return Path(cfg).parent.name


def _load_rgb(path: Union[str, Path]) -> Image.Image:
    with Image.open(path) as im:
        im = im.convert("RGB")
        im.load()
        return im


def _vision_model_class(model_type: str):
    if model_type == "qwen3_5":
        # Qwen3.8-27B (Qwen3_5ForConditionalGeneration). Its tower is Qwen3_5VisionModel: 27 blocks, 1152 -> merged
        # 5120-d tokens, NO deepstack levels, so pooler_output is exactly what the LM reads in the image slots.
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel
        return Qwen3_5VisionModel
    raise ValueError(f"unsupported model_type {model_type!r} for vision-only loading (expected qwen3_5)")


def visual_state_dict_from_checkpoint(model_id: str, revision: Optional[str] = None, prefix: str = "model.visual.",
                                      local_files_only: bool = False) -> dict:
    """Load only the tensors under `prefix` from a (sharded) safetensors checkpoint on the HF hub / cache."""
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    try:
        idx_path = hf_hub_download(model_id, "model.safetensors.index.json", revision=revision, local_files_only=local_files_only)
        weight_map = json.load(open(idx_path))["weight_map"]
        shards = sorted({fn for k, fn in weight_map.items() if k.startswith(prefix)})
        if not shards:
            raise RuntimeError(f"no tensors with prefix {prefix!r} in the checkpoint index of {model_id}")
    except Exception as e:  # single-file checkpoint without an index
        if "index.json" not in str(e) and not isinstance(e, RuntimeError):
            raise
        shards = ["model.safetensors"]
    state = {}
    for fn in shards:
        path = hf_hub_download(model_id, fn, revision=revision, local_files_only=local_files_only)
        with safe_open(path, framework="pt") as f:
            for k in f.keys():
                if k.startswith(prefix):
                    state[k[len(prefix):]] = f.get_tensor(k)
    if not state:
        raise RuntimeError(f"no tensors with prefix {prefix!r} found in {shards} of {model_id}")
    return state


class QwenVLBundle:
    """Processor + config + the standalone vision tower of a Qwen VLM checkpoint."""

    def __init__(self, model_id: str, *, torch_dtype: Union[str, torch.dtype] = "auto", device: str = "cuda",
                 revision: Optional[str] = None, local_files_only: bool = False):
        self.model_id, self.revision = model_id, revision
        self.config = AutoConfig.from_pretrained(model_id, revision=revision, local_files_only=local_files_only)
        self.processor = self.make_processor(model_id, revision=revision, local_files_only=local_files_only)
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"QwenVLBundle: device={device!r} but CUDA is not available")
        dt = torch_dtype
        if dt == "auto":
            dt = getattr(self.config, "dtype", None) or getattr(self.config, "torch_dtype", None) or torch.bfloat16
        if isinstance(dt, str):
            dt = getattr(torch, dt)
        cls = _vision_model_class(self.config.model_type)
        self.visual = cls(self.config.vision_config)
        state = visual_state_dict_from_checkpoint(model_id, revision=revision, local_files_only=local_files_only)
        self.visual.load_state_dict(state, strict=True)
        self.visual = self.visual.to(device=device, dtype=dt).eval()
        logging.info(f"QwenVLBundle: loaded vision tower of {model_id} only ({sum(p.numel() for p in self.visual.parameters()) / 1e6:.0f}M params, {dt}) on {device}")

    @staticmethod
    def make_processor(model_id: str, revision: Optional[str] = None, local_files_only: bool = False):
        processor = AutoProcessor.from_pretrained(model_id, revision=revision, local_files_only=local_files_only)
        ip = processor.image_processor
        ip.do_resize = False          # images are pre-sized by the caller's transform (fixed T per image)
        ip.do_convert_rgb = False
        ip.do_rescale = True
        ip.do_normalize = True
        return processor

    @property
    def spatial_merge_size(self) -> int:
        return int(self.config.vision_config.spatial_merge_size)

    @property
    def vision_device(self):
        return next(self.visual.parameters()).device

    @property
    def vision_dtype(self):
        return next(self.visual.parameters()).dtype

    def release(self) -> None:
        self.visual = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# One loaded bundle per process and constructor arguments: a proposer is built per config, and a sweep process serves
# many configs, so reloading the tower for each would be pure waste. The key is every constructor argument, so a
# different model, device or dtype gets its own bundle; a released bundle (release(): visual None) is rebuilt.
# Thread-safe.
_BUNDLES: Dict[tuple, "QwenVLBundle"] = {}
_BUNDLES_LOCK = threading.Lock()


def get_bundle(model_id: str, **kwargs) -> "QwenVLBundle":
    """The process's QwenVLBundle for (model_id, kwargs): loaded on the first call, reused afterwards."""
    key = (model_id, tuple(sorted((k, repr(v)) for k, v in kwargs.items())))
    with _BUNDLES_LOCK:
        b = _BUNDLES.get(key)
        if b is not None and getattr(b, "visual", None) is not None:
            logging.info(f"QwenVLBundle: reusing the loaded {model_id} of this process ({time.time() - b.loaded_at:.0f} s old)")
            return b
        t0 = time.time()
        b = QwenVLBundle(model_id, **kwargs)
        b.loaded_at = time.time()
        logging.info(f"QwenVLBundle: loaded {model_id} in {b.loaded_at - t0:.0f} s; kept for the next config of this process")
        _BUNDLES[key] = b
        return b


class QwenVisualFeatureExtractor:
    def __init__(self, bundle: QwenVLBundle, transform: Callable[[Image.Image], Image.Image], batch_size: int = 32, num_workers: int = 4):
        self.bundle, self.transform = bundle, transform
        self.batch_size, self.num_workers = int(batch_size), int(num_workers)

    @torch.inference_mode()
    def _features_for_pil(self, images: List[Image.Image]) -> torch.Tensor:
        """(B, T, H) float32 on CPU for a list of already-transformed PIL images."""
        b = self.bundle
        batch = b.processor.image_processor(images=images, return_tensors="pt")
        pixel_values = batch["pixel_values"].to(device=b.vision_device, dtype=b.vision_dtype)
        grid = batch["image_grid_thw"].to(device=b.vision_device)
        out = b.visual(pixel_values, grid_thw=grid, return_dict=True)
        split = (grid.prod(-1) // b.spatial_merge_size ** 2).tolist()
        feats = list(torch.split(out.pooler_output, split))
        f = torch.stack(feats, dim=0)          # (B, T, H) -- equal T because all images share the fixed size
        return f.float().cpu()

    def _load_batches(self, paths: Sequence[str]):
        if self.num_workers > 0 and len(paths) > self.batch_size:
            from torch.utils.data import DataLoader, Dataset
            transform = self.transform

            class _DS(Dataset):
                def __len__(self):
                    return len(paths)

                def __getitem__(self, i):
                    return transform(_load_rgb(paths[i]))

            for imgs in DataLoader(_DS(), batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers, collate_fn=lambda x: x):
                yield imgs
        else:
            for start in range(0, len(paths), self.batch_size):
                yield [self.transform(_load_rgb(p)) for p in paths[start:start + self.batch_size]]

    def features(self, paths: Sequence[str]) -> torch.Tensor:
        parts = [self._features_for_pil(imgs) for imgs in self._load_batches(list(paths))]
        if not parts:
            raise ValueError("features(): no images")
        return torch.cat(parts, dim=0)

    def feature_sum(self, paths: Sequence[str], token_means: Optional[list] = None):
        """(sum over the images of their (T, H) token grids, float64, and the image count), one batch at a time, so a set
        of any size needs one batch of grids in memory (`features()` holds (n, T, H) float32: 1.3 MB per Qwen3.8 image).
        `token_means`, a list, receives each batch's per-image token averages ((b, H) float32, the rows `token_means()`
        gives) in path order -- the null test's input at no extra tower pass."""
        total, n = None, 0
        for imgs in self._load_batches(list(paths)):
            f32 = self._features_for_pil(imgs)
            if token_means is not None:
                token_means.append(f32.mean(dim=1).numpy().astype(np.float32))
            f = f32.double()
            s = f.sum(dim=0)
            total = s if total is None else total + s
            n += f.shape[0]
        if total is None:
            raise ValueError("feature_sum(): no images")
        return total, n

    def token_means(self, paths: Sequence[str]) -> np.ndarray:
        """One vector per image, the mean over its T visual tokens ((n, H) float32), streamed one batch at a time (holding
        every grid at once would take 260 GB for 200,000 Qwen3.8 images)."""
        parts = [self._features_for_pil(imgs).mean(dim=1).numpy().astype(np.float32) for imgs in self._load_batches(list(paths))]
        if not parts:
            raise ValueError("token_means(): no images")
        return np.concatenate(parts, axis=0)
