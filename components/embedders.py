"""Image embedders: one vector per image, computed in batches on the GPU (the HypotheSAEs image tier's inputs).

    emb = make_embedder(embedding_cfg)                         # from the `proposer.embedding:` block
    emb.cache_id            # dict of everything that determines the numbers -> part of the cache key
    for sl, vecs in emb.embed_batches(paths): ...              # (len(batch), d) float32, in path order
    vecs = emb.embed(paths)                                    # convenience, concatenates

Backends (registry names, `embedding.method`):
  dinov3_hub         DINOv3 ViT-B/16 or ViT-L/16 from Meta's own code (local checkout + local weights), optionally
                     through the dino.txt vision head (DINOv3HubEmbedder)

Preprocessing (PreprocSpec): benchmark patches are small and strongly non-square (pedestrians ~2.4:1),
so the default is `letterbox`: pad to a square with the model's mean colour, then resize to 224 --
keeps the whole object. `center_crop` (resize shorter side + crop) and `stretch` (non-aspect-preserving
resize) are selectable; the spec is part of the cache key.

Local backends run on `device` (default cuda) and FAIL LOUDLY when CUDA is requested but unavailable --
no silent CPU fallback, which would make a mis-sized job look like a hung sweep. Image decode errors raise
with the offending path (fail fast).
"""
import dataclasses
import logging
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterator, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from components.registry import EMBEDDERS

_RESIZE_MODES = ("letterbox", "center_crop", "stretch")
_PAD_FILLS = ("mean", "black")


@dataclass(frozen=True)
class PreprocSpec:
    resize: str = "letterbox"
    size: int = 224
    pad_fill: str = "mean"

    def __post_init__(self):
        if self.resize not in _RESIZE_MODES:
            raise ValueError(f"embedding.preprocessing.resize must be one of {_RESIZE_MODES}, got {self.resize!r}")
        if self.pad_fill not in _PAD_FILLS:
            raise ValueError(f"embedding.preprocessing.pad_fill must be one of {_PAD_FILLS}, got {self.pad_fill!r}")
        if int(self.size) <= 0:
            raise ValueError("embedding.preprocessing.size must be > 0")

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "PreprocSpec":
        d = dict(d or {})
        unknown = set(d) - {f.name for f in dataclasses.fields(cls)}
        if unknown:
            raise ValueError(f"embedding.preprocessing: unknown keys {sorted(unknown)}")
        return cls(**d)

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)


def letterbox(img: Image.Image, size: int, fill_rgb: Tuple[int, int, int]) -> Image.Image:
    """Pad `img` to a square canvas (object centred, filled with `fill_rgb`), then resize to size x size."""
    w, h = img.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), fill_rgb)
    canvas.paste(img, ((side - w) // 2, (side - h) // 2))
    return canvas.resize((size, size), Image.BICUBIC)


def preprocess_pil(img: Image.Image, spec: PreprocSpec, fill_rgb: Tuple[int, int, int]) -> Image.Image:
    img = img.convert("RGB")
    if spec.resize == "letterbox":
        return letterbox(img, spec.size, fill_rgb)
    if spec.resize == "stretch":
        return img.resize((spec.size, spec.size), Image.BICUBIC)
    # center_crop: resize shorter side to `size`, crop the centre square
    w, h = img.size
    scale = spec.size / min(w, h)
    nw, nh = max(spec.size, round(w * scale)), max(spec.size, round(h * scale))
    img = img.resize((nw, nh), Image.BICUBIC)
    left, top = (nw - spec.size) // 2, (nh - spec.size) // 2
    return img.crop((left, top, left + spec.size, top + spec.size))


def load_image(path: str) -> Image.Image:
    try:
        with Image.open(path) as im:
            im.load()
            return im.convert("RGB")
    except Exception as e:  # noqa: BLE001 -- re-raise with the path, fail fast
        raise RuntimeError(f"cannot read image {path!r}: {e}") from e


def require_cuda(device: str, what: str) -> None:
    if str(device).startswith("cuda"):
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError(f"{what}: device={device!r} requested but torch.cuda.is_available() is False "
                               f"(set CUDA_VISIBLE_DEVICES to a free GPU, or embedding.device: cpu for tiny tests)")


class ImageEmbedder(ABC):
    name: str = "abstract"
    dim: Optional[int] = None

    @property
    @abstractmethod
    def cache_id(self) -> dict:
        """Everything that determines the output vector for a given image (model, revision, pooling,
        preprocessing, compute dtype, ...). Part of the embedding-cache key; must be JSON-serialisable."""

    def load(self) -> None:
        """Lazy model construction. Called by embed_batches on first use."""

    @abstractmethod
    def embed_batches(self, paths: Sequence[str]) -> Iterator[Tuple[slice, np.ndarray]]:
        """Yield (slice into `paths`, (len, d) float32) in order."""

    def embed(self, paths: Sequence[str]) -> np.ndarray:
        parts = [v for _, v in self.embed_batches(paths)]
        if not parts:
            return np.zeros((0, self.dim or 0), dtype=np.float32)
        return np.concatenate(parts, axis=0)

    def release(self) -> None:
        """Drop model weights and free GPU memory."""


# ---------------------------------------------------------------------------------------------------
# DINOv3 from Meta's own code (torch.hub layout, local checkout + local weights), incl. dino.txt
# ---------------------------------------------------------------------------------------------------

# The DINOv3 directory: repo/ (a checkout of https://github.com/facebookresearch/dinov3) + weights/ (the checkpoint files
# named below). Set by embedding.dinov3.dir or $AD_DIFF_DINOV3_DIR; there is no default location.
DINOV3_DIR_ENV = "AD_DIFF_DINOV3_DIR"
_DINOV3_BACKBONES = {   # model -> (builder name in dinov3.hub.backbones, checkpoint file, patch size, width)
    "dinov3_vitb16": ("dinov3_vitb16", "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth", 16, 768),
    "dinov3_vitl16": ("dinov3_vitl16", "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth", 16, 1024),
}
_DINOTXT_HEAD = "dinov3_vitl16_dinotxt_vision_head_and_text_encoder-a442d8f5.pth"
_DINOV3_TOKENS = ("backbone", "dinotxt_head")
_IMAGENET_MEAN, _IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)   # dinov3/data/transforms.py, LVD-1689M weights


def _dinov3_dinotxt_config():
    """dino.txt's vision/text config, copied from dinov3/hub/dinotxt.py (pinned checkout 6876159a) -- built here so the
    image side needs neither the tokenizer (ftfy) nor torch.hub's copy-to-cache download path."""
    import math
    from dinov3.eval.text.dinotxt_model import DINOTxtConfig
    return DINOTxtConfig(
        embed_dim=2048, vision_model_freeze_backbone=True, vision_model_train_img_size=224, vision_model_use_class_token=True,
        vision_model_use_patch_tokens=True, vision_model_num_head_blocks=2, vision_model_head_blocks_drop_path=0.3,
        vision_model_use_linear_projection=False, vision_model_patch_tokens_pooler_type="mean", vision_model_patch_token_layer=1,
        text_model_freeze_backbone=False, text_model_num_head_blocks=0, text_model_head_blocks_is_causal=False,
        text_model_head_blocks_drop_prob=0.0, text_model_tokens_pooler_type="argmax", text_model_use_linear_projection=True,
        init_logit_scale=math.log(1 / 0.07), init_logit_bias=None, freeze_logit_scale=False)


@EMBEDDERS.register("dinov3_hub")
class DINOv3HubEmbedder(ImageEmbedder):
    """DINOv3 ViT-B/16 or ViT-L/16 (LVD-1689M) loaded from Meta's code, optionally through dino.txt's vision head.

    embedding.dinov3: {dir: <dir with repo/ and weights/; null = $AD_DIFF_DINOV3_DIR>,
                       tokens: backbone | dinotxt_head}
      backbone      the backbone's last-layer patch tokens after its final norm (get_intermediate_layers(n=1), the
                    same tensor dino.txt feeds its head) -- plain DINOv3, D = 768 / 1024
      dinotxt_head  dino.txt's patch tokens: the backbone tokens through its 2 head blocks + LayerNorm (ViT-L/16 only,
                    D = 1024), trained so that their MEAN aligns with text (no per-patch supervision)
    Patch tokens come back in row-major grid order (B, (size/16)^2, D), CLS and the 4 storage/register tokens already
    split off (patch_and_cls). Pixels: our letterbox / stretch / center_crop to `size`, then ImageNet mean/std. Weights
    are read from local files with strict key checks (Meta's hub loader uses strict=False for the dino.txt head) --
    missing files fail fast.
    Image-level pooling (embed_batches): cls (the backbone's / head's CLS) | mean (mean of the patch tokens) |
    dinotxt (dinotxt_head only): dino.txt's own text-aligned image embedding, VisionTower.forward =
    what DINOTxt.encode_image(normalize=False) returns: concat(head CLS, mean of head patch tokens), 2048-d, both halves
    after the head's final LayerNorm, no projection (use_linear_projection False). L2 normalisation, if any, is ours."""
    name = "dinov3_hub"

    def __init__(self, model: str = "dinov3_vitl16", revision: Optional[str] = None, pooling: str = "cls",
                 preprocessing: Optional[dict] = None, batch_size: int = 128, num_workers: int = 8, device: str = "cuda",
                 dtype: str = "bfloat16", dinov3: Optional[dict] = None, **_ignored_backend_keys):
        if model not in _DINOV3_BACKBONES:
            raise ValueError(f"embedding.model for dinov3_hub must be one of {sorted(_DINOV3_BACKBONES)}, got {model!r}")
        if revision is not None:
            raise ValueError("embedding.revision does not apply to dinov3_hub (the checkout and checkpoint files pin it)")
        if pooling not in ("cls", "mean", "dinotxt"):
            raise ValueError(f"embedding.pooling for dinov3_hub must be cls | mean | dinotxt, got {pooling!r}")
        if dtype not in ("float16", "bfloat16", "float32"):
            raise ValueError(f"embedding.dtype must be float16|bfloat16|float32, got {dtype!r}")
        d3 = dict(dinov3 or {})
        self.tokens = d3.get("tokens", "backbone")
        if self.tokens not in _DINOV3_TOKENS:
            raise ValueError(f"embedding.dinov3.tokens must be one of {_DINOV3_TOKENS}, got {self.tokens!r}")
        if self.tokens == "dinotxt_head" and model != "dinov3_vitl16":
            raise ValueError("embedding.dinov3.tokens: dinotxt_head exists for dinov3_vitl16 only")
        if pooling == "dinotxt" and self.tokens != "dinotxt_head":
            raise ValueError("embedding.pooling: dinotxt needs embedding.dinov3.tokens: dinotxt_head")
        self.base_dir = d3.get("dir") or os.environ.get(DINOV3_DIR_ENV) or None
        self.model_id, self.pooling = model, pooling
        builder, ckpt, self.patch_size, self.width = _DINOV3_BACKBONES[model]
        self._builder = builder
        self.weight_files = [ckpt] + ([_DINOTXT_HEAD] if self.tokens == "dinotxt_head" else [])
        self.spec = PreprocSpec.from_dict(preprocessing)
        self.batch_size, self.num_workers, self.device, self.dtype_name = int(batch_size), int(num_workers), device, dtype
        self._mean, self._std = _IMAGENET_MEAN, _IMAGENET_STD
        self._backbone = None
        self._head = None          # dino.txt VisionTower (backbone + head) when tokens == dinotxt_head
        self.repo_commit = None

    def _paths(self):
        if not self.base_dir:
            raise FileNotFoundError(f"dinov3_hub: no DINOv3 directory -- set embedding.dinov3.dir or ${DINOV3_DIR_ENV} to a "
                                    f"directory with repo/ (a checkout of facebookresearch/dinov3) and weights/ "
                                    f"({', '.join(self.weight_files)})")
        repo, wdir = os.path.join(self.base_dir, "repo"), os.path.join(self.base_dir, "weights")
        missing = [p for p in [repo] + [os.path.join(wdir, f) for f in self.weight_files] if not os.path.exists(p)]
        if missing:
            raise FileNotFoundError(f"dinov3_hub: missing {missing} -- the DINOv3 checkout / checkpoints are expected under "
                                    f"{self.base_dir} (embedding.dinov3.dir or ${DINOV3_DIR_ENV})")
        return repo, wdir

    def _commit(self, repo: str) -> str:
        import subprocess
        try:
            return subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        except Exception as e:  # noqa: BLE001 -- the commit is part of the identity: no commit, no embedder
            raise RuntimeError(f"dinov3_hub: cannot read the git commit of {repo}: {e}") from e

    @property
    def cache_id(self) -> dict:
        if self.repo_commit is None:
            self.repo_commit = self._commit(self._paths()[0])
        return {"method": self.name, "model": self.model_id, "tokens": self.tokens, "pooling": self.pooling,
                "weights": list(self.weight_files), "repo_commit": self.repo_commit,
                "preprocessing": self.spec.as_dict(), "dtype": self.dtype_name}

    @property
    def compute_dtype(self):
        import torch
        return {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[self.dtype_name]

    def load(self) -> None:
        if self._backbone is not None:
            return
        import sys
        import torch
        repo, wdir = self._paths()
        self.repo_commit = self._commit(repo)
        if self.device != "cpu":
            require_cuda(self.device, f"embedding.method dinov3_hub ({self.model_id})")
        if repo not in sys.path:
            sys.path.insert(0, repo)
        import dinov3.hub.backbones as hb
        backbone = getattr(hb, self._builder)(pretrained=False)
        sd = torch.load(os.path.join(wdir, self.weight_files[0]), map_location="cpu", weights_only=True)
        backbone.load_state_dict(sd, strict=True)
        if self.tokens == "dinotxt_head":
            from dinov3.eval.text.dinotxt_model import DINOTxt
            from dinov3.eval.text.text_transformer import TextTransformer
            text = TextTransformer(context_length=77, vocab_size=49408, dim=1280, num_heads=20, num_layers=24, ffn_ratio=4,
                                   is_causal=True, ls_init_value=None, dropout_prob=0.0)
            m = DINOTxt(model_config=_dinov3_dinotxt_config(), vision_backbone=backbone, text_backbone=text)
            m.visual_model.backbone = backbone
            head_sd = torch.load(os.path.join(wdir, self.weight_files[1]), map_location="cpu", weights_only=True)
            res = m.load_state_dict(head_sd, strict=False)
            bad_missing = [k for k in res.missing_keys if not k.startswith("visual_model.backbone.")]
            if bad_missing or res.unexpected_keys:
                raise RuntimeError(f"dinov3_hub: dino.txt head checkpoint does not fit the model -- missing {bad_missing[:8]}, "
                                   f"unexpected {list(res.unexpected_keys)[:8]}")
            self._head = m.visual_model.to(self.device, dtype=self.compute_dtype).eval()
            del m, text            # the text tower is not needed for image tokens
            self._backbone = self._head.backbone
        else:
            self._backbone = backbone.to(self.device, dtype=self.compute_dtype).eval()
        self.dim = 2 * int(self.width) if self.pooling == "dinotxt" else int(self.width)
        logging.info(f"dinov3_hub: loaded {self.model_id} ({self.tokens}, {self.dtype_name}, commit {self.repo_commit[:8]}) "
                     f"on {self.device}; dim={self.dim}")

    def patch_and_cls(self, x):
        """(B, 3, H, W) normalised pixels on device -> (patch tokens (B, N, D), cls (B, D)), N = (H/16)*(W/16), row-major."""
        if self._head is not None:
            cls, patch, _ = self._head.get_class_and_patch_tokens(x)
            return patch, cls
        (patch, cls), = self._backbone.get_intermediate_layers(x, n=1, return_class_token=True)
        return patch, cls

    def _fill_rgb(self) -> Tuple[int, int, int]:
        return (0, 0, 0) if self.spec.pad_fill == "black" else tuple(int(round(255 * m)) for m in self._mean)

    def _make_loader(self, paths: Sequence[str]):
        from torch.utils.data import DataLoader, Dataset
        import torchvision.transforms as T

        spec, fill = self.spec, self._fill_rgb()
        to_tensor = T.Compose([T.ToTensor(), T.Normalize(self._mean, self._std)])

        class _DS(Dataset):
            def __len__(self):
                return len(paths)

            def __getitem__(self, i):
                return to_tensor(preprocess_pil(load_image(paths[i]), spec, fill)), i

        return DataLoader(_DS(), batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers,
                          pin_memory=str(self.device).startswith("cuda"), drop_last=False)

    def embed_batches(self, paths: Sequence[str]) -> Iterator[Tuple[slice, np.ndarray]]:
        if len(paths) == 0:
            return
        self.load()
        import torch
        start = 0
        with torch.inference_mode():
            for batch, idx in self._make_loader(paths):
                idx = idx.numpy()
                assert idx[0] == start and idx[-1] == start + len(idx) - 1, "DataLoader must preserve order"
                x = batch.to(self.device, non_blocking=True).to(self.compute_dtype)
                if self.pooling == "dinotxt":
                    v = self._head(x)[0]                      # VisionTower.forward: DINOTxt.encode_image's path
                else:
                    patch, cls = self.patch_and_cls(x)
                    v = cls if self.pooling == "cls" else patch.mean(dim=1)
                yield slice(start, start + len(idx)), v.float().cpu().numpy().astype(np.float32)
                start += len(idx)

    def release(self) -> None:
        if self._backbone is not None:
            import torch
            self._backbone = self._head = None
            if str(self.device).startswith("cuda"):
                torch.cuda.empty_cache()


# ---------------------------------------------------------------------------------------------------

def make_embedder(embedding_cfg: dict, clip_hostname: Optional[str] = None) -> ImageEmbedder:
    """The embedder an `embedding:` block names (`method`, then the backend's own keys; keys a backend does not take are
    ignored). `clip_hostname` is accepted for callers that pass it; no registered backend talks to a server."""
    cfg = dict(embedding_cfg)
    if "method" not in cfg:
        raise ValueError(f"embedding.method is required (one of {EMBEDDERS.names()})")
    method = cfg.pop("method")
    cls = EMBEDDERS.get(method)
    return cls(**cfg)
