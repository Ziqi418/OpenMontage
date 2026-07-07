"""Vision embedder: provider-style alternative to clip_embedder using OpenCLIP.

This module mirrors the API of ``lib/clip_embedder`` but uses the
``open_clip_torch`` package instead of ``transformers.CLIPModel``.

Design notes
------------
- Same function signatures as clip_embedder: ``embed_images``, ``embed_texts``,
  ``pool_frames``, ``model_info``.
- Default model: OpenCLIP ViT-B-32 with OpenAI pretrained weights.
  Produces 512-d L2-normalised vectors — same dimension as the CLIP baseline,
  so downstream code does not need changes when switching providers.
- MPS support: detects cuda → mps → cpu, same logic as clip_embedder.
- Lazy-loaded single shared model instance, same as clip_embedder.

When to use this instead of clip_embedder
-----------------------------------------
- When you want ~1.5× speed improvement with the same 512-d vectors.
- When you want access to the broader OpenCLIP model zoo (ViT-L-14, EVA, etc.)
  by changing ``_MODEL_NAME`` and ``_PRETRAINED``.

When NOT to use
---------------
- When you need the exact same embeddings as an existing CLIP corpus.
  OpenCLIP and transformers-CLIP produce different embedding spaces even
  with the same architecture. Rebuild the corpus if switching providers.
- When ``open_clip_torch`` is not installed. Install with:
  ``pip install open_clip_torch``
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence, Union

import numpy as np

# Heavy deps loaded lazily inside _load()

_MODEL = None
_TOKENIZER = None
_TRANSFORM = None
_DEVICE: str = "cpu"
_DIM: int = 512  # updated after model load

_MODEL_NAME = "ViT-B-32"
_PRETRAINED = "openai"


def _load() -> None:
    """Load OpenCLIP model, tokenizer, and transform exactly once per process."""
    global _MODEL, _TOKENIZER, _TRANSFORM, _DEVICE, _DIM
    if _MODEL is not None:
        return
    import torch  # type: ignore
    import open_clip  # type: ignore

    if torch.cuda.is_available():
        _DEVICE = "cuda"
    elif torch.backends.mps.is_available():
        _DEVICE = "mps"
    else:
        _DEVICE = "cpu"

    model, _, transform = open_clip.create_model_and_transforms(
        _MODEL_NAME, pretrained=_PRETRAINED, device=_DEVICE
    )
    model.eval()
    _TOKENIZER = open_clip.get_tokenizer(_MODEL_NAME)
    _DIM = model.visual.output_dim

    _MODEL = model
    _TRANSFORM = transform


def model_info() -> dict:
    """Return metadata about the loaded model (for index provenance)."""
    return {
        "model_id": f"openclip-{_PRETRAINED}-{_MODEL_NAME}",
        "device": _DEVICE,
        "dim": _DIM,
    }


def embed_images(image_paths: Sequence[Union[str, Path]]) -> np.ndarray:
    """Embed a list of image files into a (N, dim) float32 matrix.

    Each row is L2-normalised.
    """
    if not image_paths:
        return np.zeros((0, _DIM), dtype=np.float32)

    import torch  # type: ignore
    from PIL import Image  # type: ignore

    _load()
    assert _MODEL is not None and _TRANSFORM is not None

    images = torch.stack([
        _TRANSFORM(Image.open(str(p)).convert("RGB")) for p in image_paths
    ]).to(_DEVICE)

    with torch.no_grad():
        features = _MODEL.encode_image(images)
    features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    arr = features.cpu().numpy().astype(np.float32, copy=False)

    return arr


def embed_texts(texts: Sequence[str]) -> np.ndarray:
    """Embed a list of text strings into a (N, dim) float32 matrix.

    Each row is L2-normalised.
    """
    if not texts:
        return np.zeros((0, _DIM), dtype=np.float32)

    import torch  # type: ignore

    _load()
    assert _MODEL is not None and _TOKENIZER is not None

    safe_texts = [t if t and t.strip() else "untitled" for t in texts]
    tokens = _TOKENIZER(safe_texts).to(_DEVICE)

    with torch.no_grad():
        features = _MODEL.encode_text(tokens)
    features = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return features.cpu().numpy().astype(np.float32, copy=False)


def pool_frames(frame_embeddings: np.ndarray) -> np.ndarray:
    """Average a (K, dim) stack of frame embeddings into a (dim,) vector.

    Re-normalises after the mean. This is the simplest temporal pooling
    that still respects the L2 assumption the rest of the pipeline makes.
    """
    if frame_embeddings.size == 0:
        return np.zeros(_DIM, dtype=np.float32)
    mean = frame_embeddings.mean(axis=0)
    norm = np.linalg.norm(mean)
    if norm < 1e-8:
        return np.zeros(_DIM, dtype=np.float32)
    return (mean / norm).astype(np.float32, copy=False)
