"""The frozen BiomedCLIP encoder behind the pools."""
from __future__ import annotations

from typing import List, Protocol, Sequence, Tuple

import numpy as np

from ..config import LAYOUT, POOLS
from .retrieval import pool_regions


class Encoder(Protocol):
    name: str

    def encode_images(self, paths: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
        """-> (regions [B, grid*grid, D_token], pooled [B, D] L2-normalized)."""

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        """-> [B, D] L2-normalized."""


class BiomedCLIPEncoder:

    def __init__(self, model_name: str = POOLS.encoder, grid: int = LAYOUT.grid, image_size: int = POOLS.image_size,
                 batch_size: int = POOLS.batch_size, device: str = None):
        import open_clip
        import torch
        from torchvision import transforms

        self.torch = torch
        self.name = model_name
        self.grid = grid
        self.batch_size = batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model, preprocess = open_clip.create_model_from_pretrained(model_name, pretrained_hf=False)
        self.model = model.eval().to(self.device)
        self.tokenizer = open_clip.get_tokenizer(model_name)
        norm = next(t for t in preprocess.transforms if isinstance(t, transforms.Normalize))
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(norm.mean, norm.std),
        ])
        self.trunk = self.model.visual.trunk
        self.n_prefix = getattr(self.trunk, "num_prefix_tokens", 1)

    def encode_images(self, paths: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
        from PIL import Image

        torch = self.torch
        regions: List[np.ndarray] = []
        pooled: List[np.ndarray] = []
        for a in range(0, len(paths), self.batch_size):
            x = torch.stack([self.transform(Image.open(p).convert("RGB")) for p in paths[a : a + self.batch_size]])
            with torch.no_grad():
                x = x.to(self.device)
                tokens = self.trunk.forward_features(x)[:, self.n_prefix :]
                emb = self.model.encode_image(x, normalize=True)
            regions.append(pool_regions(tokens.float().cpu().numpy(), self.grid))
            pooled.append(emb.float().cpu().numpy())
        return np.concatenate(regions), np.concatenate(pooled)

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        torch = self.torch
        out: List[np.ndarray] = []
        for a in range(0, len(texts), self.batch_size):
            tokens = self.tokenizer(list(texts[a : a + self.batch_size])).to(self.device)
            with torch.no_grad():
                out.append(self.model.encode_text(tokens, normalize=True).float().cpu().numpy())
        return np.concatenate(out)


class LazyEncoder:

    def __init__(self, name: str, device: str = None):
        self.name, self._device, self._encoder = name, device, None

    def _get(self) -> BiomedCLIPEncoder:
        if self._encoder is None:
            self._encoder = BiomedCLIPEncoder(self.name, device=self._device)
        return self._encoder

    def encode_images(self, paths):
        return self._get().encode_images(paths)

    def encode_texts(self, texts):
        return self._get().encode_texts(texts)
