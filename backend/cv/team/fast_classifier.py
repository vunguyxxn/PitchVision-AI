"""Fast deterministic team classifier using SigLIP FP16 + L2-normalized PCA + KMeans."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

LOG = logging.getLogger(__name__)


def _l2_normalize(embeddings: np.ndarray) -> np.ndarray:
    arr = np.asarray(embeddings, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D embeddings, got shape {arr.shape}")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-8)


class FastTeamClassifier:
    """Team classifier replacing CPU UMAP with L2-normalized PCA + deterministic KMeans."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        device: str = "cpu",
        half: bool = False,
        batch_size: int = 32,
        n_components: int = 8,
    ) -> None:
        self.model_path = str(model_path) if model_path is not None else None
        self.device = device
        self.use_half = bool(half and str(device).startswith("cuda"))
        self.batch_size = max(1, int(batch_size))
        self.n_components = max(1, int(n_components))

        self.features_model: Any | None = None
        self.processor: Any | None = None
        self.pca: PCA | None = None
        self.kmeans: KMeans | None = None
        self._fitted = False

        if self.model_path is not None:
            self._load_siglip(self.model_path)

    def _load_siglip(self, model_path: str) -> None:
        import torch
        from transformers import AutoProcessor, SiglipVisionModel

        LOG.info(
            "Loading FastTeamClassifier SigLIP on %s (half=%s): %s",
            self.device,
            self.use_half,
            Path(model_path).name,
        )
        model = SiglipVisionModel.from_pretrained(model_path)
        if self.use_half:
            model = model.to(device=self.device, dtype=torch.float16)
        else:
            model = model.to(self.device)
        model.eval()
        self.features_model = model
        self.processor = AutoProcessor.from_pretrained(model_path)

    def extract_features(self, crops: list[np.ndarray]) -> np.ndarray:
        if not crops:
            return np.empty((0, 0), dtype=np.float32)
        if self.features_model is None or self.processor is None:
            raise RuntimeError("SigLIP model is not loaded; pass model_path to FastTeamClassifier.")

        import supervision as sv
        import torch

        pil_crops = [sv.cv2_to_pillow(crop) for crop in crops]
        chunks: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(pil_crops), self.batch_size):
                batch = pil_crops[start : start + self.batch_size]
                inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
                if self.use_half:
                    inputs = {
                        k: v.half() if torch.is_floating_point(v) else v
                        for k, v in inputs.items()
                    }
                outputs = self.features_model(**inputs)
                emb = torch.mean(outputs.last_hidden_state, dim=1).float().cpu().numpy()
                chunks.append(emb)
        return np.concatenate(chunks, axis=0)

    def fit_embeddings(self, embeddings: np.ndarray) -> None:
        normed = _l2_normalize(embeddings)
        n_samples, n_features = normed.shape
        if n_samples < 2:
            raise ValueError("Need at least 2 samples to fit FastTeamClassifier.")
        k = min(self.n_components, n_samples - 1, n_features)
        self.pca = PCA(n_components=max(1, k), random_state=42)
        reduced = self.pca.fit_transform(normed)
        self.kmeans = KMeans(n_clusters=2, n_init=10, random_state=42)
        self.kmeans.fit(reduced)
        self._fitted = True

    def predict_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        if not self._fitted or self.pca is None or self.kmeans is None:
            return np.empty((0,), dtype=int)
        if embeddings.shape[0] == 0:
            return np.empty((0,), dtype=int)
        normed = _l2_normalize(embeddings)
        reduced = self.pca.transform(normed)
        return self.kmeans.predict(reduced).astype(int)

    def fit(self, crops: list[np.ndarray]) -> None:
        if len(crops) < 2:
            return
        embeddings = self.extract_features(crops)
        self.fit_embeddings(embeddings)

    def predict(self, crops: list[np.ndarray]) -> np.ndarray:
        if not self._fitted or not crops:
            return np.empty((0,), dtype=int)
        embeddings = self.extract_features(crops)
        return self.predict_embeddings(embeddings)
