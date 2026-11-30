"""Text embedding, plus a small disk cache so the corpus is embedded only once."""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Optional, Protocol, Sequence

import numpy as np

logger = logging.getLogger(__name__)


class Embedder(Protocol):
    model_id: str

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        """Return an (n, dim) float32 array of L2-normalised vectors."""
        ...


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str, batch_size: int = 64):
        # Imported here so tests and the eval tooling don't need torch installed.
        from sentence_transformers import SentenceTransformer

        self.model_id = model_name
        self._model = SentenceTransformer(model_name)
        self._batch_size = batch_size

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            dim = self._model.get_sentence_embedding_dimension()
            return np.zeros((0, dim), dtype=np.float32)
        vectors = self._model.encode(
            list(texts),
            batch_size=self._batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,  # so dot product == cosine similarity
            show_progress_bar=False,
        )
        return vectors.astype(np.float32)


def embed_corpus(embedder: Embedder, texts: Sequence[str], cache_dir: Optional[str] = None) -> np.ndarray:
    """Embed a list of documents, reusing a cached result if the texts and model are unchanged."""
    if not cache_dir:
        return embedder.embed(texts)

    digest = hashlib.sha256()
    digest.update(embedder.model_id.encode())
    for text in texts:
        digest.update(b"\x1f" + text.encode())
    path = Path(cache_dir) / f"emb_{digest.hexdigest()[:20]}.npy"

    if path.exists():
        logger.info("Loaded %d cached embeddings from %s", len(texts), path)
        return np.load(path)

    vectors = embedder.embed(texts)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    logger.info("Embedded %d texts and cached them at %s", len(texts), path)
    return vectors
