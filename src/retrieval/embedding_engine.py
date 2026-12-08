
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def load_embedding_model() -> SentenceTransformer:
    """
    Load and cache the sentence embedding model.

    The model is downloaded the first time it is used.
    Later runs reuse the local Hugging Face cache.
    """
    return SentenceTransformer(
        MODEL_NAME,
        device="cpu"
    )


def generate_embeddings(
    texts: list[str],
    batch_size: int = 32
) -> np.ndarray:
    """Convert a list of text passages into normalized vectors."""

    if not texts:
        return np.empty((0, 384), dtype=np.float32)

    model = load_embedding_model()

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return np.asarray(embeddings, dtype=np.float32)


def generate_query_embedding(query: str) -> np.ndarray:
    """Generate an embedding for a user's search question."""

    if not query or not query.strip():
        raise ValueError("Search question cannot be empty.")

    model = load_embedding_model()

    embedding = model.encode(
        [query.strip()],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return np.asarray(embedding, dtype=np.float32)


def get_embedding_model_info() -> dict:
    """Return model information for the dashboard."""

    return {
        "model_name": MODEL_NAME,
        "embedding_dimensions": 384,
        "device": "CPU",
        "normalization": "L2 normalized"
    }
