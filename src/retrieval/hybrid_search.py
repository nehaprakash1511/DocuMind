
import re
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi

from src.retrieval.embedding_engine import (
    generate_embeddings,
    generate_query_embedding
)


def tokenize(text: str) -> list[str]:
    """Convert text into lowercase searchable tokens."""
    return re.findall(r"\b\w+\b", text.lower())


def normalize_scores(scores: np.ndarray) -> np.ndarray:
    """Normalize scores to a 0–1 range."""
    scores = np.asarray(scores, dtype=np.float32)

    if scores.size == 0:
        return scores

    minimum = float(np.min(scores))
    maximum = float(np.max(scores))

    if maximum - minimum < 1e-9:
        return np.zeros_like(scores)

    return (scores - minimum) / (maximum - minimum)


class HybridRetriever:
    """
    Hybrid retrieval using:
    - Sentence Transformer semantic similarity
    - BM25 keyword relevance
    - Weighted score combination
    """

    def __init__(
        self,
        semantic_weight: float = 0.65
    ):
        if not 0 <= semantic_weight <= 1:
            raise ValueError(
                "Semantic weight must be between 0 and 1."
            )

        self.semantic_weight = semantic_weight
        self.keyword_weight = 1 - semantic_weight

        self.chunks: list[dict[str, Any]] = []
        self.embeddings: np.ndarray | None = None
        self.bm25: BM25Okapi | None = None

    def build_index(
        self,
        chunks: list[dict[str, Any]]
    ) -> None:
        """Create semantic and keyword indexes from document chunks."""

        if not chunks:
            raise ValueError(
                "No document chunks were provided for indexing."
            )

        valid_chunks = [
            chunk for chunk in chunks
            if chunk.get("text", "").strip()
        ]

        if not valid_chunks:
            raise ValueError(
                "No searchable text was found in the chunks."
            )

        self.chunks = valid_chunks

        texts = [
            chunk["text"]
            for chunk in self.chunks
        ]

        print("Creating semantic embeddings...")
        self.embeddings = generate_embeddings(texts)

        print("Creating BM25 keyword index...")
        tokenized_documents = [
            tokenize(text)
            for text in texts
        ]

        self.bm25 = BM25Okapi(tokenized_documents)

    def search(
        self,
        query: str,
        top_k: int = 5
    ) -> list[dict[str, Any]]:
        """Retrieve the most relevant document chunks."""

        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if (
            not self.chunks
            or self.embeddings is None
            or self.bm25 is None
        ):
            raise RuntimeError(
                "Search index is not ready. Build the index first."
            )

        # Semantic retrieval
        query_vector = generate_query_embedding(query)

        semantic_scores = (
            self.embeddings @ query_vector.T
        ).flatten()

        # Keyword retrieval
        query_tokens = tokenize(query)
        keyword_scores = np.asarray(
            self.bm25.get_scores(query_tokens),
            dtype=np.float32
        )

        # Normalize both retrieval score sets
        semantic_normalized = normalize_scores(
            semantic_scores
        )

        keyword_normalized = normalize_scores(
            keyword_scores
        )

        # Weighted hybrid ranking
        combined_scores = (
            self.semantic_weight * semantic_normalized
            + self.keyword_weight * keyword_normalized
        )

        ranked_indices = np.argsort(
            combined_scores
        )[::-1][:top_k]

        results = []

        for index in ranked_indices:
            result = self.chunks[int(index)].copy()

            result["semantic_score"] = round(
                float(semantic_scores[index]), 4
            )

            result["keyword_score"] = round(
                float(keyword_scores[index]), 4
            )

            result["relevance_score"] = round(
                float(combined_scores[index]), 4
            )

            results.append(result)

        return results

    def get_index_info(self) -> dict[str, Any]:
        """Return information about the current search index."""

        return {
            "indexed_chunks": len(self.chunks),
            "embedding_dimensions": (
                int(self.embeddings.shape[1])
                if self.embeddings is not None
                else 0
            ),
            "semantic_weight": self.semantic_weight,
            "keyword_weight": self.keyword_weight,
            "index_ready": (
                self.embeddings is not None
                and self.bm25 is not None
            )
        }
