
import re
from typing import Any


def split_into_chunks(
    text: str,
    chunk_size: int = 180,
    overlap: int = 35
) -> list[str]:
    """
    Split text into overlapping word-based chunks.

    Default:
    - 180 words per chunk
    - 35 words overlap
    """

    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Overlap must be non-negative and smaller than chunk size."
        )

    words = text.split()

    if not words:
        return []

    chunks = []
    step = chunk_size - overlap

    for start in range(0, len(words), step):
        end = start + chunk_size
        chunk_words = words[start:end]

        if not chunk_words:
            break

        chunk_text = " ".join(chunk_words).strip()

        if chunk_text:
            chunks.append(chunk_text)

        if end >= len(words):
            break

    return chunks


def chunk_documents(
    documents: list[dict[str, Any]],
    chunk_size: int = 180,
    overlap: int = 35
) -> list[dict[str, Any]]:
    """
    Convert extracted document records into searchable chunks.

    Preserves:
    - Source filename
    - File type
    - Page number
    - Original paragraph/table locator
    - Unique chunk identifier
    """

    if not documents:
        return []

    all_chunks = []

    for document_index, document in enumerate(documents):

        text = document.get("text", "").strip()

        if not text:
            continue

        text_chunks = split_into_chunks(
            text=text,
            chunk_size=chunk_size,
            overlap=overlap
        )

        for chunk_index, chunk_text in enumerate(
            text_chunks, start=1
        ):

            source = document.get("source", "Unknown document")
            locator = document.get("locator", "Unknown location")

            chunk_id = (
                f"doc{document_index + 1}_"
                f"chunk{chunk_index}"
            )

            all_chunks.append({
                "chunk_id": chunk_id,
                "source": source,
                "file_type": document.get("file_type", "Unknown"),
                "page": document.get("page"),
                "locator": locator,
                "chunk_index": chunk_index,
                "text": chunk_text,
                "word_count": len(chunk_text.split())
            })

    return all_chunks


def get_chunk_statistics(
    chunks: list[dict[str, Any]]
) -> dict[str, float | int]:
    """Calculate useful statistics about generated chunks."""

    if not chunks:
        return {
            "total_chunks": 0,
            "average_words": 0,
            "total_words": 0,
            "largest_chunk": 0
        }

    word_counts = [
        chunk["word_count"]
        for chunk in chunks
    ]

    return {
        "total_chunks": len(chunks),
        "average_words": round(
            sum(word_counts) / len(word_counts), 2
        ),
        "total_words": sum(word_counts),
        "largest_chunk": max(word_counts)
    }
