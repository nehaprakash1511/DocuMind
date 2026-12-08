
import re
from typing import Any


STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were",
    "be", "been", "being", "do", "does", "did",
    "how", "what", "when", "where", "who", "why",
    "which", "can", "could", "would", "should",
    "will", "shall", "may", "might", "to", "of",
    "in", "on", "at", "for", "from", "with", "by",
    "and", "or", "but", "it", "its", "this", "that",
    "these", "those", "their", "they", "them",
    "he", "she", "we", "you", "your", "i", "me",
    "my", "our", "us", "have", "has", "had",
    "about", "into", "through", "does"
}


def tokenize(text: str) -> set[str]:
    words = re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())

    return {
        word for word in words
        if word not in STOPWORDS and len(word) > 1
    }


def split_sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()

    return [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", text)
        if sentence.strip()
    ]


def is_useful_sentence(sentence: str) -> bool:
    cleaned = sentence.strip().lower()

    unwanted = [
        "questions for testing documind",
        "table of contents",
        "contents page",
        "chapter overview",
        "learning objectives",
        "document owner:",
        "version:",
        "effective date:",
        "important: this is fictional"
    ]

    if any(term in cleaned for term in unwanted):
        return False

    if cleaned.endswith("?"):
        return False

    return len(cleaned.split()) >= 5


def format_citation(evidence: dict[str, Any]) -> str:
    source = evidence.get("source", "Unknown document")
    page = evidence.get("page")
    locator = evidence.get("locator")

    if page is not None:
        return f"{source}, Page {page}"

    if locator:
        return f"{source}, {locator}"

    return source


def generate_grounded_answer(
    query: str,
    retrieved_chunks: list[dict[str, Any]],
    max_sentences: int = 1,
    min_semantic_score: float = 0.10,
    min_relevance: float = 0.40
) -> dict[str, Any]:

    if not query or not query.strip():
        raise ValueError("Please enter a question.")

    query_terms = tokenize(query)

    refusal = (
        "I couldn't find sufficient evidence in the uploaded "
        "documents to answer this question. The available "
        "document content does not establish the requested information."
    )

    if not retrieved_chunks or not query_terms:
        return {
            "answer": refusal,
            "supported": False,
            "citations": [],
            "evidence": []
        }

    candidates = []

    for chunk in retrieved_chunks:

        text = chunk.get("text", "")

        if not isinstance(text, str) or not text.strip():
            continue

        try:
            semantic_score = float(
                chunk.get("semantic_score") or 0.0
            )
        except (TypeError, ValueError):
            semantic_score = 0.0

        try:
            relevance_score = float(
                chunk.get("relevance_score") or 0.0
            )
        except (TypeError, ValueError):
            relevance_score = 0.0

        for sentence in split_sentences(text):

            if not is_useful_sentence(sentence):
                continue

            sentence_terms = tokenize(sentence)

            if not sentence_terms:
                continue

            matched_terms = query_terms.intersection(
                sentence_terms
            )

            overlap = len(matched_terms) / len(query_terms)

            # Require actual question-related evidence.
            minimum_matches = min(2, len(query_terms))

            if len(matched_terms) < minimum_matches:
                continue

            if overlap < min_relevance:
                continue

            # Strong lexical evidence can qualify even when
            # the semantic score is relatively low.
            if (
                overlap < 0.65
                and semantic_score < min_semantic_score
                and relevance_score < min_semantic_score
            ):
                continue

            candidates.append({
                "sentence": sentence,
                "source": chunk.get("source", "Unknown document"),
                "page": chunk.get("page"),
                "locator": chunk.get("locator"),
                "semantic_score": semantic_score,
                "relevance_score": relevance_score,
                "lexical_overlap": overlap,
                "chunk_id": chunk.get("chunk_id")
            })

    if not candidates:
        return {
            "answer": refusal,
            "supported": False,
            "citations": [],
            "evidence": []
        }

    # Prefer sentences that directly match the question.
    candidates.sort(
        key=lambda item: (
            item["lexical_overlap"],
            item["semantic_score"],
            item["relevance_score"]
        ),
        reverse=True
    )

    selected = []
    seen = set()

    for item in candidates:

        normalized = item["sentence"].lower()

        if normalized in seen:
            continue

        seen.add(normalized)
        selected.append(item)

        if len(selected) >= max(1, max_sentences):
            break

    citations = []
    answer_lines = []

    for index, item in enumerate(selected, start=1):

        citation = format_citation(item)

        answer_lines.append(
            f"{index}. {item['sentence']} [{citation}]"
        )

        if citation not in citations:
            citations.append(citation)

    return {
        "answer": (
            "Based on the uploaded documents:\n\n"
            + "\n".join(answer_lines)
        ),
        "supported": True,
        "citations": citations,
        "evidence": selected
    }
