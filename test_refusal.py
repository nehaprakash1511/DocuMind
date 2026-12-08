
from src.generation.answer_engine import generate_grounded_answer

evidence = [
    {
        "source": "handbook.pdf",
        "page": 1,
        "relevance_score": 0.79,
        "text": (
            "Document owner: People Operations. "
            "Version: 1.0. Effective date: 1 January 2026. "
            "Important: This is fictional sample content, "
            "not real company policy."
        )
    }
]

result = generate_grounded_answer(
    "What is the company international relocation policy?",
    evidence
)

print("\nANSWER:")
print(result["answer"])
print("\nSUPPORTED:", result["supported"])
print("CITATIONS:", result["citations"])
