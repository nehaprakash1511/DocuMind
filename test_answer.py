
from src.generation.answer_engine import generate_grounded_answer

evidence = [
    {
        "source": "employee_handbook.pdf",
        "page": 2,
        "relevance_score": 0.95,
        "text": (
            "Annual Leave: Full-time employees receive "
            "20 working days of paid annual leave for each "
            "completed calendar year."
        )
    }
]

result = generate_grounded_answer(
    "How many annual leave days does a full-time employee receive?",
    evidence
)

print("\nANSWER:")
print(result["answer"])
print("\nSUPPORTED:", result["supported"])
print("CITATIONS:", result["citations"])
