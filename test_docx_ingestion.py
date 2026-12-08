
from pathlib import Path
from src.ingestion.document_loader import extract_document

file_path = Path("DocuMind_Sample_Benefits.docx")
file_bytes = file_path.read_bytes()

records = extract_document(
    file_bytes,
    file_path.name
)

print("\nDOCX EXTRACTION TEST")
print("Total extracted records:", len(records))

for index, record in enumerate(records, start=1):
    print(f"\nRECORD {index}")
    print("Source:", record["source"])
    print("Locator:", record["locator"])
    print("Text:", record["text"])
