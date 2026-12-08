
from io import BytesIO
from pathlib import Path

import pymupdf
from docx import Document


SUPPORTED_EXTENSIONS = {".pdf", ".docx"}


def extract_pdf(file_bytes: bytes, filename: str) -> list[dict]:
    """Extract text from every page of a PDF document."""

    documents = []

    try:
        pdf = pymupdf.open(stream=file_bytes, filetype="pdf")

        if pdf.is_encrypted:
            raise ValueError(
                f"{filename} is password-protected. "
                "Please upload an unlocked PDF."
            )

        for page_index, page in enumerate(pdf):
            text = page.get_text("text").strip()

            if text:
                documents.append({
                    "source": filename,
                    "file_type": "PDF",
                    "page": page_index + 1,
                    "locator": f"Page {page_index + 1}",
                    "text": text
                })

        pdf.close()

    except Exception as error:
        raise ValueError(
            f"Could not read PDF '{filename}': {error}"
        ) from error

    if not documents:
        raise ValueError(
            f"No readable text was found in '{filename}'. "
            "It may be an image-only scanned PDF."
        )

    return documents


def extract_docx(file_bytes: bytes, filename: str) -> list[dict]:
    """Extract paragraphs and tables from a Word document."""

    documents = []

    try:
        word_document = Document(BytesIO(file_bytes))

        paragraph_number = 0

        for paragraph in word_document.paragraphs:
            text = paragraph.text.strip()

            if text:
                paragraph_number += 1

                documents.append({
                    "source": filename,
                    "file_type": "DOCX",
                    "page": None,
                    "locator": f"Paragraph {paragraph_number}",
                    "text": text
                })

        # Extract table contents as searchable text.
        for table_index, table in enumerate(
            word_document.tables, start=1
        ):
            table_rows = []

            for row in table.rows:
                cells = [
                    cell.text.strip()
                    for cell in row.cells
                ]

                row_text = " | ".join(
                    cell for cell in cells if cell
                )

                if row_text:
                    table_rows.append(row_text)

            if table_rows:
                documents.append({
                    "source": filename,
                    "file_type": "DOCX",
                    "page": None,
                    "locator": f"Table {table_index}",
                    "text": "\n".join(table_rows)
                })

    except Exception as error:
        raise ValueError(
            f"Could not read Word document '{filename}': {error}"
        ) from error

    if not documents:
        raise ValueError(
            f"No readable text was found in '{filename}'."
        )

    return documents


def extract_document(
    file_bytes: bytes,
    filename: str
) -> list[dict]:
    """
    Main document extraction function.

    Returns a list of text records with source metadata.
    """

    if not file_bytes:
        raise ValueError("The uploaded document is empty.")

    extension = Path(filename).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            "Unsupported file format. Upload a PDF or DOCX file."
        )

    if extension == ".pdf":
        return extract_pdf(file_bytes, filename)

    if extension == ".docx":
        return extract_docx(file_bytes, filename)

    raise ValueError("Unsupported document format.")
