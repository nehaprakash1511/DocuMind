
from docx import Document

doc = Document()

doc.add_heading("Northstar Company - Employee Benefits", 0)

doc.add_heading("Work From Home Policy", level=1)
doc.add_paragraph(
    "Employees may work from home up to three days per week "
    "with manager approval."
)

doc.add_heading("Health Insurance", level=1)
doc.add_paragraph(
    "Eligible full-time employees receive an annual health "
    "insurance coverage limit of INR 500,000."
)

doc.add_heading("Learning Benefits", level=1)
doc.add_paragraph(
    "Employees receive an annual learning and development "
    "allowance of INR 15,000."
)

doc.save("DocuMind_Sample_Benefits.docx")

print("SAMPLE WORD DOCUMENT CREATED SUCCESSFULLY")
