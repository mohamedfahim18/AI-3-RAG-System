
from pathlib import Path
from pypdf import PdfReader

# Project directories
DOCUMENTS_DIR = Path("documents")
DATA_DIR = Path("data")

# Create data directory if it doesn't exist
DATA_DIR.mkdir(exist_ok=True)

# Find all PDF files
pdf_files = list(DOCUMENTS_DIR.glob("*.pdf"))

if not pdf_files:
    print("No PDF files found in the documents folder.")
    raise SystemExit(1)

all_documents = []
total_pages = 0

print("Starting PDF text extraction...\n")

for pdf_file in pdf_files:
    print(f"Processing: {pdf_file.name}")

    reader = PdfReader(str(pdf_file))

    document_text = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        if text.strip():
            document_text.append(text)

    extracted_text = "\n".join(document_text)

    all_documents.append(
        f"DOCUMENT: {pdf_file.name}\n\n{extracted_text}"
    )

    total_pages += len(reader.pages)

    print(f"Pages: {len(reader.pages)}")
    print(f"Characters extracted: {len(extracted_text)}\n")

# Save extracted text
output_file = DATA_DIR / "extracted_documents.txt"

output_file.write_text(
    "\n\n".join(all_documents),
    encoding="utf-8"
)

print("--------------------------------")
print("PDF extraction completed!")
print(f"Total PDF files: {len(pdf_files)}")
print(f"Total pages: {total_pages}")
print(f"Saved to: {output_file}")
print("--------------------------------")
