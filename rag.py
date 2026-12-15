
from pypdf import PdfReader
import pandas as pd
import sys

# Get the PDF path from the terminal command
pdf_path = sys.argv[1]

# Read the PDF
reader = PdfReader(pdf_path)

pages = []

# Extract text from every page
for page_number, page in enumerate(reader.pages, start=1):
    text = page.extract_text() or ""

    pages.append({
        "page_number": page_number,
        "text": text,
        "word_count": len(text.split())
    })

# Create a dataset
df = pd.DataFrame(pages)

# Display document statistics
print("Welcome to InfoPilot! :) ")
print("Document:", pdf_path)
print("Total pages:", len(df))
print("Total words:", df["word_count"].sum())

print("\nPreview of extracted data:")
print(df.head())

# Save the dataset
df.to_csv("evaluation/extracted_pages.csv", index=False)

print("\nPDF extraction successful!")
