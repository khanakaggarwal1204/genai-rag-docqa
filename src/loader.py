# src/loader.py

from pypdf import PdfReader


def load_pdf_text(pdf_path: str) -> str:
    reader = PdfReader(pdf_path)
    text = ""

    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"

    return text


if __name__ == "__main__":
    # sanity test
    pdf_path = "data/raw_pdfs/sample_notes.pdf"
    text = load_pdf_text(pdf_path)
    print("\n=== PDF TEXT PREVIEW ===\n")
    print(text[:1000])
