# src/chunker.py

import os
import pickle
from loader import load_pdf_text

PDF_PATH = "data/raw_pdfs/OOPS UNIT 1.pdf"
CHUNKS_PATH = "data/chunks.pkl"

CHUNK_SIZE = 500
OVERLAP = 50


def chunk_text(text):
    chunks = []
    start = 0

    while start < len(text):
        end = start + CHUNK_SIZE
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - OVERLAP

    return chunks


def main():
    if not os.path.exists(PDF_PATH):
        raise FileNotFoundError("PDF not found. Check data/raw_pdfs/")

    text = load_pdf_text(PDF_PATH)
    chunks = chunk_text(text)

    print(f"Total chunks: {len(chunks)}")
    print("\n=== SAMPLE CHUNK ===\n")
    print(chunks[0][:500])

    with open(CHUNKS_PATH, "wb") as f:
        pickle.dump(chunks, f)

    print(f"\nChunks saved to {CHUNKS_PATH}")


if __name__ == "__main__":
    main()
