import os
import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
import platform

# Load your chunks
chunks_path = "data/chunks.pkl"
with open(chunks_path, "rb") as f:
    chunks = pickle.load(f)

print(f"Loaded {len(chunks)} chunks.")

# Load SentenceTransformer model
model = SentenceTransformer('all-MiniLM-L6-v2')  # lightweight and Mac-friendly

# Embed all chunks
print("Embedding chunks...")
embeddings = model.encode(chunks, batch_size=32, show_progress_bar=True)

# Convert embeddings to float32
embeddings = np.array(embeddings, dtype=np.float32)

# Save embeddings as numpy array (backup / Mac-friendly)
embeddings_path = "data/chunks_embeddings.npy"
np.save(embeddings_path, embeddings)
print(f"Embeddings saved at {embeddings_path}")

# Optional: FAISS indexing (skip on Mac)
if platform.system() != "Darwin":  # skip on MacOS
    import faiss
    faiss.omp_set_num_threads(1)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    faiss_index_path = "data/faiss.index"
    faiss.write_index(index, faiss_index_path)
    print(f"FAISS index saved at {faiss_index_path}")
else:
    print("Skipping FAISS index creation on Mac to avoid segfaults.")
