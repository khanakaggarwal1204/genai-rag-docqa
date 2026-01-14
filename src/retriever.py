import pickle
import numpy as np
from sentence_transformers import SentenceTransformer
from numpy.linalg import norm
import platform

class Retriever:
    def __init__(self, chunks_path="data/chunks.pkl", embeddings_path="data/chunks_embeddings.npy"):
        with open(chunks_path, "rb") as f:
            self.chunks = pickle.load(f)

        self.embeddings = np.load(embeddings_path).astype(np.float32)
        self.model = SentenceTransformer("all-MiniLM-L6-v2")

        # Only load FAISS if not on Mac
        if platform.system() != "Darwin":
            import faiss
            faiss.omp_set_num_threads(1)
            dim = self.embeddings.shape[1]
            self.index = faiss.IndexFlatL2(dim)
            self.index.add(self.embeddings)
        else:
            self.index = None  # fallback to NumPy search

    # -------------------------
    # NumPy cosine similarity
    # -------------------------
    @staticmethod
    def cosine_similarity(a, b):
        return np.dot(a, b.T) / (norm(a) * norm(b))

    # -------------------------
    # Get top-k chunks
    # -------------------------
    def get_top_chunks(self, query, top_k=5):
        query_emb = self.model.encode([query], convert_to_numpy=True)

        if self.index is not None:
            # FAISS search
            D, I = self.index.search(np.array(query_emb, dtype=np.float32), top_k)
            top_chunks = [self.chunks[i] for i in I[0]]
        else:
            # NumPy search (Mac-safe)
            sims = [self.cosine_similarity(query_emb[0], emb) for emb in self.embeddings]
            top_idx = np.argsort(sims)[::-1][:top_k]
            top_chunks = [self.chunks[i] for i in top_idx]

        return top_chunks

# -------------------------
# Example usage (for testing)
# -------------------------
if __name__ == "__main__":
    retriever = Retriever()
    query = input("Enter your question: ")
    top_chunks = retriever.get_top_chunks(query)
    print("\nTop matching chunks:")
    for chunk in top_chunks:
        print("\n" + "-"*50)
        print(chunk)
