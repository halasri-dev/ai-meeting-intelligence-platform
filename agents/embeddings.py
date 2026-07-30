import numpy as np

# Local, free, no API key — same model will back the ChromaDB Q&A
# agent's vector store later, so this isn't throwaway infra.
MODEL_NAME = "all-MiniLM-L6-v2"

_model = None


def _get_embedder():

    global _model

    if _model is None:
        from sentence_transformers import SentenceTransformer

        print(f"[embeddings] Loading '{MODEL_NAME}'...")
        _model = SentenceTransformer(MODEL_NAME)
        print("[embeddings] Embedding model cached")

    return _model


def embed_texts(texts: list[str]) -> np.ndarray:

    if not texts:
        return np.empty((0,))

    model = _get_embedder()
    return model.encode(texts, normalize_embeddings=True)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
