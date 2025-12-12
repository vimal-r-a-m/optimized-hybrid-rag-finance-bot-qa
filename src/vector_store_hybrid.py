"""
vector_store.py — Hybrid Search Implementation
Combines Dense Retrieval (GTE-Base embeddings via ChromaDB)
with Sparse Retrieval (BM25) for improved accuracy.

Replaces the need for a heavy cross-encoder reranker (e.g., BGE-Reranker)
by computing a weighted hybrid score instead.
"""

import os
import json
import re
import numpy as np
from typing import List, Dict

# --- External Library Imports ---
# These libraries must be installed manually via pip
import chromadb
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi

# --- Storage / Path Configuration ---
_DATA_DIR = "data"
_EMBEDDINGS_DIR = "embeddings"
_CHROMA_DIR = os.path.join(_EMBEDDINGS_DIR, "chroma")

# Precomputed embeddings + metadata
_EMB_PATH = os.path.join(_EMBEDDINGS_DIR, "embeddings.npz")
_META_PATH = os.path.join(_EMBEDDINGS_DIR, "metadata.json")

# Chunk text (produced during ingestion)
_CHUNKS_PATH = os.path.join(_DATA_DIR, "chunks.json")

# Tokenized text for BM25 (lightweight on disk)
_BM25_PATH = os.path.join(_EMBEDDINGS_DIR, "bm25_corpus.json")

_COLLECTION_NAME = "financial_docs"
_MODEL_NAME = 'thenlper/gte-base'

# --- Global In-Memory BM25 Objects ---
# These are loaded once and reused to avoid expensive rebuilds
_BM25_INDEX: BM25Okapi = None
_TOKENIZED_CORPUS: List[List[str]] = None
_CHUNKS_CACHE: List[Dict] = None


# ==============================
#        BM25 HELPERS
# ==============================

def load_chunks_cache():
    """
    Loads all chunk objects (id, doc, text, chunk_index) into memory.
    Required by BM25 for tokenization + scoring.
    """
    global _CHUNKS_CACHE
    if _CHUNKS_CACHE is None:
        try:
            with open(_CHUNKS_PATH, 'r', encoding='utf-8') as f:
                _CHUNKS_CACHE = json.load(f)
        except FileNotFoundError:
            raise FileNotFoundError(
                f"Chunk file missing at {_CHUNKS_PATH}. Run the ingestion step first."
            )
    return _CHUNKS_CACHE


def tokenize_text(text: str) -> List[str]:
    """
    Tokenizes text into lowercase alphanumeric tokens.
    BM25 does not need heavy NLP here — simple regex works well.
    """
    return re.findall(r'\b\w+\b', text.lower())


def tokenize_corpus(chunks: List[Dict]) -> List[List[str]]:
    """Tokenizes every chunk's text for BM25 corpus construction."""
    return [tokenize_text(c['text']) for c in chunks]


def build_bm25_index(chunks: List[Dict]):
    """
    Builds a fresh BM25 index from all document chunks.
    Also saves the tokenized corpus to disk for fast reload.
    """
    global _BM25_INDEX, _TOKENIZED_CORPUS
    
    print("[BM25] Building index...")
    _TOKENIZED_CORPUS = tokenize_corpus(chunks)
    _BM25_INDEX = BM25Okapi(_TOKENIZED_CORPUS)

    # Persist tokenized corpus to disk
    os.makedirs(_EMBEDDINGS_DIR, exist_ok=True)
    with open(_BM25_PATH, 'w', encoding='utf-8') as f:
        json.dump(_TOKENIZED_CORPUS, f, ensure_ascii=False)

    print(f"[BM25] Index created and saved to {_BM25_PATH}")


def load_bm25_index():
    """
    Loads the saved BM25 tokenized corpus and rebuilds the index in memory.
    Called automatically during hybrid search.
    """
    global _BM25_INDEX, _TOKENIZED_CORPUS
    if _BM25_INDEX is not None:
        return  # Already loaded in RAM
        
    if not os.path.exists(_BM25_PATH):
        print(f"[BM25] Warning: No BM25 data found at {_BM25_PATH}. Run build_chroma first.")
        return

    print("[BM25] Loading BM25 corpus and reconstructing index...")
    with open(_BM25_PATH, 'r', encoding='utf-8') as f:
        _TOKENIZED_CORPUS = json.load(f)

    _BM25_INDEX = BM25Okapi(_TOKENIZED_CORPUS)
    print("[BM25] Loaded successfully.")


# ==============================
#        CHROMA FUNCTIONS
# ==============================

def build_chroma(replace: bool = False) -> dict:
    """
    Builds both:
        • Dense vector index (ChromaDB)
        • Sparse BM25 index (tokenized corpus)

    Must be run after:
        1. Ingestion (creates chunks.json)
        2. Embedding generation (embeddings.npz + metadata.json)
    """
    if not os.path.exists(_EMB_PATH) or not os.path.exists(_META_PATH):
        raise FileNotFoundError(
            f"Missing embeddings in {_EMBEDDINGS_DIR}. Run embeddings.py first."
        )

    # Load embeddings + metadata
    embs_array = np.load(_EMB_PATH)['embs']
    with open(_META_PATH, 'r', encoding='utf-8') as f:
        metadatas = json.load(f)

    ids = [m['id'] for m in metadatas]

    # Load all ingested chunks (required for BM25)
    chunks = load_chunks_cache()

    if len(ids) != len(chunks):
        raise ValueError("Embeddings count does not match chunk count.")

    # --- Build Sparse Index (BM25) ---
    build_bm25_index(chunks)

    # --- Build Dense Index (Chroma) ---
    client = chromadb.PersistentClient(path=_CHROMA_DIR)
    
    if replace:
        print(f"[Chroma] Clearing old collection '{_COLLECTION_NAME}'...")
        try:
            client.delete_collection(_COLLECTION_NAME)
        except:
            pass  # Ignore if collection does not exist

    print(f"[Chroma] Creating collection '{_COLLECTION_NAME}'...")
    collection = client.get_or_create_collection(_COLLECTION_NAME)

    # Ensure cosine-normalized embeddings (Chroma performs better with normalized vectors)
    norm = np.linalg.norm(embs_array, axis=1, keepdims=True)
    norm[norm == 0] = 1
    normalized_embs_list = (embs_array / norm).astype(float).tolist()

    # Batch insert to avoid memory issues
    batch_size = 5000
    for i in range(0, len(ids), batch_size):
        j = i + batch_size
        collection.add(
            ids=ids[i:j],
            metadatas=metadatas[i:j],
            embeddings=normalized_embs_list[i:j]
        )

    print("[Chroma] Build complete.")
    return {
        "n_vectors": len(ids),
        "dim": embs_array.shape[1],
        "chroma_dir": _CHROMA_DIR,
        "collection": _COLLECTION_NAME
    }


def search_chroma_hybrid(query: str, k: int = 10,
                         model_name: str = _MODEL_NAME,
                         alpha: float = 0.5) -> List[Dict]:
    """
    Performs Hybrid Retrieval:
        • Dense search: GTE-Base embeddings via Chroma
        • Sparse search: BM25 token-based scoring
        • Combined via weighted score:
              hybrid = alpha*dense + (1-alpha)*sparse

    alpha = 1.0 → pure dense
    alpha = 0.0 → pure sparse
    """
    
    # Load indices
    client = chromadb.PersistentClient(path=_CHROMA_DIR)
    collection = client.get_collection(_COLLECTION_NAME)
    load_bm25_index()
    chunks = load_chunks_cache()

    if _BM25_INDEX is None:
        print("Warning: BM25 unavailable — using dense search only.")
        alpha = 1.0
    
    # --- Dense Retrieval ---
    model = SentenceTransformer(model_name)
    q_emb_raw = model.encode([query], convert_to_numpy=True)

    # Normalize query vector for cosine similarity
    norm = np.linalg.norm(q_emb_raw, axis=1, keepdims=True)
    norm[norm == 0] = 1
    q_emb_norm = (q_emb_raw / norm)[0].astype(float).tolist()
    
    # Retrieve a wide candidate set (N controls hybrid quality)
    N = 30
    chroma_results = collection.query(
        query_embeddings=[q_emb_norm],
        n_results=N,
        include=['metadatas', "distances"]
    )
    
    # Convert Chroma’s cosine distances → similarity scores
    dense_scores = {
        _id: 1 - dist
        for _id, dist in zip(
            chroma_results['ids'][0],
            chroma_results['distances'][0]
        )
    }

    # --- Sparse Retrieval (BM25) ---
    tokenized_query = tokenize_text(query)
    bm25_scores = _BM25_INDEX.get_scores(tokenized_query)
    max_bm25 = max(bm25_scores) if bm25_scores else 1.0

    hybrid_scores = {}

    # Combine scores for all chunks
    for i, chunk in enumerate(chunks):
        chunk_id = chunk['id']

        # Normalize BM25 score → 0..1
        normalized_bm25 = bm25_scores[i] / max_bm25 if max_bm25 > 0 else 0.0
        dense_score = dense_scores.get(chunk_id, 0.0)

        # Keep candidates with strong BM25 or dense presence
        if chunk_id in dense_scores or normalized_bm25 > 0.05:
            hybrid_score = (alpha * dense_score) + ((1 - alpha) * normalized_bm25)
            hybrid_scores[chunk_id] = {
                "score": hybrid_score,
                "id": chunk_id,
                "doc": chunk['doc'],
                "chunk_index": chunk['chunk_index'],
                "text": chunk['text']
            }

    # Sort and return top-k
    sorted_results = sorted(hybrid_scores.values(), key=lambda x: x['score'], reverse=True)

    for result in sorted_results:
        result['dense_score'] = dense_scores.get(result['id'], 0.0)

    return sorted_results[:k]


if __name__ == "__main__":
    import re
    print("--- Running vector_store.py initialization ---")

    try:
        # Example hybrid search test query
        print("\n--- Hybrid Search Test (alpha=0.5) ---")
        test_query = "What was the value of acquisitions of property and equipment included in liabilities?"
        res = search_chroma_hybrid(test_query, k=5, alpha=0.5)
        
        print(f"Query: {test_query}")
        for i, r in enumerate(res):
            print(f"Rank {i+1}: Score={r['score']:.4f} | Dense={r['dense_score']:.4f} | ID={r['id']}")

    except Exception as e:
        print(f"\n--- ERROR ---")
        print("Ensure ingestion + embedding generation were executed first and dependencies are installed.")
        print(f"Details: {e}")
