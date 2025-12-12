"""
Docstring for app.embeddings

Handles the embedding of text chunks produced during ingestion.
Responsible for:
    • Loading chunk data
    • Encoding text with SentenceTransformer
    • Saving embeddings + metadata
"""

import os
import json
from typing import List
import numpy as np

# ---------------------------------------
#          DEFAULT EMBEDDING MODEL
# ---------------------------------------
embedding_model = 'thenlper/gte-base'    
# Alternative model: 'all-MiniLM-L6-v2'


# =====================================================
#                   LOADING CHUNKS
# =====================================================
def load_chunks(chunk_path: str = "data/chunks.json") -> List[dict]:
    """Reads the chunk JSON file and returns a list of chunk dictionaries."""
    with open(chunk_path, 'r', encoding='utf-8') as f:
        chunks = json.load(f)
    return chunks


# =====================================================
#                DIRECTORY SAFETY CHECK
# =====================================================
def ensure_dir(out_dir: str) -> None:
    """Ensures the output directory exists before writing embedding files."""
    if not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)


# =====================================================
#        BUILD + SAVE ALL EMBEDDINGS TO DISK
# =====================================================
def build_and_save_embeddings(chunk_path='data/chunks.json',
                              model_name: str = embedding_model,
                              batch_size: int = 64,
                              out_dir: str = 'embeddings'):
    """
    Encodes all chunks into dense vector embeddings and saves them.

    Saves:
        embeddings.npz   → float32 embedding matrix
        metadata.json    → id/doc/chunk_index for each embedding
    """

    # Lazy import to avoid loading SentenceTransformer unnecessarily
    from sentence_transformers import SentenceTransformer

    # ---------------------------------------
    #               LOAD CHUNKS
    # ---------------------------------------
    print("[embedding] Loading chunks from path", chunk_path)
    chunks = load_chunks(chunk_path)

    texts = [c.get('text') for c in chunks]
    metas = [
        {
            'id': c.get('id'),
            'doc': c.get('doc'),
            'chunk_index': c.get('chunk_index')
        }
        for c in chunks
    ]

    # ---------------------------------------
    #            INITIALIZE MODEL
    # ---------------------------------------
    model = SentenceTransformer(model_name)
    print(f"[embedding] Embedding {len(texts)} chunks using model {model_name} in batches of {batch_size}")

    # ---------------------------------------
    #            BATCH EMBEDDING
    # ---------------------------------------
    all_embs = []
    for i in range(0, len(chunks), batch_size):
        batch = texts[i : i + batch_size]
        embd_chunks = model.encode(batch, show_progress_bar=False, convert_to_numpy=True)
        all_embs.append(embd_chunks)

        progress = min(i + batch_size, len(texts))
        pct = (progress / len(texts)) * 100
        print(f"[embedding] encoded {progress}/{len(texts)} ({pct:.2f}%)")

    # Convert list of arrays into one large 2D matrix
    embs_array = np.vstack(all_embs).astype("float32")

    # ---------------------------------------
    #              SAVE OUTPUT FILES
    # ---------------------------------------
    ensure_dir(out_dir)

    emb_path = os.path.join(out_dir, 'embeddings.npz')
    meta_path = os.path.join(out_dir, 'metadata.json')

    print(f"[embedding] Saving embeddings to {emb_path} (shape={embs_array.shape})")
    np.savez_compressed(emb_path, embs=embs_array)

    print(f"[embedding] Saving metadata to {meta_path}")
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(metas, f, ensure_ascii=False, indent=2)

    print("[embedding] Completed!")

    return {
        "emb_path": emb_path,
        "meta_path": meta_path,
        "n": embs_array.shape[0],
        "dim": embs_array.shape[1]
    }


# =====================================================
#                      ENTRY POINT
# =====================================================
if __name__ == "__main__":
    print(f"Embedding Started using {embedding_model}")
    print(build_and_save_embeddings(model_name=embedding_model))
