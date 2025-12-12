import json
import os
from . import vector_store_hybrid
# from .rag import rerank_chunks   # Reserved for optional reranking stage
from .embeddings import embedding_model

# ---------------------------------------
#        PATH TO EVALUATION DATASET
# ---------------------------------------
GT_PATH = 'data/ground_truth.json'


# =====================================================
#                LOAD GROUND TRUTH DATASET
# =====================================================
def load_ground_truth():
    """
    Loads the ground truth dataset used for evaluating retrieval accuracy.
    Expected file format:
        {
            "set1": [ { "question": "...", "gold_chunk_id": "..." }, ... ],
            "set2": [ ... ]
        }

    Returns a single flattened list of all question/answer pairs.
    """
    if not os.path.exists(GT_PATH):
        print(f"Error: {GT_PATH} not found.")
        return []
    
    with open(GT_PATH, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Merge all sets into one unified question list
    all_questions = []
    for key in data:
        all_questions.extend(data[key])
        
    return all_questions


# =====================================================
#             MAIN RETRIEVAL EVALUATION LOOP
# =====================================================
def evaluate(k=20):
    """
    Runs retrieval evaluation over the entire ground truth dataset.

    Metrics:
        • Recall@k — Does the gold document appear in the top-k retrieved?
        • Precision@3 (baseline) — Does it appear in the top 3?
          (Measures first-stage ranking quality without any reranker)

    Parameters:
        k: number of retrieved candidates from hybrid retriever
    """
    ground_truth = load_ground_truth()
    if not ground_truth:
        return

    print(f"--- Evaluating Retrieval on {len(ground_truth)} Questions from {GT_PATH} ---")
    
    # ---------------------------------------
    #           METRIC COUNTERS
    # ---------------------------------------
    recall_10_hits = 0       # # of correct results appearing in top-k
    baseline_P3_hits = 0     # # of correct results appearing in top-3
    # optimized_P3_hits = 0  # Reserved for reranking stage

    # ---------------------------------------
    #          PER-QUESTION EVALUATION
    # ---------------------------------------
    for i, item in enumerate(ground_truth):
        q = item['question']
        gold_id = item['gold_chunk_id']
        
        print(f"\n[{i+1}/{len(ground_truth)}] Q: {q}")

        # ---------------------------------------
        #   1. HYBRID SEARCH (DENSE + BM25)
        # ---------------------------------------
        base_results = vector_store_hybrid.search_chroma_hybrid(
            query=q,
            k=k,
            model_name=embedding_model,
            alpha=0.5
        )
        base_ids = [c['id'] for c in base_results]
        
        # ---------------------------------------
        #         EVALUATE RETRIEVAL RECALL
        # ---------------------------------------
        if gold_id in base_ids:
            rank = base_ids.index(gold_id) + 1
            print(f"  [Recall]  ✅ Found at Rank {rank}/{k}")
            recall_10_hits += 1
            
            # ---------------------------------------
            #     BASELINE PRECISION @ 3 CHECK
            # ---------------------------------------
            if rank <= 3:
                baseline_P3_hits += 1
        else:
            print(f"  [Recall]  ❌ FAILED (Not in Top {k}). Gold ID: {gold_id}")
        
    # =====================================================
    #                     FINAL REPORT
    # =====================================================
    total = len(ground_truth)
    print(f"\n{'='*40}")
    print(f"EVALUATION REPORT (n={total})")
    print(f"{'='*40}")

    print(f"1. Retrieval Recall @ {k}:   {recall_10_hits}/{total} "
          f"({recall_10_hits/total*100:.1f}%)")
    print(f"   (Measures whether the retriever surfaced the correct document at all)")

    print(f"\n2. Baseline Precision @ 3:  {baseline_P3_hits}/{total} "
          f"({baseline_P3_hits/total*100:.1f}%)")
    print(f"   (Measures correctness without any reranker)")

    print(f"{'='*40}")


# =====================================================
#                     ENTRY POINT
# =====================================================
if __name__ == "__main__":
    # Use k=10 for standard recall benchmark
    evaluate(k=10)
