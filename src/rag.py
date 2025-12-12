import requests
from . import vector_store_hybrid
from .embeddings import embedding_model

# ---------------------------------------
#           OLLAMA CONFIGURATION
# ---------------------------------------
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "llama3.2:latest"


# =====================================================
#                OLLAMA LLM REQUEST WRAPPER
# =====================================================
def query_ollama(prompt, model=MODEL_NAME):
    """
    Sends a prompt to the local Ollama LLM instance and returns its text output.
    Handles connection errors gracefully.
    """
    payload = {
        'model': model,
        'prompt': prompt,
        'stream': False,
        'options': {
            'temperature': 0.1,   # Low = more factual
            'num_ctx': 4096       # Large context window for financial docs
        }
    }

    try:
        response = requests.post(OLLAMA_URL, json=payload)
        response.raise_for_status()
        return response.json().get("response", "")
    except requests.exceptions.RequestException as e:
        return f"Error connecting to LLM: {e}. Is Ollama running?"


# =====================================================
#                PROMPT CONSTRUCTION
# =====================================================
def build_prompt(user_query, retrieved_chunks):
    """
    Builds a strict financial-analysis prompt.
    Ensures the model answers *only* from provided document context.
    """
    context_text = "\n\n---\n\n".join(c['text'] for c in retrieved_chunks)

    prompt = f"""
    You are a strictly factual financial analyst assistant. 
    Use the provided context to answer the user's question.
    
    RULES:
    1. Answer ONLY based on the context below. 
    2. If the answer is not in the context, state:
       "I cannot find this information in the documents."
    3. Do not use outside knowledge.
    4. Cite the source document name when possible.

    CONTEXT:
    {context_text}

    Query:
    {user_query}

    ANSWER:
"""
    return prompt


# =====================================================
#            FULL RAG PIPELINE (RETRIEVE → GENERATE)
# =====================================================
def rag_pipeline(user_query, model=MODEL_NAME, k=10):
    print(f"Processing for: {user_query}...")

    # ---------------------------------------
    # 1. HYBRID RETRIEVAL (Dense + BM25)
    # ---------------------------------------
    retrieved_chunks = vector_store_hybrid.search_chroma_hybrid(
        query=user_query,
        k=k,
        model_name=embedding_model,
        alpha=0.5
    )
    final_chunks = retrieved_chunks

    print(f"{len(retrieved_chunks)} chunks have been retrieved.")

    if not retrieved_chunks:
        return "No documents found."


    # ---------------------------------------
    # 2. PROMPT AUGMENTATION
    # ---------------------------------------
    prompt = build_prompt(
        user_query=user_query,
        retrieved_chunks=final_chunks
    )

    # ---------------------------------------
    # 3. LLM GENERATION (Ollama)
    # ---------------------------------------
    answer = query_ollama(prompt=prompt, model=model)

    print("Answer Generated!!!")
    return answer, final_chunks


# =====================================================
#                     MANUAL TEST LOOP
# =====================================================
if __name__ == "__main__":
    while True:
        q = input("\nEnter financial question (or 'exit'): ")
        if q.lower() == 'exit':
            break

        ans, sources = rag_pipeline(q)
        print("\n=== AI ANSWER ===")
        print(ans)

        print("\n=== SOURCES ===")
        for s in sources:
            print(f"- {s['doc']} (Score: {s['score']:.4f})")
