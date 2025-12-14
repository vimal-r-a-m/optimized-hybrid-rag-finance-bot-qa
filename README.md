# optimized-hybrid-rag-finance-bot-qa
Retrieval-Augmented Generation (RAG) system for financial document (10-K/10-Q) analysis, featuring Hybrid Search and CPU optimization for complex table Q&amp;A."
# 🚀 Financial RAG: High-Precision Table QA on CPU

> **A local Retrieval-Augmented Generation system optimized for querying 10-K/10-Q financial documents using Hybrid Search (Dense + Sparse) on consumer hardware.**

## 📖 Overview

This project implements a highly optimized RAG pipeline designed to answer complex financial questions (e.g., *"What is the total Revenue in Sep 2024 for 9 months?"*) from unstructured PDF/HTML filings. 

Unlike standard RAG tutorials, this system tackles the **"Table Blindness"** problem—where semantic models fail to retrieve sparse data tables—by implementing a **Hybrid Search** architecture (GTE-Base + BM25). It is fully optimized to run locally on a CPU with limited memory (8-16GB RAM).

## ✨ Key Features

* **Hybrid Search Architecture:** Combines Semantic Search (`thenlper/gte-base`) with Keyword Search (`rank_bm25`) to achieve high precision on data tables.
* **CPU-Optimized:** Replaces heavy Cross-Encoder re-rankers with lightweight Hybrid Scoring ($\alpha=0.5$), enabling sub-second retrieval without GPUs.
* **Advanced Data Cleaning:** Custom Regex pipeline to sanitize complex Markdown tables, removing "empty pipe" noise to improve LLM reasoning.
* **Local LLM Support:** Integrated with **Llama 3.2 3B** via Ollama for fully offline generation.
* **Interactive UI:** Clean Streamlit interface for chatting with your financial documents.

## 🏗️ Technical Architecture

| Stage | Component | Configuration | Role |
| :--- | :--- | :--- | :--- |
| **1. Ingestion** | `pymupdf4llm` | Max Chars: 2000 | Converts PDF/HTML to Markdown; Splits by Header; Cleans table noise. |
| **2. Indexing** | `ChromaDB` + `BM25` | `gte-base` | Creates two parallel indexes: Dense (Semantic) and Sparse (Keyword). |
| **3. Retrieval** | **Hybrid Search** | $k=30, \alpha=0.5$ | Merges scores from both indexes to prioritize chunks that match *both* meaning and exact keywords. |
| **4. Generation** | `Ollama` | Llama 3.2 3B | Synthesizes the answer using the top 10 retrieved chunks. |

## 🛠️ Installation

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/yourusername/financial-rag-cpu.git](https://github.com/yourusername/financial-rag-cpu.git)
    cd financial-rag-cpu
    ```

2.  **Create a virtual environment:**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate
    ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
    *(Key requirements: `chromadb`, `sentence-transformers`, `rank-bm25`, `streamlit`, `pymupdf4llm`)*

4.  **Install Ollama:**
    Download from [ollama.com](https://ollama.com) and pull the model:
    ```bash
    ollama pull llama3.2:3b
    ```

## 🚀 Usage Guide

**1. Data Ingestion (Parse & Clean)**
Process your raw 10-K/10-Q files (HTML or PDF) into clean JSON chunks.
```bash
python src/ingestion_v3.py
