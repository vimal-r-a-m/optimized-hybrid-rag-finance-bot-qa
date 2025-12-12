"""
ingestion_v2.py
Improved ingestion pipeline that converts PDF/HTML to Markdown while preserving tables.
"""

import os
import json
import pymupdf4llm  # For PDF -> Markdown
from markdownify import markdownify as md  # For HTML -> Markdown
from typing import List, Dict
import re
from bs4 import BeautifulSoup

# ---------------------------------------
#        GLOBAL CHUNKING PARAMETERS
# ---------------------------------------
_MAX_CHAR = 2000
_OVER_LAP = 200


# =====================================================
#          TABLE NOISE CLEANUP (MARKDOWN FIXER)
# =====================================================
def clean_markdown_tables(text: str) -> str:
    lines = text.split('\n')
    cleaned_lines = []
    for line in lines:
        stripped = line.strip()
        
        # Detect markdown table rows
        if stripped.startswith('|') and stripped.endswith('|'):
            # 1. Remove empty rows
            content = stripped.replace('|', '').strip()
            if not content:
                continue
            
            # 2. Compress long sequences of empty table pipes
            line = re.sub(r'\|(\s*\|){3,}', '| |', line)
            
        cleaned_lines.append(line)
    return '\n'.join(cleaned_lines)


# =====================================================
#                  CHUNKING LOGIC
# =====================================================
def chunk_text_by_sections(text: str, max_chars: int = _MAX_CHAR, overlap: int = _OVER_LAP) -> List[str]:
    """
    Splits Markdown text into overlapping chunks while respecting section headers and table boundaries.
    """
    text = clean_markdown_tables(text)
    
    chunks = []
    current_chunk = []
    current_len = 0
    
    # Split by major markdown headers or double newlines
    sections = re.split(r'(^#+ .*$)', text, flags=re.MULTILINE)
    
    for section in sections:
        section = section.strip()
        if not section:
            continue
        
        # ---------------------------------------
        #    HARD SPLIT FOR VERY LARGE SECTIONS
        # ---------------------------------------
        if len(section) > max_chars:
            if current_chunk:
                chunks.append("\n\n".join(current_chunk))
                current_chunk = []
                current_len = 0

            for i in range(0, len(section), max_chars - overlap):
                chunks.append(section[i: i + max_chars])
            continue

        # ---------------------------------------
        #      NORMAL CHUNK ACCUMULATION
        # ---------------------------------------
        if current_len + len(section) > max_chars and current_chunk:
            chunks.append("\n\n".join(current_chunk))
            current_chunk = []
            current_len = 0
        
        current_chunk.append(section)
        current_len += len(section)

    if current_chunk:
        chunks.append("\n\n".join(current_chunk))
    
    return chunks


# =====================================================
#             HTML → MARKDOWN EXTRACTION
# =====================================================
def extract_text_from_html(path: str) -> str:
    with open(path, 'r', encoding='utf-8', errors='ignore') as f:
        html = f.read()
    
    # Remove scripts, styles, metadata, XBRL blocks
    soup = BeautifulSoup(html, 'html.parser')
    for tag in soup(["script", "style", "head", "title", "meta", "xbrl", "xml"]):
        tag.decompose()

    cleaned_html = str(soup)

    # Convert HTML → Markdown (strip hyperlinks & images)
    text = md(cleaned_html, heading_style="ATX", strip=['a', 'img'])

    # Remove long XBRL garbage strings (>50 chars with no spaces)
    text = re.sub(r'\S{50,}', '', text)

    # Cleanup excessive whitespace
    text = re.sub(r'\n\s*\n', '\n\n', text).strip()
    
    return text


# =====================================================
#                 PDF → MARKDOWN EXTRACTION
# =====================================================
def extract_text_from_pdf(path: str) -> str:
    """
    Converts a PDF to Markdown using pymupdf4llm (preserves tables/structure).
    """
    return pymupdf4llm.to_markdown(path)


# =====================================================
#                PROCESS A SINGLE DOCUMENT
# =====================================================
def ingest_single_file(path: str) -> List[Dict]:
    fname = os.path.basename(path)
    ext = fname.split('.')[-1].lower()
    
    print(f"[ingest] Processing {fname}...")
    
    try:
        # ---------------------------------------
        #       FILE TYPE → EXTRACTION ROUTE
        # ---------------------------------------
        if ext in ('html', 'htm'):
            raw = extract_text_from_html(path)
        elif ext == 'pdf':
            raw = extract_text_from_pdf(path)
        else:
            return []  # Skip unsupported types

        # ---------------------------------------
        #               CHUNKING
        # ---------------------------------------
        chunks = chunk_text_by_sections(raw)
        
        out = []
        for i, chunk in enumerate(chunks):
            out.append({
                "id": f"{fname}_chunk_{i}",
                "doc": fname,
                "chunk_index": i,
                "text": chunk,
                "char_len": len(chunk)
            })
        return out

    except Exception as e:
        print(f"Error reading {fname}: {e}")
        return []


# =====================================================
#        PROCESS ENTIRE DIRECTORY OF DOCUMENTS
# =====================================================
def ingest_all_files(input_dir: str = 'data/raw', output_path: str = "data/chunks.json"):
    files = sorted([os.path.join(input_dir, f) for f in os.listdir(input_dir) if not f.startswith('.')])
    all_chunks = []

    print(f"Max character: {_MAX_CHAR} \nOverlap: {_OVER_LAP}")

    for p in files:
        new_chunks = ingest_single_file(p)
        all_chunks.extend(new_chunks)
        print(f" -> Created {len(new_chunks)} chunks.")

    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)
        
    print(f"Saved {len(all_chunks)} chunks to {output_path}")


# =====================================================
#                     ENTRY POINT
# =====================================================
if __name__ == "__main__":
    ingest_all_files()
