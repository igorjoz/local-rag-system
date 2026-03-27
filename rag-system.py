# rag_mvp_multi_llm.py
# -*- coding: utf-8 -*-
"""
RAG MVP (multi-PDF) + LLM
- Indeksuje wszystkie PDF-y z ./data
- Retrieval (TF-IDF) + LLM, który składa spójną odpowiedź z cytatami
- Provider: OpenAI (domyślnie) lub lokalny Ollama

Uruchomienia:
  pip install PyPDF2 pdfminer.six scikit-learn numpy requests
  # jeśli OpenAI:
  pip install openai
  setx OPENAI_API_KEY "twoj_klucz"   # Windows (lub export w Bash)

  python rag_mvp_multi_llm.py --query "Kiedy urząd wzywa do pobrania odcisków palców?"
  python rag_mvp_multi_llm.py --provider ollama --model llama3
"""

import argparse
import os
import re
import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Dict, Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    import PyPDF2
except ImportError:
    PyPDF2 = None

try:
    from pdfminer.high_level import extract_text as pdfminer_extract_text
except ImportError:
    pdfminer_extract_text = None

# ---- Konfiguracja domyślna LLM ----
DEFAULT_PROVIDER = "openai"  # "openai" | "ollama"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_OLLAMA_MODEL = "llama3"
MAX_CONTEXT_CHARS = 6000      # budżet znaków dla dołączonych fragmentów do promptu

DATA_DIR = Path(__file__).resolve().parent / "data"

@dataclass
class Chunk:
    doc: str     # filename
    page: int    # 1-based
    idx: int
    text: str

def normalize_text(s: str) -> str:
    s = s.replace("\xa0", " ")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n\s*\n+", "\n\n", s)
    return s.strip()

def extract_text_per_page(pdf_path: Path) -> List[str]:
    if not pdf_path.is_file():
        raise IsADirectoryError(f"Path is not a file: {pdf_path}")
    pages: List[str] = []
    if PyPDF2 is not None:
        try:
            with pdf_path.open("rb") as f:
                reader = PyPDF2.PdfReader(f)
                for i in range(len(reader.pages)):
                    try:
                        text = reader.pages[i].extract_text() or ""
                    except Exception:
                        text = ""
                    pages.append(text)
                return pages
        except Exception:
            pass
    if pdfminer_extract_text is not None:
        full = pdfminer_extract_text(str(pdf_path))
        approx_pages = re.split(r"\f|\n{3,}", full)
        return approx_pages
    raise RuntimeError("No PDF parser available. Install PyPDF2 or pdfminer.six.")

def chunk_page_text(text: str, page_number: int, max_len: int = 700, overlap: int = 120) -> List[Chunk]:
    blocks: List[str] = []
    parts = re.split(r"(?:\n-\s+|\n•\s+|\n—\s+|\n·\s+)", "\n" + text)
    parts = [p.strip() for p in parts if p and p.strip()]
    for p in parts:
        if len(p) <= max_len:
            blocks.append(p)
        else:
            start = 0
            while start < len(p):
                end = start + max_len
                blocks.append(p[start:end])
                if end >= len(p):
                    break
                start = end - overlap
    return [Chunk(doc="", page=page_number, idx=i, text=normalize_text(b)) for i, b in enumerate(blocks)]

def build_corpus(data_dir: Path) -> Tuple[List[Chunk], TfidfVectorizer, Any]:
    pdf_files = sorted([p for p in data_dir.rglob("*.pdf") if p.is_file()])
    if not pdf_files:
        raise FileNotFoundError(f"No PDFs found under: {data_dir}")

    all_chunks: List[Chunk] = []
    for pdf in pdf_files:
        pages_text = extract_text_per_page(pdf)
        pages_text = [normalize_text(p) for p in pages_text]
        for pi, page_text in enumerate(pages_text, start=1):
            if not page_text.strip():
                continue
            chunks = chunk_page_text(page_text, page_number=pi)
            for ch in chunks:
                ch.doc = pdf.name
            all_chunks.extend(chunks)

    corpus = [c.text for c in all_chunks]
    vectorizer = TfidfVectorizer(ngram_range=(1,2), min_df=1, max_df=0.95)
    X = vectorizer.fit_transform(corpus)
    return all_chunks, vectorizer, X

def search(query: str, all_chunks: List[Chunk], vectorizer: TfidfVectorizer, X, top_k: int = 6) -> List[Tuple[Chunk, float]]:
    q_vec = vectorizer.transform([query])
    sims = cosine_similarity(q_vec, X)[0]
    top_idx = np.argsort(-sims)[:top_k]
    return [(all_chunks[i], float(sims[i])) for i in top_idx]

# ---------------- LLM warstwa ----------------

OPENAI_CLIENT = None

def ensure_openai():
    global OPENAI_CLIENT
    if OPENAI_CLIENT is None:
        # OpenAI >= 1.0 style
        from openai import OpenAI
        OPENAI_CLIENT = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    return OPENAI_CLIENT

def llm_call_openai(prompt: str, model: str) -> str:
    client = ensure_openai()
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content":
             "Jesteś asystentem odpowiadającym po polsku. "
             "Korzystasz TYLKO z dostarczonych fragmentów. "
             "Jeśli czegoś brakuje — powiedz, że nie wiesz i zasugeruj gdzie szukać."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.2,
    )
    return resp.choices[0].message.content.strip()

def llm_call_ollama(prompt: str, model: str) -> str:
    # Prosty call do lokalnego serwera Ollama (http://localhost:11434)
    import requests
    url = "http://localhost:11434/api/generate"
    data = {"model": model, "prompt": prompt, "stream": False}
    r = requests.post(url, json=data, timeout=120)
    r.raise_for_status()
    j = r.json()
    return j.get("response", "").strip()

def build_prompt(query: str, hits, max_chars: int = MAX_CONTEXT_CHARS) -> str:
    ctx, used = [], 0
    for ch, score in hits:
        piece = f"[ŹRÓDŁO file={ch.doc} page={ch.page} score={score:.4f}]\n{ch.text.strip()}\n\n"
        if used + len(piece) > max_chars and ctx:
            break
        ctx.append(piece); used += len(piece)

    return (
        "You are a multilingual assistant. Respond in the same language as the user's question.\n"
        "Use ONLY the provided sources below. If information is missing, say you don't know and suggest where to look.\n"
        "Write:\n"
        "1) A clear, thorough answer (step-by-step where helpful)\n"
        "2) 'Kroki do wykonania' / 'Steps to take' as bullet points\n"
        "3) 'Źródła' / 'Sources' listing each as: - file, page\n\n"
        f"Question:\n{query}\n\n"
        f"Sources:\n{''.join(ctx)}\n"
        "Answer:"
    )


def answer_with_llm(query: str,
                    all_chunks: List[Chunk],
                    vectorizer: TfidfVectorizer,
                    X,
                    top_k: int,
                    provider: str,
                    model: str) -> Dict[str, Any]:
    hits = search(query, all_chunks, vectorizer, X, top_k=top_k)
    prompt = build_prompt(query, hits, max_chars=MAX_CONTEXT_CHARS)

    if provider == "ollama":
        answer = llm_call_ollama(prompt, model)
    else:
        answer = llm_call_openai(prompt, model)

    # Dodatkowo zwrócimy „dowody” surowe (jeśli chcesz je pokazać w UI)
    evidence = []
    for ch, score in hits:
        snippet = re.sub(r"\s+", " ", ch.text.strip())
        if len(snippet) > 320:
            snippet = snippet[:320].rstrip() + "…"
        evidence.append({"file": ch.doc, "page": ch.page, "score": round(score, 4), "snippet": snippet})

    return {"query": query, "answer": answer, "evidence": evidence}

# ---------------- CLI ----------------

def main():
    parser = argparse.ArgumentParser(description="RAG MVP (multi-PDF) + LLM")
    parser.add_argument("--provider", type=str, default=DEFAULT_PROVIDER, choices=["openai", "ollama"],
                        help="Dostawca LLM (openai | ollama)")
    parser.add_argument("--model", type=str, default=None, help="Nazwa modelu (np. gpt-4o-mini, llama3)")
    parser.add_argument("--query", type=str, default=None, help="Pytanie do wyszukania")
    parser.add_argument("--topk", type=int, default=6, help="Liczba fragmentów do kontekstu")
    args = parser.parse_args()

    provider = args.provider
    model = args.model or (DEFAULT_OPENAI_MODEL if provider == "openai" else DEFAULT_OLLAMA_MODEL)

    print("=== RAG MVP (multi-PDF) + LLM ===")
    print("Data dir:", DATA_DIR)
    print("Provider:", provider, "| Model:", model)
    all_chunks, vectorizer, X = build_corpus(DATA_DIR)
    print("Zaindeksowane chunki:", len(all_chunks))

    def run_query(q: str):
        resp = answer_with_llm(q, all_chunks, vectorizer, X, top_k=args.topk, provider=provider, model=model)
        print("\nPytanie:", resp["query"])
        print("\nOdpowiedź LLM:\n", resp["answer"])
        print("\nDowody (TopK):")
        for b in resp["evidence"]:
            print(f"- [{b['file']} / strona {b['page']}] (score={b['score']}) {b['snippet']}")
        print()

    if args.query:
        run_query(args.query)
        return

    print("\nWpisz pytanie (albo 'exit' aby zakończyć).")
    while True:
        q = input("> ").strip()
        if not q or q.lower() in ("exit", "quit"):
            print("Bye.")
            break
        run_query(q)

if __name__ == "__main__":
    main()
