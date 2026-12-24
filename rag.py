"""Small RAG pipeline: PDFs in docs/ -> chunks -> embeddings -> FAISS -> Gemini."""
from pathlib import Path

import faiss
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from google import genai
from google.genai import errors

# tried in order: if one is busy or unavailable, the next is used
MODELS = ["gemini-3.6-flash", "gemini-3.5-flash-lite", "gemini-3.8-flash"]


def chunk(text, size=800, overlap=150):
    text = " ".join(text.split())
    return [text[i:i + size] for i in range(0, len(text), size - overlap)]


def build_index(folder="docs"):
    chunks = []
    for pdf in sorted(Path(folder).glob("*.pdf")):
        for number, page in enumerate(PdfReader(pdf).pages, 1):
            chunks += [(pdf.name, number, c) for c in chunk(page.extract_text() or "")]
    if not chunks:
        return None
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    vectors = embedder.encode([c[2] for c in chunks], normalize_embeddings=True)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return embedder, index, chunks


def retrieve(store, question, k=4):
    embedder, index, chunks = store
    query = embedder.encode([question], normalize_embeddings=True)
    _, ids = index.search(query, min(k, len(chunks)))
    return [chunks[i] for i in ids[0]]


def answer(store, question, api_key):
    hits = retrieve(store, question)
    context = "\n\n".join(f"[{name}, page {page}] {text}" for name, page, text in hits)
    prompt = (
        "Answer using only the context. Use plain English. Do not put citations or file names inside the answer. End with one line starting 'Source:' that names each guide you used once, in readable words, with page numbers. If the context does not "
        "contain the answer, say you don't know. Do not diagnose or give personal medical "
        f"advice.\n\nContext:\n{context}\n\nQuestion: {question}"
    )
    with genai.Client(api_key=api_key) as client:
        for model in MODELS:
            try:
                reply = client.models.generate_content(model=model, contents=prompt)
                return reply.text, hits
            except errors.APIError as e:
                if e.code not in (404, 429, 500, 503):
                    raise
    return "The AI service is busy right now. Please try again in a minute.", hits