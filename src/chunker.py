"""Document loader, text chunker, and lightweight keyword retriever."""

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Dict, List

from pypdf import PdfReader

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "to",
    "for", "of", "and", "or", "with", "by", "from", "what", "when", "where",
    "who", "how", "why", "this", "that", "it", "be", "as", "will", "can",
}


@dataclass
class DocumentChunk:
    chunk_id: str
    page: int
    text: str


def load_document_pages(file_path: str | Path) -> List[Dict[str, object]]:
    """Load pages from a PDF or plain-text/markdown document."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        pages = []
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append({"page": idx, "text": text})
        if not pages:
            raise ValueError(f"No extractable text found in PDF: {path.name}")
        return pages

    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Document is empty: {path.name}")
    return [{"page": 1, "text": text}]


def chunk_pages(
    pages: List[Dict[str, object]], chunk_size: int = 450, overlap: int = 80
) -> List[DocumentChunk]:
    """Split pages into overlapping text chunks with deterministic chunk IDs."""
    if chunk_size <= overlap:
        raise ValueError("chunk_size must be greater than overlap")

    chunks: List[DocumentChunk] = []
    for page_obj in pages:
        page_num = int(page_obj["page"])
        text = re.sub(r"\s+", " ", str(page_obj["text"])).strip()
        start = 0
        idx = 1
        while start < len(text):
            end = min(start + chunk_size, len(text))
            snippet = text[start:end].strip()
            if snippet:
                chunks.append(
                    DocumentChunk(chunk_id=f"p{page_num}_c{idx}", page=page_num, text=snippet)
                )
            if end == len(text):
                break
            start = max(end - overlap, start + 1)
            idx += 1
    return chunks


def _tokenize(text: str) -> List[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


def retrieve_top_chunks(
    question: str, chunks: List[DocumentChunk], top_k: int = 3
) -> List[DocumentChunk]:
    """Rank chunks by keyword overlap with the question."""
    if not question.strip() or not chunks:
        return []

    query_terms = set(_tokenize(question))
    if not query_terms:
        return chunks[:top_k]

    scored = []
    for chunk in chunks:
        chunk_terms = _tokenize(chunk.text)
        overlap_count = sum(1 for term in chunk_terms if term in query_terms)
        unique_hits = len(query_terms.intersection(chunk_terms))
        score = unique_hits * 3 + overlap_count
        scored.append((score, chunk))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    relevant = [chunk for score, chunk in scored if score > 0][:top_k]
    return relevant if relevant else chunks[: min(top_k, len(chunks))]
