"""CLI and orchestration for Source-Grounded Document Q&A."""

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from .chunker import chunk_pages, load_document_pages, retrieve_top_chunks
from .llm_client import MockLLMClient, OpenAICompatibleClient
from .verifier import verify_answer_against_sources


def answer_and_verify(
    doc_path: str | Path,
    question: str,
    use_live_api: bool = False,
    simulate_hallucination: bool = False,
    top_k: int = 3,
) -> Dict[str, Any]:
    """Load document, retrieve chunks, query LLM, and verify every factual claim."""
    pages = load_document_pages(doc_path)
    chunks = chunk_pages(pages)
    retrieved = retrieve_top_chunks(question, chunks, top_k=top_k)

    client = (
        OpenAICompatibleClient()
        if use_live_api
        else MockLLMClient(simulate_hallucination=simulate_hallucination)
    )
    llm_response = client.ask(question, retrieved)
    verification = verify_answer_against_sources(
        answer=llm_response["answer"],
        citations=llm_response["citations"],
        chunks=chunks,
    )

    return {
        "document": Path(doc_path).name,
        "question": question,
        "retrieved_chunk_ids": [c.chunk_id for c in retrieved],
        "llm_answer": llm_response["answer"],
        "citations": llm_response["citations"],
        "verification": verification,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a question over a PDF/TXT document and verify grounding.")
    parser.add_argument("--doc", required=True, help="Path to PDF or TXT source document")
    parser.add_argument("--question", required=True, help="Question to ask")
    parser.add_argument("--live-api", action="store_true", help="Call live OpenAI-compatible REST endpoint")
    parser.add_argument(
        "--simulate-hallucination",
        action="store_true",
        help="Simulate a convincing but wrong LLM answer to test verification",
    )
    args = parser.parse_args()

    result = answer_and_verify(
        doc_path=args.doc,
        question=args.question,
        use_live_api=args.live_api,
        simulate_hallucination=args.simulate_hallucination,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
