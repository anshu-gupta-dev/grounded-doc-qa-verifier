"""Tests for chunk retrieval, REST LLM client checks, and hallucination detection."""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading

import pytest

from src.chunker import DocumentChunk, chunk_pages, retrieve_top_chunks
from src.llm_client import LLMAPIError, OpenAICompatibleClient
from src.qa_pipeline import answer_and_verify
from src.verifier import verify_answer_against_sources


class _MockOpenAIHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        model = body.get("model", "")
        if model == "server-error":
            self.send_response(503)
            self.end_headers()
            self.wfile.write(b"Service Unavailable")
            return
        if model == "bad-json":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"not-json")
            return

        payload = {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "answer": "The stipend is ₹20,000 per month and work mode is Remote.",
                                "citations": ["p1_c1"],
                            }
                        )
                    }
                }
            ]
        }
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(payload).encode("utf-8"))

    def log_message(self, format: str, *args: object) -> None:
        return


@pytest.fixture(scope="module")
def mock_llm_url():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{port}/v1"
    server.shutdown()
    server.server_close()


def test_grounded_answer_passes_verification() -> None:
    doc = Path(__file__).resolve().parent.parent / "sample_docs" / "internship_notice.txt"
    result = answer_and_verify(
        doc_path=doc,
        question="What is the monthly stipend and work mode?",
        simulate_hallucination=False,
    )
    assert result["verification"]["verdict"] == "GROUNDED"
    assert result["verification"]["grounding_score"] == 1.0
    assert not result["verification"]["contradicted_claims"]


def test_hallucinated_stipend_and_work_mode_detected() -> None:
    doc = Path(__file__).resolve().parent.parent / "sample_docs" / "internship_notice.txt"
    result = answer_and_verify(
        doc_path=doc,
        question="What is the monthly stipend and work mode?",
        simulate_hallucination=True,
    )
    ver = result["verification"]
    assert ver["verdict"] == "HALLUCINATION_DETECTED"
    assert any(c["claim"] == "25000" for c in ver["contradicted_claims"])
    assert any(c["claim"] == "hybrid" for c in ver["contradicted_claims"])


def test_hallucinated_deadline_detected() -> None:
    chunks = [
        DocumentChunk(
            chunk_id="p1_c1",
            page=1,
            text="Apply via Google Form by 24 December 2026.",
        )
    ]
    report = verify_answer_against_sources(
        answer="Submit the form by 31 December 2026.",
        citations=["p1_c1"],
        chunks=chunks,
    )
    assert report["verdict"] == "HALLUCINATION_DETECTED"
    assert report["contradicted_claims"][0]["claim"] == "2026-12-31"


def test_missing_citation_flagged() -> None:
    chunks = chunk_pages([{"page": 1, "text": "Stipend is 20,000 per month."}])
    report = verify_answer_against_sources(
        answer="Stipend is 20,000 per month.",
        citations=["p9_c99"],
        chunks=chunks,
    )
    assert "p9_c99" in report["missing_citations"]
    assert report["verdict"] == "PARTIALLY_GROUNDED"


def test_openai_compatible_rest_client(mock_llm_url: str) -> None:
    chunks = [DocumentChunk(chunk_id="p1_c1", page=1, text="Stipend: ₹20,000 Remote.")]
    client = OpenAICompatibleClient(api_key="test-key", base_url=mock_llm_url, model="demo")
    res = client.ask("What is the stipend?", chunks)
    assert "20,000" in res["answer"]
    assert res["citations"] == ["p1_c1"]

    err_client = OpenAICompatibleClient(
        api_key="test-key", base_url=mock_llm_url, model="server-error"
    )
    with pytest.raises(LLMAPIError, match="HTTP 503"):
        err_client.ask("What is the stipend?", chunks)

    bad_json_client = OpenAICompatibleClient(
        api_key="test-key", base_url=mock_llm_url, model="bad-json"
    )
    with pytest.raises(LLMAPIError, match="not valid JSON"):
        bad_json_client.ask("What is the stipend?", chunks)


def test_retriever_returns_relevant_chunk() -> None:
    chunks = [
        DocumentChunk(chunk_id="p1_c1", page=1, text="Company overview and remote culture."),
        DocumentChunk(chunk_id="p1_c2", page=1, text="Monthly stipend is 20,000 INR."),
    ]
    top = retrieve_top_chunks("What is the monthly stipend?", chunks, top_k=1)
    assert top[0].chunk_id == "p1_c2"
