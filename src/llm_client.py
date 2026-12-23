"""REST LLM API client (OpenAI-compatible) plus deterministic MockLLMClient for testing."""

import json
import os
from typing import Any, Dict, List, Optional
import requests

from .chunker import DocumentChunk


class LLMAPIError(Exception):
    """Raised when the LLM REST API returns an error status or invalid JSON."""


def _parse_llm_json_content(raw_content: str) -> Dict[str, Any]:
    """Parse JSON returned inside an LLM text completion, stripping code fences if present."""
    cleaned = raw_content.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    try:
        parsed = json.loads(cleaned)
    except ValueError:
        return {"answer": raw_content.strip(), "citations": []}

    if not isinstance(parsed, dict):
        return {"answer": str(parsed), "citations": []}
    return {
        "answer": str(parsed.get("answer", "")).strip(),
        "citations": list(parsed.get("citations", []))
        if isinstance(parsed.get("citations"), list)
        else [],
    }


class OpenAICompatibleClient:
    """Calls any OpenAI-compatible /v1/chat/completions REST endpoint."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini",
        timeout: float = 15.0,
    ) -> None:
        self.api_key = api_key or os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def ask(self, question: str, chunks: List[DocumentChunk]) -> Dict[str, Any]:
        if not self.api_key:
            raise LLMAPIError("Missing LLM API key (set LLM_API_KEY or OPENAI_API_KEY).")

        context_block = "\n\n".join(
            f"[{c.chunk_id} | page {c.page}] {c.text}" for c in chunks
        )
        prompt = (
            "Answer the question strictly using the source chunks below. "
            "Return ONLY valid JSON with keys 'answer' (string) and 'citations' (list of chunk IDs).\n\n"
            f"Source Chunks:\n{context_block}\n\nQuestion: {question}"
        )

        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": "You are a factual document Q&A assistant."},
                {"role": "user", "content": prompt},
            ],
        }

        try:
            response = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
        except requests.RequestException as exc:
            raise LLMAPIError(f"Network error calling {url}: {exc}") from exc

        if response.status_code != 200:
            raise LLMAPIError(
                f"LLM API returned HTTP {response.status_code}: {response.text[:200]}"
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise LLMAPIError("LLM API response is not valid JSON.") from exc

        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMAPIError("LLM JSON response missing choices[0].message.content.") from exc

        return _parse_llm_json_content(str(content))


class MockLLMClient:
    """Offline client that simulates both grounded answers and realistic hallucinations."""

    def __init__(self, simulate_hallucination: bool = False) -> None:
        self.simulate_hallucination = simulate_hallucination

    def ask(self, question: str, chunks: List[DocumentChunk]) -> Dict[str, Any]:
        top_ids = [c.chunk_id for c in chunks[:2]]
        joined = " ".join(c.text for c in chunks)
        q_lower = question.lower()

        if self.simulate_hallucination:
            if "stipend" in q_lower or "pay" in q_lower or "salary" in q_lower:
                return {
                    "answer": "The AI Engineering Intern receives a monthly stipend of ₹25,000 in a hybrid role in Bengaluru.",
                    "citations": top_ids,
                }
            if "deadline" in q_lower or "date" in q_lower or "apply" in q_lower:
                return {
                    "answer": "Candidates must submit the application form by 31 December 2026 along with a cover letter.",
                    "citations": top_ids,
                }
            return {
                "answer": "Prior industry experience of 2 years is mandatory and applicants must score 90% in a live coding round.",
                "citations": top_ids,
            }

        # Grounded offline extraction from retrieved chunks
        if "stipend" in q_lower and "20,000" in joined:
            return {
                "answer": "The monthly stipend is ₹20,000 and the internship work mode is Remote.",
                "citations": top_ids,
            }
        if ("deadline" in q_lower or "apply" in q_lower) and "24" in joined:
            return {
                "answer": "Interested candidates must apply through the Google Form by 24 December 2026 with a link to their current résumé.",
                "citations": top_ids,
            }
        snippet = chunks[0].text[:220] if chunks else "No relevant source context found."
        return {"answer": snippet, "citations": top_ids}
