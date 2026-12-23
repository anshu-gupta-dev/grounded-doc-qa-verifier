# Grounded Document Q&A Verifier

A document Q&A pipeline that chunks PDF or text files, retrieves relevant passages, queries an OpenAI-compatible chat completions endpoint, and checks factual claims in the model's answer against the source chunks.

## Why verification is included

Language models often produce fluent answers with wrong numbers, shifted dates, or assumptions pulled from pretraining rather than the provided document. `src/verifier.py` adds a deterministic post-check over the raw model output before returning it:

1. **Chunking & Citations (`src/chunker.py`):** Splits PDF/TXT pages into overlapping chunks with IDs like `p1_c1` and ranks them by keyword overlap.
2. **LLM Client (`src/llm_client.py`):** Sends retrieved chunks to `/v1/chat/completions`, checks HTTP status and JSON parsing, and extracts `{answer, citations}`. Includes a `MockLLMClient` for offline runs and tests.
3. **Claim Checker (`src/verifier.py`):** Extracts dates, numbers/currency amounts, and key attributes from the response, compares them against the source text, and returns a `GROUNDED`, `PARTIALLY_GROUNDED`, or `HALLUCINATION_DETECTED` verdict with contradiction details.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

Offline run against a sample document:

```bash
python -m src.qa_pipeline --doc sample_docs/internship_notice.txt --question "What is the monthly stipend and work mode?"
```

Test how the verifier catches contradicted numbers/attributes:

```bash
python -m src.qa_pipeline --doc sample_docs/internship_notice.txt --question "What is the monthly stipend and work mode?" --simulate-hallucination
```

Live API run (any OpenAI-compatible endpoint):

```bash
LLM_API_KEY=your_api_key python -m src.qa_pipeline --doc sample_docs/internship_notice.txt --question "What is the deadline?" --live-api
```

## Tests

```bash
pytest -v
```
