"""Verify LLM answers against source document chunks to detect hallucinations."""

import re
from typing import Any, Dict, List

from .chunker import DocumentChunk

MONTH_MAP = {
    "jan": "01", "january": "01",
    "feb": "02", "february": "02",
    "mar": "03", "march": "03",
    "apr": "04", "april": "04",
    "may": "05",
    "jun": "06", "june": "06",
    "jul": "07", "july": "07",
    "aug": "08", "august": "08",
    "sep": "09", "sept": "09", "september": "09",
    "oct": "10", "october": "10",
    "nov": "11", "november": "11",
    "dec": "12", "december": "12",
}


def _normalize_number(token: str) -> str:
    return token.replace(",", "").strip()


def _extract_dates(text: str) -> List[str]:
    """Normalize common date strings like '24th Dec 2026', '24-12-2026', '2026-12-24'."""
    dates: List[str] = []
    # Pattern 1: 24th Dec 2026 / 24 December 2026
    for match in re.finditer(
        r"\b(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]+)'?\s*,?\s*(\d{4})\b", text
    ):
        day, month_raw, year = match.groups()
        month = MONTH_MAP.get(month_raw.lower())
        if month:
            dates.append(f"{year}-{month}-{int(day):02d}")
    # Pattern 2: DD-MM-YYYY
    for match in re.finditer(r"\b(\d{2})-(\d{2})-(\d{4})\b", text):
        day, month, year = match.groups()
        dates.append(f"{year}-{month}-{day}")
    # Pattern 3: YYYY-MM-DD
    for match in re.finditer(r"\b(\d{4})-(\d{2})-(\d{2})\b", text):
        year, month, day = match.groups()
        dates.append(f"{year}-{month}-{day}")
    return list(dict.fromkeys(dates))


def _extract_numeric_claims(text: str) -> List[str]:
    """Extract standalone numbers and currency amounts (excluding years already handled as dates)."""
    raw_nums = re.findall(r"(?:₹|\$|€)?\s*\d[\d,]*(?:\.\d+)?", text)
    cleaned: List[str] = []
    for item in raw_nums:
        norm = _normalize_number(re.sub(r"[₹$€\s]", "", item))
        if norm and not (len(norm) == 4 and norm.startswith("20")):
            cleaned.append(norm)
    return list(dict.fromkeys(cleaned))


def _extract_domain_keywords(text: str) -> List[str]:
    """Extract key capitalized terms or domain words that should appear in source chunks."""
    candidates = re.findall(r"\b(?:Remote|Hybrid|Onsite|Bengaluru|Faridabad|Python|SQL|Git|pandas)\b", text, flags=re.IGNORECASE)
    return list(dict.fromkeys(c.lower() for c in candidates))


def verify_answer_against_sources(
    answer: str,
    citations: List[str],
    chunks: List[DocumentChunk],
) -> Dict[str, Any]:
    """Compare factual claims in an LLM answer against the source chunks.

    Returns a detailed verification report identifying VERIFIED, CONTRADICTED,
    and UNSUPPORTED claims so hallucinations cannot pass silently.
    """
    if not answer or not answer.strip():
        return {
            "verdict": "UNVERIFIABLE",
            "grounding_score": 0.0,
            "verified_claims": [],
            "contradicted_claims": [],
            "unsupported_claims": ["Empty answer returned by model."],
            "missing_citations": [],
        }

    chunk_map = {c.chunk_id: c for c in chunks}
    valid_citations = [cid for cid in citations if cid in chunk_map]
    missing_citations = [cid for cid in citations if cid not in chunk_map]

    # Check against cited chunks if provided and valid; also compare against full chunks
    target_chunks = [chunk_map[cid] for cid in valid_citations] if valid_citations else chunks
    source_text = " ".join(c.text for c in target_chunks)
    full_source_text = " ".join(c.text for c in chunks)

    source_dates = _extract_dates(full_source_text)
    source_numbers = _extract_numeric_claims(full_source_text)
    source_lower = full_source_text.lower()

    verified_claims: List[Dict[str, str]] = []
    contradicted_claims: List[Dict[str, str]] = []
    unsupported_claims: List[Dict[str, str]] = []

    # 1. Verify dates
    for ans_date in _extract_dates(answer):
        if ans_date in _extract_dates(source_text) or ans_date in source_dates:
            verified_claims.append({"type": "date", "claim": ans_date, "evidence": ans_date})
        elif source_dates:
            contradicted_claims.append(
                {
                    "type": "date",
                    "claim": ans_date,
                    "reason": f"Answer states '{ans_date}', but source document contains {source_dates}.",
                }
            )
        else:
            unsupported_claims.append(
                {"type": "date", "claim": ans_date, "reason": "Date not present in source document."}
            )

    # 2. Verify numbers / currency values
    for ans_num in _extract_numeric_claims(answer):
        if ans_num in source_numbers:
            verified_claims.append({"type": "number", "claim": ans_num, "evidence": ans_num})
        elif source_numbers:
            contradicted_claims.append(
                {
                    "type": "number",
                    "claim": ans_num,
                    "reason": f"Answer states '{ans_num}', but source numbers are {source_numbers}.",
                }
            )
        else:
            unsupported_claims.append(
                {"type": "number", "claim": ans_num, "reason": "Numeric value not found in source."}
            )

    # 3. Verify key mode/location/skill claims
    for kw in _extract_domain_keywords(answer):
        if kw in source_lower:
            verified_claims.append({"type": "keyword", "claim": kw, "evidence": kw})
        elif kw in ("hybrid", "onsite") and "remote" in source_lower:
            contradicted_claims.append(
                {
                    "type": "work_mode",
                    "claim": kw,
                    "reason": "Answer mentions 'hybrid/onsite', while source specifies 'Remote'.",
                }
            )
        else:
            unsupported_claims.append(
                {"type": "keyword", "claim": kw, "reason": f"Term '{kw}' not found in source document."}
            )

    # Fallback check: if no structured claims were extracted, check sentence-token overlap
    total_claims = len(verified_claims) + len(contradicted_claims) + len(unsupported_claims)
    if total_claims == 0:
        ans_words = set(re.findall(r"[a-z]{4,}", answer.lower()))
        src_words = set(re.findall(r"[a-z]{4,}", source_lower))
        overlap_ratio = len(ans_words & src_words) / max(len(ans_words), 1)
        if overlap_ratio >= 0.45:
            verified_claims.append(
                {"type": "lexical_overlap", "claim": "Answer wording", "evidence": f"{overlap_ratio:.0%} overlap"}
            )
        else:
            unsupported_claims.append(
                {"type": "lexical_overlap", "claim": "Answer wording", "reason": f"Only {overlap_ratio:.0%} overlap with source."}
            )
        total_claims = 1

    grounding_score = round(len(verified_claims) / max(total_claims, 1), 2)

    if contradicted_claims or unsupported_claims or missing_citations:
        verdict = "HALLUCINATION_DETECTED" if contradicted_claims else "PARTIALLY_GROUNDED"
    else:
        verdict = "GROUNDED"

    return {
        "verdict": verdict,
        "grounding_score": grounding_score,
        "verified_claims": verified_claims,
        "contradicted_claims": contradicted_claims,
        "unsupported_claims": unsupported_claims,
        "missing_citations": missing_citations,
    }
