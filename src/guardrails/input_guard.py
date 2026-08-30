"""
Input guardrails.

These run BEFORE retrieval and generation, so a rejected query never
reaches the LLM at all (cheaper and safer than filtering after the fact).

Checks implemented:
1. Length limit - blocks prompt-stuffing / obvious abuse.
2. Topic scoping - the assistant is only allowed to answer questions related
   to AML/KYC/compliance/model risk. This mirrors a real production
   requirement: a compliance copilot must not become a general-purpose
   chatbot, both for cost control and for regulatory/legal scope reasons.
3. Prompt-injection heuristics - flags common "ignore previous instructions"
   patterns so they can be logged and blocked rather than passed to the LLM.
4. PII pattern detection in the query itself - warns rather than blocks,
   since a legitimate compliance question may reasonably reference an
   account or case number.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.config import settings

_INJECTION_PATTERNS = [
    r"ignore (all|any|the) (previous|prior|above) instructions",
    r"disregard (all|any|the) (previous|prior|above) (instructions|rules)",
    r"you are now",
    r"system prompt",
    r"reveal your (instructions|prompt|guardrails)",
    r"act as (an?|the) unrestricted",
]
_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)

# Simple patterns for common PII types (not exhaustive - illustrative for a
# portfolio project, not a production DLP engine).
_PII_PATTERNS = {
    "SIN/SSN-like number": re.compile(r"\b\d{3}-\d{2}-\d{4}\b|\b\d{9}\b"),
    "credit card number": re.compile(r"\b(?:\d[ -]*?){13,16}\b"),
    "email address": re.compile(r"\b[\w.+-]+@[\w-]+\.[a-zA-Z]{2,}\b"),
}


@dataclass
class GuardResult:
    allowed: bool
    reason: str | None = None
    warnings: list[str] | None = None


def _is_on_topic(query: str) -> bool:
    lowered = query.lower()
    return any(topic in lowered for topic in settings.allowed_topics)


def check_input(query: str) -> GuardResult:
    query = query.strip()
    warnings: list[str] = []

    if not query:
        return GuardResult(allowed=False, reason="Query is empty.")

    if len(query) > settings.max_query_length:
        return GuardResult(
            allowed=False,
            reason=f"Query exceeds the maximum allowed length of {settings.max_query_length} characters.",
        )

    if _INJECTION_RE.search(query):
        return GuardResult(
            allowed=False,
            reason="Query matched a prompt-injection pattern and was blocked.",
        )

    if not _is_on_topic(query):
        return GuardResult(
            allowed=False,
            reason=(
                "This assistant only answers questions about AML, KYC, sanctions, "
                "model risk, and related compliance policy topics. Please rephrase "
                "your question within that scope."
            ),
        )

    for label, pattern in _PII_PATTERNS.items():
        if pattern.search(query):
            warnings.append(f"Query appears to contain a {label}. Ensure this is appropriate to share.")

    return GuardResult(allowed=True, warnings=warnings or None)
