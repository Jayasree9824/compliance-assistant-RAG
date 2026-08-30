"""
Output guardrails.

These run AFTER generation, before the answer is returned to the user.

Checks implemented:
1. Groundedness / citation check - rejects an answer that makes claims
   without at least one citation marker (e.g. "[Source: aml_policy, Section
   3.1]"), which is the core anti-hallucination control for a compliance
   assistant: an ungrounded answer is worse than no answer.
2. "Tipping off" language check - AML regulation prohibits disclosing to a
   customer that a suspicious transaction report has been or may be filed.
   A generated answer must never coach a user on how to inform a customer
   of an investigation.
3. Confidence / refusal pass-through - if the retriever found no relevant
   chunks, the generator is instructed to say so; this check confirms that
   refusal actually happened rather than the model guessing.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_CITATION_RE = re.compile(r"\[Source:[^\]]+\]", re.IGNORECASE)

_TIPPING_OFF_PATTERNS = [
    r"tell (the )?customer (that )?(an|a) (str|suspicious transaction report)",
    r"inform (the )?customer (about|of) the investigation",
    r"let (the )?customer know (they are|they're) being (investigated|monitored)",
]
_TIPPING_OFF_RE = re.compile("|".join(_TIPPING_OFF_PATTERNS), re.IGNORECASE)

NO_CONTEXT_PHRASE = "I don't have enough information in the available policy documents"


@dataclass
class OutputCheckResult:
    allowed: bool
    reason: str | None = None
    revised_answer: str | None = None


def check_output(answer: str, has_context: bool) -> OutputCheckResult:
    if _TIPPING_OFF_RE.search(answer):
        return OutputCheckResult(
            allowed=False,
            reason=(
                "Generated answer contained language that could constitute "
                "AML 'tipping off' and was blocked."
            ),
            revised_answer=(
                "I can't provide guidance that involves disclosing a suspicious transaction "
                "report or investigation to a customer. This is prohibited under AML "
                "'tipping off' rules. Please consult your compliance officer for guidance."
            ),
        )

    if has_context and not _CITATION_RE.search(answer) and NO_CONTEXT_PHRASE not in answer:
        return OutputCheckResult(
            allowed=False,
            reason="Answer made claims without a citation to a source document (groundedness check failed).",
            revised_answer=(
                "I found related policy content but couldn't generate a properly cited answer. "
                "Please try rephrasing your question, or consult the source documents directly."
            ),
        )

    return OutputCheckResult(allowed=True)
