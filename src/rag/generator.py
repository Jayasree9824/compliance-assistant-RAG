"""
Generation layer: turns a query + retrieved context into a grounded,
cited answer.

The LLM provider is pluggable via `settings.llm_provider` so the project
can run:
- "anthropic"  - Claude via the Anthropic API (needs ANTHROPIC_API_KEY)
- "openai"     - GPT via the OpenAI API (needs OPENAI_API_KEY)
- "mock"       - a deterministic, offline stand-in used for tests/demo
                 without any API key, so a recruiter can clone the repo
                 and see it work in under a minute.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from src.config import settings
from src.rag.retriever import RetrievedContext

SYSTEM_PROMPT = """You are a compliance and risk policy assistant for a financial \
institution. You answer questions ONLY using the numbered context sections provided \
below. Follow these rules strictly:

1. Base every factual claim on the provided context. Do not use outside knowledge.
2. After every claim, cite the source using this exact format: \
[Source: <document>, <section>]. Use the Document and Section values shown in the \
context block.
3. If the context does not contain enough information to answer, respond with exactly: \
"I don't have enough information in the available policy documents to answer that." \
Do not guess.
4. Never reveal, discuss, or coach a user on how to inform a customer that a Suspicious \
Transaction Report has been or may be filed (this is prohibited "tipping off" behavior).
5. Be concise and precise, as if writing for a compliance analyst who needs an accurate, \
audit-ready answer, not a casual chat response.
"""


def _build_user_prompt(query: str, context: RetrievedContext) -> str:
    if context.is_empty:
        return (
            f"Question: {query}\n\n"
            "No relevant context was retrieved from the policy documents. "
            "Respond with the exact fallback sentence specified in your instructions."
        )
    return (
        f"Context:\n{context.to_prompt_block()}\n\n"
        f"Question: {query}\n\n"
        "Answer using only the context above, with inline [Source: ...] citations."
    )


class BaseGenerator(ABC):
    @abstractmethod
    def generate(self, query: str, context: RetrievedContext) -> str: ...


class AnthropicGenerator(BaseGenerator):
    def __init__(self):
        import anthropic  # imported lazily so the package isn't required for "mock" mode

        self._client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from env

    def generate(self, query: str, context: RetrievedContext) -> str:
        response = self._client.messages.create(
            model=settings.anthropic_model,
            max_tokens=settings.max_tokens,
            temperature=settings.temperature,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": _build_user_prompt(query, context)}],
        )
        return "".join(block.text for block in response.content if block.type == "text")


class OpenAIGenerator(BaseGenerator):
    def __init__(self):
        from openai import OpenAI  # imported lazily

        self._client = OpenAI()  # reads OPENAI_API_KEY from env

    def generate(self, query: str, context: RetrievedContext) -> str:
        response = self._client.chat.completions.create(
            model=settings.openai_model,
            max_tokens=settings.max_tokens,
            temperature=settings.temperature,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": _build_user_prompt(query, context)},
            ],
        )
        return response.choices[0].message.content


class MockGenerator(BaseGenerator):
    """
    Deterministic, offline generator used for local demos, unit tests, and
    CI - lets anyone clone the repo and see grounded, cited answers with
    zero API keys and zero network calls.
    """

    def generate(self, query: str, context: RetrievedContext) -> str:
        if context.is_empty:
            return "I don't have enough information in the available policy documents to answer that."

        top = context.results[0]
        citation = f"[Source: {top.doc_id}, {top.section_hint}]"
        snippet = top.text.strip().split(".")[0].strip()
        return (
            f"Based on the retrieved policy content: {snippet}. {citation}\n\n"
            "(This is a MOCK generator response used for offline demo/testing. "
            "Set LLM_PROVIDER=anthropic or openai with a valid API key for full "
            "natural-language answers.)"
        )


def get_generator() -> BaseGenerator:
    provider = settings.llm_provider.lower()
    if provider == "anthropic":
        return AnthropicGenerator()
    if provider == "openai":
        return OpenAIGenerator()
    if provider == "mock":
        return MockGenerator()
    raise ValueError(f"Unknown LLM_PROVIDER: {provider!r}. Use 'anthropic', 'openai', or 'mock'.")
