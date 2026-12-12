"""Dataset retrieval and grounded answer orchestration."""

from __future__ import annotations

from typing import Protocol

from src.llm import FALLBACK_ANSWER
from src.retriever import RetrievedDocument


class Retriever(Protocol):
    def search(self, question: str) -> list[RetrievedDocument]: ...


class AnswerGenerator(Protocol):
    def generate(self, question: str, context: str) -> str: ...


class DatasetChatbot:
    """Answer only when the retriever finds dataset context."""

    def __init__(self, retriever: Retriever, answer_generator: AnswerGenerator):
        self.retriever = retriever
        self.answer_generator = answer_generator

    def answer(self, question: str) -> tuple[str, list[RetrievedDocument]]:
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ValueError("Please enter a question.")

        sources = self.retriever.search(cleaned_question)
        if not sources:
            return FALLBACK_ANSWER, []

        context = "\n\n".join(
            f"[Source {item.document.source_id}]\n{item.document.text}"
            for item in sources
        )
        response = self.answer_generator.generate(cleaned_question, context)
        return response, sources
