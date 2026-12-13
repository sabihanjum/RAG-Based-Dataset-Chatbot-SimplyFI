from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest

from src.chatbot import DatasetChatbot
from src.data_loader import FAQDocument, load_faq_dataset
from src.llm import FALLBACK_ANSWER
from src.retriever import FaissRetriever, OnnxSentenceEncoder, RetrievedDocument


class FakeRetriever:
    def __init__(self, results: list[RetrievedDocument]):
        self.results = results
        self.questions: list[str] = []

    def search(self, question: str) -> list[RetrievedDocument]:
        self.questions.append(question)
        return self.results


class FakeGenerator:
    def __init__(self, answer: str = "The college offers B.Tech programs."):
        self.answer_text = answer
        self.calls: list[tuple[str, str]] = []

    def generate(self, question: str, context: str) -> str:
        self.calls.append((question, context))
        return self.answer_text


class KeywordEncoder:
    def encode(self, sentences: list[str], **kwargs: object) -> np.ndarray:
        vectors = np.zeros((len(sentences), 3), dtype=np.float32)
        for row, sentence in enumerate(sentences):
            normalized = sentence.casefold()
            if "hostel" in normalized or "housing" in normalized:
                vectors[row, 0] = 1
            if "admission" in normalized or "entrance" in normalized:
                vectors[row, 1] = 1
            if "weather" in normalized:
                vectors[row, 2] = 1
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.where(norms == 0, 1, norms)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def test_loader_drops_empty_and_duplicate_rows(tmp_path: Path) -> None:
    path = tmp_path / "faq.csv"
    _write_csv(
        path,
        ["question", "answer"],
        [
            {"question": " What courses? ", "answer": " B.Tech "},
            {"question": "what courses?", "answer": "b.tech"},
            {"question": "", "answer": "Missing question"},
            {"question": "Missing answer", "answer": None},
        ],
    )

    documents = load_faq_dataset(path)

    assert len(documents) == 1
    assert documents[0].source_id == 0
    assert documents[0].question == "What courses?"
    assert documents[0].answer == "B.Tech"
    assert "Question: What courses?" in documents[0].text


def test_loader_supports_json_and_preserves_source_ids(tmp_path: Path) -> None:
    path = tmp_path / "faq.json"
    path.write_text(
        json.dumps(
            [
                {"question": "", "answer": "Ignored"},
                {"question": "Library hours?", "answer": "8am to 10pm"},
            ]
        ),
        encoding="utf-8",
    )

    documents = load_faq_dataset(path)

    assert len(documents) == 1
    assert documents[0].source_id == 1
    assert documents[0].question == "Library hours?"


def test_loader_rejects_missing_required_columns(tmp_path: Path) -> None:
    path = tmp_path / "invalid.csv"
    _write_csv(path, ["prompt"], [{"prompt": "Question"}])

    with pytest.raises(ValueError, match="missing required column"):
        load_faq_dataset(path)


def test_supported_question_passes_only_retrieved_context_to_generator() -> None:
    source = RetrievedDocument(
        FAQDocument(4, "What courses are offered?", "B.Tech programs are offered."),
        score=0.82,
    )
    retriever = FakeRetriever([source])
    generator = FakeGenerator()
    chatbot = DatasetChatbot(retriever, generator)

    answer, sources = chatbot.answer("Which programs can I study?")

    assert answer == generator.answer_text
    assert sources == [source]
    assert generator.calls == [
        (
            "Which programs can I study?",
            "[Source 4]\nQuestion: What courses are offered?\n"
            "Answer: B.Tech programs are offered.",
        )
    ]


def test_unsupported_question_returns_fallback_without_calling_llm() -> None:
    retriever = FakeRetriever([])
    generator = FakeGenerator()
    chatbot = DatasetChatbot(retriever, generator)

    answer, sources = chatbot.answer("What is the weather today?")

    assert answer == FALLBACK_ANSWER
    assert sources == []
    assert generator.calls == []


def test_blank_question_is_rejected() -> None:
    chatbot = DatasetChatbot(FakeRetriever([]), FakeGenerator())

    with pytest.raises(ValueError, match="enter a question"):
        chatbot.answer("   ")


def test_faiss_retrieval_returns_matching_source_and_filters_weak_matches() -> None:
    documents = [
        FAQDocument(2, "What hostel facilities are available?", "On-campus hostels."),
        FAQDocument(7, "What is the admission process?", "Use the online application."),
    ]
    retriever = FaissRetriever(
        documents,
        KeywordEncoder(),
        top_k=2,
        similarity_threshold=0.5,
    )

    matching = retriever.search("student housing")
    unrelated = retriever.search("weather forecast")

    assert [result.document.source_id for result in matching] == [2]
    assert matching[0].score == pytest.approx(1.0)
    assert unrelated == []


def test_onnx_mean_pool_ignores_padding_and_normalizes() -> None:
    token_embeddings = np.array(
        [[[3.0, 0.0], [1.0, 4.0], [100.0, 100.0]]],
        dtype=np.float32,
    )
    attention_mask = np.array([[1, 1, 0]], dtype=np.int64)

    pooled = OnnxSentenceEncoder._mean_pool(
        token_embeddings, attention_mask, normalize=True
    )

    expected = np.array([[2.0, 2.0]], dtype=np.float32)
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    assert pooled.shape == (1, 2)
    assert np.allclose(pooled, expected)
