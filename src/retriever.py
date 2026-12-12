"""Sentence Transformer embeddings and FAISS semantic retrieval."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from src.data_loader import FAQDocument


class Encoder(Protocol):
    def encode(self, sentences: list[str], **kwargs: object) -> np.ndarray: ...


@dataclass(frozen=True)
class RetrievedDocument:
    document: FAQDocument
    score: float


class FaissRetriever:
    """Retrieve FAQ rows by cosine similarity using normalized FAISS vectors."""

    def __init__(
        self,
        documents: list[FAQDocument],
        encoder: Encoder,
        top_k: int = 3,
        similarity_threshold: float = 0.35,
    ) -> None:
        if not documents:
            raise ValueError("The dataset contains no usable FAQ records.")
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        if not -1.0 <= similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be between -1 and 1.")

        import faiss

        self.documents = documents
        self.encoder = encoder
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold
        vectors = self._encode([document.text for document in documents])
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def _encode(self, texts: list[str]) -> np.ndarray:
        vectors = np.asarray(
            self.encoder.encode(
                texts,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            ),
            dtype=np.float32,
        )
        if vectors.ndim != 2 or vectors.shape[0] != len(texts):
            raise ValueError("The embedding model returned an invalid vector shape.")
        return np.ascontiguousarray(vectors)

    def search(self, question: str) -> list[RetrievedDocument]:
        """Return the highest-scoring rows above the configured threshold."""
        query = question.strip()
        if not query:
            return []

        query_vector = self._encode([query])
        scores, indices = self.index.search(query_vector, min(self.top_k, len(self.documents)))
        results: list[RetrievedDocument] = []
        for score, index in zip(scores[0], indices[0]):
            if index < 0 or float(score) < self.similarity_threshold:
                continue
            results.append(
                RetrievedDocument(
                    document=self.documents[int(index)],
                    score=float(score),
                )
            )
        return results
