"""ONNX sentence embeddings and FAISS semantic retrieval."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from src.data_loader import FAQDocument


class Encoder(Protocol):
    def encode(self, sentences: list[str], **kwargs: object) -> np.ndarray: ...


class OnnxSentenceEncoder:
    """Lightweight CPU sentence encoder backed by ONNX Runtime (no PyTorch)."""

    def __init__(
        self,
        model_id: str = "Qdrant/all-MiniLM-L6-v2-onnx",
        model_file: str = "model.onnx",
        tokenizer_file: str = "tokenizer.json",
        max_length: int = 256,
        batch_size: int = 32,
    ) -> None:
        if max_length < 1:
            raise ValueError("max_length must be at least 1.")
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1.")

        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        tokenizer_path = hf_hub_download(repo_id=model_id, filename=tokenizer_file)
        model_path = hf_hub_download(repo_id=model_id, filename=model_file)

        self.tokenizer = Tokenizer.from_file(tokenizer_path)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        self.tokenizer.enable_truncation(max_length=max_length)

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False

        self.session = ort.InferenceSession(
            model_path,
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self._input_names = {item.name for item in self.session.get_inputs()}
        self.batch_size = batch_size

    @staticmethod
    def _mean_pool(
        token_embeddings: np.ndarray,
        attention_mask: np.ndarray,
        normalize: bool = True,
    ) -> np.ndarray:
        mask = attention_mask[..., None].astype(np.float32)
        summed = (token_embeddings * mask).sum(axis=1)
        counts = np.clip(mask.sum(axis=1), 1e-9, None)
        pooled = (summed / counts).astype(np.float32)
        if normalize:
            norms = np.linalg.norm(pooled, axis=1, keepdims=True)
            pooled = pooled / np.where(norms == 0, 1.0, norms)
        return np.ascontiguousarray(pooled, dtype=np.float32)

    def encode(self, sentences: list[str], **kwargs: object) -> np.ndarray:
        if not sentences:
            return np.empty((0, 0), dtype=np.float32)

        normalize = bool(kwargs.get("normalize_embeddings", True))
        batches: list[np.ndarray] = []
        for start in range(0, len(sentences), self.batch_size):
            batch = sentences[start : start + self.batch_size]
            encoded = self.tokenizer.encode_batch(batch)
            input_ids = np.array([item.ids for item in encoded], dtype=np.int64)
            attention_mask = np.array(
                [item.attention_mask for item in encoded], dtype=np.int64
            )
            feeds: dict[str, np.ndarray] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
            if "token_type_ids" in self._input_names:
                feeds["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

            token_embeddings = self.session.run(None, feeds)[0]
            batches.append(
                self._mean_pool(token_embeddings, attention_mask, normalize=normalize)
            )

        return np.ascontiguousarray(np.vstack(batches), dtype=np.float32)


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
