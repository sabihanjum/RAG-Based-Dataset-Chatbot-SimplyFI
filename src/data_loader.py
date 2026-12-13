"""Load and clean question-and-answer datasets."""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class FAQDocument:
    """A searchable FAQ record that retains its source row."""

    source_id: int
    question: str
    answer: str

    @property
    def text(self) -> str:
        return f"Question: {self.question}\nAnswer: {self.answer}"


def _read_rows(dataset_path: Path) -> tuple[set[str], list[dict[str, Any]]]:
    suffix = dataset_path.suffix.lower()
    if suffix == ".csv":
        with dataset_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            columns = set(reader.fieldnames or [])
            return columns, list(reader)
    if suffix == ".json":
        payload = json.loads(dataset_path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            columns = {str(key) for row in payload if isinstance(row, dict) for key in row}
            rows = [row for row in payload if isinstance(row, dict)]
            return columns, rows
        if isinstance(payload, dict):
            columns = {str(key) for key in payload}
            keys = list(payload.keys())
            if not keys:
                return set(), []
            values = [payload[key] for key in keys]
            if all(isinstance(col, list) for col in values):
                row_count = max((len(col) for col in values), default=0)
                rows = [
                    {key: payload[key][idx] if idx < len(payload[key]) else None for key in keys}
                    for idx in range(row_count)
                ]
                return columns, rows
        raise ValueError("JSON dataset must be a list of records or column arrays.")
    raise ValueError("Dataset must be a .csv or .json file.")


def load_faq_dataset(path: str | Path) -> list[FAQDocument]:
    """Read a CSV or JSON FAQ file and discard incomplete or duplicate rows."""
    dataset_path = Path(path)
    columns, rows = _read_rows(dataset_path)

    required_columns = {"question", "answer"}
    missing_columns = required_columns.difference(columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Dataset is missing required column(s): {missing}")

    documents: list[FAQDocument] = []
    seen: set[tuple[str, str]] = set()
    for source_id, row in enumerate(rows):
        raw_question = row.get("question")
        raw_answer = row.get("answer")
        question = "" if raw_question is None else str(raw_question).strip()
        answer = "" if raw_answer is None else str(raw_answer).strip()
        if not question or not answer:
            continue

        normalized = (
            re.sub(r"\s+", " ", question).casefold(),
            re.sub(r"\s+", " ", answer).casefold(),
        )
        if normalized in seen:
            continue
        seen.add(normalized)
        documents.append(
            FAQDocument(
                source_id=source_id,
                question=question,
                answer=answer,
            )
        )

    return documents
