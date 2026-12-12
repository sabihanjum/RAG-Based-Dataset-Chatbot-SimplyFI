"""Load and clean question-and-answer datasets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import pandas as pd


@dataclass(frozen=True)
class FAQDocument:
    """A searchable FAQ record that retains its source row."""

    source_id: int
    question: str
    answer: str

    @property
    def text(self) -> str:
        return f"Question: {self.question}\nAnswer: {self.answer}"


def load_faq_dataset(path: str | Path) -> list[FAQDocument]:
    """Read a CSV or JSON FAQ file and discard incomplete or duplicate rows."""
    dataset_path = Path(path)
    suffix = dataset_path.suffix.lower()
    if suffix == ".csv":
        frame = pd.read_csv(dataset_path)
    elif suffix == ".json":
        frame = pd.read_json(dataset_path)
    else:
        raise ValueError("Dataset must be a .csv or .json file.")

    required_columns = {"question", "answer"}
    missing_columns = required_columns.difference(frame.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"Dataset is missing required column(s): {missing}")

    cleaned = frame.loc[:, ["question", "answer"]].copy()
    cleaned["question"] = cleaned["question"].fillna("").astype(str).str.strip()
    cleaned["answer"] = cleaned["answer"].fillna("").astype(str).str.strip()
    cleaned = cleaned.loc[
        cleaned["question"].ne("") & cleaned["answer"].ne("")
    ]
    cleaned["_normalized"] = cleaned.apply(
        lambda row: (
            re.sub(r"\s+", " ", row["question"]).casefold(),
            re.sub(r"\s+", " ", row["answer"]).casefold(),
        ),
        axis=1,
    )
    cleaned = cleaned.drop_duplicates(subset="_normalized", keep="first")

    return [
        FAQDocument(
            source_id=int(source_id),
            question=row.question,
            answer=row.answer,
        )
        for source_id, row in cleaned.iterrows()
    ]
