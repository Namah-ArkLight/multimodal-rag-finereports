from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Page:
    """One PDF page, stored as an image plus its text (text is only for the baseline)."""

    doc_id: str
    page: int  # 1-based page number
    image_path: str
    text: str = ""
    text_source: str = "pdf"  # pdf | ocr | none
    width: int = 0
    height: int = 0

    @property
    def key(self) -> str:
        return f"{self.doc_id}#p{self.page}"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Page":
        return cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})


@dataclass
class Hit:
    page: Page
    score: float  # raw retrieval score (MaxSim sum for late interaction, BM25 for text)
    norm_score: float = 0.0  # score normalised to roughly [0, 1] for confidence checks

    def citation(self) -> dict:
        return {"doc_id": self.page.doc_id, "page": self.page.page, "score": round(self.score, 4)}


@dataclass
class Answer:
    question: str
    answer: str
    citations: list[dict] = field(default_factory=list)
    confidence: float = 0.0
    supported: bool | None = None
    queries_tried: list[str] = field(default_factory=list)
    timings_ms: dict = field(default_factory=dict)
    low_confidence: bool = False
    attempts: list[dict] = field(default_factory=list)  # every answer tried: answer, pages, supported
