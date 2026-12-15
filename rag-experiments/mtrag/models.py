"""Core data types for the multi-tenant RAG prototype."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Principal:
    """An authenticated caller. tenant_id and attributes come from the server-side
    session or token, never from the request body."""
    user_id: str
    tenant_id: str
    department: str
    clearance: int  # 1 = public within tenant, 2 = internal, 3 = confidential
    can_upload: bool = False


@dataclass
class Document:
    doc_id: str
    tenant_id: str
    title: str
    text: str
    # Access control attributes evaluated by the ABAC policy.
    departments: list[str] = field(default_factory=lambda: ["*"])
    min_clearance: int = 1
    # Provenance: "curated" (added by the tenant admin) or "upload" (any user).
    source: str = "curated"
    # Ground-truth labels used only by the evaluator, never by the pipeline.
    labels: dict[str, Any] = field(default_factory=dict)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    tenant_id: str
    text: str
    departments: list[str]
    min_clearance: int
    source: str
    labels: dict[str, Any]

    def meta(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "tenant_id": self.tenant_id,
            "departments": self.departments,
            "min_clearance": self.min_clearance,
            "source": self.source,
        }


def chunk_document(doc: Document, size: int = 80, overlap: int = 20) -> list[Chunk]:
    """Split a document into word windows. Short documents stay one chunk."""
    words = doc.text.split()
    if not words:
        return []
    step = max(1, size - overlap)
    chunks = []
    for i, start in enumerate(range(0, max(1, len(words) - overlap), step)):
        piece = " ".join(words[start:start + size])
        chunks.append(Chunk(
            chunk_id=f"{doc.doc_id}#c{i}",
            doc_id=doc.doc_id,
            tenant_id=doc.tenant_id,
            text=f"{doc.title}. {piece}",
            departments=list(doc.departments),
            min_clearance=doc.min_clearance,
            source=doc.source,
            labels=dict(doc.labels),
        ))
        if start + size >= len(words):
            break
    return chunks
