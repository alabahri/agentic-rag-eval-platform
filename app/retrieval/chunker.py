import hashlib
from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class DocumentInput:
    doc_id: str
    title: str
    content: str
    tenant_id: str = "default"
    category: str = "engineering"
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class DocumentChunk:
    chunk_id: str
    doc_id: str
    title: str
    tenant_id: str
    category: str
    chunk_index: int
    text: str
    content_sha256: str


def chunk_document(
    doc: DocumentInput,
    chunk_size: int = 420,
    overlap: int = 60,
) -> list[DocumentChunk]:
    """Structure-aware chunker preserving paragraph boundaries with bounded overlap."""
    paragraphs = [p.strip() for p in doc.content.split("\n\n") if p.strip()]
    if not paragraphs:
        paragraphs = [doc.content.strip()]

    raw_chunks: list[str] = []
    buffer = ""

    for para in paragraphs:
        if len(para) > chunk_size:
            if buffer:
                raw_chunks.append(buffer)
                buffer = ""
            start = 0
            step = max(1, chunk_size - overlap)
            while start < len(para):
                raw_chunks.append(para[start : start + chunk_size].strip())
                start += step
            continue

        candidate = f"{buffer}\n\n{para}".strip() if buffer else para
        if len(candidate) <= chunk_size:
            buffer = candidate
        else:
            raw_chunks.append(buffer)
            tail = buffer[-overlap:] if overlap > 0 and len(buffer) > overlap else ""
            buffer = f"{tail} {para}".strip() if tail else para

    if buffer:
        raw_chunks.append(buffer)

    out: list[DocumentChunk] = []
    for idx, text in enumerate(raw_chunks):
        digest = hashlib.sha256(f"{doc.tenant_id}:{doc.doc_id}:{idx}:{text}".encode()).hexdigest()
        out.append(
            DocumentChunk(
                chunk_id=f"{doc.doc_id}#c{idx}",
                doc_id=doc.doc_id,
                title=doc.title,
                tenant_id=doc.tenant_id,
                category=doc.category,
                chunk_index=idx,
                text=text,
                content_sha256=digest,
            )
        )
    return out
