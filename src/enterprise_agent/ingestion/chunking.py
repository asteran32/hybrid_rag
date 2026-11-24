from hashlib import sha256

from enterprise_agent.ingestion.structure import child_ranges, sections
from enterprise_agent.models import ChunkSettings, Document, DocumentChunk


def chunk_document(document: Document, settings: ChunkSettings) -> list[DocumentChunk]:
    text = document.content
    if not text.strip():
        return []
    chunks = []
    if settings.strategy == "structure":
        spans = (
            span
            for section in sections(text, document.source_type)
            for span in child_ranges(section, text, settings.size, settings.overlap)
        )
    else:
        spans = (
            (s, min(s + settings.size, len(text)))
            for s in range(0, len(text), settings.size - settings.overlap)
        )
    for start, end in spans:
        content = text[start:end]
        if content.strip():
            digest = sha256(content.encode()).hexdigest()
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{document.document_id}:{start}:{digest}",
                    document_id=document.document_id,
                    position=len(chunks),
                    start_offset=start,
                    end_offset=end,
                    content=content,
                )
            )
        if end == len(text):
            break
    return chunks
