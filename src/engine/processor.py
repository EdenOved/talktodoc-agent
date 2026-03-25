from __future__ import annotations

from dataclasses import dataclass
from typing import List

from openai import OpenAI
from openai import APIError, AuthenticationError, RateLimitError
from sqlalchemy.orm import Session

from src.config import settings
from src.engine.database import Document, DocumentChunk


EMBEDDING_DIMENSION = 1536


@dataclass
class ChunkData:
    chunk_index: int
    content: str
    page_number: int | None
    metadata_json: dict


class IngestionProcessor:
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 80) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.client = OpenAI(api_key=settings.openai_api_key)

    def create_document(self, db: Session, filename: str) -> Document:
        document = Document(
            filename=filename,
            title=filename,
        )
        db.add(document)
        db.flush()
        return document

    def chunk_text(self, text: str) -> List[ChunkData]:
        cleaned = " ".join(text.split())
        if not cleaned:
            return []

        chunks: list[ChunkData] = []
        start = 0
        chunk_index = 0

        while start < len(cleaned):
            end = min(start + self.chunk_size, len(cleaned))
            chunk_text = cleaned[start:end].strip()

            if chunk_text:
                chunks.append(
                    ChunkData(
                        chunk_index=chunk_index,
                        content=chunk_text,
                        page_number=None,
                        metadata_json={
                            "start_char": start,
                            "end_char": end,
                        },
                    )
                )
                chunk_index += 1

            if end >= len(cleaned):
                break

            start = end - self.chunk_overlap

        return chunks

    def fake_embedding(self, text: str) -> list[float]:
        base = sum(ord(char) for char in text) % 1000
        value = base / 1000.0
        return [value] * EMBEDDING_DIMENSION

    def generate_embedding(self, text: str) -> list[float]:
        try:
            response = self.client.embeddings.create(
                model=settings.embedding_model,
                input=text,
            )
            print("Embedding source: OpenAI")
            return response.data[0].embedding
        except (RateLimitError, AuthenticationError, APIError, Exception) as exc:
            print(f"Embedding source: fallback | reason: {exc}")
            return self.fake_embedding(text)

    def save_chunks(
        self,
        db: Session,
        document_id: str,
        chunks: list[ChunkData],
    ) -> list[DocumentChunk]:
        saved_chunks: list[DocumentChunk] = []

        for chunk in chunks:
            record = DocumentChunk(
                document_id=document_id,
                chunk_index=chunk.chunk_index,
                content=chunk.content,
                page_number=chunk.page_number,
                metadata_json=chunk.metadata_json,
                embedding=self.generate_embedding(chunk.content),
            )
            db.add(record)
            saved_chunks.append(record)

        db.flush()
        return saved_chunks

    def ingest_document(self, db: Session, filename: str, content: str) -> tuple[Document, int]:
        document = self.create_document(db=db, filename=filename)
        chunks = self.chunk_text(content)
        self.save_chunks(db=db, document_id=document.id, chunks=chunks)
        db.commit()
        db.refresh(document)
        return document, len(chunks)