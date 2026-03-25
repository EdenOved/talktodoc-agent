from __future__ import annotations

from typing import Any

import cohere
from sqlalchemy import text
from sqlalchemy.orm import Session

from src.config import settings
from src.engine.processor import IngestionProcessor


class RetrievalEngine:
    def __init__(self) -> None:
        self.processor = IngestionProcessor()
        self.cohere_client = cohere.ClientV2(api_key=settings.cohere_api_key) if settings.cohere_api_key else None

    def _vector_search(
        self,
        db: Session,
        query: str,
        top_k: int,
        document_id: str | None = None,
    ) -> list[dict[str, Any]]:
        query_embedding = self.processor.generate_embedding(query)

        if document_id:
            sql = text(
                """
                SELECT
                    dc.id AS chunk_id,
                    dc.document_id AS document_id,
                    d.filename AS filename,
                    dc.chunk_index AS chunk_index,
                    dc.content AS content,
                    dc.page_number AS page_number,
                    1 - (dc.embedding <=> CAST(:query_embedding AS vector)) AS score
                FROM document_chunks dc
                JOIN documents d ON d.id = dc.document_id
                WHERE dc.embedding IS NOT NULL
                  AND dc.document_id = :document_id
                ORDER BY dc.embedding <=> CAST(:query_embedding AS vector)
                LIMIT :top_k
                """
            )
            params = {
                "query_embedding": query_embedding,
                "top_k": top_k,
                "document_id": document_id,
            }
        else:
            sql = text(
                """
                SELECT
                    dc.id AS chunk_id,
                    dc.document_id AS document_id,
                    d.filename AS filename,
                    dc.chunk_index AS chunk_index,
                    dc.content AS content,
                    dc.page_number AS page_number,
                    1 - (dc.embedding <=> CAST(:query_embedding AS vector)) AS score
                FROM document_chunks dc
                JOIN documents d ON d.id = dc.document_id
                WHERE dc.embedding IS NOT NULL
                ORDER BY dc.embedding <=> CAST(:query_embedding AS vector)
                LIMIT :top_k
                """
            )
            params = {
                "query_embedding": query_embedding,
                "top_k": top_k,
            }

        rows = db.execute(sql, params).mappings().all()

        return [
            {
                "chunk_id": str(row["chunk_id"]),
                "document_id": str(row["document_id"]),
                "filename": row["filename"],
                "chunk_index": row["chunk_index"],
                "content": row["content"],
                "page_number": row["page_number"],
                "score": float(row["score"]) if row["score"] is not None else 0.0,
            }
            for row in rows
        ]

    def _rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        final_top_k: int,
    ) -> list[dict[str, Any]]:
        if not candidates:
            return []

        if not settings.rerank_enabled or not self.cohere_client:
            return candidates[:final_top_k]

        try:
            documents = [item["content"] for item in candidates]

            response = self.cohere_client.rerank(
                model=settings.cohere_rerank_model,
                query=query,
                documents=documents,
                top_n=min(final_top_k, len(documents)),
            )

            reranked = []
            for result in response.results:
                item = dict(candidates[result.index])
                item["rerank_score"] = float(result.relevance_score)
                reranked.append(item)

            print("Rerank source: Cohere")
            return reranked

        except Exception as exc:
            print(f"Rerank source: fallback | reason: {exc}")
            return candidates[:final_top_k]

    def search(self, db: Session, query: str, top_k: int = 3, document_id: str | None = None) -> list[dict]:
        vector_candidates = self._vector_search(
            db=db,
            query=query,
            top_k=max(settings.vector_top_k, top_k),
            document_id=document_id,
        )

        reranked = self._rerank(
            query=query,
            candidates=vector_candidates,
            final_top_k=top_k,
        )

        return reranked