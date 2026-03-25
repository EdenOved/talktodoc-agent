from __future__ import annotations

import re
from collections import Counter
from typing import Any

from openai import OpenAI
from openai import APIError, AuthenticationError, RateLimitError
from sqlalchemy import func
from sqlalchemy.orm import Session

from src.config import settings
from src.engine.database import Document, DocumentChunk
from src.engine.retrieval import RetrievalEngine


class DocumentTools:
    def __init__(self) -> None:
        self.retrieval_engine = RetrievalEngine()
        self.client = OpenAI(api_key=settings.openai_api_key)

    def search_documents(
        self,
        db: Session,
        query: str,
        top_k: int = 3,
        document_id: str | None = None,
    ) -> list[dict[str, Any]]:
        return self.retrieval_engine.search(
            db=db,
            query=query,
            top_k=top_k,
            document_id=document_id,
        )

    def _fallback_summary(self, results: list[dict[str, Any]]) -> str:
        combined = " ".join(item["content"] for item in results)
        summary = combined[:400].strip()
        if len(combined) > 400:
            summary += "..."
        return summary or "No relevant content found."

    def _llm_summary(self, context: str, query: str) -> str:
        response = self.client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a concise document intelligence assistant. "
                        "Write a short, factual summary based only on the provided context. "
                        "Do not invent information."
                    ),
                },
                {
                    "role": "user",
                    "content": f"User request: {query}\n\nContext:\n{context}",
                },
            ],
            temperature=0.2,
        )
        return response.choices[0].message.content.strip()

    def _get_document_chunks(
        self,
        db: Session,
        document_id: str,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        query = (
            db.query(DocumentChunk, Document.filename)
            .join(Document, Document.id == DocumentChunk.document_id)
            .filter(DocumentChunk.document_id == document_id)
            .order_by(DocumentChunk.chunk_index.asc())
        )

        if limit is not None:
            query = query.limit(limit)

        rows = query.all()

        return [
            {
                "chunk_id": str(chunk.id),
                "document_id": str(chunk.document_id),
                "filename": filename,
                "chunk_index": chunk.chunk_index,
                "content": chunk.content,
                "page_number": chunk.page_number,
                "score": 1.0,
            }
            for chunk, filename in rows
        ]

    def summarize_documents(
        self,
        db: Session,
        query: str,
        top_k: int = 3,
        document_id: str | None = None,
    ) -> dict[str, Any]:
        results = self.search_documents(
            db=db,
            query=query,
            top_k=top_k,
            document_id=document_id,
        )

        print("SUMMARIZE document_id:", document_id)
        print("SUMMARIZE retrieval results:", len(results))

        if not results and document_id:
            results = self._get_document_chunks(db=db, document_id=document_id, limit=10)
            print("SUMMARIZE fallback-to-document chunks:", len(results))

        if not results:
            return {
                "summary": "No relevant content found.",
                "sources": [],
            }

        context = "\n\n".join(item["content"] for item in results)

        try:
            summary = self._llm_summary(context=context, query=query)
        except (RateLimitError, AuthenticationError, APIError, Exception):
            summary = self._fallback_summary(results)

        sources = [
            {
                "document_id": item["document_id"],
                "chunk_id": item["chunk_id"],
                "page_number": item["page_number"],
            }
            for item in results
        ]

        return {
            "summary": summary,
            "sources": sources,
        }
    
    def extract_action_items(
        self,
        db: Session,
        query: str,
        top_k: int = 3,
        document_id: str | None = None,
    ) -> dict[str, Any]:
        results = self.search_documents(
            db=db,
            query=query,
            top_k=top_k,
            document_id=document_id,
        )

        if not results and document_id:
            results = self._get_document_chunks(db=db, document_id=document_id, limit=10)

        if not results:
            return {
                "action_items": [],
                "sources": [],
            }

        text = " ".join(item["content"] for item in results)

        candidate_phrases = []
        patterns = [
            r"next actions include ([^.]+)",
            r"action items include ([^.]+)",
            r"follow[- ]?up(?: actions)? include ([^.]+)",
            r"tasks include ([^.]+)",
        ]

        for pattern in patterns:
            matches = re.findall(pattern, text, flags=re.IGNORECASE)
            candidate_phrases.extend(matches)

        action_items: list[str] = []
        for phrase in candidate_phrases:
            parts = [part.strip(" .,:;") for part in phrase.split(",")]
            action_items.extend([part for part in parts if part])

        if not action_items:
            fallback_keywords = ["prepare", "assign", "schedule", "review", "follow-up", "roadmap", "owners"]
            lowered_sentences = re.split(r"[.!?]", text)
            for sentence in lowered_sentences:
                sentence_clean = sentence.strip()
                if sentence_clean and any(keyword in sentence_clean.lower() for keyword in fallback_keywords):
                    action_items.append(sentence_clean)

        deduped = []
        seen = set()
        for item in action_items:
            normalized = item.lower()
            if normalized not in seen:
                seen.add(normalized)
                deduped.append(item)

        sources = [
            {
                "document_id": item["document_id"],
                "chunk_id": item["chunk_id"],
                "page_number": item["page_number"],
            }
            for item in results
        ]

        return {
            "action_items": deduped[:10],
            "sources": sources,
        }

    def _get_document_preview(self, db: Session, document_id: str, limit: int = 2) -> list[str]:
        chunks = (
            db.query(DocumentChunk.content)
            .filter(DocumentChunk.document_id == document_id)
            .order_by(DocumentChunk.chunk_index.asc())
            .limit(limit)
            .all()
        )
        return [chunk[0] for chunk in chunks]

    def _top_terms(self, text: str, limit: int = 8) -> list[str]:
        tokens = re.findall(r"[a-zA-Z]{4,}", text.lower())
        stopwords = {
            "this", "that", "with", "from", "have", "were", "been", "into",
            "include", "includes", "including", "their", "there", "about",
            "project", "document", "documents", "follow", "meeting"
        }
        filtered = [token for token in tokens if token not in stopwords]
        counts = Counter(filtered)
        return [word for word, _ in counts.most_common(limit)]

    def compare_documents(self, db: Session, document_id_a: str, document_id_b: str) -> dict[str, Any]:
        doc_a = db.query(Document).filter(Document.id == document_id_a).first()
        doc_b = db.query(Document).filter(Document.id == document_id_b).first()

        if not doc_a or not doc_b:
            return {
                "comparison": "One or both documents were not found.",
                "documents": [],
                "differences": [],
                "common_terms": [],
            }

        chunk_count_a = db.query(func.count(DocumentChunk.id)).filter(DocumentChunk.document_id == document_id_a).scalar() or 0
        chunk_count_b = db.query(func.count(DocumentChunk.id)).filter(DocumentChunk.document_id == document_id_b).scalar() or 0

        preview_a_parts = self._get_document_preview(db=db, document_id=document_id_a)
        preview_b_parts = self._get_document_preview(db=db, document_id=document_id_b)

        preview_a = " ".join(preview_a_parts)
        preview_b = " ".join(preview_b_parts)

        terms_a = set(self._top_terms(preview_a))
        terms_b = set(self._top_terms(preview_b))

        common_terms = sorted(list(terms_a & terms_b))
        only_a = sorted(list(terms_a - terms_b))
        only_b = sorted(list(terms_b - terms_a))

        differences = []
        if chunk_count_a != chunk_count_b:
            differences.append(
                f"Chunk count differs: {doc_a.filename} has {chunk_count_a}, {doc_b.filename} has {chunk_count_b}."
            )
        else:
            differences.append("Both documents contain the same number of chunks.")

        if preview_a[:150] == preview_b[:150]:
            differences.append("The opening content is very similar.")
        else:
            differences.append("The opening content is different.")

        if only_a:
            differences.append(f"Terms more specific to {doc_a.filename}: {', '.join(only_a[:5])}.")
        if only_b:
            differences.append(f"Terms more specific to {doc_b.filename}: {', '.join(only_b[:5])}.")

        comparison_text = " ".join(differences)

        return {
            "comparison": comparison_text,
            "documents": [
                {
                    "document_id": doc_a.id,
                    "filename": doc_a.filename,
                    "chunk_count": chunk_count_a,
                },
                {
                    "document_id": doc_b.id,
                    "filename": doc_b.filename,
                    "chunk_count": chunk_count_b,
                },
            ],
            "differences": differences,
            "common_terms": common_terms[:8],
        }