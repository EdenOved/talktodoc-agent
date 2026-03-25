from __future__ import annotations

from io import BytesIO

from docx import Document as DocxDocument
from pypdf import PdfReader


def parse_txt_bytes(file_bytes: bytes) -> str:
    return file_bytes.decode("utf-8", errors="ignore").strip()


def parse_pdf_bytes(file_bytes: bytes) -> str:
    reader = PdfReader(BytesIO(file_bytes))
    pages = []
    for page in reader.pages:
        text = page.extract_text() or ""
        if text.strip():
            pages.append(text.strip())
    return "\n".join(pages).strip()


def parse_docx_bytes(file_bytes: bytes) -> str:
    doc = DocxDocument(BytesIO(file_bytes))
    paragraphs = [paragraph.text.strip() for paragraph in doc.paragraphs if paragraph.text.strip()]
    return "\n".join(paragraphs).strip()


def parse_uploaded_file(filename: str, file_bytes: bytes) -> str:
    lower_name = filename.lower()

    if lower_name.endswith(".txt"):
        return parse_txt_bytes(file_bytes)

    if lower_name.endswith(".pdf"):
        return parse_pdf_bytes(file_bytes)

    if lower_name.endswith(".docx"):
        return parse_docx_bytes(file_bytes)

    raise ValueError("Unsupported file type. Currently supported: .txt, .pdf, .docx")