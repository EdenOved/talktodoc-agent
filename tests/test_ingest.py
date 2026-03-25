from io import BytesIO

from docx import Document as DocxDocument
from fastapi.testclient import TestClient
from src.main import app

client = TestClient(app)


def test_ingest() -> None:
    response = client.post(
        "/ingest",
        json={"filename": "demo.txt", "content": "hello world"},
    )
    assert response.status_code == 200
    assert response.json()["status"] == "completed"


def test_ingest_file_txt() -> None:
    file_content = b"Project upload test with roadmap planning and follow-up meeting."
    response = client.post(
        "/ingest/file",
        files={"file": ("upload_test.txt", BytesIO(file_content), "text/plain")},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "completed"
    assert data["filename"] == "upload_test.txt"
    assert data["chunks_created"] >= 1


def test_ingest_file_docx() -> None:
    doc = DocxDocument()
    doc.add_paragraph("ZEBRA OMEGA 914")
    doc.add_paragraph("crystal banana horizon")
    doc.add_paragraph("orange satellite Tuesday")

    buffer = BytesIO()
    doc.save(buffer)
    buffer.seek(0)

    response = client.post(
        "/ingest/file",
        files={
            "file": (
                "upload_test.docx",
                buffer.getvalue(),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "completed"
    assert data["filename"] == "upload_test.docx"
    assert data["chunks_created"] >= 1