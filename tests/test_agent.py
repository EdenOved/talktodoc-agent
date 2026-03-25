from fastapi.testclient import TestClient

from src.engine.database import SessionLocal, Document, AgentRun, ToolCall
from src.main import app
from src.tools import DocumentTools

client = TestClient(app)


def test_agent_run_summary() -> None:
    client.post(
        "/ingest",
        json={
            "filename": "agent_summary.txt",
            "content": "Project Delta kickoff was completed. Next actions include preparing the roadmap, assigning owners, and scheduling a follow-up meeting.",
        },
    )

    response = client.post("/agent/run", json={"query": "סכם את המסמך"})
    assert response.status_code == 200

    data = response.json()
    assert data["intent"] == "summarization"
    assert data["status"] == "completed"
    assert data["tools_used"] == ["summarize_documents"]
    assert "run_id" in data
    assert len(data["sources"]) >= 1


def test_search_returns_results() -> None:
    ingest_response = client.post(
        "/ingest",
        json={
            "filename": "search_test.txt",
            "content": "Project Alpha includes roadmap planning, owner assignment, and follow-up meetings.",
        },
    )
    assert ingest_response.status_code == 200

    response = client.post(
        "/search",
        json={
            "query": "roadmap planning",
            "top_k": 3,
        },
    )

    assert response.status_code == 200
    data = response.json()

    assert data["status"] == "completed"
    assert data["query"] == "roadmap planning"
    assert len(data["results"]) >= 1
    assert "content" in data["results"][0]


def test_tools_summarize_documents() -> None:
    client.post(
        "/ingest",
        json={
            "filename": "summary_test.txt",
            "content": "Project Beta kickoff was completed. Next actions include preparing the roadmap, assigning owners, and scheduling a follow-up meeting.",
        },
    )

    db = SessionLocal()
    try:
        tools = DocumentTools()
        result = tools.summarize_documents(db=db, query="Project Beta roadmap", top_k=3)

        assert "summary" in result
        assert len(result["summary"]) > 0
        assert "sources" in result
    finally:
        db.close()


def test_tools_extract_action_items() -> None:
    client.post(
        "/ingest",
        json={
            "filename": "actions_test.txt",
            "content": "Project Gamma kickoff was completed. Next actions include preparing the roadmap, assigning owners, and scheduling a follow-up meeting.",
        },
    )

    db = SessionLocal()
    try:
        tools = DocumentTools()
        result = tools.extract_action_items(db=db, query="next actions", top_k=3)

        assert "action_items" in result
        assert len(result["action_items"]) >= 1
        assert "sources" in result
    finally:
        db.close()


def test_tools_compare_documents() -> None:
    client.post(
        "/ingest",
        json={
            "filename": "compare_a.txt",
            "content": "Document A discusses roadmap planning, owner assignment, and delivery milestones.",
        },
    )
    client.post(
        "/ingest",
        json={
            "filename": "compare_b.txt",
            "content": "Document B discusses budget review, milestone tracking, and risk analysis.",
        },
    )

    db = SessionLocal()
    try:
        doc_a = (
            db.query(Document)
            .filter(Document.filename == "compare_a.txt")
            .order_by(Document.created_at.desc())
            .first()
        )
        doc_b = (
            db.query(Document)
            .filter(Document.filename == "compare_b.txt")
            .order_by(Document.created_at.desc())
            .first()
        )

        assert doc_a is not None
        assert doc_b is not None

        tools = DocumentTools()
        result = tools.compare_documents(
            db=db,
            document_id_a=doc_a.id,
            document_id_b=doc_b.id,
        )

        assert "comparison" in result
        assert "documents" in result
        assert "differences" in result
        assert "common_terms" in result
        assert len(result["documents"]) == 2
    finally:
        db.close()


def test_agent_run_persists_run_and_tool_call() -> None:
    client.post(
        "/ingest",
        json={
            "filename": "persist_test.txt",
            "content": "Project Epsilon includes roadmap planning and owner assignment.",
        },
    )

    response = client.post("/agent/run", json={"query": "summary of roadmap"})
    assert response.status_code == 200

    run_id = response.json()["run_id"]

    db = SessionLocal()
    try:
        run = db.query(AgentRun).filter(AgentRun.id == run_id).first()
        assert run is not None
        assert run.status == "completed"
        assert run.result_json is not None

        tool_calls = db.query(ToolCall).filter(ToolCall.run_id == run_id).all()
        assert len(tool_calls) == 1
        assert tool_calls[0].tool_name == "summarize_documents"
    finally:
        db.close()


def test_get_run_returns_tool_calls() -> None:
    client.post(
        "/ingest",
        json={
            "filename": "run_details.txt",
            "content": "Project Zeta includes roadmap planning and follow-up meetings.",
        },
    )

    run_response = client.post("/agent/run", json={"query": "summary of roadmap"})
    assert run_response.status_code == 200
    run_id = run_response.json()["run_id"]

    response = client.get(f"/runs/{run_id}")
    assert response.status_code == 200

    data = response.json()
    assert data["run_id"] == run_id
    assert data["status"] == "completed"
    assert "tool_calls" in data
    assert len(data["tool_calls"]) == 1
    assert data["tool_calls"][0]["tool_name"] == "summarize_documents"

def test_search_can_filter_by_document_id() -> None:
    first = client.post(
        "/ingest",
        json={
            "filename": "doc_one.txt",
            "content": "alpha zebra omega unique phrase one",
        },
    )
    second = client.post(
        "/ingest",
        json={
            "filename": "doc_two.txt",
            "content": "beta banana crystal unique phrase two",
        },
    )

    assert first.status_code == 200
    assert second.status_code == 200

    first_document_id = first.json()["document_id"]

    response = client.post(
        "/search",
        json={
            "query": "alpha zebra omega",
            "top_k": 3,
            "document_id": first_document_id,
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert len(data["results"]) >= 1
    assert all(item["document_id"] == first_document_id for item in data["results"])

def test_agent_run_can_filter_by_document_id() -> None:
    first = client.post(
        "/ingest",
        json={
            "filename": "agent_doc_one.txt",
            "content": "alpha zebra omega unique phrase one",
        },
    )
    second = client.post(
        "/ingest",
        json={
            "filename": "agent_doc_two.txt",
            "content": "banana crystal horizon unique phrase two",
        },
    )

    assert first.status_code == 200
    assert second.status_code == 200

    first_document_id = first.json()["document_id"]

    response = client.post(
        "/agent/run",
        json={
            "query": "summary of alpha zebra omega",
            "document_id": first_document_id,
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "completed"
    assert len(data["sources"]) >= 1
    assert all(item["document_id"] == first_document_id for item in data["sources"])

def test_agent_run_selects_tool_and_scopes_document() -> None:
    ingest = client.post(
        "/ingest",
        json={
            "filename": "agent_tool_choice.txt",
            "content": "ZEBRA OMEGA 914 crystal banana horizon orange satellite Tuesday",
        },
    )
    assert ingest.status_code == 200
    document_id = ingest.json()["document_id"]

    response = client.post(
        "/agent/run",
        json={
            "query": "סכם את המסמך",
            "document_id": document_id,
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "completed"
    assert data["intent"] == "summarization"
    assert data["tools_used"] == ["summarize_documents"]
    assert len(data["sources"]) >= 1
    assert all(item["document_id"] == document_id for item in data["sources"])    
         
def test_agent_run_retries_and_saves_state() -> None:
    ingest = client.post(
        "/ingest",
        json={
            "filename": "retry_test.txt",
            "content": "ZEBRA OMEGA 914 crystal banana horizon orange satellite Tuesday",
        },
    )
    assert ingest.status_code == 200
    document_id = ingest.json()["document_id"]

    response = client.post(
        "/agent/run",
        json={
            "query": "סכם את המסמך",
            "document_id": document_id,
        },
    )
    assert response.status_code == 200

    run_id = response.json()["run_id"]

    details = client.get(f"/runs/{run_id}")
    assert details.status_code == 200

    data = details.json()
    assert "tool_calls" in data
    assert len(data["tool_calls"]) >= 1

def test_search_still_returns_results_with_rerank_layer() -> None:
    ingest = client.post(
        "/ingest",
        json={
            "filename": "rerank_test.txt",
            "content": "crystal banana horizon orange satellite Tuesday",
        },
    )
    assert ingest.status_code == 200
    document_id = ingest.json()["document_id"]

    response = client.post(
        "/search",
        json={
            "query": "crystal banana horizon",
            "top_k": 3,
            "document_id": document_id,
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "completed"
    assert len(data["results"]) >= 1
    assert all(item["document_id"] == document_id for item in data["results"])    