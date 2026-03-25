from fastapi import APIRouter, File, HTTPException, UploadFile
from sqlalchemy.orm import Session
from src.integrations.slack_client import SlackClient
from src.schemas import SlackSendRequest, SlackSendResponse
from src.agent import AgentService
from src.engine.database import SessionLocal, AgentRun, ToolCall
from src.engine.processor import IngestionProcessor
from src.engine.retrieval import RetrievalEngine
from src.parsers import parse_uploaded_file
from src.schemas import (
    AgentRunRequest,
    AgentRunResponse,
    IngestRequest,
    IngestResponse,
    SearchRequest,
    SearchResponse,
    SearchResultItem,
)

router = APIRouter()
agent_service = AgentService()
processor = IngestionProcessor()
retrieval_engine = RetrievalEngine()
slack_client = SlackClient()

@router.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/ingest", response_model=IngestResponse)
def ingest_document(request: IngestRequest) -> IngestResponse:
    db: Session = SessionLocal()
    try:
        document, chunks_created = processor.ingest_document(
            db=db,
            filename=request.filename,
            content=request.content,
        )
        return IngestResponse(
            document_id=document.id,
            filename=document.filename,
            chunks_created=chunks_created,
            status="completed",
        )
    finally:
        db.close()


@router.post("/ingest/file", response_model=IngestResponse)
async def ingest_file(file: UploadFile = File(...)) -> IngestResponse:
    db: Session = SessionLocal()
    try:
        file_bytes = await file.read()
        if not file.filename:
            raise HTTPException(status_code=400, detail="Filename is required.")

        try:
            content = parse_uploaded_file(file.filename, file_bytes)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if not content.strip():
            raise HTTPException(status_code=400, detail="No text could be extracted from the uploaded file.")

        document, chunks_created = processor.ingest_document(
            db=db,
            filename=file.filename,
            content=content,
        )
        return IngestResponse(
            document_id=document.id,
            filename=document.filename,
            chunks_created=chunks_created,
            status="completed",
        )
    finally:
        db.close()


@router.post("/search", response_model=SearchResponse)
def search_documents(request: SearchRequest) -> SearchResponse:
    db: Session = SessionLocal()
    try:
        results = retrieval_engine.search(
            db=db,
            query=request.query,
            top_k=request.top_k,
            document_id=request.document_id,
        )
        return SearchResponse(
            query=request.query,
            top_k=request.top_k,
            results=[SearchResultItem(**item) for item in results],
            status="completed",
        )
    finally:
        db.close()


@router.post("/agent/run", response_model=AgentRunResponse)
def run_agent(request: AgentRunRequest) -> AgentRunResponse:
    db: Session = SessionLocal()
    try:
        return agent_service.run(
            db=db,
            query=request.query,
            document_id=request.document_id,
        )
    finally:
        db.close()


@router.get("/runs/{run_id}")
def get_run(run_id: str) -> dict:
    db: Session = SessionLocal()
    try:
        run = db.query(AgentRun).filter(AgentRun.id == run_id).first()
        if not run:
            return {
                "run_id": run_id,
                "status": "not_found",
            }

        tool_calls = (
            db.query(ToolCall)
            .filter(ToolCall.run_id == run_id)
            .order_by(ToolCall.created_at.asc())
            .all()
        )

        stored_response = run.result_json or {}
        cleaned_response = {
            "result": stored_response.get("result"),
            "sources": stored_response.get("sources", []),
            "tools_used": stored_response.get("tools_used", []),
        }

        return {
            "run_id": run.id,
            "query": run.query,
            "intent": run.intent,
            "status": run.status,
            "created_at": run.created_at.isoformat(),
            "response": cleaned_response,
            "tool_calls": [
                {
                    "tool_name": call.tool_name,
                    "status": call.status,
                    "input": call.input_json,
                    "output": call.output_json,
                    "created_at": call.created_at.isoformat(),
                }
                for call in tool_calls
            ],
        }
    finally:
        db.close()

@router.post("/runs/{run_id}/send-to-slack", response_model=SlackSendResponse)
def send_run_to_slack(run_id: str, request: SlackSendRequest) -> SlackSendResponse:
    db: Session = SessionLocal()
    try:
        run = db.query(AgentRun).filter(AgentRun.id == run_id).first()
        if not run:
            return SlackSendResponse(
                run_id=run_id,
                sent=False,
                status="not_found",
                detail="Run not found.",
            )

        if run.status != "completed" or not run.result_json:
            return SlackSendResponse(
                run_id=run_id,
                sent=False,
                status="invalid_run",
                detail="Run is not completed or has no result.",
            )

        response_data = run.result_json
        result = response_data.get("result", {})
        tools_used = response_data.get("tools_used", [])
        sources = response_data.get("sources", [])

        content = result.get("content", "").strip()
        if not content or content == "No relevant content found.":
            return SlackSendResponse(
                run_id=run_id,
                sent=False,
                status="empty_result",
                detail="Run result is empty or not useful for Slack delivery.",
            )

        source_text = ""
        if request.include_sources and sources:
            source_text = f"\n*Sources:* {len(sources)}"

        payload = {
            "text": f"TalkToDoc Agent result for run {run.id}",
            "blocks": [
                {
                    "type": "header",
                    "text": {
                        "type": "plain_text",
                        "text": "TalkToDoc Agent Update",
                    },
                },
                {
                    "type": "section",
                    "fields": [
                        {"type": "mrkdwn", "text": f"*Intent:*\n{run.intent}"},
                        {"type": "mrkdwn", "text": f"*Tools:*\n{', '.join(tools_used) if tools_used else 'N/A'}"},
                    ],
                },
                {
                    "type": "section",
                    "text": {
                        "type": "mrkdwn",
                        "text": f"*Query:*\n{run.query}",
                    },
                },
                {
                    "type": "section",
                    "text": {
                        "type": "mrkdwn",
                        "text": f"*Result:*\n{content[:2800]}{source_text}",
                    },
                },
            ],
        }

        sent, detail = slack_client.send_message(payload)

        return SlackSendResponse(
            run_id=run_id,
            sent=sent,
            status="completed" if sent else "failed",
            detail=detail,
        )
    finally:
        db.close()