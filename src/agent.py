from __future__ import annotations

import json
from uuid import uuid4

from openai import OpenAI
from openai import APIError, AuthenticationError, RateLimitError
from langchain_core.runnables import RunnableLambda
from sqlalchemy.orm import Session

from src.config import settings
from src.engine.database import AgentRun, ToolCall
from src.schemas import AgentResult, AgentRunResponse, SourceReference
from src.tools import DocumentTools


class AgentService:
    def __init__(self) -> None:
        self.tools = DocumentTools()
        self.client = OpenAI(api_key=settings.openai_api_key)
        self.execution_chain = RunnableLambda(self._execute_tool)

    def _tool_definitions(self) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "search_documents",
                    "description": "Search document chunks relevant to a user query.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "top_k": {"type": "integer"},
                            "document_id": {"type": ["string", "null"]},
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "summarize_documents",
                    "description": "Summarize a document or relevant chunks for a user request.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "top_k": {"type": "integer"},
                            "document_id": {"type": ["string", "null"]},
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "extract_action_items",
                    "description": "Extract next actions, tasks, or follow-up items from documents.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "top_k": {"type": "integer"},
                            "document_id": {"type": ["string", "null"]},
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "compare_documents",
                    "description": "Compare two documents when two explicit document IDs are provided.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "document_id_a": {"type": "string"},
                            "document_id_b": {"type": "string"},
                        },
                        "required": ["document_id_a", "document_id_b"],
                    },
                },
            },
        ]

    def _rule_based_tool_choice(self, query: str) -> tuple[str, dict]:
        q = query.lower()

        if "compare" in q or "השווה" in q:
            return "compare_documents", {}
        if "task" in q or "action" in q or "משימ" in q:
            return "extract_action_items", {"query": query, "top_k": 3}
        if "summary" in q or "summarize" in q or "סכם" in q:
            return "summarize_documents", {"query": query, "top_k": 3}
        return "search_documents", {"query": query, "top_k": 3}

    def _select_tool_with_llm(
        self,
        query: str,
        document_id: str | None = None,
    ) -> tuple[str, dict]:
        try:
            response = self.client.chat.completions.create(
                model=settings.agent_model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a document agent router. "
                            "Choose the single best tool for the user's request. "
                            "If document_id is provided, include it in tool arguments when relevant."
                        ),
                    },
                    {
                        "role": "user",
                        "content": json.dumps(
                            {
                                "query": query,
                                "document_id": document_id,
                            },
                            ensure_ascii=False,
                        ),
                    },
                ],
                tools=self._tool_definitions(),
                tool_choice="auto",
                temperature=0,
            )

            message = response.choices[0].message
            tool_calls = message.tool_calls or []

            if not tool_calls:
                return self._rule_based_tool_choice(query)

            first_call = tool_calls[0]
            tool_name = first_call.function.name
            raw_args = first_call.function.arguments or "{}"
            tool_args = json.loads(raw_args)

            if document_id and tool_name in {
                "search_documents",
                "summarize_documents",
                "extract_action_items",
            }:
                tool_args.setdefault("document_id", document_id)
                tool_args.setdefault("top_k", 3)
                tool_args.setdefault("query", query)

            return tool_name, tool_args

        except (RateLimitError, AuthenticationError, APIError, Exception):
            tool_name, tool_args = self._rule_based_tool_choice(query)
            if document_id and tool_name in {
                "search_documents",
                "summarize_documents",
                "extract_action_items",
            }:
                tool_args["document_id"] = document_id
            return tool_name, tool_args

    def _rewrite_query(self, query: str, tool_name: str) -> str:
        q = query.strip()

        if tool_name == "summarize_documents":
            if "סכם" in q:
                return "document summary main topics"
            return f"{q} summary"

        if tool_name == "extract_action_items":
            return "next actions tasks follow-up owners"

        if tool_name == "search_documents":
            return f"{q} key points"

        return q

    def _is_weak_result(self, tool_name: str, tool_result: object) -> bool:
        if tool_name == "search_documents":
            return not tool_result

        if tool_name == "summarize_documents":
            if not isinstance(tool_result, dict):
                return True
            return tool_result.get("summary") == "No relevant content found."

        if tool_name == "extract_action_items":
            if not isinstance(tool_result, dict):
                return True
            return len(tool_result.get("action_items", [])) == 0

        return False

    def _create_run(self, db: Session, query: str, intent: str) -> AgentRun:
        run = AgentRun(
            id=str(uuid4()),
            query=query,
            intent=intent,
            status="running",
        )
        db.add(run)
        db.flush()
        return run

    def _save_tool_call(
        self,
        db: Session,
        run_id: str,
        tool_name: str,
        input_json: dict,
        output_json: dict | None,
        status: str = "completed",
    ) -> None:
        tool_call = ToolCall(
            id=str(uuid4()),
            run_id=run_id,
            tool_name=tool_name,
            input_json=input_json,
            output_json=output_json,
            status=status,
        )
        db.add(tool_call)
        db.flush()

    def _execute_tool(self, payload: dict) -> dict:
        db: Session = payload["db"]
        tool_name: str = payload["tool_name"]
        tool_args: dict = payload["tool_args"]

        if tool_name == "search_documents":
            tool_result = self.tools.search_documents(
                db=db,
                query=tool_args["query"],
                top_k=tool_args.get("top_k", 3),
                document_id=tool_args.get("document_id"),
            )

            content = "No relevant content found."
            sources = []

            if tool_result:
                content = tool_result[0]["content"]
                sources = [
                    SourceReference(
                        document_id=item["document_id"],
                        chunk_id=item["chunk_id"],
                        page_number=item["page_number"],
                    )
                    for item in tool_result
                ]

            result = AgentResult(type="answer", content=content)

        elif tool_name == "summarize_documents":
            tool_result = self.tools.summarize_documents(
                db=db,
                query=tool_args["query"],
                top_k=tool_args.get("top_k", 3),
                document_id=tool_args.get("document_id"),
            )

            result = AgentResult(
                type="summary",
                content=tool_result["summary"],
            )
            sources = [
                SourceReference(
                    document_id=item["document_id"],
                    chunk_id=item["chunk_id"],
                    page_number=item["page_number"],
                )
                for item in tool_result["sources"]
            ]

        elif tool_name == "extract_action_items":
            tool_result = self.tools.extract_action_items(
                db=db,
                query=tool_args["query"],
                top_k=tool_args.get("top_k", 3),
                document_id=tool_args.get("document_id"),
            )

            action_items = tool_result["action_items"]
            content = "\n".join(f"- {item}" for item in action_items) if action_items else "No action items found."

            result = AgentResult(
                type="action_items",
                content=content,
            )
            sources = [
                SourceReference(
                    document_id=item["document_id"],
                    chunk_id=item["chunk_id"],
                    page_number=item["page_number"],
                )
                for item in tool_result["sources"]
            ]

        elif tool_name == "compare_documents":
            if not tool_args.get("document_id_a") or not tool_args.get("document_id_b"):
                tool_result = {
                    "comparison": "Document comparison requires two explicit document IDs.",
                    "documents": [],
                    "differences": [],
                    "common_terms": [],
                }
            else:
                tool_result = self.tools.compare_documents(
                    db=db,
                    document_id_a=tool_args["document_id_a"],
                    document_id_b=tool_args["document_id_b"],
                )

            result = AgentResult(
                type="comparison",
                content=tool_result["comparison"],
            )
            sources = []

        else:
            tool_result = {"error": f"Unknown tool: {tool_name}"}
            result = AgentResult(type="answer", content="Unknown tool requested.")
            sources = []

        return {
            "tool_name": tool_name,
            "tool_args": tool_args,
            "tool_result": tool_result,
            "result": result,
            "sources": sources,
        }

    def run(self, db: Session, query: str, document_id: str | None = None) -> AgentRunResponse:
        tool_name, tool_args = self._select_tool_with_llm(query=query, document_id=document_id)

        intent_map = {
            "search_documents": "question_answering",
            "summarize_documents": "summarization",
            "extract_action_items": "action_item_extraction",
            "compare_documents": "document_comparison",
        }
        intent = intent_map.get(tool_name, "question_answering")

        run = self._create_run(db=db, query=query, intent=intent)

        attempts = []
        current_args = dict(tool_args)

        for attempt in range(2):
            execution_output = self.execution_chain.invoke(
                {
                    "db": db,
                    "tool_name": tool_name,
                    "tool_args": current_args,
                }
            )

            tool_result = execution_output["tool_result"]
            result = execution_output["result"]
            sources = execution_output["sources"]

            self._save_tool_call(
                db=db,
                run_id=run.id,
                tool_name=tool_name,
                input_json={
                    **current_args,
                    "attempt": attempt + 1,
                },
                output_json=tool_result,
                status="completed",
            )

            attempts.append(
                {
                    "attempt": attempt + 1,
                    "tool_name": tool_name,
                    "tool_args": dict(current_args),
                    "weak_result": self._is_weak_result(tool_name, tool_result),
                }
            )

            if not self._is_weak_result(tool_name, tool_result):
                response = AgentRunResponse(
                    run_id=run.id,
                    intent=intent,
                    result=result,
                    sources=sources,
                    tools_used=[tool_name],
                    status="completed",
                )
                run.status = "completed"
                run.result_json = {
                    **response.model_dump(),
                    "agent_state": {
                        "attempt_count": attempt + 1,
                        "attempts": attempts,
                        "termination_reason": "successful_result",
                    },
                }
                db.commit()
                return response

            if attempt == 0 and tool_name in {
                "search_documents",
                "summarize_documents",
                "extract_action_items",
            }:
                rewritten_query = self._rewrite_query(query=current_args["query"], tool_name=tool_name)
                current_args["query"] = rewritten_query
                continue

            response = AgentRunResponse(
                run_id=run.id,
                intent=intent,
                result=result,
                sources=sources,
                tools_used=[tool_name],
                status="completed",
            )
            run.status = "completed"
            run.result_json = {
                **response.model_dump(),
                "agent_state": {
                    "attempt_count": attempt + 1,
                    "attempts": attempts,
                    "termination_reason": "max_attempts_reached",
                },
            }
            db.commit()
            return response

        # fallback safety
        response = AgentRunResponse(
            run_id=run.id,
            intent=intent,
            result=AgentResult(type="answer", content="Agent stopped without a final result."),
            sources=[],
            tools_used=[tool_name],
            status="completed",
        )
        run.status = "completed"
        run.result_json = {
            **response.model_dump(),
            "agent_state": {
                "attempt_count": len(attempts),
                "attempts": attempts,
                "termination_reason": "fallback_exit",
            },
        }
        db.commit()
        return response