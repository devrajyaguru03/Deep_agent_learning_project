"""Persistent synchronous turn runtime. One worker, one lock per thread.

Deep Agents supplies planning/delegation; this module owns approvals and checkpoints.
"""

import json
import sqlite3
from copy import deepcopy
from pathlib import Path
from threading import RLock
from typing import TypedDict

from langchain_core.messages import AIMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.errors import GraphInterrupt, GraphRecursionError
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command
from pydantic import ValidationError

from app.activity import (
    COMPLETED_TOOLS,
    STAGES,
    TERMINAL,
    ActivityCallback,
    record_todos,
    record_update,
)
from app.approval import (
    ApprovalRequired,
    ApprovedTools,
    approval_middleware,
    ask_clarification,
    submit_plan,
)
from app.conversation import answer_text, approval_message, conversational_response
from app.directory_reads import directory_answer, directory_request, requested_level
from app.logging_config import logger
from app.metadata import MetadataStore
from app.planning import InvalidPlan, is_text_tool_call, validate_plan_actions
from app.provider_runtime import PROVIDER_ERRORS, provider_error
from app.schemas import Plan, PlanProposal, new_id
from app.settings import EMPLOYEE_DB_PATH
from app.sql_tools import (
    CoverageClarificationRequired,
    EmployeeSearchRequest,
    ReportValidationError,
)


class TurnState(TypedDict, total=False):
    thread_id: str
    turn_id: str | None
    run_id: str | None
    status: str
    messages: list[dict]
    message_sources: dict[str, list[dict]]
    plan_version: int
    plan: dict | None
    pending_interrupt: dict | None
    approval_decision: str | None
    progress: list[str]
    result_references: dict
    error: dict | None
    last_request: list[str]
    pause_type: str
    clarification_question: str
    feedback: str
    agent_resume: dict | None
    execution_mode: str | None
    rag_document_ids: list[str]


class Conflict(ValueError):
    """A stale, conflicting, or already resolved request (HTTP 409)."""


def _department_headcount(state):
    """Recognize a standalone headcount with one matching, approved department filter."""
    plan = state["plan"]
    searches = plan["employee_searches"]
    if (
        plan["specialists"] != ["sql"]
        or plan["document_ids"]
        or plan["leave_reports"]
        or len(searches) != 1
        or state["plan_version"] != 1
        or state["messages"][-1]["role"] != "user"
    ):
        return False
    search = EmployeeSearchRequest.model_validate(searches[0])
    if not search.department or search != EmployeeSearchRequest(
        department=search.department, count_only=True, limit=search.limit
    ):
        return False
    question = " ".join(state["messages"][-1]["content"].casefold().split()).rstrip(
        "?."
    )
    department = search.department.casefold()
    return question in {
        f"how many employees are in {department}",
        f"how many employees are in the {department} department",
        f"{department} headcount",
    }


def supports_direct_reports(state):
    """Only closed, SQL-only plans qualify; mixed investigations keep delegation."""
    plan = state.get("plan") or {}
    return (
        set(plan.get("specialists", [])) == {"sql"}
        and not plan.get("document_ids")
        and bool(plan.get("employee_searches") or plan.get("leave_reports"))
    )


class ThreadRuntime:
    def __init__(
        self,
        storage_dir,
        *,
        db_path=EMPLOYEE_DB_PATH,
        providers=None,
        retrieve=None,
        graph_step_timeout_seconds=120,
        graph_recursion_limit=100,
    ):
        directory = Path(storage_dir)
        directory.mkdir(parents=True, exist_ok=True)
        self.metadata = MetadataStore(directory / "application.sqlite3")
        self.connection = sqlite3.connect(
            directory / "agent_checkpoints.sqlite3",
            check_same_thread=False,
            timeout=30.0,
        )
        self.connection.execute("PRAGMA busy_timeout = 30000")
        self.checkpointer = SqliteSaver(self.connection)
        self.checkpointer.setup()
        self.db_path = db_path
        self.providers = providers
        self.retrieve = retrieve
        self.documents = None
        self.graph_step_timeout_seconds = graph_step_timeout_seconds
        self.graph_recursion_limit = graph_recursion_limit
        self._locks = {}
        self._registry_lock = RLock()
        builder = StateGraph(TurnState)
        builder.add_node("pause", self._pause)
        builder.add_edge(START, "pause")
        builder.add_edge("pause", END)
        self.graph = builder.compile(checkpointer=self.checkpointer)
        self._recover_active_runs()

    def _recover_active_runs(self):
        """One local worker owns this store; no provider calls run at startup."""
        for state in self.metadata.list_threads():
            if not state.get("turn_id"):
                continue
            snapshot = self.graph.get_state(self._config(state))
            if snapshot.values:
                state = self._normalize(snapshot)
            if state["status"] not in {"planning", "running"}:
                self.metadata.save(state)
                continue
            state.update(
                status="failed",
                error={
                    "code": "run_interrupted",
                    "message": "The backend stopped during this request. Retry to continue from saved work.",
                    "retryable": True,
                    "recoverable": True,
                },
            )
            self.save_agent_state(state)

    def invalidate_document(self, document_id):
        with self.metadata.lock:
            ids = [
                row[0]
                for row in self.metadata.connection.execute("SELECT id FROM threads")
            ]
        for thread_id in ids:
            with self.lock(thread_id), self.lock(thread_id + ":data"):
                state = self.get(thread_id)
                if (
                    state.get("plan")
                    and document_id in state["plan"]["document_ids"]
                    and state["status"] in {"awaiting_approval", "running", "failed"}
                ):
                    state.update(
                        status="failed",
                        approval_decision=None,
                        pending_interrupt=None,
                        error={
                            "code": "document_removed",
                            "retryable": False,
                            "message": "A selected document was removed. Start a new question and plan.",
                        },
                    )
                    self.graph.update_state(self._config(state), state, as_node="pause")
                    self.metadata.save(state)

    def close(self):
        self.connection.close()
        self.metadata.close()

    def lock(self, thread_id):
        with self._registry_lock:
            return self._locks.setdefault(thread_id, RLock())

    @staticmethod
    def _config(state):
        return {
            "configurable": {"thread_id": state["thread_id"] + ":" + state["turn_id"]}
        }

    def create_thread(self):
        state = {
            "thread_id": new_id(),
            "turn_id": None,
            "run_id": None,
            "status": "completed",
            "messages": [],
            "plan_version": 0,
            "plan": None,
            "pending_interrupt": None,
            "approval_decision": None,
            "progress": [],
            "result_references": {},
            "error": None,
        }
        self.metadata.save(state)
        return state

    def list_threads(self):
        return self.metadata.list_threads()

    def get(self, thread_id):
        lock = self.lock(thread_id)
        if not lock.acquire(blocking=False):
            return self.metadata.read(thread_id)
        try:
            state = self.metadata.read(thread_id)
            if state["turn_id"]:
                snapshot = self.graph.get_state(self._config(state))
                if snapshot.values:
                    state = self._normalize(snapshot)
                    self.metadata.save(state)
            return state
        finally:
            lock.release()

    def activity(self, thread_id):
        # Read persisted metadata directly; never wait for an executing graph lock.
        state = self.metadata.read(thread_id)
        event = self.metadata.read_activity(thread_id)
        active = state["status"] in {"planning", "running"}
        stage = (
            event["stage"]
            if event and event["run_id"] == state["run_id"]
            else "thinking"
        )
        progress = self.metadata.read_progress(thread_id, state["run_id"])
        return {
            "run_id": state["run_id"],
            "status": state["status"],
            "active": active,
            "stage": stage if active else state["status"],
            "message": STAGES.get(stage, STAGES["thinking"])
            if active
            else TERMINAL.get(state["status"], "Ready"),
            "completed_tools": [
                COMPLETED_TOOLS[name]
                for name in progress["completed_tools"]
                if name in COMPLETED_TOOLS
            ],
            "todos": progress["todos"],
            "answer_text": progress.get("answer_text", "")
            if active or state["status"] == "completed"
            else "",
        }

    def _normalize(self, snapshot):
        state = deepcopy(snapshot.values)
        state.pop("__interrupt__", None)
        pending = [item for task in snapshot.tasks for item in task.interrupts]
        if pending:
            item = pending[0]
            kind = "approval" if "action_requests" in item.value else "clarification"
            state["status"] = (
                "awaiting_approval" if kind == "approval" else "needs_clarification"
            )
            state["pending_interrupt"] = {
                "id": item.id,
                "type": kind,
                "payload": item.value,
            }
        elif not (state.get("pending_interrupt") or {}).get("agent"):
            state["pending_interrupt"] = None
        return state

    def _request(self, thread_id, request_id, body, operation):
        fingerprint = json.dumps(body, sort_keys=True)
        lock = self.lock(thread_id)
        if not lock.acquire(blocking=False):
            raise Conflict("Thread is busy. Reload its state and retry.")
        try:
            receipt = self.metadata.receipt(thread_id, request_id)
            if receipt:
                if receipt[0] != fingerprint:
                    raise Conflict(
                        "Request ID was already used with different arguments."
                    )
                return receipt[1]
            state = self.get(thread_id)
            # Recover a graph commit if a process stopped before writing its receipt.
            if state.get("last_request") == [request_id, fingerprint]:
                result = state
            else:
                state["last_request"] = [request_id, fingerprint]
                result = operation(state)
                if not result["pending_interrupt"]:
                    self.graph.update_state(self._config(result), result)
                self.metadata.save(result)
            self.metadata.record(thread_id, request_id, fingerprint, result)
            return result
        finally:
            lock.release()

    def start_turn(self, thread_id, request_id, question):
        def start(state):
            if state["status"] not in {"completed", "cancelled", "failed"}:
                raise Conflict("Resolve the current turn before starting another.")
            state = {
                **state,
                "turn_id": new_id(),
                "run_id": new_id(),
                "status": "planning",
                "messages": [*state["messages"], {"role": "user", "content": question}],
                "plan_version": 0,
                "plan": None,
                "pending_interrupt": None,
                "approval_decision": None,
                "progress": [],
                "result_references": {},
                "error": None,
                "agent_resume": None,
                "execution_mode": None,
                "rag_document_ids": [],
            }
            lookup = directory_request(question)
            if lookup:
                state.update(execution_mode="directory_read", status="running")
                self.save_agent_state(state)
                return self._run_directory_read(state, lookup)
            reply = conversational_response(question)
            if reply is not None:
                state.update(
                    execution_mode="conversational",
                    status="completed",
                    messages=[
                        *state["messages"],
                        {"role": "assistant", "content": reply},
                    ],
                    error=None,
                )
                self.save_agent_state(state)
                return state
            self.save_agent_state(state)
            return self._run_agent(state) if self.providers is not None else state

        return self._request(thread_id, request_id, {"question": question}, start)

    def propose(self, thread_id, request_id, proposal):
        proposal = PlanProposal.model_validate(proposal)

        def propose(state):
            if state["status"] != "planning":
                raise Conflict("A proposal requires a planning turn.")
            plan = Plan(
                **proposal.model_dump(),
                plan_id=new_id(),
                version=state["plan_version"] + 1,
                turn_id=state["turn_id"],
            )
            state.update(
                plan=plan.model_dump(mode="json"),
                plan_version=plan.version,
                approval_decision=None,
                pause_type="approval",
                status="planning",
            )
            return self._invoke(state)

        return self._request(
            thread_id,
            request_id,
            {"proposal": proposal.model_dump(mode="json")},
            propose,
        )

    def clarify(self, thread_id, request_id, question):
        def clarify(state):
            if state["status"] != "planning":
                raise Conflict("Clarification requires a planning turn.")
            state.update(pause_type="clarification", clarification_question=question)
            return self._invoke(state)

        return self._request(
            thread_id, request_id, {"clarification": question}, clarify
        )

    def decide(self, thread_id, request):
        def decide(state):
            pending = state["pending_interrupt"]
            if (
                request.turn_id != state["turn_id"]
                or request.plan_version != state["plan_version"]
                or (pending and request.interrupt_id != pending["id"])
                or (
                    not pending
                    and (
                        request.decision != "cancel"
                        or request.interrupt_id != ""
                        or state["status"] not in {"planning", "running", "failed"}
                    )
                )
            ):
                raise Conflict(
                    "Decision is stale or the interrupt is already resolved."
                )
            if request.decision == "cancel":
                state.update(
                    status="cancelled",
                    approval_decision="cancel",
                    pending_interrupt=None,
                )
                # Clear pending graph work so no resume can revive this turn.
                self.graph.update_state(self._config(state), state, as_node="pause")
                return state
            if pending["type"] == "clarification":
                if request.decision != "clarify":
                    raise Conflict("This interrupt requires a clarification answer.")
                state["messages"].append(
                    {
                        "role": "assistant",
                        "content": pending["payload"].get(
                            "question", "Could you tell me a little more?"
                        ),
                    }
                )
                payload = {"answer": request.feedback}
            else:
                if request.decision not in {"approve", "request_changes"}:
                    raise Conflict("This interrupt requires a plan decision.")
                payload = {
                    "decisions": [
                        {"type": "approve"}
                        if request.decision == "approve"
                        else {"type": "reject", "message": request.feedback}
                        for _ in pending["payload"]["action_requests"]
                    ]
                }
            if (
                request.decision == "approve"
                and self.documents
                and not self.documents.available(state["plan"]["document_ids"])
            ):
                raise Conflict("A selected document is unavailable. Submit a new plan.")
            if (
                request.decision == "approve"
                and pending.get("agent")
                and _department_headcount(state)
            ):
                state["execution_mode"] = "department_headcount"
            if (
                request.decision == "approve"
                and pending.get("agent")
                and state.get("execution_mode") != "department_headcount"
                and supports_direct_reports(state)
            ):
                state["execution_mode"] = "approved_reports"
            if pending["type"] == "approval":
                state["messages"].append(
                    {"role": "assistant", "content": approval_message(state)}
                )
                if request.decision == "approve":
                    state["messages"].append({"role": "user", "content": "Approved"})
            state.update(approval_decision=request.decision, feedback=request.feedback)
            if pending.get("agent"):
                # Persist the explicit decision before resuming the deep checkpoint.
                # A crash before it consumes Command must replay this exact payload.
                state["agent_resume"] = {pending["id"]: payload}
                state["pending_interrupt"] = None
                state["status"] = (
                    "running" if request.decision == "approve" else "planning"
                )
                if request.decision in {"clarify", "request_changes"}:
                    state["messages"].append(
                        {"role": "user", "content": request.feedback}
                    )
                self.save_agent_state(state)
                return self._run_agent(state, Command(resume={pending["id"]: payload}))
            return self._invoke(
                state, Command(update=state, resume={pending["id"]: payload})
            )

        return self._request(
            thread_id, request.client_request_id, request.model_dump(), decide
        )

    def save_agent_state(self, state):
        """Mirror public state separately from the Deep Agent's private messages."""
        self._save_answer_sources(state)
        self.graph.update_state(self._config(state), state)
        self.metadata.save(state)

    def _save_answer_sources(self, state):
        if state["status"] != "completed" or not state["messages"]:
            return
        index = str(len(state["messages"]) - 1)
        sources = state.setdefault("message_sources", {})
        if state["messages"][-1]["role"] != "assistant" or index in sources:
            return
        citations = []
        reports = []
        for result in state["result_references"].values():
            if not isinstance(result, dict):
                continue
            if "columns" in result:
                reports.append(result)
            for excerpt in result.get("excerpts", []):
                citation = {
                    "label": f"{excerpt['filename']} · page {excerpt['page']}",
                    "url": f"/documents/{excerpt['document_id']}/file#page={excerpt['page']}",
                }
                if citation not in citations:
                    citations.append(citation)
        if reports:
            source_id = (
                state["turn_id"]
                if state.get("execution_mode")
                in {"department_headcount", "directory_read"}
                else new_id()
            )
            self.metadata.save_report_source(state["thread_id"], source_id, reports)
            citations.insert(
                0,
                {
                    "label": "Employee report",
                    "url": f"/threads/{state['thread_id']}/reports/{source_id}",
                },
            )
        sources[index] = citations

    def retry_agent(self, thread_id, request_id):
        def retry(state):
            if (
                (
                    self.providers is None
                    and state.get("execution_mode") != "directory_read"
                )
                or state["status"] != "failed"
                or not (state.get("error") or {}).get("recoverable", False)
            ):
                raise Conflict("Only a failed agent run can be retried.")
            state.update(
                status="running"
                if state["approval_decision"] == "approve"
                else "planning",
                error=None,
            )
            if (
                state.get("approval_decision") == "approve"
                and not state.get("execution_mode")
                and supports_direct_reports(state)
            ):
                state["execution_mode"] = "approved_reports"
            self.save_agent_state(state)
            return self._run_agent(state, retry=True)

        return self._request(thread_id, request_id, {"retry": True}, retry)

    def _run_agent(self, state, command=None, *, retry=False):
        from app.document_rag import is_policy_question

        if state.get("execution_mode") == "directory_read":
            lookup = directory_request(state["messages"][-1]["content"])
            if lookup is not None:
                return self._run_directory_read(state, lookup)
            state.update(execution_mode=None, status="planning")

        if state.get("execution_mode") == "approved_reports":
            return self._run_approved_reports(state)

        if state.get("execution_mode") == "department_headcount":
            return self._run_department_headcount(state)

        latest_question = state["messages"][-1]["content"]
        followup = (
            self._policy_followup(state, latest_question)
            if not retry and command is None and self.documents is not None and self.retrieve is not None
            else None
        )
        if state.get("execution_mode") == "document_rag" or (
            not retry
            and command is None
            and self.documents is not None
            and self.retrieve is not None
            and (
                (
                    is_policy_question(latest_question)
                    and not self._mentions_employee_filter(latest_question)
                )
                or followup is not None
            )
        ):
            return self._run_document_rag(state, followup=followup)

        from app.activity import record_answer_chunk
        from app.hr_agent import WorkflowIncomplete, create_hr_agent, missing_reads

        agent = create_hr_agent(
            self, state["thread_id"], self.providers, retrieve=self.retrieve
        )
        config = {
            "configurable": {
                "thread_id": self._config(state)["configurable"]["thread_id"] + ":deep"
            },
            "recursion_limit": self.graph_recursion_limit,
        }
        activity = ActivityCallback(self.metadata, state["thread_id"], state["run_id"])
        config["callbacks"] = [activity]
        activity.publish("thinking")
        self.metadata.clear_answer(state["thread_id"], state["run_id"])
        agent.step_timeout = self.graph_step_timeout_seconds
        try:
            initial_messages = self._agent_input_messages(state)
            if retry:
                snapshot = agent.get_state(config)
                pending = [item for task in snapshot.tasks for item in task.interrupts]
                if pending:
                    saved_resume = state.get("agent_resume") or {}
                    if not all(item.id in saved_resume for item in pending):
                        # A proposal committed before its public state was saved.
                        # Expose the original interrupt instead of approving it.
                        return self._finish_agent(state, snapshot)
                    agent_input = Command(resume=saved_resume)
                else:
                    agent_input = (
                        None if snapshot.values else {"messages": initial_messages}
                    )
            else:
                agent_input = (
                    command if command is not None else {"messages": initial_messages}
                )
            saved = self.metadata.read(state["thread_id"])
            stream_answer_ready = (
                saved.get("approval_decision") == "approve"
                and not missing_reads(saved)
            )
            for chunk in agent.stream(
                agent_input,
                config,
                stream_mode=["updates", "messages"],
                subgraphs=True,
                version="v2",
                durability="sync",
            ):
                if chunk["type"] == "updates":
                    saved = self.metadata.read(state["thread_id"])
                    record_update(
                        self.metadata,
                        saved,
                        chunk["ns"],
                        chunk["data"],
                    )
                    stream_answer_ready = (
                        saved.get("approval_decision") == "approve"
                        and not missing_reads(saved)
                    )
                elif chunk["type"] == "messages" and stream_answer_ready:
                    record_answer_chunk(
                        self.metadata, saved, chunk["ns"], chunk["data"]
                    )
        except PROVIDER_ERRORS as error:
            state = self.get(state["thread_id"])
            state.update(status="failed", error=provider_error("agent", error))
            self.save_agent_state(state)
            return state
        except sqlite3.Error:
            state = self.get(state["thread_id"])
            state.update(
                status="failed",
                error={
                    "code": "database_unavailable",
                    "recoverable": True,
                    "retryable": True,
                    "message": "The database could not complete this step. Retry once it is available.",
                },
            )
            self.save_agent_state(state)
            return state
        except InvalidPlan:
            state = self.get(state["thread_id"])
            state.update(
                status="failed",
                pending_interrupt=None,
                approval_decision=None,
                error={
                    "code": "invalid_plan",
                    "retryable": False,
                    "message": "The assistant could not create a valid plan after two corrections. Please rephrase the request.",
                },
            )
            self.save_agent_state(state)
            return state
        except WorkflowIncomplete:
            state = self.get(state["thread_id"])
            state.update(
                status="failed",
                pending_interrupt=None,
                error={
                    "code": "execution_incomplete",
                    "retryable": False,
                    "message": "The assistant did not finish the approved report. Start the question again.",
                },
            )
            self.save_agent_state(state)
            return state
        except GraphRecursionError:
            state = self.get(state["thread_id"])
            state.update(
                status="failed",
                pending_interrupt=None,
                error={
                    "code": "iteration_limit",
                    "retryable": False,
                    "message": "The agent reached its execution limit. Start a more specific question.",
                },
            )
            self.save_agent_state(state)
            return state
        except Exception as error:
            if isinstance(error, GraphInterrupt):
                raise
            logger.error(
                "agent_execution_failed",
                extra={"thread_id": state["thread_id"], "run_id": state["run_id"]},
                exc_info=True,
            )
            state = self.get(state["thread_id"])
            state.update(
                status="failed",
                pending_interrupt=None,
                error={
                    "code": "internal_error",
                    "retryable": False,
                    "recoverable": False,
                    "message": "The assistant could not complete this request. Try rephrasing or starting a new conversation.",
                },
            )
            self.save_agent_state(state)
            return state
        state = self.get(state["thread_id"])
        snapshot = agent.get_state(config)
        return self._finish_agent(state, snapshot)

    def _run_approved_reports(self, state):
        """Run exact approved reads once, then synthesize without execution tools."""
        from langchain_core.messages.utils import count_tokens_approximately

        from app.provider_runtime import RequestBudgetExceeded
        from app.report_workflow import report_messages

        thread, run = state["thread_id"], state["run_id"]
        tools = self.agent_tools(thread)
        try:
            tools._plan(state["turn_id"], state["plan_version"], "sql")
            if not supports_direct_reports(state):
                raise ApprovalRequired("A SQL-only approved report plan is required.")
            for field, kind, name in (
                ("employee_searches", "employees", "find_employees"),
                ("leave_reports", "report", "run_leave_report"),
            ):
                for arguments in state["plan"][field]:
                    # Use the same receipts as the Deep Agent so an older failed
                    # turn can reuse completed reads without bypassing approval.
                    key = json.dumps(
                        [state["turn_id"], state["plan_version"], kind, arguments],
                        sort_keys=True,
                    )
                    tools._plan(state["turn_id"], state["plan_version"], "sql")
                    if key not in state["result_references"]:
                        self.metadata.save_activity(thread, run, name)
                        result = getattr(tools, name)(
                            state["turn_id"], state["plan_version"], **arguments
                        )
                        state["result_references"][key] = result
                        self.save_agent_state(state)
                        self.metadata.update_progress(thread, run, tool=name)
            # A standalone roster already has a complete answer in the approved rows.
            question = next(
                (
                    m["content"]
                    for m in reversed(state["messages"])
                    if m["role"] == "user" and m["content"] != "Approved"
                ),
                "",
            )
            searches = state["plan"]["employee_searches"]
            if (
                requested_level(question)
                and len(searches) == 1
                and not state["plan"]["leave_reports"]
            ):
                search = EmployeeSearchRequest.model_validate(searches[0])
                if search.grade and search == EmployeeSearchRequest(
                    grade=search.grade, limit=search.limit
                ):
                    report_key = json.dumps(
                        [
                            state["turn_id"],
                            state["plan_version"],
                            "employees",
                            searches[0],
                        ],
                        sort_keys=True,
                    )
                    report = state["result_references"][report_key]
                    rows = report["rows"]
                    summary = f"Grade {search.grade}: {len(rows)} employees shown."
                    if report["truncated"]:
                        summary += " More employees match this grade."
                    lines = [
                        f"- {row['first_name']} {row['last_name']} (ID {row['employee_id']}) — {row['department']}"
                        for row in rows
                    ]
                    state["messages"].append(
                        {"role": "assistant", "content": "\n".join([summary, *lines])}
                    )
                    state.update(
                        status="completed",
                        error=None,
                        agent_resume=None,
                        pending_interrupt=None,
                        progress=list(state["plan"]["steps"]),
                    )
                    self.save_agent_state(state)
                    return state
            messages = report_messages(state)
            model = (
                getattr(self.providers, "planner_chat", None)
                or self.providers.gemini_chat
            )
            output = (
                getattr(model, "max_tokens", None)
                or getattr(model, "max_output_tokens", None)
                or getattr(model, "num_predict", None)
                or 2048
            )
            budget = getattr(self.providers, "request_token_budget", 7500)
            messages = None
            for max_chars, max_rows in ((6000, 10), (3000, 5), (1500, 3), (800, 1)):
                candidate = report_messages(
                    state, max_chars=max_chars, max_rows=max_rows
                )
                if count_tokens_approximately(candidate) + output <= budget:
                    messages = candidate
                    break
            if messages is None:
                raise RequestBudgetExceeded()
            self.metadata.save_activity(thread, run, "response")
            self.metadata.clear_answer(thread, run)
            response = None
            for chunk in model.stream(
                messages,
                config={
                    "callbacks": [
                        ActivityCallback(
                            self.metadata, thread, run, stage="report_answer"
                        )
                    ]
                },
            ):
                response = chunk if response is None else response + chunk
                if isinstance(chunk, AIMessage) and not chunk.tool_calls:
                    text = chunk.text
                    if text:
                        self.metadata.stream_answer(thread, run, "report-answer", text)
            answer = answer_text(response.content) if response is not None else ""
            if (
                not isinstance(response, AIMessage)
                or response.tool_calls
                or not answer
                or is_text_tool_call(answer)
            ):
                state.update(
                    status="failed",
                    error={
                        "code": "invalid_answer",
                        "retryable": True,
                        "recoverable": True,
                        "message": "The assistant returned no usable answer. Retry to reuse the saved report.",
                    },
                )
                self.metadata.clear_answer(thread, run)
            else:
                state["messages"].append({"role": "assistant", "content": answer})
                state.update(
                    status="completed",
                    error=None,
                    progress=list(state["plan"]["steps"]),
                )
        except PROVIDER_ERRORS as error:
            state.update(status="failed", error=provider_error("report_answer", error))
        except CoverageClarificationRequired as error:
            state.update(
                status="failed",
                approval_decision=None,
                error={
                    "code": "invalid_scope",
                    "retryable": False,
                    "recoverable": False,
                    "message": str(error),
                },
            )
        except (ReportValidationError, sqlite3.Error, ApprovalRequired) as error:
            retryable = isinstance(error, sqlite3.OperationalError)
            state.update(
                status="failed",
                error={
                    "code": "approved_report_failed",
                    "retryable": retryable,
                    "recoverable": retryable,
                    "message": "The approved report could not be read. Check its scope and data availability.",
                },
            )
        except Exception:  # noqa: BLE001 - persist failed state so thread never stays stuck running
            logger.error(
                "approved_reports_failed",
                extra={"thread_id": thread, "run_id": run},
                exc_info=True,
            )
            state.update(
                status="failed",
                error={
                    "code": "internal_error",
                    "retryable": False,
                    "recoverable": False,
                    "message": "The approved report could not be completed.",
                },
            )
        state.update(agent_resume=None, pending_interrupt=None)
        self.save_agent_state(state)
        return state

    def _run_directory_read(self, state, lookup):
        from app.sql_tools import find_employees

        thread, run = state["thread_id"], state["run_id"]
        self.metadata.save_activity(thread, run, "find_employees")
        try:
            report = find_employees(**lookup.model_dump(), db_path=self.db_path)
        except ReportValidationError:
            # A longer or ambiguous phrase can resemble a department. Only an
            # exact directory match qualifies for the direct route.
            state.update(execution_mode=None, status="planning")
            self.save_agent_state(state)
            return self._run_agent(state) if self.providers is not None else state
        except sqlite3.Error as error:
            retryable = isinstance(error, sqlite3.OperationalError)
            state.update(
                status="failed",
                error={
                    "code": "directory_read_failed",
                    "message": "The employee directory could not be read.",
                    "retryable": retryable,
                    "recoverable": retryable,
                },
            )
        except Exception:  # noqa: BLE001 - persist failed state so thread never stays stuck running
            logger.error(
                "directory_read_failed",
                extra={"thread_id": thread, "run_id": run},
                exc_info=True,
            )
            state.update(
                status="failed",
                error={
                    "code": "directory_read_failed",
                    "message": "The employee directory could not be read.",
                    "retryable": False,
                    "recoverable": False,
                },
            )
        else:
            state["result_references"]["directory_read"] = report
            state["messages"].append(
                {"role": "assistant", "content": directory_answer(lookup, report)}
            )
            state.update(status="completed", error=None)
            self.metadata.update_progress(thread, run, tool="find_employees")
        self.save_agent_state(state)
        return state

    def _run_department_headcount(self, state):
        search = state["plan"]["employee_searches"][0]
        thread = state["thread_id"]
        run = state["run_id"]
        self.metadata.save_activity(thread, run, "find_employees")
        try:
            report = self.agent_tools(thread).find_employees(
                state["turn_id"], state["plan_version"], **search
            )
        except (ReportValidationError, sqlite3.Error) as error:
            retryable = isinstance(error, sqlite3.OperationalError)
            state.update(
                status="failed",
                error={
                    "code": "headcount_failed",
                    "message": "The approved employee count could not be retrieved.",
                    "retryable": retryable,
                    "recoverable": retryable,
                },
            )
        except Exception:  # noqa: BLE001 - persist failed state so thread never stays stuck running
            logger.error(
                "headcount_failed",
                extra={"thread_id": thread, "run_id": run},
                exc_info=True,
            )
            state.update(
                status="failed",
                error={
                    "code": "headcount_failed",
                    "message": "The approved employee count could not be retrieved.",
                    "retryable": False,
                    "recoverable": False,
                },
            )
        else:
            count = report["rows"][0]["employee_count"] if report["rows"] else 0
            noun = "employee" if count == 1 else "employees"
            answer = f"{search['department']} has {count} {noun}."
            state["result_references"]["department_headcount"] = report
            state["messages"].append({"role": "assistant", "content": answer})
            self.metadata.update_progress(thread, run, tool="find_employees")
            state.update(
                status="completed", error=None, progress=list(state["plan"]["steps"])
            )
            record_todos(
                self.metadata,
                state,
                [
                    {"content": step, "status": "completed"}
                    for step in state["progress"]
                ],
            )
        state["agent_resume"] = None
        self.save_agent_state(state)
        return state

    @staticmethod
    def _agent_input_messages(state):
        """Build alternating role history for a fresh Deep Agent turn without prior failed noise."""
        cleaned = []
        raw = state.get("messages", [])
        for index, message in enumerate(raw):
            role = message.get("role")
            content = message.get("content", "")
            if not content:
                continue
            if (
                index < len(raw) - 2
                and role == "assistant"
                and raw[index + 1].get("role") == "user"
                and raw[index + 1].get("content") == "Approved"
                and (index + 2 >= len(raw) - 1 or raw[index + 2].get("role") == "user")
            ):
                # Skip dangling pre-failure approval exchange from a previous failed turn.
                continue
            if (
                index < len(raw) - 1
                and role == "user"
                and content == "Approved"
                and cleaned
                and cleaned[-1]["role"] == "user"
            ):
                continue
            if cleaned and cleaned[-1]["role"] == "user" and role == "user":
                cleaned.append(
                    {
                        "role": "assistant",
                        "content": "The previous request did not finish.",
                    }
                )
            cleaned.append({"role": role, "content": content})
        return cleaned or list(raw)

    def _policy_followup(self, state, question):
        """Detect short follow-ups after a policy-cited answer without SQL/employee terms."""
        import re

        from app.document_rag import _EMPLOYEE_RECORD_PATTERNS

        messages = state.get("messages", [])
        if len(messages) < 3:
            return None
        last_assistant_index = None
        prev_user_question = None
        for idx in range(len(messages) - 2, -1, -1):
            if messages[idx]["role"] == "assistant":
                last_assistant_index = idx
                for j in range(idx - 1, -1, -1):
                    if messages[j]["role"] == "user" and messages[j]["content"] != "Approved":
                        prev_user_question = messages[j]["content"]
                        break
                break
        if last_assistant_index is None or not prev_user_question:
            return None
        sources = (state.get("message_sources") or {}).get(str(last_assistant_index), [])
        prior_was_policy = (
            any("/documents/" in (item.get("url") or "") for item in sources)
            and not any("/reports/" in (item.get("url") or "") for item in sources)
        )
        if not prior_was_policy:
            return None
        text = question.casefold().strip()
        if len(text) > 120 or re.search(_EMPLOYEE_RECORD_PATTERNS, text):
            return None
        if self._mentions_employee_filter(question):
            return None
        if re.search(
            r"\b(detail|details|more|elaborate|explain|exception|exceptions|about that|of that|what about|and what|clarify|example|examples)\b",
            text,
        ):
            return {
                "query": f"{prev_user_question} {question}",
                "history": [
                    {"role": "user", "content": prev_user_question},
                    {
                        "role": "assistant",
                        "content": messages[last_assistant_index]["content"],
                    },
                ],
            }
        return None

    def _mentions_employee_filter(self, question):
        """Keep department/city questions on the guarded report path."""
        import re

        from app.sql_tools import get_employee_filter_values

        filters = get_employee_filter_values(db_path=self.db_path)
        has_employee_intent = bool(
            re.search(
                r"\b(?:employees?|staff|people|who|list|count|headcount|show|details|which|average|avg|sum|total|highest|lowest|max|min)\b",
                question,
                re.IGNORECASE,
            )
        )
        for field, values in filters.items():
            if field == "work_model":
                continue
            if field in {"grade", "probation_status"} and not has_employee_intent:
                continue
            if any(
                re.search(r"\b" + re.escape(value) + r"\b", question, re.IGNORECASE)
                for value in values
            ):
                return True
        return False

    def _run_document_rag(self, state, *, followup=None):
        from app.document_rag import answer_messages

        activity = ActivityCallback(self.metadata, state["thread_id"], state["run_id"])
        if state.get("execution_mode") != "document_rag":
            state["execution_mode"] = "document_rag"
            state["rag_document_ids"] = [
                doc["document_id"]
                for doc in self.documents.catalog()
                if doc["available"]
            ]
        state.update(status="running", error=None)
        self.save_agent_state(state)
        self.metadata.clear_answer(state["thread_id"], state["run_id"])
        ids = state["rag_document_ids"]
        query = followup["query"] if followup else state["messages"][-1]["content"]
        history = followup["history"] if followup else None
        try:
            if not ids:
                answer = "No indexed policy documents are available. Upload a readable PDF first."
            elif not self.documents.available(ids):
                state.update(
                    status="failed",
                    error={
                        "code": "document_removed",
                        "retryable": False,
                        "message": "A selected document was removed. Ask your question again.",
                    },
                )
                self.save_agent_state(state)
                return state
            else:
                evidence = state["result_references"].get("document_rag")
                if evidence is None:
                    activity.publish("policy_retrieval")
                    evidence = self.retrieve(
                        query=query,
                        document_ids=ids,
                        approved_document_ids=ids,
                        top_k=5,
                    )
                    state["result_references"]["document_rag"] = evidence
                    self.save_agent_state(state)
                    self.metadata.update_progress(
                        state["thread_id"],
                        state["run_id"],
                        tool="search_policy_documents",
                    )
                if not evidence.get("excerpts"):
                    answer = "I could not find enough evidence in the indexed policies to answer this question."
                else:
                    activity.publish("response")
                    model = (
                        getattr(self.providers, "document_chat", None)
                        or getattr(self.providers, "planner_chat", None)
                        or self.providers.gemini_chat
                    )
                    response = model.invoke(
                        answer_messages(
                            state["messages"][-1]["content"], evidence, history=history
                        ),
                        config={"callbacks": [activity]},
                    )
                    answer = answer_text(response.content)
                    if (
                        not isinstance(response, AIMessage)
                        or response.tool_calls
                        or is_text_tool_call(answer)
                        or not answer
                    ):
                        state.update(
                            status="failed",
                            error={
                                "code": "empty_answer",
                                "retryable": True,
                                "recoverable": True,
                                "message": "The assistant returned no answer. Retry this question.",
                            },
                        )
                        self.save_agent_state(state)
                        return state
        except PROVIDER_ERRORS as error:
            state.update(status="failed", error=provider_error("document_rag", error))
            self.save_agent_state(state)
            return state
        except sqlite3.Error:
            state.update(
                status="failed",
                error={
                    "code": "database_unavailable",
                    "recoverable": True,
                    "retryable": True,
                    "message": "Policy storage was temporarily busy. Retry this question.",
                },
            )
            self.save_agent_state(state)
            return state
        except Exception:  # noqa: BLE001 - persist failed state so thread never stays stuck running
            logger.error(
                "document_rag_failed",
                extra={"thread_id": state["thread_id"], "run_id": state["run_id"]},
                exc_info=True,
            )
            state.update(
                status="failed",
                error={
                    "code": "document_retrieval_failed",
                    "retryable": False,
                    "recoverable": False,
                    "message": "Policy search failed unexpectedly. Try again or start a new conversation.",
                },
            )
            self.save_agent_state(state)
            return state
        state.update(status="completed", error=None, pending_interrupt=None)
        state["messages"].append({"role": "assistant", "content": answer})
        self.save_agent_state(state)
        return state

    def _finish_agent(self, state, snapshot):
        pending = [item for task in snapshot.tasks for item in task.interrupts]
        if pending:
            item = pending[0]
            approval = "action_requests" in item.value
            if approval:
                actions = item.value["action_requests"]
                try:
                    proposal = validate_plan_actions(actions)
                except (ValueError, ValidationError, KeyError, TypeError):
                    state.update(
                        status="failed",
                        pending_interrupt=None,
                        approval_decision=None,
                        error={
                            "code": "invalid_plan",
                            "retryable": False,
                            "message": "The agent must propose one valid plan before approval. Start a new question.",
                        },
                    )
                    self.save_agent_state(state)
                    return state
                plan = Plan(
                    **proposal.model_dump(),
                    plan_id=new_id(),
                    version=state["plan_version"] + 1,
                    turn_id=state["turn_id"],
                )
                state.update(
                    plan=plan.model_dump(mode="json"),
                    plan_version=plan.version,
                    approval_decision=None,
                )
            state.update(
                status="awaiting_approval" if approval else "needs_clarification",
                pending_interrupt={
                    "id": item.id,
                    "type": "approval" if approval else "clarification",
                    "payload": item.value,
                    "agent": True,
                },
            )
        else:
            message = snapshot.values["messages"][-1]
            answer = answer_text(message.content)
            if is_text_tool_call(answer):
                state.update(
                    status="failed",
                    pending_interrupt=None,
                    error={
                        "code": "invalid_plan",
                        "retryable": False,
                        "message": "The assistant printed a tool instruction instead of requesting approval. Please ask your question again.",
                    },
                )
            elif not isinstance(message, AIMessage) or message.tool_calls or not answer:
                state.update(
                    status="failed",
                    pending_interrupt=None,
                    error={
                        "code": "empty_answer",
                        "retryable": False,
                        "message": "The assistant returned no answer. Please ask your question again.",
                    },
                )
            else:
                state.update(status="completed", pending_interrupt=None, error=None)
                state["messages"].append({"role": "assistant", "content": answer})
        state["agent_resume"] = None
        record_todos(self.metadata, state, snapshot.values.get("todos", []))
        state["progress"] = [
            todo["content"]
            for todo in snapshot.values.get("todos", [])
            if todo["status"] == "completed"
        ]
        self.save_agent_state(state)
        return state

    def _invoke(self, state, command=None):
        self.metadata.save(state)
        self.graph.invoke(
            command if command is not None else state, self._config(state)
        )
        return self._normalize(self.graph.get_state(self._config(state)))

    @staticmethod
    def _pause(state):
        state = deepcopy(state)
        if state["pause_type"] == "clarification":
            answer = ask_clarification(state["clarification_question"])
            state["messages"].append({"role": "user", "content": answer["answer"]})
            state["status"] = "planning"
        else:
            plan = Plan.model_validate(state["plan"])
            message = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "submit_plan",
                        "args": {"plan": plan.model_dump(mode="json")},
                        "id": plan.plan_id,
                    }
                ],
            )
            approval_middleware.after_model({"messages": [message]}, None)
            if state["approval_decision"] == "approve":
                submit_plan(plan)
                state["status"] = "running"
            else:
                state["status"] = "planning"
                state["messages"].append({"role": "user", "content": state["feedback"]})
        state["pending_interrupt"] = None
        return state

    def tools(self, thread_id, *, retrieve=None):
        return ApprovedTools(
            lambda: self.get(thread_id),
            self.lock(thread_id),
            db_path=self.db_path,
            retrieve=retrieve or self.retrieve,
            document_available=self.documents.available if self.documents else None,
        )

    def agent_tools(self, thread_id, *, retrieve=None):
        # Graph tool nodes run on worker threads while the request owns the
        # execution lock. Data tools use their own lock and durable state reader.
        return ApprovedTools(
            lambda: self.metadata.read(thread_id),
            self.lock(thread_id + ":data"),
            db_path=self.db_path,
            retrieve=retrieve or self.retrieve,
            document_available=self.documents.available if self.documents else None,
        )

    def execute_step(self, thread_id, turn_id, version, step_id, specialist, operation):
        """Execute once per turn/version/step; persist safe provider failures for retry."""
        with self.lock(thread_id):
            state = self.get(thread_id)
            if (
                state["status"] == "failed"
                and state.get("approval_decision") == "approve"
            ):
                state.update(status="running", error=None)
                self.graph.update_state(self._config(state), state)
            self.tools(thread_id)._plan(turn_id, version, specialist)
            key = f"{turn_id}:{version}:{step_id}"
            if key in state["result_references"]:
                return state["result_references"][key]
            try:
                result = operation(self.tools(thread_id))
            except CoverageClarificationRequired as error:
                state.update(
                    status="planning",
                    approval_decision=None,
                    pause_type="clarification",
                    clarification_question=str(error),
                )
                self._invoke(state)
                return None
            except PROVIDER_ERRORS as error:
                state.update(status="failed", error=provider_error(specialist, error))
            else:
                state["result_references"][key] = result
                state["progress"].append(step_id)
                state["error"] = None
            self.graph.update_state(self._config(state), state)
            self.metadata.save(state)
            return state["result_references"].get(key)

    def complete(self, thread_id, turn_id, version, answer):
        with self.lock(thread_id):
            state = self.get(thread_id)
            self.tools(thread_id)._plan(
                turn_id, version, state["plan"]["specialists"][0]
            )
            state["status"] = "completed"
            state["messages"].append({"role": "assistant", "content": answer})
            self._save_answer_sources(state)
            self.graph.update_state(self._config(state), state)
            self.metadata.save(state)
            return state
