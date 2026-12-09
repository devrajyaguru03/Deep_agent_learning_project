"""Deep Agents harness with guarded HR reads, public search and arithmetic."""

import json
import re
from typing import Annotated

from deepagents import (
    GeneralPurposeSubagentProfile,
    HarnessProfile,
    create_deep_agent,
    register_harness_profile,
)
from deepagents.backends import StateBackend
from langchain.agents.middleware import (
    AgentMiddleware,
    HumanInTheLoopMiddleware,
    TodoListMiddleware,
)
from langchain.agents.middleware.types import ModelResponse, hook_config
from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.tools import tool
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BeforeValidator, ValidationError

from app.approval import ApprovalRequired, ask_clarification
from app.conversation import answer_text
from app.directory_reads import level_action
from app.planning import InvalidPlan, is_text_tool_call, validate_plan_actions
from app.prompts import DOCUMENT_PROMPT, PARENT_PROMPT, SQL_PROMPT
from app.provider_runtime import (
    PROVIDER_ERRORS,
    RequestBudgetExceeded,
    is_tool_generation_error,
)
from app.schemas import PlanProposal, decode_json_container, new_id
from app.sql_tools import (
    CategoricalField,
    EmployeeSearchRequest,
    LeaveReportRequest,
    ReportValidationError,
    describe_employee_values,
    get_employee_filter_values,
    get_employee_schema,
    get_leave_coverage,
)
from app.utility_tools import calculator, duckduckgo_search


def compact_sql_evidence(result, *, max_chars=6000, max_rows=10):
    """Return a bounded model preview; durable/public evidence stays complete."""
    if not isinstance(result, dict) or "rows" not in result:
        return result
    preview = {**result, "rows": result["rows"][:max_rows]}
    while preview["rows"] and len(json.dumps(preview, ensure_ascii=False)) > max_chars:
        preview["rows"] = preview["rows"][:-1]
    if len(preview["rows"]) < len(result["rows"]):
        preview.update(
            model_preview=True,
            preview_row_count=len(preview["rows"]),
            full_result_location="View report details",
            preview_note="Only a preview is shown to the model. Do not infer population statistics from it. Full rows are saved in report details.",
        )
    return preview


class RequestBudget(AgentMiddleware):
    """Bound estimated input plus output before spending a provider request.

    Estimates are deliberately approximate, not the provider's tokenizer. Never
    drop an approved request or silently cut history that may define its scope.
    """

    def __init__(self, budget=7500):
        self.budget = budget

    def wrap_model_call(self, request, handler):
        # Harness profile filtering occurs later in the middleware chain. Apply
        # the same allowlist here so estimates describe tools actually offered,
        # and never expose a generic filesystem tool to an HR agent.
        excluded = {
            "ls",
            "read_file",
            "write_file",
            "edit_file",
            "delete",
            "glob",
            "grep",
            "execute",
        }
        tools = []
        for item in request.tools:
            schema = convert_to_openai_tool(item)
            name = schema["function"]["name"]
            if name in excluded:
                continue
            if name == "write_todos":
                schema["function"]["description"] = (
                    "Track concise plan steps with pending, in_progress or completed status."
                )
                item = schema
            tools.append(item)
        request = request.override(tools=tools)
        # Also compact durable tool messages from an older app version when a
        # failed conversation is resumed. Preserve message IDs and tool pairing.
        latest_metadata = {}
        for index, message in enumerate(request.messages):
            if isinstance(message, ToolMessage) and message.name in {
                "get_employee_schema",
                "list_policy_documents",
            }:
                latest_metadata[message.name] = index
        compacted = []
        for index, message in enumerate(request.messages):
            if isinstance(message, ToolMessage) and isinstance(message.content, str):
                if (
                    message.name in latest_metadata
                    and index < latest_metadata[message.name]
                ):
                    message = message.model_copy(
                        update={
                            "content": json.dumps(
                                {
                                    "compacted": True,
                                    "note": "Superseded by newer metadata call in this turn.",
                                }
                            )
                        }
                    )
                    compacted.append(message)
                    continue
                try:
                    payload = json.loads(message.content)
                except (ValueError, TypeError):
                    payload = None
                if isinstance(payload, dict) and isinstance(payload.get("rows"), list):
                    message = message.model_copy(
                        update={"content": json.dumps(compact_sql_evidence(payload))}
                    )
                elif (
                    message.name == "submit_plan"
                    and isinstance(payload, dict)
                    and payload.get("status") == "approved"
                    and "plan" in payload
                ):
                    message = message.model_copy(
                        update={
                            "content": json.dumps(
                                {
                                    "status": "approved",
                                    "instruction": payload.get("instruction", ""),
                                }
                            )
                        }
                    )
            compacted.append(message)
        request = request.override(messages=compacted)
        messages = ([request.system_message] if request.system_message else []) + list(
            request.messages
        )
        schemas = [convert_to_openai_tool(t) for t in request.tools]
        output = (
            getattr(request.model, "max_tokens", None)
            or getattr(request.model, "max_output_tokens", None)
            or getattr(request.model, "num_predict", None)
            or 2048
        )
        estimated = (
            count_tokens_approximately(messages) + len(json.dumps(schemas)) / 4 + output
        )
        if estimated > self.budget:
            raise RequestBudgetExceeded(
                "Estimated request exceeds configured token budget."
            )
        return handler(request)


class ToolGenerationRetry(AgentMiddleware):
    """Regenerate rejected tool output without executing or repairing its text."""

    def wrap_model_call(self, request, handler):
        reminder = HumanMessage(
            content=(
                "The provider could not parse your output. If a tool is needed, use "
                "one native tool call with its exact schema and a JSON object for "
                "arguments. If you already have the required evidence, answer directly. "
                "Preserve the requested scope and approval."
            )
        )
        original_messages = request.messages
        for attempt in range(2):
            try:
                return handler(request)
            except PROVIDER_ERRORS as error:
                if attempt == 1 or not is_tool_generation_error(error):
                    raise
                request = request.override(
                    messages=[
                        *original_messages,
                        reminder,
                    ]
                )


class DelegationGuard(AgentMiddleware):
    def __init__(self, runtime, thread_id):
        self.runtime = runtime
        self.thread_id = thread_id

    def wrap_tool_call(self, request, handler):
        if request.tool_call["name"] != "task":
            return handler(request)
        state = self.runtime.metadata.read(self.thread_id)
        specialist = request.tool_call["args"].get("subagent_type")
        try:
            self.runtime.agent_tools(self.thread_id)._plan(
                state["turn_id"], state["plan_version"], specialist
            )
            return handler(request)
        except ApprovalRequired as error:
            return ToolMessage(
                content=str(error), tool_call_id=request.tool_call["id"], status="error"
            )


class WorkflowIncomplete(RuntimeError):
    """The parent repeatedly stopped before fulfilling the approved request."""


def missing_reads(state):
    plan = state.get("plan") or {}

    def normalized(kind, arguments):
        if kind == "employees":
            return EmployeeSearchRequest.model_validate(arguments).model_dump(
                mode="json"
            )
        return arguments

    completed = []
    for key in state["result_references"]:
        try:
            turn, version, kind, arguments = json.loads(key)
        except (ValueError, TypeError):
            continue
        if turn == state["turn_id"] and version == state["plan_version"]:
            completed.append((kind, normalized(kind, arguments)))
    missing = [
        {"tool": tool, "request": arguments}
        for field, kind, tool in (
            ("leave_reports", "report", "run_leave_report"),
            ("employee_searches", "employees", "find_employees"),
        )
        for arguments in plan.get(field, [])
        if (kind, normalized(kind, arguments)) not in completed
    ]
    searched = {
        document_id
        for kind, arguments in completed
        if kind == "documents"
        for document_id in arguments["document_ids"]
    }
    if set(plan.get("document_ids", [])) - searched:
        missing.append(
            {"tool": "search_policy_documents", "document_ids": plan["document_ids"]}
        )
    return missing


_PLAN_SCHEMA_HINT = (
    "Use real JSON arrays ([]), never quoted strings ('[]'). "
    "employee_searches keys: department, city, name, employee_id, grade, work_model, "
    "probation_status, profile (directory|compensation|work|lifecycle|conduct|security), "
    "operation (list|max|min|avg|sum|avg_sum), count_only, group_by, sort_by, sort_order, limit "
    '(e.g. {"department": "<dept>", "profile": "compensation", "operation": "sum"} or {"employee_id": 1, "profile": "compensation"}). '
    "leave_reports keys: start_month, end_month, metric, group_by, department, employee_id. "
    'Keep leave_reports=[] and document_ids=[] (omit "documents" from specialists) unless policy PDFs are needed.'
)


class ExecutionGuard(AgentMiddleware):
    """Use server approval, and repair premature final answers at most twice."""

    correction_prefix = "Application execution check: "

    def __init__(self, runtime, thread_id):
        self.runtime = runtime
        self.thread_id = thread_id

    def wrap_model_call(self, request, handler):
        def tool_name(item):
            if isinstance(item, dict) and "function" in item:
                return item["function"].get("name", "")
            return getattr(item, "name", "")

        saved = self.runtime.metadata.read(self.thread_id)
        latest = request.messages[-1]
        if (
            saved["status"] == "planning"
            and not saved.get("plan")
            and isinstance(latest, HumanMessage)
            and isinstance(latest.content, str)
            and latest.content == saved["messages"][-1]["content"]
        ):
            action = level_action(latest.content, self.runtime.db_path)
            if action:
                name, args = action
                return ModelResponse(
                    result=[
                        AIMessage(
                            content="",
                            tool_calls=[{"name": name, "args": args, "id": new_id()}],
                        )
                    ]
                )
        approved = (
            saved.get("approval_decision") == "approve" and saved["status"] == "running"
        )
        if approved:
            content = request.system_message.content if request.system_message else ""
            blocks = (
                [{"type": "text", "text": content}]
                if isinstance(content, str)
                else list(content)
            )
            missing = missing_reads(saved)
            instruction = (
                "SERVER EXECUTION STATE: The user has already approved this plan. "
            )
            if missing:
                instruction += (
                    "Delegate outstanding approved reads with task(subagent_type=..., description=...) copying the exact JSON from Missing reads. Approved plan: "
                    + json.dumps(saved["plan"], separators=(",", ":"))
                    + ". Missing reads: "
                    + json.dumps(missing, separators=(",", ":"))
                )
                hidden_tools = {
                    "submit_plan",
                    "get_employee_schema",
                    "describe_employee_values",
                    "list_policy_documents",
                }
            else:
                instruction += (
                    "All approved reads are complete. Synthesize the returned evidence now. "
                    "State any gaps; do not repeat reads or request approval."
                )
                hidden_tools = {
                    "submit_plan",
                    "clarify",
                    "get_employee_schema",
                    "describe_employee_values",
                    "list_policy_documents",
                    "task",
                }
            blocks.append({"type": "text", "text": instruction})
            request = request.override(
                system_message=SystemMessage(content=blocks),
                tools=[t for t in request.tools if tool_name(t) not in hidden_tools],
            )
        else:
            schema_checked = any(
                isinstance(m, ToolMessage)
                and m.name == "get_employee_schema"
                and getattr(m, "status", None) != "error"
                for m in request.messages
            )
            hidden_planning_tools = {"task"}
            if not schema_checked:
                hidden_planning_tools.add("describe_employee_values")
            request = request.override(
                tools=[
                    t
                    for t in request.tools
                    if tool_name(t) not in hidden_planning_tools
                ]
            )
        return handler(request)

    @hook_config(can_jump_to=["model"])
    def after_model(self, state, runtime):
        message = state["messages"][-1]
        if not isinstance(message, AIMessage):
            return
        saved = self.runtime.metadata.read(self.thread_id)
        approved = (
            saved.get("approval_decision") == "approve" and saved["status"] == "running"
        )
        reason = None
        invalid_proposal = False
        if message.tool_calls:
            clarifications = [a for a in message.tool_calls if a["name"] == "clarify"]
            proposals = [a for a in message.tool_calls if a["name"] == "submit_plan"]
            if clarifications:
                question = (clarifications[0].get("args") or {}).get("question")
                if len(message.tool_calls) != 1:
                    reason = (
                        "Never mix clarify with other tools. Only call clarify alone when a required detail "
                        "is missing from the prompt; otherwise call get_employee_schema / list_policy_documents "
                        "or submit_plan directly without clarify."
                    )
                elif not isinstance(question, str) or not question.strip():
                    reason = (
                        "Call clarify alone with one clear, non-empty question, "
                        "or call get_employee_schema / submit_plan if no clarification is needed."
                    )
            if proposals and not reason:
                if approved:
                    reason = (
                        "All approved reads are complete. Answer the user directly from the retrieved evidence instead of calling submit_plan."
                        if not missing_reads(saved)
                        else "This exact plan is already approved. Delegate with task instead of submitting it again."
                    )
                else:
                    try:
                        proposed = validate_plan_actions(message.tool_calls)
                    except InvalidPlan as error:
                        invalid_proposal = True
                        schema_checked = any(
                            isinstance(m, ToolMessage)
                            and m.name == "get_employee_schema"
                            and getattr(m, "status", None) != "error"
                            for m in state["messages"]
                        )
                        discover_prefix = (
                            ""
                            if schema_checked
                            else "Call get_employee_schema first if unsure of valid departments, grades, profiles, or dates. Otherwise c"
                        )
                        lead = f"{discover_prefix}all" if discover_prefix else "Call"
                        reason = (
                            f"The proposed plan is invalid: {error}. "
                            f"{lead} submit_plan once alone using a native tool call with "
                            'plan={"goal": "...", "steps": ["..."], "specialists": ["sql"], '
                            '"employee_searches": [...], "leave_reports": [...], "document_ids": [...], '
                            '"expected_output": "...", "approval_message": "... Shall I go ahead?"}. '
                            + _PLAN_SCHEMA_HINT
                        )
                    if not invalid_proposal:
                        if "sql" in proposed.specialists and not (
                            proposed.employee_searches or proposed.leave_reports
                        ):
                            reason = (
                                "The sql specialist requires at least one concrete request in employee_searches or leave_reports. "
                                + _PLAN_SCHEMA_HINT
                            )
                        elif "documents" in proposed.specialists and not proposed.document_ids:
                            reason = (
                                "The documents specialist requires at least one ready document_id from list_policy_documents. "
                                "Remove 'documents' from specialists if no policy PDFs are needed, or provide ready document_ids."
                            )
                        elif proposed.document_ids and self.runtime.documents is not None:
                            catalog = (
                                self.runtime.documents.catalog()
                                if hasattr(self.runtime.documents, "catalog")
                                else None
                            )
                            if isinstance(catalog, list) and all(
                                isinstance(d, dict) and "document_id" in d
                                for d in catalog
                            ):
                                available_docs = {
                                    d["document_id"]: d.get("filename", d["document_id"])
                                    for d in catalog
                                    if d.get("available")
                                }
                                bad_ids = [
                                    doc_id
                                    for doc_id in proposed.document_ids
                                    if doc_id not in available_docs
                                ]
                                if bad_ids:
                                    if available_docs:
                                        options = ", ".join(
                                            f"{doc_id} ({name})"
                                            for doc_id, name in available_docs.items()
                                        )
                                        reason = (
                                            f"Unknown or unavailable document_ids: {bad_ids}. "
                                            f"Use only ready document_id values: {options}."
                                        )
                                    else:
                                        reason = (
                                            "No indexed policy documents are available. "
                                            "Do not include document_ids; explain that no policy PDFs are indexed."
                                        )
                        if not reason:
                            filters = get_employee_filter_values(
                                db_path=self.runtime.db_path
                            )
                            for req in [*proposed.employee_searches, *proposed.leave_reports]:
                                for column, values in filters.items():
                                    field = "city" if column == "office_city" else column
                                    value = getattr(req, field, None)
                                    if value is not None and value.casefold() not in {
                                        item.casefold() for item in values
                                    }:
                                        reason = (
                                            f"Unknown {column}: {value!r}. Available values: "
                                            + ", ".join(values)
                                            + ". Call clarify to ask the user which available value to use. "
                                            "Do not silently substitute another filter or request approval for an invalid scope."
                                        )
                                        break
                                if reason:
                                    break
                        if not reason and proposed.leave_reports:
                            available = get_leave_coverage(db_path=self.runtime.db_path)
                            for req in proposed.leave_reports:
                                if req.metric in ("earned", "casual") and req.start_month < "2026-01":
                                    reason = (
                                        "Legacy 2025 leave records have no verified earned/casual mapping. "
                                        "Use metric='annual' for 2025 or call clarify to ask for a 2026 period."
                                    )
                                    break
                                if (
                                    req.start_month < available["start_month"]
                                    or req.end_month > available["end_month"]
                                ):
                                    reason = (
                                        f"Requested period ({req.start_month} to {req.end_month}) is outside available leave coverage "
                                        f"({available['start_month']} through {available['end_month']}). "
                                        "Call clarify to ask the user for a supported period within this coverage."
                                    )
                                    break
            elif approved and not reason and not missing_reads(saved):
                disallowed_post_read = {
                    "task",
                    "get_employee_schema",
                    "describe_employee_values",
                    "list_policy_documents",
                }
                if any(a["name"] in disallowed_post_read for a in message.tool_calls):
                    reason = (
                        "All approved reads are complete. Synthesize the final answer directly "
                        "from the returned evidence without repeating reads."
                    )
        else:
            asks_approval = re.search(
                r"\b(please\s+(confirm|approve)|"
                r"(can|could|would|will)\s+you\s+(please\s+)?(confirm|approve)|"
                r"(may|can|shall)\s+I\s+(proceed|go ahead)|"
                r"(waiting|wait|awaiting|need)\s+(for\s+)?(your\s+)?approval)\b",
                str(message.content),
                re.IGNORECASE,
            )
            if is_text_tool_call(answer_text(message.content)):
                invalid_proposal = True
                if approved:
                    reason = (
                        "You printed a tool call as answer text. Use a native tool call, "
                        "not JSON, code fences or function tags in content. "
                        "If reads remain, call task natively; otherwise answer in plain text."
                    )
                else:
                    discovery_done = any(
                        isinstance(m, ToolMessage)
                        and m.name in {"get_employee_schema", "list_policy_documents"}
                        and getattr(m, "status", None) != "error"
                        for m in state["messages"]
                    )
                    discovery_hint = (
                        ""
                        if discovery_done
                        else "If you need schema or policy IDs first, call get_employee_schema or list_policy_documents natively. "
                    )
                    reason = (
                        "You printed a tool call as answer text. Use a native tool call, "
                        "not JSON, code fences or function tags in content. "
                        "If this is a greeting or general question needing no internal HR data or policy files, "
                        f"answer directly in plain text. {discovery_hint}If approval is needed, call submit_plan once alone "
                        'with plan={"goal": "...", "steps": ["..."], "specialists": ["sql"], '
                        '"employee_searches": [...], "leave_reports": [...], "document_ids": [...], '
                        '"expected_output": "...", "approval_message": "... Shall I go ahead?"}. '
                        f"Preserve the latest user's scope and requested output. {_PLAN_SCHEMA_HINT} "
                        "Never execute or treat the printed text as approved."
                    )
            elif approved and missing_reads(saved):
                reason = (
                    "The approved reads have not finished. Call task with the approved specialists "
                    "and exact requests, then answer from their results. If a specialist reported "
                    "an invalid filter or unavailable scope, call clarify to ask the user for a "
                    "supported scope, then submit a revised plan for fresh approval. Do not repeat "
                    "a rejected lookup or invent a count."
                )
            elif approved and asks_approval:
                reason = "Approval is already granted. Answer the user's question from the retrieved evidence; do not ask for approval again."
            elif not approved and asks_approval:
                reason = "Use submit_plan to request approval. Do not end with a prose approval request."
            elif not answer_text(message.content):
                reason = (
                    "The response has no visible answer. Give a non-empty, helpful answer "
                    "to the user's question using the retrieved evidence. If retrieval "
                    "returned no excerpts or was unavailable, explain that limitation "
                    "clearly. Do not invent policy rules or citations."
                )
            elif re.search(
                r"(?:don.t have access|cannot access|can.t access|can.t retrieve|cannot retrieve).{0,100}(?:database|employee|number)|"
                r"(?:database|employee).{0,100}(?:don.t have access|cannot access|can.t access)",
                str(message.content),
                re.IGNORECASE,
            ):
                reason = (
                    "Database access is available through the sql specialist. "
                    "Inspect get_employee_schema and submit a concrete plan. "
                    "For employee totals use employee_searches with count_only=true. "
                    "After approval delegate to sql, then answer with the returned count."
                )
            elif not approved:
                prose = answer_text(message.content)
                no_utility_evidence = not any(
                    isinstance(m, ToolMessage)
                    and m.name in {"duckduckgo_search", "calculator"}
                    and getattr(m, "status", None) != "error"
                    for m in state["messages"]
                )
                schema_or_catalog_ran = any(
                    isinstance(m, ToolMessage)
                    and m.name in {"get_employee_schema", "list_policy_documents"}
                    and getattr(m, "status", None) != "error"
                    for m in state["messages"]
                )
                states_limitation = bool(
                    re.search(
                        r"\b(?:not\s+stored|not\s+available|unavailable|no\s+indexed|not\s+indexed|"
                        r"outside\s+available\s+coverage|unsupported|does\s+not\s+(?:store|contain|include|track)|"
                        r"not\s+recorded)\b",
                        prose,
                        re.IGNORECASE,
                    )
                )
                claims_tool_prose = bool(
                    re.search(
                        r"\b(?:i\s+will|i'll|let\s+me|going\s+to|here\s+is\s+the\s+corrected|calling)\b.{0,45}"
                        r"\b(?:describe_employee_values|get_employee_schema|list_policy_documents|submit_plan|"
                        r"find_employees|run_leave_report|search_policy_documents|clarify|task)\b|"
                        r"\bhere\s+is\s+the\s+corrected\s+(?:response|call)\b|"
                        r"\bcall\s+the\s+[`\"']?(?:describe_employee_values|get_employee_schema|list_policy_documents|"
                        r"submit_plan|find_employees|run_leave_report|search_policy_documents|clarify|task)[`\"']?\s+tool\b",
                        prose,
                        re.IGNORECASE,
                    )
                )
                claims_unverified_hr_data = no_utility_evidence and (
                    bool(
                        re.search(
                            r"\baccording\s+to\s+(?:the\s+)?(?:get_employee_schema|employee\s+data|company\s+data|hr\s+data|database|"
                            r"salary\s+structure\s+policy|policy\s+(?:data|document|documents))\b|"
                            r"\bbased\s+on\s+(?:the\s+)?provided\s+data\b|"
                            r"\brunning\s+this\s+query\b|"
                            r"\bcategorized\s+under\s+the\s+[\"']?(?:salary|leave|department)\b|"
                            r"\b(?:annual_fixed_gross_inr|salary_aggregate|salary_extreme|employee_profile|leave_report)\b|"
                            r"\bemployee\s+id\s*:\s*\d+\b|"
                            r"\b(?:salary|salaries|breakup)\b.{0,40}\b(?:matches|does\s+not\s+match|match(?:es)?)\b.{0,40}\bpolicy\b",
                            prose,
                            re.IGNORECASE,
                        )
                    )
                    or (schema_or_catalog_ran and not states_limitation)
                )
                if claims_tool_prose or claims_unverified_hr_data:
                    reason = (
                        "STOP: get_employee_schema and list_policy_documents return schema/catalog metadata only—"
                        "NO employee rows or policy contents have been read yet. Do not answer with invented data or schemas. "
                        "Call list_policy_documents if policy PDFs are needed, then call submit_plan once alone natively to request approval. "
                        + _PLAN_SCHEMA_HINT
                    )
        if reason:
            # Discard any streamed preview of the rejected response as well.
            self.runtime.metadata.clear_answer(self.thread_id, saved["run_id"])
            corrections = sum(
                isinstance(m, HumanMessage)
                and str(m.content).startswith(self.correction_prefix)
                for m in state["messages"]
            )
            if corrections >= 2:
                if invalid_proposal:
                    raise InvalidPlan(reason)
                raise WorkflowIncomplete()
            return {
                "messages": [
                    RemoveMessage(id=message.id),
                    HumanMessage(content=self.correction_prefix + reason),
                ],
                "jump_to": "model",
            }


def planning_schema(schema):
    """Expose planning decisions, not verbose storage/provenance metadata."""
    result = {
        key: schema[key]
        for key in (
            "period",
            "metrics",
            "groupings",
            "max_rows",
            "filter_values",
            "location_scope",
        )
    }
    result["profiles"] = schema.get("profiles", {"directory": []})
    result["value_lookup_fields"] = schema["value_lookup_fields"]
    if "employee_reporting" in schema:
        result["employee_reporting"] = schema["employee_reporting"]
    if "dataset" in schema:
        dataset = schema["dataset"]
        result["dataset"] = {
            key: dataset[key] for key in ("company", "fictional", "snapshot_date")
        }
        result["coverage_notes"] = [
            "2025 covers only the original 24 employees; 2026 January-November covers all 120, with zero activity before joining. December 2026 is unavailable.",
            "Directory filters use current department/office assignments, including for old leave rows; current headcount is not historical headcount.",
            "2026 annual aliases earned; 2025 earned/casual mappings are unavailable. Total includes casual where recorded.",
            "Profiles are generated fictional snapshots; actual attendance, payments, claims, balances, carry-in, complaints and incidents are not stored.",
        ]
    result["schema_only_notice"] = (
        "Schema metadata only: contains zero employee rows, salaries, or policy text. Submit a plan first."
    )
    result["request_templates"] = {
        "employee_profile": {"employee_id": "<int>", "profile": "compensation"},
        "salary_aggregate": {
            "department": "<department>",
            "profile": "compensation",
            "operation": "sum",
        },
        "probation_list": {"probation_status": "In probation", "profile": "lifecycle"},
        "leave_report": {
            "start_month": "<YYYY-MM>",
            "end_month": "<YYYY-MM>",
            "metric": "earned",
            "group_by": "month",
            "department": "<department>",
        },
    }
    return result


def create_hr_agent(runtime, thread_id, providers, *, retrieve=None):
    """Rebuildable harness; its separate checkpoint stream survives restarts."""
    # The installed SDK selects profiles using the model's LangSmith identity.
    model = getattr(providers, "planner_chat", None) or providers.gemini_chat
    document_model = getattr(providers, "document_chat", None) or model
    for client in (model, providers.groq_chat, document_model):
        provider = client._get_ls_params()["ls_provider"]
        identifier = getattr(client, "model_name", None) or getattr(
            client, "model", None
        )
        register_harness_profile(
            f"{provider}:{identifier}" if identifier else provider,
            HarnessProfile(
                general_purpose_subagent=GeneralPurposeSubagentProfile(enabled=False),
                excluded_tools=frozenset(
                    {
                        "ls",
                        "read_file",
                        "write_file",
                        "edit_file",
                        "delete",
                        "glob",
                        "grep",
                        "execute",
                    }
                ),
                tool_description_overrides={
                    "task": "Delegate an approved focused task. Include exact approved requests/IDs in description. Available specialists:\n{available_agents}",
                    "write_todos": "Track concise plan steps with pending, in_progress or completed status.",
                },
            ),
        )

    if retrieve is None:

        def retrieve(**kwargs):
            return {
                "status": "unavailable",
                "excerpts": [],
                "message": "PDF retrieval is not configured for this runtime. No policy evidence is available.",
            }

    def evidence(kind, arguments, operation):
        with runtime.lock(thread_id + ":data"):
            state = runtime.metadata.read(thread_id)
            key = json.dumps(
                [state["turn_id"], state["plan_version"], kind, arguments],
                sort_keys=True,
            )
            # Validate approval even when reusing a completed read.
            runtime.agent_tools(thread_id)._plan(
                state["turn_id"],
                state["plan_version"],
                "documents" if kind == "documents" else "sql",
            )
            if key in state["result_references"]:
                return state["result_references"][key]
            result = operation(state)
            state = runtime.metadata.read(thread_id)
            state["result_references"][key] = result
            runtime.save_agent_state(state)
            return result

    @tool
    def submit_plan(plan: PlanProposal) -> dict:
        """Propose exact report and document scope for human approval before delegation."""
        state = runtime.metadata.read(thread_id)
        saved = runtime.agent_tools(thread_id)._plan(
            state["turn_id"], state["plan_version"], state["plan"]["specialists"][0]
        )
        if plan.model_dump(mode="json") != PlanProposal.model_validate(
            {key: saved[key] for key in PlanProposal.model_fields if key in saved}
        ).model_dump(mode="json"):
            raise ApprovalRequired("The proposal differs from the approved plan.")
        return {
            "status": "approved",
            "instruction": "Approval is complete. Delegate to the approved specialists now, then answer from their results. Do not ask for approval again.",
            "plan": saved,
        }

    @tool
    def clarify(question: str) -> dict:
        """Ask the user for a required detail and persistently wait for their answer."""
        return ask_clarification(question)

    @tool
    def schema() -> dict:
        """Inspect valid departments, grades, profiles, salary operations, and leave coverage. Call first for employee/salary/leave queries."""
        return planning_schema(get_employee_schema(db_path=runtime.db_path))

    schema.name = "get_employee_schema"

    @tool
    def describe_values(
        field: CategoricalField, related_field: CategoricalField | None = None
    ) -> dict:
        """Discover categorical string values only (department, office_city, job_title, employment_type, grade, work_model, probation_status)."""
        try:
            return describe_employee_values(
                field, related_field=related_field, db_path=runtime.db_path
            )
        except ReportValidationError as error:
            return {"error": str(error)}

    describe_values.name = "describe_employee_values"

    @tool
    def list_policy_documents() -> dict:
        """List policy metadata and indexing status without reading PDF contents."""
        return {"documents": runtime.documents.catalog() if runtime.documents else []}

    @tool
    def run_leave_report(
        request: Annotated[
            LeaveReportRequest, BeforeValidator(lambda v: decode_json_container(v, dict))
        ],
    ) -> dict:
        """Read a typed leave report within the exact approved SQL scope."""
        arguments = request.model_dump(mode="json")
        return compact_sql_evidence(
            evidence(
                "report",
                arguments,
                lambda state: runtime.agent_tools(thread_id).run_leave_report(
                    state["turn_id"], state["plan_version"], **arguments
                ),
            )
        )

    @tool
    def find_employees(
        request: Annotated[
            EmployeeSearchRequest,
            BeforeValidator(lambda v: decode_json_container(v, dict)),
        ],
    ) -> dict:
        """Read approved profiles, exact/grouped counts, salary rankings and aggregates over all matching employees."""
        arguments = request.model_dump(mode="json")
        return compact_sql_evidence(
            evidence(
                "employees",
                arguments,
                lambda state: runtime.agent_tools(thread_id).find_employees(
                    state["turn_id"], state["plan_version"], **arguments
                ),
            )
        )

    @tool
    def search_policy_documents(
        query: str,
        document_ids: Annotated[
            list[str], BeforeValidator(lambda v: decode_json_container(v, list))
        ],
        top_k: int = 5,
    ) -> dict:
        """Retrieve excerpts and citation metadata from approved policies."""
        return evidence(
            "documents",
            {"query": query, "document_ids": document_ids, "top_k": top_k},
            lambda state: runtime.agent_tools(
                thread_id, retrieve=retrieve
            ).retrieve_documents(
                state["turn_id"], state["plan_version"], document_ids, query, top_k
            ),
        )

    class ValidationFeedback(AgentMiddleware):
        def wrap_tool_call(self, request, handler):
            try:
                return handler(request)
            except (ApprovalRequired, ValidationError, ReportValidationError) as error:
                return ToolMessage(
                    content=str(error),
                    tool_call_id=request.tool_call["id"],
                    status="error",
                )

    return create_deep_agent(
        model=model,
        tools=[
            submit_plan,
            clarify,
            schema,
            describe_values,
            list_policy_documents,
            duckduckgo_search,
            calculator,
        ],
        system_prompt=PARENT_PROMPT,
        backend=StateBackend(),
        middleware=[
            ToolGenerationRetry(),
            TodoListMiddleware(
                system_prompt="",
                tool_description="Track concise plan steps with pending, in_progress or completed status.",
            ),
            DelegationGuard(runtime, thread_id),
            # after_model hooks run in reverse order: repair duplicate plans
            # before HITL can create another interrupt for the approved scope.
            HumanInTheLoopMiddleware(
                interrupt_on={
                    "submit_plan": {"allowed_decisions": ["approve", "reject"]}
                }
            ),
            ExecutionGuard(runtime, thread_id),
            RequestBudget(getattr(providers, "request_token_budget", 7500)),
        ],
        subagents=[
            {
                "name": "sql",
                "description": "Employee directory, compensation, work, lifecycle, conduct and security profiles; headcounts and leave reports.",
                "model": providers.groq_chat,
                "system_prompt": SQL_PROMPT,
                "tools": [run_leave_report, find_employees],
                "middleware": [
                    ToolGenerationRetry(),
                    RequestBudget(getattr(providers, "request_token_budget", 7500)),
                    ValidationFeedback(),
                ],
                "interrupt_on": {},
            },
            {
                "name": "documents",
                "description": "Policy rules, entitlements and evidence with PDF citations.",
                "model": document_model,
                "system_prompt": DOCUMENT_PROMPT,
                "tools": [search_policy_documents],
                "middleware": [
                    ToolGenerationRetry(),
                    RequestBudget(getattr(providers, "request_token_budget", 7500)),
                    ValidationFeedback(),
                ],
                "interrupt_on": {},
            },
        ],
        checkpointer=runtime.checkpointer,
        name="hr-parent",
    )
