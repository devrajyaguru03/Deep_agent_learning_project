"""Public activity labels from real model/tool lifecycle events, never model reasoning."""

from time import perf_counter

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessageChunk, ToolMessage

from app.logging_config import logger

COMPLETED_TOOLS = {
    "duckduckgo_search": "Web search completed",
    "calculator": "Calculation completed",
    "get_employee_schema": "Report metadata checked",
    "describe_employee_values": "Employee metadata checked",
    "list_policy_documents": "Policy list checked",
    "run_leave_report": "Leave report retrieved",
    "find_employees": "Employee details retrieved",
    "search_policy_documents": "Policy search completed",
    "task": "Specialist work completed",
}


def record_answer_chunk(metadata, state, namespace, data):
    """Publish root answer text only, excluding tools, reasoning and specialists."""
    message, context = data
    if (
        namespace
        or context.get("langgraph_node") != "model"
        or not isinstance(message, AIMessageChunk)
        or message.tool_call_chunks
        or not message.text
    ):
        return
    metadata.stream_answer(
        state["thread_id"], state["run_id"], message.id, message.text
    )


def record_update(metadata, state, namespace, updates):
    """Normalize only public tool names and plan-matched todos from graph updates.

    Never persist model content, tool arguments/results, or subagent scratch work.
    """
    for update in updates.values():
        if not isinstance(update, dict):
            continue
        for message in update.get("messages", []):
            if (
                isinstance(message, ToolMessage)
                and message.status == "success"
                and message.name in COMPLETED_TOOLS
            ):
                metadata.update_progress(
                    state["thread_id"], state["run_id"], tool=message.name
                )
        if not namespace and "todos" in update:
            record_todos(metadata, state, update["todos"])


def record_todos(metadata, state, todos):
    steps = (state.get("plan") or {}).get("steps", [])
    metadata.update_progress(
        state["thread_id"],
        state["run_id"],
        todos=[
            {"content": todo["content"], "status": todo["status"]}
            for todo in todos
            if isinstance(todo, dict)
            and todo.get("content") in steps
            and todo.get("status") in {"pending", "in_progress", "completed"}
        ],
    )


STAGES = {
    "duckduckgo_search": "Searching the web…",
    "calculator": "Calculating…",
    "thinking": "Thinking…",
    "planning": "Planning your request…",
    "get_employee_schema": "Checking available report dates and fields…",
    "describe_employee_values": "Checking employee field values…",
    "list_policy_documents": "Checking available policies…",
    "write_todos": "Organizing the work…",
    "submit_plan": "Preparing an approval request…",
    "clarify": "Preparing a clarification question…",
    "task": "Working with a specialist…",
    "run_leave_report": "Reading the approved leave report…",
    "find_employees": "Reading approved employee details…",
    "search_policy_documents": "Searching the approved policies…",
    "response": "Preparing your answer…",
    "policy_retrieval": "Searching the indexed policies…",
}
TERMINAL = {
    "completed": "Done",
    "cancelled": "Cancelled",
    "failed": "The request needs attention",
    "awaiting_approval": "Waiting for your approval",
    "needs_clarification": "Waiting for your reply",
}


class ActivityCallback(BaseCallbackHandler):
    run_inline = True

    def __init__(self, metadata, thread_id, run_id, *, stage="deep_agent"):
        self.metadata = metadata
        self.thread_id = thread_id
        self.run_id = run_id
        self.stage = stage
        self._starts = {}

    def _call_fields(self, kwargs):
        fields = {
            "thread_id": self.thread_id,
            "run_id": self.run_id,
            "workflow_stage": self.stage,
        }
        started = self._starts.pop(kwargs.get("run_id"), None)
        if started is not None:
            fields["duration_ms"] = round((perf_counter() - started) * 1000, 2)
        return fields

    def publish(self, stage):
        self.metadata.save_activity(self.thread_id, self.run_id, stage)

    def on_chat_model_start(self, serialized, messages, **kwargs):
        self._starts[kwargs.get("run_id")] = perf_counter()
        logger.info(
            "llm_call_started",
            extra={
                "thread_id": self.thread_id,
                "run_id": self.run_id,
                "workflow_stage": self.stage,
            },
        )
        state = self.metadata.read(self.thread_id)
        self.publish(
            "response"
            if state.get("approval_decision") == "approve"
            or state.get("execution_mode") == "document_rag"
            else "planning"
        )

    def on_llm_end(self, response, **kwargs):
        fields = self._call_fields(kwargs)
        generations = getattr(response, "generations", None)
        if isinstance(generations, list) and generations and generations[0]:
            usage = getattr(generations[0][0].message, "usage_metadata", None)
            if isinstance(usage, dict):
                for name in ("input_tokens", "output_tokens", "total_tokens"):
                    if type(usage.get(name)) is int:
                        fields[name] = usage[name]
        logger.info("llm_call_completed", extra=fields)

    def on_llm_error(self, error, **kwargs):
        from app.provider_runtime import provider_diagnostics, provider_error

        logger.warning(
            "llm_call_failed",
            extra={
                **self._call_fields(kwargs),
                "error_code": provider_error("model", error)["code"],
                **provider_diagnostics(error),
            },
        )

    def on_tool_start(self, serialized, input_str, **kwargs):
        name = (serialized or {}).get("name")
        self.publish(name if name in STAGES else "thinking")

    def on_tool_end(self, output, **kwargs):
        self.publish("thinking")
