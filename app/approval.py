"""Interrupt tools and server-owned authorization boundaries."""

from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.types import interrupt

from app.schemas import Plan
from app.sql_tools import EmployeeSearchRequest, LeaveReportRequest


class ApprovalRequired(PermissionError):
    pass


def ask_clarification(question: str) -> dict:
    """Pause the graph for a clarification, with no data access."""
    answer = interrupt({"type": "clarification", "question": question})
    return {"answer": answer["answer"]}


def submit_plan(plan: Plan) -> dict:
    """Return the validated proposal after approval middleware has resumed."""
    return plan.model_dump(mode="json")


approval_middleware = HumanInTheLoopMiddleware(
    interrupt_on={"submit_plan": {"allowed_decisions": ["approve", "reject"]}}
)


class ApprovedTools:
    """Only these guarded entry points are exposed to future specialists.

    The state reader is supplied by the server, never by model arguments. Hold
    the thread lock through authorization and the data operation.
    """

    def __init__(
        self, read_state, lock, *, db_path, retrieve=None, document_available=None
    ):
        self.read_state = read_state
        self.lock = lock
        self.db_path = db_path
        self.retrieve = retrieve
        self.document_available = document_available

    def _plan(self, turn_id, version, specialist):
        state = self.read_state()
        plan = state.get("plan")
        if not (
            state["status"] == "running"
            and state["turn_id"] == turn_id
            and plan
            and plan["version"] == version
            and state.get("approval_decision") == "approve"
            and specialist in plan["specialists"]
        ):
            raise ApprovalRequired(
                "An active approval for this turn and plan is required."
            )
        if (
            specialist == "documents"
            and self.document_available
            and not self.document_available(plan["document_ids"])
        ):
            raise ApprovalRequired(
                "An approved document was removed or is unavailable. A new plan is required."
            )
        return plan

    def delegate(self, turn_id, version, specialist, operation):
        with self.lock:
            self._plan(turn_id, version, specialist)
            return operation()

    def run_leave_report(self, turn_id, version, **arguments):
        from app.sql_tools import run_leave_report

        request = LeaveReportRequest.model_validate(arguments).model_dump(mode="json")
        with self.lock:
            plan = self._plan(turn_id, version, "sql")
            if request not in plan["leave_reports"]:
                raise ApprovalRequired(
                    "Report arguments are outside the approved scope."
                )
            return run_leave_report(**request, db_path=self.db_path)

    def find_employees(self, turn_id, version, **arguments):
        from app.sql_tools import find_employees

        request = EmployeeSearchRequest.model_validate(arguments).model_dump(
            mode="json"
        )
        with self.lock:
            plan = self._plan(turn_id, version, "sql")
            approved = [
                EmployeeSearchRequest.model_validate(item).model_dump(mode="json")
                for item in plan["employee_searches"]
            ]
            if request not in approved:
                raise ApprovalRequired(
                    "Search arguments are outside the approved scope."
                )
            return find_employees(**request, db_path=self.db_path)

    def retrieve_documents(self, turn_id, version, document_ids, query, top_k=5):
        with self.lock:
            plan = self._plan(turn_id, version, "documents")
            if not document_ids or not set(document_ids) <= set(plan["document_ids"]):
                raise ApprovalRequired("Documents are outside the approved scope.")
            if self.retrieve is None:
                raise RuntimeError("Document retrieval is not configured yet.")
            if self.document_available:
                return self.retrieve(
                    document_ids=document_ids,
                    query=query,
                    approved_document_ids=plan["document_ids"],
                    top_k=top_k,
                )
            return self.retrieve(document_ids=document_ids, query=query)
