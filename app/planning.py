"""Shared validation for model proposals before approval or execution."""

import json
import re

from pydantic import ValidationError, model_validator

from app.schemas import Contract, PlanProposal, decode_json_container


class PlanSubmission(Contract):
    plan: PlanProposal

    @model_validator(mode="before")
    @classmethod
    def coerce_json_plan(cls, data):
        data = decode_json_container(data, dict)
        if not isinstance(data, dict) or "plan" not in data:
            return data
        decoded = decode_json_container(data["plan"], dict)
        if decoded is not data["plan"]:
            return {**data, "plan": decoded}
        return data


class InvalidPlan(ValueError):
    """A model proposal failed the executable contract."""


_AGENT_TOOL_NAMES = (
    r"submit_plan|clarify|task|get_employee_schema|describe_employee_values|"
    r"list_policy_documents|run_leave_report|find_employees|search_policy_documents|"
    r"duckduckgo_search|calculator|write_todos"
)


def is_text_tool_call(text: str) -> bool:
    """Detect serialized workflow calls; never interpret text as authorization.

    Check structure markers rather than parsing JSON, since malformed model
    output (including quoted arrays) still needs regeneration as a native call.
    Ordinary explanations mentioning a tool name remain valid prose.
    """
    return bool(
        re.search(
            rf'["\']name["\']\s*:\s*["\'](?:{_AGENT_TOOL_NAMES})["\']',
            text,
        )
        or re.search(
            rf"<(?:function[=:]|tool_call>)\s*(?:{_AGENT_TOOL_NAMES})?",
            text,
        )
        or re.search(
            rf'<function\s+name=["\'](?:{_AGENT_TOOL_NAMES})["\']',
            text,
        )
    )


def validate_plan_actions(actions):
    """Validate the same envelope at the model and persisted-interrupt boundaries."""
    if (
        not isinstance(actions, list)
        or len(actions) != 1
        or not isinstance(actions[0], dict)
        or actions[0].get("name") != "submit_plan"
    ):
        raise InvalidPlan("Call submit_plan exactly once, alone.")
    try:
        return PlanSubmission.model_validate(actions[0].get("args")).plan
    except ValidationError as error:
        issues = [
            {"path": list(item["loc"]), "type": item["type"], "message": item["msg"]}
            for item in error.errors(include_input=False, include_context=False)[:12]
        ]
        raise InvalidPlan(json.dumps(issues)) from error
