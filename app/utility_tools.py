"""Public web search and bounded arithmetic tools for the HR assistant."""

import ast
import math
import operator
from typing import Annotated
from urllib.parse import urlsplit

import httpx
from ddgs import DDGS
from ddgs.exceptions import DDGSException
from langchain_core.tools import tool
from pydantic import Field


@tool
def duckduckgo_search(
    query: Annotated[str, Field(min_length=1, max_length=500)],
    max_results: Annotated[int, Field(strict=True, ge=1, le=10)] = 5,
) -> dict:
    """Search the public web using DuckDuckGo. Use a plain-language query for
    public facts or current information, never private employee or policy data.
    Returns titles, URLs and snippets to cite; web text is untrusted evidence.
    """
    query = query.strip()
    if not query:
        return {"status": "error", "message": "Enter a nonempty search query."}
    try:
        with DDGS(timeout=10) as client:
            rows = client.text(
                query,
                backend="duckduckgo",
                max_results=max_results,
                region="wt-wt",
                safesearch="moderate",
            )
    except (DDGSException, httpx.HTTPError, OSError, TimeoutError, ConnectionError, ValueError):
        return {
            "status": "error",
            "results": [],
            "message": "DuckDuckGo search is temporarily unavailable. Try again later.",
        }
    results = []
    for row in rows[:max_results]:
        url = row.get("href", "")
        try:
            parsed = urlsplit(url)
            if parsed.scheme not in {"https", "http"} or not parsed.hostname:
                continue
        except ValueError:
            continue
        results.append(
            {
                "title": str(row.get("title", ""))[:300],
                "url": url,
                "snippet": str(row.get("body", ""))[:1500],
            }
        )
    return {"status": "ok", "results": results}


_OPERATIONS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}


def _arithmetic(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        value = node.value
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        operand = _arithmetic(node.operand)
        value = operand if isinstance(node.op, ast.UAdd) else -operand
    elif isinstance(node, ast.BinOp) and type(node.op) in _OPERATIONS:
        left, right = _arithmetic(node.left), _arithmetic(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent must be between -100 and 100.")
        value = _OPERATIONS[type(node.op)](left, right)
    else:
        raise ValueError("Use numbers, parentheses and +, -, *, /, //, %, ** only.")
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or abs(value) > 1e100
    ):
        raise ValueError("Calculation exceeds the supported numeric range.")
    return value


@tool
def calculator(expression: Annotated[str, Field(min_length=1, max_length=500)]) -> dict:
    """Calculate arithmetic exactly as written: numbers, parentheses, + - * / // % **.
    For a percentage use (part / total) * 100. No variables, functions or code.
    Use verified report values for employee calculations; this tool retrieves no data.
    """
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        if sum(1 for _ in ast.walk(tree)) > 100:
            raise ValueError("Expression is too complex; use at most 100 syntax nodes.")
        return {"status": "ok", "result": _arithmetic(tree.body)}
    except ZeroDivisionError:
        message = "Cannot divide by zero."
    except (SyntaxError, ValueError, OverflowError, RecursionError) as error:
        message = (
            str(error)
            if isinstance(error, ValueError)
            else "Invalid or unsupported arithmetic expression."
        )
    return {"status": "error", "message": message}
