"""Run with: uv run streamlit run app/streamlit_app.py."""

import sys
from pathlib import Path
from uuid import uuid4

import streamlit as st

# Streamlit executes this file directly, including when launched outside the root.
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.conversation import approval_message
from app.settings import FrontendSettings
from app.ui_client import (
    APIClient,
    APIError,
    activity_label,
    approval_reply,
    chat_disabled,
    decision_body,
)


def mutate(api, method, path, *, _echo=True, **kwargs):
    """Remember uncertain requests for an explicit retry with identical arguments."""
    st.session_state.pending_request = (
        method,
        path,
        {**kwargs, "_echo": _echo},
    )
    body = kwargs.get("json", {})
    if _echo:
        text = body.get("question") or (
            "Approved" if body.get("decision") == "approve" else body.get("feedback")
        )
        if text:
            with st.chat_message("user"):
                st.markdown(text)
    reply = st.empty()

    def show_answer(text):
        with reply.container(), st.chat_message("assistant"):
            st.markdown(text + " ▌" if text else "")

    try:
        label = "Thinking…"
        with st.status(label, expanded=False) as loader:
            result = api.request_with_progress(
                method,
                path,
                lambda message: loader.update(label=message),
                on_text=show_answer,
                **kwargs,
            )
            loader.update(label="Done", state="complete")
    except APIError as error:
        st.session_state.request_error = str(error)
        if not error.retryable:
            st.session_state.pop("pending_request", None)
        st.rerun()
    st.session_state.pop("pending_request", None)
    st.session_state.pop("request_error", None)
    if path == "/threads" and method == "POST":
        st.session_state.thread_id = result["thread_id"]
    st.rerun()


@st.fragment(run_every=1)
def render_live_activity(api, thread_id):
    try:
        activity = api.request("GET", f"/threads/{thread_id}/activity")
    except APIError:
        st.caption("Reconnecting to activity updates…")
        return
    if not activity["active"]:
        st.rerun()
    with st.status(activity_label(activity), expanded=False, state="running"):
        for todo in activity.get("todos", []):
            st.write(f"{todo['status'].replace('_', ' ')}: {todo['content']}")
    if activity.get("answer_text"):
        with st.chat_message("assistant"):
            st.markdown(activity["answer_text"] + " ▌")


def render_chat(api, state, documents, blocked):
    for index, message in enumerate(state["messages"]):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                citations = state.get("message_sources", {}).get(str(index), [])
                for citation in citations:
                    url = api.source_url(citation["url"])
                    if url:
                        st.link_button(citation["label"], url)
    if state.get("answer") and not any(
        m["role"] == "assistant" and m["content"] == state["answer"]
        for m in state["messages"]
    ):
        st.markdown(state["answer"])
    if state.get("sql_results"):
        with st.expander("View report details", expanded=False):
            for report in state["sql_results"]:
                if report["rows"]:
                    st.dataframe(report["rows"], hide_index=True)
                else:
                    st.info("No employees matched your request.")
                if report["truncated"]:
                    st.caption("Only part of the matching records is shown.")
    if state.get("error"):
        with st.chat_message("assistant"):
            st.error(state["error"]["message"])
            if state["error"].get("retryable") and st.button(
                "Retry turn", disabled=blocked
            ):
                mutate(
                    api,
                    "POST",
                    f"/threads/{state['thread_id']}/retry",
                    json={"client_request_id": str(uuid4())},
                )
    pending = state.get("pending_interrupt")
    controls = None
    if pending:
        controls = st.empty()
        with controls.container(), st.chat_message("assistant"):
            st.markdown(
                approval_message(state)
                if pending["type"] == "approval"
                else "**A quick question before I continue**"
            )
            action = render_plan(api, state, documents, blocked)
        if action:
            controls.empty()
            with st.chat_message("assistant"):
                st.markdown(
                    approval_message(state)
                    if pending["type"] == "approval"
                    else pending["payload"].get(
                        "question", "A quick question before I continue"
                    )
                )
            mutate(api, "POST", f"/threads/{state['thread_id']}/resume", json=action)
    render_composer(api, state, blocked, controls=controls)


def render_composer(api, state, blocked, *, controls=None):
    pending = state.get("pending_interrupt") if state else None
    clarifying = bool(pending and pending["type"] == "clarification")
    approving = bool(pending and pending["type"] == "approval")
    prompt = st.chat_input(
        "Reply to the clarification…"
        if clarifying
        else "Say yes to continue, or tell me what to change…"
        if approving
        else "Ask about company policies or employee reports…",
        disabled=blocked
        or bool(state and chat_disabled(state) and not (clarifying or approving)),
        key="chat_composer",
    )
    if not prompt:
        return
    text = prompt.strip()
    followup = None
    if text:
        if approving:
            decision = approval_reply(text)
            if decision is None:
                st.info(
                    "You can say ‘yes, go ahead’, tell me what to change, or use the buttons above."
                )
                return
        with st.chat_message("user"):
            st.markdown(text)
        if state is None:
            # Creating a conversation is part of this explicit chat submission.
            try:
                state = api.request("POST", "/threads")
            except APIError as error:
                st.session_state.request_error = str(error)
                st.rerun()
            st.session_state.thread_id = state["thread_id"]
        if approving:
            if controls is not None:
                controls.empty()
                with controls.container(), st.chat_message("assistant"):
                    st.markdown(approval_message(state))
            followup = (
                f"/threads/{state['thread_id']}/resume",
                decision_body(
                    state, decision, text if decision == "request_changes" else ""
                ),
            )
        elif clarifying:
            followup = (
                f"/threads/{state['thread_id']}/resume",
                decision_body(state, "clarify", text),
            )
        else:
            followup = (
                f"/threads/{state['thread_id']}/messages",
                {"client_request_id": str(uuid4()), "question": text},
            )
    if followup:
        mutate(api, "POST", followup[0], json=followup[1], _echo=False)


def render_plan(api, state, documents, blocked):
    pending = state.get("pending_interrupt")
    if not pending:
        return
    scope = f"{state['thread_id']}:{pending['id']}:{state['plan_version']}"
    if pending["type"] == "clarification":
        payload = pending["payload"]
        st.write(payload.get("question", "Provide the missing details."))
        with st.form("clarification:" + scope):
            options = payload.get("options", [])
            choice = (
                st.selectbox("Suggested answer", ["Enter my own answer", *options])
                if options
                else None
            )
            answer = st.text_input("Clarification answer")
            send = st.form_submit_button("Send answer", disabled=blocked)
        if send:
            feedback = answer.strip() or (
                choice if choice != "Enter my own answer" else ""
            )
            if not feedback:
                st.error("Enter an answer or choose an option.")
            else:
                return decision_body(state, "clarify", feedback)
        if st.button("Cancel turn", key="clarify_cancel:" + scope, disabled=blocked):
            return decision_body(state, "cancel")
    else:
        with st.form("approval:" + scope):
            with st.expander("Request a change"):
                feedback = st.text_area("Feedback for changes")
            approve = st.form_submit_button("Approve", disabled=blocked)
            revise = st.form_submit_button("Request changes", disabled=blocked)
            cancel = st.form_submit_button("Cancel", disabled=blocked)
        if revise and not feedback.strip():
            st.error("Feedback is required to request changes.")
        elif approve or revise or cancel:
            decision = (
                "approve" if approve else "request_changes" if revise else "cancel"
            )
            return decision_body(state, decision, feedback)


def render_documents(api, documents, blocked):
    if not documents:
        st.caption(
            "No policies uploaded yet. An administrator can add company policies."
        )
    for document in documents:
        document_id = document["document_id"]
        with st.container(border=True):
            st.text(document["filename"])
            st.caption(document["status"].replace("_", " "))
            active = document.get("active") or {}
            st.write(
                f"Pages: {document.get('page_count') or active.get('page_count') or 'Unknown'}"
            )
            if document.get("warning"):
                st.warning(document["warning"])
            if document.get("ocr_pages"):
                st.warning(
                    "OCR needed on pages: " + ", ".join(map(str, document["ocr_pages"]))
                )
            if document.get("error"):
                st.error(document["error"])
            if active:
                st.link_button(
                    "Open PDF", api.source_url(f"/documents/{document_id}/file")
                )


def select_thread(thread_id):
    st.session_state.thread_id = thread_id
    st.session_state.pop("request_error", None)
    st.session_state.pop("pending_request", None)


def render_history(threads, blocked):
    st.subheader("Conversation history")
    ids = [thread["thread_id"] for thread in threads]
    if not ids:
        st.session_state.pop("thread_id", None)
        st.caption("No conversations yet. Start a new conversation.")
        return None
    if st.session_state.get("thread_id") not in ids:
        st.session_state.pop("thread_id", None)
    for thread in threads:
        thread_id = thread["thread_id"]
        title = next(
            (m["content"][:60] for m in thread["messages"] if m["role"] == "user"),
            "New conversation",
        )
        st.button(
            title,
            key="thread:" + thread_id,
            icon=":material/chat_bubble_outline:",
            type="primary"
            if thread_id == st.session_state.get("thread_id")
            else "tertiary",
            width="stretch",
            disabled=blocked,
            on_click=select_thread,
            args=(thread_id,),
        )
        st.caption("Thread ID: " + thread_id)
    return st.session_state.get("thread_id")


def main():
    st.set_page_config(page_title="HR assistant", page_icon="💬", layout="wide")
    st.title("HR assistant")
    st.markdown(
        """<style>
        [data-testid="stChatInput"] {border-radius: 24px; padding: 12px;
            background: #171c23; border: 1px solid #30363d; color: #e5e7eb;}
        [data-testid="stChatInputTextArea"] {min-height: 80px; color: #e5e7eb;}
        [data-testid="stChatInputSubmitButton"] {border-radius: 50%; background: #2458a6; color: white;}
        </style>""",
        unsafe_allow_html=True,
    )
    api = APIClient(str(FrontendSettings().api_base_url).rstrip("/"))
    st.sidebar.caption("FastAPI: " + api.base_url)
    st.sidebar.link_button("Backend logs", api.base_url + "/logs")
    if st.session_state.get("request_error"):
        st.error(st.session_state.request_error)
    pending_request = st.session_state.get("pending_request")
    if pending_request:
        st.warning(
            "The last request has an uncertain outcome. Refresh to inspect backend state, or retry the same request."
        )
        if st.button("Retry last request"):
            method, path, kwargs = pending_request
            mutate(api, method, path, **kwargs)
        if st.button("Dismiss request retry"):
            st.session_state.pop("pending_request", None)
            st.session_state.pop("request_error", None)
            st.rerun()
    blocked = bool(pending_request)
    try:
        threads = api.request("GET", "/threads")["threads"]
        documents = api.request("GET", "/documents")["documents"]
        with st.sidebar:
            st.subheader("Policy documents")
            render_documents(api, documents, blocked)
            st.divider()
            if st.button("New conversation", icon=":material/add:", disabled=blocked):
                mutate(api, "POST", "/threads")
            thread_id = render_history(threads, blocked)
        state = api.request("GET", f"/threads/{thread_id}") if thread_id else None
        if state:
            st.caption("Status: " + state["status"].replace("_", " "))
            if state["status"] in {"planning", "running"} and state.get("turn_id"):
                render_live_activity(api, state["thread_id"])
            render_chat(api, state, documents, blocked)
        else:
            st.caption(
                "Ask about company policies or employee reports. "
                "Policy answers include links to their sources."
            )
            render_composer(api, None, blocked)
    except APIError as error:
        st.error(str(error))
        if error.retryable:
            st.button("Retry loading backend state")


if __name__ == "__main__":
    main()
