"""Ask questions, and see next to the answer how it was produced."""

from html import escape
from typing import Any

import pandas as pd
import streamlit as st

import client
from components import MODES, markdown, mode_kind, name_filings, steps_html, tag

state = st.session_state

STARTERS = [
    ("holdings", "From the CSV files", "Which asset managers hold the most NVIDIA stock?"),
    ("filings", "From the 10-K PDFs", "Why is PG&E exposed to wildfire liabilities?"),
    ("both", "Needs both sources", "Which risk factors are shared by the companies Berkshire Hathaway owns?"),
    ("memory", "Teaches the memory", "I'm a risk analyst covering NVIDIA and PayPal. I prefer short bullet points."),
]


# ------------------------------------------------------------------- evidence
def load_evidence(message: dict[str, Any]) -> dict[str, Any] | None:
    """Evidence of an answer; for reopened conversations it comes from reasoning memory."""
    if "evidence" not in message and message.get("trace_id"):
        stored = client.call("GET", "users", state.user, "traces", message["trace_id"])
        message["evidence"] = {**stored, "mode": stored["route"], "stored": True}
    return message.get("evidence")


def show_rows(rows: list[dict[str, Any]]) -> None:
    frame = pd.DataFrame(rows)
    config = {}
    has_numbers = any(pd.api.types.is_numeric_dtype(frame[c]) for c in frame.columns)
    for column in frame.columns:
        label = str(column).replace("_", " ").capitalize().replace("usd", "USD")
        if pd.api.types.is_numeric_dtype(frame[column]):
            # Compact (78.2B) fits the narrow panel; years must stay as they are.
            number_format = "%d" if "year" in str(column).lower() else "compact"
            config[column] = st.column_config.NumberColumn(label, format=number_format, width="small")
        else:
            config[column] = st.column_config.Column(label, width=150 if has_numbers else None)
    st.dataframe(frame, hide_index=True, column_config=config, height=min(38 + 35 * len(frame), 320))


def show_evidence(message: dict[str, Any]) -> None:
    st.subheader("How it got there", anchor=False)
    try:
        evidence = load_evidence(message)
    except client.ApiError as exc:
        st.caption(str(exc))
        return
    if not evidence:
        st.caption("Nothing was recorded for this answer.")
        return

    label, meaning = MODES.get(evidence["mode"], (evidence["mode"], ""))
    st.html(f'<p class="lede">{tag(label, mode_kind(evidence["mode"]))} {escape(meaning)}</p>')
    st.html(steps_html(evidence["steps"], evidence))
    for note in evidence.get("notes") or []:
        if not note.startswith("Reasoning memory"):  # already one of the steps
            st.caption(note.replace("$", r"\$"))

    if evidence.get("cypher"):
        st.markdown("**Generated Cypher**")
        st.code(evidence["cypher"], language="cypher", wrap_lines=True)
    if evidence.get("rows"):
        st.markdown(f"**Rows returned** ({len(evidence['rows'])})")
        show_rows(evidence["rows"])
    elif evidence.get("cypher") and evidence.get("stored"):
        st.caption("Result rows aren't kept in memory. Ask again to see them.")

    passages = evidence.get("passages") or []
    if passages:
        st.markdown(f"**Passages used** ({len(passages)})")
        for passage in passages:
            score = passage.get("score")
            title = name_filings(passage.get("source") or "Passage")
            with st.expander(title + (f", similarity {score:.2f}" if score is not None else "")):
                st.html(f'<p class="passage">{escape(passage["text"] or "")}</p>')
                if passage.get("source"):
                    st.caption(passage["source"])


# --------------------------------------------------------------- conversation
def save_feedback(index: int) -> None:
    message = state.messages[index]
    value = {1: "good", 0: "bad"}.get(state[f"feedback_{message['trace_id']}"])
    try:
        client.call(
            "PUT", "users", state.user, "traces", message["trace_id"], "feedback", body={"feedback": value}
        )
    except client.ApiError as exc:
        st.toast(str(exc))
        return
    message["feedback"] = value
    st.toast({"good": "Thanks, noted.", "bad": "Noted. A query from this answer won't be reused."}.get(
        value, "Rating removed."))


def show_learned(evidence: dict[str, Any]) -> None:
    lines = [("Remembered", m["text"]) for m in evidence.get("remembered") or []]
    lines += [("Forgotten", m["text"]) for m in evidence.get("forgotten") or []]
    if lines:
        items = "".join(f'<li class="learned">{tag(what, "memory")} {escape(text)}</li>' for what, text in lines)
        st.html(f'<ul class="learned-list">{items}</ul>')


def show_message(index: int, message: dict[str, Any], selected: bool) -> None:
    if message["role"] == "user":
        with st.container(key=f"question_{index}"):
            st.html(f"<p>{escape(message['content'])}</p>")
        return

    with st.container(key=f"answer_{'selected_' if selected else ''}{index}"):
        markdown(message["content"])
        show_learned(message.get("evidence") or {})
        with st.container(key=f"meta_{index}", horizontal=True, vertical_alignment="center", gap="small"):
            mode = message.get("mode")
            label = MODES.get(mode, (mode or "Answer", ""))[0]
            seconds = (message.get("duration_ms") or 0) / 1000
            st.html(f'<p class="meta">{tag(label, mode_kind(mode))} {seconds:.0f} s</p>', width="content")
            if message.get("trace_id"):
                key = f"feedback_{message['trace_id']}"
                if key not in state and message.get("feedback"):
                    state[key] = {"good": 1, "bad": 0}[message["feedback"]]
                st.feedback("thumbs", key=key, on_change=save_feedback, args=(index,))
            if not selected and st.button(
                "Show how", key=f"select_{index}", type="tertiary", icon=":material/route:"
            ):
                state.selected = index
                st.rerun()


def answer(question: str) -> None:
    state.messages.append({"role": "user", "content": question})
    show_message(len(state.messages) - 1, state.messages[-1], False)
    progress = st.empty()
    steps: list[dict[str, Any]] = []
    evidence: dict[str, Any] = {}
    progress.html(steps_html(steps, evidence, "Reading the question and recalling what matters"))
    body = {
        "question": question,
        "user": state.user,
        "conversation_id": state.conversation_id,
        "mode": state.get("mode") or "auto",
        "use_memory": state.get("use_memory", True),
    }
    try:
        for event in client.ask(body):
            if event["event"] == "step":
                step = event["step"]
                steps.append(step)
                if step["action"] == "understand":
                    text = step["observation"].split(" | route: ")[0]
                    evidence["standalone_question"] = text.removeprefix("Question: ")
                progress.html(steps_html(steps, evidence, "Searching and writing the answer"))
                continue
            result = event["answer"]
            state.conversation_id = result["conversation_id"]
            state.messages.append({
                "role": "assistant", "content": result["answer"], "trace_id": result["trace_id"],
                "mode": result["mode"], "duration_ms": result["duration_ms"], "evidence": result,
            })
            state.selected = len(state.messages) - 1
    except client.ApiError as exc:
        state.messages.pop()  # the question, so that it can be asked again
        state.failed = {"question": question, "reason": str(exc)}
    st.rerun()


def ask_again() -> None:
    state.pending = state.pop("failed")["question"]


def ask_starter(text: str) -> None:
    state.pending = text


# ----------------------------------------------------------------------- page
with st.sidebar, st.popover("Answer settings", icon=":material/tune:", width="stretch"):
    st.selectbox(
        "Search method", ["auto", "text2cypher", "graph", "hybrid", "vector"], key="mode",
        format_func=lambda m: "Automatic" if m == "auto" else MODES[m][0],
        help="Automatic lets Gemini choose. Pick one to compare methods.",
    )
    st.toggle(
        "Use memory", value=True, key="use_memory",
        help="When off, nothing is read from or saved to memory, and follow-up questions won't work.",
    )

typed = st.chat_input("Ask about filings, risks, or who owns what", max_chars=2000)
question = (state.pop("pending", None) or typed or "").strip()
if question:
    state.pop("failed", None)
answers = [i for i, m in enumerate(state.messages) if m["role"] == "assistant"]

if not state.messages and not question:
    with st.container(key="welcome"):
        st.title("Ask what companies disclose, and who owns them", anchor=False)
        try:
            counts = client.graph_summary()["counts"]
            st.html(
                f'<p class="intro">One graph joins <b class="ink-filings">{counts["documents"]} annual reports</b> '
                f'with <b class="ink-holdings">{counts["holdings"]} institutional holdings</b>. '
                '<b class="ink-memory">Memory</b> keeps track of you and of how each answer was found.</p>'
            )
        except client.ApiError as exc:
            st.caption(str(exc))
        for pair in (STARTERS[:2], STARTERS[2:]):
            for column, (kind, note, text) in zip(st.columns(2, gap="medium"), pair):
                with column.container(key=f"starter_{kind}"):
                    st.html(f'<p class="starter-note">{note}</p>')
                    st.button(text, key=f"ask_{kind}", width="stretch", on_click=ask_starter, args=(text,))
else:
    selected = state.selected if state.selected in answers else (answers[-1] if answers else None)
    left, right = st.columns([1.35, 1], gap="large")
    with right:
        if question:
            with st.container(key="evidence_waiting"):
                st.subheader("How it got there", anchor=False)
                st.caption("The steps, query and passages appear here with the answer.")
        elif selected is not None:
            with st.container(key="evidence"):
                show_evidence(state.messages[selected])
    with left, st.container(key="thread"):
        for i, message in enumerate(state.messages):
            show_message(i, message, i == selected and not question)
        if question:
            answer(question)

if failed := state.get("failed"):
    with st.container(key="failed"):
        st.error(failed["reason"], icon=":material/error:")
        st.caption(f"Your question: {failed['question']}".replace("$", r"\$"))
        st.button("Ask again", icon=":material/refresh:", on_click=ask_again)
