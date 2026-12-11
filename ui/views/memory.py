"""What the assistant remembers about the current user, by kind of memory."""

from html import escape

import streamlit as st

import client
from components import MODES, company_name, mode_kind, plain, steps_html, tag

state = st.session_state


@st.dialog("Clear all memory?")
def confirm_clear() -> None:
    st.write(
        f"This permanently deletes every conversation, fact and reasoning record of **{state.user}**. "
        "The reports and holdings are not affected."
    )
    with st.container(horizontal=True, horizontal_alignment="right"):
        if st.button("Keep it"):
            st.rerun()
        if st.button("Clear memory", type="primary", key="confirm_clear"):
            try:
                client.call("DELETE", "users", state.user, "memory")
            except client.ApiError as exc:
                st.error(str(exc))
                return
            state.conversation_id, state.messages, state.selected = None, [], None
            st.rerun()


def forget(memory_id: str) -> None:
    try:
        client.call("DELETE", "users", state.user, "memory", memory_id)
        st.toast("Forgotten.")
    except client.ApiError as exc:
        st.toast(str(exc))


try:
    memory = client.call("GET", "users", state.user, "memory")
except client.ApiError as exc:
    st.error(str(exc), icon=":material/error:")
    st.stop()
counts = memory["counts"]

st.title("What is remembered", anchor=False)
st.html(
    f'<p class="intro">Everything here belongs to the profile <b class="ink-memory">{escape(state.user)}</b> '
    "and is stored in the same Neo4j graph as the reports.</p>"
)

left, right = st.columns([1, 1.25], gap="large")
with left:
    with st.container(key="memory_long"):
        st.subheader("Long-term: you", anchor=False)
        st.caption("Facts and preferences you stated. Used in every conversation.")
        if not memory["long_term"]:
            st.markdown("Nothing yet. Say something like *I cover NVIDIA and prefer short answers*.")
        for item in memory["long_term"]:
            with st.container(
                key=f"memory_item_{item['id']}", horizontal=True, vertical_alignment="center"
            ):
                companies = "".join(tag(company_name(c)) for c in item["companies"] or [])
                st.html(
                    f'<div class="memory-item">{tag(item["kind"].capitalize(), "memory")}{companies}'
                    f"<p>{escape(item['text'])}</p></div>"
                )
                st.button(
                    "Forget", key=f"forget_{item['id']}", type="tertiary", width="content",
                    on_click=forget, args=(item["id"],),
                )
    with st.container(key="memory_short"):
        st.subheader("Short-term: this conversation", anchor=False)
        st.caption("The latest messages, so that follow-up questions make sense.")
        if state.messages:
            lines = "".join(
                f'<li><b>{"You" if m["role"] == "user" else "Answer"}</b> {escape(plain(m["content"], 140))}</li>'
                for m in state.messages[-6:]
            )
            st.html(f'<ul class="recent">{lines}</ul>')
        else:
            st.markdown("No open conversation. Start one, or reopen one from the sidebar.")
        st.caption(f"Saved in total: {counts['conversations']} conversations, {counts['messages']} messages.")

with right, st.container(key="memory_reasoning"):
    st.subheader("Reasoning: how answers were found", anchor=False)
    st.caption("The steps behind each answer. Queries that worked are reused for similar questions.")
    if not memory["traces"]:
        st.markdown("Nothing yet. Every answer adds an entry.")
    else:
        traces = {t["id"]: t for t in memory["traces"]}
        chosen = st.selectbox(
            "Answer", list(traces), format_func=lambda i: traces[i]["question"], label_visibility="collapsed"
        )
        try:
            trace = client.call("GET", "users", state.user, "traces", chosen)
        except client.ApiError as exc:
            st.caption(str(exc))
        else:
            rating = {"good": "rated good", "bad": "rated bad, not reused"}.get(trace["feedback"], "not rated")
            label = MODES.get(trace["route"], (trace["route"], ""))[0]
            st.html(
                f'<p class="meta">{tag(label, mode_kind(trace["route"]))} {trace["duration_ms"] / 1000:.0f} s, '
                f'{"answered" if trace["success"] else "no answer found"}, {rating}</p>'
            )
            st.html(steps_html(trace["steps"], trace))
            if trace.get("cypher"):
                st.code(trace["cypher"], language="cypher", wrap_lines=True)
            if trace["passages"]:
                st.caption(f"Linked to {len(trace['passages'])} passages in the reports.")
        if counts["traces"] > len(traces):
            st.caption(f"Showing the latest {len(traces)} of {counts['traces']}.")

if counts["messages"] or counts["long_term"]:
    if st.button("Clear all memory of this profile", icon=":material/delete:", type="tertiary"):
        confirm_clear()
