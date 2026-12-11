"""Streamlit frontend. Start it with the backend:  python main.py serve"""

from pathlib import Path

import streamlit as st

import client

HERE = Path(__file__).parent

st.set_page_config(page_title="10-K Graph", page_icon=":material/hub:", layout="wide")
st.html(HERE / "assets" / "theme.css")
# The dark version is for the light page header, shown while the sidebar is closed.
st.logo(str(HERE / "assets" / "logo.svg"), size="large", icon_image=str(HERE / "assets" / "logo-dark.svg"))

try:
    status = client.health()
except client.ApiError as exc:
    st.title("The backend isn't responding")
    st.error(str(exc), icon=":material/cloud_off:")
    if st.button("Try again", type="primary"):
        st.rerun()
    st.stop()

state = st.session_state
state.setdefault("user", status["default_user"])
state.setdefault("conversation_id", None)
state.setdefault("messages", [])
state.setdefault("selected", None)

ask_page = st.Page("views/ask.py", title="Ask", icon=":material/forum:", default=True)
pages = [
    ask_page,
    st.Page("views/companies.py", title="Companies", icon=":material/account_tree:"),
    st.Page("views/memory.py", title="Memory", icon=":material/neurology:"),
]
page = st.navigation(pages)


def start_new() -> None:
    state.conversation_id, state.messages, state.selected = None, [], None


def switch_user() -> None:
    state.user = state.user_input.strip()[:64] or status["default_user"]
    state.user_input = state.user
    start_new()


def open_conversation(conversation_id: str) -> None:
    try:
        state.messages = client.call("GET", "users", state.user, "conversations", conversation_id)
    except client.ApiError as exc:
        state.sidebar_error = str(exc)
        return
    state.conversation_id, state.selected = conversation_id, None


with st.sidebar:
    if st.button("New conversation", icon=":material/add:", width="stretch", key="new_conversation"):
        start_new()
        st.switch_page(ask_page)

    st.html('<p class="side-label">Earlier conversations</p>')
    try:
        earlier = client.call("GET", "users", state.user, "conversations")
    except client.ApiError as exc:
        earlier = []
        st.caption(str(exc))
    if message := state.pop("sidebar_error", None):
        st.caption(message)
    if not earlier:
        st.caption("None yet. Ask something and it is saved here.")
    with st.container(key="conversations", gap=None):
        for item in earlier[:8]:
            current = item["id"] == state.conversation_id
            if st.button(
                (item["title"] or "Untitled").replace("\n", " "),
                key=f"conversation_{'current_' if current else ''}{item['id']}",
                type="tertiary", width="stretch",
            ):
                open_conversation(item["id"])
                st.switch_page(ask_page)

    with st.container(key="profile"):
        state.setdefault("user_input", state.user)
        st.text_input(
            "Memory profile", key="user_input", max_chars=64, on_change=switch_user,
            help="Each name has its own separate memory. This is not a login.",
        )
        st.caption(f"Model: {status['model']}")

page.run()
