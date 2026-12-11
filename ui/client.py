"""HTTP client for the FastAPI backend. The frontend never touches Neo4j or Gemini."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from typing import Any
from urllib.parse import quote

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")


class ApiError(Exception):
    """A message that can be shown to the user as it is."""


@st.cache_resource
def _http() -> httpx.Client:
    # Gemini calls are paced and retried, so one step can take minutes.
    return httpx.Client(base_url=API_URL, timeout=httpx.Timeout(600, connect=5), trust_env=False)


def _detail(response: httpx.Response) -> str:
    try:
        detail = response.json().get("detail")
    except (ValueError, AttributeError):
        detail = None
    return detail if isinstance(detail, str) else f"The API returned an error ({response.status_code})."


def _unreachable() -> ApiError:
    return ApiError(f"Can't reach the API at {API_URL}. Start both servers with: python main.py serve")


def call(method: str, *path: str, body: dict[str, Any] | None = None) -> Any:
    url = "/api/" + "/".join(quote(part, safe="") for part in path)
    try:
        response = _http().request(method, url, json=body)
    except httpx.TransportError as exc:
        raise _unreachable() from exc
    if response.is_error:
        raise ApiError(_detail(response))
    return response.json()


def ask(body: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """Yield the `step` events, then the `answer` event."""
    try:
        with _http().stream("POST", "/api/ask/stream", json=body) as response:
            if response.is_error:
                response.read()
                raise ApiError(_detail(response))
            for line in response.iter_lines():
                event = json.loads(line)
                if event["event"] == "error":
                    raise ApiError(event["detail"])
                yield event
    except httpx.TransportError as exc:
        raise _unreachable() from exc


@st.cache_data(ttl=300, show_spinner=False)
def graph_summary() -> dict[str, Any]:
    return call("GET", "graph", "summary")


@st.cache_data(ttl=300, show_spinner=False)
def company(name: str) -> dict[str, Any]:
    return call("GET", "graph", "companies", name)


@st.cache_data(ttl=300, show_spinner=False)
def shared_risks() -> list[dict[str, Any]]:
    return call("GET", "graph", "shared-risks")


@st.cache_data(ttl=60, show_spinner=False)
def health() -> dict[str, Any]:
    return call("GET", "health")
