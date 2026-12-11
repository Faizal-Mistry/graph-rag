"""Formatting and HTML pieces shared by the pages. All outside text is escaped."""

from __future__ import annotations

import re
from html import escape
from pathlib import Path
from typing import Any

import streamlit as st

import client

ASSETS = Path(__file__).parent / "assets"

# st.html removes SVG, so the company figure is a small component. Its markup
# comes from bridge_svg(), which escapes every name from the graph.
_bridge = st.components.v2.component(
    "company_bridge",
    html='<div class="bridge-wrap"></div>',
    css=(ASSETS / "bridge.css").read_text(encoding="utf-8"),
    js="""export default ({ data, parentElement }) => {
        parentElement.querySelector(".bridge-wrap").innerHTML = data.svg;
    }""",
)

# The graph uses the upper-case names from the CSV files.
DISPLAY_NAMES = {
    "ALPHABET INC": "Alphabet", "AMAZON": "Amazon", "AMERICAN INTL GROUP": "AIG", "APPLE INC": "Apple",
    "INTEL CORP": "Intel", "MCDONALDS CORP": "McDonald's", "MICROSOFT CORP": "Microsoft",
    "NVIDIA CORPORATION": "NVIDIA", "PAYPAL": "PayPal", "PG&E CORP": "PG&E",
}

MODES = {
    "text2cypher": ("Graph query", "Gemini wrote a Cypher query and the answer comes from its rows."),
    "graph": ("Passages + graph", "Similar passages, joined with the facts and holders connected to them."),
    "hybrid": ("Passages + keywords + graph", "Meaning and keyword search together, joined with connected facts."),
    "vector": ("Passages only", "Similar passages, without the graph."),
    "memory": ("Memory", "Answered from what is remembered. No documents were searched."),
    "clarify": ("Question back", "This conversation doesn't make clear what the message refers to."),
}


def company_name(name: str) -> str:
    return DISPLAY_NAMES.get(name, name)


def money(value: float | None) -> str:
    if value is None:
        return "n/a"
    for size, unit in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(value) >= size:
            return f"${value / size:,.1f}{unit}"
    return f"${value:,.0f}"


def markdown(text: str) -> None:
    """Show LLM text. An unescaped pair of $ signs would turn amounts into formulas."""
    st.markdown(re.sub(r"(?<!\\)\$", r"\\$", name_filings(text)))


def name_filings(text: str) -> str:
    """Turn cited file names into "NVIDIA 10-K".

    Files without a company keep their name, and so do those of a company with
    several files, where the short form would be ambiguous.
    """
    try:
        companies = client.graph_summary()["companies"]
    except client.ApiError:
        return text
    for company in companies:
        if len(company["filings"]) == 1:
            text = text.replace(company["filings"][0], f"{company_name(company['name'])} 10-K")
    return text


def plain(text: str, length: int) -> str:
    """A one-line preview of an answer, without Markdown marks."""
    return shorten(" ".join(re.sub(r"[*_`#]+", "", name_filings(text)).split()), length)


def tag(text: str, kind: str = "neutral") -> str:
    """kind: holdings, filings, memory or neutral."""
    return f'<span class="tag tag-{kind}">{escape(text)}</span>'


def mode_kind(mode: str | None) -> str:
    return {"text2cypher": "holdings", "memory": "memory", "clarify": "neutral"}.get(mode or "", "filings")


def _describe(step: dict[str, Any], evidence: dict[str, Any]) -> tuple[str, str, str]:
    """(title, detail, colour kind) of one reasoning step."""
    action, tool, status = step["action"], step["tool"], step["status"]
    if action == "understand":
        return "Understood the question", evidence.get("standalone_question") or step["input"], "neutral"
    if action == "recall":
        return "Recalled a query that worked before", step["observation"], "memory"
    if action == "retrieve":
        label = MODES.get(tool, (tool, ""))[0]
        if status == "error":
            return f"{label} failed", step["observation"], "error"
        if status == "empty":
            return f"{label} found nothing", "", "error"
        sources = step.get("sources") or []
        detail = step["observation"] + (f" from {name_filings(', '.join(sources))}" if sources else "")
        return f"Searched: {label.lower()}", detail, mode_kind(tool)
    if status == "error":
        return "Answering failed", step["observation"], "error"
    if evidence.get("mode", evidence.get("route")) == "clarify":
        return "Asked what you mean", "", "neutral"
    return "Wrote the answer", "", "neutral"


def steps_html(steps: list[dict[str, Any]], evidence: dict[str, Any], running: str | None = None) -> str:
    """The path from question to answer. `running` is the step in progress."""
    rows = []
    for step in steps:
        title, detail, kind = _describe(step, evidence)
        rows.append(
            f'<li class="step step-{kind}"><strong>{escape(title)}</strong>'
            + (f"<span>{escape(detail)}</span>" if detail else "") + "</li>"
        )
    if running:
        rows.append(f'<li class="step step-running"><strong>{escape(running)}</strong></li>')
    return f'<ol class="steps">{"".join(rows)}</ol>'


BRIDGE_ROWS = 9  # holders and risks shown in the figure


def bridge_svg(profile: dict[str, Any], limit: int = BRIDGE_ROWS) -> str:
    """Holders (CSV) on the left, risks (PDF) on the right, meeting at the company.

    Line width on the left follows the value held; on the right, the number of
    companies that share the risk.
    """
    holders, risks = profile["holders"][:limit], profile["risks"][:limit]
    rows = max(len(holders), len(risks), 4)
    gap, top = 46, 56
    height = top + rows * gap + 12
    middle = top + (rows * gap) / 2 - 8
    name = company_name(profile["name"])

    def y(index: int, count: int) -> float:
        return middle + (index - (count - 1) / 2) * gap

    out = [
        f'<svg class="bridge" viewBox="0 0 1080 {height:.0f}" role="img" '
        f'aria-label="{escape(name)}: largest holders on the left, risk factors on the right">',
        '<text class="b-head b-holdings" x="300" y="24" text-anchor="end">Who owns it, from the CSV files</text>',
        '<text class="b-head b-filings" x="780" y="24">What it risks, from the 10-K</text>',
    ]
    largest = max((h["value"] or 0 for h in holders), default=0) or 1
    for i, h in enumerate(holders):
        row, width = y(i, len(holders)), 1.5 + 13 * (h["value"] or 0) / largest
        out.append(
            '<g class="b-row">'
            f'<rect class="b-hit" x="20" y="{row - 20:.1f}" width="292" height="42"/>'
            f'<path class="b-line b-line-holdings" stroke-width="{width:.1f}" '
            f'd="M312 {row:.1f} C400 {row:.1f} 380 {middle:.1f} 470 {middle:.1f}"/>'
            f'<text class="b-name" x="300" y="{row - 1:.1f}" text-anchor="end">{escape(shorten(h["manager"], 32))}</text>'
            f'<text class="b-note" x="300" y="{row + 15:.1f}" text-anchor="end">{money(h["value"])}</text></g>'
        )
    for i, r in enumerate(risks):
        row, shared = y(i, len(risks)), len(r["shared_with"])
        note = f"shared with {shared} other compan{'y' if shared == 1 else 'ies'}" if shared else "only here"
        out.append(
            '<g class="b-row">'
            f'<rect class="b-hit" x="768" y="{row - 20:.1f}" width="300" height="42"/>'
            f'<path class="b-line b-line-filings" stroke-width="{1.5 + 1.8 * shared:.1f}" '
            f'd="M610 {middle:.1f} C700 {middle:.1f} 680 {row:.1f} 768 {row:.1f}"/>'
            f'<text class="b-name" x="780" y="{row - 1:.1f}">{escape(shorten(r["risk"], 34))}</text>'
            f'<text class="b-note" x="780" y="{row + 15:.1f}">{note}</text></g>'
        )
    if not holders:
        out.append(f'<text class="b-note" x="300" y="{middle:.1f}" text-anchor="end">No holdings in the CSV</text>')
    if not risks:
        out.append(f'<text class="b-note" x="780" y="{middle:.1f}">No 10-K PDF for this company</text>')
    out.append(
        f'<rect class="b-node" x="462" y="{middle - 36:.1f}" width="156" height="72" rx="16"/>'
        f'<text class="b-company" x="540" y="{middle + 1:.1f}" text-anchor="middle">{escape(shorten(name, 14))}</text>'
        f'<text class="b-ticker" x="540" y="{middle + 20:.1f}" text-anchor="middle">{escape(profile["ticker"] or "")}</text>'
        "</svg>"
    )
    return "".join(out)


def show_bridge(profile: dict[str, Any]) -> None:
    _bridge(data={"svg": bridge_svg(profile)}, key="company_bridge")


def shorten(text: str, length: int) -> str:
    return text if len(text) <= length else text[: length - 1].rstrip() + "…"


def risk_matrix_html(risks: list[dict[str, Any]], companies: list[str]) -> str:
    head = "".join(f'<th scope="col">{escape(company_name(c))}</th>' for c in companies)
    body = "".join(
        f'<tr><th scope="row">{escape(r["risk"])}</th>'
        + "".join(
            '<td><span class="dot" role="img" aria-label="yes"></span></td>' if c in r["companies"] else "<td></td>"
            for c in companies
        )
        + "</tr>"
        for r in risks
    )
    return (
        '<div class="matrix-wrap"><table class="matrix"><thead><tr><th scope="col">Risk factor</th>'
        f"{head}</tr></thead><tbody>{body}</tbody></table></div>"
    )
