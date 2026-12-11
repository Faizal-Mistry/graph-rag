"""Explore one company: the CSV and PDF data meeting on the same node."""

import pandas as pd
import streamlit as st

import client
from components import BRIDGE_ROWS, company_name, risk_matrix_html, show_bridge

NO_PDF = "Nothing here: there is no 10-K PDF for this company."

st.title("Where the two sources meet", anchor=False)
st.html(
    '<p class="intro">The CSV files say <b class="ink-holdings">who owns</b> a company. Its 10-K says '
    '<b class="ink-filings">what could go wrong</b>. Both attach to the same company node.</p>'
)

try:
    names = [c["name"] for c in client.graph_summary()["companies"]]
    if not names:
        st.info("The graph is empty. Build it with: python main.py ingest")
        st.stop()
    chosen = st.pills(
        "Company", names, default=names[0], format_func=company_name, label_visibility="collapsed"
    ) or names[0]
    profile = client.company(chosen)
    shared = client.shared_risks()
except client.ApiError as exc:
    st.error(str(exc), icon=":material/error:")
    st.stop()

with st.container(key="bridge_panel"):
    show_bridge(profile)
    holders_total, risks_total = len(profile["holders"]), len(profile["risks"])
    st.caption(
        f"Showing {min(BRIDGE_ROWS, holders_total)} of {holders_total} holders and "
        f"{min(BRIDGE_ROWS, risks_total)} of {risks_total} risks. Thicker lines mean a larger "
        "position, or a risk shared by more companies."
    )

metrics, risks, holders, more = st.tabs(["Financial figures", "All risks", "All holders", "People and products"])
with metrics:
    if profile["metrics"]:
        st.dataframe(
            pd.DataFrame(
                {
                    "Figure": m["metric"].split(f" - {profile['name']}")[0],
                    "Period": m["period"] or "",
                    "Value": m["value"] or "",
                }
                for m in profile["metrics"]
            ),
            hide_index=True,
        )
    else:
        st.caption(NO_PDF)
with risks:
    if profile["risks"]:
        st.dataframe(
            pd.DataFrame(
                {"Risk": r["risk"], "Also faced by": ", ".join(map(company_name, r["shared_with"]))}
                for r in profile["risks"]
            ),
            hide_index=True,
        )
    else:
        st.caption(NO_PDF)
with holders:
    st.dataframe(
        pd.DataFrame(profile["holders"], columns=["manager", "shares", "value"]),
        hide_index=True,
        column_config={
            "manager": "Asset manager",
            "shares": st.column_config.NumberColumn("Shares", format="localized"),
            "value": st.column_config.NumberColumn("Value (USD)", format="dollar"),
        },
    )
with more:
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Executives", anchor=False)
        if profile["executives"]:
            st.dataframe(
                pd.DataFrame(profile["executives"], columns=["name", "title"]),
                hide_index=True,
                column_config={"name": "Name", "title": "Title"},
            )
        else:
            st.caption("None were found in the ingested sections.")
    with right:
        st.subheader("Products", anchor=False)
        if profile["products"]:
            st.dataframe(pd.DataFrame({"Product": sorted(profile["products"])}), hide_index=True)
        else:
            st.caption("None were found in the ingested sections.")
    if profile["filings"]:
        st.caption("Filings: " + ", ".join(profile["filings"]))

st.header("Risks that several companies share", anchor=False)
if shared:
    columns = [n for n in names if any(n in r["companies"] for r in shared)]
    show_all = st.session_state.get("all_risks", False)
    with st.container(key="matrix_panel"):
        st.html(risk_matrix_html(shared if show_all else shared[:10], columns))
        if len(shared) > 10:
            st.toggle(f"Show all {len(shared)} shared risks", key="all_risks")
    st.caption("Similar risks can appear under slightly different names, so some overlaps are missed.")
else:
    st.caption("No risk is linked to more than one company yet.")
