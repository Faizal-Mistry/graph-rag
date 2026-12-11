"""Graph schema for SEC 10-K filings plus institutional holdings.

Two kinds of data share one graph (same design as Neo4j's graphrag-ebook):

  Unstructured (PDF 10-K filings, extracted by the LLM):
      (Company)-[:FACES_RISK]->(RiskFactor)
      (Company)-[:HAS_METRIC]->(FinancialMetric)-[:FOR_PERIOD]->(TimePeriod)
      (Company)-[:MENTIONS]->(Product), -[:ISSUED_STOCK]->(StockType),
      (Company)-[:HAS_EXECUTIVE]->(Executive), -[:ENGAGED_IN]->(Transaction)

  Structured (CSV files, loaded with Cypher MERGE):
      (AssetManager)-[:OWNS {shares, value, ...}]->(Company)
      (Company)-[:FILED]->(Document)

Company is the bridge between the two: the LLM is told to use the canonical
company names from the CSVs, so both sides land on the same Company node.
"""

from __future__ import annotations

# ----------------------------------------------------------------- LLM schema
NODE_TYPES = [
    {
        "label": "Company",
        "description": "A publicly traded company. Use the exact name from the approved list.",
        "properties": [{"name": "name", "type": "STRING", "required": True}],
    },
    {
        "label": "Executive",
        "description": "A named executive officer or director of the company.",
        "properties": [
            {"name": "name", "type": "STRING", "required": True},
            {"name": "title", "type": "STRING", "description": "Job title, e.g. Chief Financial Officer"},
        ],
    },
    {
        "label": "Product",
        "description": "A named product, service, platform or product line the company sells.",
        "properties": [{"name": "name", "type": "STRING", "required": True}],
    },
    {
        "label": "FinancialMetric",
        "description": (
            "A reported financial figure. name = '<metric> - <company> - <period>', "
            "e.g. 'Net sales - AMAZON - 2022'; value = the figure with units, e.g. '$514.0 billion'."
        ),
        "properties": [
            {"name": "name", "type": "STRING", "required": True},
            {"name": "value", "type": "STRING"},
        ],
    },
    {
        "label": "RiskFactor",
        "description": (
            "A risk the company says could harm its business, as a short general phrase in "
            "Title Case (2-5 words), e.g. 'Supply Chain Disruption', so that the same risk "
            "is recognised across companies."
        ),
        "properties": [{"name": "name", "type": "STRING", "required": True}],
    },
    {
        "label": "StockType",
        "description": "A class of stock the company issued, e.g. 'Class A Common Stock'.",
        "properties": [{"name": "name", "type": "STRING", "required": True}],
    },
    {
        "label": "Transaction",
        "description": "A significant transaction: acquisition, divestiture, share repurchase program, debt issuance.",
        "properties": [{"name": "name", "type": "STRING", "required": True}],
    },
    {
        "label": "TimePeriod",
        "description": "A fiscal period, e.g. 'Fiscal Year 2023' or 'Q4 2022'.",
        "properties": [{"name": "name", "type": "STRING", "required": True}],
    },
]

RELATIONSHIP_TYPES = [
    {"label": "FACES_RISK", "description": "The company is exposed to this risk."},
    {"label": "HAS_METRIC", "description": "The company reported this financial figure."},
    {"label": "FOR_PERIOD", "description": "The financial figure covers this period."},
    {"label": "MENTIONS", "description": "The company makes, sells or discusses this product."},
    {"label": "ISSUED_STOCK", "description": "The company issued this class of stock."},
    {"label": "HAS_EXECUTIVE", "description": "This person is an executive or director of the company."},
    {"label": "ENGAGED_IN", "description": "The company carried out this transaction."},
]

PATTERNS = [
    ("Company", "FACES_RISK", "RiskFactor"),
    ("Company", "HAS_METRIC", "FinancialMetric"),
    ("FinancialMetric", "FOR_PERIOD", "TimePeriod"),
    ("Company", "MENTIONS", "Product"),
    ("Company", "ISSUED_STOCK", "StockType"),
    ("Company", "HAS_EXECUTIVE", "Executive"),
    ("Company", "ENGAGED_IN", "Transaction"),
]

KG_SCHEMA = {
    "node_types": NODE_TYPES,
    "relationship_types": RELATIONSHIP_TYPES,
    "patterns": PATTERNS,
    "additional_node_types": False,
    "additional_relationship_types": False,
    "additional_patterns": False,
}

# ------------------------------------------------------ structured (CSV) part
STRUCTURED_SCHEMA = """\
  (:Company {name: STRING, ticker: STRING, cik: INTEGER, cusip6: STRING, cusip: STRING, aliases: LIST<STRING>})
  (:AssetManager {managerName: STRING, managerCik: INTEGER})   -- institutional investor, e.g. 'BlackRock Inc.'
  (:AssetManager)-[:OWNS {shares: INTEGER, value: FLOAT (US dollars), share_value: FLOAT (price per share),
                          position_status: STRING, report_date: DATE, cusip: STRING}]->(:Company)
  (:Company)-[:FILED]->(:Document)                             -- the company's 10-K filing"""


def schema_for_text2cypher() -> str:
    """Describe the whole graph (LLM-extracted + CSV-loaded) for Text2Cypher."""
    lines = ["Nodes extracted from the 10-K text:"]
    for node in NODE_TYPES:
        if node["label"] == "Company":
            continue  # described with its CSV properties below
        props = ", ".join(f"{p['name']}: {p['type']}" for p in node["properties"])
        lines.append(f"  (:{node['label']} {{{props}}})")
    lines += ["", "Relationships extracted from the 10-K text:"]
    lines += [f"  (:{s})-[:{r}]->(:{t})" for s, r, t in PATTERNS]
    lines += ["", "Structured data loaded from CSV files:", STRUCTURED_SCHEMA]
    lines += [
        "",
        "Lexical graph:",
        "  (:Chunk {text: STRING})-[:FROM_DOCUMENT]->(:Document {name: STRING, path: STRING})",
        "  (extracted node)-[:FROM_CHUNK]->(:Chunk)",
        "",
        "Company names are upper case, e.g. 'APPLE INC', 'NVIDIA CORPORATION', 'PAYPAL'.",
    ]
    return "\n".join(lines)
