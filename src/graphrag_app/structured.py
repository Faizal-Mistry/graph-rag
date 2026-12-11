"""Load the CSV (structured) data and connect it to the LLM-built graph.

This replaces the manual Neo4j Data Importer step of the graphrag-ebook repo
with code, so the whole graph can be rebuilt with one command:

  Asset_Manager_Holdings.csv -> (:AssetManager)-[:OWNS {shares, value, ...}]->(:Company)
  Company_Filings.csv        -> (:Company {ticker, cik, cusip})-[:FILED]->(:Document)

Every write uses MERGE, so the CSV rows attach to the Company and Document
nodes the PDF pipeline already created instead of creating duplicates.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass, field

import neo4j
from rich.console import Console

from .companies import CompanyRegistry, normalize_company_name
from .config import Settings

console = Console()

SETUP_STATEMENTS = [
    # AssetManager nodes are only ever created here, so they can be unique.
    "CREATE CONSTRAINT asset_manager_name IF NOT EXISTS "
    "FOR (m:AssetManager) REQUIRE m.managerName IS UNIQUE",
    # Company and Document nodes are also created by the KG pipeline (with
    # CREATE), so use plain indexes there: a uniqueness constraint would make
    # the pipeline fail.
    "CREATE INDEX company_name IF NOT EXISTS FOR (c:Company) ON (c.name)",
    "CREATE INDEX document_name IF NOT EXISTS FOR (d:Document) ON (d.name)",
]

MERGE_COMPANIES = """
UNWIND $rows AS row
MERGE (c:Company {name: row.name})
SET c.ticker = row.ticker, c.cik = row.cik, c.cusip6 = row.cusip6, c.cusip = row.cusip,
    c.aliases = row.aliases
"""

MERGE_HOLDINGS = """
UNWIND $rows AS row
MERGE (m:AssetManager {managerName: row.manager_name})
SET m.managerCik = row.manager_cik
WITH m, row
MATCH (c:Company {name: row.company})
// One OWNS per manager, company and security: a manager can hold several
// share classes of the same company (e.g. Alphabet class A and class C).
MERGE (m)-[o:OWNS {cusip: row.cusip}]->(c)
SET o.shares = row.shares, o.value = row.value, o.share_value = row.share_value,
    o.position_status = row.position_status, o.report_date = date(row.report_date),
    o.source = row.source
RETURN count(o) AS owns
"""

# Join on the file name, not the full path: the pipeline stores an absolute
# path while the CSV has relative Windows/Mac paths.
MERGE_FILINGS = """
UNWIND $rows AS row
MATCH (c:Company {name: row.company})
MATCH (d:Document {name: row.document})
MERGE (c)-[:FILED]->(d)
RETURN row.document AS document
"""


@dataclass
class StructuredReport:
    companies: int = 0
    asset_managers: int = 0
    owns: int = 0
    filings_linked: list[str] = field(default_factory=list)
    filings_missing_pdf: list[str] = field(default_factory=list)
    merged_companies: list[str] = field(default_factory=list)


def reconcile_companies(
    driver: neo4j.Driver, settings: Settings, registry: CompanyRegistry
) -> list[str]:
    """Merge Company nodes that are the same company under different spellings.

    The LLM is told to use canonical names, but it can still write "Apple Inc."
    or "NVIDIA". Nodes whose normalized names match are merged into one node
    (keeping all relationships) and renamed to the canonical name.
    """
    db = settings.neo4j_database
    records, _, _ = driver.execute_query(
        "MATCH (c:Company) RETURN elementId(c) AS id, c.name AS name", database_=db
    )
    groups: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for r in records:
        if r["name"]:
            groups[normalize_company_name(r["name"])].append((r["id"], r["name"]))

    merged: list[str] = []
    for key, nodes in groups.items():
        known = registry.companies.get(key)
        canonical = known.name if known else nodes[0][1]
        spellings = sorted({name for _, name in nodes} - {canonical})
        if len(nodes) == 1 and not spellings:
            continue
        aliases = sorted(set(spellings) | (known.aliases if known else set()))
        # mergeRels must stay false: it would also fuse *parallel* relationships
        # that are deliberately separate (one OWNS per share class, e.g. two
        # Alphabet CUSIPs held by the same manager). Afterwards we delete only
        # exact duplicates: same type, same other node, same properties
        # (e.g. both old nodes pointing to the same chunk with FROM_CHUNK).
        driver.execute_query(
            """
            MATCH (c:Company) WHERE elementId(c) IN $ids
            WITH collect(c) AS nodes
            CALL apoc.refactor.mergeNodes(nodes, {properties: 'combine', mergeRels: false})
            YIELD node
            SET node.name = $name, node.aliases = $aliases
            WITH node
            MATCH (node)-[r]-(other)
            WITH node, other, type(r) AS type, startNode(r) = node AS outgoing,
                 properties(r) AS props, collect(r) AS rels
            WHERE size(rels) > 1
            FOREACH (duplicate IN tail(rels) | DELETE duplicate)
            """,
            ids=[node_id for node_id, _ in nodes],
            name=canonical,
            aliases=aliases,
            database_=db,
        )
        merged.append(f"{canonical} <- {', '.join(spellings) or canonical} ({len(nodes)} nodes)")
    return merged


def load_structured_data(
    driver: neo4j.Driver, settings: Settings, registry: CompanyRegistry
) -> StructuredReport:
    db = settings.neo4j_database
    report = StructuredReport()

    for statement in SETUP_STATEMENTS:
        driver.execute_query(statement, database_=db)

    company_rows = [
        {
            "name": c.name,
            "ticker": c.ticker,
            "cik": c.cik,
            "cusip6": c.cusip6,
            "cusip": c.cusip,
            "aliases": sorted(c.aliases),
        }
        for c in registry.companies.values()
    ]
    driver.execute_query(MERGE_COMPANIES, rows=company_rows, database_=db)
    report.companies = len(company_rows)

    holding_rows = [asdict(h) for h in registry.holdings]
    records, _, _ = driver.execute_query(MERGE_HOLDINGS, rows=holding_rows, database_=db)
    report.owns = records[0]["owns"] if records else 0
    report.asset_managers = len({h.manager_name for h in registry.holdings})

    filing_rows = [
        {"company": c.name, "document": doc}
        for c in registry.companies.values()
        for doc in c.documents
    ]
    records, _, _ = driver.execute_query(MERGE_FILINGS, rows=filing_rows, database_=db)
    report.filings_linked = sorted({r["document"] for r in records})
    report.filings_missing_pdf = sorted(
        {row["document"] for row in filing_rows} - set(report.filings_linked)
    )
    return report


REMOVE_STRUCTURED_STATEMENTS = [
    # Asset managers and their holdings exist only because of the CSVs.
    ("asset managers and OWNS", "MATCH (m:AssetManager) DETACH DELETE m RETURN count(*) AS n"),
    ("FILED relationships", "MATCH ()-[f:FILED]->() DELETE f RETURN count(*) AS n"),
    # Companies the LLM never extracted (no PDF), e.g. Intel, AIG, McDonald's.
    ("CSV-only companies", "MATCH (c:Company) WHERE NOT c:__Entity__ DETACH DELETE c RETURN count(*) AS n"),
    # Documents with no text chunks were created by Data Importer, not by the pipeline.
    ("CSV-only documents", "MATCH (d:Document) WHERE NOT (d)<-[:FROM_DOCUMENT]-() DETACH DELETE d RETURN count(*) AS n"),
    ("CSV properties on companies",
     "MATCH (c:Company) WHERE c.ticker IS NOT NULL OR c.cik IS NOT NULL OR c.aliases IS NOT NULL "
     "REMOVE c.ticker, c.cik, c.cusip6, c.cusip, c.aliases RETURN count(*) AS n"),
]


def remove_structured_data(driver: neo4j.Driver, settings: Settings) -> list[tuple[str, int]]:
    """Delete everything the CSVs added, keeping the document graph.

    Used before importing the CSVs with Aura Data Importer instead of code.
    Also drops the schema objects created by load_structured_data(): Data
    Importer creates its own uniqueness constraints and cannot create one on
    Company.name while our plain index on the same property exists.
    """
    db = settings.neo4j_database
    removed = []
    for label, statement in REMOVE_STRUCTURED_STATEMENTS:
        records, _, _ = driver.execute_query(statement, database_=db)
        removed.append((label, records[0]["n"] if records else 0))
    driver.execute_query("DROP CONSTRAINT asset_manager_name IF EXISTS", database_=db)
    driver.execute_query("DROP INDEX company_name IF EXISTS", database_=db)
    return removed


def tag_chunks_with_company(driver: neo4j.Driver, settings: Settings) -> int:
    """Copy each document's filing company onto its chunks (Chunk.company).

    Retrieval can then be restricted to one company's 10-K when a question
    names it. Similarity search alone would happily return another company's
    passage about "competition" for a question about NVIDIA's competition.
    The company comes from the CSV link (FILED) when there is one, otherwise
    from the document's own metadata.
    """
    records, _, _ = driver.execute_query(
        """
        MATCH (chunk:Chunk)-[:FROM_DOCUMENT]->(doc:Document)
        OPTIONAL MATCH (filer:Company)-[:FILED]->(doc)
        WITH chunk, doc, head(collect(filer.name)) AS filer
        WITH chunk, coalesce(filer, doc.company) AS company
        WHERE company IS NOT NULL
        SET chunk.company = company
        RETURN count(chunk) AS tagged
        """,
        database_=settings.neo4j_database,
    )
    return records[0]["tagged"] if records else 0


def print_structured_report(report: StructuredReport) -> None:
    console.print(
        f"Structured data: {report.companies} companies, {report.asset_managers} asset managers, "
        f"{report.owns} OWNS relationships, {len(report.filings_linked)} filings linked to their PDF"
    )
    for line in report.merged_companies:
        console.print(f"  merged company spellings: {line}")
    if report.filings_missing_pdf:
        console.print(
            "  [yellow]Filings in Company_Filings.csv whose PDF is not in the graph (no FILED link):[/] "
            + ", ".join(report.filings_missing_pdf)
        )
