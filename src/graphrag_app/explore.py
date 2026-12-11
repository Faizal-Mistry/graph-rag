"""Read-only queries behind the web app's Companies page (no LLM calls)."""

from __future__ import annotations

from typing import Any

import neo4j

from .config import Settings


def _read(driver: neo4j.Driver, settings: Settings, query: str, **params: Any) -> list[dict[str, Any]]:
    records, _, _ = driver.execute_query(
        query, database_=settings.neo4j_database, routing_=neo4j.RoutingControl.READ, **params
    )
    return [r.data() for r in records]


def summary(driver: neo4j.Driver, settings: Settings) -> dict[str, Any]:
    counts = _read(
        driver, settings,
        """
        RETURN COUNT { (:Document) } AS documents, COUNT { (:Chunk) } AS chunks,
               COUNT { (:Company) } AS companies, COUNT { (:AssetManager) } AS asset_managers,
               COUNT { (:AssetManager)-[:OWNS]->(:Company) } AS holdings,
               COUNT { (:RiskFactor) } AS risks
        """,
    )[0]
    companies = _read(
        driver, settings,
        """
        MATCH (c:Company)
        RETURN c.name AS name, c.ticker AS ticker,
               COUNT { (c)-[:FACES_RISK]->(:RiskFactor) } AS risks,
               COUNT { (c)<-[:OWNS]-(:AssetManager) } AS holdings,
               [(c)-[:FILED]->(d:Document) | d.name] AS filings
        ORDER BY risks DESC, name
        """,
    )
    return {"counts": counts, "companies": companies}


def company_profile(driver: neo4j.Driver, settings: Settings, name: str) -> dict[str, Any] | None:
    rows = _read(
        driver, settings,
        """
        MATCH (c:Company {name: $name})
        RETURN c.name AS name, c.ticker AS ticker,
               [(c)-[:FILED]->(d:Document) | d.name] AS filings,
               [(c)-[:HAS_EXECUTIVE]->(e:Executive) | e {.name, .title}] AS executives,
               [(c)-[:MENTIONS]->(p:Product) | p.name] AS products,
               [(c)-[:ENGAGED_IN]->(t:Transaction) | t.name] AS transactions
        LIMIT 1
        """,
        name=name,
    )
    if not rows:
        return None
    holders = _read(
        driver, settings,
        """
        MATCH (m:AssetManager)-[o:OWNS]->(:Company {name: $name})
        RETURN m.managerName AS manager, sum(o.shares) AS shares, sum(o.value) AS value
        ORDER BY value DESC
        """,
        name=name,
    )
    risks = _read(
        driver, settings,
        """
        MATCH (c:Company {name: $name})-[:FACES_RISK]->(r:RiskFactor)
        WITH DISTINCT c, r
        OPTIONAL MATCH (other:Company)-[:FACES_RISK]->(r) WHERE other <> c
        RETURN r.name AS risk, collect(DISTINCT other.name) AS shared_with
        ORDER BY size(shared_with) DESC, risk
        """,
        name=name,
    )
    metrics = _read(
        driver, settings,
        """
        MATCH (:Company {name: $name})-[:HAS_METRIC]->(m:FinancialMetric)
        OPTIONAL MATCH (m)-[:FOR_PERIOD]->(p:TimePeriod)
        RETURN m.name AS metric, m.value AS value, head(collect(p.name)) AS period
        ORDER BY metric
        """,
        name=name,
    )
    return {**rows[0], "holders": holders, "risks": risks, "metrics": metrics}


def shared_risks(driver: neo4j.Driver, settings: Settings) -> list[dict[str, Any]]:
    return _read(
        driver, settings,
        """
        MATCH (c:Company)-[:FACES_RISK]->(r:RiskFactor)
        WITH r.name AS risk, collect(DISTINCT c.name) AS companies
        WHERE size(companies) > 1
        RETURN risk, companies ORDER BY size(companies) DESC, risk
        """,
    )
