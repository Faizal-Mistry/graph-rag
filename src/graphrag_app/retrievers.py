"""The retrieval strategies the app can answer with.

vector       Plain vector search over chunk embeddings (baseline RAG).
graph        Vector search, then a Cypher traversal from each matched chunk to the
             entities mentioned in it and their relationships (VectorCypherRetriever).
hybrid       Like `graph`, but the entry chunks come from vector + full-text
             (keyword) search combined (HybridCypherRetriever). Good with names.
text2cypher  Gemini writes a Cypher query from the question and the graph schema;
             the query results are the context (Text2CypherRetriever). Good for
             counting, listing, filtering and multi-hop questions.
"""

from __future__ import annotations

import neo4j
from neo4j_graphrag.embeddings.base import Embedder
from neo4j_graphrag.llm import LLMInterface
from neo4j_graphrag.retrievers import (
    HybridCypherRetriever,
    Text2CypherRetriever,
    VectorCypherRetriever,
    VectorRetriever,
)
from neo4j_graphrag.retrievers.base import Retriever
from neo4j_graphrag.types import RetrieverResult, RetrieverResultItem

from .config import CHUNK_FULLTEXT_INDEX, CHUNK_VECTOR_INDEX, Settings
from .schema import schema_for_text2cypher

MODES = ("vector", "graph", "hybrid", "text2cypher")

# Runs once per matched chunk. `node` is the chunk and `score` its similarity,
# both supplied by the retriever. The query walks from the text into the graph:
#   chunk -> Document -> FILED <- Company        (who filed it; CSV link)
#   chunk <- FROM_CHUNK - entities -> their relationships   (LLM facts)
#   filing Company <- OWNS - AssetManager       (largest holders; CSV data)
# This is what plain vector RAG cannot see: 10-K text says "we", and holdings
# are not in the PDFs at all.
GRAPH_CONTEXT_QUERY = """
WITH node AS chunk, score
OPTIONAL MATCH (chunk)-[:FROM_DOCUMENT]->(doc:Document)
OPTIONAL MATCH (filer:Company)-[:FILED]->(doc)
WITH chunk, score, doc, head(collect(filer)) AS filer
OPTIONAL MATCH (chunk)<-[:FROM_CHUNK]-(entity:__Entity__)
OPTIONAL MATCH (entity)-[rel]-(other:__Entity__)
// Hub nodes such as a Company have hundreds of relationships. Put first the
// facts whose other end is also mentioned in this chunk (most relevant to
// the passage), then facts reaching beyond it.
WITH chunk, score, doc, filer, entity, rel,
     EXISTS { (other)-[:FROM_CHUNK]->(chunk) } AS local
ORDER BY local DESC
WITH chunk, score, doc, filer, collect(DISTINCT entity.name) AS entities, collect(DISTINCT rel) AS rels
OPTIONAL MATCH (manager:AssetManager)-[owns:OWNS]->(filer)
WITH chunk, score, doc, filer, entities, rels, manager, owns
ORDER BY owns.value DESC
WITH chunk, score, doc, filer, entities, rels,
     collect(manager.managerName + ': ' + toString(owns.shares) + ' shares, $' +
             toString(toInteger(round(owns.value / 1000000.0))) + 'M')[..5] AS holders
RETURN
    chunk.text AS text,
    score,
    elementId(chunk) AS chunk_id,
    coalesce(doc.name, doc.path) AS source,
    CASE WHEN filer IS NULL THEN doc.company
         ELSE filer.name + coalesce(' (' + filer.ticker + ')', '') END AS filer,
    entities,
    [r IN rels[..40] WHERE startNode(r).name IS NOT NULL AND endNode(r).name IS NOT NULL |
        startNode(r).name + ' -[' + type(r) +
        CASE WHEN size(keys(r)) > 0
             THEN ' {' + reduce(s = '', k IN keys(r) |
                     s + CASE WHEN s = '' THEN '' ELSE ', ' END + k + ': ' + toString(r[k])) + '}'
             ELSE '' END +
        ']-> ' + endNode(r).name + coalesce(' (value: ' + endNode(r).value + ')', '')
    ] AS facts,
    holders
"""

TEXT2CYPHER_EXAMPLES = [
    "USER INPUT: 'What are the company names of companies owned by BlackRock Inc.?' QUERY: "
    "MATCH (m:AssetManager)-[:OWNS]->(c:Company) WHERE toLower(m.managerName) CONTAINS 'blackrock' "
    "RETURN DISTINCT c.name AS company, c.ticker AS ticker",
    "USER INPUT: 'Which asset managers hold the most NVIDIA stock?' QUERY: "
    "MATCH (m:AssetManager)-[o:OWNS]->(c:Company) WHERE toLower(c.name) CONTAINS 'nvidia' "
    "RETURN m.managerName AS manager, sum(o.shares) AS shares, sum(o.value) AS value_usd "
    "ORDER BY value_usd DESC LIMIT 10",
    "USER INPUT: 'What risks does Apple face?' QUERY: "
    "MATCH (c:Company)-[:FACES_RISK]->(r:RiskFactor) WHERE toLower(c.name) CONTAINS 'apple' "
    "RETURN r.name AS risk",
    "USER INPUT: 'Which risk factors are shared by more than one company?' QUERY: "
    "MATCH (c:Company)-[:FACES_RISK]->(r:RiskFactor) WITH r, collect(DISTINCT c.name) AS companies "
    "WHERE size(companies) > 1 RETURN r.name AS risk, companies ORDER BY size(companies) DESC",
    "USER INPUT: 'Which asset managers own companies that face cybersecurity risks?' QUERY: "
    "MATCH (m:AssetManager)-[o:OWNS]->(c:Company)-[:FACES_RISK]->(r:RiskFactor) "
    "WHERE toLower(r.name) CONTAINS 'cyber' "
    "RETURN m.managerName AS manager, collect(DISTINCT c.name) AS companies, sum(o.value) AS value_usd "
    "ORDER BY value_usd DESC LIMIT 10",
]

TEXT2CYPHER_PROMPT = """Task: Generate a read-only Cypher statement for a Neo4j graph database.

Schema:
{schema}

Rules:
- Use only the node labels, relationship types and properties in the schema.
- Match names case-insensitively and partially, e.g. WHERE toLower(n.name) CONTAINS toLower('acme').
- Relationship direction matters: follow the patterns in the schema exactly.
- Return readable columns with aliases (names, amounts, years), never whole nodes or embeddings.
- Output only the Cypher statement: no explanation, no markdown fences.

Examples:
{examples}

Input:
{query_text}

Cypher query:
"""


class ExplainedText2CypherRetriever(Text2CypherRetriever):
    """Text2Cypher whose context says which query produced the rows.

    A bare row like `founder: Lars Eriksen, company: Northwind Analytics`
    doesn't say *why* it answers "who founded the company that acquired
    Quantica Labs?"; the relationships are in the query. Without it, a careful
    LLM refuses to connect the dots, so we put the query first in the context.
    """

    def search(self, *args, **kwargs) -> RetrieverResult:  # type: ignore[override]
        result = super().search(*args, **kwargs)
        cypher = (result.metadata or {}).get("cypher")
        if result.items and cypher:
            header = RetrieverResultItem(
                content=f"Rows returned by this Cypher query on the knowledge graph:\n{cypher}",
                metadata={"cypher": cypher},
            )
            result.items.insert(0, header)
        return result


def _format_text2cypher_record(record: neo4j.Record) -> RetrieverResultItem:
    def text(value: object) -> object:
        # 78200000000.0 -> 78200000000, or the LLM copies the ".0" into answers.
        return int(value) if isinstance(value, float) and value.is_integer() else value

    return RetrieverResultItem(
        content="- " + ", ".join(f"{key}: {text(value)}" for key, value in record.items()),
        metadata=dict(record.items()),
    )


def _format_graph_record(record: neo4j.Record) -> RetrieverResultItem:
    facts = record.get("facts") or []
    holders = record.get("holders") or []
    filer = record.get("filer")
    content = f"[Source: {record.get('source')}" + (f" | 10-K filed by {filer}" if filer else "") + "]\n"
    content += f"Passage:\n{record.get('text')}\n"
    if facts:
        content += "Related facts from the knowledge graph:\n" + "\n".join(f"- {f}" for f in facts) + "\n"
    if holders:
        content += f"Largest institutional holders of {filer}:\n" + "\n".join(f"- {h}" for h in holders) + "\n"
    return RetrieverResultItem(
        content=content,
        metadata={
            "source": record.get("source"),
            "chunk_id": record.get("chunk_id"),
            "score": record.get("score"),
            "entities": record.get("entities") or [],
            "facts": facts,
            "filer": filer,
            "holders": holders,
        },
    )


def _format_vector_record(record: neo4j.Record) -> RetrieverResultItem:
    node = record.get("node") or {}
    return RetrieverResultItem(
        content=f"Passage:\n{node.get('text', '')}",
        metadata={"score": record.get("score"), "source": None, "chunk_id": record.get("elementId")},
    )


def build_retriever(
    mode: str,
    driver: neo4j.Driver,
    llm: LLMInterface,
    embedder: Embedder,
    settings: Settings,
) -> Retriever:
    db = settings.neo4j_database
    if mode == "vector":
        return VectorRetriever(
            driver=driver,
            index_name=CHUNK_VECTOR_INDEX,
            embedder=embedder,
            return_properties=["text"],
            result_formatter=_format_vector_record,
            neo4j_database=db,
        )
    if mode == "graph":
        return VectorCypherRetriever(
            driver=driver,
            index_name=CHUNK_VECTOR_INDEX,
            retrieval_query=GRAPH_CONTEXT_QUERY,
            embedder=embedder,
            result_formatter=_format_graph_record,
            neo4j_database=db,
        )
    if mode == "hybrid":
        return HybridCypherRetriever(
            driver=driver,
            vector_index_name=CHUNK_VECTOR_INDEX,
            fulltext_index_name=CHUNK_FULLTEXT_INDEX,
            retrieval_query=GRAPH_CONTEXT_QUERY,
            embedder=embedder,
            result_formatter=_format_graph_record,
            neo4j_database=db,
        )
    if mode == "text2cypher":
        return ExplainedText2CypherRetriever(
            driver=driver,
            llm=llm,
            neo4j_schema=schema_for_text2cypher(),
            examples=TEXT2CYPHER_EXAMPLES,
            custom_prompt=TEXT2CYPHER_PROMPT,
            result_formatter=_format_text2cypher_record,
            neo4j_database=db,
        )
    raise ValueError(f"Unknown mode {mode!r}; choose from {', '.join(MODES)}")
