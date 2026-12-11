"""Agent memory, stored in the same Neo4j database as the knowledge graph.

Three kinds of memory (same split as Neo4j's agent-memory project):

  Short-term   the current conversation, message by message
      (User)-[:HAS_CONVERSATION]->(Conversation)-[:HAS_MESSAGE]->(Message)-[:NEXT_MESSAGE]->(Message)

  Long-term    what the user told us about themselves; kept across conversations
      (User)-[:HAS_FACT]->(Fact),  (User)-[:HAS_PREFERENCE]->(Preference)
      (Fact|Preference)-[:LEARNED_FROM]->(Message),  (new)-[:SUPERSEDES]->(old)

  Reasoning    how each answer was produced, so it can be explained and reused
      (Message)-[:TRIGGERED]->(ReasoningTrace)-[:HAS_STEP]->(ReasoningStep)-[:NEXT_STEP]->(ReasoningStep)
      (ReasoningStep)-[:RETRIEVED]->(Chunk)

Memories link to the knowledge graph with (Fact|Preference|ReasoningTrace)-[:ABOUT]->(Company).

Every memory node also has the label __Memory__, so that `ingest --reset` can
rebuild the documents without wiping memory, and `stats` can leave it out.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

import neo4j
from neo4j_graphrag.embeddings.base import Embedder

from .config import Settings

KIND_LABELS = {"fact": ("Fact", "HAS_FACT"), "preference": ("Preference", "HAS_PREFERENCE")}

# vector.similarity.cosine() returns 0..1 (0.5 = unrelated directions).
# Measured with gemini-embedding-001: the same question about another company
# scores about 0.89, an unrelated question about 0.73.
SIMILAR_QUESTION_THRESHOLD = 0.85
MAX_FACTS = 10
MAX_PREFERENCES = 10
MAX_PAST_QUERIES = 3
MAX_EARLIER_TURNS = 8

CONSTRAINTS = {
    "memory_user_id": "User",
    "memory_conversation_id": "Conversation",
    "memory_message_id": "Message",
    "memory_fact_id": "Fact",
    "memory_preference_id": "Preference",
    "memory_trace_id": "ReasoningTrace",
}


@dataclass
class MemoryItem:
    id: str
    kind: str  # "fact" or "preference"
    text: str
    companies: list[str] = field(default_factory=list)


@dataclass
class NewMemory:
    kind: str
    text: str
    companies: list[str] = field(default_factory=list)
    replaces: list[str] = field(default_factory=list)  # ids of outdated memories


@dataclass
class Recall:
    """Everything remembered that may matter for the current message."""

    history: list[dict[str, str]] = field(default_factory=list)  # this conversation
    long_term: list[MemoryItem] = field(default_factory=list)
    past_queries: list[dict[str, Any]] = field(default_factory=list)  # Cypher that worked before


@dataclass
class Step:
    """One recorded step of answering a question."""

    action: str  # understand, retrieve, answer
    tool: str
    input: str = ""
    status: str = "ok"  # ok, empty, error
    observation: str = ""
    sources: list[str] = field(default_factory=list)
    chunks: list[dict[str, Any]] = field(default_factory=list)  # {id, score}


@dataclass
class Turn:
    question: str
    standalone_question: str
    answer: str | None  # None when answering failed
    route: str
    routed_by: str
    cypher: str | None
    success: bool
    duration_ms: int
    companies: list[str]
    steps: list[Step]
    new_memories: list[NewMemory] = field(default_factory=list)
    forget: list[str] = field(default_factory=list)


class MemoryStore:
    """Reads and writes one user's memory."""

    def __init__(
        self, driver: neo4j.Driver, settings: Settings, embedder: Embedder | None = None
    ) -> None:
        self.driver = driver
        self.db = settings.neo4j_database
        self.user_id = settings.memory_user
        self.history_messages = settings.memory_history_messages
        self.embedder = embedder
        self.conversation_id = str(uuid4())  # written with the first message
        self._embeddings: dict[str, list[float]] = {}

    def _embed(self, text: str) -> list[float]:
        # One turn needs the same question's embedding several times.
        if text not in self._embeddings:
            if len(self._embeddings) >= 100:
                self._embeddings.clear()
            self._embeddings[text] = self.embedder.embed_query(text)
        return self._embeddings[text]

    def _read(self, query: str, **params: Any) -> list[dict[str, Any]]:
        records, _, _ = self.driver.execute_query(
            query, user=self.user_id, database_=self.db,
            routing_=neo4j.RoutingControl.READ, **params,
        )
        return [r.data() for r in records]

    def _write(self, query: str, **params: Any) -> list[dict[str, Any]]:
        records, _, _ = self.driver.execute_query(
            query, user=self.user_id, database_=self.db, **params
        )
        return [r.data() for r in records]

    def setup(self) -> None:
        for name, label in CONSTRAINTS.items():
            self._write(f"CREATE CONSTRAINT {name} IF NOT EXISTS FOR (n:{label}) REQUIRE n.id IS UNIQUE")

    # ---------------------------------------------------------- conversations
    def new_conversation(self) -> None:
        self.conversation_id = str(uuid4())

    def resume_latest(self) -> list[dict[str, str]]:
        """Continue the user's most recent conversation; returns its last messages."""
        rows = self._read(
            "MATCH (:User {id: $user})-[:HAS_CONVERSATION]->(c:Conversation) "
            "RETURN c.id AS id ORDER BY c.updated_at DESC LIMIT 1"
        )
        if not rows:
            return []
        self.conversation_id = rows[0]["id"]
        return self.history()

    def open_conversation(self, conversation_id: str) -> bool:
        """Continue one of this user's conversations. False if it isn't theirs."""
        rows = self._read(
            "MATCH (:User {id: $user})-[:HAS_CONVERSATION]->(c:Conversation {id: $conversation}) "
            "RETURN c.id AS id",
            conversation=conversation_id,
        )
        if rows:
            self.conversation_id = conversation_id
        return bool(rows)

    def conversations(self, limit: int = 20) -> list[dict[str, Any]]:
        return self._read(
            "MATCH (:User {id: $user})-[:HAS_CONVERSATION]->(c:Conversation) "
            "RETURN c.id AS id, c.title AS title, toString(c.updated_at) AS updated_at, "
            "COUNT { (c)-[:HAS_MESSAGE]->() } AS messages ORDER BY c.updated_at DESC LIMIT $limit",
            limit=limit,
        )

    def messages(self) -> list[dict[str, Any]]:
        """The whole open conversation. Answers carry the id of their reasoning trace."""
        return self._read(
            "MATCH (:User {id: $user})-[:HAS_CONVERSATION]->(:Conversation {id: $conversation})"
            "-[:HAS_MESSAGE]->(m:Message) "
            "OPTIONAL MATCH (m)<-[:NEXT_MESSAGE]-(:Message)-[:TRIGGERED]->(t:ReasoningTrace) "
            "WHERE m.role = 'assistant' "
            "RETURN m.role AS role, m.content AS content, t.id AS trace_id, t.route AS mode, "
            "t.feedback AS feedback, t.duration_ms AS duration_ms ORDER BY m.position",
            conversation=self.conversation_id,
        )

    def history(self) -> list[dict[str, str]]:
        rows = self._read(
            "MATCH (:User {id: $user})-[:HAS_CONVERSATION]->(:Conversation {id: $conversation})"
            "-[:HAS_MESSAGE]->(m:Message) "
            "RETURN m.role AS role, m.content AS content ORDER BY m.position DESC LIMIT $limit",
            conversation=self.conversation_id,
            limit=self.history_messages,
        )
        return rows[::-1]

    # ----------------------------------------------------------------- recall
    def recall(self, question: str) -> Recall:
        """Load the memories relevant to this message.

        Similarity is computed exactly over this user's own nodes instead of
        through a vector index: the set is small, and an index can't be
        limited to one user.
        """
        embedding = self._embed(question)
        preferences = self._read(
            "MATCH (:User {id: $user})-[:HAS_PREFERENCE]->(p:Preference) WHERE p.superseded_at IS NULL "
            "RETURN p.id AS id, 'preference' AS kind, p.text AS text, p.companies AS companies "
            "ORDER BY p.created_at DESC LIMIT $limit",
            limit=MAX_PREFERENCES,
        )
        facts = self._read(
            "MATCH (:User {id: $user})-[:HAS_FACT]->(f:Fact) WHERE f.superseded_at IS NULL "
            "WITH f, vector.similarity.cosine(f.embedding, $embedding) AS score "
            "RETURN f.id AS id, 'fact' AS kind, f.text AS text, f.companies AS companies "
            "ORDER BY score DESC LIMIT $limit",
            embedding=embedding,
            limit=MAX_FACTS,
        )
        return Recall(
            history=self.history(),
            long_term=[MemoryItem(**row) for row in preferences + facts],
        )

    def earlier_turns(self) -> list[dict[str, Any]]:
        """Questions and answers from the user's other conversations, oldest first.

        Not part of recall(): they are read only when the user asks about them,
        so that a new conversation really starts with an empty short-term memory.
        """
        rows = self._read(
            "MATCH (:User {id: $user})-[:HAS_CONVERSATION]->(c:Conversation)-[:HAS_MESSAGE]->(:Message)"
            "-[:TRIGGERED]->(t:ReasoningTrace) WHERE c.id <> $conversation AND t.answer IS NOT NULL "
            "RETURN t.question AS question, left(t.answer, 400) AS answer, "
            "toString(date(t.created_at)) AS date ORDER BY t.created_at DESC LIMIT $limit",
            conversation=self.conversation_id,
            limit=MAX_EARLIER_TURNS,
        )
        return rows[::-1]

    def similar_queries(self, question: str) -> list[dict[str, Any]]:
        """Reasoning memory: Cypher that worked for similar questions.

        Only the method is reused, never the old answer, so the result always
        comes from the current graph. Queries whose answer was marked wrong
        (/bad) or that found nothing are left out.
        """
        rows = self._read(
            "MATCH (:User {id: $user})-[:HAS_CONVERSATION]->()-[:HAS_MESSAGE]->(:Message)"
            "-[:TRIGGERED]->(t:ReasoningTrace) "
            "WHERE t.success AND t.cypher IS NOT NULL "
            "WITH t, vector.similarity.cosine(t.embedding, $embedding) AS score WHERE score >= $threshold "
            # Grouped by query text: one /bad rules out every copy of that query.
            "WITH t.cypher AS cypher, max(score) AS score, "
            "     head(collect(t.standalone_question)) AS question, "
            "     collect(t.feedback) AS feedback "
            "WHERE NOT 'bad' IN feedback "
            "RETURN question, cypher, score ORDER BY score DESC LIMIT $limit",
            embedding=self._embed(question),
            threshold=SIMILAR_QUESTION_THRESHOLD,
            limit=MAX_PAST_QUERIES,
        )
        return rows

    # ------------------------------------------------------------------- save
    def save_turn(self, turn: Turn) -> str:
        """Write the messages, new long-term memories and the trace atomically."""
        trace_id = str(uuid4())
        memories = [
            {
                "id": str(uuid4()),
                "kind": m.kind,
                "text": m.text,
                "companies": m.companies,
                "replaces": m.replaces,
                "embedding": self._embed(m.text),
            }
            for m in turn.new_memories
        ]
        trace = {
            "id": trace_id,
            "question": turn.question,
            "standalone_question": turn.standalone_question,
            "answer": turn.answer,
            "route": turn.route,
            "routed_by": turn.routed_by,
            "cypher": turn.cypher,
            "success": turn.success,
            "duration_ms": turn.duration_ms,
            "companies": turn.companies,
            "embedding": self._embed(turn.standalone_question),
        }
        with self.driver.session(database=self.db) as session:
            session.execute_write(self._save, turn, trace, memories)
        return trace_id

    def _save(self, tx: neo4j.ManagedTransaction, turn: Turn, trace: dict, memories: list[dict]) -> None:
        user_message = str(uuid4())
        messages = [{"id": user_message, "role": "user", "content": turn.question}]
        if turn.answer is not None:
            messages.append({"id": str(uuid4()), "role": "assistant", "content": turn.answer})

        # Short-term: append to the conversation.
        tx.run(
            """
            MERGE (u:User {id: $user}) ON CREATE SET u:__Memory__, u.created_at = datetime()
            MERGE (c:Conversation {id: $conversation})
              ON CREATE SET c:__Memory__, c.created_at = datetime(), c.title = left($question, 80)
            SET c.updated_at = datetime()
            MERGE (u)-[:HAS_CONVERSATION]->(c)
            """,
            user=self.user_id, conversation=self.conversation_id, question=turn.question,
        ).consume()
        for message in messages:
            tx.run(
                """
                MATCH (c:Conversation {id: $conversation})
                OPTIONAL MATCH (c)-[:HAS_MESSAGE]->(previous:Message)
                WITH c, previous ORDER BY previous.position DESC LIMIT 1
                CREATE (c)-[:HAS_MESSAGE]->(m:Message:__Memory__ {
                    id: $id, role: $role, content: $content, created_at: datetime(),
                    position: coalesce(previous.position, 0) + 1})
                FOREACH (p IN CASE WHEN previous IS NULL THEN [] ELSE [previous] END |
                    CREATE (p)-[:NEXT_MESSAGE]->(m))
                """,
                conversation=self.conversation_id, **message,
            ).consume()

        # Long-term: add, supersede, forget.
        for memory in memories:
            label, rel = KIND_LABELS[memory["kind"]]
            tx.run(
                f"""
                MATCH (u:User {{id: $user}}), (source:Message {{id: $message}})
                CREATE (u)-[:{rel}]->(new:{label}:__Memory__ {{
                    id: $id, text: $text, companies: $companies,
                    embedding: $embedding, created_at: datetime()}})
                CREATE (new)-[:LEARNED_FROM]->(source)
                WITH u, new
                MATCH (u)-[:HAS_FACT|HAS_PREFERENCE]->(old) WHERE old.id IN $replaces
                SET old.superseded_at = datetime()
                MERGE (new)-[:SUPERSEDES]->(old)
                """,
                user=self.user_id, message=user_message,
                **{k: v for k, v in memory.items() if k != "kind"},
            ).consume()
        if turn.forget:
            self._forget(tx, turn.forget)

        # Reasoning: the trace and its steps.
        tx.run(
            "MATCH (m:Message {id: $message}) "
            "CREATE (m)-[:TRIGGERED]->(t:ReasoningTrace:__Memory__ {created_at: datetime()}) SET t += $trace",
            message=user_message, trace=trace,
        ).consume()
        steps = [
            {
                "number": n, "action": s.action, "tool": s.tool, "input": s.input, "status": s.status,
                "observation": s.observation, "sources": s.sources, "chunks": s.chunks,
            }
            for n, s in enumerate(turn.steps, start=1)
        ]
        tx.run(
            """
            MATCH (t:ReasoningTrace {id: $trace})
            UNWIND $steps AS step
            CREATE (t)-[:HAS_STEP]->(s:ReasoningStep:__Memory__ {
                number: step.number, action: step.action, tool: step.tool, input: step.input,
                status: step.status, observation: step.observation, sources: step.sources})
            WITH s, step
            UNWIND step.chunks AS hit
            MATCH (chunk:Chunk) WHERE elementId(chunk) = hit.id
            MERGE (s)-[r:RETRIEVED]->(chunk) SET r.score = hit.score
            """,
            trace=trace["id"], steps=steps,
        ).consume()
        tx.run(
            "MATCH (t:ReasoningTrace {id: $trace})-[:HAS_STEP]->(a), (t)-[:HAS_STEP]->(b) "
            "WHERE b.number = a.number + 1 CREATE (a)-[:NEXT_STEP]->(b)",
            trace=trace["id"],
        ).consume()
        tx.run(LINK_TO_COMPANIES, ids=[trace["id"]] + [m["id"] for m in memories]).consume()

    # ------------------------------------------------------- manage and show
    def _forget(self, tx: neo4j.ManagedTransaction, ids: list[str]) -> int:
        """Delete memories for good, including older versions they replaced."""
        record = tx.run(
            """
            MATCH (:User {id: $user})-[:HAS_FACT|HAS_PREFERENCE]->(m) WHERE m.id IN $ids
            OPTIONAL MATCH (m)-[:SUPERSEDES*1..]->(old)
            WITH collect(DISTINCT m) + collect(DISTINCT old) AS nodes
            UNWIND nodes AS n
            WITH DISTINCT n DETACH DELETE n
            RETURN count(*) AS deleted
            """,
            user=self.user_id, ids=ids,
        ).single()
        return record["deleted"] if record else 0

    def forget(self, ids: list[str]) -> int:
        with self.driver.session(database=self.db) as session:
            return session.execute_write(self._forget, ids)

    def long_term(self) -> list[MemoryItem]:
        rows = self._read(
            "MATCH (:User {id: $user})-[r:HAS_FACT|HAS_PREFERENCE]->(m) WHERE m.superseded_at IS NULL "
            "RETURN m.id AS id, CASE type(r) WHEN 'HAS_FACT' THEN 'fact' ELSE 'preference' END AS kind, "
            "m.text AS text, m.companies AS companies ORDER BY m.created_at"
        )
        return [MemoryItem(**row) for row in rows]

    def set_feedback(self, trace_id: str, feedback: str | None) -> bool:
        """Rate an answer 'good' or 'bad'; None removes the rating."""
        return bool(self._write(
            "MATCH (:User {id: $user})-[:HAS_CONVERSATION]->()-[:HAS_MESSAGE]->()"
            "-[:TRIGGERED]->(t:ReasoningTrace {id: $trace}) "
            "SET t.feedback = $feedback RETURN t.id AS id",
            trace=trace_id, feedback=feedback,
        ))

    def trace_passages(self, trace_id: str) -> list[dict[str, Any]]:
        """The 10-K passages an answer was based on (gone after `ingest --reset`)."""
        return self._read(
            "MATCH (:User {id: $user})-[:HAS_CONVERSATION]->()-[:HAS_MESSAGE]->()"
            "-[:TRIGGERED]->(:ReasoningTrace {id: $trace})-[:HAS_STEP]->()-[r:RETRIEVED]->(c:Chunk) "
            "OPTIONAL MATCH (c)-[:FROM_DOCUMENT]->(d:Document) "
            "RETURN c.text AS text, r.score AS score, d.name AS source, c.company AS filer "
            "ORDER BY score DESC",
            trace=trace_id,
        )

    def trace(self, trace_id: str | None = None) -> dict[str, Any] | None:
        """One trace with its steps; the user's latest when no id is given."""
        rows = self._read(
            """
            MATCH (:User {id: $user})-[:HAS_CONVERSATION]->()-[:HAS_MESSAGE]->()-[:TRIGGERED]->(t:ReasoningTrace)
            WHERE $trace IS NULL OR t.id = $trace
            WITH t ORDER BY t.created_at DESC LIMIT 1
            MATCH (t)-[:HAS_STEP]->(s)
            WITH t, s, COUNT { (s)-[:RETRIEVED]->(:Chunk) } AS chunks ORDER BY s.number
            RETURN t {.question, .standalone_question, .answer, .route, .routed_by, .success,
                      .duration_ms, .feedback, .companies, .cypher} AS trace,
                   collect(s {.number, .action, .tool, .input, .status, .observation, .sources,
                              chunks: chunks}) AS steps
            """,
            trace=trace_id,
        )
        return {**rows[0]["trace"], "steps": rows[0]["steps"]} if rows else None

    def recent_traces(self, limit: int = 10) -> list[dict[str, Any]]:
        return self._read(
            "MATCH (:User {id: $user})-[:HAS_CONVERSATION]->()-[:HAS_MESSAGE]->()-[:TRIGGERED]->(t:ReasoningTrace) "
            "RETURN t.id AS id, t.question AS question, t.route AS route, t.success AS success, "
            "toString(t.created_at) AS created_at, "
            "t.feedback AS feedback, t.duration_ms AS duration_ms ORDER BY t.created_at DESC LIMIT $limit",
            limit=limit,
        )

    def counts(self) -> dict[str, int]:
        rows = self._read(
            """
            OPTIONAL MATCH (u:User {id: $user})
            RETURN COUNT { (u)-[:HAS_CONVERSATION]->() } AS conversations,
                   COUNT { (u)-[:HAS_CONVERSATION]->()-[:HAS_MESSAGE]->() } AS messages,
                   COUNT { (u)-[:HAS_FACT|HAS_PREFERENCE]->(m) WHERE m.superseded_at IS NULL } AS long_term,
                   COUNT { (u)-[:HAS_CONVERSATION]->()-[:HAS_MESSAGE]->()-[:TRIGGERED]->() } AS traces
            """
        )
        return rows[0]

    def clear(self) -> int:
        """Delete everything remembered about this user."""
        rows = self._write(
            """
            MATCH (u:User {id: $user})
            OPTIONAL MATCH (u)-[:HAS_CONVERSATION|HAS_FACT|HAS_PREFERENCE|HAS_MESSAGE|TRIGGERED|HAS_STEP*1..4]->(n)
            WITH u, collect(DISTINCT n) AS nodes
            UNWIND nodes + [u] AS n
            DETACH DELETE n
            RETURN count(*) AS deleted
            """
        )
        self.new_conversation()
        return rows[0]["deleted"] if rows else 0


# Company names are also stored on the memory node, so the links can be rebuilt
# after `ingest --reset` or a CSV reload has replaced the Company nodes.
LINK_TO_COMPANIES = """
MATCH (n:__Memory__) WHERE n.companies IS NOT NULL AND ($ids IS NULL OR n.id IN $ids)
UNWIND n.companies AS name
MATCH (c:Company {name: name})
MERGE (n)-[:ABOUT]->(c)
"""


def relink_memories(driver: neo4j.Driver, settings: Settings) -> None:
    driver.execute_query(LINK_TO_COMPANIES, ids=None, database_=settings.neo4j_database)


# -------------------------------------------------------------------- prompts
def format_history(history: list[dict[str, str]], max_chars: int = 800) -> str:
    lines = []
    for m in history:
        text = m["content"]
        lines.append(f"{m['role']}: {text[:max_chars]}{'...' if len(text) > max_chars else ''}")
    return "\n".join(lines) or "(none)"


def parse_json_object(reply: str) -> dict[str, Any]:
    """The JSON object in an LLM reply, ignoring any markdown fence around it."""
    start, end = reply.find("{"), reply.rfind("}")
    if start < 0 or end < start:
        raise ValueError("no JSON object in the reply")
    data = json.loads(reply[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("the reply is not a JSON object")
    return data
