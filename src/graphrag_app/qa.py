"""Question answering: understand the message, retrieve context, generate the answer.

With memory, one Gemini call (`understand`) replaces the plain router. It
  - resolves follow-ups and personal references using memory ("What are its
    risks?" -> "What are NVIDIA's risks?"), so retrieval gets a full question,
  - picks the route: text2cypher, hybrid, memory (no document lookup), or
    clarify (the message can't be understood without knowing more), and
  - spots what the user says about themselves that is worth remembering.
After the answer, the whole turn is written to Neo4j (see memory.py).
"""

from __future__ import annotations

import copy
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import neo4j
from neo4j_graphrag.generation import GraphRAG, RagTemplate
from neo4j_graphrag.message_history import InMemoryMessageHistory
from neo4j_graphrag.types import RetrieverResult

from .clients import create_embedder, create_llm
from .companies import load_registry
from .config import Settings
from .memory import (
    MemoryItem,
    MemoryStore,
    NewMemory,
    Recall,
    Step,
    Turn,
    format_history,
    parse_json_object,
)
from .retrievers import MODES, TEXT2CYPHER_EXAMPLES, build_retriever

ANSWER_INSTRUCTIONS = (
    "You are a precise analyst answering questions from a knowledge graph built "
    "from the user's documents. Use only the provided context: passages, "
    "knowledge-graph facts written as 'A -[RELATIONSHIP {properties}]-> B', or "
    "rows returned by a Cypher query (the query shows how the rows relate to "
    "the question: trust its MATCH and WHERE clauses). Holdings values are in US "
    "dollars. If the context answers only part of the question, give what it "
    "supports and say what is missing; if it contains nothing relevant, say you "
    "don't know rather than guessing. Be concise; when the "
    "context names source documents, cite them in square brackets."
)

ROUTER_PROMPT = """You route questions about a knowledge graph built from companies' SEC 10-K
annual reports (risk factors, financial metrics, products, executives, stock,
transactions) combined with institutional holdings data (which asset managers
own how many shares of which company).

Reply with exactly one word:
- text2cypher: the question asks for structured facts the graph can compute:
  counting, listing, ranking, filtering, totals, holdings and share amounts, or
  chaining relationships (e.g. "which asset managers own NVIDIA", "list the risk
  factors of Apple", "which companies share a risk", "what does BlackRock own").
- hybrid: the question asks for explanation, description, reasons, strategy or
  anything that needs the original text (e.g. "how does Amazon describe its
  competition", "why is PG&E exposed to wildfire liabilities").

Question: {question}
Answer:"""

UNDERSTAND_INSTRUCTIONS = """You prepare messages for a question-answering system. Its knowledge graph is built
from companies' SEC 10-K annual reports (risk factors, financial metrics, products, executives, stock,
transactions) and institutional holdings (which asset managers own how many shares of which company).

You get the user's latest message and what the system remembers. Reply with one JSON object only:
{"standalone_question": "...", "route": "...", "remember": [...], "forget": [...]}

standalone_question: the latest message rewritten so it can be understood alone, writing out the company names.
- "it", "they", "those", "and for ...?" and similar refer to the current conversation only. Never resolve them
  with what is remembered about the user.
- "my companies", "the companies I cover" and similar refer to what is remembered about the user.
Do not add anything that was not asked. If it is already clear, or can't be resolved, copy it unchanged.

route: exactly one of
- "text2cypher": structured facts the graph can compute: counting, listing, ranking, filtering, totals, holdings,
  or chaining relationships ("which asset managers own NVIDIA", "which companies share a risk").
- "hybrid": explanation, description or reasons that need the original report text ("why is PG&E exposed to
  wildfire liabilities").
- "memory": no company data is needed: the user only tells something about themselves, greets, or asks about
  themselves or about this conversation ("what do you know about me", "what did I just ask").
- "history": the user explicitly asks about earlier questions or conversations ("what did I ask earlier",
  "what did we discuss last time").
- "clarify": the message refers to something ("it", "they", "that company") that the current conversation does
  not contain, or to the user's companies when none are remembered, so it can't be answered yet.
If the message both states something personal and asks about companies, choose text2cypher or hybrid.

remember: lasting information the user states about themselves in the latest message that would help in future
conversations. Each entry: {"kind": "fact" or "preference", "text": "...", "replaces": ["M1"]}.
- "fact": who they are, their role, which companies they follow or hold. "preference": how they want answers.
- One short sentence per entry, starting with "The user".
- "replaces": labels of memories in the list that the new entry makes outdated; otherwise [].
- Only what the user states. Never store questions, guesses, facts about companies, passwords or keys, or
  anything already in the list. Usually this is [].

forget: labels of memories the user explicitly asks to forget in the latest message. Usually [].
"""

# Goes into the answer prompt, next to the retrieved context.
MEMORY_RULES = (
    "Use this only to understand the user and to follow their preferences for the form of the answer. "
    "It is not evidence about companies: facts about companies must come from the context."
)

MEMORY_ANSWER_INSTRUCTIONS = (
    "You are the assistant of a knowledge graph about companies' 10-K reports and holdings. This message needs "
    "no document lookup. Answer from the memory below only. If the user told you something, confirm briefly what "
    "was saved; never claim to have saved or forgotten anything that is not listed under 'Saved now' or "
    "'Forgotten now'. If the memory does not contain the answer, say so. Be concise."
)

CLARIFY_ANSWER = (
    "Which company or topic do you mean? This conversation doesn't make it clear, "
    "so I'd rather ask than guess."
)

ANSWER_TEMPLATE = """Context:
{context}

Memory about the user and the conversation:
{examples}

Question:
{query_text}

Answer:
"""

NO_CONTEXT = "__NO_CONTEXT__"
ROUTES = ("text2cypher", "hybrid", "memory", "clarify")


@dataclass
class Answer:
    question: str
    answer: str
    mode: str
    routed_by: str  # "user", "router" or "fallback"
    retriever_result: RetrieverResult | None
    notes: list[str] = field(default_factory=list)
    standalone_question: str = ""
    remembered: list[NewMemory] = field(default_factory=list)
    forgotten: list[MemoryItem] = field(default_factory=list)
    trace_id: str | None = None
    steps: list[Step] = field(default_factory=list)
    duration_ms: int = 0

    @property
    def cypher(self) -> str | None:
        if self.retriever_result and self.retriever_result.metadata:
            return self.retriever_result.metadata.get("cypher")
        return None


class StepLog(list):
    """The recorded steps; tells `on_step` about each one as it is added."""

    def __init__(self, on_step: Callable[[Step], None] | None = None) -> None:
        super().__init__()
        self._on_step = on_step

    def append(self, step: Step) -> None:
        super().append(step)
        if self._on_step:
            self._on_step(step)


@dataclass
class Plan:
    """What `understand` decided about a message."""

    question: str
    route: str | None = None  # None: Gemini's reply was unusable, use the plain router
    about_history: bool = False  # the user asks about earlier conversations
    remember: list[NewMemory] = field(default_factory=list)
    forget: list[MemoryItem] = field(default_factory=list)


def format_memory(recall: Recall, plan: Plan) -> str:
    """Memory as text for the answer prompt."""
    outdated = {i for m in plan.remember for i in m.replaces} | {m.id for m in plan.forget}
    known = [m.text for m in recall.long_term if m.id not in outdated] + [m.text for m in plan.remember]
    return (
        f"{MEMORY_RULES}\nAbout the user:\n"
        + ("\n".join(f"- {text}" for text in known) or "(nothing yet)")
        + f"\nConversation so far:\n{format_history(recall.history)}"
    )


class GraphRAGEngine:
    def __init__(
        self, driver: neo4j.Driver, settings: Settings, *, use_memory: bool = False
    ) -> None:
        self.settings = settings
        # Same registry as ingestion: lets us spot company names in questions.
        self.registry = load_registry(settings.filings_csv, settings.holdings_csv)
        self.llm = create_llm(settings)
        embedder = create_embedder(settings)
        self.memory = MemoryStore(driver, settings, embedder) if use_memory else None
        if self.memory:
            self.memory.setup()
            # The library's `examples` slot carries the memory text.
            prompt = RagTemplate(template=ANSWER_TEMPLATE, system_instructions=ANSWER_INSTRUCTIONS)
        else:
            prompt = RagTemplate(system_instructions=ANSWER_INSTRUCTIONS)
        # One GraphRAG pipeline per retrieval mode, all sharing the same LLM
        # (and therefore the same rate-limit pacer).
        self.pipelines = {
            mode: GraphRAG(
                retriever=build_retriever(mode, driver, self.llm, embedder, settings),
                llm=self.llm,
                prompt_template=prompt,
            )
            for mode in MODES
        }

    def with_memory(self, memory: MemoryStore | None) -> GraphRAGEngine:
        """The same engine (shared LLM, pacing and retrievers) with another memory.

        A MemoryStore holds one user's current conversation, so a server that
        handles several users at once needs one per request.
        """
        engine = copy.copy(self)
        engine.memory = memory
        return engine

    def route(self, question: str) -> str:
        reply = self.llm.invoke(ROUTER_PROMPT.format(question=question)).content
        return "text2cypher" if "text2cypher" in reply.strip().lower() else "hybrid"

    def understand(self, message: str, recall: Recall) -> Plan:
        labels = {f"M{n}": item for n, item in enumerate(recall.long_term, start=1)}
        prompt = (
            "Remembered about the user:\n"
            + ("\n".join(f"{label} ({m.kind}): {m.text}" for label, m in labels.items()) or "(nothing)")
            + f"\n\nCurrent conversation:\n{format_history(recall.history)}"
            + f"\n\nLatest message:\n{message}\n\nJSON:"
        )
        reply = self.llm.invoke(prompt, system_instruction=UNDERSTAND_INSTRUCTIONS).content
        try:
            data = parse_json_object(reply)
        except ValueError:
            return Plan(question=message)

        known = {" ".join(m.text.lower().split()) for m in recall.long_term}
        remember = []
        for entry in data.get("remember") or []:
            if not isinstance(entry, dict) or entry.get("kind") not in ("fact", "preference"):
                continue
            text = str(entry.get("text") or "").strip()
            if not text or " ".join(text.lower().split()) in known:
                continue
            remember.append(
                NewMemory(
                    kind=entry["kind"],
                    text=text,
                    companies=self.registry.find_in_text(text),
                    replaces=[labels[x].id for x in entry.get("replaces") or [] if x in labels],
                )
            )
        route = data.get("route")
        about_history = route == "history"
        if about_history:
            route = "memory"
        if route == "clarify":
            data["standalone_question"] = message  # don't record a guess
        return Plan(
            question=str(data.get("standalone_question") or "").strip() or message,
            route=route if route in ROUTES else None,
            about_history=about_history,
            remember=remember,
            forget=[labels[x] for x in data.get("forget") or [] if x in labels],
        )

    def _answer_from_memory(self, message: str, recall: Recall, plan: Plan) -> str:
        if plan.about_history:
            turns = self.memory.earlier_turns()
            if not turns and not recall.history:
                return "You haven't asked anything before this, or the memory was cleared."
            earlier = "\n".join(
                f"- {t['date']}: asked: {t['question']} | answered: {t['answer']}" for t in turns
            ) or "(there are no earlier conversations)"
        else:
            earlier = "(not loaded: the user did not ask about them)"
        saved = "\n".join(f"- {m.text}" for m in plan.remember)
        forgotten = "\n".join(f"- {m.text}" for m in plan.forget)
        prompt = "\n\n".join([
            format_memory(recall, plan),
            f"Earlier conversations:\n{earlier}",
            f"Saved now:\n{saved or '(nothing)'}",
            f"Forgotten now:\n{forgotten or '(nothing)'}",
            f"Message:\n{message}\n\nAnswer:",
        ])
        return self.llm.invoke(prompt, system_instruction=MEMORY_ANSWER_INSTRUCTIONS).content

    def _search(
        self,
        mode: str,
        question: str,
        top_k: int,
        history: InMemoryMessageHistory | None,
        notes: list[str],
        steps: list[Step],
        memory_text: str = "",
    ) -> tuple[str, object]:
        """Run one retrieval + generation. Returns (mode actually used, result).

        If the question names companies, chunk-based modes search only those
        companies' 10-K chunks (Chunk.company). Hybrid search can't pre-filter,
        so it becomes filtered graph search for that question. If the filter
        finds nothing, search again without it.
        """
        def run(run_mode: str, config: dict):
            try:
                result = self.pipelines[run_mode].search(
                    query_text=question,
                    message_history=history,
                    examples=memory_text,
                    retriever_config=config,
                    return_context=True,
                    response_fallback=NO_CONTEXT,  # no LLM call when nothing is found
                )
            except Exception as exc:
                steps.append(
                    Step("retrieve", run_mode, question, "error", f"{type(exc).__name__}: {exc}"[:500])
                )
                raise
            steps.append(_retrieval_step(run_mode, question, result))
            return result

        if mode == "text2cypher":
            config: dict = {}
            past = self.memory.similar_queries(question) if self.memory else []
            if past:
                # Reasoning memory: show Gemini the Cypher that worked before.
                examples = TEXT2CYPHER_EXAMPLES + [
                    f"USER INPUT: '{p['question']}' QUERY: {p['cypher']}" for p in past
                ]
                config["prompt_params"] = {"examples": "\n".join(examples)}
                steps.append(Step(
                    "recall", "reasoning memory", question,
                    observation="Gave Gemini the Cypher of: " + "; ".join(p["question"] for p in past),
                ))
                notes.append(
                    f"Reasoning memory: gave Gemini the Cypher of {len(past)} similar earlier question(s)."
                )
            return mode, run(mode, config)

        companies = self.registry.find_in_text(question)
        if companies:
            filtered_mode = "graph" if mode == "hybrid" else mode
            result = run(
                filtered_mode,
                {"top_k": top_k, "filters": {"company": {"$in": companies}}},
            )
            if result.answer != NO_CONTEXT:
                notes.append(
                    f"Searched only the 10-K text of: {', '.join(companies)}"
                    + (" (hybrid search can't filter, so graph search was used)" if filtered_mode != mode else "")
                )
                return filtered_mode, result
            notes.append(f"No chunks tagged with {', '.join(companies)}; searched all documents.")
        return mode, run(mode, {"top_k": top_k})

    def ask(
        self,
        question: str,
        mode: str = "auto",
        top_k: int = 5,
        history: InMemoryMessageHistory | None = None,
        on_step: Callable[[Step], None] | None = None,
    ) -> Answer:
        """Answer a message. `history` is only used when memory is off.

        `on_step` is called after each step, to show progress.
        """
        if mode != "auto" and mode not in MODES:
            raise ValueError(f"Unknown mode {mode!r}; choose auto or one of {', '.join(MODES)}")
        started = time.monotonic()
        notes: list[str] = []
        steps = StepLog(on_step)
        recall, plan = Recall(), Plan(question=question)
        if self.memory:
            history = None  # the conversation comes from Neo4j instead
            recall = self.memory.recall(question)
            plan = self.understand(question, recall)

        routed_by = "user"
        if mode == "auto":
            mode = plan.route or self.route(plan.question)
            routed_by = "router"
        steps.append(Step(
            "understand", "gemini", question,
            observation=f"Question: {plan.question} | route: {mode} ({routed_by}) | recalled "
            f"{len(recall.long_term)} long-term memories, {len(recall.history)} messages",
        ))

        retriever_result = None
        try:
            if mode == "clarify":
                answer_text = CLARIFY_ANSWER
            elif mode == "memory":
                answer_text = self._answer_from_memory(question, recall, plan)
            else:
                memory_text = format_memory(recall, plan) if self.memory else ""
                mode, routed_by, result = self._retrieve_and_answer(
                    plan.question, mode, routed_by, top_k, history, notes, steps, memory_text
                )
                answer_text, retriever_result = result.answer, result.retriever_result
        except Exception as exc:
            if steps[-1].status != "error":
                steps.append(
                    Step("answer", "gemini", status="error", observation=f"{type(exc).__name__}: {exc}"[:500])
                )
            # Record the failure too: the trace shows what went wrong.
            self._save(question, plan, None, mode, routed_by, None, False, started, steps, notes)
            raise

        found = answer_text != NO_CONTEXT
        if not found:
            answer_text = "I couldn't find anything relevant in the knowledge graph. Have you run `python main.py ingest`?"
        steps.append(Step("answer", "gemini", status="ok" if found else "empty", observation=answer_text[:500]))

        if history is not None:
            history.add_message({"role": "user", "content": question})
            history.add_message({"role": "assistant", "content": answer_text})

        trace_id = self._save(
            question, plan, answer_text, mode, routed_by, retriever_result,
            found and not _is_refusal(answer_text), started, steps, notes,
        )
        return Answer(
            question=question,
            answer=answer_text,
            mode=mode,
            routed_by=routed_by,
            retriever_result=retriever_result,
            notes=notes,
            standalone_question=plan.question,
            remembered=plan.remember if trace_id else [],
            forgotten=plan.forget if trace_id else [],
            trace_id=trace_id,
            steps=list(steps),
            duration_ms=int((time.monotonic() - started) * 1000),
        )

    def _save(
        self,
        question: str,
        plan: Plan,
        answer: str | None,
        mode: str,
        routed_by: str,
        retriever_result: RetrieverResult | None,
        success: bool,
        started: float,
        steps: list[Step],
        notes: list[str],
    ) -> str | None:
        """Write the turn to memory. Returns the trace id, or None if nothing was saved."""
        if not self.memory:
            return None
        try:
            return self.memory.save_turn(Turn(
                question=question,
                standalone_question=plan.question,
                answer=answer,
                route=mode,
                routed_by=routed_by,
                cypher=(retriever_result.metadata or {}).get("cypher") if retriever_result else None,
                success=success,
                duration_ms=int((time.monotonic() - started) * 1000),
                companies=self.registry.find_in_text(plan.question),
                steps=steps,
                new_memories=plan.remember,
                forget=[m.id for m in plan.forget],
            ))
        except Exception as exc:  # an answer is still useful without its memory
            notes.append(f"This turn could not be saved to memory ({type(exc).__name__}: {exc}).")
            return None

    def _retrieve_and_answer(
        self,
        question: str,
        mode: str,
        routed_by: str,
        top_k: int,
        history: InMemoryMessageHistory | None,
        notes: list[str],
        steps: list[Step],
        memory_text: str,
    ) -> tuple[str, str, object]:
        """Returns (mode used, routed_by, result); falls back from text2cypher to hybrid."""
        try:
            mode, result = self._search(mode, question, top_k, history, notes, steps, memory_text)
        except Exception as exc:
            if mode != "text2cypher":
                raise
            # Generated Cypher can be invalid; fall back to graph-enhanced search.
            notes.append(f"Text2Cypher failed ({type(exc).__name__}); fell back to hybrid search.")
            result = None

        if mode == "text2cypher" and (result is None or result.answer == NO_CONTEXT):
            if result is not None:
                notes.append("The generated Cypher query returned no rows; fell back to hybrid search.")
            routed_by = "fallback"
            mode, result = self._search("hybrid", question, top_k, history, notes, steps, memory_text)
        return mode, routed_by, result


def _is_refusal(answer: str) -> bool:
    """A short "I don't know": its Cypher should not be reused as a good example."""
    start = answer.lower().replace("’", "'")[:120]
    return any(phrase in start for phrase in ("don't know", "do not know", "cannot answer", "can't answer"))


def _retrieval_step(mode: str, question: str, result) -> Step:
    retrieved = result.retriever_result
    items = retrieved.items if retrieved else []
    if mode == "text2cypher":
        cypher = (retrieved.metadata or {}).get("cypher") if retrieved else None
        count = max(0, len(items) - 1)  # the first item is the query itself
        return Step("retrieve", mode, cypher or question, "ok" if count else "empty", f"{count} rows")
    chunks = [
        {"id": i.metadata["chunk_id"], "score": i.metadata.get("score")}
        for i in items if i.metadata and i.metadata.get("chunk_id")
    ]
    sources = sorted({i.metadata["source"] for i in items if i.metadata and i.metadata.get("source")})
    return Step(
        "retrieve", mode, question, "ok" if items else "empty", f"{len(items)} passages",
        sources=sources, chunks=chunks,
    )
