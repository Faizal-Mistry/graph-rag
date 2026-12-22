"""Command-line interface: python main.py <command> ..."""

from __future__ import annotations

import argparse
import dataclasses
import logging
import sys
from pathlib import Path

from rich.console import Console
from rich.markdown import Markdown
from rich.markup import escape
from rich.text import Text
from rich.panel import Panel
from rich.table import Table

from .config import ConfigError, Settings, get_settings
from .retrievers import MODES

console = Console()


# --------------------------------------------------------------------- check
def cmd_check(settings: Settings, args: argparse.Namespace) -> int:
    from google import genai

    from .clients import create_driver, create_embedder, create_llm

    ok = True

    console.print(f"Neo4j  : connecting to [bold]{settings.neo4j_uri}[/] ...")
    try:
        with create_driver(settings) as driver:
            driver.verify_connectivity()
            records, _, _ = driver.execute_query(
                "CALL dbms.components() YIELD name, versions, edition "
                "RETURN name, versions[0] AS version, edition",
                database_=settings.neo4j_database,
            )
            r = records[0]
            console.print(f"         [green]OK[/] {r['name']} {r['version']} ({r['edition']})")
    except Exception as exc:
        ok = False
        console.print(f"         [red]FAILED[/] {exc}")

    console.print(f"Gemini : chat model [bold]{settings.llm_model}[/] ...")
    try:
        reply = create_llm(settings).invoke("Reply with the single word: pong").content
        console.print(f"         [green]OK[/] replied {reply.strip()!r}")
    except Exception as exc:
        ok = False
        console.print(f"         [red]FAILED[/] {exc}")

    console.print(f"Gemini : embedding model [bold]{settings.embedding_model}[/] ...")
    try:
        vector = create_embedder(settings).embed_query("hello graph")
        console.print(f"         [green]OK[/] {len(vector)}-dimensional vector")
    except Exception as exc:
        ok = False
        console.print(f"         [red]FAILED[/] {exc}")

    if args.list_models or not ok:
        try:
            client = genai.Client(api_key=settings.google_api_key)
            names = sorted(
                m.name.removeprefix("models/")
                for m in client.models.list()
                if "gemini" in (m.name or "")
            )
            console.print("\nGemini models available to your key:")
            for name in names:
                console.print(f"  - {name}")
        except Exception as exc:
            console.print(f"[red]Could not list Gemini models:[/] {exc}")

    console.print("\n[bold green]All checks passed.[/]" if ok else "\n[bold red]Some checks failed.[/]")
    return 0 if ok else 1


# -------------------------------------------------------------------- ingest
def cmd_ingest(settings: Settings, args: argparse.Namespace) -> int:
    from .clients import create_driver
    from .ingest import ingest

    if args.reset and not args.yes:
        reply = input(
            f"This deletes all documents, entities and CSV data in database "
            f"'{settings.neo4j_database}' at {settings.neo4j_uri}. Agent memory is kept. Type 'yes' to continue: "
        )
        if reply.strip().lower() != "yes":
            console.print("Cancelled.")
            return 1

    with create_driver(settings) as driver:
        report = ingest(
            driver,
            settings,
            Path(args.path) if args.path else None,
            reset=args.reset,
            documents=not args.skip_pdfs,
            structured=not args.skip_csv,
        )
        console.print(
            f"\nDocuments ingested: {len(report.ingested)}   Skipped: {len(report.skipped)}   "
            f"Failed: {len(report.failed)}"
        )
        print_stats(driver, settings)
    return 1 if report.failed else 0


def cmd_load_csv(settings: Settings, args: argparse.Namespace) -> int:
    """Load only the CSV data (and re-link it to documents already ingested)."""
    from .clients import create_driver
    from .ingest import ingest

    with create_driver(settings) as driver:
        ingest(driver, settings, documents=False, structured=True)
        print_stats(driver, settings)
    return 0


def cmd_remove_csv_data(settings: Settings, args: argparse.Namespace) -> int:
    """Remove the CSV data (e.g. before importing it with Aura Data Importer)."""
    from .clients import create_driver
    from .structured import remove_structured_data

    if not args.yes:
        reply = input(
            "This deletes asset managers, OWNS and FILED relationships, CSV-only companies and "
            "documents, and CSV properties on companies. The document graph is kept. "
            "Type 'yes' to continue: "
        )
        if reply.strip().lower() != "yes":
            console.print("Cancelled.")
            return 1
    with create_driver(settings) as driver:
        for label, count in remove_structured_data(driver, settings):
            console.print(f"  removed {label}: {count}")
        print_stats(driver, settings)
    console.print(
        "Next: import the CSVs with Aura Data Importer, then run "
        "cypher/after_data_importer.cypher in the Aura Query tool."
    )
    return 0


# --------------------------------------------------------------------- stats
def print_stats(driver, settings: Settings) -> None:
    db = settings.neo4j_database
    labels, _, _ = driver.execute_query(
        """
        MATCH (n) WHERE NOT n:__Memory__
        UNWIND [l IN labels(n) WHERE NOT l STARTS WITH '__'] AS label
        RETURN label, count(*) AS count ORDER BY count DESC
        """,
        database_=db,
    )
    rels, _, _ = driver.execute_query(
        "MATCH (n)-[r]->() WHERE NOT n:__Memory__ RETURN type(r) AS type, count(*) AS count ORDER BY count DESC",
        database_=db,
    )
    table = Table(title="Knowledge graph contents")
    table.add_column("Node label")
    table.add_column("Count", justify="right")
    table.add_column("Relationship type")
    table.add_column("Count", justify="right")
    for i in range(max(len(labels), len(rels))):
        left = (labels[i]["label"], str(labels[i]["count"])) if i < len(labels) else ("", "")
        right = (rels[i]["type"], str(rels[i]["count"])) if i < len(rels) else ("", "")
        table.add_row(*left, *right)
    console.print(table)


def cmd_stats(settings: Settings, args: argparse.Namespace) -> int:
    from .clients import create_driver

    with create_driver(settings) as driver:
        print_stats(driver, settings)
        if args.entities:
            records, _, _ = driver.execute_query(
                """
                MATCH (e:__Entity__)
                OPTIONAL MATCH (e)-[r]-(:__Entity__)
                RETURN [l IN labels(e) WHERE NOT l STARTS WITH '__'][0] AS label,
                       e.name AS name, count(r) AS degree
                ORDER BY degree DESC, name LIMIT $limit
                """,
                limit=args.entities,
                database_=settings.neo4j_database,
            )
            table = Table(title=f"Top {args.entities} most connected entities")
            for col in ("Label", "Name", "Relationships"):
                table.add_column(col)
            for r in records:
                table.add_row(r["label"], r["name"], str(r["degree"]))
            console.print(table)
    return 0


# ------------------------------------------------------------------ ask/chat
def print_answer(result, show_context: bool) -> None:
    from .qa import Answer

    assert isinstance(result, Answer)
    how = {"user": "chosen by you", "router": "chosen by router", "fallback": "fallback"}[result.routed_by]
    console.print(
        Panel(Markdown(result.answer), title=f"Answer  [dim]({result.mode}, {how})[/]", border_style="green")
    )
    for note in result.notes:
        console.print(f"[yellow]note:[/] {escape(note)}")
    if result.cypher:
        console.print(Panel(Text(result.cypher), title="Generated Cypher", border_style="cyan"))

    items = result.retriever_result.items if result.retriever_result else []
    sources = sorted({i.metadata.get("source") for i in items if i.metadata and i.metadata.get("source")})
    if sources:
        console.print("[dim]Sources: " + escape(", ".join(sources)) + "[/]")

    if result.standalone_question and result.standalone_question != result.question:
        console.print(Text(f"Understood as: {result.standalone_question}"), style="dim")
    for memory in result.remembered:
        console.print(f"[magenta]remembered ({memory.kind}):[/] {escape(memory.text)}")
    for memory in result.forgotten:
        console.print(f"[magenta]forgotten:[/] {escape(memory.text)}")

    if show_context and items:
        for n, item in enumerate(items, start=1):
            score = (item.metadata or {}).get("score")
            title = f"Context {n}" + (f"  score={score:.3f}" if isinstance(score, float) else "")
            console.print(Panel(Text(str(item.content)), title=title, border_style="dim"))


def print_long_term(items) -> None:
    if not items:
        console.print("Nothing remembered about you yet.")
        return
    table = Table(title="Long-term memory")
    for col in ("#", "Kind", "Memory", "Linked companies"):
        table.add_column(col)
    for n, m in enumerate(items, start=1):
        table.add_row(str(n), m.kind, escape(m.text), escape(", ".join(m.companies)))
    console.print(table)


def print_trace(trace) -> None:
    if not trace:
        console.print("No reasoning recorded yet. Ask a question first.")
        return
    feedback = f"   feedback: {trace['feedback']}" if trace.get("feedback") else ""
    console.print(
        Panel(
            Text(
                f"Question: {trace['question']}\nUnderstood as: {trace['standalone_question']}\n"
                f"Route: {trace['route']} ({trace['routed_by']})   success: {trace['success']}   "
                f"{trace['duration_ms'] / 1000:.1f}s{feedback}"
            ),
            title="How the answer was produced",
            border_style="magenta",
        )
    )
    for s in trace["steps"]:
        console.print(f"[bold]{s['number']}. {s['action']}[/] with {s['tool']}: {s['status']}")
        if s["action"] == "retrieve":
            console.print(Text(s["input"] or ""), style="cyan")
        console.print(Text(s["observation"] or ""), style="dim")
        if s["sources"]:
            console.print(
                Text(f"Sources: {', '.join(s['sources'])} ({s['chunks']} linked passages)"), style="dim"
            )


def cmd_memory(settings: Settings, args: argparse.Namespace) -> int:
    from .clients import create_driver
    from .memory import MemoryStore

    with create_driver(settings) as driver:
        store = MemoryStore(driver, settings)
        store.setup()
        if args.action == "why":
            print_trace(store.trace())
            return 0
        counts = store.counts()
        if args.action == "clear":
            if not args.yes:
                reply = input(
                    f"This deletes all memory of user '{settings.memory_user}' "
                    f"({counts['messages']} messages, {counts['long_term']} long-term memories, "
                    f"{counts['traces']} reasoning traces). The documents are kept. "
                    "Type 'yes' to continue: "
                )
                if reply.strip().lower() != "yes":
                    console.print("Cancelled.")
                    return 1
            console.print(f"Deleted {store.clear()} memory nodes.")
            return 0
        console.print(
            f"Memory of user [bold]{escape(settings.memory_user)}[/]\n"
            f"  short-term: {counts['conversations']} conversations, {counts['messages']} messages\n"
            f"  long-term : {counts['long_term']} facts and preferences\n"
            f"  reasoning : {counts['traces']} traces"
        )
        print_long_term(store.long_term())
        traces = store.recent_traces()
        if traces:
            table = Table(title="Latest reasoning traces")
            for col in ("Question", "Route", "Success", "Feedback", "Seconds"):
                table.add_column(col)
            for t in traces:
                table.add_row(
                    escape(t["question"]), t["route"], "yes" if t["success"] else "no",
                    t["feedback"] or "", f"{t['duration_ms'] / 1000:.1f}",
                )
            console.print(table)
    return 0


def cmd_ask(settings: Settings, args: argparse.Namespace) -> int:
    from .clients import create_driver
    from .qa import GraphRAGEngine

    question = " ".join(args.question)
    with create_driver(settings) as driver:
        engine = GraphRAGEngine(driver, settings, use_memory=not args.no_memory)
        with console.status("Thinking..."):
            result = engine.ask(question, mode=args.mode, top_k=args.top_k)
        print_answer(result, args.show_context)
    return 0


def cmd_chat(settings: Settings, args: argparse.Namespace) -> int:
    from neo4j_graphrag.message_history import InMemoryMessageHistory

    from .clients import create_driver
    from .qa import GraphRAGEngine

    mode = args.mode
    show_context = args.show_context
    console.print(
        Panel(
            "Ask questions about your documents.\n"
            f"Commands: [bold]/mode[/] <auto|{'|'.join(MODES)}>, [bold]/context[/] (toggle context), "
            "[bold]/new[/] (start a new conversation), [bold]/exit[/]"
            + (
                "" if args.no_memory else
                "\nMemory: [bold]/memory[/] (what I remember about you), [bold]/forget[/] <number>, "
                "[bold]/why[/] (how the last answer was produced), [bold]/good[/] and [bold]/bad[/] (rate it)"
            ),
            title="GraphRAG chat",
        )
    )
    with create_driver(settings) as driver:
        engine = GraphRAGEngine(driver, settings, use_memory=not args.no_memory)
        memory = engine.memory
        history = None if memory else InMemoryMessageHistory()
        last_trace = None
        if memory:
            console.print(
                f"[dim]Memory of user '{escape(settings.memory_user)}': "
                f"{len(memory.long_term())} facts and preferences.[/]"
            )
            if args.resume:
                messages = memory.resume_latest()
                console.print(f"[dim]Resumed the last conversation ({len(messages)} recent messages).[/]")
                for m in messages[-4:]:
                    console.print(Text(f"  {m['role']}: {m['content'][:200]}"), style="dim")
        while True:
            try:
                question = console.input(f"\n[bold cyan]you ({mode})>[/] ").strip()
            except (EOFError, KeyboardInterrupt):
                console.print()
                break
            if not question:
                continue
            if question in ("/exit", "/quit"):
                break
            if question in ("/new", "/clear"):  # /clear: the former name
                if memory:
                    memory.new_conversation()
                    last_trace = None
                    console.print("Started a new conversation. Long-term and reasoning memory are kept.")
                else:
                    history = InMemoryMessageHistory()
                    console.print("Conversation cleared.")
                continue
            command, _, argument = question.partition(" ")
            if command in ("/memory", "/forget", "/why", "/good", "/bad"):
                if not memory:
                    console.print("Memory is off (--no-memory).")
                elif command == "/memory":
                    print_long_term(memory.long_term())
                elif command == "/forget":
                    items = memory.long_term()
                    number = argument.strip()
                    if number.isdigit() and 1 <= int(number) <= len(items):
                        item = items[int(number) - 1]
                        memory.forget([item.id])
                        console.print(f"[magenta]forgotten:[/] {escape(item.text)}")
                    else:
                        console.print("Usage: /forget <number shown by /memory>")
                elif not last_trace:
                    console.print("Ask a question first.")
                elif command == "/why":
                    print_trace(memory.trace(last_trace))
                else:
                    memory.set_feedback(last_trace, command[1:])
                    console.print(
                        "Thanks, noted." if command == "/good"
                        else "Noted. This query won't be reused for similar questions."
                    )
                continue
            if question == "/context":
                show_context = not show_context
                console.print(f"Show context: {show_context}")
                continue
            if question.startswith("/mode"):
                parts = question.split()
                if len(parts) == 2 and parts[1] in ("auto", *MODES):
                    mode = parts[1]
                else:
                    console.print(f"Usage: /mode <auto|{'|'.join(MODES)}>")
                continue
            try:
                with console.status("Thinking..."):
                    result = engine.ask(question, mode=mode, top_k=args.top_k, history=history)
                last_trace = result.trace_id
                print_answer(result, show_context)
            except Exception as exc:
                last_trace = None
                console.print(f"[red]Error:[/] {type(exc).__name__}: {exc}")
    return 0


def cmd_compare(settings: Settings, args: argparse.Namespace) -> int:
    """Answer the same question with every retrieval mode, side by side."""
    from .clients import create_driver
    from .qa import GraphRAGEngine

    question = " ".join(args.question)
    console.print(Panel(question, title="Question"))
    with create_driver(settings) as driver:
        engine = GraphRAGEngine(driver, settings)
        for mode in MODES:
            with console.status(f"{mode}..."):
                try:
                    result = engine.ask(question, mode=mode, top_k=args.top_k)
                except Exception as exc:
                    console.print(f"[red]{mode} failed:[/] {exc}")
                    continue
            print_answer(result, args.show_context)
    return 0


# -------------------------------------------------------------------- backup
def cmd_backup(settings: Settings, args: argparse.Namespace) -> int:
    from .backup import DEFAULT_BACKUP, DEFAULT_FULL_BACKUP, BackupError, backup
    from .clients import create_driver

    out = Path(args.out) if args.out else (DEFAULT_FULL_BACKUP if args.with_memory else DEFAULT_BACKUP)
    try:
        with create_driver(settings) as driver:
            result = backup(driver, settings, out, include_memory=args.with_memory)
    except BackupError as exc:
        console.print(f"[red]{escape(str(exc))}[/]")
        return 1
    what = "the knowledge graph and agent memory" if args.with_memory else "the knowledge graph (no agent memory)"
    console.print(
        f"Backed up {what}: {result['nodes']} nodes and {result['relationships']} relationships "
        f"to [bold]{escape(str(out))}[/] ({result['bytes'] / 1024:,.0f} KB)."
    )
    return 0


def cmd_restore(settings: Settings, args: argparse.Namespace) -> int:
    from .backup import DEFAULT_BACKUP, BackupError, count_nodes, delete_everything, load, restore
    from .clients import create_driver

    path = Path(args.file) if args.file else DEFAULT_BACKUP
    try:
        document = load(path)
        console.print(
            f"Backup from {document['created']}: {len(document['nodes'])} nodes, "
            f"{len(document['relationships'])} relationships, "
            + ("with agent memory." if document["includes_memory"] else "without agent memory.")
        )
        with create_driver(settings) as driver:
            existing = count_nodes(driver, settings)
            if existing and args.replace:
                if not args.yes:
                    reply = input(
                        f"This deletes all {existing} nodes in database '{settings.neo4j_database}', "
                        "including agent memory, and puts the backup in their place. Type 'yes' to continue: "
                    )
                    if reply.strip().lower() != "yes":
                        console.print("Cancelled.")
                        return 1
                delete_everything(driver, settings)
            with console.status("Restoring..."):
                result = restore(driver, settings, document)
            console.print(f"[green]Restored[/] {result['nodes']} nodes and {result['relationships']} relationships.")
            print_stats(driver, settings)
    except BackupError as exc:
        console.print(f"[red]{escape(str(exc))}[/]")
        return 1
    return 0


# ----------------------------------------------------------------------- web
def cmd_serve(settings: Settings, args: argparse.Namespace) -> int:
    """Run the FastAPI backend (uvicorn) and the Streamlit frontend together."""
    import os
    import socket
    import subprocess
    import time

    from .config import PROJECT_ROOT

    for name, port in (("API", args.api_port), ("UI", args.ui_port)):
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", port)) == 0:
                console.print(
                    f"[red]Port {port} is already in use.[/] Stop the other program, or choose another "
                    f"port with --{name.lower()}-port."
                )
                return 1

    api_url = f"http://127.0.0.1:{args.api_port}"
    env = {**os.environ, "API_URL": api_url}
    commands = [
        [sys.executable, "-m", "uvicorn", "graphrag_app.api:app", "--app-dir", "src",
         "--host", "127.0.0.1", "--port", str(args.api_port), "--log-level", "warning"],
        [sys.executable, "-m", "streamlit", "run", "ui/app.py",
         "--server.address", "127.0.0.1", "--server.port", str(args.ui_port)],
    ]
    if args.no_browser:
        commands[1] += ["--server.headless", "true"]
    console.print(
        f"Frontend: [bold]http://127.0.0.1:{args.ui_port}[/]\n"
        f"API docs: {api_url}/docs\nPress Ctrl+C to stop both."
    )
    processes = []
    try:
        for command in commands:
            processes.append(subprocess.Popen(command, cwd=PROJECT_ROOT, env=env))
        while all(p.poll() is None for p in processes):
            time.sleep(0.5)
        console.print("[red]One of the two servers stopped, so the other is being stopped too.[/]")
        return 1
    except KeyboardInterrupt:
        console.print("\nStopping...")
        return 0
    finally:
        for p in processes:
            if p.poll() is None:
                p.terminate()
        for p in processes:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()


# ---------------------------------------------------------------------- main
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python main.py",
        description="GraphRAG with Neo4j + Gemini: ingest documents into a knowledge graph and ask questions.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="show library debug logs")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("check", help="verify Neo4j and Gemini settings")
    p.add_argument("--list-models", action="store_true", help="list Gemini models your key can use")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("ingest", help="build the knowledge graph from the PDFs and CSV files")
    p.add_argument("--path", help="file or folder to ingest (default: DOCUMENTS_DIR from .env)")
    p.add_argument("--reset", action="store_true", help="delete the whole graph first")
    p.add_argument("-y", "--yes", action="store_true", help="don't ask for confirmation with --reset")
    p.add_argument("--skip-pdfs", action="store_true", help="only load the CSV files")
    p.add_argument("--skip-csv", action="store_true", help="only ingest the documents")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("load-csv", help="load/refresh only the CSV data (holdings, filings)")
    p.set_defaults(func=cmd_load_csv)

    p = sub.add_parser("remove-csv-data", help="remove the CSV data, keep the document graph")
    p.add_argument("-y", "--yes", action="store_true", help="don't ask for confirmation")
    p.set_defaults(func=cmd_remove_csv_data)

    p = sub.add_parser("stats", help="show what is in the graph")
    p.add_argument("--entities", type=int, default=15, metavar="N", help="list the N most connected entities (0 to hide)")
    p.set_defaults(func=cmd_stats)

    def add_qa_options(p: argparse.ArgumentParser, with_mode: bool = True) -> None:
        if with_mode:
            p.add_argument("--mode", default="auto", choices=("auto", *MODES), help="retrieval strategy (default: auto)")
        p.add_argument("--top-k", type=int, default=5, help="chunks to retrieve for vector/graph/hybrid")
        p.add_argument("--show-context", action="store_true", help="print the retrieved context")

    def add_memory_options(p: argparse.ArgumentParser) -> None:
        p.add_argument("--user", help="whose memory to use (default: MEMORY_USER from .env)")
        p.add_argument("--no-memory", action="store_true", help="don't read or write agent memory")

    p = sub.add_parser("ask", help="ask one question")
    p.add_argument("question", nargs="+")
    add_qa_options(p)
    add_memory_options(p)
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("chat", help="interactive question answering with memory")
    add_qa_options(p)
    add_memory_options(p)
    p.add_argument("--resume", action="store_true", help="continue the last conversation")
    p.set_defaults(func=cmd_chat)

    p = sub.add_parser("memory", help="show, explain or clear the agent memory")
    p.add_argument(
        "action", nargs="?", default="show", choices=("show", "why", "clear"),
        help="show (default); why: how the last answer was produced; clear: delete this user's memory",
    )
    p.add_argument("--user", help="whose memory to use (default: MEMORY_USER from .env)")
    p.add_argument("-y", "--yes", action="store_true", help="don't ask for confirmation with clear")
    p.set_defaults(func=cmd_memory)

    p = sub.add_parser("compare", help="answer a question with every retrieval mode")
    p.add_argument("question", nargs="+")
    add_qa_options(p, with_mode=False)
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("backup", help="save the graph to a file (no Gemini calls)")
    p.add_argument("--with-memory", action="store_true",
                   help="include agent memory; saved in backups/private/, which git ignores")
    p.add_argument("--out", help="where to save (default: backups/graph-backup.json.gz)")
    p.set_defaults(func=cmd_backup)

    p = sub.add_parser("restore", help="load a backup into an empty database (no Gemini calls)")
    p.add_argument("--file", help="backup to load (default: backups/graph-backup.json.gz)")
    p.add_argument("--replace", action="store_true", help="delete what is in the database first")
    p.add_argument("-y", "--yes", action="store_true", help="don't ask for confirmation with --replace")
    p.set_defaults(func=cmd_restore)

    p = sub.add_parser("serve", help="start the web app: FastAPI backend + Streamlit frontend")
    p.add_argument("--api-port", type=int, default=8000)
    p.add_argument("--ui-port", type=int, default=8501)
    p.add_argument("--no-browser", action="store_true", help="don't open the browser")
    p.set_defaults(func=cmd_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING)
    if not args.verbose:
        # The KG builder logs every retry/notification; keep the terminal readable.
        logging.getLogger("neo4j_graphrag").setLevel(logging.ERROR)
        logging.getLogger("neo4j").setLevel(logging.ERROR)
    try:
        settings = get_settings()
    except ConfigError as exc:
        console.print(f"[red]Configuration error:[/] {exc}")
        return 2
    if getattr(args, "user", None):
        settings = dataclasses.replace(settings, memory_user=args.user)
    try:
        return args.func(settings, args)
    except KeyboardInterrupt:
        console.print("\nInterrupted.")
        return 130
    except Exception as exc:
        if args.verbose:
            raise
        console.print(f"[red]Error:[/] {type(exc).__name__}: {exc}\n[dim](run with -v for the full traceback)[/]")
        return 1


if __name__ == "__main__":
    sys.exit(main())
