"""Ingestion: PDFs through the LLM pipeline, CSVs through MERGE, then link them.

Steps (python main.py ingest):
  1. Read both CSVs into a company registry (canonical names, filer of each PDF).
  2. For each PDF / Markdown file:
       - extract the text; for 10-K PDFs keep only the configured sections
         (Item 1 Business, 1A Risk Factors, 7 MD&A), each capped in size,
       - run neo4j-graphrag's SimpleKGPipeline: chunk -> embed (Gemini) ->
         extract entities/relationships (Gemini) -> write to Neo4j -> resolve.
         The extraction prompt says which company filed the document and lists
         the approved company names, so "we"/"the Company" become that Company
         node and the PDF graph shares Company nodes with the CSV data.
  3. Merge Company nodes that are the same company spelled differently.
  4. Load the CSVs: AssetManager -OWNS-> Company, Company -FILED-> Document.
  5. Create the vector and full-text indexes used by the retrievers.
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field
from pathlib import Path

import neo4j
from neo4j_graphrag.components.text_splitters.fixed_size_splitter import FixedSizeSplitter
from neo4j_graphrag.experimental.pipeline.kg_builder import SimpleKGPipeline
from neo4j_graphrag.generation.prompts import ERExtractionTemplate
from neo4j_graphrag.indexes import create_fulltext_index, create_vector_index
from pypdf import PdfReader
from rich.console import Console

from .clients import create_embedder, create_llm
from .companies import CompanyRecord, CompanyRegistry, load_registry
from .config import CHUNK_FULLTEXT_INDEX, CHUNK_VECTOR_INDEX, Settings
from .memory import relink_memories
from .schema import KG_SCHEMA
from .structured import (
    StructuredReport,
    load_structured_data,
    print_structured_report,
    reconcile_companies,
    tag_chunks_with_company,
)

SUPPORTED_EXTENSIONS = {".pdf", ".md", ".markdown"}

# The sample 10-K PDFs mark each part with a line like "Section: Item1a".
SECTION_MARKER = re.compile(r"^Section:\s*(\w+)\s*$", re.MULTILINE)
SECTION_TITLES = {
    "item1": "Item 1. Business",
    "item1a": "Item 1A. Risk Factors",
    "item7": "Item 7. Management's Discussion and Analysis",
    "item7a": "Item 7A. Quantitative and Qualitative Disclosures About Market Risk",
}

console = Console()


@dataclass
class IngestReport:
    ingested: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)
    structured: StructuredReport | None = None


# ------------------------------------------------------------------ documents
def find_documents(path: Path) -> list[Path]:
    if path.is_file():
        return [path] if path.suffix.lower() in SUPPORTED_EXTENSIONS else []
    return sorted(
        p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def _truncate(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    cut = text.rfind(" ", 0, max_chars)
    return text[: cut if cut > 0 else max_chars]


def load_document_text(file: Path, settings: Settings) -> tuple[str, str]:
    """Return (text to ingest, short description of what was kept)."""
    if file.suffix.lower() == ".pdf":
        raw = "\n".join((page.extract_text() or "") for page in PdfReader(file).pages)
    else:
        raw = file.read_text(encoding="utf-8")

    markers = list(SECTION_MARKER.finditer(raw))
    if not markers:
        text = _truncate(raw, settings.max_chars_per_section)
        return text, f"{len(text):,} of {len(raw):,} chars"

    wanted = [s.lower() for s in settings.tenk_sections]
    parts, kept = [], []
    for i, marker in enumerate(markers):
        section = marker.group(1).lower()
        if wanted and section not in wanted:
            continue
        end = markers[i + 1].start() if i + 1 < len(markers) else len(raw)
        body = _truncate(raw[marker.end() : end].strip(), settings.max_chars_per_section)
        if body:
            parts.append(f"## {SECTION_TITLES.get(section, section)}\n\n{body}")
            kept.append(f"{section} {len(body):,}")
    text = "\n\n".join(parts)
    return text, f"sections {', '.join(kept)} chars (of {len(raw):,})"


# --------------------------------------------------------------------- prompt
def build_prompt(registry: CompanyRegistry, filer: CompanyRecord | None) -> ERExtractionTemplate:
    """Extraction prompt = company instructions + the library's default prompt.

    Like the graphrag-ebook repo, the LLM may only use company names from the
    CSV. In addition, we tell it which company filed the document, because 10-K
    text says "we" and "the Company" instead of the company's name.
    (No curly braces in here: the template is filled with str.format.)
    """
    lines = []
    if filer:
        lines += [
            f'This text is from the annual report (Form 10-K) filed by "{filer.name}".',
            f'Words such as "the Company", "we", "us" and "our" refer to "{filer.name}": '
            f'represent it as a Company node named exactly "{filer.name}".',
        ]
    else:
        lines.append("This text is from a company's annual report (Form 10-K).")
    if registry.companies:
        lines += [
            "Only create Company nodes for these companies, using the name exactly as written "
            "here: " + "; ".join(f'"{n}"' for n in registry.names) + ".",
            "Ignore companies that are not in this list.",
        ]
    lines += [
        "Extract only facts stated in the text. Keep RiskFactor names short and general so that "
        "the same risk can be matched across companies.",
        "Always include a properties object for every node and relationship, even if it is empty.",
        "",
    ]
    return ERExtractionTemplate(template="\n".join(lines) + ERExtractionTemplate.DEFAULT_TEMPLATE)


# ------------------------------------------------------------------- database
def reset_graph(driver: neo4j.Driver, settings: Settings) -> None:
    """Delete the knowledge graph (in batches) and our indexes. Agent memory is kept."""
    while True:
        records, _, _ = driver.execute_query(
            "MATCH (n) WHERE NOT n:__Memory__ WITH n LIMIT 5000 DETACH DELETE n RETURN count(*) AS deleted",
            database_=settings.neo4j_database,
        )
        if records[0]["deleted"] == 0:
            break
    for index in (CHUNK_VECTOR_INDEX, CHUNK_FULLTEXT_INDEX):
        driver.execute_query(f"DROP INDEX {index} IF EXISTS", database_=settings.neo4j_database)


def already_ingested(driver: neo4j.Driver, settings: Settings, file_path: str) -> bool:
    records, _, _ = driver.execute_query(
        "MATCH (d:Document {path: $path}) RETURN count(d) > 0 AS found",
        path=file_path,
        database_=settings.neo4j_database,
    )
    return bool(records[0]["found"])


def create_indexes(driver: neo4j.Driver, settings: Settings) -> None:
    create_vector_index(
        driver,
        name=CHUNK_VECTOR_INDEX,
        label="Chunk",
        embedding_property="embedding",
        dimensions=settings.embedding_dimensions,
        similarity_fn="cosine",
        neo4j_database=settings.neo4j_database,
    )
    create_fulltext_index(
        driver,
        name=CHUNK_FULLTEXT_INDEX,
        label="Chunk",
        node_properties=["text"],
        neo4j_database=settings.neo4j_database,
    )


# ------------------------------------------------------------------- pipeline
async def _ingest_documents(
    driver: neo4j.Driver, settings: Settings, files: list[Path], registry: CompanyRegistry
) -> IngestReport:
    report = IngestReport()
    # Shared by every document, so the rate-limit pacing is global.
    llm = create_llm(settings, json_output=True)
    embedder = create_embedder(settings)
    splitter = FixedSizeSplitter(
        chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap, approximate=True
    )

    for number, file in enumerate(files, start=1):
        file_path = file.resolve().as_posix()
        filer = registry.filer_of(file.name)
        label = f"[{number}/{len(files)}] {file.name}" + (f" ({filer.name})" if filer else "")

        if already_ingested(driver, settings, file_path):
            console.print(f"{label}: [yellow]already in the graph, skipping[/]")
            report.skipped.append(file.name)
            continue

        try:
            text, kept = load_document_text(file, settings)
            if not text.strip():
                raise ValueError("no extractable text (scanned PDF?)")
            n_chunks = max(1, round(len(text) / max(1, settings.chunk_size - settings.chunk_overlap)))
            # A pipeline per document, because the prompt names the filer.
            pipeline = SimpleKGPipeline(
                llm=llm,
                driver=driver,
                embedder=embedder,
                schema=KG_SCHEMA,
                from_file=False,  # we pass the selected text ourselves
                text_splitter=splitter,
                prompt_template=build_prompt(registry, filer),
                perform_entity_resolution=True,
                on_error="IGNORE",
                neo4j_database=settings.neo4j_database,
            )
            # Stored as Document properties. Values must be strings, so leave
            # "company" out for documents with no row in Company_Filings.csv.
            metadata = {"name": file.name}
            if filer:
                metadata["company"] = filer.name
            with console.status(f"{label}: {kept}, ~{n_chunks} chunks; extracting with Gemini..."):
                await pipeline.run_async(
                    text=text,
                    file_path=file_path,  # stored as Document.path
                    document_metadata=metadata,
                )
        except Exception as exc:  # report and continue with the next file
            console.print(f"{label}: [red]failed[/] ({type(exc).__name__}: {exc})")
            report.failed.append((file.name, str(exc)))
            continue
        console.print(f"{label}: [green]done[/] ({kept})")
        report.ingested.append(file.name)
    return report


def ingest(
    driver: neo4j.Driver,
    settings: Settings,
    path: Path | None = None,
    *,
    reset: bool = False,
    documents: bool = True,
    structured: bool = True,
) -> IngestReport:
    registry = load_registry(settings.filings_csv, settings.holdings_csv)
    if structured and not registry.companies:
        console.print(
            f"[yellow]No CSV data found ({settings.filings_csv.name}, {settings.holdings_csv.name}); "
            "skipping structured data.[/]"
        )

    if reset:
        console.print("[bold red]Resetting the graph[/] (deleting all documents and entities; agent memory is kept)...")
        reset_graph(driver, settings)

    report = IngestReport()
    if documents:
        source = path or settings.documents_dir
        files = find_documents(source)
        if not files:
            raise FileNotFoundError(f"No .pdf or .md files found in {source}.")
        console.print(
            f"Ingesting {len(files)} document(s) with [bold]{settings.llm_model}[/] "
            f"(paced to {settings.llm_requests_per_minute:g} LLM requests/min)"
        )
        report = asyncio.run(_ingest_documents(driver, settings, files, registry))

    merged = reconcile_companies(driver, settings, registry)
    if structured and settings.csv_loader == "console":
        console.print(
            "CSV_LOADER=console: not loading the CSVs here. Import them with Aura Data Importer, "
            "then run cypher/after_data_importer.cypher in the Aura Query tool."
        )
    elif structured and registry.companies:
        console.print("Loading CSV data and linking it to the document graph...")
        report.structured = load_structured_data(driver, settings, registry)
        report.structured.merged_companies = merged
        print_structured_report(report.structured)

    tagged = tag_chunks_with_company(driver, settings)
    console.print(f"Tagged {tagged} chunks with their filing company (for company-aware retrieval)")

    relink_memories(driver, settings)

    if documents:
        console.print("Creating vector and full-text indexes...")
        create_indexes(driver, settings)
    return report
