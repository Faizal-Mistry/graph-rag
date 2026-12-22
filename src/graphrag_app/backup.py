"""Back up the graph to a file, and restore it into an empty database.

AuraDB Free has no automatic backups, and a free instance that stays paused
for 30 days is deleted. Rebuilding it with `ingest` takes many Gemini calls;
restoring a backup takes no Gemini calls at all.

The file is gzipped JSON:
  {"format": 1, "created": ..., "includes_memory": bool,
   "schema": [index and constraint statements],
   "nodes": [{"id", "labels", "properties"}], "relationships": [{"start", "end", "type", "properties"}]}

Agent memory (conversations and what users said about themselves) is left out
unless asked for, so that the default backup can be published with the code.
"""

from __future__ import annotations

import gzip
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import neo4j
import neo4j.time

from .config import PROJECT_ROOT, Settings

FORMAT = 1
DEFAULT_BACKUP = PROJECT_ROOT / "backups" / "graph-backup.json.gz"
# git ignores this folder: memory holds what users said, and is not for publishing.
DEFAULT_FULL_BACKUP = PROJECT_ROOT / "backups" / "private" / "full-backup.json.gz"
RESTORE_LABEL = "__Restore__"
BATCH = 500

# Values that JSON can't hold are stored as {"$type": ..., "value": ISO text}.
TEMPORAL_TYPES = {
    "datetime": neo4j.time.DateTime,
    "date": neo4j.time.Date,
    "time": neo4j.time.Time,
    "duration": neo4j.time.Duration,
}


class BackupError(RuntimeError):
    """A problem the user can fix; the message says how."""


# ----------------------------------------------------------------- values
def _encode(value: Any) -> Any:
    if isinstance(value, list):
        return [_encode(v) for v in value]
    for name, kind in TEMPORAL_TYPES.items():
        if isinstance(value, kind):
            return {"$type": name, "value": value.iso_format()}
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    raise BackupError(f"Can't back up a value of type {type(value).__name__}.")


def _decode(value: Any) -> Any:
    if isinstance(value, list):
        return [_decode(v) for v in value]
    if isinstance(value, dict) and "$type" in value:
        kind = TEMPORAL_TYPES[value["$type"]]
        if kind is neo4j.time.Duration:
            return _parse_duration(value["value"])
        return kind.from_iso_format(value["value"])
    return value


def _parse_duration(text: str) -> neo4j.time.Duration:
    match = re.fullmatch(
        r"P(?:(\d+)Y)?(?:(\d+)M)?(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:([\d.]+)S)?)?", text
    )
    if not match:
        raise BackupError(f"Can't read the duration {text!r} in the backup.")
    y, mo, d, h, mi, s = (float(g) if g else 0 for g in match.groups())
    return neo4j.time.Duration(years=y, months=mo, days=d, hours=h, minutes=mi, seconds=s)


def _relative_path(path: str) -> str:
    """Document paths inside the project become relative, so a restore works anywhere."""
    try:
        return Path(path).resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path


def _absolute_path(path: str) -> str:
    candidate = Path(path)
    return candidate.as_posix() if candidate.is_absolute() else (PROJECT_ROOT / candidate).resolve().as_posix()


# ----------------------------------------------------------------- export
def _quote(name: str) -> str:
    return "`" + name.replace("`", "``") + "`"


def read_graph(run, include_memory: bool) -> dict[str, Any]:
    """Nodes and relationships, read with `run(query) -> list of records`."""
    where = "" if include_memory else "WHERE NOT n:__Memory__"
    nodes = run(f"MATCH (n) {where} RETURN elementId(n) AS id, labels(n) AS labels, properties(n) AS properties")
    rel_where = "" if include_memory else "WHERE NOT a:__Memory__ AND NOT b:__Memory__"
    relationships = run(
        f"MATCH (a)-[r]->(b) {rel_where} RETURN elementId(a) AS start, elementId(b) AS end, "
        "type(r) AS type, properties(r) AS properties"
    )
    return {"nodes": nodes, "relationships": relationships}


def _schema(driver: neo4j.Driver, settings: Settings, include_memory: bool) -> list[str]:
    """Index and constraint statements, made safe to run again (IF NOT EXISTS)."""
    statements = []
    for query in (
        "SHOW CONSTRAINTS YIELD name, createStatement",
        "SHOW INDEXES YIELD name, type, owningConstraint, createStatement "
        "WHERE owningConstraint IS NULL AND type <> 'LOOKUP'",  # LOOKUP indexes exist by default
    ):
        records, _, _ = driver.execute_query(query, database_=settings.neo4j_database)
        for r in records:
            if not include_memory and r["name"].startswith("memory_"):
                continue  # the app creates these when memory is first used
            statement = re.sub(
                r"^(CREATE (?:[A-Z]+ )*(?:INDEX|CONSTRAINT) `(?:[^`]|``)+`)", r"\1 IF NOT EXISTS",
                r["createStatement"],
            )
            statements.append(statement)
    return sorted(statements)


def backup(driver: neo4j.Driver, settings: Settings, out: Path, include_memory: bool) -> dict[str, int]:
    def run(query: str) -> list[dict[str, Any]]:
        records, _, _ = driver.execute_query(
            query, database_=settings.neo4j_database, routing_=neo4j.RoutingControl.READ
        )
        return [r.data() for r in records]

    graph = read_graph(run, include_memory)
    if not graph["nodes"]:
        raise BackupError("The database is empty, so there is nothing to back up.")
    for node in graph["nodes"]:
        props = node["properties"]
        if "Document" in node["labels"] and isinstance(props.get("path"), str):
            props["path"] = _relative_path(props["path"])
        node["properties"] = {k: _encode(v) for k, v in sorted(props.items())}
    for rel in graph["relationships"]:
        rel["properties"] = {k: _encode(v) for k, v in sorted(rel["properties"].items())}

    document = {
        "format": FORMAT,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "includes_memory": include_memory,
        "schema": _schema(driver, settings, include_memory),
        **graph,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(document, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    temporary = out.with_name(out.name + ".tmp")
    # mtime=0: the same graph gives the same bytes, so git stores no needless change.
    with open(temporary, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as file:
        file.write(data)
    temporary.replace(out)  # never leave a half-written backup behind
    return {"nodes": len(graph["nodes"]), "relationships": len(graph["relationships"]), "bytes": out.stat().st_size}


# ---------------------------------------------------------------- restore
def load(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise BackupError(f"No backup at {path}. Make one with: python main.py backup")
    try:
        with gzip.open(path, "rb") as file:
            document = json.loads(file.read())
    except (OSError, ValueError) as exc:
        raise BackupError(f"{path.name} isn't a readable backup ({exc}).") from exc
    if document.get("format") != FORMAT:
        raise BackupError(f"{path.name} has an unknown backup format.")
    return document


def write_graph(tx: neo4j.ManagedTransaction, document: dict[str, Any]) -> None:
    """Create the backed-up nodes and relationships in one transaction."""
    by_labels: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for node in document["nodes"]:
        props = {k: _decode(v) for k, v in node["properties"].items()}
        if "Document" in node["labels"] and isinstance(props.get("path"), str):
            props["path"] = _absolute_path(props["path"])
        by_labels[tuple(node["labels"])].append({"id": node["id"], "properties": props})
    for labels, rows in by_labels.items():
        label_text = "".join(":" + _quote(label) for label in (*labels, RESTORE_LABEL))
        for start in range(0, len(rows), BATCH):
            tx.run(
                f"UNWIND $rows AS row CREATE (n{label_text}) SET n = row.properties, n.__backup_id = row.id",
                rows=rows[start : start + BATCH],
            ).consume()

    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rel in document["relationships"]:
        by_type[rel["type"]].append(
            {"start": rel["start"], "end": rel["end"], "properties": {k: _decode(v) for k, v in rel["properties"].items()}}
        )
    for rel_type, rows in by_type.items():
        for start in range(0, len(rows), BATCH):
            tx.run(
                f"UNWIND $rows AS row "
                f"MATCH (a:{RESTORE_LABEL} {{__backup_id: row.start}}), (b:{RESTORE_LABEL} {{__backup_id: row.end}}) "
                f"CREATE (a)-[r:{_quote(rel_type)}]->(b) SET r = row.properties",
                rows=rows[start : start + BATCH],
            ).consume()
    tx.run(f"MATCH (n:{RESTORE_LABEL}) REMOVE n:{RESTORE_LABEL}, n.__backup_id").consume()


def count_nodes(driver: neo4j.Driver, settings: Settings) -> int:
    records, _, _ = driver.execute_query("MATCH (n) RETURN count(n) AS n", database_=settings.neo4j_database)
    return records[0]["n"]


def delete_everything(driver: neo4j.Driver, settings: Settings) -> None:
    while True:
        records, _, _ = driver.execute_query(
            "MATCH (n) WITH n LIMIT 5000 DETACH DELETE n RETURN count(*) AS deleted",
            database_=settings.neo4j_database,
        )
        if records[0]["deleted"] == 0:
            return


def restore(driver: neo4j.Driver, settings: Settings, document: dict[str, Any]) -> dict[str, int]:
    """Restore into an empty database. The data goes in as one transaction: all or nothing."""
    if count_nodes(driver, settings):
        raise BackupError("The database isn't empty. Restore replaces everything: add --replace to allow it.")
    for statement in document["schema"]:
        driver.execute_query(statement, database_=settings.neo4j_database)
    with driver.session(database=settings.neo4j_database) as session:
        session.execute_write(write_graph, document)
    return {"nodes": len(document["nodes"]), "relationships": len(document["relationships"])}
