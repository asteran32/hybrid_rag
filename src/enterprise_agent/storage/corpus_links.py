"""Index source-owned record identifiers for one-hop lookup of explicit references."""

import logging
import re
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from enterprise_agent.storage.corpus import read_source

log = logging.getLogger(__name__)
REFERENCE = re.compile(
    r"\bdsid_[A-Za-z0-9_-]+|(?:https?|confluence)://[^\s<>()\]\\]+|\b[A-Z][A-Z0-9]{1,9}-\d+\b"
)
LINK_FIELDS = (
    "linked_jira",
    "linked_linear",
    "linked_issues",
    "related_confluence_pages",
    "related_github_prs",
    "linked_artifacts",
    "design_links",
    "parent_issue",
    "related_links",
    "related_pages",
    "linked_drive_docs",
    "linked_fireflies",
    "linked_gmail_threads",
    "linked_support_tickets",
    "links_and_artifacts",
)
IDENTIFIERS = (
    "url",
    "html_url",
    "web_url",
    "permalink",
    "issue_key",
    "key",
    "identifier",
    "meeting_id",
    "thread_id",
    "path",
    "page_url",
)


def key(ref: str) -> str:
    ref = ref.strip().rstrip(".,;")
    if "://" in ref:
        try:
            parts = urlsplit(ref)
            return urlunsplit(
                (
                    parts.scheme.lower(),
                    parts.netloc.lower(),
                    parts.path.rstrip("/"),
                    parts.query,
                    "",
                )
            )
        except ValueError:
            return ref
    return ref


def references(text: str, metadata: dict):
    refs = [key(s) for s in REFERENCE.findall(text)]

    def walk(value):
        if isinstance(value, list):
            for item in value:
                yield from walk(item)
        elif isinstance(value, dict):
            for attr in ("url", "id", "key", "href", "target"):
                if attr in value:
                    yield from walk(value[attr])
        elif isinstance(value, str):
            found = REFERENCE.findall(value)
            yield from (key(s) for s in found)
            if not found and re.fullmatch(r"[\w:/.-]{3,300}", value):
                yield key(value)

    for field in LINK_FIELDS:
        yield from walk(metadata.get(field))
    yield from refs


def keys_for(doc):
    for field in IDENTIFIERS:
        value = doc.metadata.get(field)
        if isinstance(value, str) and 0 < len(value) < 800:
            yield key(value)
    yield from (key(t) for t in REFERENCE.findall(doc.title or "") if len(t) < 800)
    repo = doc.metadata.get("repo")
    number = doc.metadata.get("pr_number")
    if (
        doc.source_type == "github"
        and isinstance(repo, str)
        and re.fullmatch(r"[\w.-]+/[\w.-]+", repo)
        and str(number).isdigit()
    ):
        yield f"https://github.com/{repo}/pull/{number}"


def build_links(db, dataset: Path, batch_size=2000):
    state = db.execute("SELECT * FROM corpus_build WHERE singleton").fetchone()
    if not state or not state["complete"]:
        raise ValueError("complete the lexical snapshot first")
    root = (dataset / "generated_data/sources").resolve()
    with db.transaction():
        db.execute(
            "CREATE TABLE IF NOT EXISTS corpus_key_build (singleton boolean PRIMARY KEY CHECK(singleton), manifest text NOT NULL, next_row int NOT NULL, ready boolean NOT NULL)"
        )
        db.execute(
            "CREATE TABLE IF NOT EXISTS corpus_keys (ref text NOT NULL,row_id int NOT NULL,PRIMARY KEY(ref,row_id))"
        )
        db.execute(
            "INSERT INTO corpus_key_build VALUES(true,%s,0,false) ON CONFLICT DO NOTHING",
            [state["manifest"]],
        )
    while True:
        with db.transaction():
            build = db.execute(
                "SELECT * FROM corpus_key_build WHERE singleton FOR UPDATE"
            ).fetchone()
            if build["manifest"] != state["manifest"]:
                raise ValueError("source identifier index belongs to another snapshot")
            if build["ready"]:
                return build
            rows = db.execute(
                "SELECT * FROM corpus_docs WHERE row_id>=%s ORDER BY row_id LIMIT %s",
                [build["next_row"], batch_size],
            ).fetchall()
            with db.cursor().copy("COPY corpus_keys FROM STDIN") as dst:
                for row in rows:
                    doc, digest = read_source(root, row["path"], row["document_id"])
                    if digest != bytes(row["sha256"]):
                        raise ValueError("source changed while indexing references")
                    for ref in sorted(set(keys_for(doc))):
                        if ref and len(ref.encode()) < 1800:
                            dst.write_row((ref, row["row_id"]))
            stop = rows[-1]["row_id"] + 1 if rows else state["size"]
            db.execute(
                "UPDATE corpus_key_build SET next_row=%s,ready=%s WHERE singleton",
                (stop, stop == state["size"]),
            )
        if stop // 50000 != build["next_row"] // 50000 or stop == state["size"]:
            log.info("indexed record identifiers for %d documents", stop)
