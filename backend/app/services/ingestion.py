"""Build the searchable guideline index from the verified excerpts.

    python -m app.services.ingestion [--input DIR] [--output DIR] [--mock] [--include-pdfs]

PDFs are skipped by default. Text extraction can scramble tables and doses, so PDF text has
to be reviewed before it is used.
"""

import argparse
import hashlib
import json
import pickle
import re
import sys
import tempfile
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from pydantic import ValidationError
from pypdf import PdfReader
from rank_bm25 import BM25Okapi
from sqlalchemy import Column, ForeignKey, Integer, MetaData, String, Table, create_engine, insert

from app.config import MANIFEST_PATH, PROCESSED_DIR, RAW_GUIDELINES_DIR, get_settings
from app.schemas.corpus import Chunk, Extraction, Manifest
from app.services.embeddings import Embedder, HashEmbedder, load_local_embedder
from app.services.text import approximate_tokens, search_terms

MAX_CHUNK_TOKENS = 500
OVERLAP_TOKENS = 60

CHUNKS_FILE = "chunks.jsonl"
EMBEDDINGS_FILE = "embeddings.npy"
BM25_FILE = "bm25.pkl"
DATABASE_FILE = "corpus.db"

_COMMENT = re.compile(r"<!--(.*?)-->", re.DOTALL)
_SOURCE = re.compile(r"\s*source:\s*([a-z0-9_]+)\s*")
_PAGE = re.compile(r"\s*page:\s*(\S+)\s*\|\s*pdf_page:\s*(\d+)\s*")
_HEADING = re.compile(r"(#{1,6})\s+(.+)")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")

metadata = MetaData()
documents_table = Table(
    "documents",
    metadata,
    Column("doc_slug", String, primary_key=True),
    Column("title", String, nullable=False),
    Column("version", String, nullable=False),
    Column("license", String, nullable=False),
    Column("landing_url", String, nullable=False),
    Column("chunk_count", Integer, nullable=False),
)
chunks_table = Table(
    "chunks",
    metadata,
    Column("position", Integer, primary_key=True),
    Column("chunk_id", String, unique=True, nullable=False),
    Column("doc_slug", String, ForeignKey("documents.doc_slug"), nullable=False),
    Column("section", String, nullable=False),
    Column("page", String),
    Column("pdf_page", Integer, nullable=False),
)
build_info_table = Table(
    "build_info",
    metadata,
    Column("key", String, primary_key=True),
    Column("value", String, nullable=False),
)


class IngestionError(Exception):
    """The corpus cannot be built safely from the files given."""


@dataclass(frozen=True)
class Passage:
    """Text from one section of one page, before chunking."""

    doc_slug: str
    section: str
    page: str | None
    pdf_page: int
    text: str
    extraction: Extraction


def load_manifest(path: Path) -> Manifest:
    try:
        return Manifest.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValidationError) as error:
        raise IngestionError(f"Cannot read the manifest at {path}: {error}") from error


def parse_excerpts(text: str, manifest: Manifest) -> list[Passage]:
    """Read the excerpt file. Text without a source and a page is an error."""
    doc_slug: str | None = None
    page: tuple[str, int] | None = None
    headings: list[str] = []
    lines: list[str] = []
    passages: list[Passage] = []

    def flush() -> None:
        body = "\n".join(lines).strip()
        lines.clear()
        if not body:
            return
        if doc_slug is None or page is None or not headings:
            raise IngestionError(f"This text has no source, heading or page: {body[:80]!r}")
        section = " > ".join(headings)
        passages.append(
            Passage(doc_slug, section, page[0], page[1], body, Extraction.VERIFIED_EXCERPT)
        )

    def marker(match: re.Match[str]) -> str:
        """Keep one-line markers as single lines and drop ordinary comments."""
        body = match.group(1)
        return match.group(0) if _SOURCE.fullmatch(body) or _PAGE.fullmatch(body) else ""

    for line in _COMMENT.sub(marker, text).splitlines():
        comment = _COMMENT.fullmatch(line.strip())
        heading = _HEADING.fullmatch(line.strip())
        if comment and (source := _SOURCE.fullmatch(comment.group(1))):
            flush()
            try:
                doc_slug = manifest.document(source.group(1)).doc_slug
            except KeyError as error:
                raise IngestionError(str(error)) from error
            page, headings = None, []
        elif comment and (location := _PAGE.fullmatch(comment.group(1))):
            flush()
            page = (location.group(1), int(location.group(2)))
        elif heading:
            flush()
            page = None
            headings = [*headings[: len(heading.group(1)) - 1], heading.group(2)]
        else:
            lines.append(line.rstrip())
    flush()
    return passages


def parse_pdf(path: Path, doc_slug: str) -> list[Passage]:
    """Extract PDF text page by page, treating short all-capitals lines as headings."""
    reader = PdfReader(path)
    labels = reader.page_labels if "/PageLabels" in reader.root_object else None
    section = "Untitled section"
    passages: list[Passage] = []
    for number, pdf_page in enumerate(reader.pages, start=1):
        label = labels[number - 1] if labels else None
        sections: list[tuple[str, list[str]]] = [(section, [])]
        for line in filter(None, map(str.strip, pdf_page.extract_text().splitlines())):
            if len(line) <= 80 and line.isupper() and len(search_terms(line)) >= 2:
                section = line
                sections.append((section, []))
            else:
                sections[-1][1].append(line)
        passages.extend(
            Passage(doc_slug, name, label, number, "\n".join(lines), Extraction.PDF_TEXT)
            for name, lines in sections
            if lines
        )
    return passages


def _split_long(block: str) -> Iterator[str]:
    """Split an oversized block at line ends, then sentences, then words."""
    if approximate_tokens(block) <= MAX_CHUNK_TOKENS:
        yield block
        return
    parts, joiner = block.split("\n"), "\n"
    if len(parts) == 1:
        parts, joiner = _SENTENCE_END.split(block), " "
    if len(parts) == 1:
        parts, joiner = block.split(" "), " "
    if len(parts) == 1:
        raise IngestionError(f"Cannot split this text into chunks: {block[:80]!r}")
    current: list[str] = []
    size = 0
    for part in parts:
        tokens = approximate_tokens(part)
        if current and size + tokens > MAX_CHUNK_TOKENS:
            yield joiner.join(current)
            current, size = [], 0
        if tokens > MAX_CHUNK_TOKENS:
            yield from _split_long(part)
        else:
            current.append(part)
            size += tokens
    if current:
        yield joiner.join(current)


def _overlap(text: str) -> str:
    """Return the last whole lines or sentences of ``text`` that fit in the overlap."""
    tail: list[str] = []
    for part in reversed(re.split(r"\n+|(?<=[.!?])\s+", text)):
        if approximate_tokens("\n".join([part, *tail])) > OVERLAP_TOKENS:
            break
        tail.insert(0, part)
    return "\n".join(tail)


def split_text(text: str) -> list[str]:
    """Pack paragraphs into chunks. A paragraph or dose table is only split if it is too long."""
    limit = MAX_CHUNK_TOKENS
    pieces: list[str] = []
    current = ""
    for paragraph in re.split(r"\n\s*\n", text.strip()):
        for block in _split_long(paragraph):
            candidate = f"{current}\n\n{block}" if current else block
            if approximate_tokens(candidate) <= limit:
                current = candidate
                continue
            pieces.append(current)
            tail = _overlap(current)
            with_tail = f"{tail}\n\n{block}" if tail else block
            current = with_tail if approximate_tokens(with_tail) <= limit else block
    pieces.append(current)
    return pieces


def build_chunks(passages: Sequence[Passage], manifest: Manifest) -> list[Chunk]:
    """Turn passages into chunks. A chunk never spans two pages, so every citation is exact."""
    next_index: Counter[tuple[str, int]] = Counter()
    chunks = []
    for passage in passages:
        document = manifest.document(passage.doc_slug)
        for text in split_text(passage.text):
            key = (passage.doc_slug, passage.pdf_page)
            next_index[key] += 1
            excerpt = passage.extraction is Extraction.VERIFIED_EXCERPT
            chunks.append(
                Chunk(
                    chunk_id=f"{key[0]}_p{key[1]:03d}_c{next_index[key]:03d}",
                    doc_slug=passage.doc_slug,
                    doc_title=document.title,
                    section=passage.section,
                    page=passage.page,
                    pdf_page=passage.pdf_page,
                    text=text,
                    token_count=approximate_tokens(text),
                    source_url=document.landing_url,
                    extraction=passage.extraction,
                    clinically_reviewed=excerpt and manifest.seed.clinically_reviewed,
                )
            )
    return chunks


def indexed_text(chunk: Chunk) -> str:
    """The text that is searched: headings carry context the passage itself may lack."""
    return f"{chunk.doc_title}\n{chunk.section}\n{chunk.text}"


def load_passages(raw_dir: Path, manifest: Manifest, include_pdfs: bool) -> list[Passage]:
    """Read every allowed source, refusing files that changed since they were checked."""
    registered = {manifest.seed.filename, *(d.filename for d in manifest.documents)}
    found = [p for p in raw_dir.rglob("*") if p.suffix.lower() in {".md", ".pdf"}]
    if unknown := sorted(p.name for p in found if p.name not in registered):
        raise IngestionError(f"Not registered in the manifest: {', '.join(unknown)}")

    seed = (raw_dir / manifest.seed.filename).read_bytes()
    if hashlib.sha256(seed).hexdigest() != manifest.seed.sha256:
        raise IngestionError(
            f"{manifest.seed.filename} has changed since it was checked against the PDFs. "
            "Run `python -m app.services.sources verify`."
        )
    passages = parse_excerpts(seed.decode("utf-8"), manifest)
    if include_pdfs:
        for document in manifest.documents:
            path = raw_dir / "pdf" / document.filename
            if not path.exists():
                continue
            if hashlib.sha256(path.read_bytes()).hexdigest() != document.sha256:
                raise IngestionError(f"{path.name} does not match the manifest")
            passages.extend(parse_pdf(path, document.doc_slug))
    return passages


def write_index(
    output_dir: Path, chunks: Sequence[Chunk], manifest: Manifest, embedder: Embedder
) -> None:
    """Write all index files, then move them into place together."""
    if not chunks:
        raise IngestionError("There is nothing to index")
    texts = [indexed_text(chunk) for chunk in chunks]
    vectors = embedder.embed(texts)
    output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir) as temporary:
        build = Path(temporary)
        (build / CHUNKS_FILE).write_text(
            "".join(chunk.model_dump_json() + "\n" for chunk in chunks), encoding="utf-8"
        )
        np.save(build / EMBEDDINGS_FILE, vectors)
        (build / BM25_FILE).write_bytes(pickle.dumps(BM25Okapi([search_terms(t) for t in texts])))
        info = {
            "embedding_model": embedder.name,
            **{
                f"sha256:{name}": hashlib.sha256((build / name).read_bytes()).hexdigest()
                for name in (CHUNKS_FILE, EMBEDDINGS_FILE, BM25_FILE)
            },
        }
        counts = Counter(chunk.doc_slug for chunk in chunks)
        engine = create_engine(f"sqlite:///{build / DATABASE_FILE}")
        try:
            metadata.create_all(engine)
            with engine.begin() as connection:
                fields = {"doc_slug", "title", "version", "license", "landing_url"}
                connection.execute(
                    insert(documents_table),
                    [
                        {**d.model_dump(include=fields), "chunk_count": counts[d.doc_slug]}
                        for d in manifest.documents
                        if counts[d.doc_slug]
                    ],
                )
                fields = {"chunk_id", "doc_slug", "section", "page", "pdf_page"}
                connection.execute(
                    insert(chunks_table),
                    [{"position": i, **c.model_dump(include=fields)} for i, c in enumerate(chunks)],
                )
                connection.execute(
                    insert(build_info_table),
                    [{"key": key, "value": value} for key, value in info.items()],
                )
        finally:
            engine.dispose()
        for name in (CHUNKS_FILE, EMBEDDINGS_FILE, BM25_FILE, DATABASE_FILE):
            (build / name).replace(output_dir / name)


def make_embedder(mock: bool) -> Embedder:
    if mock:
        return HashEmbedder()
    settings = get_settings()
    try:
        return load_local_embedder(settings.embedding_model, settings.model_cache_dir)
    except Exception as error:  # download, file and ONNX Runtime errors have no common base
        raise IngestionError(
            f"Could not load the embedding model {settings.embedding_model!r}: {error}"
        ) from error


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the guideline index.")
    parser.add_argument("--input", type=Path, default=RAW_GUIDELINES_DIR)
    parser.add_argument("--output", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--mock", action="store_true", help="use offline test embeddings")
    parser.add_argument(
        "--include-pdfs", action="store_true", help="also index unreviewed text from the PDFs"
    )
    args = parser.parse_args(argv)
    try:
        manifest = load_manifest(args.manifest)
        embedder = make_embedder(args.mock)
        chunks = build_chunks(load_passages(args.input, manifest, args.include_pdfs), manifest)
        write_index(args.output, chunks, manifest, embedder)
    except (IngestionError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    summary = {
        "chunks": len(chunks),
        "by_document": dict(Counter(chunk.doc_slug for chunk in chunks)),
        "largest_chunk_tokens": max(chunk.token_count for chunk in chunks),
        "embedding_model": embedder.name,
        "output": str(args.output),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
