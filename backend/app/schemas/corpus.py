"""Models for the source manifest, the guideline chunks and retrieval results."""

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

SHA256_PATTERN = r"^[0-9a-f]{64}$"


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SourceDocument(StrictModel):
    """An official WHO publication that guideline text may come from."""

    doc_slug: str = Field(pattern=r"^[a-z0-9_]+$")
    title: str
    publisher: str
    version: str
    isbn: str
    landing_url: str
    url: str
    license: str
    filename: str = Field(pattern=r"^[a-z0-9_]+\.pdf$")
    sha256: str = Field(pattern=SHA256_PATTERN)
    notes: str = ""


class SeedFile(StrictModel):
    """The committed excerpts. ``sha256`` is the last version checked against the PDFs."""

    filename: str
    sha256: str = Field(pattern=rf"{SHA256_PATTERN}|^$")
    clinically_reviewed: bool


class Manifest(StrictModel):
    schema_version: int
    seed: SeedFile
    documents: list[SourceDocument]

    def document(self, doc_slug: str) -> SourceDocument:
        for document in self.documents:
            if document.doc_slug == doc_slug:
                return document
        raise KeyError(f"{doc_slug!r} is not registered in the manifest")


class Extraction(StrEnum):
    """How a chunk's text was obtained."""

    VERIFIED_EXCERPT = "verified_excerpt"
    PDF_TEXT = "pdf_text"


class Chunk(StrictModel):
    """A citable passage from exactly one page and section of one document."""

    chunk_id: str
    doc_slug: str
    doc_title: str
    section: str
    page: str | None = Field(description='Page as printed, e.g. "58" or "D28"')
    pdf_page: int = Field(ge=1)
    text: str
    token_count: int
    source_url: str
    extraction: Extraction
    clinically_reviewed: bool


class RetrievedChunk(StrictModel):
    chunk: Chunk
    rrf_score: float
    dense_score: float
    bm25_score: float


class RetrievalResult(StrictModel):
    chunks: list[RetrievedChunk]
    max_dense_score: float
    max_bm25_score: float
    lexical_coverage: float = Field(
        description="Share of the query's informative words found in the best-matching chunk"
    )
    low_retrieval_confidence: bool
