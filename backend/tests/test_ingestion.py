"""Tests for parsing, chunking and index building."""

import hashlib
import itertools
import json
import re
import shutil
from pathlib import Path

import pytest
from pdf_factory import write_pdf

from app.config import MANIFEST_PATH, RAW_GUIDELINES_DIR
from app.schemas.corpus import Chunk, Extraction, Manifest
from app.services import ingestion
from app.services.embeddings import HashEmbedder
from app.services.ingestion import (
    MAX_CHUNK_TOKENS,
    OVERLAP_TOKENS,
    IngestionError,
    Passage,
    build_chunks,
    load_passages,
    main,
    parse_excerpts,
    parse_pdf,
    split_text,
)
from app.services.text import approximate_tokens, search_terms, squash

MARKED = "<!-- source: who_chw_2011 -->\n# Treat\n## Zinc\n<!-- page: 70 | pdf_page: 72 -->\n"


@pytest.fixture(scope="module")
def chunks(index_dir: Path) -> list[Chunk]:
    lines = (index_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
    return [Chunk.model_validate_json(line) for line in lines]


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    """A private copy of the manifest and excerpts that a test may change."""
    raw = tmp_path / "raw"
    raw.mkdir()
    shutil.copy(RAW_GUIDELINES_DIR / "seed_who_chw_protocols.md", raw)
    shutil.copy(MANIFEST_PATH, tmp_path / "manifest.json")
    return tmp_path


def run(workspace: Path, *extra: str) -> int:
    paths = ["--input", "raw", "--output", "out", "--manifest", "manifest.json"]
    arguments = [a if a.startswith("--") else str(workspace / a) for a in paths]
    return main([*arguments, *extra])


# --- The committed corpus ---


def test_every_required_topic_is_covered(chunks: list[Chunk]) -> None:
    sections = " | ".join(chunk.section.lower() for chunk in chunks)
    for topic in ("danger sign", "antimalarial", "fast breathing", "ors", "zinc", "muac"):
        assert topic in sections
    assert "after delivery: advise on danger signs" in sections


def test_chunks_are_fully_attributed(chunks: list[Chunk], manifest: Manifest) -> None:
    assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)
    for chunk in chunks:
        document = manifest.document(chunk.doc_slug)
        assert re.fullmatch(rf"{chunk.doc_slug}_p{chunk.pdf_page:03d}_c\d{{3}}", chunk.chunk_id)
        assert chunk.doc_title == document.title
        assert chunk.source_url == document.landing_url
        assert chunk.section and chunk.page and chunk.text
        assert chunk.token_count <= MAX_CHUNK_TOKENS
        assert chunk.extraction is Extraction.VERIFIED_EXCERPT


def test_chunks_say_no_clinician_has_reviewed_them(chunks: list[Chunk]) -> None:
    assert not any(chunk.clinically_reviewed for chunk in chunks)


def test_page_label_and_pdf_page_are_kept_apart(chunks: list[Chunk]) -> None:
    by_id = {chunk.chunk_id: chunk for chunk in chunks}
    assert by_id["who_chw_2011_p072_c001"].page == "70"
    assert by_id["who_pcpnc_2015_p091_c001"].page == "D28"


def test_only_the_community_manual_gives_conflicting_doses(chunks: list[Chunk]) -> None:
    """IMCI 2014 gives zinc for 14 days and three amoxicillin tablets from age 3."""
    zinc = next(c for c in chunks if c.section.endswith("Give zinc supplement"))
    assert "1 dose daily for 10 days" in zinc.text
    assert "Age 2 months up to 6 months - ½ tablet (total 5 tablets)" in zinc.text
    imci = " ".join(c.text.lower() for c in chunks if c.doc_slug == "who_imci_2014")
    assert "zinc" not in imci and "amoxicillin" not in imci


def test_committed_excerpts_match_the_verified_hash(manifest: Manifest) -> None:
    seed = (RAW_GUIDELINES_DIR / manifest.seed.filename).read_bytes()
    assert hashlib.sha256(seed).hexdigest() == manifest.seed.sha256


def test_rebuilding_gives_identical_files(index_dir: Path, tmp_path: Path) -> None:
    assert main(["--mock", "--output", str(tmp_path)]) == 0
    for name in ("chunks.jsonl", "embeddings.npy", "bm25.pkl"):
        assert (tmp_path / name).read_bytes() == (index_dir / name).read_bytes()
    assert (tmp_path / "corpus.db").exists()


# --- Refusing unsafe input ---


@pytest.mark.parametrize(
    "text",
    [
        "Some advice.",
        "<!-- source: who_chw_2011 -->\n# Heading\nNo page marker.",
        "<!-- source: who_chw_2011 -->\n<!-- page: 70 | pdf_page: 72 -->\nNo heading.",
        f"{MARKED}Fine.\n## Next section\nThe page marker does not carry over.",
        "<!-- source: unknown_doc -->\n# Heading",
    ],
)
def test_unattributed_text_is_rejected(text: str, manifest: Manifest) -> None:
    with pytest.raises(IngestionError):
        parse_excerpts(text, manifest)


def test_ordinary_comments_are_ignored(manifest: Manifest) -> None:
    (passage,) = parse_excerpts(f"<!-- a\nnote -->\n{MARKED}Give zinc.", manifest)
    assert (passage.section, passage.page, passage.pdf_page) == ("Treat > Zinc", "70", 72)
    assert passage.text == "Give zinc."


def test_edited_excerpts_must_be_verified_again(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    seed = workspace / "raw" / "seed_who_chw_protocols.md"
    seed.write_text(seed.read_text("utf-8").replace("for 10 days", "for 30 days"), "utf-8")

    assert run(workspace, "--mock") == 1
    assert "has changed since it was checked" in capsys.readouterr().err
    assert not (workspace / "out").exists()


def test_unregistered_files_are_rejected(
    workspace: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (workspace / "raw" / "blog_post.md").write_text("Take two tablets.", "utf-8")

    assert run(workspace, "--mock") == 1
    assert "blog_post.md" in capsys.readouterr().err


def test_real_embeddings_use_the_configured_local_model(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    loaded: list[tuple[str, Path]] = []

    def fake_load(model_name: str, cache_dir: Path) -> HashEmbedder:
        loaded.append((model_name, cache_dir))
        return HashEmbedder()

    monkeypatch.setenv("EMBEDDING_MODEL", "some/model")
    monkeypatch.setenv("MODEL_CACHE_DIR", str(workspace / "models"))
    monkeypatch.setattr(ingestion, "load_local_embedder", fake_load)

    assert run(workspace) == 0
    assert loaded == [("some/model", workspace / "models")]


def test_a_model_that_cannot_be_loaded_is_reported(
    workspace: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def broken_load(model_name: str, cache_dir: Path) -> HashEmbedder:
        raise ValueError("no such model")

    monkeypatch.setattr(ingestion, "load_local_embedder", broken_load)

    assert run(workspace) == 1
    assert "no such model" in capsys.readouterr().err


def test_a_broken_manifest_is_reported(workspace: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (workspace / "manifest.json").write_text("{}", "utf-8")
    assert run(workspace, "--mock") == 1
    assert "Cannot read the manifest" in capsys.readouterr().err


# --- PDFs ---


def add_pdf(workspace: Path) -> None:
    pdf = workspace / "raw" / "pdf" / "who_chw_2011.pdf"
    pdf.parent.mkdir()
    write_pdf(pdf, [["GIVE ORAL REHYDRATION", "Give small sips."], ["Then wait."]])
    data = json.loads((workspace / "manifest.json").read_text("utf-8"))
    data["documents"][0]["sha256"] = hashlib.sha256(pdf.read_bytes()).hexdigest()
    (workspace / "manifest.json").write_text(json.dumps(data), "utf-8")


def test_pdfs_are_indexed_only_on_request(workspace: Path) -> None:
    add_pdf(workspace)

    assert run(workspace, "--mock") == 0
    assert "pdf_text" not in (workspace / "out" / "chunks.jsonl").read_text("utf-8")

    assert run(workspace, "--mock", "--include-pdfs") == 0
    lines = (workspace / "out" / "chunks.jsonl").read_text("utf-8").splitlines()
    added = [c for c in map(Chunk.model_validate_json, lines) if c.extraction == "pdf_text"]
    assert [c.chunk_id for c in added] == ["who_chw_2011_p001_c001", "who_chw_2011_p002_c001"]
    assert not any(c.clinically_reviewed for c in added)


def test_a_pdf_that_differs_from_the_manifest_is_rejected(
    workspace: Path, manifest: Manifest
) -> None:
    add_pdf(workspace)
    with pytest.raises(IngestionError, match="does not match"):
        load_passages(workspace / "raw", manifest, include_pdfs=True)


def test_pdf_headings_carry_over_to_the_next_page(tmp_path: Path) -> None:
    pdf = tmp_path / "doc.pdf"
    write_pdf(pdf, [["GIVE ORAL REHYDRATION", "Give small sips."], ["Then wait."]])
    first, second = parse_pdf(pdf, "who_chw_2011")
    assert (first.section, first.pdf_page, first.text) == (
        "GIVE ORAL REHYDRATION",
        1,
        "Give small sips.",
    )
    assert (second.section, second.pdf_page) == ("GIVE ORAL REHYDRATION", 2)
    assert first.page is None, "a printed page number must not be guessed"


# --- Chunking ---


def test_dose_tables_are_not_split() -> None:
    filler = " ".join(["word"] * 490)
    table = "Give once daily:\n- Age 2 months - 1 tablet\n- Age 3 years - 2 tablets"
    pieces = split_text(f"{filler}\n\n{table}")
    assert len(pieces) == 2
    assert table in pieces[1]


def test_long_text_is_split_with_overlap() -> None:
    paragraphs = [f"Paragraph {n}. " + "word " * 45 + "end." for n in range(30)]
    pieces = split_text("\n\n".join(paragraphs))
    assert len(pieces) > 2
    assert all(approximate_tokens(piece) <= MAX_CHUNK_TOKENS for piece in pieces)
    for before, after in itertools.pairwise(pieces):
        shared = after.split("\n\n")[0]
        assert shared.splitlines()[-1] in before
        assert approximate_tokens(shared) <= OVERLAP_TOKENS
    assert all(any(f"Paragraph {n}." in piece for piece in pieces) for n in range(30))


@pytest.mark.parametrize("separator", ["\n", ". ", " "])
def test_one_huge_paragraph_still_fits(separator: str) -> None:
    text = separator.join(f"word{n}" for n in range(1500))
    pieces = split_text(text)
    assert all(approximate_tokens(piece) <= MAX_CHUNK_TOKENS for piece in pieces)
    joined = " ".join(pieces)
    assert all(re.search(rf"\bword{n}\b", joined) for n in range(1500))


def test_ids_count_up_within_a_page(manifest: Manifest) -> None:
    def passage(page: int) -> Passage:
        return Passage("who_chw_2011", "S", "1", page, "Text.", Extraction.VERIFIED_EXCERPT)

    ids = [c.chunk_id for c in build_chunks([passage(3), passage(3), passage(4)], manifest)]
    assert ids == ["who_chw_2011_p003_c001", "who_chw_2011_p003_c002", "who_chw_2011_p004_c001"]


# --- Text helpers ---


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("diarrhea", "Diarrhoea"),
        ("breastfeeding", "breastfeed"),
        ("convulsions", "convulsion"),
        ("ƙasa ɗaya", "kasa daya"),
        ("½ tablet", "1/2 tablets"),
    ],
)
def test_spelling_variants_match(left: str, right: str) -> None:
    assert search_terms(left) == search_terms(right)


def test_squash_ignores_spacing_and_ligatures() -> None:
    assert squash("Give \ufb01 rst\ndose") == "Givefirstdose"
