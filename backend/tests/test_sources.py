"""Tests for downloading the WHO PDFs and checking excerpts against them."""

import hashlib
from pathlib import Path

import httpx
import pytest
from pdf_factory import write_pdf

from app.schemas.corpus import Manifest
from app.services.ingestion import IngestionError, load_manifest
from app.services.sources import download, find_mismatches, verify

SEED = """<!-- source: who_chw_2011 -->
# Zinc
<!-- page: 70 | pdf_page: 2 -->
Give zinc:
- Age 6 months - 1 tablet
"""


@pytest.fixture
def one_document(manifest: Manifest, tmp_path: Path) -> Manifest:
    """A manifest whose only source is a small PDF in ``tmp_path / "pdf"``."""
    pdf_dir = tmp_path / "pdf"
    pdf_dir.mkdir()
    pdf = pdf_dir / "who_chw_2011.pdf"
    write_pdf(pdf, [["Cover"], ["Give zinc:", "Age 6 months -", "1 tablet"]])
    digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
    document = manifest.document("who_chw_2011").model_copy(update={"sha256": digest})
    return manifest.model_copy(update={"documents": [document]})


def test_matching_excerpts_pass(one_document: Manifest, tmp_path: Path) -> None:
    assert find_mismatches(SEED, one_document, tmp_path / "pdf") == []


@pytest.mark.parametrize(
    ("old", "new"), [("1 tablet", "2 tablets"), ("pdf_page: 2", "pdf_page: 1")]
)
def test_wrong_text_or_page_is_caught(
    one_document: Manifest, tmp_path: Path, old: str, new: str
) -> None:
    assert find_mismatches(SEED.replace(old, new), one_document, tmp_path / "pdf")


def test_verify_records_the_hash_only_when_everything_matches(
    one_document: Manifest, tmp_path: Path
) -> None:
    path = tmp_path / "manifest.json"
    path.write_text(one_document.model_dump_json(), "utf-8")
    seed = tmp_path / one_document.seed.filename

    seed.write_text(SEED.replace("1 tablet", "9 tablets"), "utf-8")
    assert verify(path, tmp_path) == 1
    assert load_manifest(path) == one_document

    seed.write_text(SEED, "utf-8")
    assert verify(path, tmp_path) == 0
    assert load_manifest(path).seed.sha256 == hashlib.sha256(seed.read_bytes()).hexdigest()


def test_verify_needs_the_exact_pdf(one_document: Manifest, tmp_path: Path) -> None:
    pdf = tmp_path / "pdf" / "who_chw_2011.pdf"
    pdf.write_bytes(pdf.read_bytes() + b" ")
    with pytest.raises(IngestionError, match="does not match"):
        find_mismatches(SEED, one_document, tmp_path / "pdf")
    pdf.unlink()
    with pytest.raises(IngestionError, match="is missing"):
        find_mismatches(SEED, one_document, tmp_path / "pdf")


def test_download_keeps_only_files_that_match(one_document: Manifest, tmp_path: Path) -> None:
    original = (tmp_path / "pdf" / "who_chw_2011.pdf").read_bytes()
    served = [b"not the manual", original]
    transport = httpx.MockTransport(lambda _: httpx.Response(200, content=served.pop(0)))
    target = tmp_path / "new"
    with httpx.Client(transport=transport) as client:
        with pytest.raises(IngestionError, match="does not match the manifest"):
            download(one_document, target, client)
        assert list(target.iterdir()) == []
        download(one_document, target, client)
        download(one_document, target, client)  # Already there, so nothing is requested.
    assert (target / "who_chw_2011.pdf").read_bytes() == original
