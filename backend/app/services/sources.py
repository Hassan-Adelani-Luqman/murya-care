"""Download the WHO source PDFs and check the committed excerpts against them.

python -m app.services.sources download
python -m app.services.sources verify
"""

import argparse
import hashlib
import sys
from pathlib import Path

import httpx
from pypdf import PdfReader

from app.config import MANIFEST_PATH, RAW_GUIDELINES_DIR
from app.schemas.corpus import Manifest
from app.services.ingestion import IngestionError, load_manifest, parse_excerpts
from app.services.text import squash


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(manifest: Manifest, pdf_dir: Path, client: httpx.Client) -> None:
    """Fetch any missing PDF. A file that does not match the manifest is never kept."""
    pdf_dir.mkdir(parents=True, exist_ok=True)
    for document in manifest.documents:
        target = pdf_dir / document.filename
        if target.exists() and sha256_of(target) == document.sha256:
            print(f"{document.filename}: already downloaded")
            continue
        response = client.get(document.url)
        response.raise_for_status()
        found = hashlib.sha256(response.content).hexdigest()
        if found != document.sha256:
            raise IngestionError(
                f"{document.filename}: the download does not match the manifest "
                f"(expected {document.sha256}, got {found}). WHO may have replaced the file."
            )
        target.write_bytes(response.content)
        print(f"{document.filename}: downloaded")


def find_mismatches(seed_text: str, manifest: Manifest, pdf_dir: Path) -> list[str]:
    """Return a message for every excerpt line that is not on the page it cites."""
    readers: dict[str, PdfReader] = {}
    problems = []
    for excerpt in parse_excerpts(seed_text, manifest):
        document = manifest.document(excerpt.doc_slug)
        if excerpt.doc_slug not in readers:
            path = pdf_dir / document.filename
            if not path.exists():
                raise IngestionError(f"{path} is missing. Run the download command first.")
            if sha256_of(path) != document.sha256:
                raise IngestionError(f"{path} does not match the manifest. Download it again.")
            readers[excerpt.doc_slug] = PdfReader(path)
        where = f"{excerpt.doc_slug} PDF page {excerpt.pdf_page}"
        page_text = squash(readers[excerpt.doc_slug].pages[excerpt.pdf_page - 1].extract_text())
        for line in excerpt.text.splitlines():
            if squash(line.removeprefix("- ")) not in page_text:
                problems.append(f"{where}: {line!r}")
    return problems


def verify(manifest_path: Path, raw_dir: Path) -> int:
    """Check every excerpt line and, if all match, record the file's hash in the manifest."""
    manifest = load_manifest(manifest_path)
    seed_path = raw_dir / manifest.seed.filename
    problems = find_mismatches(seed_path.read_text(encoding="utf-8"), manifest, raw_dir / "pdf")
    if problems:
        print("These lines are not on the page they cite:", *problems, sep="\n  ")
        return 1
    seed = manifest.seed.model_copy(update={"sha256": sha256_of(seed_path)})
    updated = manifest.model_copy(update={"seed": seed})
    manifest_path.write_text(updated.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print("Every excerpt line matches its source page. Manifest updated.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("command", choices=["download", "verify"])
    command = parser.parse_args().command
    try:
        if command == "verify":
            return verify(MANIFEST_PATH, RAW_GUIDELINES_DIR)
        headers = {"User-Agent": "muryacare-ingestion/0.1"}
        with httpx.Client(follow_redirects=True, timeout=120, headers=headers) as client:
            download(load_manifest(MANIFEST_PATH), RAW_GUIDELINES_DIR / "pdf", client)
    except (IngestionError, httpx.HTTPError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
