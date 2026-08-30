"""
Document loading.

Reads raw policy/regulatory documents from disk. Kept deliberately simple
(plain text + PDF) so the ingestion pipeline is easy to extend - add a new
`_load_*` function and register its extension below to support new formats
(e.g. .docx, .html) without touching any other module.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator


@dataclass
class RawDocument:
    """A single source document before chunking."""

    doc_id: str  # stable identifier, e.g. filename without extension
    source_path: str  # original file path, kept for citation display
    text: str


def _load_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _load_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover
        raise ImportError("pypdf is required to load PDF files. Install it with: pip install pypdf") from exc

    reader = PdfReader(str(path))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


_LOADERS = {
    ".txt": _load_txt,
    ".md": _load_txt,
    ".pdf": _load_pdf,
}


def load_documents(directory: Path) -> Iterator[RawDocument]:
    """
    Yield a RawDocument for every supported file found in `directory`.

    Unsupported file extensions are skipped with no error, so a mixed folder
    (e.g. containing a README) does not break ingestion.
    """
    directory = Path(directory)
    if not directory.exists():
        raise FileNotFoundError(f"Document directory not found: {directory}")

    for path in sorted(directory.iterdir()):
        if path.is_dir():
            continue
        loader = _LOADERS.get(path.suffix.lower())
        if loader is None:
            continue
        text = loader(path).strip()
        if not text:
            continue
        yield RawDocument(doc_id=path.stem, source_path=str(path), text=text)
