"""Document ingestion and normalization for TXT, Markdown, and PDF clinical documents."""

from __future__ import annotations

import re
from pathlib import Path

from .segmenter import Segment, segment_text

# Fixes English PDF line-break hyphenation like "treat-\nment" -> "treatment"
_DEHYPHEN_RE = re.compile(r"([A-Za-z])-\s*\n\s*([a-z])")
_MD_HEADING_RE = re.compile(r"^#{1,6}\s+", re.MULTILINE)
_PAGE_FOOTER_RE = re.compile(r"^\s*(?:Page\s+\d+(?:\s+of\s+\d+)?|\d+\s*/\s*\d+)\s*$", re.MULTILINE | re.IGNORECASE)


def clean_clinical_text(raw_text: str, is_markdown: bool = False) -> str:
    """Normalize line breaks, de-hyphenate wrapped English words, and drop boilerplate page footers."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = _DEHYPHEN_RE.sub(r"\1\2", text)
    text = _PAGE_FOOTER_RE.sub("", text)
    if is_markdown:
        text = _MD_HEADING_RE.sub("", text)
    return text.strip()


def _extract_pdf_text(path: Path) -> str:
    """Extract text from PDF using pypdf or PyMuPDF if installed."""
    try:
        import pypdf  # type: ignore[import-not-found]

        reader = pypdf.PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        return "\n\n".join(pages)
    except ImportError:
        pass

    try:
        import fitz  # type: ignore[import-not-found]

        doc = fitz.open(str(path))
        pages = [page.get_text("text") for page in doc]
        doc.close()
        return "\n\n".join(pages)
    except ImportError as exc:
        raise RuntimeError(
            "PDF ingestion requires optional dependency 'pypdf' or 'pymupdf' (pip install pypdf)."
        ) from exc


def ingest_document(path: str | Path) -> list[Segment]:
    """Ingest a .txt, .md, or .pdf file into deterministic anchored Segment objects."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".pdf":
        raw = _extract_pdf_text(p)
        cleaned = clean_clinical_text(raw, is_markdown=False)
    elif suffix in (".md", ".markdown"):
        raw = p.read_text(encoding="utf-8")
        cleaned = clean_clinical_text(raw, is_markdown=True)
    else:
        raw = p.read_text(encoding="utf-8")
        cleaned = clean_clinical_text(raw, is_markdown=False)
    return segment_text(cleaned)
