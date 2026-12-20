"""PDF -> page images (+ page text for the text-only baseline).

The multimodal pipeline only needs the rendered images: ColQwen2 embeds the
page pixels directly, so there is no OCR, layout parsing or chunking step.
The text is extracted anyway so that the text-only baseline sees the same
pages. Scanned pages with no text layer are OCR'd with Tesseract, otherwise
the baseline would be unfairly handicapped.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Iterable, Iterator
from pathlib import Path

import pymupdf
from PIL import Image

from .types import Page

log = logging.getLogger(__name__)

MIN_TEXT_CHARS = 30  # fewer characters than this -> treat the page as scanned


def slugify(stem: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "-", stem).strip("-").lower()[:48] or "doc"


def doc_id_for(pdf_path: Path) -> str:
    """Stable, filesystem-safe id: slugified file stem + short content hash."""
    stem = slugify(pdf_path.stem)
    h = hashlib.sha1(pdf_path.read_bytes()).hexdigest()[:8]
    return f"{stem}-{h}"


def page_text(page: "pymupdf.Page", y_tol: float = 3.0) -> str:
    """Page text with table rows kept on one line.

    PyMuPDF's default output puts each table cell in its own block, which
    separates a row label from its values ("Revenue\n9,305\n8,185"). Grouping
    words by baseline restores "Revenue 9,305 8,185", which gives the text-only
    baseline a fair chance on tables.
    """
    words = page.get_text("words")  # x0, y0, x1, y1, word, block, line, word_no
    if not words:
        return ""
    lines: list[list[tuple]] = []
    for w in sorted(words, key=lambda w: (w[3], w[0])):
        if lines and abs(lines[-1][0][3] - w[3]) <= y_tol:
            lines[-1].append(w)
        else:
            lines.append([w])
    return "\n".join(" ".join(x[4] for x in sorted(line, key=lambda x: x[0])) for line in lines)


def _find_tesseract() -> str | None:
    """$TESSERACT_CMD, then PATH, then the Windows installer's default folders.

    The UB-Mannheim Windows installer does not add Tesseract to PATH, so
    without this OCR silently turns off on Windows.
    """
    import os
    import shutil

    if os.environ.get("TESSERACT_CMD"):
        return os.environ["TESSERACT_CMD"]
    if found := shutil.which("tesseract"):
        return found
    for base in (os.environ.get("ProgramFiles"), os.environ.get("LOCALAPPDATA") and Path(os.environ["LOCALAPPDATA"]) / "Programs"):
        if base and (exe := Path(base) / "Tesseract-OCR" / "tesseract.exe").exists():
            return str(exe)
    return None


def ocr_image(image: Image.Image) -> str:
    try:
        import pytesseract
    except ImportError:  # pragma: no cover - optional
        log.warning("pytesseract not installed; skipping OCR")
        return ""
    if cmd := _find_tesseract():
        pytesseract.pytesseract.tesseract_cmd = cmd
    try:
        return pytesseract.image_to_string(image)
    except pytesseract.TesseractNotFoundError:  # pragma: no cover - env specific
        log.warning("tesseract binary not found; skipping OCR")
        return ""


def render_pdf(
    pdf_path: str | Path,
    out_dir: str | Path,
    dpi: int = 144,
    ocr_if_no_text: bool = True,
    max_pages: int | None = None,
    text_mode: str = "rows",
) -> list[Page]:
    """Render every page of ``pdf_path`` to PNG under ``out_dir/<doc_id>/``.

    ``text_mode`` controls the baseline's text: ``rows`` (default) rebuilds
    table rows from word positions; ``blocks`` keeps PyMuPDF's reading order,
    which suits multi-column narrative pages better.
    """
    pdf_path = Path(pdf_path)
    doc_id = doc_id_for(pdf_path)
    target = Path(out_dir) / doc_id
    target.mkdir(parents=True, exist_ok=True)

    pages: list[Page] = []
    with pymupdf.open(pdf_path) as doc:
        n = len(doc) if max_pages is None else min(len(doc), max_pages)
        for i in range(n):
            pg = doc[i]
            pix = pg.get_pixmap(dpi=dpi, alpha=False)
            img_path = target / f"{i + 1:04d}.png"
            pix.save(img_path)
            text = (page_text(pg) if text_mode == "rows" else pg.get_text("text")).strip()
            source = "pdf"
            if len(text) < MIN_TEXT_CHARS:
                if ocr_if_no_text:
                    with Image.open(img_path) as im:
                        text = ocr_image(im.convert("RGB")).strip()
                    source = "ocr" if text else "none"
                else:
                    source = "none" if not text else source
            pages.append(
                Page(
                    doc_id=doc_id,
                    page=i + 1,
                    image_path=str(img_path),
                    text=text,
                    text_source=source,
                    width=pix.width,
                    height=pix.height,
                )
            )
    log.info("rendered %d pages from %s", len(pages), pdf_path.name)
    return pages


def iter_pdfs(paths: Iterable[str | Path]) -> Iterator[Path]:
    for p in map(Path, paths):
        if p.is_dir():
            yield from sorted(q for q in p.rglob("*") if q.suffix.lower() == ".pdf")
        elif p.suffix.lower() == ".pdf":
            yield p


# --- manifest: the list of indexed pages (used by the text baseline and the API) ---


def write_manifest(pages: Iterable[Page], path: str | Path, append: bool = True) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = {p.key: p for p in read_manifest(path)} if append and path.exists() else {}
    for p in pages:
        existing[p.key] = p
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for p in existing.values():
            f.write(json.dumps(p.to_dict(), ensure_ascii=False) + "\n")
    tmp.replace(path)


def read_manifest(path: str | Path) -> list[Page]:
    path = Path(path)
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [Page.from_dict(json.loads(line)) for line in f if line.strip()]
