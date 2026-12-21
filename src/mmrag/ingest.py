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
MIN_COLUMN_LINES = 5  # fewer lines than this side by side -> not treated as columns
MIN_GUTTER = 8  # points of white space between two text columns


def slugify(stem: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "-", stem).strip("-").lower()[:48] or "doc"


def doc_id_for(pdf_path: Path) -> str:
    """Stable, filesystem-safe id: slugified file stem + short content hash."""
    stem = slugify(pdf_path.stem)
    h = hashlib.sha1(pdf_path.read_bytes()).hexdigest()[:8]
    return f"{stem}-{h}"


def _lines(words: list[tuple], y_tol: float) -> list[list[tuple]]:
    """Group words into baseline-aligned lines, each sorted left to right."""
    lines: list[list[tuple]] = []
    for w in sorted(words, key=lambda w: (w[3], w[0])):
        if lines and abs(lines[-1][0][3] - w[3]) <= y_tol:
            lines[-1].append(w)
        else:
            lines.append([w])
    return [sorted(line, key=lambda w: w[0]) for line in lines]


def _is_word(token: str) -> bool:
    """A word rather than a figure or a note number: "Revenue", not "9,305" or "3(C)"."""
    token = token.lstrip("(‘’“”'\"•-–")
    return token[:1].isalpha()


def _is_column(lines: list[list[tuple]]) -> bool:
    """True if the lines read on their own: enough words, starting with text rather than figures."""
    if len(lines) < MIN_COLUMN_LINES:
        return False
    words = sum(_is_word(w[4]) for line in lines for w in line) / len(lines)
    lettered = sum(_is_word(line[0][4]) for line in lines) / len(lines)
    return words >= 3 and lettered >= 0.6


def _split_at(words: list[tuple], x: float, y_tol: float) -> tuple[float, float] | None:
    """The tallest band (top, bottom) in which ``x`` is a gutter between two columns."""
    half = MIN_GUTTER / 2
    walls = sorted({w[3] for w in words if w[0] < x + half and w[2] > x - half})
    # A run of figures right of the gutter is the value columns of one table: do not cut through it.
    run: list[float] = []
    for line in [*_lines([w for w in words if w[0] >= x], y_tol), None]:
        if line is not None and not _is_word(line[0][4]):
            run.append(line[0][3])
            continue
        if len(run) >= 3:
            walls += run
        run = []
    walls.sort()
    best = None
    for top, bottom in zip([float("-inf"), *walls], [*walls, float("inf")]):
        band = [w for w in words if top + y_tol < w[3] < bottom - y_tol]
        left = _lines([w for w in band if w[2] <= x], y_tol)
        right = _lines([w for w in band if w[0] >= x], y_tol)
        if _is_column(left) and _is_column(right) and (best is None or len(band) > best[0]):
            best = (len(band), top + y_tol, bottom - y_tol)
    return best[1:] if best else None


def _reading_order(words: list[tuple], y_tol: float, depth: int = 0) -> list[list[tuple]]:
    """Lines in reading order: columns one after another, table rows kept whole."""
    if depth < 8 and len(words) >= 6 * MIN_COLUMN_LINES:
        x0, x1 = min(w[0] for w in words), max(w[2] for w in words)
        best = None
        for i in range(3, 38):  # try a gutter every 2.5% of the width
            x = x0 + (x1 - x0) * i / 40
            if band := _split_at(words, x, y_tol):
                size = sum(band[0] < w[3] < band[1] for w in words)
                if best is None or size > best[0]:
                    best = (size, x, band)
        if best:
            _, x, (top, bottom) = best
            inside = [w for w in words if top < w[3] < bottom]
            parts = (
                [w for w in words if w[3] <= top],
                [w for w in inside if w[2] <= x],
                [w for w in inside if w[0] >= x],
                [w for w in words if w[3] >= bottom],
            )
            return [line for part in parts for line in _reading_order(part, y_tol, depth + 1)]
    return _lines(words, y_tol)


def page_text(page: "pymupdf.Page", y_tol: float = 3.0) -> str:
    """Page text in reading order, with table rows kept on one line.

    PyMuPDF's default output puts each table cell in its own block, which
    separates a row label from its values ("Revenue\n9,305\n8,185"). Grouping
    words by baseline restores "Revenue 9,305 8,185", but on its own it also
    reads straight across text columns and two-page spreads. So columns are
    split first, and only where both sides read as text.
    """
    words = page.get_text("words")  # x0, y0, x1, y1, word, block, line, word_no
    return "\n".join(" ".join(w[4] for w in line) for line in _reading_order(words, y_tol))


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

    ``text_mode`` controls the baseline's text: ``rows`` (default) follows
    columns and rebuilds table rows from word positions (see ``page_text``);
    ``blocks`` keeps PyMuPDF's own order.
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
