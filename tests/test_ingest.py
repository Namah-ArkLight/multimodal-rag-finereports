from mmrag.ingest import doc_id_for, read_manifest, render_pdf, write_manifest


def test_render_and_text_sources(synthetic, tmp_path):
    pdf = next((synthetic / "pdfs").glob("kestrel*.pdf"))
    pages = render_pdf(pdf, tmp_path, dpi=100)
    assert [p.page for p in pages] == [1, 2, 3, 4]
    assert all((tmp_path / p.doc_id).exists() for p in pages)
    assert pages[0].text_source == "pdf" and "order book" in pages[0].text
    assert "Revenue from operations" in pages[1].text
    # chart page has only a caption and the scanned page has no text layer -> OCR
    assert pages[2].text_source == "ocr"
    assert pages[3].text_source == "ocr" and "GENERAL MEETING" in pages[3].text.upper()
    assert pages[0].width > 0 and pages[0].height > pages[0].width


def test_doc_id_is_stable(synthetic):
    pdf = next((synthetic / "pdfs").glob("*.pdf"))
    assert doc_id_for(pdf) == doc_id_for(pdf)
    assert doc_id_for(pdf).startswith(pdf.stem.replace("_", "-"))


def test_manifest_roundtrip_and_dedup(synthetic, tmp_path):
    pdf = next((synthetic / "pdfs").glob("*.pdf"))
    pages = render_pdf(pdf, tmp_path / "pages", dpi=72, ocr_if_no_text=False)
    m = tmp_path / "index" / "pages.jsonl"
    write_manifest(pages, m)
    write_manifest(pages, m)  # re-ingest must not duplicate
    back = read_manifest(m)
    assert [p.key for p in back] == [p.key for p in pages]
    assert back[1].text == pages[1].text


def test_rows_mode_keeps_table_rows_together(synthetic, tmp_path):
    pdf = next((synthetic / "pdfs").glob("kestrel*.pdf"))
    rows = render_pdf(pdf, tmp_path / "a", dpi=72, max_pages=2)[1].text
    blocks = render_pdf(pdf, tmp_path / "b", dpi=72, max_pages=2, text_mode="blocks")[1].text
    row_line = next(line for line in rows.splitlines() if line.startswith("Revenue from operations"))
    assert any(ch.isdigit() for ch in row_line)  # label and values on one line
    assert "Revenue from operations\n" in blocks  # PyMuPDF's default splits the cells
