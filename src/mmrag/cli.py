"""Command line: ``python -m mmrag.cli ingest reports/`` and ``python -m mmrag.cli ask "..."``."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict
from pathlib import Path

from .config import Settings


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="mmrag")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ing = sub.add_parser("ingest", help="render, embed and index PDFs")
    ing.add_argument("paths", nargs="+", help="PDF files or folders")
    ing.add_argument("--max-pages", type=int, default=None)
    ing.add_argument("--summary", default=None, help="also write the page and report counts to this JSON file")
    ask = sub.add_parser("ask", help="answer a question")
    ask.add_argument("question")
    ask.add_argument("--text-baseline", action="store_true", help="use the text-only RAG baseline")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    from .pipeline import MultimodalRAG

    rag = MultimodalRAG(Settings.from_env())
    try:
        if args.cmd == "ingest":
            pages = rag.ingest(args.paths, max_pages=args.max_pages)
            docs = sorted({p.doc_id for p in pages})
            summary = json.dumps({"documents": docs, "pages_indexed": len(pages), "collection_size": rag.store.count()})
            print(summary)
            if args.summary:
                Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
                Path(args.summary).write_text(summary + "\n", encoding="utf-8")
        else:
            ans = rag.ask_text_baseline(args.question) if args.text_baseline else rag.ask(args.question)
            print(json.dumps(asdict(ans), indent=2, ensure_ascii=False))
    finally:
        rag.close()


if __name__ == "__main__":
    main()
