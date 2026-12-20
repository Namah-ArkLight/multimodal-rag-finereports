"""Generate small synthetic "annual report" PDFs plus matching questions.

These are test fixtures for the CPU pipeline (CI and the smoke run), not a
benchmark: the companies are fictional and every figure is drawn from a
seeded random generator. Each report has four pages that stress different
parts of a document pipeline:

1. narrative text (chairman's letter)      -> normal text layer
2. financial-highlights table              -> text layer, tabular layout
3. segment revenue bar chart               -> values only exist as pixels
4. scanned notice (image of text)          -> no text layer, needs OCR

    python scripts/make_synthetic_reports.py --out data/synthetic --n 3
"""

from __future__ import annotations

import argparse
import io
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.utils import ImageReader  # noqa: E402
from reportlab.pdfgen import canvas  # noqa: E402

NAMES = ["Kestrel Rail Systems", "Indigo Freight Logistics", "Saffron Power Grid", "Tamarind Telecom", "Banyan Metro Works"]
SEGMENTS = ["Signalling", "Rolling Stock", "Services", "Digital"]


def _font(size: int):
    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _chart_png(company: str, fy: int, seg_rev: dict[str, int]) -> bytes:
    fig, ax = plt.subplots(figsize=(6.5, 4), dpi=150)
    bars = ax.bar(list(seg_rev), list(seg_rev.values()), color="#3b6ea5")
    ax.bar_label(bars, labels=[f"{v:,}" for v in seg_rev.values()], fontsize=11)
    ax.set_title(f"{company}: segment revenue FY{fy} (Rs crore)", fontsize=12)
    ax.set_ylabel("Rs crore")
    ax.spines[["top", "right"]].set_visible(False)
    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def _scanned_png(lines: list[str]) -> bytes:
    img = Image.new("L", (1240, 900), 248)
    d = ImageDraw.Draw(img)
    f = _font(30)
    y = 80
    for line in lines:
        d.text((90, y), line, fill=20, font=f)
        y += 60
    img = img.rotate(0.6, fillcolor=248)  # slight skew, like a scan
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def make_report(path: Path, company: str, fy: int, rng: random.Random) -> list[dict]:
    revenue = rng.randint(4_000, 20_000)
    ebitda_margin = round(rng.uniform(9, 24), 1)
    pat = int(revenue * rng.uniform(0.05, 0.12))
    employees = rng.randint(3_000, 30_000)
    order_book = rng.randint(10_000, 60_000)
    dividend = round(rng.uniform(1, 12), 1)
    shares = [rng.uniform(0.1, 1) for _ in SEGMENTS]
    seg_rev = {s: int(revenue * w / sum(shares)) for s, w in zip(SEGMENTS, shares)}
    top_seg = max(seg_rev, key=seg_rev.get)
    agm_day = rng.randint(2, 27)

    c = canvas.Canvas(str(path), pagesize=A4)
    W, H = A4
    # page 1: narrative
    c.setFont("Helvetica-Bold", 18)
    c.drawString(60, H - 80, f"{company} Limited - Annual Report FY{fy}")
    c.setFont("Helvetica", 11)
    text = c.beginText(60, H - 120)
    for line in [
        "Chairman's letter",
        "",
        f"Dear shareholders, FY{fy} was a year of steady execution for {company}.",
        f"We closed the year with an order book of Rs {order_book:,} crore and a team of {employees:,} employees.",
        "Our strategy remains focused on safety, digital signalling and long-term customer relationships.",
        f"The Board has recommended a final dividend of Rs {dividend} per equity share.",
    ]:
        text.textLine(line)
    c.drawText(text)
    c.showPage()

    # page 2: table (with the running header real reports carry)
    c.setFont("Helvetica", 8)
    c.drawString(60, H - 40, f"{company} Limited | Annual Report FY{fy}")
    c.setFont("Helvetica-Bold", 14)
    c.drawString(60, H - 80, f"Financial highlights FY{fy} (Rs crore unless stated)")
    rows = [
        ("Metric", f"FY{fy}", f"FY{fy - 1}"),
        ("Revenue from operations", f"{revenue:,}", f"{int(revenue / rng.uniform(1.05, 1.25)):,}"),
        ("EBITDA margin (%)", f"{ebitda_margin}", f"{round(ebitda_margin - rng.uniform(-2, 2), 1)}"),
        ("Profit after tax", f"{pat:,}", f"{int(pat / rng.uniform(1.0, 1.3)):,}"),
    ]
    c.setFont("Helvetica", 11)
    y = H - 120
    for r in rows:
        for x, cell in zip((60, 300, 420), r):
            c.drawString(x, y, cell)
        y -= 22
    c.showPage()

    # page 3: chart (no text layer except a short caption)
    c.drawImage(ImageReader(io.BytesIO(_chart_png(company, fy, seg_rev))), 50, H - 450, width=480, height=295)
    c.setFont("Helvetica", 9)
    c.drawString(60, H - 470, "Figure 3")
    c.showPage()

    # page 4: scanned notice (pure image)
    lines = [
        "NOTICE OF ANNUAL GENERAL MEETING",
        f"The AGM of {company} Limited will be held",
        f"on {agm_day} August {fy} at 11:00 AM IST",
        "through video conferencing.",
    ]
    c.drawImage(ImageReader(io.BytesIO(_scanned_png(lines))), 40, H - 560, width=515, height=374)
    c.showPage()
    c.save()

    doc = path.stem
    return [
        {"question": f"What was the revenue from operations of {company} in FY{fy}?", "answer": f"{revenue:,}", "type": "table", "doc": doc, "page": 2},
        {"question": f"What was the EBITDA margin of {company} in FY{fy}?", "answer": f"{ebitda_margin}", "type": "table", "doc": doc, "page": 2},
        {"question": f"How large was the order book of {company} at the end of FY{fy}?", "answer": f"{order_book:,}", "type": "text", "doc": doc, "page": 1},
        {"question": f"Which segment of {company} had the highest revenue in FY{fy}?", "answer": top_seg, "type": "chart", "doc": doc, "page": 3},
        {"question": f"What was the {SEGMENTS[0]} segment revenue of {company} in FY{fy}?", "answer": f"{seg_rev[SEGMENTS[0]]:,}", "type": "chart", "doc": doc, "page": 3},
        {"question": f"On what date in August is the {company} AGM?", "answer": f"{agm_day} August", "type": "text", "doc": doc, "page": 4},
    ]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args(argv)
    out = Path(args.out)
    (out / "pdfs").mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    qa = []
    for i, name in enumerate(NAMES[: args.n]):
        fy = 2024 - (i % 2)
        path = out / "pdfs" / f"{name.lower().replace(' ', '_')}_fy{fy}.pdf"
        qa += make_report(path, name, fy, rng)
    with (out / "qa.jsonl").open("w") as f:
        for j, q in enumerate(qa, 1):
            f.write(json.dumps({"id": f"s{j}", **q}) + "\n")
    print(f"wrote {args.n} PDFs and {len(qa)} questions to {out}")


if __name__ == "__main__":
    main()
