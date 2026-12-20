import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture(scope="session")
def synthetic(tmp_path_factory):
    """Three 4-page synthetic reports + 18 questions (see scripts/make_synthetic_reports.py)."""
    import make_synthetic_reports

    out = tmp_path_factory.mktemp("synthetic")
    make_synthetic_reports.main(["--out", str(out), "--n", "3"])
    return out


@pytest.fixture
def settings(tmp_path):
    from mmrag.config import Settings

    return Settings(data_dir=tmp_path / "data", collection="test", prefetch_k=0)


@pytest.fixture(scope="session")
def indexed(synthetic, tmp_path_factory):
    """A pipeline (hashing embedder + extractive generator) with the synthetic reports indexed."""
    from mmrag.config import Settings
    from mmrag.pipeline import MultimodalRAG

    s = Settings(data_dir=tmp_path_factory.mktemp("data"), collection="e2e", prefetch_k=0)
    rag = MultimodalRAG(s)
    pages = rag.ingest([synthetic / "pdfs"])
    return rag, pages
