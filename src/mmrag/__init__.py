"""mmrag: multimodal RAG over financial report PDFs."""

from .config import Settings
from .types import Answer, Hit, Page

__version__ = "0.1.0"
__all__ = ["Settings", "Answer", "Hit", "Page", "MultimodalRAG"]


def __getattr__(name):  # lazy import keeps `import mmrag` light
    if name == "MultimodalRAG":
        from .pipeline import MultimodalRAG

        return MultimodalRAG
    raise AttributeError(name)
