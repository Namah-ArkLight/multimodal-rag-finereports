from .base import MultiVectorEmbedder
from .hashing import HashingEmbedder


def build_embedder(settings) -> MultiVectorEmbedder:
    if settings.embedder == "hashing":
        return HashingEmbedder()
    if settings.embedder == "colqwen2":
        from .colqwen import ColQwen2Embedder

        return ColQwen2Embedder(settings.colqwen_model, device=settings.device, dtype=settings.dtype)
    raise ValueError(f"unknown embedder: {settings.embedder!r}")


__all__ = ["MultiVectorEmbedder", "HashingEmbedder", "build_embedder"]
