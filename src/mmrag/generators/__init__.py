from .base import Generator
from .extractive import ExtractiveGenerator


def build_generator(settings) -> Generator:
    if settings.generator == "extractive":
        return ExtractiveGenerator()
    if settings.generator == "qwen_vl":
        from .qwen_vl import QwenVLGenerator

        return QwenVLGenerator(
            settings.vlm_model,
            device=settings.vlm_device or settings.device,
            dtype=settings.vlm_dtype or settings.dtype,
            vision_dtype=settings.vlm_vision_dtype,
            max_new_tokens=settings.max_new_tokens,
            scale_spreads=settings.vlm_scale_spreads,
        )
    if settings.generator == "openai":
        from .openai_compat import OpenAICompatGenerator

        return OpenAICompatGenerator(
            base_url=settings.openai_base_url or None,
            model=settings.openai_model or settings.vlm_model,
            max_new_tokens=settings.max_new_tokens,
        )
    raise ValueError(f"unknown generator: {settings.generator!r}")


__all__ = ["Generator", "ExtractiveGenerator", "build_generator"]
