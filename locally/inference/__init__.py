"""Inference backend factory and public backend-neutral types."""

from locally.inference.base import (
    ChatMessage,
    GenerationReply,
    GenerationRequest,
    InferenceBackend,
    RuntimeInfo,
    TimingStats,
    UsageStats,
)
from locally.inference.fake import FakeBackend


def create_backend(backend_name: str) -> InferenceBackend:
    """Create a backend by name without eagerly importing llama_cpp."""
    normalized = backend_name.strip().lower()
    if normalized == "fake":
        return FakeBackend()
    if normalized == "embedded":
        from locally.inference.embedded import EmbeddedLlamaBackend

        return EmbeddedLlamaBackend()
    raise ValueError(f"Unknown inference backend: {backend_name!r}")


__all__ = [
    "ChatMessage",
    "FakeBackend",
    "GenerationReply",
    "GenerationRequest",
    "InferenceBackend",
    "RuntimeInfo",
    "TimingStats",
    "UsageStats",
    "create_backend",
]
