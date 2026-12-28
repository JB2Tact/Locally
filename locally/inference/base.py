"""Backend-neutral inference interface for Locally Core."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Sequence

if TYPE_CHECKING:
    from locally.config import AppConfig


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str


@dataclass(frozen=True)
class GenerationRequest:
    messages: tuple[ChatMessage, ...]
    max_new_tokens: int
    temperature: float = 0.0
    seed: int = 42
    gbnf_grammar: str | None = None
    json_schema: dict[str, Any] | None = None
    timeout_seconds: float | None = 60.0
    case_id: str | None = None
    reset_kv_cache: bool = True


@dataclass(frozen=True)
class UsageStats:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


@dataclass(frozen=True)
class TimingStats:
    ttft_ms: float | None
    total_ms: float
    prompt_eval_ms: float | None = None
    eval_ms: float | None = None
    prompt_tokens_per_sec: float | None = None
    completion_tokens_per_sec: float | None = None


@dataclass(frozen=True)
class GenerationReply:
    text: str
    finish_reason: str
    usage: UsageStats
    timings: TimingStats
    backend_mode: str  # "live" or "fake"
    prompt_cache_reused: bool | None = False
    raw_timings: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RuntimeInfo:
    backend_name: str
    backend_mode: str  # "live" or "fake"
    binding_version: str | None
    llama_cpp_build_info: str | None
    requested_accelerator: str
    effective_accelerator: str
    requested_n_gpu_layers: int
    effective_n_gpu_layers: int | None
    gpu_offload_confirmed: bool
    requested_n_ctx: int
    effective_n_ctx: int
    requested_n_batch: int
    effective_n_batch: int
    requested_n_ubatch: int
    effective_n_ubatch: int
    n_threads: int | None
    logits_all: bool
    chat_template: str | None
    model_id: str
    model_path: str
    model_sha256: str
    quantization: str
    load_ms: float
    kv_cache_theoretical_bytes: int | None = None
    warnings: tuple[str, ...] = ()
    gpu_offload_evidence: str = "unverified"
    use_mmap: bool = True


class InferenceBackend(ABC):
    """Smallest replaceable inference interface: load, count_tokens, generate, close."""

    @abstractmethod
    def load(self, config: AppConfig) -> RuntimeInfo:
        """Verify local asset, initialize once, and report requested vs effective settings."""

    @abstractmethod
    def count_tokens(self, messages: Sequence[ChatMessage]) -> int:
        """Count tokens including the actual chat template and special tokens."""

    @abstractmethod
    def generate(self, request: GenerationRequest) -> GenerationReply:
        """Execute one bounded, non-overlapping generation from clean sequence state."""

    @abstractmethod
    def close(self) -> None:
        """Release model resources safely. Calling close() multiple times must be safe."""

    def resize_context(self, new_n_ctx: int) -> RuntimeInfo:
        """Resize active KV context window in-place while preserving loaded model weights.

        Backends that do not support in-place context resizing raise NotImplementedError
        so callers can fall back to close()+load().
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement resize_context().")

    def __enter__(self) -> "InferenceBackend":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
