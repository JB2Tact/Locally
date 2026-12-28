"""Deterministic fake inference backend for offline testing without llama_cpp or GGUF files."""

from __future__ import annotations

import json
import re
import threading
import time
from typing import Callable, Sequence

from locally.config import AppConfig, ModelArchitecture
from locally.errors import (
    ConcurrencyError,
    ContextOverflowError,
    GenerationTimeoutError,
    LocallyError,
    ResourceLimitError,
)
from locally.inference.base import (
    ChatMessage,
    GenerationReply,
    GenerationRequest,
    InferenceBackend,
    RuntimeInfo,
    TimingStats,
    UsageStats,
)
from locally.prompts import render_qwen3_chatml

_TOKEN_RE = re.compile(r"<\|[^|]+\|>|[A-Za-z0-9_]+|[^\sA-Za-z0-9_]")

# Default Qwen3-4B-Instruct-2507 architecture parameters for theoretical KV cache checks.
QWEN3_4B_ARCH = ModelArchitecture(
    family="qwen3",
    n_layers=36,
    n_kv_heads=8,
    head_dim=128,
    kv_cache_dtype_bytes=2,
)


def _default_rule_responder(messages: Sequence[ChatMessage]) -> tuple[str, str]:
    """Deterministic response mapper for the synthetic Phase 1 A–F cases."""
    user_text = ""
    for msg in reversed(messages):
        if msg.role == "user":
            user_text = msg.content
            break
    # Extract active request if wrapped in a long inventory prompt.
    marker = "Active request:\n"
    if marker in user_text:
        user_text = user_text.split(marker, 1)[1]
    lower = user_text.lower()

    has_region = "region" in lower or "regional" in lower
    has_product = "product" in lower
    has_gross = "before refunds" in lower or "gross" in lower
    has_net = (
        "after refunds" in lower
        or "deduct refunds" in lower
        or "less refunds" in lower
        or "net" in lower
    )

    if has_region and not has_product:
        group = "Region"
    elif has_product and not has_region:
        group = "Product"
    else:
        group = None

    if has_gross and not has_net:
        metric = "gross"
    elif has_net and not has_gross:
        metric = "net"
    else:
        metric = None

    if group is not None and metric is not None:
        return json.dumps({"group": group, "metric": metric}), "stop"
    if group is None and metric is not None:
        return json.dumps({"clarify": "group"}), "stop"
    if metric is None and group is not None:
        return json.dumps({"clarify": "metric"}), "stop"
    return json.dumps({"clarify": "group"}), "stop"


class FakeBackend(InferenceBackend):
    """Testable in-memory backend enforcing the exact same lifecycle and boundary invariants."""

    def __init__(
        self,
        *,
        responder: Callable[[Sequence[ChatMessage]], tuple[str, str]] | None = None,
        delay_seconds: float = 0.0,
        fail_on_load: Exception | None = None,
        fail_on_generate: Exception | None = None,
        max_n_ctx_supported: int | None = None,
    ) -> None:
        self._responder = responder or _default_rule_responder
        self._delay_seconds = delay_seconds
        self._fail_on_load = fail_on_load
        self._fail_on_generate = fail_on_generate
        self._max_n_ctx_supported = max_n_ctx_supported

        self._loaded = False
        self._closed = False
        self._runtime_info: RuntimeInfo | None = None
        self._gen_lock = threading.Lock()
        self.generate_call_count = 0
        self.reset_count = 0
        self.close_call_count = 0
        self.resize_call_count = 0
        self.last_resize_mode: str | None = None
        self.last_resize_ms: float | None = None
        self.seen_requests: list[GenerationRequest] = []
        self._last_sequence_history: list[str] = []

    def load(self, config: AppConfig) -> RuntimeInfo:
        if self._fail_on_load is not None:
            raise self._fail_on_load
        if self._loaded and not self._closed:
            raise LocallyError("FakeBackend is already loaded.")
        if (
            self._max_n_ctx_supported is not None
            and config.inference.n_ctx > self._max_n_ctx_supported
        ):
            raise ResourceLimitError(
                f"Simulated allocation failure: requested n_ctx={config.inference.n_ctx} "
                f"exceeds limit {self._max_n_ctx_supported}."
            )

        start = time.perf_counter()
        self._loaded = True
        self._closed = False
        self._last_sequence_history = []
        load_ms = (time.perf_counter() - start) * 1000.0

        info = RuntimeInfo(
            backend_name="fake",
            backend_mode="fake",
            binding_version="fake-0.1.0",
            llama_cpp_build_info="FAKE_BACKEND_NO_NATIVE_ENGINE",
            requested_accelerator=config.model.accelerator,
            effective_accelerator=config.model.accelerator,
            requested_n_gpu_layers=config.model.n_gpu_layers,
            effective_n_gpu_layers=0 if config.model.accelerator == "cpu" else config.model.n_gpu_layers,
            gpu_offload_confirmed=False,
            requested_n_ctx=config.inference.n_ctx,
            effective_n_ctx=config.inference.n_ctx,
            requested_n_batch=config.inference.n_batch,
            effective_n_batch=config.inference.n_batch,
            requested_n_ubatch=config.inference.n_ubatch,
            effective_n_ubatch=config.inference.n_ubatch,
            n_threads=config.inference.n_threads,
            logits_all=config.inference.logits_all,
            chat_template="qwen3-chatml",
            model_id="Qwen3-4B-Instruct-2507 (fake)",
            model_path=str(config.model.path),
            model_sha256="fake-no-model-loaded",
            quantization="Q4_K_M",
            load_ms=round(load_ms, 3),
            kv_cache_theoretical_bytes=QWEN3_4B_ARCH.kv_bytes_for_context(config.inference.n_ctx),
            warnings=("Running FAKE backend — results do not certify hardware or live model accuracy.",),
        )
        self._runtime_info = info
        return info

    def _require_loaded(self) -> RuntimeInfo:
        if not self._loaded or self._closed or self._runtime_info is None:
            raise LocallyError("FakeBackend is not loaded or has been closed.")
        return self._runtime_info

    def resize_context(self, new_n_ctx: int) -> RuntimeInfo:
        runtime = self._require_loaded()
        if new_n_ctx < 256:
            raise ValueError("new_n_ctx must be >= 256.")
        if not self._gen_lock.acquire(blocking=False):
            raise ConcurrencyError(
                "Overlapping resize_context() rejected while generation is active."
            )
        try:
            if new_n_ctx == runtime.effective_n_ctx:
                self.last_resize_mode = "noop"
                self.last_resize_ms = 0.0
                return runtime
            start = time.perf_counter()
            if (
                self._max_n_ctx_supported is not None
                and new_n_ctx > self._max_n_ctx_supported
            ):
                raise ResourceLimitError(
                    f"Simulated allocation failure: requested n_ctx={new_n_ctx} "
                    f"exceeds limit {self._max_n_ctx_supported}."
                )
            new_batch = min(runtime.requested_n_batch, new_n_ctx)
            new_ubatch = min(runtime.requested_n_ubatch, new_batch)
            from dataclasses import replace

            updated = replace(
                runtime,
                requested_n_ctx=new_n_ctx,
                effective_n_ctx=new_n_ctx,
                effective_n_batch=new_batch,
                effective_n_ubatch=new_ubatch,
                kv_cache_theoretical_bytes=QWEN3_4B_ARCH.kv_bytes_for_context(new_n_ctx),
            )
            self._runtime_info = updated
            self._last_sequence_history = []
            self.resize_call_count += 1
            self.last_resize_mode = "context_only"
            self.last_resize_ms = round((time.perf_counter() - start) * 1000.0, 3)
            return updated
        finally:
            self._gen_lock.release()

    def count_tokens(self, messages: Sequence[ChatMessage]) -> int:
        self._require_loaded()
        rendered = render_qwen3_chatml(messages, add_generation_prompt=True)
        return len(_TOKEN_RE.findall(rendered))

    def generate(self, request: GenerationRequest) -> GenerationReply:
        runtime = self._require_loaded()
        if not self._gen_lock.acquire(blocking=False):
            raise ConcurrencyError(
                "Overlapping generate() call rejected: Locally allows one active generation at a time."
            )

        try:
            prompt_tokens = self.count_tokens(request.messages)
            required = prompt_tokens + request.max_new_tokens
            if required > runtime.effective_n_ctx:
                raise ContextOverflowError(
                    f"Prompt ({prompt_tokens} tokens) + max_new_tokens ({request.max_new_tokens}) = "
                    f"{required} exceeds effective n_ctx ({runtime.effective_n_ctx}).",
                    details={
                        "prompt_tokens": prompt_tokens,
                        "max_new_tokens": request.max_new_tokens,
                        "effective_n_ctx": runtime.effective_n_ctx,
                    },
                )

            if self._fail_on_generate is not None:
                raise self._fail_on_generate

            start = time.perf_counter()
            if request.reset_kv_cache:
                self._last_sequence_history.clear()
                self.reset_count += 1

            self.generate_call_count += 1
            self.seen_requests.append(request)

            if self._delay_seconds > 0:
                if request.timeout_seconds is not None and self._delay_seconds > request.timeout_seconds:
                    time.sleep(request.timeout_seconds)
                    raise GenerationTimeoutError(
                        f"Fake generation timed out after {request.timeout_seconds}s.",
                        details={"unresolved_cancellation": False},
                    )
                time.sleep(self._delay_seconds)

            text, finish_reason = self._responder(request.messages)
            # Record history only within active sequence; next request with reset_kv_cache clears it.
            self._last_sequence_history.append(text)

            end = time.perf_counter()
            total_ms = (end - start) * 1000.0
            comp_tokens = len(_TOKEN_RE.findall(text)) if text else 0

            return GenerationReply(
                text=text,
                finish_reason=finish_reason,
                usage=UsageStats(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=comp_tokens,
                    total_tokens=prompt_tokens + comp_tokens,
                ),
                timings=TimingStats(
                    ttft_ms=round(total_ms * 0.5, 3),
                    total_ms=round(total_ms, 3),
                    prompt_eval_ms=round(total_ms * 0.5, 3),
                    eval_ms=round(total_ms * 0.5, 3),
                ),
                backend_mode="fake",
                prompt_cache_reused=False,
            )
        finally:
            self._gen_lock.release()

    def close(self) -> None:
        self.close_call_count += 1
        self._closed = True
        self._loaded = False
        self._last_sequence_history.clear()
