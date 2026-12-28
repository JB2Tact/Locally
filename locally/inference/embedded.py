"""Embedded llama-cpp-python backend.

This is the ONLY module in Locally permitted to import llama_cpp.
One process, one loaded model, one active generation at a time.
"""

from __future__ import annotations

import contextlib
import gc
import importlib.metadata
import os
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Any, Sequence

from locally.config import AppConfig, VerifiedAsset, verify_model_asset
from locally.errors import (
    AcceleratorError,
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

_DLL_DIR_HANDLES: list[Any] = []
_DLL_DIRS_REGISTERED: set[Path] = set()


def _register_venv_cuda_dll_dirs() -> None:
    """Register venv-local NVIDIA CUDA runtime DLL folders on Windows without system-wide installs."""
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return
    site_packages = Path(sys.prefix) / "Lib" / "site-packages"
    nvidia_root = site_packages / "nvidia"
    if not nvidia_root.is_dir():
        return
    candidates = [
        nvidia_root / "cu13" / "bin" / "x86_64",
        nvidia_root / "cu13" / "bin",
        nvidia_root / "cublas" / "bin",
        nvidia_root / "cuda_runtime" / "bin",
    ]
    for folder in candidates:
        resolved = folder.resolve()
        if resolved.is_dir() and resolved not in _DLL_DIRS_REGISTERED:
            folder_str = str(resolved)
            try:
                _DLL_DIR_HANDLES.append(os.add_dll_directory(folder_str))
            except OSError:
                pass
            cur_path = os.environ.get("PATH", "")
            path_parts = cur_path.split(os.pathsep) if cur_path else []
            if folder_str not in path_parts:
                os.environ["PATH"] = (
                    folder_str + os.pathsep + cur_path if cur_path else folder_str
                )
            _DLL_DIRS_REGISTERED.add(resolved)


def probe_embedded_binding() -> dict[str, Any]:
    """Inspect llama-cpp-python availability and native build capabilities without loading a model."""
    info: dict[str, Any] = {
        "installed": False,
        "version": None,
        "gpu_offload_supported": None,
        "system_info": None,
        "error": None,
    }
    _register_venv_cuda_dll_dirs()
    try:
        import llama_cpp  # type: ignore[import-not-found]
    except ImportError as exc:
        info["error"] = f"llama_cpp is not installed in this environment: {exc}"
        return info
    except Exception as exc:  # pragma: no cover - native DLL load failure
        info["error"] = f"llama_cpp failed to load native library: {exc}"
        return info

    info["installed"] = True
    try:
        info["version"] = importlib.metadata.version("llama-cpp-python")
    except Exception:
        info["version"] = getattr(llama_cpp, "__version__", "unknown")

    supports_fn = getattr(llama_cpp, "llama_supports_gpu_offload", None)
    if callable(supports_fn):
        try:
            info["gpu_offload_supported"] = bool(supports_fn())
        except Exception:
            info["gpu_offload_supported"] = None

    sys_info_fn = getattr(llama_cpp, "llama_print_system_info", None)
    if callable(sys_info_fn):
        try:
            raw = sys_info_fn()
            if isinstance(raw, bytes):
                info["system_info"] = raw.decode("utf-8", errors="replace").strip()
            else:
                info["system_info"] = str(raw).strip()
        except Exception:
            info["system_info"] = None

    return info


class EmbeddedLlamaBackend(InferenceBackend):
    """Single-handle, single-generation wrapper over llama_cpp.Llama."""

    def __init__(self) -> None:
        self._llm: Any = None
        self._llama_cpp_module: Any = None
        self._runtime_info: RuntimeInfo | None = None
        self._config: AppConfig | None = None
        self._asset: VerifiedAsset | None = None
        self._gen_lock = threading.Lock()
        self._closed = False
        self._context_tainted = False
        self._chat_template_kind = "qwen3-chatml"
        self._prompt_cache_disabled = False
        self.resize_call_count = 0
        self.last_resize_mode: str | None = None
        self.last_resize_ms: float | None = None

    def load(self, config: AppConfig) -> RuntimeInfo:
        if self._llm is not None:
            raise LocallyError("EmbeddedLlamaBackend is already loaded; close() before reloading.")
        if self._context_tainted:
            raise LocallyError(
                "Previous native generation could not be cancelled safely; start a fresh process."
            )

        # Always verify local asset confinement, manifest, size, and SHA-256 before native calls.
        asset = verify_model_asset(config)

        _register_venv_cuda_dll_dirs()
        try:
            import llama_cpp  # type: ignore[import-not-found]
        except ImportError as exc:
            raise AcceleratorError(
                "llama-cpp-python is not installed in this environment. "
                "Install from the approved offline wheel bundle (see docs/SETUP.md)."
            ) from exc
        except Exception as exc:
            raise AcceleratorError(
                f"Failed to import llama-cpp-python native library: {exc}"
            ) from exc

        binding_probe = probe_embedded_binding()
        gpu_supported = binding_probe.get("gpu_offload_supported")
        sys_info = binding_probe.get("system_info") or ""
        req_accel = config.model.accelerator

        # Refuse silent CPU fallback when a GPU accelerator was requested.
        if req_accel in ("cuda", "metal"):
            if config.model.n_gpu_layers == 0:
                raise AcceleratorError(
                    f"Requested GPU accelerator {req_accel!r} with n_gpu_layers=0. "
                    "Refusing silent CPU execution."
                )
            if gpu_supported is False:
                raise AcceleratorError(
                    f"Requested accelerator {req_accel!r}, but the installed llama-cpp-python build "
                    "reports llama_supports_gpu_offload() == False. Refusing silent CPU fallback."
                )
            upper_sys = sys_info.upper()
            has_cuda = "CUDA" in upper_sys or "CUBLAS" in upper_sys
            has_metal = "METAL" in upper_sys or "MTL" in upper_sys
            if req_accel == "cuda" and has_metal and not has_cuda:
                raise AcceleratorError(
                    "Requested accelerator 'cuda', but llama-cpp-python reports a Metal-only build."
                )
            if req_accel == "metal" and has_cuda and not has_metal:
                raise AcceleratorError(
                    "Requested accelerator 'metal', but llama-cpp-python reports a CUDA-only build."
                )

        kwargs: dict[str, Any] = {
            "model_path": str(asset.model_path),
            "n_ctx": config.inference.n_ctx,
            "n_batch": config.inference.n_batch,
            "n_ubatch": config.inference.n_ubatch,
            "n_gpu_layers": 0 if req_accel == "cpu" else config.model.n_gpu_layers,
            "use_mmap": config.model.use_mmap,
            "logits_all": config.inference.logits_all,
            "seed": config.inference.seed,
            "verbose": False,
        }
        if config.inference.n_threads is not None:
            kwargs["n_threads"] = config.inference.n_threads

        start = time.perf_counter()
        try:
            llm = llama_cpp.Llama(**kwargs)
        except MemoryError as exc:
            raise ResourceLimitError(f"Host memory allocation failed during model load: {exc}") from exc
        except Exception as exc:
            msg = str(exc)
            lower = msg.lower()
            if any(tok in lower for tok in ("out of memory", "oom", "failed to allocate", "bad_alloc")):
                raise ResourceLimitError(f"Native allocation failure during model load: {msg}") from exc
            raise AcceleratorError(f"Native llama.cpp model load failed: {msg}") from exc
        load_ms = (time.perf_counter() - start) * 1000.0

        # Explicitly disable prompt caching so benchmark warm requests always execute prefill.
        cache_disabled = False
        if hasattr(llm, "set_cache"):
            try:
                llm.set_cache(None)
                cache_disabled = True
            except Exception:
                cache_disabled = False

        effective_n_ctx = int(llm.n_ctx()) if hasattr(llm, "n_ctx") else config.inference.n_ctx
        effective_n_batch = int(getattr(llm, "n_batch", config.inference.n_batch))
        effective_n_ubatch = int(getattr(llm, "n_ubatch", config.inference.n_ubatch))
        effective_threads = getattr(llm, "n_threads", config.inference.n_threads)

        warnings_list: list[str] = []
        gpu_offload_confirmed = False
        gpu_offload_evidence = "unverified"
        effective_accel = req_accel
        effective_gpu_layers: int | None = None

        # Read directly observed model_params.n_gpu_layers if the native binding exposes it.
        observed_gpu_layers: int | None = None
        model_params = getattr(llm, "model_params", None)
        if model_params is not None:
            raw_layers = getattr(model_params, "n_gpu_layers", None)
            if isinstance(raw_layers, int) and not isinstance(raw_layers, bool):
                observed_gpu_layers = raw_layers

        if req_accel == "cpu":
            effective_gpu_layers = observed_gpu_layers if observed_gpu_layers is not None else 0
            gpu_offload_confirmed = False
            gpu_offload_evidence = "cpu_requested"
        else:
            upper_info = sys_info.upper()
            backend_in_sys_info = (
                ("CUDA" in upper_info or "CUBLAS" in upper_info)
                if req_accel == "cuda"
                else ("METAL" in upper_info or "MTL" in upper_info)
            )
            if observed_gpu_layers == 0:
                try:
                    llm.close()
                except Exception:
                    pass
                raise AcceleratorError(
                    f"Requested {req_accel.upper()} GPU offload, but native model_params.n_gpu_layers "
                    "was observed as 0. Refusing silent CPU execution."
                )

            if observed_gpu_layers is not None and (gpu_supported is True or backend_in_sys_info):
                gpu_offload_confirmed = True
                effective_gpu_layers = observed_gpu_layers
                gpu_offload_evidence = "runtime_model_params_verified"
            elif gpu_supported is True and backend_in_sys_info:
                gpu_offload_confirmed = True
                effective_gpu_layers = None
                gpu_offload_evidence = "backend_build_verified_layer_count_unobserved"
                warnings_list.append(
                    "GPU backend build capability confirmed, but native llama_cpp.Llama did not "
                    "expose an observed effective_n_gpu_layers count."
                )
            elif gpu_supported is True:
                # Build reports generic GPU offload capability without matching backend or layer count.
                gpu_offload_confirmed = False
                effective_gpu_layers = None
                gpu_offload_evidence = "capability_only_unconfirmed"
                warnings_list.append(
                    f"llama_supports_gpu_offload() is True, but neither {req_accel.upper()} system_info "
                    "nor observed model_params.n_gpu_layers confirmed active layer offload."
                )
            elif backend_in_sys_info:
                gpu_offload_confirmed = False
                effective_gpu_layers = observed_gpu_layers
                gpu_offload_evidence = "sys_info_only_unconfirmed"
                warnings_list.append(
                    f"{req_accel.upper()} appeared in system_info, but runtime offload was not confirmed."
                )
            else:
                try:
                    llm.close()
                except Exception:
                    pass
                raise AcceleratorError(
                    f"Could not confirm actual {req_accel.upper()} GPU offload from native runtime "
                    f"diagnostics (llama_supports_gpu_offload={gpu_supported!r}, system_info={sys_info!r})."
                )

        if not cache_disabled:
            warnings_list.append(
                "Prompt cache could not be explicitly disabled via llm.set_cache(None); "
                "prompt_cache_reused will be reported as unknown unless kv reset succeeds."
            )

        if effective_n_ctx != config.inference.n_ctx:
            warnings_list.append(
                f"Effective n_ctx ({effective_n_ctx}) differs from requested ({config.inference.n_ctx})."
            )

        kv_bytes = (
            asset.entry.architecture.kv_bytes_for_context(effective_n_ctx)
            if asset.entry.architecture is not None
            else None
        )

        self._llm = llm
        self._llama_cpp_module = llama_cpp
        self._config = config
        self._asset = asset
        self._closed = False
        self._chat_template_kind = asset.entry.chat_template
        self._prompt_cache_disabled = cache_disabled

        observed_use_mmap: bool | None = None
        if model_params is not None:
            raw_mmap = getattr(model_params, "use_mmap", None)
            if isinstance(raw_mmap, bool):
                observed_use_mmap = raw_mmap
        effective_use_mmap = (
            observed_use_mmap if observed_use_mmap is not None else config.model.use_mmap
        )

        runtime = RuntimeInfo(
            backend_name="llama-cpp-python",
            backend_mode="live",
            binding_version=binding_probe.get("version"),
            llama_cpp_build_info=sys_info or None,
            requested_accelerator=req_accel,
            effective_accelerator=effective_accel,
            requested_n_gpu_layers=config.model.n_gpu_layers,
            effective_n_gpu_layers=effective_gpu_layers,
            gpu_offload_confirmed=gpu_offload_confirmed,
            requested_n_ctx=config.inference.n_ctx,
            effective_n_ctx=effective_n_ctx,
            requested_n_batch=config.inference.n_batch,
            effective_n_batch=effective_n_batch,
            requested_n_ubatch=config.inference.n_ubatch,
            effective_n_ubatch=effective_n_ubatch,
            n_threads=int(effective_threads) if effective_threads is not None else None,
            logits_all=config.inference.logits_all,
            chat_template=self._chat_template_kind,
            model_id=asset.entry.model_id,
            model_path=str(asset.model_path),
            model_sha256=asset.actual_sha256,
            quantization=asset.entry.quantization,
            load_ms=round(load_ms, 3),
            kv_cache_theoretical_bytes=kv_bytes,
            warnings=tuple(warnings_list),
            gpu_offload_evidence=gpu_offload_evidence,
            use_mmap=effective_use_mmap,
        )
        self._runtime_info = runtime
        return runtime

    def _require_loaded(self) -> tuple[Any, RuntimeInfo]:
        if self._context_tainted:
            raise LocallyError(
                "Native context is tainted by an unresolved timed-out generation and cannot be reused."
            )
        if self._closed or self._llm is None or self._runtime_info is None:
            raise LocallyError("EmbeddedLlamaBackend is not loaded.")
        return self._llm, self._runtime_info

    def _render_prompt(self, messages: Sequence[ChatMessage]) -> str:
        # Qwen3-4B-Instruct-2507 uses ChatML with <|im_start|> / <|im_end|> special tokens.
        return render_qwen3_chatml(messages, add_generation_prompt=True)

    def count_tokens(self, messages: Sequence[ChatMessage]) -> int:
        llm, _ = self._require_loaded()
        prompt_text = self._render_prompt(messages)
        tokens = llm.tokenize(prompt_text.encode("utf-8"), add_bos=False, special=True)
        return len(tokens)

    def _supports_in_place_context_resize(self, llm: Any) -> bool:
        mod = self._llama_cpp_module
        internals = getattr(mod, "_internals", None)
        if internals is None:
            return False
        if not hasattr(internals, "LlamaContext") or not hasattr(internals, "LlamaBatch"):
            return False
        required_attrs = (
            "_model",
            "_ctx",
            "_batch",
            "_stack",
            "context_params",
            "n_batch",
            "_n_vocab",
            "_logits_all",
            "input_ids",
            "scores",
        )
        return all(hasattr(llm, attr) for attr in required_attrs)

    @staticmethod
    def _allocate_numpy_buffers(llm: Any, effective_n_ctx: int, n_batch: int) -> None:
        try:
            import numpy as np  # type: ignore[import-not-found]

            llm.input_ids = np.ndarray((effective_n_ctx,), dtype=np.intc)
            score_rows = effective_n_ctx if getattr(llm, "_logits_all", False) else n_batch
            llm.scores = np.ndarray((score_rows, int(llm._n_vocab)), dtype=np.single)
        except ImportError:
            llm.input_ids = [0] * effective_n_ctx
            llm.scores = []

    def resize_context(self, new_n_ctx: int) -> RuntimeInfo:
        """Resize KV cache context window (grow or shrink) while preserving loaded model weights.

        Uses llama_cpp._internals.LlamaContext free-before-allocate so two KV caches never
        coexist in VRAM/RAM, rolls back cleanly on allocation failure, and falls back to
        safe close()+load() if a future llama-cpp-python wheel changes internal attributes.
        """
        llm, runtime = self._require_loaded()
        if new_n_ctx < 256:
            raise ValueError("new_n_ctx must be >= 256.")
        if not self._gen_lock.acquire(blocking=False):
            raise ConcurrencyError(
                "Overlapping resize_context() rejected: Locally allows one active operation at a time."
            )

        try:
            if new_n_ctx == runtime.effective_n_ctx:
                self.last_resize_mode = "noop"
                self.last_resize_ms = 0.0
                return runtime

            start = time.perf_counter()
            from dataclasses import replace

            cfg = self._config
            req_n_batch = cfg.inference.n_batch if cfg is not None else runtime.requested_n_batch
            req_n_ubatch = cfg.inference.n_ubatch if cfg is not None else runtime.requested_n_ubatch
            new_n_batch = min(new_n_ctx, req_n_batch)
            new_n_ubatch = min(new_n_batch, req_n_ubatch)

            # Cross-wheel safety fallback (Option A) if internal attributes differ.
            if not self._supports_in_place_context_resize(llm):
                if cfg is None:
                    raise LocallyError("Cannot perform fallback context resize without loaded AppConfig.")
                updated_cfg = replace(
                    cfg,
                    inference=replace(
                        cfg.inference,
                        n_ctx=new_n_ctx,
                        n_batch=new_n_batch,
                        n_ubatch=new_n_ubatch,
                    ),
                )
                self.close()
                reloaded = self.load(updated_cfg)
                self.resize_call_count += 1
                self.last_resize_mode = "full_reload_fallback"
                self.last_resize_ms = round((time.perf_counter() - start) * 1000.0, 3)
                return reloaded

            # Validate against model's native training context length when exposed.
            n_ctx_train_fn = getattr(llm._model, "n_ctx_train", None)
            if callable(n_ctx_train_fn):
                try:
                    n_ctx_train = int(n_ctx_train_fn())
                    if n_ctx_train > 0 and new_n_ctx > n_ctx_train:
                        raise ResourceLimitError(
                            f"Requested n_ctx={new_n_ctx} exceeds model n_ctx_train={n_ctx_train}."
                        )
                except ResourceLimitError:
                    raise
                except Exception:
                    pass

            internals = self._llama_cpp_module._internals
            old_n_ctx = int(llm.context_params.n_ctx)
            old_n_batch = int(llm.context_params.n_batch)
            old_n_ubatch = int(llm.context_params.n_ubatch)
            verbose = bool(getattr(llm, "verbose", False))

            # CRITICAL: Free old batch & context FIRST so two KV caches never coexist in VRAM/RAM.
            old_batch = llm._batch
            old_ctx = llm._ctx
            if hasattr(old_batch, "close"):
                old_batch.close()
            if hasattr(old_ctx, "close"):
                old_ctx.close()

            llm.n_batch = new_n_batch
            llm.context_params.n_ctx = new_n_ctx
            llm.context_params.n_batch = new_n_batch
            llm.context_params.n_ubatch = new_n_ubatch

            try:
                new_ctx = internals.LlamaContext(
                    model=llm._model,
                    params=llm.context_params,
                    verbose=verbose,
                )
                try:
                    new_batch = internals.LlamaBatch(
                        n_tokens=llm.n_batch,
                        embd=0,
                        n_seq_max=llm.context_params.n_ctx,
                        verbose=verbose,
                    )
                except Exception:
                    if hasattr(new_ctx, "close"):
                        new_ctx.close()
                    raise
            except Exception as alloc_exc:
                # Roll back cleanly to the previous context size so the model handle stays healthy.
                llm.n_batch = old_n_batch
                llm.context_params.n_ctx = old_n_ctx
                llm.context_params.n_batch = old_n_batch
                llm.context_params.n_ubatch = old_n_ubatch
                try:
                    rb_ctx = internals.LlamaContext(
                        model=llm._model,
                        params=llm.context_params,
                        verbose=verbose,
                    )
                    rb_batch = internals.LlamaBatch(
                        n_tokens=llm.n_batch,
                        embd=0,
                        n_seq_max=llm.context_params.n_ctx,
                        verbose=verbose,
                    )
                    llm._ctx = llm._stack.enter_context(contextlib.closing(rb_ctx))
                    llm._batch = llm._stack.enter_context(contextlib.closing(rb_batch))
                    llm._n_ctx = int(llm.n_ctx()) if hasattr(llm, "n_ctx") else old_n_ctx
                    llm.n_tokens = 0
                    self._allocate_numpy_buffers(llm, llm._n_ctx, llm.n_batch)
                except Exception as rb_exc:
                    self._closed = False
                    self.close()
                    raise ResourceLimitError(
                        f"Context resize to n_ctx={new_n_ctx} failed ({alloc_exc}) and rollback "
                        f"to n_ctx={old_n_ctx} also failed ({rb_exc}); backend closed."
                    ) from alloc_exc
                raise ResourceLimitError(
                    f"Context resize to n_ctx={new_n_ctx} failed ({alloc_exc}); "
                    f"rolled back cleanly to n_ctx={old_n_ctx}."
                ) from alloc_exc

            # Commit new context & batch onto llm._stack via closing() (LIFO ensures free before _model).
            llm._ctx = llm._stack.enter_context(contextlib.closing(new_ctx))
            llm._batch = llm._stack.enter_context(contextlib.closing(new_batch))
            effective_n_ctx = int(llm.n_ctx()) if hasattr(llm, "n_ctx") else new_n_ctx
            llm._n_ctx = effective_n_ctx
            llm.n_tokens = 0
            if getattr(llm, "cache", None) is not None and hasattr(llm.cache, "clear"):
                try:
                    llm.cache.clear()
                except Exception:
                    pass
            self._allocate_numpy_buffers(llm, effective_n_ctx, llm.n_batch)

            kv_bytes: int | None = None
            if runtime.kv_cache_theoretical_bytes is not None and runtime.effective_n_ctx > 0:
                per_tok = runtime.kv_cache_theoretical_bytes // runtime.effective_n_ctx
                kv_bytes = per_tok * effective_n_ctx

            updated_info = replace(
                runtime,
                requested_n_ctx=new_n_ctx,
                effective_n_ctx=effective_n_ctx,
                requested_n_batch=req_n_batch,
                effective_n_batch=new_n_batch,
                requested_n_ubatch=req_n_ubatch,
                effective_n_ubatch=new_n_ubatch,
                kv_cache_theoretical_bytes=kv_bytes,
            )
            self._runtime_info = updated_info
            if cfg is not None:
                self._config = replace(
                    cfg,
                    inference=replace(
                        cfg.inference,
                        n_ctx=effective_n_ctx,
                        n_batch=new_n_batch,
                        n_ubatch=new_n_ubatch,
                    ),
                )
            self.resize_call_count += 1
            self.last_resize_mode = "context_only"
            self.last_resize_ms = round((time.perf_counter() - start) * 1000.0, 3)
            return updated_info
        finally:
            self._gen_lock.release()

    def generate(self, request: GenerationRequest) -> GenerationReply:
        llm, runtime = self._require_loaded()
        if not self._gen_lock.acquire(blocking=False):
            raise ConcurrencyError(
                "Overlapping generate() call rejected: Locally allows one active generation at a time."
            )

        try:
            prompt_text = self._render_prompt(request.messages)
            prompt_tokens = len(
                llm.tokenize(prompt_text.encode("utf-8"), add_bos=False, special=True)
            )
            required_ctx = prompt_tokens + request.max_new_tokens
            if required_ctx > runtime.effective_n_ctx:
                raise ContextOverflowError(
                    f"Prompt ({prompt_tokens} tokens) + max_new_tokens ({request.max_new_tokens}) = "
                    f"{required_ctx} exceeds effective n_ctx ({runtime.effective_n_ctx}).",
                    details={
                        "prompt_tokens": prompt_tokens,
                        "max_new_tokens": request.max_new_tokens,
                        "effective_n_ctx": runtime.effective_n_ctx,
                    },
                )

            # Clear sequence state and prevent prompt reuse between requests.
            kv_reset_performed = False
            if request.reset_kv_cache and hasattr(llm, "reset"):
                llm.reset()
                kv_reset_performed = True
            observed_prompt_cache_reused: bool | None = (
                False if (self._prompt_cache_disabled and kv_reset_performed) else None
            )

            grammar = None
            if request.gbnf_grammar:
                grammar_cls = getattr(self._llama_cpp_module, "LlamaGrammar", None)
                if grammar_cls is not None:
                    grammar = grammar_cls.from_string(request.gbnf_grammar, verbose=False)

            cancel_event = threading.Event()
            result_queue: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=1)

            def _worker() -> None:
                chunks: list[str] = []
                finish_reason = "unknown"
                first_token_time: float | None = None
                completion_tokens = 0
                start_ts = time.perf_counter()
                try:
                    stream = llm.create_completion(
                        prompt=prompt_text,
                        max_tokens=request.max_new_tokens,
                        temperature=request.temperature,
                        seed=request.seed,
                        grammar=grammar,
                        stop=["<|im_end|>", "<|endoftext|>"],
                        stream=True,
                        echo=False,
                    )
                    for part in stream:
                        if cancel_event.is_set():
                            finish_reason = "cancelled"
                            break
                        choices = part.get("choices") or []
                        if choices:
                            choice = choices[0]
                            delta = choice.get("text") or ""
                            if delta:
                                if first_token_time is None:
                                    first_token_time = time.perf_counter()
                                chunks.append(delta)
                                completion_tokens += 1
                            fr = choice.get("finish_reason")
                            if fr is not None:
                                finish_reason = str(fr)
                    end_ts = time.perf_counter()
                    text = "".join(chunks)
                    if text:
                        actual_comp_tokens = len(
                            llm.tokenize(text.encode("utf-8"), add_bos=False, special=False)
                        )
                    else:
                        actual_comp_tokens = completion_tokens
                    ttft_ms = (
                        (first_token_time - start_ts) * 1000.0
                        if first_token_time is not None
                        else None
                    )
                    total_ms = (end_ts - start_ts) * 1000.0
                    eval_ms = (
                        (end_ts - first_token_time) * 1000.0
                        if first_token_time is not None
                        else None
                    )
                    prompt_tps = (
                        (prompt_tokens / (ttft_ms / 1000.0))
                        if (ttft_ms and ttft_ms > 0)
                        else None
                    )
                    comp_tps = (
                        (actual_comp_tokens / (eval_ms / 1000.0))
                        if (eval_ms and eval_ms > 0 and actual_comp_tokens > 0)
                        else None
                    )
                    reply = GenerationReply(
                        text=text,
                        finish_reason=finish_reason,
                        usage=UsageStats(
                            prompt_tokens=prompt_tokens,
                            completion_tokens=actual_comp_tokens,
                            total_tokens=prompt_tokens + actual_comp_tokens,
                        ),
                        timings=TimingStats(
                            ttft_ms=round(ttft_ms, 3) if ttft_ms is not None else None,
                            total_ms=round(total_ms, 3),
                            prompt_eval_ms=round(ttft_ms, 3) if ttft_ms is not None else None,
                            eval_ms=round(eval_ms, 3) if eval_ms is not None else None,
                            prompt_tokens_per_sec=(
                                round(prompt_tps, 2) if prompt_tps is not None else None
                            ),
                            completion_tokens_per_sec=(
                                round(comp_tps, 2) if comp_tps is not None else None
                            ),
                        ),
                        backend_mode="live",
                        prompt_cache_reused=observed_prompt_cache_reused,
                    )
                    result_queue.put(("ok", reply))
                except Exception as exc:
                    result_queue.put(("err", exc))

            worker = threading.Thread(target=_worker, name="locally-native-gen", daemon=True)
            worker.start()
            timeout = request.timeout_seconds
            worker.join(timeout=timeout)

            if worker.is_alive():
                cancel_event.set()
                # Wait briefly for native execution to unwind cleanly before freeing/reusing.
                worker.join(timeout=min(5.0, timeout or 5.0))
                if worker.is_alive():
                    self._context_tainted = True
                    raise GenerationTimeoutError(
                        f"Generation timed out after {timeout}s and native execution did not "
                        "stop cleanly; context marked tainted and will not be freed or reused.",
                        details={"unresolved_cancellation": True, "timeout_seconds": timeout},
                    )
                raise GenerationTimeoutError(
                    f"Generation timed out after {timeout}s; native worker exited cleanly.",
                    details={"unresolved_cancellation": False, "timeout_seconds": timeout},
                )

            status, payload = result_queue.get_nowait()
            if status == "err":
                msg = str(payload)
                if any(tok in msg.lower() for tok in ("out of memory", "oom", "bad_alloc", "allocate")):
                    raise ResourceLimitError(f"Native allocation failure during generation: {msg}") from payload
                raise LocallyError(f"Native generation failed: {msg}") from payload
            return payload
        finally:
            self._gen_lock.release()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._context_tainted:
            # Never free a native context while a native worker thread may still be inside it.
            self._llm = None
            return
        llm = self._llm
        self._llm = None
        if llm is not None:
            try:
                if hasattr(llm, "close"):
                    llm.close()
            finally:
                del llm
                gc.collect()
