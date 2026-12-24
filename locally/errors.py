"""Domain exceptions and deterministic CLI exit codes for Locally."""

from __future__ import annotations


class LocallyError(Exception):
    """Base error carrying a deterministic process exit code and error kind."""

    exit_code: int = 1
    error_kind: str = "runtime_failure"

    def __init__(self, message: str, *, details: dict | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class ConfigError(LocallyError):
    """Invalid configuration file, schema, or parameter bounds."""

    exit_code = 2
    error_kind = "config_error"


class AssetError(LocallyError):
    """Missing, escaped, networked, or hash-mismatched local model/manifest asset."""

    exit_code = 3
    error_kind = "asset_error"


class AcceleratorError(LocallyError):
    """Unsupported accelerator, missing native binding, or unconfirmed GPU offload."""

    exit_code = 4
    error_kind = "accelerator_error"


class ContextOverflowError(LocallyError):
    """Templated prompt tokens plus reserved max_new_tokens exceed effective n_ctx."""

    exit_code = 5
    error_kind = "context_overflow"


class ConcurrencyError(LocallyError):
    """Overlapping generation attempted against the single mutable model context."""

    exit_code = 6
    error_kind = "concurrency_error"


class OutputValidationError(LocallyError):
    """Model output failed strict finite-schema or truncation checks."""

    exit_code = 7
    error_kind = "invalid_output"


class GenerationTimeoutError(LocallyError):
    """Generation exceeded its timeout budget."""

    exit_code = 8
    error_kind = "timeout"


class ResourceLimitError(LocallyError):
    """Allocation failure, sustained swap growth, or host/GPU pressure limit hit."""

    exit_code = 9
    error_kind = "resource_limit"
