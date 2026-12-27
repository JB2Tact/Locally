"""Configuration parsing, path confinement, and manifest digest verification."""

from __future__ import annotations

import hashlib
import json
import re
import sys
import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from locally.errors import AcceleratorError, AssetError, ConfigError, ContextOverflowError

SUPPORTED_ACCELERATORS = frozenset({"cuda", "metal", "cpu"})
SUPPORTED_BACKENDS = frozenset({"embedded", "fake"})
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_URI_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")


@dataclass(frozen=True)
class ModelArchitecture:
    family: str
    n_layers: int
    n_kv_heads: int
    head_dim: int
    kv_cache_dtype_bytes: int = 2

    @property
    def kv_bytes_per_token(self) -> int:
        # 2 (K and V) * layers * kv_heads * head_dim * dtype_bytes
        return (
            2
            * self.n_layers
            * self.n_kv_heads
            * self.head_dim
            * self.kv_cache_dtype_bytes
        )

    def kv_bytes_for_context(self, n_ctx: int) -> int:
        return self.kv_bytes_per_token * n_ctx


@dataclass(frozen=True)
class ManifestEntry:
    model_id: str
    filename: str
    source: str
    gguf_source: str
    revision: str
    license: str
    quantization: str
    file_size: int
    sha256: str
    chat_template: str
    architecture: ModelArchitecture | None = None
    notes: str = ""


@dataclass(frozen=True)
class ModelConfig:
    model_root: Path
    path: Path
    manifest: Path
    accelerator: str
    n_gpu_layers: int
    backend: str = "embedded"
    use_mmap: bool = True
    manifest_sha256: str | None = None
    raw_path: str = ""
    raw_manifest: str = ""


@dataclass(frozen=True)
class InferenceConfig:
    n_ctx: int = 4096
    n_batch: int = 256
    n_ubatch: int = 128
    max_new_tokens: int = 96
    temperature: float = 0.0
    seed: int = 42
    logits_all: bool = False
    n_threads: int | None = None
    timeout_seconds: float = 60.0


@dataclass(frozen=True)
class MeasurementConfig:
    sample_interval_ms: int = 100
    results_dir: Path = field(default_factory=lambda: Path("results/phase1"))


@dataclass(frozen=True)
class AppConfig:
    project_root: Path
    config_path: Path
    model: ModelConfig
    inference: InferenceConfig
    measurement: MeasurementConfig

    def with_inference_overrides(
        self,
        *,
        n_ctx: int | None = None,
        n_batch: int | None = None,
        n_ubatch: int | None = None,
        max_new_tokens: int | None = None,
        temperature: float | None = None,
        seed: int | None = None,
        timeout_seconds: float | None = None,
    ) -> "AppConfig":
        updated = replace(
            self.inference,
            n_ctx=self.inference.n_ctx if n_ctx is None else n_ctx,
            n_batch=self.inference.n_batch if n_batch is None else n_batch,
            n_ubatch=self.inference.n_ubatch if n_ubatch is None else n_ubatch,
            max_new_tokens=(
                self.inference.max_new_tokens
                if max_new_tokens is None
                else max_new_tokens
            ),
            temperature=(
                self.inference.temperature if temperature is None else temperature
            ),
            seed=self.inference.seed if seed is None else seed,
            timeout_seconds=(
                self.inference.timeout_seconds
                if timeout_seconds is None
                else timeout_seconds
            ),
        )
        validate_inference_limits(updated)
        return replace(self, inference=updated)


@dataclass(frozen=True)
class BenchProfile:
    id: str
    n_ctx: int
    n_batch: int
    n_ubatch: int
    question: str = ""


@dataclass(frozen=True)
class BenchMatrix:
    target_prompt_tokens: int
    first_requests: int
    warm_requests: int
    occupancy_profile: str
    occupancy_token_targets: tuple[int, ...]
    warm_leak_profile: str
    warm_leak_requests: int
    max_swap_growth_bytes: int
    decision_suite: Path
    profiles: tuple[BenchProfile, ...]


@dataclass(frozen=True)
class VerifiedAsset:
    model_path: Path
    manifest_path: Path
    manifest_sha256: str
    entry: ManifestEntry
    actual_file_size: int
    actual_sha256: str


def _reject_network_or_remote_path(
    raw: str, field_name: str, *, allow_directory: bool = False
) -> None:
    stripped = raw.strip()
    if not stripped:
        raise AssetError(f"{field_name} must not be empty.")
    if _URI_SCHEME_RE.match(stripped):
        raise AssetError(
            f"{field_name} rejects remote or URI path {raw!r}; only local files beneath model_root are allowed."
        )
    if stripped.startswith("\\\\") or stripped.startswith("//"):
        raise AssetError(
            f"{field_name} rejects UNC/network path {raw!r}; only local files beneath model_root are allowed."
        )
    if allow_directory:
        return
    # Catch obvious remote Hugging Face repo identifiers like "Qwen/Qwen3-4B-Instruct-2507"
    # that are relative, contain "/", and do not end in a local file extension.
    if (
        "/" in stripped
        and not Path(stripped).is_absolute()
        and not any(stripped.lower().endswith(ext) for ext in (".gguf", ".json"))
    ):
        if not Path(stripped).suffix:
            raise AssetError(
                f"{field_name} looks like a remote identifier {raw!r}; provide a local file beneath model_root."
            )


def resolve_confined_path(
    raw_value: str,
    *,
    project_root: Path,
    approved_root: Path,
    field_name: str,
) -> Path:
    """Resolve a path and enforce that it stays strictly inside approved_root."""
    _reject_network_or_remote_path(raw_value, field_name)
    candidate = Path(raw_value)
    if not candidate.is_absolute():
        candidate = project_root / candidate

    approved_resolved = approved_root.resolve(strict=False)
    candidate_resolved = candidate.resolve(strict=False)

    if not candidate_resolved.is_relative_to(approved_resolved):
        raise AssetError(
            f"{field_name} ({raw_value!r}) resolves to {candidate_resolved}, "
            f"which escapes the approved model_root ({approved_resolved})."
        )
    return candidate_resolved


def calculate_context_size(
    input_tokens: int,
    output_limit: int,
    *,
    min_ctx: int = 256,
    max_ctx: int = 8192,
) -> int:
    """Compute a 256-aligned context window for input_tokens + output_limit (D08).

    Clamps upward to min_ctx (at least n_batch) and fails cleanly if the aligned
    requirement exceeds max_ctx.
    """
    if isinstance(input_tokens, bool) or not isinstance(input_tokens, int) or input_tokens < 0:
        raise ConfigError(f"input_tokens must be a non-negative integer, got {input_tokens!r}.")
    if isinstance(output_limit, bool) or not isinstance(output_limit, int) or output_limit <= 0:
        raise ConfigError(f"output_limit must be a positive integer, got {output_limit!r}.")
    if min_ctx <= 0 or max_ctx < min_ctx:
        raise ConfigError(f"Invalid context bounds: min_ctx={min_ctx}, max_ctx={max_ctx}.")
    required = input_tokens + output_limit
    aligned = ((required + 255) // 256) * 256
    chosen = max(min_ctx, aligned)
    if chosen > max_ctx:
        raise ContextOverflowError(
            f"Required 256-aligned context ({chosen} tokens for {input_tokens} prompt + "
            f"{output_limit} output) exceeds max_ctx={max_ctx}.",
            details={
                "input_tokens": input_tokens,
                "output_limit": output_limit,
                "aligned_ctx": chosen,
                "max_ctx": max_ctx,
            },
        )
    return chosen


def validate_inference_limits(inf: InferenceConfig) -> None:
    if not isinstance(inf.n_ctx, int) or inf.n_ctx <= 0:
        raise ConfigError(f"inference.n_ctx must be a positive integer, got {inf.n_ctx!r}.")
    if not isinstance(inf.n_batch, int) or inf.n_batch <= 0:
        raise ConfigError(f"inference.n_batch must be a positive integer, got {inf.n_batch!r}.")
    if not isinstance(inf.n_ubatch, int) or inf.n_ubatch <= 0:
        raise ConfigError(
            f"inference.n_ubatch must be a positive integer, got {inf.n_ubatch!r}."
        )
    if not (0 < inf.n_ubatch <= inf.n_batch <= inf.n_ctx):
        raise ConfigError(
            "Invalid batch configuration: require 0 < n_ubatch <= n_batch <= n_ctx "
            f"(got n_ubatch={inf.n_ubatch}, n_batch={inf.n_batch}, n_ctx={inf.n_ctx})."
        )
    if not isinstance(inf.max_new_tokens, int) or inf.max_new_tokens <= 0:
        raise ConfigError(
            f"inference.max_new_tokens must be a positive integer, got {inf.max_new_tokens!r}."
        )
    if inf.max_new_tokens >= inf.n_ctx:
        raise ConfigError(
            f"inference.max_new_tokens ({inf.max_new_tokens}) must be smaller than n_ctx ({inf.n_ctx})."
        )
    if inf.temperature < 0.0:
        raise ConfigError(
            f"inference.temperature must be >= 0.0, got {inf.temperature!r}."
        )
    if inf.timeout_seconds <= 0.0:
        raise ConfigError(
            f"inference.timeout_seconds must be > 0, got {inf.timeout_seconds!r}."
        )
    if inf.n_threads is not None and inf.n_threads <= 0:
        raise ConfigError(
            f"inference.n_threads must be a positive integer when set, got {inf.n_threads!r}."
        )


def validate_accelerator_for_platform(
    accelerator: str,
    n_gpu_layers: int,
    *,
    platform_name: str | None = None,
) -> None:
    plat = (platform_name or sys.platform).lower()
    if accelerator not in SUPPORTED_ACCELERATORS:
        raise ConfigError(
            f"Unsupported model.accelerator {accelerator!r}. "
            f"Allowed values: {sorted(SUPPORTED_ACCELERATORS)}."
        )
    if accelerator == "metal" and plat != "darwin":
        raise AcceleratorError(
            f"Accelerator 'metal' is only supported on macOS (current platform: {plat})."
        )
    if accelerator == "cuda" and plat == "darwin":
        raise AcceleratorError(
            "Accelerator 'cuda' is not supported on macOS; use 'metal' or explicit 'cpu'."
        )
    if accelerator == "cpu" and n_gpu_layers != 0:
        raise ConfigError(
            f"model.accelerator='cpu' requires n_gpu_layers=0, got {n_gpu_layers}."
        )
    if accelerator in ("cuda", "metal") and n_gpu_layers == 0:
        raise ConfigError(
            f"model.accelerator={accelerator!r} requires n_gpu_layers=-1 or > 0 "
            "(use accelerator='cpu' for an explicit CPU-only diagnostic run)."
        )
    if n_gpu_layers < -1:
        raise ConfigError(f"model.n_gpu_layers must be -1 or >= 0, got {n_gpu_layers}.")


def load_config(
    config_path: str | Path,
    *,
    project_root: Path | None = None,
    platform_name: str | None = None,
) -> AppConfig:
    cfg_file = Path(config_path).resolve()
    if not cfg_file.is_file():
        raise ConfigError(f"Configuration file not found: {cfg_file}")

    try:
        raw = tomllib.loads(cfg_file.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"Failed to parse TOML configuration {cfg_file}: {exc}") from exc

    root = (project_root or Path.cwd()).resolve()

    model_section = raw.get("model")
    if not isinstance(model_section, dict):
        raise ConfigError("Missing required [model] section in configuration.")
    inf_section = raw.get("inference", {})
    if not isinstance(inf_section, dict):
        raise ConfigError("[inference] section must be a TOML table.")
    meas_section = raw.get("measurement", {})
    if not isinstance(meas_section, dict):
        raise ConfigError("[measurement] section must be a TOML table.")

    raw_model_root = str(model_section.get("model_root", "models"))
    _reject_network_or_remote_path(
        raw_model_root, "model.model_root", allow_directory=True
    )
    model_root_path = Path(raw_model_root)
    if not model_root_path.is_absolute():
        model_root_path = (root / model_root_path).resolve(strict=False)
    else:
        model_root_path = model_root_path.resolve(strict=False)

    raw_model_path = str(model_section.get("path", ""))
    raw_manifest_path = str(model_section.get("manifest", ""))

    resolved_model_path = resolve_confined_path(
        raw_model_path,
        project_root=root,
        approved_root=model_root_path,
        field_name="model.path",
    )
    resolved_manifest_path = resolve_confined_path(
        raw_manifest_path,
        project_root=root,
        approved_root=model_root_path,
        field_name="model.manifest",
    )

    accelerator = str(model_section.get("accelerator", "")).strip().lower()
    n_gpu_layers = model_section.get("n_gpu_layers", -1)
    if isinstance(n_gpu_layers, bool) or not isinstance(n_gpu_layers, int):
        raise ConfigError(f"model.n_gpu_layers must be an integer, got {n_gpu_layers!r}.")

    backend = str(model_section.get("backend", "embedded")).strip().lower()
    if backend not in SUPPORTED_BACKENDS:
        raise ConfigError(
            f"Unsupported model.backend {backend!r}. Allowed values: {sorted(SUPPORTED_BACKENDS)}."
        )

    use_mmap = model_section.get("use_mmap", True)
    if not isinstance(use_mmap, bool):
        raise ConfigError(f"model.use_mmap must be a boolean, got {use_mmap!r}.")

    validate_accelerator_for_platform(
        accelerator, n_gpu_layers, platform_name=platform_name
    )

    manifest_sha256 = model_section.get("manifest_sha256")
    if manifest_sha256 is not None:
        manifest_sha256 = str(manifest_sha256).strip().lower()
        if not _SHA256_RE.match(manifest_sha256):
            raise ConfigError(
                f"model.manifest_sha256 must be a 64-character hex SHA-256 digest, got {manifest_sha256!r}."
            )

    model_cfg = ModelConfig(
        model_root=model_root_path,
        path=resolved_model_path,
        manifest=resolved_manifest_path,
        accelerator=accelerator,
        n_gpu_layers=n_gpu_layers,
        backend=backend,
        use_mmap=use_mmap,
        manifest_sha256=manifest_sha256,
        raw_path=raw_model_path,
        raw_manifest=raw_manifest_path,
    )

    inf_cfg = InferenceConfig(
        n_ctx=_require_int(inf_section, "n_ctx", 4096),
        n_batch=_require_int(inf_section, "n_batch", 256),
        n_ubatch=_require_int(inf_section, "n_ubatch", 128),
        max_new_tokens=_require_int(inf_section, "max_new_tokens", 96),
        temperature=float(inf_section.get("temperature", 0.0)),
        seed=_require_int(inf_section, "seed", 42),
        logits_all=bool(inf_section.get("logits_all", False)),
        n_threads=(
            None
            if inf_section.get("n_threads") is None
            else _require_int(inf_section, "n_threads", 0)
        ),
        timeout_seconds=float(inf_section.get("timeout_seconds", 60.0)),
    )
    validate_inference_limits(inf_cfg)

    sample_interval_ms = _require_int(meas_section, "sample_interval_ms", 100)
    if sample_interval_ms < 10:
        raise ConfigError(
            f"measurement.sample_interval_ms must be >= 10, got {sample_interval_ms}."
        )
    raw_results_dir = str(meas_section.get("results_dir", "results/phase1"))
    results_dir = Path(raw_results_dir)
    if not results_dir.is_absolute():
        results_dir = (root / results_dir).resolve(strict=False)

    meas_cfg = MeasurementConfig(
        sample_interval_ms=sample_interval_ms,
        results_dir=results_dir,
    )

    return AppConfig(
        project_root=root,
        config_path=cfg_file,
        model=model_cfg,
        inference=inf_cfg,
        measurement=meas_cfg,
    )


def build_fake_config(
    project_root: Path,
    *,
    n_ctx: int = 2048,
    n_batch: int = 256,
    n_ubatch: int = 128,
    max_new_tokens: int = 96,
    platform_name: str | None = None,
) -> AppConfig:
    """Build a platform-neutral CPU/fake AppConfig without reading Windows CUDA configs or GGUFs."""
    root = project_root.resolve()
    cpu_cfg_path = root / "configs" / "local.cpu.toml"
    if cpu_cfg_path.is_file():
        cfg = load_config(cpu_cfg_path, project_root=root, platform_name=platform_name)
        updated_inf = replace(
            cfg.inference,
            n_ctx=n_ctx,
            n_batch=min(n_batch, n_ctx),
            n_ubatch=min(n_ubatch, min(n_batch, n_ctx)),
            max_new_tokens=max_new_tokens,
        )
        validate_inference_limits(updated_inf)
        return replace(
            cfg,
            model=replace(cfg.model, accelerator="cpu", n_gpu_layers=0, backend="fake"),
            inference=updated_inf,
        )

    validate_accelerator_for_platform("cpu", 0, platform_name=platform_name)
    effective_batch = min(n_batch, n_ctx)
    effective_ubatch = min(n_ubatch, effective_batch)
    inf_cfg = InferenceConfig(
        n_ctx=n_ctx,
        n_batch=effective_batch,
        n_ubatch=effective_ubatch,
        max_new_tokens=max_new_tokens,
    )
    validate_inference_limits(inf_cfg)
    model_root = (root / "models").resolve(strict=False)
    model_cfg = ModelConfig(
        model_root=model_root,
        path=(model_root / "Qwen3-4B-Instruct-2507-Q4_K_M.gguf").resolve(strict=False),
        manifest=(model_root / "manifest.json").resolve(strict=False),
        accelerator="cpu",
        n_gpu_layers=0,
        backend="fake",
        raw_path="models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
        raw_manifest="models/manifest.json",
    )
    return AppConfig(
        project_root=root,
        config_path=cpu_cfg_path,
        model=model_cfg,
        inference=inf_cfg,
        measurement=MeasurementConfig(results_dir=(root / "results" / "phase1").resolve(strict=False)),
    )


def select_hardware_config_path(
    project_root: Path,
    *,
    platform_name: str | None = None,
    config_override: str | None = None,
) -> Path:
    """Explicitly select the platform hardware config path before validation.

    Preserves explicit overrides verbatim so incompatible accelerators fail validation.
    """
    if config_override:
        p = Path(config_override)
        return p if p.is_absolute() else (project_root / p)
    plat = (platform_name or sys.platform).lower()
    if plat == "darwin":
        return project_root / "configs" / "local.mac.toml"
    return project_root / "configs" / "local.toml"


def _require_int(table: dict[str, Any], key: str, default: int) -> int:
    val = table.get(key, default)
    if isinstance(val, bool) or not isinstance(val, int):
        raise ConfigError(f"{key} must be an integer, got {val!r}.")
    return val


def compute_sha256(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def load_manifest_entry(
    manifest_path: Path,
    model_filename: str,
    *,
    expected_manifest_sha256: str | None = None,
) -> tuple[ManifestEntry, str]:
    """Read and validate the local model manifest entry for model_filename."""
    if not manifest_path.is_file():
        raise AssetError(
            f"Local model manifest is missing: {manifest_path}. "
            "Provision models/manifest.json locally; Locally never downloads assets."
        )

    actual_manifest_sha256 = compute_sha256(manifest_path)
    if expected_manifest_sha256 and actual_manifest_sha256 != expected_manifest_sha256.lower():
        raise AssetError(
            f"Manifest SHA-256 mismatch for {manifest_path}: "
            f"expected {expected_manifest_sha256.lower()}, got {actual_manifest_sha256}."
        )

    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AssetError(f"Failed to parse model manifest {manifest_path}: {exc}") from exc

    approved = data.get("approved_models")
    if not isinstance(approved, list) or not approved:
        raise AssetError(
            f"Model manifest {manifest_path} must contain a non-empty 'approved_models' list."
        )

    matched: dict[str, Any] | None = None
    for item in approved:
        if isinstance(item, dict) and item.get("filename") == model_filename:
            matched = item
            break

    if matched is None:
        known = [str(item.get("filename")) for item in approved if isinstance(item, dict)]
        raise AssetError(
            f"Model file {model_filename!r} is not listed in approved manifest {manifest_path}. "
            f"Approved entries: {known}."
        )

    required_str_fields = (
        "model_id",
        "filename",
        "source",
        "revision",
        "license",
        "quantization",
        "sha256",
        "chat_template",
    )
    for field_name in required_str_fields:
        value = matched.get(field_name)
        if not isinstance(value, str) or not value.strip():
            raise AssetError(
                f"Manifest entry for {model_filename!r} is missing required string field {field_name!r}."
            )

    file_size = matched.get("file_size")
    if isinstance(file_size, bool) or not isinstance(file_size, int) or file_size <= 0:
        raise AssetError(
            f"Manifest entry for {model_filename!r} has invalid file_size ({file_size!r}). "
            "Record the exact byte size of the approved local GGUF."
        )

    sha256 = matched["sha256"].strip().lower()
    if not _SHA256_RE.match(sha256):
        raise AssetError(
            f"Manifest entry for {model_filename!r} does not have a valid trusted SHA-256 digest "
            f"(got {matched['sha256']!r}). Provision the approved GGUF and record its SHA-256."
        )

    arch_raw = matched.get("architecture")
    arch: ModelArchitecture | None = None
    if isinstance(arch_raw, dict):
        arch = ModelArchitecture(
            family=str(arch_raw.get("family", "unknown")),
            n_layers=int(arch_raw["n_layers"]),
            n_kv_heads=int(arch_raw["n_kv_heads"]),
            head_dim=int(arch_raw["head_dim"]),
            kv_cache_dtype_bytes=int(arch_raw.get("kv_cache_dtype_bytes", 2)),
        )

    entry = ManifestEntry(
        model_id=matched["model_id"].strip(),
        filename=matched["filename"].strip(),
        source=matched["source"].strip(),
        gguf_source=str(matched.get("gguf_source", "")).strip(),
        revision=matched["revision"].strip(),
        license=matched["license"].strip(),
        quantization=matched["quantization"].strip(),
        file_size=file_size,
        sha256=sha256,
        chat_template=matched["chat_template"].strip(),
        architecture=arch,
        notes=str(matched.get("notes", "")),
    )
    return entry, actual_manifest_sha256


def verify_model_asset(config: AppConfig) -> VerifiedAsset:
    """Strictly verify confinement, manifest entry, existence, size, and SHA-256."""
    # Re-verify confinement against live filesystem symlinks before opening anything.
    model_path = resolve_confined_path(
        config.model.raw_path or str(config.model.path),
        project_root=config.project_root,
        approved_root=config.model.model_root,
        field_name="model.path",
    )
    manifest_path = resolve_confined_path(
        config.model.raw_manifest or str(config.model.manifest),
        project_root=config.project_root,
        approved_root=config.model.model_root,
        field_name="model.manifest",
    )

    entry, manifest_digest = load_manifest_entry(
        manifest_path,
        model_path.name,
        expected_manifest_sha256=config.model.manifest_sha256,
    )

    if not model_path.is_file():
        raise AssetError(
            f"Approved model file is missing: {model_path} "
            f"(expected {entry.model_id} {entry.quantization}, {entry.file_size} bytes, "
            f"sha256={entry.sha256}). Never fetches replacements automatically."
        )

    actual_size = model_path.stat().st_size
    if actual_size != entry.file_size:
        raise AssetError(
            f"Model file size mismatch for {model_path}: "
            f"manifest expects {entry.file_size} bytes, found {actual_size} bytes."
        )

    actual_sha256 = compute_sha256(model_path)
    if actual_sha256 != entry.sha256:
        raise AssetError(
            f"Model SHA-256 digest mismatch for {model_path}: "
            f"expected {entry.sha256}, computed {actual_sha256}. Refusing to load."
        )

    return VerifiedAsset(
        model_path=model_path,
        manifest_path=manifest_path,
        manifest_sha256=manifest_digest,
        entry=entry,
        actual_file_size=actual_size,
        actual_sha256=actual_sha256,
    )


def load_bench_matrix(
    matrix_path: str | Path, *, project_root: Path | None = None
) -> BenchMatrix:
    mfile = Path(matrix_path).resolve()
    if not mfile.is_file():
        raise ConfigError(f"Benchmark matrix file not found: {mfile}")

    try:
        raw = tomllib.loads(mfile.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"Failed to parse benchmark matrix {mfile}: {exc}") from exc

    root = (project_root or Path.cwd()).resolve()
    sweep = raw.get("sweep", {})
    raw_profiles = raw.get("profiles")
    if not isinstance(raw_profiles, list) or not raw_profiles:
        raise ConfigError("Benchmark matrix must define at least one [[profiles]] entry.")

    profiles: list[BenchProfile] = []
    seen_ids: set[str] = set()
    for item in raw_profiles:
        if not isinstance(item, dict):
            raise ConfigError("Each [[profiles]] entry must be a TOML table.")
        pid = str(item.get("id", "")).strip()
        if not pid or pid in seen_ids:
            raise ConfigError(f"Duplicate or empty profile id: {pid!r}.")
        seen_ids.add(pid)
        prof = BenchProfile(
            id=pid,
            n_ctx=_require_int(item, "n_ctx", 0),
            n_batch=_require_int(item, "n_batch", 0),
            n_ubatch=_require_int(item, "n_ubatch", 0),
            question=str(item.get("question", "")),
        )
        validate_inference_limits(
            InferenceConfig(
                n_ctx=prof.n_ctx,
                n_batch=prof.n_batch,
                n_ubatch=prof.n_ubatch,
                max_new_tokens=96,
            )
        )
        profiles.append(prof)

    suite_raw = str(sweep.get("decision_suite", "fixtures/decisions.jsonl"))
    suite_path = Path(suite_raw)
    if not suite_path.is_absolute():
        suite_path = (root / suite_path).resolve(strict=False)

    occ_targets = tuple(int(x) for x in sweep.get("occupancy_token_targets", [512, 2048, 3584]))

    return BenchMatrix(
        target_prompt_tokens=_require_int(sweep, "target_prompt_tokens", 1500),
        first_requests=_require_int(sweep, "first_requests", 1),
        warm_requests=_require_int(sweep, "warm_requests", 5),
        occupancy_profile=str(sweep.get("occupancy_profile", profiles[0].id)),
        occupancy_token_targets=occ_targets,
        warm_leak_profile=str(sweep.get("warm_leak_profile", profiles[0].id)),
        warm_leak_requests=_require_int(sweep, "warm_leak_requests", 20),
        max_swap_growth_bytes=_require_int(
            sweep, "max_swap_growth_bytes", 512 * 1024 * 1024
        ),
        decision_suite=suite_path,
        profiles=tuple(profiles),
    )


def inspect_lockfile(lockfile_path: Path) -> list[str]:
    """Inspect a pip requirements.lock for forbidden online/VCS/index directives."""
    violations: list[str] = []
    if not lockfile_path.is_file():
        return [f"Missing lockfile: {lockfile_path}"]

    forbidden_prefixes = (
        "--index-url",
        "-i ",
        "--extra-index-url",
        "--trusted-host",
        "-e ",
        "--editable",
        "-r ",
        "--requirement",
        "-c ",
        "--constraint",
    )
    has_package_line = False
    for lineno, raw_line in enumerate(
        lockfile_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        lower = line.lower()
        if any(lower.startswith(prefix) for prefix in forbidden_prefixes):
            violations.append(f"Line {lineno}: forbidden pip directive {line!r}")
        if any(scheme in lower for scheme in ("http://", "https://", "git+", "hg+", "svn+")):
            violations.append(f"Line {lineno}: forbidden remote or VCS URL {line!r}")
        if "==" in line:
            has_package_line = True
            if "--hash=sha256:" not in line and not line.endswith("\\"):
                violations.append(f"Line {lineno}: pinned package missing --hash=sha256: {line!r}")
    if not has_package_line:
        violations.append("Lockfile contains no pinned packages yet.")
    return violations
