"""F1 tests: configuration parsing, path confinement, manifest verification, and lockfile checks."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path

from locally.config import (
    ModelArchitecture,
    build_fake_config,
    inspect_lockfile,
    load_bench_matrix,
    load_config,
    select_hardware_config_path,
    verify_model_asset,
)
from locally.errors import AcceleratorError, AssetError, ConfigError


def _write_temp_project(
    root: Path,
    *,
    model_bytes: bytes | None = b"FAKE_GGUF_BYTES_FOR_UNIT_TESTS",
    manifest_override: dict | None = None,
    toml_overrides: dict[str, object] | None = None,
) -> Path:
    models_dir = root / "models"
    configs_dir = root / "configs"
    models_dir.mkdir(parents=True, exist_ok=True)
    configs_dir.mkdir(parents=True, exist_ok=True)

    model_file = models_dir / "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
    if model_bytes is not None:
        model_file.write_bytes(model_bytes)
        digest = hashlib.sha256(model_bytes).hexdigest()
        size = len(model_bytes)
    else:
        digest = "0" * 64
        size = 1024

    manifest_data = manifest_override or {
        "schema_version": 1,
        "approved_models": [
            {
                "model_id": "Qwen3-4B-Instruct-2507",
                "filename": "Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
                "source": "https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507",
                "gguf_source": "local-unit-test",
                "revision": "test-rev",
                "license": "apache-2.0",
                "quantization": "Q4_K_M",
                "file_size": size,
                "sha256": digest,
                "chat_template": "qwen3-chatml",
                "architecture": {
                    "family": "qwen3",
                    "n_layers": 36,
                    "n_kv_heads": 8,
                    "head_dim": 128,
                    "kv_cache_dtype_bytes": 2,
                },
            }
        ],
    }
    (models_dir / "manifest.json").write_text(
        json.dumps(manifest_data), encoding="utf-8"
    )

    vals: dict[str, object] = {
        "model_root": "models",
        "path": "models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
        "manifest": "models/manifest.json",
        "accelerator": "cuda",
        "n_gpu_layers": -1,
        "backend": "embedded",
        "n_ctx": 4096,
        "n_batch": 256,
        "n_ubatch": 128,
        "max_new_tokens": 96,
        "temperature": 0.0,
        "seed": 42,
        "logits_all": False,
    }
    if toml_overrides:
        vals.update(toml_overrides)

    toml_text = (
        "[model]\n"
        f'model_root = "{vals["model_root"]}"\n'
        f'path = "{vals["path"]}"\n'
        f'manifest = "{vals["manifest"]}"\n'
        f'accelerator = "{vals["accelerator"]}"\n'
        f'n_gpu_layers = {vals["n_gpu_layers"]}\n'
        f'backend = "{vals["backend"]}"\n\n'
        "[inference]\n"
        f'n_ctx = {vals["n_ctx"]}\n'
        f'n_batch = {vals["n_batch"]}\n'
        f'n_ubatch = {vals["n_ubatch"]}\n'
        f'max_new_tokens = {vals["max_new_tokens"]}\n'
        f'temperature = {vals["temperature"]}\n'
        f'seed = {vals["seed"]}\n'
        f'logits_all = {str(vals["logits_all"]).lower()}\n'
    )
    cfg_path = configs_dir / "local.toml"
    cfg_path.write_text(toml_text, encoding="utf-8")
    return cfg_path


class TestConfigAndAssets(unittest.TestCase):
    def test_valid_config_and_manifest_verification(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = _write_temp_project(root)
            cfg = load_config(cfg_path, project_root=root, platform_name="win32")
            verified = verify_model_asset(cfg)
            self.assertEqual(verified.entry.model_id, "Qwen3-4B-Instruct-2507")
            self.assertEqual(verified.entry.quantization, "Q4_K_M")
            self.assertIsNotNone(verified.entry.architecture)
            assert verified.entry.architecture is not None
            # Spec Section 8 math check: 2 * 36 * 8 * 128 * 2 = 147,456 bytes/token -> 576 MiB @ 4096
            self.assertEqual(verified.entry.architecture.kv_bytes_per_token, 147_456)
            self.assertEqual(
                verified.entry.architecture.kv_bytes_for_context(4096),
                576 * 1024 * 1024,
            )

    def test_missing_model_file_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = _write_temp_project(root, model_bytes=None)
            cfg = load_config(cfg_path, project_root=root, platform_name="win32")
            with self.assertRaises(AssetError) as ctx:
                verify_model_asset(cfg)
            self.assertIn("missing", ctx.exception.message.lower())
            self.assertEqual(ctx.exception.exit_code, 3)

    def test_sha256_mismatch_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = _write_temp_project(root, model_bytes=b"original")
            # Tamper with file of identical length so size matches but digest mismatches.
            (root / "models" / "Qwen3-4B-Instruct-2507-Q4_K_M.gguf").write_bytes(b"tampered")
            cfg = load_config(cfg_path, project_root=root, platform_name="win32")
            with self.assertRaises(AssetError) as ctx:
                verify_model_asset(cfg)
            self.assertIn("mismatch", ctx.exception.message.lower())

    def test_unprovisioned_placeholder_digest_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad_manifest = {
                "schema_version": 1,
                "approved_models": [
                    {
                        "model_id": "Qwen3-4B-Instruct-2507",
                        "filename": "Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
                        "source": "https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507",
                        "revision": "rev",
                        "license": "apache-2.0",
                        "quantization": "Q4_K_M",
                        "file_size": 100,
                        "sha256": "UNPROVISIONED_REPLACE_WITH_TRUSTED_SHA256",
                        "chat_template": "qwen3-chatml",
                    }
                ],
            }
            cfg_path = _write_temp_project(root, manifest_override=bad_manifest)
            cfg = load_config(cfg_path, project_root=root, platform_name="win32")
            with self.assertRaises(AssetError):
                verify_model_asset(cfg)

    def test_path_escape_and_network_paths_rejected(self) -> None:
        bad_paths = [
            "../outside.gguf",
            "https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/model.gguf",
            "hf://Qwen/Qwen3-4B-Instruct-2507",
            "//fileserver/share/model.gguf",
            "Qwen/Qwen3-4B-Instruct-2507",
        ]
        for bad in bad_paths:
            with self.subTest(bad_path=bad):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    cfg_path = _write_temp_project(root, toml_overrides={"path": bad})
                    with self.assertRaises(AssetError):
                        load_config(cfg_path, project_root=root, platform_name="win32")

    def test_symlink_escaping_model_root_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outside = root / "outside.gguf"
            outside.write_bytes(b"secret")
            cfg_path = _write_temp_project(root, model_bytes=None)
            link_path = root / "models" / "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
            try:
                os.symlink(outside, link_path)
            except OSError:
                self.skipTest("Symlink creation requires elevated privileges on this Windows host")
            with self.assertRaises(AssetError):
                load_config(cfg_path, project_root=root, platform_name="win32")

    def test_invalid_batch_sizes_rejected(self) -> None:
        invalid_cases = [
            {"n_ubatch": 0, "n_batch": 256, "n_ctx": 4096},
            {"n_ubatch": 512, "n_batch": 256, "n_ctx": 4096},
            {"n_ubatch": 128, "n_batch": 8192, "n_ctx": 4096},
            {"n_ubatch": 128, "n_batch": 256, "n_ctx": 64, "max_new_tokens": 96},
        ]
        for overrides in invalid_cases:
            with self.subTest(overrides=overrides):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    cfg_path = _write_temp_project(root, toml_overrides=overrides)
                    with self.assertRaises(ConfigError):
                        load_config(cfg_path, project_root=root, platform_name="win32")

    def test_unsupported_accelerator_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Unknown accelerator
            cfg_unknown = _write_temp_project(root, toml_overrides={"accelerator": "rocm"})
            with self.assertRaises(ConfigError):
                load_config(cfg_unknown, project_root=root, platform_name="win32")

            # Metal on Windows
            cfg_metal = _write_temp_project(root, toml_overrides={"accelerator": "metal"})
            with self.assertRaises(AcceleratorError):
                load_config(cfg_metal, project_root=root, platform_name="win32")

            # CUDA on macOS
            cfg_cuda = _write_temp_project(root, toml_overrides={"accelerator": "cuda"})
            with self.assertRaises(AcceleratorError):
                load_config(cfg_cuda, project_root=root, platform_name="darwin")

            # CUDA with 0 GPU layers (silent CPU fallback not allowed)
            cfg_silent = _write_temp_project(
                root, toml_overrides={"accelerator": "cuda", "n_gpu_layers": 0}
            )
            with self.assertRaises(ConfigError):
                load_config(cfg_silent, project_root=root, platform_name="win32")

    def test_phase1_matrix_and_lockfile_inspector(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        matrix = load_bench_matrix(
            repo_root / "configs" / "phase1.toml", project_root=repo_root
        )
        self.assertEqual([p.id for p in matrix.profiles], ["P0", "P1", "P2", "P3", "P4", "P5"])
        self.assertEqual(matrix.first_requests + matrix.warm_requests, 6)

        with tempfile.TemporaryDirectory() as tmp:
            lf = Path(tmp) / "requirements.lock"
            lf.write_text(
                "--extra-index-url https://example.com/simple\n"
                "psutil==6.0.0\n",
                encoding="utf-8",
            )
            violations = inspect_lockfile(lf)
            self.assertTrue(any("forbidden pip directive" in v for v in violations))
            self.assertTrue(any("missing --hash=sha256:" in v for v in violations))

    def test_qwen3_4b_kv_math(self) -> None:
        arch = ModelArchitecture("qwen3", n_layers=36, n_kv_heads=8, head_dim=128, kv_cache_dtype_bytes=2)
        self.assertEqual(arch.kv_bytes_per_token, 147_456)
        self.assertEqual(arch.kv_bytes_for_context(4096), 576 * 1024 * 1024)

    def test_build_fake_config_is_platform_neutral_without_gguf(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as tmp:
            bare_root = Path(tmp)
            for plat in ("darwin", "win32"):
                cfg = build_fake_config(bare_root, n_ctx=120, platform_name=plat)
                self.assertEqual(cfg.model.backend, "fake")
                self.assertEqual(cfg.model.accelerator, "cpu")
                self.assertEqual(cfg.model.n_gpu_layers, 0)
                self.assertEqual(cfg.inference.n_ctx, 120)
                self.assertLessEqual(cfg.inference.n_batch, cfg.inference.n_ctx)
                self.assertLessEqual(cfg.inference.n_ubatch, cfg.inference.n_batch)

        # Platform-specific hardware target selection keeps incompatible overrides failing.
        self.assertEqual(
            select_hardware_config_path(repo_root, platform_name="darwin", config_override=""),
            repo_root / "configs" / "local.mac.toml",
        )
        self.assertEqual(
            select_hardware_config_path(repo_root, platform_name="win32", config_override=""),
            repo_root / "configs" / "local.toml",
        )
        explicit_cuda = select_hardware_config_path(
            repo_root, platform_name="darwin", config_override="configs/local.toml"
        )
        with self.assertRaises(AcceleratorError):
            load_config(explicit_cuda, project_root=repo_root, platform_name="darwin")

    def test_model_config_use_mmap_parsing_validation_and_backend_propagation(self) -> None:
        """ModelConfig.use_mmap parses strictly as bool and propagates explicitly to llama_cpp.Llama."""
        import sys
        import types
        from unittest.mock import patch

        from locally.inference.embedded import EmbeddedLlamaBackend

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = _write_temp_project(root)
            # Default when omitted stays True for backward compatibility.
            cfg_default = load_config(cfg_path, project_root=root, platform_name="win32")
            self.assertTrue(cfg_default.model.use_mmap)

            # Explicit false parses cleanly.
            cfg_path.write_text(
                cfg_path.read_text(encoding="utf-8").replace(
                    'backend = "embedded"', 'backend = "embedded"\nuse_mmap = false'
                ),
                encoding="utf-8",
            )
            cfg_false = load_config(cfg_path, project_root=root, platform_name="win32")
            self.assertFalse(cfg_false.model.use_mmap)

            # Non-boolean value fails closed with ConfigError.
            cfg_path.write_text(
                cfg_path.read_text(encoding="utf-8").replace("use_mmap = false", 'use_mmap = "false"'),
                encoding="utf-8",
            )
            with self.assertRaises(ConfigError):
                load_config(cfg_path, project_root=root, platform_name="win32")

            # Verify EmbeddedLlamaBackend propagates use_mmap explicitly into llama_cpp.Llama(**kwargs).
            captured_kwargs: list[dict[str, object]] = []

            class _StubLlama:
                def __init__(self, **kwargs: object) -> None:
                    captured_kwargs.append(dict(kwargs))
                    self.n_batch = int(kwargs.get("n_batch", 256))  # type: ignore[arg-type]
                    self.n_ubatch = int(kwargs.get("n_ubatch", 128))  # type: ignore[arg-type]
                    self.n_threads = None
                    self.model_params = types.SimpleNamespace(
                        n_gpu_layers=int(kwargs.get("n_gpu_layers", -1)),  # type: ignore[arg-type]
                        use_mmap=bool(kwargs.get("use_mmap", True)),
                    )

                def n_ctx(self) -> int:
                    return 4096

                def set_cache(self, _cache: object) -> None:
                    return None

                def close(self) -> None:
                    return None

            stub_mod = types.ModuleType("llama_cpp")
            stub_mod.Llama = _StubLlama  # type: ignore[attr-defined]
            stub_mod.llama_supports_gpu_offload = lambda: True  # type: ignore[attr-defined]
            stub_mod.llama_print_system_info = lambda: b"CUDA : ARCHS = 860"  # type: ignore[attr-defined]

            with patch.dict(sys.modules, {"llama_cpp": stub_mod}):
                for expected_mmap, cfg_obj in ((True, cfg_default), (False, cfg_false)):
                    backend = EmbeddedLlamaBackend()
                    rt = backend.load(cfg_obj)
                    try:
                        self.assertEqual(rt.use_mmap, expected_mmap)
                    finally:
                        backend.close()

            self.assertEqual(len(captured_kwargs), 2)
            self.assertIs(captured_kwargs[0].get("use_mmap"), True)
            self.assertIs(captured_kwargs[1].get("use_mmap"), False)

        # Verify committed platform defaults and preserved Windows baseline config.
        repo_root = Path(__file__).resolve().parent.parent
        win_cfg = load_config(repo_root / "configs" / "local.toml", project_root=repo_root, platform_name="win32")
        win_base_cfg = load_config(
            repo_root / "configs" / "local.win-mmap-baseline.toml",
            project_root=repo_root,
            platform_name="win32",
        )
        mac_cfg = load_config(repo_root / "configs" / "local.mac.toml", project_root=repo_root, platform_name="darwin")
        self.assertFalse(win_cfg.model.use_mmap)
        self.assertTrue(win_base_cfg.model.use_mmap)
        self.assertTrue(mac_cfg.model.use_mmap)


if __name__ == "__main__":
    unittest.main()
