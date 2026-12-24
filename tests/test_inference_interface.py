"""F2 & F3 tests: context boundary, isolation, concurrency, cleanup, and architectural boundary."""

from __future__ import annotations

import ast
import threading
import unittest
from pathlib import Path

from locally.config import AppConfig, InferenceConfig, MeasurementConfig, ModelConfig
from locally.errors import ConcurrencyError, ContextOverflowError, GenerationTimeoutError, LocallyError
from locally.inference import ChatMessage, FakeBackend, GenerationRequest, InferenceBackend
from locally.prompts import build_decision_messages


def _fake_config(n_ctx: int = 128, max_new_tokens: int = 16) -> AppConfig:
    root = Path.cwd()
    return AppConfig(
        project_root=root,
        config_path=root / "configs" / "local.toml",
        model=ModelConfig(
            model_root=root / "models",
            path=root / "models" / "Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
            manifest=root / "models" / "manifest.json",
            accelerator="cpu",
            n_gpu_layers=0,
            backend="fake",
        ),
        inference=InferenceConfig(
            n_ctx=n_ctx,
            n_batch=min(64, n_ctx),
            n_ubatch=min(32, n_ctx),
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            seed=42,
            logits_all=False,
        ),
        measurement=MeasurementConfig(),
    )


class TestInferenceInterface(unittest.TestCase):
    def test_exact_context_boundary_accepted_and_plus_one_rejected_before_inference(self) -> None:
        max_new = 16
        backend = FakeBackend()
        # First measure exact token count of a base prompt at large n_ctx, then craft exact n_ctx.
        probe_cfg = _fake_config(n_ctx=512, max_new_tokens=max_new)
        backend.load(probe_cfg)
        msgs = build_decision_messages("Show sales before refunds by region.")
        exact_prompt_tokens = backend.count_tokens(msgs)
        backend.close()

        # Case 1: prompt_tokens + max_new_tokens == n_ctx -> ACCEPTED
        exact_n_ctx = exact_prompt_tokens + max_new
        backend_ok = FakeBackend()
        backend_ok.load(_fake_config(n_ctx=exact_n_ctx, max_new_tokens=max_new))
        reply = backend_ok.generate(
            GenerationRequest(messages=msgs, max_new_tokens=max_new)
        )
        self.assertEqual(reply.usage.prompt_tokens, exact_prompt_tokens)
        self.assertEqual(backend_ok.generate_call_count, 1)
        backend_ok.close()

        # Case 2: prompt_tokens + max_new_tokens == n_ctx + 1 -> REJECTED before inference
        backend_over = FakeBackend()
        backend_over.load(_fake_config(n_ctx=exact_n_ctx - 1, max_new_tokens=max_new))
        with self.assertRaises(ContextOverflowError):
            backend_over.generate(
                GenerationRequest(messages=msgs, max_new_tokens=max_new)
            )
        self.assertEqual(backend_over.generate_call_count, 0)
        backend_over.close()

    def test_independent_requests_and_two_agent_roles_do_not_leak_state(self) -> None:
        def run_agent_role(backend: InferenceBackend, prompt: str) -> str:
            # Notice this caller never imports llama_cpp — only InferenceBackend.
            reply = backend.generate(
                GenerationRequest(
                    messages=build_decision_messages(prompt),
                    max_new_tokens=32,
                    reset_kv_cache=True,
                )
            )
            return reply.text

        backend = FakeBackend()
        with backend:
            backend.load(_fake_config(n_ctx=512, max_new_tokens=32))
            planner_out = run_agent_role(backend, "Show sales before refunds by region.")
            verifier_out = run_agent_role(backend, "Show sales after refunds.")
            self.assertIn('"Region"', planner_out)
            self.assertIn('"clarify"', verifier_out)
            self.assertEqual(backend.reset_count, 2)
            self.assertEqual(len(backend._last_sequence_history), 1)

    def test_overlapping_generations_rejected(self) -> None:
        started = threading.Event()
        release = threading.Event()

        def blocking_responder(messages):
            started.set()
            release.wait(timeout=3.0)
            return '{"group":"Region","metric":"gross"}', "stop"

        backend = FakeBackend(responder=blocking_responder)
        backend.load(_fake_config(n_ctx=512, max_new_tokens=32))
        msgs = build_decision_messages("Show sales before refunds by region.")
        req = GenerationRequest(messages=msgs, max_new_tokens=32)

        first_result: list[str] = []

        def worker():
            reply = backend.generate(req)
            first_result.append(reply.text)

        t = threading.Thread(target=worker)
        t.start()
        self.assertTrue(started.wait(timeout=2.0))

        try:
            with self.assertRaises(ConcurrencyError):
                backend.generate(req)
        finally:
            release.set()
            t.join(timeout=3.0)
            backend.close()

        self.assertEqual(len(first_result), 1)

    def test_close_safe_after_success_error_and_double_close(self) -> None:
        backend = FakeBackend(fail_on_generate=LocallyError("boom"))
        backend.load(_fake_config(n_ctx=512, max_new_tokens=32))
        with self.assertRaises(LocallyError):
            backend.generate(
                GenerationRequest(
                    messages=(ChatMessage("user", "hi"),),
                    max_new_tokens=16,
                )
            )
        backend.close()
        backend.close()  # Idempotent second close must be safe.
        self.assertEqual(backend.close_call_count, 2)
        with self.assertRaises(LocallyError):
            backend.count_tokens((ChatMessage("user", "hi"),))

    def test_timeout_error(self) -> None:
        backend = FakeBackend(delay_seconds=0.25)
        backend.load(_fake_config(n_ctx=512, max_new_tokens=32))
        try:
            with self.assertRaises(GenerationTimeoutError):
                backend.generate(
                    GenerationRequest(
                        messages=build_decision_messages("Show sales before refunds by region."),
                        max_new_tokens=32,
                        timeout_seconds=0.05,
                    )
                )
        finally:
            backend.close()

    def test_only_embedded_module_may_import_llama_cpp(self) -> None:
        """Day 1 architectural boundary check: no caller imports llama_cpp directly."""
        repo_root = Path(__file__).resolve().parent.parent
        locally_dir = repo_root / "locally"
        allowed = (locally_dir / "inference" / "embedded.py").resolve()

        offenders: list[str] = []
        for py_file in locally_dir.rglob("*.py"):
            if py_file.resolve() == allowed:
                continue
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "llama_cpp" or alias.name.startswith("llama_cpp."):
                            offenders.append(f"{py_file}: import {alias.name}")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    if mod == "llama_cpp" or mod.startswith("llama_cpp."):
                        offenders.append(f"{py_file}: from {mod} import ...")

        self.assertEqual(offenders, [], f"Forbidden llama_cpp imports outside embedded.py: {offenders}")


if __name__ == "__main__":
    unittest.main()
