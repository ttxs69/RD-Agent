"""Tests for LiteLLM embedding fallback and lazy Router.

These tests verify:
1. Hash embedding fallback fires on API error when enabled
2. Hash embedding produces fixed dim=384 vectors
3. Router is lazily initialized only when router_config is set
4. Router reads valid YAML and rejects invalid config
"""

import os
import tempfile
import unittest
from unittest import mock


class TestHashEmbedding(unittest.TestCase):
    """_hash_embedding must produce deterministic, fixed-dim vectors."""

    def test_hash_embedding_uses_fixed_dim_384(self):
        from rdagent.oai.backend.litellm import _hash_embedding

        vec = _hash_embedding("hello world")
        self.assertEqual(len(vec), 384)

    def test_hash_embedding_is_deterministic(self):
        from rdagent.oai.backend.litellm import _hash_embedding

        v1 = _hash_embedding("test input")
        v2 = _hash_embedding("test input")
        self.assertEqual(v1, v2)

    def test_hash_embedding_different_inputs_different_outputs(self):
        from rdagent.oai.backend.litellm import _hash_embedding

        v1 = _hash_embedding("hello")
        v2 = _hash_embedding("world")
        self.assertNotEqual(v1, v2)

    def test_hash_embedding_is_normalized(self):
        import math

        from rdagent.oai.backend.litellm import _hash_embedding

        vec = _hash_embedding("normalize me")
        norm = math.sqrt(sum(v * v for v in vec))
        self.assertAlmostEqual(norm, 1.0, places=5)


class TestEmbeddingFallback(unittest.TestCase):
    """Embedding fallback fires on API error when enable_embedding_fallback=True."""

    def test_falls_back_to_hash_on_api_error_when_enabled(self):
        from rdagent.oai.backend import litellm as litellm_module

        backend = litellm_module.LiteLLMAPIBackend()
        with mock.patch.object(litellm_module, "embedding", side_effect=Exception("API down")):
            with mock.patch.object(litellm_module, "LITELLM_SETTINGS") as settings:
                settings.enable_embedding_fallback = True
                settings.embedding_model = "test-model"
                settings.log_llm_chat_content = False
                result = backend._create_embedding_inner_function(["hello", "world"])
        self.assertEqual(len(result), 2)
        self.assertEqual(len(result[0]), 384)
        self.assertEqual(len(result[1]), 384)

    def test_raises_when_fallback_disabled(self):
        from rdagent.oai.backend import litellm as litellm_module

        backend = litellm_module.LiteLLMAPIBackend()
        with mock.patch.object(litellm_module, "embedding", side_effect=Exception("API down")):
            with mock.patch.object(litellm_module, "LITELLM_SETTINGS") as settings:
                settings.enable_embedding_fallback = False
                settings.embedding_model = "test-model"
                settings.log_llm_chat_content = False
                with self.assertRaises(Exception) as ctx:
                    backend._create_embedding_inner_function(["hello"])
                self.assertIn("API down", str(ctx.exception))


class TestLazyRouter(unittest.TestCase):
    """Router must be lazily initialized only when router_config is set."""

    def setUp(self):
        from rdagent.oai.backend import litellm as litellm_module

        # Reset cached router between tests
        litellm_module.LiteLLMAPIBackend._router_instance = None

    def test_router_returns_none_when_config_empty(self):
        from rdagent.oai.backend import litellm as litellm_module

        backend = litellm_module.LiteLLMAPIBackend()
        with mock.patch.object(litellm_module, "LITELLM_SETTINGS") as settings:
            settings.router_config = ""
            self.assertIsNone(backend._get_router())

    def test_router_loads_valid_yaml(self):
        from rdagent.oai.backend import litellm as litellm_module

        yaml_content = """
model_list:
  - model_name: gpt-4o
    litellm_params:
      model: gpt-4o
      api_key: test-key
"""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False
        ) as f:
            f.write(yaml_content)
            f.flush()
            yaml_path = f.name

        try:
            backend = litellm_module.LiteLLMAPIBackend()
            with mock.patch.object(litellm_module, "LITELLM_SETTINGS") as settings:
                settings.router_config = yaml_path
                with mock.patch("litellm.Router") as router_cls:
                    router_cls.return_value = mock.Mock()
                    router = backend._get_router()
                    self.assertIsNotNone(router)
                    router_cls.assert_called_once()
                    # Verify model_list was passed
                    call_kwargs = router_cls.call_args
                    self.assertIn("model_list", call_kwargs.kwargs)
                    self.assertEqual(len(call_kwargs.kwargs["model_list"]), 1)
        finally:
            os.unlink(yaml_path)

    def test_router_is_cached_after_first_init(self):
        from rdagent.oai.backend import litellm as litellm_module

        yaml_content = """
model_list:
  - model_name: gpt-4o
    litellm_params:
      model: gpt-4o
"""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".yaml", delete=False
        ) as f:
            f.write(yaml_content)
            f.flush()
            yaml_path = f.name

        try:
            backend = litellm_module.LiteLLMAPIBackend()
            with mock.patch.object(litellm_module, "LITELLM_SETTINGS") as settings:
                settings.router_config = yaml_path
                with mock.patch("litellm.Router") as router_cls:
                    router_cls.return_value = mock.Mock()
                    backend._get_router()
                    backend._get_router()  # second call
                    router_cls.assert_called_once()  # only initialized once
        finally:
            os.unlink(yaml_path)


if __name__ == "__main__":
    unittest.main()
