"""Tests for OpenAI/Azure endpoint handling in the LLM matcher."""

from __future__ import annotations

import unittest

from src.llm_matcher import _azure_resource_endpoint, _is_openai_v1_base_url


class TestLLMEndpointHandling(unittest.TestCase):
    def test_v1_base_url_detection(self) -> None:
        self.assertTrue(
            _is_openai_v1_base_url("https://example.openai.azure.com/openai/v1")
        )
        self.assertTrue(
            _is_openai_v1_base_url("https://example.openai.azure.com/openai/v1/")
        )
        self.assertFalse(_is_openai_v1_base_url("https://example.openai.azure.com"))

    def test_azure_resource_endpoint_normalization(self) -> None:
        self.assertEqual(
            _azure_resource_endpoint("https://example.openai.azure.com/openai/v1/"),
            "https://example.openai.azure.com",
        )
        self.assertEqual(
            _azure_resource_endpoint("https://example.openai.azure.com/openai/"),
            "https://example.openai.azure.com",
        )
        self.assertEqual(
            _azure_resource_endpoint("https://example.openai.azure.com/"),
            "https://example.openai.azure.com",
        )


if __name__ == "__main__":
    unittest.main()
