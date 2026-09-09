from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deployments.official_baselines import gcro_official_runtime as runtime


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def getcode(self) -> int:
        return 200

    def read(self) -> bytes:
        return json.dumps(self.payload).encode("utf-8")


class GraphRAGStreamBridgeTest(unittest.TestCase):
    def test_one_nonstream_http_response_becomes_one_async_chunk(self) -> None:
        try:
            from graphrag_llm.completion import create_completion
        except ImportError:
            self.skipTest("run this test in the pinned GraphRAG environment")

        request = {
            "method": "graphrag_controlled",
            "setting": "controlled",
            "workspace_key": "b" * 64,
            "generation": {
                "model_id": "llama3-8b-instruct",
                "temperature": 0.0,
                "max_output_tokens": 256,
                "seed": 42,
            },
        }
        tmp_root = Path("/data/gaiyiming/gcro_tcss_revision_20260905/tmp")
        tmp_root.mkdir(parents=True, exist_ok=True)
        observed_payloads: list[dict[str, Any]] = []

        def fake_urlopen(http_request: Any, timeout: float) -> _FakeHTTPResponse:
            self.assertEqual(timeout, 600.0)
            observed_payloads.append(json.loads(http_request.data))
            return _FakeHTTPResponse(
                {
                    "id": "stream-shape-test",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "llama3-8b-instruct",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "Paris"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 11,
                        "completion_tokens": 1,
                        "total_tokens": 12,
                    },
                }
            )

        with tempfile.TemporaryDirectory(prefix="stream-bridge-", dir=tmp_root) as temp:
            graph_runtime = runtime.create_graphrag_runtime(
                request=request,
                workspace_dir=Path(temp),
            )
            provider = create_completion(
                graph_runtime.config.completion_models["gcro_common_completion"]
            )

            async def invoke() -> list[Any]:
                stream = await provider.completion_async(
                    messages=[{"role": "user", "content": "Capital of France?"}],
                    stream=True,
                )
                return [chunk async for chunk in stream]

            with patch.object(runtime.urllib.request, "urlopen", fake_urlopen):
                chunks = asyncio.run(invoke())
                provider.completion(
                    messages=[{"role": "user", "content": "Native map JSON"}],
                    response_format={"type": "json_object"},
                )

        self.assertEqual(len(observed_payloads), 2)
        self.assertIs(observed_payloads[0]["stream"], False)
        self.assertEqual(observed_payloads[0]["max_tokens"], 256)
        self.assertEqual(observed_payloads[0]["response_format"], {"type": "json_object"})
        self.assertEqual(observed_payloads[1]["response_format"], {"type": "json_object"})
        self.assertEqual(observed_payloads[1]["max_tokens"], 4096)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].choices[0].delta.content, "Paris")
        self.assertEqual(chunks[0].usage.prompt_tokens, 11)
        self.assertEqual(chunks[0].usage.completion_tokens, 1)
        summary = graph_runtime.usage_meter.summary()
        self.assertGreaterEqual(summary.pop("provider_latency_seconds"), 0.0)
        self.assertEqual(
            summary,
            {
                "requests": 2,
                "completions": 2,
                "input_tokens": 22,
                "output_tokens": 2,
            },
        )


class LightRAGFinalFormatTest(unittest.TestCase):
    def test_only_final_answer_gains_json_format_after_keyword_classification(self) -> None:
        try:
            import lightrag  # noqa: F401
        except ImportError:
            self.skipTest("run this test in the pinned LightRAG environment")

        request = {
            "method": "lightrag_controlled",
            "setting": "controlled",
            "workspace_key": "c" * 64,
            "generation": {
                "model_id": "llama3-8b-instruct",
                "temperature": 0.0,
                "max_output_tokens": 256,
                "seed": 42,
            },
        }
        observed: list[dict[str, Any]] = []

        def fake_urlopen(http_request: Any, timeout: float) -> _FakeHTTPResponse:
            del timeout
            observed.append(json.loads(http_request.data))
            return _FakeHTTPResponse(
                {
                    "id": "format-test",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "llama3-8b-instruct",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": '{"answer":"Paris"}',
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16},
                }
            )

        tmp_root = Path("/data/gaiyiming/gcro_tcss_revision_20260905/tmp")
        tmp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="final-format-", dir=tmp_root) as temp:
            light_runtime = runtime.create_lightrag_runtime(
                request=request, workspace_dir=Path(temp)
            )

            async def invoke() -> None:
                await light_runtime.llm_model_func("Native extraction")
                light_runtime.usage_meter.set_phase("online_query")
                await light_runtime.llm_model_func(
                    "Native keywords",
                    response_format={"type": "json_object"},
                )
                await light_runtime.llm_model_func("Native final short-answer JSON")

            with patch.object(runtime.urllib.request, "urlopen", fake_urlopen):
                asyncio.run(invoke())
        self.assertEqual(len(observed), 3)
        self.assertNotIn("response_format", observed[0])
        self.assertEqual(observed[0]["max_tokens"], 4096)
        self.assertEqual(observed[1]["response_format"], {"type": "json_object"})
        self.assertEqual(observed[1]["max_tokens"], 4096)
        self.assertEqual(observed[2]["response_format"], {"type": "json_object"})
        self.assertEqual(observed[2]["max_tokens"], 256)
        self.assertEqual(
            [row["stage"] for row in light_runtime.usage_meter.chat_budget_trace()],
            ["indexing", "query_intermediate", "final_answer"],
        )


if __name__ == "__main__":
    unittest.main()
