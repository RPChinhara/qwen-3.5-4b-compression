from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from evaluation.vllm_runner import VLLMGenerator


class _Progress:
    def __init__(self) -> None:
        self.updated = 0

    def update(self, count: int) -> None:
        self.updated += count

    def write(self, _message: str) -> None:
        pass

    def set_postfix(self, **_kwargs: object) -> None:
        pass


class _FakeEngine:
    def __init__(self) -> None:
        self.active = 0
        self.max_active = 0
        self.request_ids: list[str] = []

    async def generate(self, prompt: str, _params: object, request_id: str):
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        self.request_ids.append(request_id)
        try:
            await asyncio.sleep(0.01 if prompt == "slow" else 0)
            yield SimpleNamespace(outputs=[SimpleNamespace(text=prompt, token_ids=[0])])
        finally:
            self.active -= 1


def _generator(max_concurrency: int = 2) -> VLLMGenerator:
    generator = VLLMGenerator.__new__(VLLMGenerator)
    generator._engine = _FakeEngine()
    generator.max_concurrency = max_concurrency
    generator._in_flight = 0
    generator._generated_tokens = 0
    generator._gen_start = 0.0
    return generator


def test_async_generation_is_bounded_and_preserves_input_order() -> None:
    generator = _generator(max_concurrency=2)
    progress = _Progress()

    responses = asyncio.run(
        generator._generate_async(
            ["slow", "fast", "fast", "slow"],
            object(),
            progress,
            0,
        )
    )

    assert responses == ["slow", "fast", "fast", "slow"]
    assert generator._engine.max_active == 2
    assert progress.updated == 4


def test_on_response_sees_each_result_with_its_input_index() -> None:
    generator = _generator(max_concurrency=2)
    seen: dict[int, str] = {}

    asyncio.run(
        generator._generate_async(
            ["slow", "fast", "other"],
            object(),
            _Progress(),
            0,
            lambda index, response: seen.__setitem__(index, response),
        )
    )

    assert seen == {0: "slow", 1: "fast", 2: "other"}


def test_async_generation_surfaces_request_errors() -> None:
    generator = _generator()

    async def failing_generate(*args: object, **kwargs: object):
        raise ValueError("boom")
        yield  # pragma: no cover

    generator._engine.generate = failing_generate

    with pytest.raises(RuntimeError, match="prompt index"):
        asyncio.run(
            generator._generate_async(
                ["prompt"],
                object(),
                _Progress(),
                0,
            )
        )
