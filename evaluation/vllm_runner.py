"""vLLM-backed generation for the evaluation scripts."""

from __future__ import annotations

import asyncio
import gc
import inspect
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Sequence

try:
    from .cache_env import configure_hf_cache
except ImportError:
    from cache_env import configure_hf_cache

configure_hf_cache()

from tqdm.auto import tqdm
from transformers import AutoTokenizer, BatchEncoding, PreTrainedTokenizerBase


# Evaluator-level settings. These must not use the ``VLLM_`` prefix: vLLM scans
# the environment for ``VLLM_*`` names and warns about any it does not define.
EVAL_ENV_DEFAULTS = {
    "MAX_CONCURRENCY": "120",
    "EVAL_GPU_MEMORY_UTILIZATION": "0.75",
    "EVAL_MAX_NUM_SEQS": "120",
}
# Real vLLM environment variables, consumed by vLLM itself.
VLLM_ENV_DEFAULTS = {
    "VLLM_USE_FLASHINFER_SAMPLER": "0",
}
# Old names used before the rename; still honored, then removed from the
# environment so vLLM does not warn about them.
_LEGACY_ENV_NAMES = {
    "VLLM_GPU_MEMORY_UTILIZATION": "EVAL_GPU_MEMORY_UTILIZATION",
    "VLLM_MAX_NUM_SEQS": "EVAL_MAX_NUM_SEQS",
}


def configure_vllm_environment() -> dict[str, str]:
    """Set evaluation and vLLM defaults before vLLM is imported."""
    for legacy, current in _LEGACY_ENV_NAMES.items():
        legacy_value = os.environ.pop(legacy, None)
        if legacy_value is not None:
            os.environ.setdefault(current, legacy_value)
    for key, value in {**EVAL_ENV_DEFAULTS, **VLLM_ENV_DEFAULTS}.items():
        os.environ.setdefault(key, value)
    return {key: os.environ[key] for key in (*EVAL_ENV_DEFAULTS, *VLLM_ENV_DEFAULTS)}


def _parse_int_env(name: str) -> int:
    value = os.environ[name]
    try:
        parsed = int(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}") from exc
    if parsed <= 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return parsed


def _parse_float_env(name: str) -> float:
    value = os.environ[name]
    try:
        parsed = float(value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a float, got {value!r}") from exc
    if not 0.0 < parsed <= 1.0:
        raise ValueError(f"{name} must be in (0, 1], got {value!r}")
    return parsed


def _dtype_for_vllm(dtype: str) -> str:
    if dtype == "float32":
        return "float32"
    if dtype == "float16":
        return "float16"
    if dtype == "bfloat16":
        return "bfloat16"
    raise ValueError(f"Unsupported dtype for vLLM: {dtype!r}")


def _call_with_supported_kwargs(fn: Any, **kwargs: Any) -> Any:
    """Call ``fn`` with only kwargs supported by its signature when available."""
    try:
        signature = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(**kwargs)

    if any(
        param.kind == inspect.Parameter.VAR_KEYWORD
        for param in signature.parameters.values()
    ):
        return fn(**kwargs)

    supported = {
        name: value
        for name, value in kwargs.items()
        if name in signature.parameters
    }
    return fn(**supported)


class VLLMGenerator:
    """Single-engine vLLM generator with HF chat-template compatibility."""

    def __init__(
        self,
        model_name: str | Path,
        *,
        dtype: str = "bfloat16",
        device_map: str = "auto",
        max_model_len: int | None = None,
    ) -> None:
        env = configure_vllm_environment()
        self.model_name = str(model_name)
        self.dtype = _dtype_for_vllm(dtype)
        self.device_map = device_map
        self.max_concurrency = _parse_int_env("MAX_CONCURRENCY")
        self.max_num_seqs = _parse_int_env("EVAL_MAX_NUM_SEQS")
        self.gpu_memory_utilization = _parse_float_env(
            "EVAL_GPU_MEMORY_UTILIZATION"
        )
        self._engine: Any | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._request_counter = 0
        self._generated_tokens = 0
        self._gen_start = 0.0
        self._in_flight = 0

        if self.device_map not in ("auto", "cuda", "cuda:0", ""):
            print(
                "[vLLM] --device-map is kept for CLI compatibility; "
                f"vLLM will use its own placement instead of {self.device_map!r}."
            )

        print(f"[vLLM] Loading model: {self.model_name}")
        print(
            "[vLLM] GPU memory utilization: "
            f"{self.gpu_memory_utilization:.2f}"
        )
        print(f"[vLLM] max_num_seqs: {self.max_num_seqs}")
        print(f"[vLLM] max concurrency: {self.max_concurrency}")
        print(f"[vLLM] VLLM_USE_FLASHINFER_SAMPLER: {env['VLLM_USE_FLASHINFER_SAMPLER']}")

        try:
            from vllm import AsyncEngineArgs, AsyncLLMEngine
        except Exception as exc:
            raise RuntimeError(
                "Failed to import vLLM. Install vLLM in the evaluation "
                f"environment before running this evaluator. Original error: {exc}"
            ) from exc

        try:
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError(
                    "vLLM did not detect a CUDA GPU. Run this evaluator on "
                    "the GPU evaluation machine, or make a CUDA device visible "
                    "before starting evaluation."
                )

            self.tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=True,
            )
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.padding_side = "left"

            engine_args = _call_with_supported_kwargs(
                AsyncEngineArgs,
                model=self.model_name,
                tokenizer=self.model_name,
                dtype=self.dtype,
                trust_remote_code=True,
                gpu_memory_utilization=self.gpu_memory_utilization,
                max_num_seqs=self.max_num_seqs,
                tensor_parallel_size=1,
                disable_log_stats=False,
                language_model_only=True,
                **({} if max_model_len is None else {"max_model_len": max_model_len}),
            )
            self._engine = AsyncLLMEngine.from_engine_args(engine_args)
            self._loop = asyncio.new_event_loop()
        except Exception as exc:
            self.close()
            raise RuntimeError(
                "Failed to initialize vLLM for "
                f"{self.model_name!r}. Original error: {exc}"
            ) from exc

    def dispatch_batch_size(self, requested_batch_size: int) -> int:
        requested = max(1, int(requested_batch_size))
        if requested != self.max_concurrency:
            print(
                "[vLLM] --batch-size="
                f"{requested} retained for CLI compatibility; "
                f"dispatching up to MAX_CONCURRENCY={self.max_concurrency} "
                "prompts per vLLM generate call."
            )
        return self.max_concurrency

    @property
    def supports_continuous_dispatch(self) -> bool:
        return True

    def _chat_texts(
        self,
        prompts: Sequence[str],
        enable_thinking: bool | None = None,
    ) -> list[str | list[int] | list[str] | list[list[int]] | BatchEncoding[Any]]:
        template_kwargs = (
            {} if enable_thinking is None
            else {"enable_thinking": enable_thinking}
        )
        return [
            self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                **template_kwargs,
            )
            for prompt in prompts
        ]

    def _sampling_params(
        self,
        *,
        max_new_tokens: int,
        temperature: float,
        top_p: float = 1.0,
        top_k: int | None = None,
        **optional: Any,
    ) -> Any:
        try:
            from vllm import SamplingParams
        except Exception as exc:
            raise RuntimeError(f"Failed to import vLLM SamplingParams: {exc}") from exc

        do_sample = temperature > 0
        kwargs: dict[str, Any] = {
            "max_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "skip_special_tokens": True,
            **{
                name: value
                for name, value in optional.items()
                if value is not None
            },
        }
        if do_sample:
            kwargs["top_k"] = 50 if top_k is None else top_k
        eos_token_id = self.tokenizer.eos_token_id
        if eos_token_id is not None:
            kwargs["stop_token_ids"] = [eos_token_id]

        try:
            return _call_with_supported_kwargs(SamplingParams, **kwargs)
        except TypeError:
            kwargs.pop("skip_special_tokens", None)
            return _call_with_supported_kwargs(SamplingParams, **kwargs)

    def generate_responses(
        self,
        prompts: Sequence[str],
        *,
        max_new_tokens: int = 4096,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int | None = None,
        min_p: float | None = None,
        presence_penalty: float | None = None,
        repetition_penalty: float | None = None,
        seed: int | None = None,
        enable_thinking: bool | None = None,
        batch_size: int = 4,
        show_progress: bool = True,
        desc: str = "Generating",
        on_response: Callable[[int, str], None] | None = None,
    ) -> list[str]:
        if self._engine is None:
            raise RuntimeError("vLLM engine is not initialized")

        sampling_params = self._sampling_params(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            presence_penalty=presence_penalty,
            repetition_penalty=repetition_penalty,
            seed=seed,
        )
        pbar = tqdm(
            total=len(prompts),
            desc=desc,
            unit="ex",
            disable=not show_progress,
            # Redraw on every completed request, and only then.
            mininterval=0,
            miniters=1,
        )

        self._generated_tokens = 0
        self._in_flight = 0
        self._gen_start = time.perf_counter()
        try:
            # ``batch_size`` remains part of the public evaluator contract. For
            # vLLM, MAX_CONCURRENCY is the application-level in-flight limit;
            # the engine performs continuous batching independently.
            del batch_size
            chat_texts = self._chat_texts(prompts, enable_thinking)
            request_prefix = self._request_counter
            self._request_counter += len(chat_texts)
            return self._run_async(
                self._generate_async(
                    chat_texts,
                    sampling_params,
                    pbar,
                    request_prefix,
                    on_response,
                )
            )
        finally:
            pbar.close()

    def _update_progress(self, pbar: Any) -> None:
        """Advance the bar by one completed request and redraw it once."""
        elapsed = max(time.perf_counter() - self._gen_start, 1e-9)
        pbar.set_postfix(
            running=self._in_flight,
            tok_s=f"{self._generated_tokens / elapsed:.1f}",
            refresh=False,
        )
        pbar.update(1)

    async def _generate_one(
        self,
        chat_text: str,
        sampling_params: Any,
        request_id: str,
        pbar: Any | None = None,
    ) -> str:
        assert self._engine is not None
        final_output: Any | None = None
        seen_tokens = 0
        started = time.perf_counter()
        self._in_flight += 1
        if pbar is not None:
            pbar.write(
                f"[vLLM] start {request_id} "
                f"(in flight: {self._in_flight})"
            )
        try:
            async for output in self._engine.generate(
                chat_text,
                sampling_params,
                request_id,
            ):
                final_output = output
                if output.outputs:
                    count = len(output.outputs[0].token_ids)
                    self._generated_tokens += count - seen_tokens
                    seen_tokens = count
        finally:
            self._in_flight -= 1
        if pbar is not None:
            took = max(time.perf_counter() - started, 1e-9)
            pbar.write(
                f"[vLLM] done {request_id}: {seen_tokens} tokens in "
                f"{took:.1f}s ({seen_tokens / took:.1f} tok/s)"
            )
        if final_output is None or not getattr(final_output, "outputs", None):
            raise RuntimeError(
                f"vLLM returned no candidates for request {request_id}"
            )
        return final_output.outputs[0].text

    async def _generate_async(
        self,
        chat_texts: Sequence[str],
        sampling_params: Any,
        pbar: Any,
        request_prefix: int,
        on_response: Callable[[int, str], None] | None = None,
    ) -> list[str]:
        results: list[str | None] = [None] * len(chat_texts)
        pending_indices = iter(range(len(chat_texts)))
        lock = asyncio.Lock()

        async def worker() -> None:
            while True:
                async with lock:
                    try:
                        index = next(pending_indices)
                    except StopIteration:
                        return
                try:
                    results[index] = await self._generate_one(
                        chat_texts[index],
                        sampling_params,
                        f"eval-{request_prefix + index}",
                        pbar,
                    )
                    if on_response is not None:
                        on_response(index, results[index])
                    self._update_progress(pbar)
                except Exception as exc:
                    raise RuntimeError(
                        f"vLLM generation failed for prompt index {index}: {exc}"
                    ) from exc

        worker_count = min(self.max_concurrency, len(chat_texts))
        tasks = [asyncio.create_task(worker()) for _ in range(worker_count)]
        try:
            await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

        if any(response is None for response in results):
            raise RuntimeError("vLLM did not return a response for every prompt")
        return [response for response in results if response is not None]

    def _run_async(self, coroutine: Any) -> Any:
        """Run a coroutine without nesting the caller's event loop."""
        if self._loop is None:
            raise RuntimeError("vLLM event loop is not initialized")
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return self._loop.run_until_complete(coroutine)

        result: list[Any] = []
        error: list[BaseException] = []

        def run() -> None:
            try:
                result.append(self._loop.run_until_complete(coroutine))
            except BaseException as exc:
                error.append(exc)

        thread = threading.Thread(target=run, name="vllm-eval-loop")
        thread.start()
        thread.join()
        if error:
            raise error[0]
        return result[0]

    def close(self) -> None:
        engine = self._engine
        self._engine = None
        if engine is None:
            return

        for owner in (engine, getattr(engine, "engine", None)):
            if owner is None:
                continue
            for method_name in ("shutdown_background_loop", "shutdown", "close"):
                method = getattr(owner, method_name, None)
                if callable(method):
                    try:
                        method()
                    except Exception:
                        pass

        try:
            from vllm.distributed.parallel_state import destroy_model_parallel

            destroy_model_parallel()
        except Exception:
            pass

        try:
            import torch

            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.destroy_process_group()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

        loop = self._loop
        self._loop = None
        if loop is not None and not loop.is_closed():
            # vLLM's output handlers wait on this loop; closing it under them
            # logs "Event loop is closed" at shutdown.
            pending = asyncio.all_tasks(loop)
            for task in pending:
                task.cancel()
            if pending:
                loop.run_until_complete(
                    asyncio.gather(*pending, return_exceptions=True)
                )
            loop.close()

        gc.collect()
