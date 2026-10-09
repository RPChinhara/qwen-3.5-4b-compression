"""vLLM-backed generation for the evaluation scripts."""

from __future__ import annotations

import gc
import inspect
import os
from pathlib import Path
from typing import Any, Sequence

try:
    from .cache_env import configure_hf_cache
except ImportError:
    from cache_env import configure_hf_cache

configure_hf_cache()

from tqdm.auto import tqdm
from transformers import AutoTokenizer, PreTrainedTokenizerBase


VLLM_ENV_DEFAULTS = {
    "MAX_CONCURRENCY": "50",
    "VLLM_GPU_MEMORY_UTILIZATION": "0.85",
    "VLLM_MAX_NUM_SEQS": "50",
    "VLLM_USE_FLASHINFER_SAMPLER": "0",
}


def configure_vllm_environment() -> dict[str, str]:
    """Set vLLM evaluation defaults before vLLM is imported."""
    for key, value in VLLM_ENV_DEFAULTS.items():
        os.environ.setdefault(key, value)
    return {key: os.environ[key] for key in VLLM_ENV_DEFAULTS}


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
    ) -> None:
        env = configure_vllm_environment()
        self.model_name = str(model_name)
        self.dtype = _dtype_for_vllm(dtype)
        self.device_map = device_map
        self.max_concurrency = _parse_int_env("MAX_CONCURRENCY")
        self.max_num_seqs = _parse_int_env("VLLM_MAX_NUM_SEQS")
        self.gpu_memory_utilization = _parse_float_env(
            "VLLM_GPU_MEMORY_UTILIZATION"
        )
        self._llm: Any | None = None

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
            from vllm import LLM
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

            self._llm = _call_with_supported_kwargs(
                LLM,
                model=self.model_name,
                tokenizer=self.model_name,
                dtype=self.dtype,
                trust_remote_code=True,
                gpu_memory_utilization=self.gpu_memory_utilization,
                max_num_seqs=self.max_num_seqs,
                tensor_parallel_size=1,
            )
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

    def _chat_texts(self, prompts: Sequence[str]) -> list[str]:
        return [
            self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for prompt in prompts
        ]

    def _sampling_params(
        self,
        *,
        max_new_tokens: int,
        temperature: float,
    ) -> Any:
        try:
            from vllm import SamplingParams
        except Exception as exc:
            raise RuntimeError(f"Failed to import vLLM SamplingParams: {exc}") from exc

        do_sample = temperature > 0
        kwargs: dict[str, Any] = {
            "max_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": 1.0,
            "skip_special_tokens": True,
        }
        if do_sample:
            kwargs["top_k"] = 50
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
        batch_size: int = 4,
        show_progress: bool = True,
        desc: str = "Generating",
    ) -> list[str]:
        if self._llm is None:
            raise RuntimeError("vLLM engine is not initialized")

        responses: list[str] = []
        sampling_params = self._sampling_params(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        dispatch_size = max(1, int(batch_size))
        pbar = tqdm(
            total=len(prompts),
            desc=desc,
            unit="ex",
            disable=not show_progress,
        )

        try:
            for start in range(0, len(prompts), dispatch_size):
                batch_prompts = prompts[start : start + dispatch_size]
                chat_texts = self._chat_texts(batch_prompts)
                print(f"[vLLM] Generating {len(batch_prompts)} prompts...")
                try:
                    outputs = self._generate_batch(chat_texts, sampling_params)
                except Exception as exc:
                    raise RuntimeError(
                        "vLLM generation failed for prompts "
                        f"{start}:{start + len(batch_prompts)}. "
                        f"Original error: {exc}"
                    ) from exc

                if len(outputs) != len(batch_prompts):
                    raise RuntimeError(
                        "vLLM returned an unexpected number of outputs: "
                        f"{len(outputs)} for {len(batch_prompts)} prompts"
                    )

                for output in outputs:
                    if not getattr(output, "outputs", None):
                        raise RuntimeError("vLLM returned a response with no candidates")
                    responses.append(output.outputs[0].text)

                pbar.update(len(batch_prompts))
                print("[vLLM] Generation complete.")
        finally:
            pbar.close()

        return responses

    def _generate_batch(
        self,
        chat_texts: Sequence[str],
        sampling_params: Any,
    ) -> Sequence[Any]:
        assert self._llm is not None
        try:
            return self._llm.generate(
                chat_texts,
                sampling_params,
                use_tqdm=False,
            )
        except TypeError:
            return self._llm.generate(chat_texts, sampling_params)

    def close(self) -> None:
        llm = self._llm
        self._llm = None
        if llm is None:
            return

        for owner in (llm, getattr(llm, "llm_engine", None)):
            if owner is None:
                continue
            for method_name in ("shutdown", "close"):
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

        gc.collect()
