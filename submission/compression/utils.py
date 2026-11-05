"""Configuration and logging helpers for the compression recipe."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import logging
import os
from pathlib import Path
import time
from typing import Any

import yaml

BUILTIN_DEFAULTS: dict[str, dict[str, Any]] = {
    "model": {
        "base_model": "Qwen/Qwen3.5-4B",
        "dtype": "bfloat16",
        "device_map": "auto",
        "trust_remote_code": True,
    },
    "compression": {
        "algorithm": "magnitude"
    },
    "pruning": {"method": "magnitude", "pattern": "unstructured"},
    "magnitude_pruning": {"sparsity": 0.5, "min_tensor_ndim": 2},
    "storage": {
        "root": "models",
        "cache_directory": "cache",
        "latest_directory": "latest",
        "archive_directory": "archive",
        "compressed_directory": "compressed",
        "restored_directory": "restored",
        "metadata_filename": "metadata.json",
        "config_filename": "config.yaml",
        "checkpoint_filename": "checkpoint.pt",
    },
    "calibration": {
        "dataset": "AI-MO/NuminaMath-1.5",
        "split": "train",
        "samples": 256,
        "max_length": 2048,
        "seed": 42,
    },
    "logging": {
        "level": "INFO",
        "format": "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    },
    "finetune": {
        "enabled": True,
        "epochs": 1,
        "batch_size": 8,
        "temperature": 1.0,
        "quant_group_size": 128,
        "quant_bits": 4,
        "learning_rate": 1e-5,
        "weight_decay": 0.0,
        "max_grad_norm": 1.0,
        "transcripts_file": "datasets/math_transcripts/train.jsonl",
        "adapters_dir": "models/temp/transfer_learning",
        "adapter_path": "",
        "max_length": 16000,
        "loss_positions": 2048,
        "gradient_accumulation": 4,
        "max_steps": 1500,
        "save_every_steps": 250,
        "kd_weight": 1.0,
        "checkpoint_layers": -1,
    },
    "gptq": {
        "enabled": False,
        "bits": 4,
        "group_size": 128,
        "backend": "torch"
    },
    "vocab_embedding": {
        "enabled": False,
        "keep_file": "submission/configs/math_vocab.json",
    },
    "qat": {
        "enabled": False,
        "bits": 2,
        "group_size": 128,
        "scale_factor": 0.85,
        "learning_rate": 5e-5,
        "max_steps": 1600,
        "save_every_steps": 100,
        "max_length": 8000,
        "loss_positions": 512,
        "output_dir": "models/temp/qat",
    },
    "logit_sharpen": {
        "factor": 1.0,
    },
    "code_rounding": {
        "enabled": False,
        "suffix": "mlp.gate_proj.qweight",
    },
    # Defaults in QuantInitSettings.
    "quant_init": {},
}


@dataclass(frozen=True)
class ModelSettings:
    """Hugging Face loading settings."""

    base_model: str
    dtype: str
    device_map: str
    trust_remote_code: bool


@dataclass(frozen=True)
class MagnitudeSettings:
    """Magnitude-pruning settings loaded from YAML."""

    sparsity: float
    min_tensor_ndim: int

@dataclass(frozen=True)
class PruningSettings:
    """Pruning method settings loaded from YAML."""

    method: str
    pattern: str

@dataclass(frozen=True)
class CompressionAlgorithm:
    """Compression Algorithm settings from YAML file."""

    algorithm: str

@dataclass(frozen=True)
class StorageSettings:
    """Persistent experiment-artifact settings."""

    root: Path
    cache_directory: str
    latest_directory: str
    archive_directory: str
    compressed_directory: str
    restored_directory: str
    metadata_filename: str
    config_filename: str
    checkpoint_filename: str


@dataclass(frozen=True)
class CalibrationSettings:
    """Dataset and sampling settings for activation calibration."""

    dataset: str
    split: str
    samples: int
    max_length: int
    seed: int
    # Instruction of the eval prompt; set it to calibrate GPTQ on chat text.
    chat_instruction: str | None = None
    # Calibrate on these generated transcripts instead of dataset solutions.
    transcripts_file: str = ""


@dataclass(frozen=True)
class LoggingSettings:
    """Application logging settings."""

    level: str
    format: str

@dataclass(frozen=True)
class FineTuningSettings:
    enabled: bool
    epochs: int
    batch_size: int
    temperature: float
    quant_group_size: int
    quant_bits: int
    learning_rate: float
    weight_decay: float
    max_grad_norm: float
    transcripts_file: str
    adapters_dir: str
    # Checkpoint chosen by evaluation/select_adapter.py; empty until then.
    adapter_path: str
    max_length: int
    loss_positions: int
    gradient_accumulation: int
    max_steps: int
    save_every_steps: int
    kd_weight: float
    checkpoint_layers: int

@dataclass(frozen=True)
class GPTQSettings:
    enabled: bool
    bits: int
    group_size: int
    backend: str
    # JSON list of layers quantized at high_bits instead of bits.
    high_bits: int = 4
    high_bits_file: str = ""
    # Off keeps groups contiguous, which QAT's scales need.
    act_group_aware: bool = True

@dataclass(frozen=True)
class VocabEmbeddingSettings:
    enabled: bool
    keep_file: str
    # 8 keeps per-row INT8; 4 stores codes with a scale per (row, group).
    bits: int = 8
    group_size: int = 128

@dataclass(frozen=True)
class QATSettings:
    enabled: bool
    bits: int
    group_size: int
    scale_factor: float
    learning_rate: float
    max_steps: int
    save_every_steps: int
    max_length: int
    loss_positions: int
    output_dir: str
    # Start from evaluation/export_gptq_init.py output, not from rounding.
    init_file: str = ""
    # Above 0, scales train at this rate; at 0 they stay frozen.
    scale_learning_rate: float = 0.0
    # (first step, bits) stages for the layers at qat.bits, which step down to
    # it; the last stage must use qat.bits. Empty trains at qat.bits throughout.
    bit_schedule: tuple[tuple[int, int], ...] = ()
    # Above 0, the learning rates warm up linearly over this many steps, then
    # follow a cosine to 0 at max_steps. At 0 they stay constant.
    warmup_steps: int = 0
    # "auto" stores each layer's codes as packed or as planes, whichever is smaller.
    code_layout: str = "packed"

@dataclass(frozen=True)
class QuantInitSettings:
    """How QAT builds qat.init_file when it is missing (compression/quant_init.py)."""

    enabled: bool = False
    rotate: bool = False
    input_only: bool = False
    ecq: bool = False
    # Code range only; ECQ codes are stored as planes, whose overflow bytes hold large codes.
    ecq_bits: int = 8
    # ECQ codes and steps, by an entropy estimate a few percent under the stored size.
    target_mb: float = 795.0
    fisher_samples: int = 64
    fisher_length: int = 2048
    prune_neurons: int = 0
    scale_factor: float = 1.0
    act_order: bool = False
    sequential: bool = False

@dataclass(frozen=True)
class LogitSharpenSettings:
    factor: float

@dataclass(frozen=True)
class CodeRoundingSettings:
    enabled: bool
    suffix: str

@dataclass(frozen=True)
class ProjectSettings:
    """All configuration needed by the present compression recipe."""

    config_path: Path
    project_root: Path
    model: ModelSettings
    compression: CompressionAlgorithm
    pruning: PruningSettings
    magnitude: MagnitudeSettings
    storage: StorageSettings
    calibration: CalibrationSettings
    logging: LoggingSettings
    finetune: FineTuningSettings
    gptq: GPTQSettings
    vocab_embedding: VocabEmbeddingSettings
    qat: QATSettings
    logit_sharpen: LogitSharpenSettings
    code_rounding: CodeRoundingSettings
    quant_init: QuantInitSettings = QuantInitSettings()

    @property
    def latest_path(self) -> Path:
        """Return the persistent directory for the current experiment."""
        return self.storage.root / self.storage.latest_directory

    @property
    def archive_path(self) -> Path:
        """Return the directory containing archived experiments."""
        return self.storage.root / self.storage.archive_directory

    @property
    def cache_path(self) -> Path:
        """Return the persistent directory for calibration statistics."""
        return self.storage.root / self.storage.cache_directory


def default_config_path() -> Path:
    """Locate the configuration shipped with the submission package."""
    return Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def load_settings(config_path: str | Path | None = None) -> ProjectSettings:
    """Return the cached, centrally resolved recipe configuration.

    YAML values override :data:`BUILTIN_DEFAULTS`; per-run API arguments are
    resolved by :class:`~submission.compression.recipe.CompressionRecipe`.
    """
    path = Path(config_path) if config_path is not None else default_config_path()
    return _load_settings(path.resolve())


@lru_cache(maxsize=None)
def _load_settings(path: Path) -> ProjectSettings:
    """Read one YAML file once per process and construct immutable settings."""
    with path.open("r", encoding="utf-8") as config_file:
        file_values = yaml.safe_load(config_file)
    if file_values is None:
        file_values = {}
    if not isinstance(file_values, dict):
        raise ValueError(f"Configuration at {path} must be a mapping")

    raw = _merge_config(BUILTIN_DEFAULTS, file_values)

    project_root = path.parents[2]
    model_raw = _mapping(raw, "model")
    compression_raw = _mapping(raw, "compression")
    pruning_raw = _mapping(raw, "pruning")
    magnitude_raw = _mapping(raw, "magnitude_pruning")
    storage_raw = _mapping(raw, "storage")
    calibration_raw = _mapping(raw, "calibration")
    logging_raw = _mapping(raw, "logging")
    finetune_raw = _mapping(raw, "finetune")
    gptq_raw = _mapping(raw, "gptq")
    vocab_embedding_raw = _mapping(raw, "vocab_embedding")
    qat_raw = _mapping(raw, "qat")
    logit_sharpen_raw = _mapping(raw, "logit_sharpen")
    code_rounding_raw = _mapping(raw, "code_rounding")
    quant_init_raw = _mapping(raw, "quant_init")
    unknown = set(quant_init_raw) - set(QuantInitSettings.__dataclass_fields__)
    if unknown:
        raise ValueError(f"Unknown quant_init settings: {sorted(unknown)}")

    if _boolean(code_rounding_raw, "enabled") and _integer(gptq_raw, "bits") != 8:
        raise ValueError("code_rounding requires gptq.bits to be 8")

    storage_root = project_root / _string(storage_raw, "root")

    return ProjectSettings(
        config_path=path,
        project_root=project_root,
        model=ModelSettings(
            base_model=_string(model_raw, "base_model"),
            dtype=_string(model_raw, "dtype"),
            device_map=_string(model_raw, "device_map"),
            trust_remote_code=_boolean(model_raw, "trust_remote_code"),
        ),
        compression=CompressionAlgorithm(
            algorithm=_string(compression_raw, "algorithm")
        ),
        pruning=PruningSettings(
            method=_string(pruning_raw, "method"),
            pattern=_string(pruning_raw, "pattern"),
        ),
        magnitude=MagnitudeSettings(
            sparsity=_number(magnitude_raw, "sparsity"),
            min_tensor_ndim=_integer(magnitude_raw, "min_tensor_ndim"),
        ),
        storage=StorageSettings(
            root=storage_root,
            cache_directory=_string(storage_raw, "cache_directory"),
            latest_directory=_string(storage_raw, "latest_directory"),
            archive_directory=_string(storage_raw, "archive_directory"),
            compressed_directory=_string(storage_raw, "compressed_directory"),
            restored_directory=_string(storage_raw, "restored_directory"),
            metadata_filename=_string(storage_raw, "metadata_filename"),
            config_filename=_string(storage_raw, "config_filename"),
            checkpoint_filename=_string(storage_raw, "checkpoint_filename"),
        ),
        calibration=CalibrationSettings(
            dataset=_string(calibration_raw, "dataset"),
            split=_string(calibration_raw, "split"),
            samples=_integer(calibration_raw, "samples"),
            max_length=_integer(calibration_raw, "max_length"),
            seed=_integer(calibration_raw, "seed"),
            chat_instruction=calibration_raw.get("chat_instruction"),
            transcripts_file=str(calibration_raw.get("transcripts_file") or ""),
        ),
        logging=LoggingSettings(
            level=_string(logging_raw, "level"),
            format=_string(logging_raw, "format"),
        ),
        finetune=FineTuningSettings(
            enabled=_boolean(finetune_raw, "enabled"),
            epochs=_integer(finetune_raw, "epochs"),
            batch_size=_integer(finetune_raw, "batch_size"),
            temperature=_number(finetune_raw, "temperature"),
            quant_group_size=_integer(finetune_raw, "quant_group_size"),
            quant_bits=_integer(finetune_raw, "quant_bits"),
            learning_rate=_number(finetune_raw, "learning_rate"),
            weight_decay=_number(finetune_raw, "weight_decay"),
            max_grad_norm=_number(finetune_raw, "max_grad_norm"),
            transcripts_file=_string(finetune_raw, "transcripts_file"),
            adapters_dir=_string(finetune_raw, "adapters_dir"),
            adapter_path=str(finetune_raw.get("adapter_path") or ""),
            max_length=_integer(finetune_raw, "max_length"),
            loss_positions=_integer(finetune_raw, "loss_positions"),
            gradient_accumulation=_integer(finetune_raw, "gradient_accumulation"),
            max_steps=_integer(finetune_raw, "max_steps"),
            save_every_steps=_integer(finetune_raw, "save_every_steps"),
            kd_weight=_number(finetune_raw, "kd_weight"),
            checkpoint_layers=_integer(finetune_raw, "checkpoint_layers"),
        ),
        gptq=GPTQSettings(
            enabled=_boolean(gptq_raw, "enabled"),
            bits=_integer(gptq_raw, "bits"),
            group_size=_integer(gptq_raw, "group_size"),
            backend=_string(gptq_raw, "backend"),
            high_bits=int(gptq_raw.get("high_bits", 4)),
            high_bits_file=str(gptq_raw.get("high_bits_file") or ""),
            act_group_aware=bool(gptq_raw.get("act_group_aware", True)),
        ),
        vocab_embedding=VocabEmbeddingSettings(
            enabled=_boolean(vocab_embedding_raw, "enabled"),
            keep_file=_string(vocab_embedding_raw, "keep_file"),
            bits=int(vocab_embedding_raw.get("bits", 8)),
            group_size=int(vocab_embedding_raw.get("group_size", 128)),
        ),
        qat=QATSettings(
            enabled=_boolean(qat_raw, "enabled"),
            bits=_integer(qat_raw, "bits"),
            group_size=_integer(qat_raw, "group_size"),
            scale_factor=_number(qat_raw, "scale_factor"),
            learning_rate=_number(qat_raw, "learning_rate"),
            max_steps=_integer(qat_raw, "max_steps"),
            save_every_steps=_integer(qat_raw, "save_every_steps"),
            max_length=_integer(qat_raw, "max_length"),
            loss_positions=_integer(qat_raw, "loss_positions"),
            output_dir=_string(qat_raw, "output_dir"),
            init_file=str(qat_raw.get("init_file") or ""),
            scale_learning_rate=float(qat_raw.get("scale_learning_rate") or 0.0),
            bit_schedule=tuple(
                (int(start), int(bits))
                for start, bits in qat_raw.get("bit_schedule") or ()
            ),
            warmup_steps=int(qat_raw.get("warmup_steps") or 0),
            code_layout=str(qat_raw.get("code_layout") or "packed"),
        ),
        logit_sharpen=LogitSharpenSettings(
            factor=_number(logit_sharpen_raw, "factor"),
        ),
        code_rounding=CodeRoundingSettings(
            enabled=_boolean(code_rounding_raw, "enabled"),
            suffix=_string(code_rounding_raw, "suffix"),
        ),
        quant_init=QuantInitSettings(
            **{
                key: type(getattr(QuantInitSettings, key))(value)
                for key, value in quant_init_raw.items()
            }
        ),
    )


def _merge_config(
    defaults: dict[str, dict[str, Any]],
    overrides: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Merge YAML sections over the centralized built-in defaults."""
    merged = {section: values.copy() for section, values in defaults.items()}
    for section, values in overrides.items():
        if section not in merged:
            raise ValueError(f"Unsupported configuration section: '{section}'")
        if not isinstance(values, dict):
            raise ValueError(f"Configuration key '{section}' must be a mapping")
        merged[section].update(values)
    return merged


def configure_logging(settings: LoggingSettings) -> None:
    """Configure the submission logger with colour when ``colorlog`` exists."""
    level = getattr(logging, settings.level.upper(), None)
    if not isinstance(level, int):
        raise ValueError(f"Unsupported log level: {settings.level}")
    project_logger = logging.getLogger("submission")
    project_logger.setLevel(level)
    project_logger.propagate = False
    if project_logger.handlers:
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(settings.format))
    project_logger.addHandler(handler)


def get_logger(module_name: str) -> logging.Logger:
    """Return a child of the one configured submission logger."""
    return logging.getLogger(f"submission.{module_name}")


@dataclass(frozen=True)
class ResourceUsage:
    """A point-in-time CPU and CUDA memory reading."""

    cpu_rss_bytes: int | None
    gpu_allocated_bytes: int | None
    gpu_reserved_bytes: int | None


def current_resource_usage() -> ResourceUsage:
    """Read current process memory without adding a monitoring dependency."""
    cpu_rss_bytes = _current_rss_bytes()
    try:
        import torch

        if torch.cuda.is_available():
            return ResourceUsage(
                cpu_rss_bytes=cpu_rss_bytes,
                gpu_allocated_bytes=torch.cuda.memory_allocated(),
                gpu_reserved_bytes=torch.cuda.memory_reserved(),
            )
    except ImportError:
        pass
    return ResourceUsage(cpu_rss_bytes, None, None)


def log_resource_usage(logger: logging.Logger, stage: str) -> None:
    """Log CPU RAM and CUDA VRAM for a pipeline boundary."""
    usage = current_resource_usage()
    logger.info(
        "Memory %s: cpu_rss=%s gpu_allocated=%s gpu_reserved=%s",
        stage,
        _format_bytes(usage.cpu_rss_bytes),
        _format_bytes(usage.gpu_allocated_bytes),
        _format_bytes(usage.gpu_reserved_bytes),
    )


class PhaseTimer:
    """Log duration and memory before/after one named pipeline phase."""

    def __init__(self, logger: logging.Logger, name: str) -> None:
        self.logger = logger
        self.name = name
        self.elapsed_seconds = 0.0
        self._started_at = 0.0

    def __enter__(self) -> "PhaseTimer":
        self.logger.info("Starting %s", self.name)
        log_resource_usage(self.logger, f"before {self.name}")
        self._started_at = time.perf_counter()
        return self

    def __exit__(self, exception_type: object, exception: object, _traceback: object) -> None:
        self.elapsed_seconds = time.perf_counter() - self._started_at
        log_resource_usage(self.logger, f"after {self.name}")
        if exception_type is None:
            self.logger.info("Finished %s in %.2fs", self.name, self.elapsed_seconds)
        else:
            self.logger.error("Failed %s after %.2fs: %s", self.name, self.elapsed_seconds, exception)


def _current_rss_bytes() -> int | None:
    statm_path = Path("/proc/self/statm")
    try:
        resident_pages = int(statm_path.read_text(encoding="utf-8").split()[1])
        return resident_pages * os.sysconf("SC_PAGE_SIZE")
    except (FileNotFoundError, IndexError, OSError, ValueError):
        return None


def _format_bytes(value: int | None) -> str:
    if value is None:
        return "unavailable"
    return f"{value / (1024 * 1024):.1f} MiB"


def _mapping(raw: dict[str, Any], key: str) -> dict[str, Any]:
    value = raw.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"Configuration key '{key}' must be a mapping")
    return value


def _string(raw: dict[str, Any], key: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"Configuration key '{key}' must be a non-empty string")
    return value


def _boolean(raw: dict[str, Any], key: str) -> bool:
    value = raw.get(key)
    if not isinstance(value, bool):
        raise ValueError(f"Configuration key '{key}' must be a boolean")
    return value


def _integer(raw: dict[str, Any], key: str) -> int:
    value = raw.get(key)
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"Configuration key '{key}' must be an integer")
    return value


def _number(raw: dict[str, Any], key: str) -> float:
    value = raw.get(key)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"Configuration key '{key}' must be numeric")
    return float(value)
