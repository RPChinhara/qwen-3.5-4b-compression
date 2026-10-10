"""Evaluator entry points with a lossless CS6013 CZIP wrapper.

The existing CompressionRecipe remains responsible for all pruning/quantization
and HF restoration. CZIP wraps the serialized recipe checkpoint bytes without
changing their contents.
"""
from __future__ import annotations

import json
import os
import shutil
import struct
import tempfile
import zlib
from pathlib import Path
from typing import Any

_REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
import sys
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

from submission.compression.recipe import CompressionRecipe

CZIP_MAGIC = b"CS6013CZ"
CZIP_VERSION = 1
# Layout expected by measure_checkpoint_size.py:
# magic[8], version[u32], compressed payload, JSON header, header_offset[u64],
# header_length[u64], trailing magic[8].


def _write_czip(source_file: Path, czip_file: Path) -> None:
    """Wrap a checkpoint file in a single lossless DEFLATE CZIP block."""
    raw_size = source_file.stat().st_size
    czip_file.parent.mkdir(parents=True, exist_ok=True)
    temp_file = czip_file.with_suffix(czip_file.suffix + ".tmp")

    compressor = zlib.compressobj(level=9, wbits=zlib.MAX_WBITS)
    compressed_size = 0
    payload_offset = 12  # 8-byte magic + 4-byte version
    with source_file.open("rb") as src, temp_file.open("wb") as dst:
        dst.write(CZIP_MAGIC)
        dst.write(struct.pack("<I", CZIP_VERSION))
        block_offset = payload_offset
        while True:
            chunk = src.read(8 * 1024 * 1024)
            if not chunk:
                break
            data = compressor.compress(chunk)
            if data:
                dst.write(data)
                compressed_size += len(data)
        tail = compressor.flush()
        dst.write(tail)
        compressed_size += len(tail)

        header_offset = dst.tell()
        header: dict[str, Any] = {
            "format": "CS6013CZ",
            "version": CZIP_VERSION,
            "codec": "deflate",
            "original_filename": "compressed_checkpoint.pt",
            "original_size": raw_size,
            "tensors": [
                {
                    "name": "model_checkpoint_payload",
                    "dtype": "uint8",
                    "shape": [raw_size],
                    "blocks": [
                        {
                            "offset": block_offset,
                            "size": compressed_size,
                            "uncompressed_size": raw_size,
                            "codec": "deflate",
                        }
                    ],
                }
            ],
        }
        header_bytes = json.dumps(
            header, separators=(",", ":"), sort_keys=True
        ).encode("utf-8")
        dst.write(header_bytes)
        dst.write(struct.pack("<QQ", header_offset, len(header_bytes)))
        dst.write(CZIP_MAGIC)
        dst.flush()
        os.fsync(dst.fileno())

    # Verify the complete compressed stream before committing the file.
    _verify_czip(temp_file, expected_size=raw_size)
    temp_file.replace(czip_file)


def _read_czip_header(czip_file: Path) -> dict[str, Any]:
    with czip_file.open("rb") as fh:
        if fh.read(8) != CZIP_MAGIC:
            raise ValueError(f"Not a CS6013 CZIP file: {czip_file}")
        version_bytes = fh.read(4)
        if len(version_bytes) != 4:
            raise ValueError("Truncated CZIP version")
        version = struct.unpack("<I", version_bytes)[0]
        if version != CZIP_VERSION:
            raise ValueError(f"Unsupported CZIP version: {version}")
        fh.seek(0, os.SEEK_END)
        total_size = fh.tell()
        if total_size < 36:
            raise ValueError("CZIP file is too short")
        fh.seek(-24, os.SEEK_END)
        footer = fh.read(24)
        if len(footer) != 24:
            raise ValueError("Truncated CZIP footer")
        header_offset, header_len = struct.unpack("<QQ", footer[:16])
        if footer[16:] != CZIP_MAGIC:
            raise ValueError("Invalid CZIP footer magic")
        if header_offset < 12 or header_len < 2 or header_offset + header_len != total_size - 24:
            raise ValueError("Invalid CZIP header offsets")
        fh.seek(header_offset)
        header_bytes = fh.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError("Truncated CZIP header")
        header = json.loads(header_bytes.decode("utf-8"))
        if not isinstance(header, dict):
            raise ValueError("CZIP header must be a JSON object")
        return header


def _decompress_czip(czip_file: Path, output_file: Path) -> None:
    """Decode the single DEFLATE block into the original checkpoint bytes."""
    header = _read_czip_header(czip_file)
    entries = header.get("tensors")
    if not isinstance(entries, list) or len(entries) != 1:
        raise ValueError("Expected exactly one checkpoint-payload block")
    blocks = entries[0].get("blocks")
    if not isinstance(blocks, list) or len(blocks) != 1:
        raise ValueError("Invalid CZIP block metadata")
    block = blocks[0]
    offset, size = int(block["offset"]), int(block["size"])
    expected_size = int(block["uncompressed_size"])
    if offset < 12 or size < 0 or expected_size < 0:
        raise ValueError("Invalid CZIP block bounds")

    output_file.parent.mkdir(parents=True, exist_ok=True)
    decompressor = zlib.decompressobj()
    written = 0
    with czip_file.open("rb") as src, output_file.open("wb") as dst:
        src.seek(offset)
        remaining = size
        while remaining:
            chunk = src.read(min(8 * 1024 * 1024, remaining))
            if not chunk:
                raise ValueError("Truncated CZIP compressed payload")
            remaining -= len(chunk)
            data = decompressor.decompress(chunk)
            if data:
                dst.write(data)
                written += len(data)
        tail = decompressor.flush()
        if tail:
            dst.write(tail)
            written += len(tail)
        if not decompressor.eof or decompressor.unused_data:
            raise ValueError("Invalid DEFLATE stream in CZIP payload")
        dst.flush()
        os.fsync(dst.fileno())
    if written != expected_size or output_file.stat().st_size != expected_size:
        output_file.unlink(missing_ok=True)
        raise ValueError(
            f"CZIP round-trip size mismatch: expected {expected_size}, got {written}"
        )


def _verify_czip(czip_file: Path, expected_size: int) -> None:
    header = _read_czip_header(czip_file)
    entries = header.get("tensors", [])
    if len(entries) != 1:
        raise ValueError("Invalid CZIP tensor table")
    block = entries[0]["blocks"][0]
    decompressor = zlib.decompressobj()
    actual = 0
    with czip_file.open("rb") as fh:
        fh.seek(int(block["offset"]))
        remaining = int(block["size"])
        while remaining:
            chunk = fh.read(min(8 * 1024 * 1024, remaining))
            if not chunk:
                raise ValueError("Truncated CZIP payload during verification")
            remaining -= len(chunk)
            actual += len(decompressor.decompress(chunk))
        actual += len(decompressor.flush())
    if not decompressor.eof or actual != expected_size:
        raise ValueError(
            f"CZIP verification failed: expected {expected_size} bytes, decoded {actual}"
        )


def convert_from_hf_checkpoint(
    model_name: str,
    output_path: str | Path,
    sparsity: float | None = None,
) -> None:
    """Compress as usual, then losslessly wrap the checkpoint in model.czip."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise FileExistsError(
            f"Output directory must be absent or empty: {destination}"
        )
    destination.mkdir(parents=True, exist_ok=True)

    # Keep the recipe's checkpoint serialization untouched; only wrap its bytes.
    fd, temporary_name = tempfile.mkstemp(
        prefix="cs6013_checkpoint_", suffix=".pt", dir=str(destination.parent)
    )
    os.close(fd)
    temporary_checkpoint = Path(temporary_name)
    try:
        recipe = CompressionRecipe.from_default_config()
        recipe.compress(
            model_name=model_name,
            checkpoint_path=model_name,
            output_path=temporary_checkpoint,
            sparsity=sparsity,
        )
        czip_path = destination / "model.czip"
        _write_czip(temporary_checkpoint, czip_path)
    except Exception:
        shutil.rmtree(destination, ignore_errors=True)
        raise
    finally:
        temporary_checkpoint.unlink(missing_ok=True)


def convert_to_hf_checkpoint(
    model_name: str,
    checkpoint_path: str | Path,
    output_path: str | Path,
) -> None:
    """Decode model.czip to a temporary .pt and use the existing restore path."""
    source = Path(checkpoint_path)
    if source.is_dir():
        czip_path = source / "model.czip"
    elif source.suffix.lower() == ".czip":
        czip_path = source
    else:
        # Backward compatibility: allow the original unwrapped checkpoint.
        recipe = CompressionRecipe.from_default_config()
        recipe.restore(
            model_name=model_name,
            checkpoint_path=source,
            output_path=output_path,
        )
        return

    if not czip_path.is_file():
        raise FileNotFoundError(f"CZIP checkpoint not found: {czip_path}")

    with tempfile.TemporaryDirectory(prefix="cs6013_decode_") as temp_dir:
        decoded_checkpoint = Path(temp_dir) / "compressed_checkpoint.pt"
        _decompress_czip(czip_path, decoded_checkpoint)
        recipe = CompressionRecipe.from_default_config()
        recipe.restore(
            model_name=model_name,
            checkpoint_path=decoded_checkpoint,
            output_path=output_path,
        )
