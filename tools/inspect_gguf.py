"""Inspect GGUF v2/v3 metadata, tensor inventory, and quantization breakdown."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
import struct
from typing import BinaryIO

GGUF_MAGIC = b"GGUF"

GGUF_VALUE_SCALARS: dict[int, str] = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}

GGML_TYPES: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
    40: ("NVFP4", 64, 36),
    41: ("Q1_0", 128, 18),
    42: ("Q2_0", 64, 18),
    43: ("F8_E4M3", 1, 1),
}


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dims: tuple[int, ...]
    type_id: int
    type_name: str
    offset: int
    nbytes: int


@dataclass(frozen=True)
class GgufSummary:
    version: int
    tensor_count: int
    metadata: dict[str, object]
    tensors: tuple[TensorInfo, ...]
    data_offset: int
    file_size: int


def _read_exact(stream: BinaryIO, size: int) -> bytes:
    data = stream.read(size)
    if len(data) != size:
        raise EOFError(f"expected {size} bytes, got {len(data)}")
    return data


def _read_string(stream: BinaryIO) -> str:
    (length,) = struct.unpack("<Q", _read_exact(stream, 8))
    return _read_exact(stream, length).decode("utf-8", errors="replace")


def _read_value(stream: BinaryIO, value_type: int) -> object:
    if value_type in GGUF_VALUE_SCALARS:
        fmt = GGUF_VALUE_SCALARS[value_type]
        return struct.unpack(fmt, _read_exact(stream, struct.calcsize(fmt)))[0]
    if value_type == 8:
        return _read_string(stream)
    if value_type == 9:
        elem_type, count = struct.unpack("<IQ", _read_exact(stream, 12))
        if count > 64:
            if elem_type in GGUF_VALUE_SCALARS:
                item_size = struct.calcsize(GGUF_VALUE_SCALARS[elem_type])
                stream.seek(count * item_size, 1)
                return f"<array[{count}] of type {elem_type}>"
            if elem_type == 8:
                for _ in range(count):
                    (length,) = struct.unpack("<Q", _read_exact(stream, 8))
                    stream.seek(length, 1)
                return f"<array[{count}] of strings>"
        return [_read_value(stream, elem_type) for _ in range(count)]
    raise ValueError(f"unsupported GGUF value type {value_type}")


def _tensor_nbytes(dims: tuple[int, ...], type_id: int) -> tuple[str, int]:
    if type_id not in GGML_TYPES:
        return (f"TYPE_{type_id}", 0)
    type_name, block_size, block_bytes = GGML_TYPES[type_id]
    assert dims[0] % block_size == 0, f"row width {dims[0]} not divisible by {block_size} for {type_name}"
    total_elements = 1
    for dim in dims:
        total_elements *= dim
    return (type_name, (total_elements // block_size) * block_bytes)


def parse_gguf(path: Path) -> GgufSummary:
    """Parse GGUF header metadata and tensor table from disk."""
    file_size = path.stat().st_size
    with path.open("rb") as stream:
        magic = _read_exact(stream, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"{path} is not a GGUF file (magic={magic!r})")
        version, tensor_count, kv_count = struct.unpack("<IQQ", _read_exact(stream, 20))
        assert version in (2, 3), f"unsupported GGUF version {version}"

        metadata: dict[str, object] = {}
        for _ in range(kv_count):
            key = _read_string(stream)
            (value_type,) = struct.unpack("<I", _read_exact(stream, 4))
            metadata[key] = _read_value(stream, value_type)

        tensors: list[TensorInfo] = []
        for _ in range(tensor_count):
            name = _read_string(stream)
            (ndims,) = struct.unpack("<I", _read_exact(stream, 4))
            dims = struct.unpack(f"<{ndims}Q", _read_exact(stream, 8 * ndims))
            type_id, offset = struct.unpack("<IQ", _read_exact(stream, 12))
            type_name, nbytes = _tensor_nbytes(dims, type_id)
            tensors.append(TensorInfo(name, dims, type_id, type_name, offset, nbytes))

        alignment_raw = metadata.get("general.alignment", 32)
        assert isinstance(alignment_raw, int)
        pos = stream.tell()
        data_offset = ((pos + alignment_raw - 1) // alignment_raw) * alignment_raw

    return GgufSummary(version, tensor_count, metadata, tuple(tensors), data_offset, file_size)


def _normalize_tensor_pattern(name: str) -> str:
    parts = name.split(".")
    if len(parts) >= 2 and parts[0] == "blk" and parts[1].isdigit():
        return "blk.<L>." + ".".join(parts[2:])
    return name


def print_summary(path: Path, show_all_tensors: bool) -> None:
    """Print GGUF metadata, quant type breakdown, and unique tensor patterns."""
    summary = parse_gguf(path)
    print(f"File: {path.name} ({summary.file_size / (1024**3):.3f} GiB)")
    print(f"GGUF v{summary.version}, tensors={summary.tensor_count}, data_offset={summary.data_offset}")

    print("\n--- Metadata ---")
    for key, value in sorted(summary.metadata.items()):
        if key.startswith("tokenizer.ggml.tokens") or key.startswith("tokenizer.ggml.merges"):
            print(f"  {key}: {value}")
        elif isinstance(value, str) and len(value) > 120:
            print(f"  {key}: <str len={len(value)}>")
        else:
            print(f"  {key}: {value}")

    bytes_by_type: dict[str, int] = defaultdict(int)
    count_by_type: Counter[str] = Counter()
    patterns: dict[str, list[tuple[tuple[int, ...], str, int]]] = defaultdict(list)
    for tensor in summary.tensors:
        bytes_by_type[tensor.type_name] += tensor.nbytes
        count_by_type[tensor.type_name] += 1
        patterns[_normalize_tensor_pattern(tensor.name)].append((tensor.dims, tensor.type_name, tensor.nbytes))

    print("\n--- Quantization Breakdown ---")
    for type_name, total_bytes in sorted(bytes_by_type.items(), key=lambda kv: -kv[1]):
        print(f"  {type_name:10s}: {count_by_type[type_name]:4d} tensors | {total_bytes / (1024**2):9.2f} MiB")

    print("\n--- Tensor Patterns ---")
    for pattern, entries in sorted(patterns.items()):
        shapes = sorted({e[0] for e in entries})
        types = Counter(e[1] for e in entries)
        total_mib = sum(e[2] for e in entries) / (1024**2)
        type_str = ", ".join(f"{k}x{v}" for k, v in sorted(types.items()))
        print(f"  {pattern:38s} | n={len(entries):2d} | {total_mib:8.2f} MiB | {type_str:24s} | dims={shapes}")

    if show_all_tensors:
        print("\n--- All Tensors ---")
        for tensor in summary.tensors:
            print(
                f"  {tensor.name:42s} {tensor.type_name:8s} dims={list(tensor.dims)} "
                f"off={tensor.offset} bytes={tensor.nbytes}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect a GGUF checkpoint.")
    parser.add_argument("path", type=Path)
    parser.add_argument("--all", action="store_true", dest="show_all")
    args = parser.parse_args()
    print_summary(args.path, args.show_all)


if __name__ == "__main__":
    main()
