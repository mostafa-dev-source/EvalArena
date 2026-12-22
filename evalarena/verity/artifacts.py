"""Data-only inspection. No unpickling, archive extraction, remote includes or model imports."""

import hashlib
import json
import math
import struct
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

MAX_FILE = 16 * 1024 * 1024
INVALID = "File does not match a supported, bounded model format."


class Linear(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    weights: list[list[float]] = Field(min_length=3, max_length=3)
    bias: list[float] = Field(min_length=3, max_length=3)


def unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError(INVALID)
    return result


def tensor_header(data: bytes) -> dict:
    length = int.from_bytes(data[:8], "little")
    if not 2 <= length <= min(len(data) - 8, 1024**2) or data[8:9] != b"{":
        raise ValueError(INVALID)
    tensors = json.loads(data[8 : 8 + length], object_pairs_hook=unique)
    meta = tensors.pop("__metadata__", {})
    if not isinstance(meta, dict) or not all(isinstance(v, str) for v in meta.values()):
        raise ValueError(INVALID)
    if not 1 <= len(tensors) <= 8192:
        raise ValueError(INVALID)
    sizes = {
        "F64": 8,
        "I64": 8,
        "U64": 8,
        "F32": 4,
        "I32": 4,
        "U32": 4,
        "F16": 2,
        "BF16": 2,
        "I16": 2,
        "U16": 2,
        "BOOL": 1,
        "I8": 1,
        "U8": 1,
        "F8_E4M3": 1,
        "F8_E5M2": 1,
    }
    spans, parameters = [], 0
    for key, tensor in tensors.items():
        if not key or set(tensor) != {"data_offsets", "shape", "dtype"}:
            raise ValueError(INVALID)
        start, end = tensor["data_offsets"]
        shape = tensor["shape"]
        if (
            not isinstance(shape, list)
            or len(shape) > 12
            or any(type(n) is not int or not 0 <= n <= MAX_FILE for n in shape)
        ):
            raise ValueError(INVALID)
        count = math.prod(shape)
        if (
            type(start) is not int
            or type(end) is not int
            or end - start != sizes[tensor["dtype"]] * count
        ):
            raise ValueError(INVALID)
        spans.append((start, end))
        parameters += count
    offset = 0
    for start, end in sorted(spans):
        if start != offset:
            raise ValueError(INVALID)
        offset = end
    if not offset or offset != len(data) - 8 - length:
        raise ValueError(INVALID)
    lora = any("lora_" in key.lower() for key in tensors)
    return {
        "format": "LoRA SafeTensors" if lora else "SafeTensors",
        "parameters": parameters,
        "tensors": len(tensors),
        "inspection": "Tensor sizes, shapes and offsets validated",
    }


def onnx_envelope(data):
    # Walk the outer ModelProto only. Never invoke graph operators or resolve external data.
    pos = 0

    def varint():
        nonlocal pos
        value = 0
        for i in range(10):
            byte = data[pos]
            pos += 1
            value |= (byte & 127) << (7 * i)
            if byte < 128:
                return value
        raise ValueError(INVALID)

    version, graph, fields = None, False, 0
    while pos < len(data):
        number, wire = divmod(varint(), 8)
        fields += 1
        if fields > 4096 or number < 1:
            raise ValueError(INVALID)
        if wire == 0:
            value = varint()
            if number == 1:
                version = value
        elif wire == 2:
            size = varint()
            graph |= number == 7 and size > 0
            pos += size
        else:
            pos += {1: 8, 5: 4}[wire]
    if pos != len(data) or not graph or not version or version > 100:
        raise ValueError(INVALID)
    return {
        "format": "ONNX",
        "ir_version": version,
        "inspection": "ModelProto envelope only, graph unverified",
    }


def inspect_file(name: str, data: bytes) -> tuple[dict, dict | None]:
    if not 1 <= len(data) <= MAX_FILE:
        raise ValueError(INVALID)
    ext = Path(name).suffix.lower()
    private = None
    try:
        if ext == ".safetensors":
            meta = tensor_header(data)
            if meta["tensors"] == 2 and meta["parameters"] == 15:
                offset = 8 + int.from_bytes(data[:8], "little")
                header = json.loads(data[8:offset])
                w, b = header.get("weight", {}), header.get("bias", {})
                if (
                    w.get("shape") == [3, 4]
                    and b.get("shape") == [3]
                    and w["dtype"] == b["dtype"] == "F32"
                ):
                    matrix = struct.unpack_from("<12f", data, offset + w["data_offsets"][0])
                    bias = struct.unpack_from("<3f", data, offset + b["data_offsets"][0])
                    if any(not math.isfinite(x) or abs(x) > 1e6 for x in (*matrix, *bias)):
                        raise ValueError(INVALID)
                    private = {
                        "weights": [list(matrix[i : i + 4]) for i in (0, 4, 8)],
                        "bias": list(bias),
                    }
                    meta.update(format="Iris linear classifier", container="SafeTensors")
        elif ext == ".gguf":
            magic, version, count, pairs = struct.unpack("<4sIQQ", data[:24])
            if (
                magic != b"GGUF"
                or version not in (2, 3)
                or not 0 < count <= 100000
                or pairs > 100000
                or len(data) < 24 + count * 24 + pairs * 12
            ):
                raise ValueError(INVALID)
            meta = {
                "format": "GGUF",
                "version": version,
                "tensors": count,
                "inspection": "Header only, tensor data unverified",
            }
        elif ext == ".onnx":
            meta = onnx_envelope(data)
        elif ext == ".json" and len(data) <= 8192:
            item = Linear.model_validate(json.loads(data, object_pairs_hook=unique))
            if any(len(row) != 4 for row in item.weights) or any(
                abs(v) > 1e6 for v in [*item.bias, *(x for row in item.weights for x in row)]
            ):
                raise ValueError(INVALID)
            private = item.model_dump()
            meta = {
                "format": "Iris linear classifier",
                "parameters": 15,
                "inspection": "3 classes, 4 features, finite coefficients",
            }
        else:
            raise ValueError(INVALID)
    except (
        KeyError,
        IndexError,
        ValueError,
        AttributeError,
        TypeError,
        RecursionError,
        struct.error,
        ValidationError,
    ):
        raise ValueError(INVALID) from None
    return {**meta, "sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)}, private
