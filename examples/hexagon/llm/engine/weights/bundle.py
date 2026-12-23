"""The weight bundle: every tensor the device kernels read, in their layouts.

One file: an 8-byte magic, the header's length (little-endian u64), the
header (JSON), then the tensors, each starting on a 4 KB boundary. The device
loads each tensor into a resident buffer of its own (``load``), a kernel
argument. The host needs only the header: a copy of the file's first
``data_offset`` bytes serves.

Tensors stack layers along a leading dimension. Two writers fill it:

- ``quantize.py``, LFM2 and Qwen3 in 4 bits: a projection [N, K] of a layer is S slices
  of its columns, SLICE each: signed levels [L, S, N, SLICE] packed in the
  panel layout (``tilelang.hexagon.intrinsics.panel``), so that ``block`` rows
  of a slice are contiguous, and fp16 scales per group of ``group`` columns,
  blocked by ``block`` rows to stream with them: scale ``[l, s, n // block,
  c // group, n % block]`` weighs column s * SLICE + c of row n, as
  ``T.gemm_blockscaled`` reads them. ``q4_layout.Q4Layout`` packs and
  expands this layout.
- ``convert.py``, LFM2 or LFM3 in fp16: a projection is the HMX weight
  operand [L, K, N] in Crouton tiles (layout ``hmx_weight``).

    header["tensors"][name] = {"dtype", "shape", "offset", "nbytes", "layout"}
    header["quant"][name] = {"bits", "group", "block", "normal_scales"?}

For an untied head, ``config.vocab`` counts tokens and
``quant.head.padded_rows`` counts stored rows including the zero padding.
The head is one panel matrix over all columns, with one scale per row.

``normal_scales`` is an optional boolean for finite normal fp16 scales,
recorded after their conversion to the stored dtype. It survives a
header-only copy; older bundles without it remain readable.
"""

from __future__ import annotations

import contextlib
import json
import math
import mmap
import os
import struct
import tempfile

import torch

MAGIC = b"TLLFM2\x00\x01"
ALIGN = 4096

_TORCH = {"float32": torch.float32, "float16": torch.float16, "uint8": torch.uint8, "int8": torch.int8, "int32": torch.int32}
_BITS = {"float32": 32, "float16": 16, "uint8": 8, "int8": 8, "int32": 32, "int4": 4}


def _pad(n: int) -> int:
    return (n + ALIGN - 1) // ALIGN * ALIGN


@contextlib.contextmanager
def _atomic_writer(path):
    # A late lazy tensor, flush or close can fail. Publish only a complete
    # bundle, with the temporary file on the destination filesystem.
    tmp = tempfile.NamedTemporaryFile(dir=os.path.dirname(os.path.abspath(path)), delete=False)
    try:
        with tmp:
            yield tmp
        os.replace(tmp.name, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp.name)
        raise


def write(path: str, config: dict, tensors: dict, quant: dict) -> dict:
    """Write `tensors` (name -> (data, dtype, shape, layout)). Data is a tensor
    or a function returning a tensor or an iterable of consecutive tensor
    chunks. Each chunk supplies its bytes in contiguous order. A writer
    that classifies scales as it packs can change normal_scales from
    false to true, which only shortens the header."""
    header = {"config": config, "quant": quant, "tensors": {}}
    offset = 0
    for name, (_, dtype, shape, layout) in tensors.items():
        nbytes = math.prod(shape) * _BITS[dtype] // 8
        header["tensors"][name] = {"dtype": dtype, "shape": list(shape), "offset": offset, "nbytes": nbytes, "layout": layout}
        offset = _pad(offset + nbytes)
    head = json.dumps(header).encode()
    start = _pad(len(MAGIC) + 8 + len(head))
    with _atomic_writer(path) as f:
        for name, (data, *_) in tensors.items():
            t = header["tensors"][name]
            f.seek(start + t["offset"])
            data = data() if callable(data) else data
            if isinstance(data, torch.Tensor):
                data = (data,)
            written = 0
            for chunk in data:
                written += chunk.nbytes
                if written > t["nbytes"]:
                    raise ValueError(f"{name} exceeds its declared size of {t['nbytes']} bytes")
                f.write(memoryview(chunk.contiguous().view(torch.uint8).reshape(-1).numpy()))
                del chunk  # Release this layer before the producer packs the next one.
            if written != t["nbytes"]:
                raise ValueError(f"{name} supplied {written} bytes, expected {t['nbytes']}")
        f.truncate(start + offset)
        final = json.dumps(header).encode()
        if len(final) > len(head):
            raise ValueError("bundle header grew while writing tensors")
        # A shorter JSON boolean can move the end across a page boundary.
        # Preserve the offset the reader derives from the header length.
        if _pad(len(MAGIC) + 8 + len(final)) < start:
            final = final.ljust(len(head))
        head = final
        f.seek(0)
        f.write(MAGIC + struct.pack("<Q", len(head)) + head)
    header["data_offset"] = start
    return header


def read_header(path: str) -> dict:
    with open(path, "rb") as f:
        if f.read(len(MAGIC)) != MAGIC:
            raise ValueError(f"{path} is not a weight bundle")
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    header["data_offset"] = _pad(len(MAGIC) + 8 + n)
    return header


def _read_bytes(path: str, at: int, nbytes: int, name: str) -> bytes:
    with open(path, "rb") as f:
        f.seek(at)
        data = f.read(nbytes)
    if len(data) != nbytes:
        raise ValueError(f"{path} ends inside {name}: expected {nbytes} bytes at offset {at}, read {len(data)}")
    return data


def _view(raw, t):
    if t["dtype"] in _TORCH and t["layout"] == "row_major":
        return raw.view(_TORCH[t["dtype"]]).reshape(t["shape"])
    return raw


def read_tensor(path: str, header: dict, name: str) -> torch.Tensor:
    """A tensor's bytes from the bundle: uint8, or its dtype when it has one."""
    t = header["tensors"][name]
    data = _read_bytes(path, header["data_offset"] + t["offset"], t["nbytes"], name)
    return _view(torch.frombuffer(bytearray(data), dtype=torch.uint8), t)


def map_tensor(path: str, header: dict, name: str) -> torch.Tensor:
    """As read_tensor, with a private mapping released with its last view."""
    t = header["tensors"][name]
    offset = header["data_offset"] + t["offset"]
    start = offset - offset % mmap.ALLOCATIONGRANULARITY
    with open(path, "rb") as f:
        data = mmap.mmap(f.fileno(), offset - start + t["nbytes"], access=mmap.ACCESS_COPY, offset=start)
    return _view(torch.frombuffer(data, dtype=torch.uint8, offset=offset - start), t)


def scales_are_normal(scales: torch.Tensor) -> bool:
    """Whether every stored fp16 scale is finite and normal, including signs."""
    if scales.dtype != torch.float16:
        return False
    exponent = scales.view(torch.int16) & 0x7C00
    return bool(((exponent != 0) & (exponent != 0x7C00)).all())


def has_normal_scales(path: str, header: dict) -> bool:
    """Use the writer's Q4 scale classification, or scan an older bundle once.

    A legacy header-only file without classification keeps the general path.
    When weights are loaded from a device path, they must be the same bundle
    whose host scales are classified here, as required by load_part.
    """
    with open(path, "rb") as f:
        f.seek(0, 2)
        size = f.tell()
        for name, q in header["quant"].items():
            if q["bits"] != 4:
                continue
            if "normal_scales" in q:
                normal = q["normal_scales"]
                if type(normal) is not bool:
                    raise ValueError(f"{name}: normal_scales must be a JSON boolean")
                if not normal:
                    return False
                continue
            t = header["tensors"][name + ".scale"]
            start = header["data_offset"] + t["offset"]
            if t["dtype"] != "float16" or size < start + t["nbytes"]:
                return False
            f.seek(start)
            # At most 1 MiB at once; no unpacking of projection weights.
            for offset in range(0, t["nbytes"], 1 << 20):
                data = bytearray(f.read(min(1 << 20, t["nbytes"] - offset)))
                if not scales_are_normal(torch.frombuffer(data, dtype=torch.float16)):
                    return False
    return True


def part_nbytes(header: dict, name: str, count: int | None = None) -> int:
    """The bytes of `count` slices of tensor `name`'s first axis (all of it
    by default)."""
    t = header["tensors"][name]
    return t["nbytes"] if count is None else t["nbytes"] // t["shape"][0] * count


def load_part(buf, path: str, header: dict, name: str, start: int = 0, count: int | None = None, device_path: str | None = None) -> None:
    """Slices [start, start + count) of tensor `name`'s first axis (all of it
    by default) into the resident buffer `buf`: read from the bundle at
    `device_path` on the device when given, else written from `path`."""
    t = header["tensors"][name]
    count = t["shape"][0] - start if count is None else count
    load_bytes(buf, path, header, name, part_nbytes(header, name, start), part_nbytes(header, name, count), device_path)


def load_bytes(buf, path: str, header: dict, name: str, start: int, nbytes: int, device_path: str | None = None) -> None:
    """Bytes [start, start + nbytes) of tensor `name` into the resident buffer
    `buf`, as load_part."""
    at = header["data_offset"] + header["tensors"][name]["offset"] + start
    if device_path is None:
        buf.write(_read_bytes(path, at, nbytes, name))
    elif buf.at(0, nbytes).load(device_path, at) != nbytes:
        raise ValueError(f"{device_path} on the device ends inside {name}: not the bundle {path} heads")


def load(session, path: str, device_path: str | None = None) -> dict:
    """The bundle's tensors in resident buffers of `session`, a buffer each
    (name -> DeviceBuffer), allocated the largest first: a buffer is under
    2 GiB, and the DSP's 4 GB of addresses take LFM3-1.7B's 3.5 GB as a
    buffer per tensor (``Session.buffer``).

    The tensors are read from the bundle at `device_path` on the device when
    given, so that the host needs only the header at `path`; else they are
    written from `path`."""
    header = read_header(path)
    tensors = header["tensors"]
    buffers = {}
    try:
        for name in sorted(tensors, key=lambda n: -tensors[n]["nbytes"]):
            buffers[name] = session.buffer(tensors[name]["nbytes"])
            load_part(buffers[name], path, header, name, device_path=device_path)
    except BaseException:
        for buf in buffers.values():
            with contextlib.suppress(Exception):  # A transport failure may already have closed the session.
                buf.free()
        raise
    return {name: buffers[name] for name in tensors}
