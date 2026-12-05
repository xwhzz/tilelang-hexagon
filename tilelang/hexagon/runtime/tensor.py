"""Host-side packing of dense Hexagon kernel buffers in their declared storage order."""

from functools import cache
from math import prod

import numpy as np
import torch


def storage_layout(param) -> tuple[int, tuple[int, ...] | None]:
    """Physical span in elements and axis order for a contiguous permutation."""
    shape, strides = param.shape, param.strides
    if not all(isinstance(n, int) for n in shape):
        raise NotImplementedError("Hexagon adapter: dynamic shapes not supported yet")
    if not strides:
        return prod(shape), ()
    if len(strides) != len(shape) or not all(isinstance(s, int) and s >= 0 for s in strides):
        raise NotImplementedError("Hexagon buffer transfers require static, nonnegative element strides for every axis")
    if 0 in shape:
        return 0, ()
    axes = sorted(range(len(shape)), key=strides.__getitem__, reverse=True)
    extent = 1
    for axis in reversed(axes):
        if shape[axis] > 1 and strides[axis] != extent:
            # Resident arguments and raw bytes can name gapped and overlapping layouts.
            return 1 + sum((n - 1) * s for n, s in zip(shape, strides)), None
        extent *= shape[axis]
    active = [axis for axis in axes if shape[axis] > 1]
    return extent, tuple(axes) if active != sorted(active) else ()


def _torch_array(data):
    data = data.detach().cpu()
    if data.dtype == torch.bfloat16:
        data = data.view(torch.int16)
    return data.numpy()


def byte_buffer(data) -> bytes | memoryview:
    """A flat, contiguous byte buffer that owns or retains its backing storage."""
    if isinstance(data, bytes):
        return data
    if isinstance(data, memoryview) and not data.c_contiguous:
        return data.tobytes()
    if isinstance(data, torch.Tensor):
        data = _torch_array(data)
    if not isinstance(data, (memoryview, bytearray)):
        data = np.ascontiguousarray(data)
    return memoryview(np.frombuffer(data, dtype=np.uint8))


@cache
def _input_dtypes(dtype):
    return getattr(torch, dtype), np.dtype(dtype).newbyteorder("<")


def pack_buffer(data, param, plan, kernel_name) -> bytes:
    """Pack logical elements in storage order. Raw and sub-byte buffers are already packed."""
    if isinstance(data, (bytes, bytearray, memoryview)):
        raw = bytes(data)
    else:
        is_tensor = isinstance(data, torch.Tensor)
        if not is_tensor:
            data = np.asarray(data)
        dtype = str(param.dtype)
        if dtype not in ("int4", "uint4"):
            torch_dtype, numpy_dtype = _input_dtypes(dtype)
            expected = torch_dtype if is_tensor else numpy_dtype
            if data.dtype != expected:
                raise ValueError(f"argument {plan.index} of {kernel_name} expects dtype {expected}, got {data.dtype}")
            if plan.storage_axes is None:
                raise NotImplementedError("pass raw bytes or a resident buffer for non-dense Hexagon inputs")
            if plan.storage_axes:
                if tuple(data.shape) != tuple(param.shape):
                    raise ValueError(f"expected shape {tuple(param.shape)} for strided input, got {tuple(data.shape)}")
                data = data.permute(plan.storage_axes) if is_tensor else data.transpose(plan.storage_axes)
        array = _torch_array(data) if is_tensor else data
        raw = array.tobytes()
    if len(raw) != plan.nbytes:
        raise ValueError(f"argument {plan.index} of {kernel_name} has {len(raw)} bytes, the kernel takes {plan.nbytes}")
    return raw


def _byte_span(data):
    """Address interval of a tensor or a Python buffer, including stride gaps."""
    if isinstance(data, torch.Tensor):
        if data.layout != torch.strided or not data.numel():
            return None
        size, start = data.element_size(), data.data_ptr()
        return data.device, start, start + size * (1 + sum((n - 1) * s for n, s in zip(data.shape, data.stride())))
    try:
        array = np.asarray(memoryview(data))
    except TypeError:
        return None
    if not array.size:
        return None
    start = array.__array_interface__["data"][0]
    steps = [(n - 1) * s for n, s in zip(array.shape, array.strides)]
    return torch.device("cpu"), start + sum(min(0, step) for step in steps), start + sum(max(0, step) for step in steps) + array.itemsize


def check_writeback(params, plans, args, index):
    """Validate a caller-provided destination before sending the kernel."""
    value = args[index]
    if not isinstance(value, torch.Tensor) or value.layout != torch.strided or value.device.type == "meta":
        raise TypeError(f"writable Hexagon argument {index} requires a strided PyTorch tensor or resident buffer")
    param, plan = params[index], plans[index]
    packed = str(param.dtype) in ("int4", "uint4")
    dtype = torch.uint8 if packed else getattr(torch, str(param.dtype))
    shape_ok = value.numel() == plan.nbytes if packed else tuple(value.shape) == tuple(param.shape)
    if value.dtype != dtype:
        raise ValueError(f"writable Hexagon argument {index} expects dtype {dtype}, got {value.dtype}")
    if not shape_ok:
        raise ValueError(f"writable Hexagon argument {index} has incompatible shape {tuple(value.shape)}")
    # Distinct logical elements must have distinct destinations. This proof
    # covers transposes and ordinary strided slices, including ones with gaps.
    if value.numel():
        span = 1
        for stride, n in sorted((s, n) for n, s in zip(value.shape, value.stride()) if n > 1):
            if stride < span:
                raise ValueError(f"cannot establish non-overlapping writes for Hexagon argument {index}")
            span += (n - 1) * stride
        device, lo, hi = _byte_span(value)
        for j, other in enumerate(args):
            if j == index or plans[j].is_scalar:
                continue
            bounds = _byte_span(other)
            if bounds and bounds[0] == device and lo < bounds[2] and bounds[1] < hi:
                raise ValueError(f"writable Hexagon argument {index} may overlap argument {j}")


def unpack_buffer(raw, param):
    """Expose the returned storage as a logical tensor, except for packed 4-bit bytes."""
    dtype = str(param.dtype)
    packed = dtype in ("int4", "uint4")
    torch_dtype = torch.uint8 if packed else getattr(torch, dtype)
    flat = torch.frombuffer(bytearray(raw), dtype=torch_dtype) if raw else torch.empty(0, dtype=torch_dtype)
    if packed:
        return flat
    if param.strides:
        return flat.as_strided(param.shape, param.strides)
    return flat.reshape(param.shape)
