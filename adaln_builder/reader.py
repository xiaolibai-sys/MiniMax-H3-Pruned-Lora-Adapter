"""Positioned safetensors reader for large MiniMax-H3 checkpoints."""

from __future__ import annotations

import json
import os
import struct
import threading

import torch


_DTYPE_MAP = {
    "F32": torch.float32, "F16": torch.float16, "BF16": torch.bfloat16,
    "F8_E4M3": torch.float8_e4m3fn, "F8_E5M2": torch.float8_e5m2,
    "F64": torch.float64, "I64": torch.int64, "I32": torch.int32,
    "I16": torch.int16, "I8": torch.int8, "U8": torch.uint8, "BOOL": torch.bool,
    "U16": torch.uint16, "U32": torch.uint32, "U64": torch.uint64,
}

_PREAD_LOCKS: dict[int, threading.Lock] = {}


def _pread(fd: int, n: int, offset: int) -> bytes:
    if hasattr(os, "pread"):
        return os.pread(fd, n, offset)
    try:
        import msvcrt
        import pywintypes
        import win32file
        h = msvcrt.get_osfhandle(fd)
        ov = pywintypes.OVERLAPPED()
        ov.Offset = offset & 0xFFFFFFFF
        ov.OffsetHigh = (offset >> 32) & 0xFFFFFFFF
        try:
            _, data = win32file.ReadFile(h, n, ov)
        except pywintypes.error as e:
            if e.winerror != win32file.ERROR_IO_PENDING:
                raise
            _, data = win32file.GetOverlappedResult(h, ov, True)
        return data
    except ImportError:
        lock = _PREAD_LOCKS.setdefault(fd, threading.Lock())
        with lock:
            os.lseek(fd, offset, os.SEEK_SET)
            return os.read(fd, n)


class SafetensorsReader:
    """Random-access safetensors reader that avoids mmap offset issues."""

    def __init__(self, path: str):
        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
        self._fd = os.open(path, flags)
        self._header_len = struct.unpack("<Q", os.read(self._fd, 8))[0]
        self._header = json.loads(os.read(self._fd, self._header_len))
        self._data_offset = 8 + self._header_len
        self._keys = [
            k for k, v in self._header.items()
            if isinstance(v, dict) and "data_offsets" in v
        ]

    def keys(self) -> list[str]:
        return list(self._keys)

    def has(self, name: str) -> bool:
        return isinstance(self._header.get(name), dict)

    def get_tensor_info(self, name: str) -> tuple[list, torch.dtype]:
        info = self._header[name]
        return list(info["shape"]), _DTYPE_MAP[info["dtype"]]

    def get_tensors(self, names: list[str]) -> dict[str, torch.Tensor]:
        out = {}
        for name in names:
            shape, dtype = self.get_tensor_info(name)
            begin, end = self._header[name]["data_offsets"]
            raw = _pread(self._fd, end - begin, self._data_offset + begin)
            out[name] = torch.frombuffer(raw, dtype=dtype).reshape(shape)
        return out

    def close(self) -> None:
        try:
            os.close(self._fd)
        except OSError:
            pass
