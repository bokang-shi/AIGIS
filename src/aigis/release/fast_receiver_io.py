"""Sequential Windows reads with fixed alignment and a bounded queue depth."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import ctypes as ct
import os

_PAGE = 4096


class Reader:
    def __init__(self, path, width):
        import numpy as np
        from ctypes import wintypes as w
        if os.name != "nt":
            raise OSError("Direct reads require Windows.")
        data = np.empty(width + 3 * _PAGE, dtype=np.uint8)
        self.buffer = data[(-data.ctypes.data) % _PAGE:]
        lib = ct.WinDLL("kernel32", use_last_error=True)
        create = lib.CreateFileW
        create.argtypes = [w.LPCWSTR, w.DWORD, w.DWORD, w.LPVOID, w.DWORD, w.DWORD, w.HANDLE]
        create.restype = w.HANDLE
        self.seek = lib.SetFilePointerEx
        self.seek.argtypes = [w.HANDLE, ct.c_int64, ct.c_void_p, w.DWORD]
        self.seek.restype = w.BOOL
        self.read = lib.ReadFile
        self.read.argtypes = [w.HANDLE, w.LPVOID, w.DWORD, ct.POINTER(w.DWORD), w.LPVOID]
        self.read.restype = w.BOOL
        self.release = lib.CloseHandle
        self.release.argtypes = [w.HANDLE]
        self.release.restype = w.BOOL
        # GENERIC_READ, FILE_SHARE_READ, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING.
        # The private model files are immutable. Each read owns a cursor and buffer.
        handle = create(str(path), 0x80000000, 1, None, 3, 0x20000000 | 128, None)
        if handle == ct.c_void_p(-1).value:
            raise ct.WinError(ct.get_last_error())
        self.handle = handle

    def close(self):
        if self.handle is not None:
            handle, self.handle = self.handle, None
            self.release(handle)

    def block(self, offset, size):
        front = offset % _PAGE
        amount = (size + front + _PAGE - 1) // _PAGE * _PAGE
        if offset < 0 or size < 1 or amount > len(self.buffer) or amount > 1 << 30:
            raise ValueError("Invalid comparison block length.")
        if not self.seek(self.handle, int(offset - front), None, 0):
            raise ct.WinError(ct.get_last_error())
        count = ct.c_uint32()
        if not self.read(self.handle, self.buffer.ctypes.data, int(amount), ct.byref(count), None):
            raise ct.WinError(ct.get_last_error())
        if count.value < size + front:
            raise ValueError("Truncated comparison bank.")
        return self.buffer[front:front + size]


def reads(path, offset, sizes):
    depth = 2
    if not sizes or offset < 0 or min(sizes) < 1 or max(sizes) > (128 << 20):
        raise ValueError("Invalid direct read dimensions.")
    width = max(sizes)
    with ExitStack() as stack:
        engines = []
        for i in range(depth + 1):
            engine = Reader(path, width)
            engines.append(engine)
            stack.callback(engine.close)
        pool = stack.enter_context(ThreadPoolExecutor(depth))
        slots = []
        position = offset

        def issue(i):
            nonlocal position
            reader = engines[i % len(engines)]
            slots.append(pool.submit(reader.block, position, sizes[i]))
            position += sizes[i]

        for i in range(min(depth, len(sizes))):
            issue(i)
        for i in range(len(sizes)):
            value = slots.pop(0).result()
            if i + depth < len(sizes):
                issue(i + depth)
            yield value
