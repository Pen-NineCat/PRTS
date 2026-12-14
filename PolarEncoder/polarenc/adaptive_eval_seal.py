"""Windows per-user DPAPI for temporary, unreleased PE9 evaluation records."""
import ctypes as c
from ctypes import wintypes as w
import os


class _Blob(c.Structure):
    _fields_ = [('size', w.DWORD), ('data', c.POINTER(c.c_ubyte))]


def _apply(content, *, decrypt):
    if os.name != 'nt':
        raise OSError('PE9 private staging requires Windows DPAPI')
    src = (c.c_ubyte * len(content)).from_buffer_copy(content)
    incoming, outgoing = _Blob(len(content), src), _Blob()
    crypto = c.WinDLL('crypt32.dll', use_last_error=True)
    memory = c.WinDLL('kernel32.dll', use_last_error=True)
    fun = crypto.CryptUnprotectData if decrypt else crypto.CryptProtectData
    pointer = c.POINTER(_Blob)
    fun.argtypes = (pointer, c.POINTER(w.LPWSTR) if decrypt else w.LPCWSTR, pointer, c.c_void_p,
                    c.c_void_p, w.DWORD, pointer)
    fun.restype = w.BOOL
    memory.LocalFree.argtypes, memory.LocalFree.restype = (c.c_void_p,), c.c_void_p
    if not fun(c.byref(incoming), None, None, None, None, 1, c.byref(outgoing)):
        raise c.WinError(c.get_last_error())
    try:
        return c.string_at(outgoing.data, outgoing.size)
    finally:
        memory.LocalFree(outgoing.data)


def seal(data):
    return _apply(data, decrypt=False)


def unseal(data):
    return _apply(data, decrypt=True)
