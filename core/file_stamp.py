"""File identity for media caches and in-flight analysis results."""

import os
from pathlib import Path

if os.name == "nt":
    import ctypes
    import msvcrt
    from ctypes import wintypes

    class _FileBasicInfo(ctypes.Structure):
        _fields_ = [
            ("CreationTime", ctypes.c_longlong),
            ("LastAccessTime", ctypes.c_longlong),
            ("LastWriteTime", ctypes.c_longlong),
            ("ChangeTime", ctypes.c_longlong),
            ("FileAttributes", wintypes.DWORD),
        ]

    _get_file_info = ctypes.WinDLL("kernel32", use_last_error=True).GetFileInformationByHandleEx
    _get_file_info.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    _get_file_info.restype = wintypes.BOOL


def file_stamp(path: Path) -> tuple[int, int, int, int, int]:
    """Include the change time even if a writer restored the original mtime."""
    if os.name == "nt":
        # Windows st_ctime is the creation time. FILE_BASIC_INFO.ChangeTime
        # tracks modifications, in 100 ns ticks since 1601.
        fd = os.open(path, os.O_RDONLY | os.O_BINARY)
        try:
            stat = os.fstat(fd)
            info = _FileBasicInfo()
            handle = msvcrt.get_osfhandle(fd)
            if not _get_file_info(handle, 0, ctypes.byref(info), ctypes.sizeof(info)):
                raise ctypes.WinError(ctypes.get_last_error())
            changed_ns = (info.ChangeTime - 116444736000000000) * 100
        finally:
            os.close(fd)
    else:
        stat = path.stat()
        changed_ns = stat.st_ctime_ns
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, changed_ns


def media_stamp(path: Path | None) -> tuple[int, int, int, int, int] | None:
    """Use identical stamps when queuing, validating and publishing media."""
    try:
        return file_stamp(path) if path is not None else None
    except OSError:
        return None
