"""Prevent multiple Jarvis processes in the same Windows user session."""

import ctypes
import os
from ctypes import wintypes


def acquire_instance_lock():
    """Return a mutex handle, or None if another instance already owns it."""
    if os.name != "nt":
        raise OSError("The Jarvis instance lock requires Windows")

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW.argtypes = (wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR)
    kernel32.CreateMutexW.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel32.CloseHandle.restype = wintypes.BOOL
    handle = kernel32.CreateMutexW(None, False, r"Local\JarvisVoiceAssistantInstance")
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    if ctypes.get_last_error() == 183:  # ERROR_ALREADY_EXISTS
        kernel32.CloseHandle(handle)
        return None
    # Windows releases the handle automatically when this process exits.
    return handle
