"""Portable exclusive file lock (fcntl on POSIX, msvcrt on Windows) for concurrent result writers."""
import os
def lock(fh):
    try:
        import fcntl; fcntl.flock(fh, fcntl.LOCK_EX)
    except ImportError:
        import msvcrt; fh.seek(0); msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
