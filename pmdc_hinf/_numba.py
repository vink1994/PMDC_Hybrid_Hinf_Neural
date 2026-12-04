"""Optional numba acceleration.  Without numba the package still runs (in
pure Python, roughly 100x slower)."""
try:  # pragma: no cover
    from numba import njit
    HAVE_NUMBA = True
except Exception:  # pragma: no cover
    HAVE_NUMBA = False

    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]):
            return args[0]

        def deco(f):
            return f
        return deco
