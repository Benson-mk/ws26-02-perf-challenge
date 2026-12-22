"""NumPy entry point for the V100 LegacyFlow solver."""

import ctypes as ct
from collections import deque
from pathlib import Path
from weakref import finalize

import numpy as np


_lib = ct.CDLL(str(Path(__file__).with_name("libflow.so")))
_solve = _lib.solve_flow
_solve.argtypes = [ct.c_void_p] * 6 + [ct.c_int] * 5 + [ct.c_double, ct.c_int]
_solve.restype = ct.c_char_p

_allocate = _lib.allocate_output
_allocate.argtypes = [ct.c_size_t]
_allocate.restype = ct.c_void_p
_release = _lib.release_output
_release.argtypes = [ct.c_void_p, ct.c_size_t]
_release.restype = None


# Retain at most three released buffers. Views keep their ctypes owner alive.
# The native allocator caps all pinned output storage at 256 MiB.
_free_buffers = deque(maxlen=3)


def _empty_grid(grid):
    if grid.nbytes < (1 << 20) or grid.nbytes > (256 << 20):
        return np.empty_like(grid), False
    for _ in range(len(_free_buffers)):
        try:
            raw = _free_buffers.popleft()
        except IndexError:
            return np.empty_like(grid), False
        # Leave a large allocation available for the next large field.
        if grid.nbytes <= len(raw) < 2 * grid.nbytes:
            break
        _free_buffers.append(raw)
    else:
        pointer = _allocate(grid.nbytes)
        if not pointer and _free_buffers:
            # Release incompatible idle allocations before retrying. The
            # last item in the loop may still have a local reference.
            raw = None
            _free_buffers.clear()
            pointer = _allocate(grid.nbytes)
        if not pointer:
            return np.empty_like(grid), False
        raw = (ct.c_ubyte * grid.nbytes).from_address(pointer)
        finalize(raw, _release, pointer, grid.nbytes)
    owner = (ct.c_double * grid.size).from_buffer(raw)
    finalize(owner, _free_buffers.append, raw)
    return np.ndarray(grid.shape, dtype=np.float64, buffer=owner), True


def solve(P, M, grid, coords, steps, dt) -> tuple[np.ndarray, np.ndarray]:
    P = np.ascontiguousarray(P, dtype=np.float64)
    M = np.ascontiguousarray(M, dtype=np.float64)
    grid = np.ascontiguousarray(grid, dtype=np.float64)
    coords = np.ascontiguousarray(coords, dtype=np.int64)
    n, d = P.shape
    h, w = grid.shape
    if d == 0 or h == 0 or w == 0 or M.shape != (d, d) or coords.shape != (n, 2):
        raise ValueError("Incompatible particle, metric, grid or coordinate dimensions")
    if steps < 0 or max(steps, P.size, M.size, grid.size) > 2**31 - 1:
        raise ValueError("Steps and array sizes must fit nonnegative 32-bit indices")
    final_grid, pinned = _empty_grid(grid)
    energy = np.empty(n, dtype=np.float64)
    error = _solve(
        P.ctypes.data, M.ctypes.data, grid.ctypes.data, coords.ctypes.data,
        final_grid.ctypes.data, energy.ctypes.data, n, d, h, w, steps, dt, pinned,
    )
    if error:
        raise RuntimeError(error.decode())
    return final_grid, energy
