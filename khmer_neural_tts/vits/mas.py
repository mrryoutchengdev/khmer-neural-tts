"""Monotonic Alignment Search (MAS) for VITS — zero Cython build required.

Uses Numba JIT automatically when compatible; falls back safely to pure NumPy
on any compilation or runtime error (e.g. Python 3.13 / NumPy ABI mismatch).
"""

from __future__ import annotations

import numpy as np

try:
    from numba import njit  # type: ignore

    HAS_NUMBA = True
except Exception:
    njit = None
    HAS_NUMBA = False


def _mas_single_py(value: np.ndarray) -> np.ndarray:
    """Pure NumPy/Python Viterbi DP for one matrix of shape (t_x, t_y)."""
    t_x, t_y = value.shape
    path = np.zeros((t_x, t_y), dtype=np.int32)
    if t_x <= 0 or t_y <= 0:
        return path
    # Edge case: more phoneme tokens than audio frames -> proportional monotonic map
    if t_x > t_y:
        for y in range(t_y):
            x = min(t_x - 1, int(round(y * (t_x - 1) / max(1, t_y - 1))))
            path[x, y] = 1
        return path

    q = np.full((t_x, t_y), -1e9, dtype=np.float32)
    q[0, 0] = value[0, 0]
    for y in range(1, t_y):
        max_x = min(t_x, y + 1)
        min_x = max(0, t_x - (t_y - y))
        for x in range(min_x, max_x):
            v_stay = q[x, y - 1]
            v_step = q[x - 1, y - 1] if x > 0 else -1e9
            best = v_stay if v_stay >= v_step else v_step
            q[x, y] = best + value[x, y]

    index = t_x - 1
    for y in range(t_y - 1, -1, -1):
        path[index, y] = 1
        if index > 0 and y > 0:
            if q[index - 1, y - 1] > q[index, y - 1]:
                index -= 1
    return path


_mas_single_jit = None
if HAS_NUMBA:
    try:

        @njit
        def _mas_single_jit_impl(value: np.ndarray) -> np.ndarray:
            t_x, t_y = value.shape
            path = np.zeros((t_x, t_y), dtype=np.int32)
            if t_x <= 0 or t_y <= 0:
                return path
            if t_x > t_y:
                for y in range(t_y):
                    denom = t_y - 1 if t_y > 1 else 1
                    x = int((y * (t_x - 1)) / denom + 0.5)
                    if x >= t_x:
                        x = t_x - 1
                    path[x, y] = 1
                return path

            q = np.full((t_x, t_y), -1e9, dtype=np.float32)
            q[0, 0] = value[0, 0]
            for y in range(1, t_y):
                max_x = t_x if t_x < (y + 1) else (y + 1)
                min_x = t_x - (t_y - y)
                if min_x < 0:
                    min_x = 0
                for x in range(min_x, max_x):
                    v_stay = q[x, y - 1]
                    v_step = q[x - 1, y - 1] if x > 0 else -1e9
                    best = v_stay if v_stay >= v_step else v_step
                    q[x, y] = best + value[x, y]
            index = t_x - 1
            for y in range(t_y - 1, -1, -1):
                path[index, y] = 1
                if index > 0 and y > 0 and q[index - 1, y - 1] > q[index, y - 1]:
                    index -= 1
            return path

        _mas_single_jit = _mas_single_jit_impl
    except Exception:
        HAS_NUMBA = False
        _mas_single_jit = None


def maximum_path_numpy(neg_cent_np: np.ndarray, mask_np: np.ndarray) -> np.ndarray:
    """Compute optimal monotonic alignment paths for a batch.

    Args:
        neg_cent_np: (B, T_x, T_y) log-likelihood scores
        mask_np    : (B, T_x, T_y) binary mask (1 where valid, 0 where padded)
    Returns:
        (B, T_x, T_y) float32 binary alignment paths
    """
    global HAS_NUMBA, _mas_single_jit
    b_size, max_x, max_y = neg_cent_np.shape
    paths = np.zeros_like(neg_cent_np, dtype=np.float32)
    for i in range(b_size):
        t_x = min(max_x, int(mask_np[i, :, 0].sum()))
        t_y = min(max_y, int(mask_np[i, 0, :].sum()))
        if t_x <= 0 or t_y <= 0:
            continue
        sub = np.ascontiguousarray(neg_cent_np[i, :t_x, :t_y], dtype=np.float32)
        if _mas_single_jit is not None:
            try:
                paths[i, :t_x, :t_y] = _mas_single_jit(sub)
                continue
            except Exception as exc:
                print(f"[MAS] Numba JIT fallback to NumPy: {exc}")
                HAS_NUMBA = False
                _mas_single_jit = None
        paths[i, :t_x, :t_y] = _mas_single_py(sub)
    return paths
