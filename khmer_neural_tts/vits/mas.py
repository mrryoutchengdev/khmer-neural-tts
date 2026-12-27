"""Monotonic Alignment Search (MAS) for VITS — zero Cython build required.

Finds the optimal monotonic alignment path between phoneme prior distributions
and posterior latent frames using Viterbi dynamic programming.
Uses Numba JIT automatically when installed for blazing-fast GPU training;
falls back cleanly to pure NumPy otherwise.
"""

from __future__ import annotations

import numpy as np

try:
    from numba import njit  # type: ignore

    HAS_NUMBA = True
except ImportError:
    njit = None
    HAS_NUMBA = False


def _mas_single_py(value: np.ndarray) -> np.ndarray:
    """Pure NumPy/Python Viterbi DP for one matrix of shape (t_x, t_y)."""
    t_x, t_y = value.shape
    path = np.zeros((t_x, t_y), dtype=np.int32)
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

    # Backtrack from (t_x - 1, t_y - 1) to (0, 0)
    index = t_x - 1
    for y in range(t_y - 1, -1, -1):
        path[index, y] = 1
        if index > 0 and y > 0:
            if q[index - 1, y - 1] > q[index, y - 1]:
                index -= 1
    return path


if HAS_NUMBA:

    @njit(cache=True)
    def _mas_single_jit(value: np.ndarray) -> np.ndarray:
        t_x, t_y = value.shape
        path = np.zeros((t_x, t_y), dtype=np.int32)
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


def maximum_path_numpy(neg_cent_np: np.ndarray, mask_np: np.ndarray) -> np.ndarray:
    """Compute optimal monotonic alignment paths for a batch.

    Args:
        neg_cent_np: (B, T_x, T_y) log-likelihood scores
        mask_np    : (B, T_x, T_y) binary mask (1 where valid, 0 where padded)
    Returns:
        (B, T_x, T_y) float32 binary alignment paths
    """
    b_size, _, _ = neg_cent_np.shape
    paths = np.zeros_like(neg_cent_np, dtype=np.float32)
    fn = _mas_single_jit if HAS_NUMBA else _mas_single_py
    for i in range(b_size):
        t_x = int(mask_np[i, :, 0].sum())
        t_y = int(mask_np[i, 0, :].sum())
        if t_x <= 0 or t_y <= 0:
            continue
        sub = np.ascontiguousarray(neg_cent_np[i, :t_x, :t_y], dtype=np.float32)
        paths[i, :t_x, :t_y] = fn(sub)
    return paths
