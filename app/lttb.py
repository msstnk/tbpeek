"""Largest-Triangle-Three-Buckets (LTTB) downsampling for scalar series.

Guarantees that when downsampling occurs, both the first and final points
are always preserved. Uses Numba JIT when available, NumPy vectorization
otherwise, and falls back to pure Python if neither is installed.
"""

from __future__ import annotations

from typing import Sequence

Point = tuple[int, float, float, float]  # (step, value, wall_time, rel_time)

try:
    import numpy as _np
except ImportError:
    _np = None

try:
    from numba import njit as _njit
except ImportError:
    _njit = None


if _np is not None and _njit is not None:

    @_njit(cache=True)
    def _lttb_indices_numba(xs, ys, max_points: int):  # pragma: no cover
        n = xs.shape[0]
        out = _np.empty(max_points, dtype=_np.int64)
        out[0] = 0
        every = (n - 2) / (max_points - 2)
        a = 0

        for i in range(max_points - 2):
            avg_start = int((i + 1) * every) + 1
            avg_end = int((i + 2) * every) + 1
            if avg_end > n:
                avg_end = n

            avg_x = 0.0
            avg_y = 0.0
            avg_len = avg_end - avg_start
            if avg_len > 0:
                for idx in range(avg_start, avg_end):
                    avg_x += xs[idx]
                    avg_y += ys[idx]
                avg_x /= avg_len
                avg_y /= avg_len
            else:
                avg_x = xs[n - 1]
                avg_y = ys[n - 1]

            range_offs = int(i * every) + 1
            range_to = int((i + 1) * every) + 1
            if range_to > n - 1:
                range_to = n - 1

            ax = xs[a]
            ay = ys[a]
            max_area = -1.0
            max_idx = range_offs

            for idx in range(range_offs, range_to):
                area = abs((ax - avg_x) * (ys[idx] - ay) - (ax - xs[idx]) * (avg_y - ay))
                if area > max_area:
                    max_area = area
                    max_idx = idx

            out[i + 1] = max_idx
            a = max_idx

        out[max_points - 1] = n - 1
        return out

else:
    _lttb_indices_numba = None


def _lttb_indices_numpy(points: Sequence[Point], max_points: int) -> list[int]:
    assert _np is not None
    n = len(points)
    xs = _np.fromiter((p[0] for p in points), dtype=_np.float64, count=n)
    ys = _np.fromiter((p[1] for p in points), dtype=_np.float64, count=n)

    if _lttb_indices_numba is not None:  # pragma: no cover
        return _lttb_indices_numba(xs, ys, max_points).tolist()

    out = [0] * max_points
    out[0] = 0
    every = (n - 2) / (max_points - 2)
    a = 0

    for i in range(max_points - 2):
        avg_start = int((i + 1) * every) + 1
        avg_end = min(int((i + 2) * every) + 1, n)
        if avg_end > avg_start:
            avg_x = float(xs[avg_start:avg_end].mean())
            avg_y = float(ys[avg_start:avg_end].mean())
        else:
            avg_x = float(xs[-1])
            avg_y = float(ys[-1])

        range_offs = int(i * every) + 1
        range_to = min(int((i + 1) * every) + 1, n - 1)
        ax = xs[a]
        ay = ys[a]

        bx = xs[range_offs:range_to]
        by = ys[range_offs:range_to]
        areas = _np.abs((ax - avg_x) * (by - ay) - (ax - bx) * (avg_y - ay))
        best_rel = int(_np.argmax(areas)) if areas.size > 0 else 0
        max_idx = range_offs + best_rel
        out[i + 1] = max_idx
        a = max_idx

    out[max_points - 1] = n - 1
    return out


def lttb_downsample(points: Sequence[Point], max_points: int) -> list[Point]:
    """Downsample a step-sorted sequence of (step, value, wall_time, rel_time) points."""
    n = len(points)
    if max_points <= 0 or n <= max_points:
        return list(points)
    if max_points == 1:
        return [points[-1]]
    if max_points == 2:
        return [points[0], points[-1]]

    if _np is not None and n >= 2048:
        indices = _lttb_indices_numpy(points, max_points)
        return [points[idx] for idx in indices]

    sampled: list[Point] = [points[0]]
    every = (n - 2) / (max_points - 2)
    a = 0

    for i in range(max_points - 2):
        avg_range_start = int((i + 1) * every) + 1
        avg_range_end = min(int((i + 2) * every) + 1, n)

        avg_x = 0.0
        avg_y = 0.0
        avg_len = avg_range_end - avg_range_start
        if avg_len > 0:
            for idx in range(avg_range_start, avg_range_end):
                p = points[idx]
                avg_x += p[0]
                avg_y += p[1]
            avg_x /= avg_len
            avg_y /= avg_len
        else:
            last_p = points[-1]
            avg_x = float(last_p[0])
            avg_y = last_p[1]

        range_offs = int(i * every) + 1
        range_to = min(int((i + 1) * every) + 1, n - 1)

        point_a = points[a]
        point_a_x = float(point_a[0])
        point_a_y = point_a[1]

        max_area = -1.0
        max_area_idx = range_offs

        for idx in range(range_offs, range_to):
            p = points[idx]
            area = abs(
                (point_a_x - avg_x) * (p[1] - point_a_y)
                - (point_a_x - p[0]) * (avg_y - point_a_y)
            )
            if area > max_area:
                max_area = area
                max_area_idx = idx

        sampled.append(points[max_area_idx])
        a = max_area_idx

    sampled.append(points[-1])
    return sampled
