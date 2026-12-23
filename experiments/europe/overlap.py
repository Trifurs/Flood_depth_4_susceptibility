"""Exact polygon overlap with a unit target cell."""

from numba import njit


@njit(inline="always")
def integral(y):
    if y <= 0.0:
        return 0.0
    if y >= 1.0:
        return y - 0.5
    return y * y * 0.5


@njit(inline="always")
def edge(x0, y0, x1, y1):
    # Integral of clamp(y,0,1) dx along the segment where 0 <= x <= 1.
    if x0 == x1 or max(x0, x1) <= 0.0 or min(x0, x1) >= 1.0 or max(y0, y1) <= 0.0:
        return 0.0
    a = min(1.0, max(0.0, x0))
    b = min(1.0, max(0.0, x1))
    if min(y0, y1) >= 1.0:
        return b - a
    m = (y1 - y0) / (x1 - x0)
    u = y0 + (a - x0) * m
    v = y0 + (b - x0) * m
    if abs(u - v) < 1e-8:
        return (b - a) * min(1.0, max(0.0, 0.5 * (u + v)))
    return (b - a) * (integral(v) - integral(u)) / (v - u)


@njit(inline="always")
def cover(x, y, j, i, left, bottom):
    # The projected source polygon vertices are clockwise with north positive.
    a = x[j, i] - left
    b = y[j, i] - bottom
    c = x[j, i + 1] - left
    d = y[j, i + 1] - bottom
    e = x[j + 1, i + 1] - left
    f = y[j + 1, i + 1] - bottom
    g = x[j + 1, i] - left
    h = y[j + 1, i] - bottom
    return max(0.0, edge(a, b, c, d) + edge(c, d, e, f) + edge(e, f, g, h) + edge(g, h, a, b))
