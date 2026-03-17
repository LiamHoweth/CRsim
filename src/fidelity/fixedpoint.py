from __future__ import annotations

from math import isqrt

SCALE = 1000
ELIXIR_SCALE = 1000


def to_fp(value: float | int) -> int:
    return int(round(float(value) * SCALE))


def from_fp(value: int) -> float:
    return value / SCALE


def fp_mul(a: int, b: int) -> int:
    return (a * b) // SCALE


def fp_div(a: int, b: int) -> int:
    if b == 0:
        raise ZeroDivisionError("fixed-point division by zero")
    return (a * SCALE) // b


def clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def sign(value: int) -> int:
    if value > 0:
        return 1
    if value < 0:
        return -1
    return 0


def distance_sq(ax: int, ay: int, bx: int, by: int) -> int:
    dx = bx - ax
    dy = by - ay
    return dx * dx + dy * dy


def distance(ax: int, ay: int, bx: int, by: int) -> int:
    return isqrt(distance_sq(ax, ay, bx, by))


def overlaps(ax: int, ay: int, ar: int, bx: int, by: int, br: int) -> bool:
    radius = ar + br
    return distance_sq(ax, ay, bx, by) <= radius * radius


def step_toward(ax: int, ay: int, bx: int, by: int, max_distance: int) -> tuple[int, int]:
    if max_distance <= 0:
        return ax, ay
    dx = bx - ax
    dy = by - ay
    dist_sq = dx * dx + dy * dy
    if dist_sq == 0:
        return ax, ay
    dist = isqrt(dist_sq)
    if dist <= max_distance:
        return bx, by
    nx = ax + (dx * max_distance) // max(1, dist)
    ny = ay + (dy * max_distance) // max(1, dist)
    if nx == ax and dx != 0:
        nx += sign(dx)
    if ny == ay and dy != 0:
        ny += sign(dy)
    return nx, ny


def separate_points(
    ax: int, ay: int, ar: int, bx: int, by: int, br: int
) -> tuple[tuple[int, int], tuple[int, int]]:
    total = ar + br
    dist_sq = distance_sq(ax, ay, bx, by)
    if dist_sq == 0:
        return (ax - total // 2, ay), (bx + total // 2, by)
    dist = isqrt(dist_sq)
    if dist >= total:
        return (ax, ay), (bx, by)
    overlap = total - dist
    push = overlap // 2 + 1
    dx = bx - ax
    dy = by - ay
    if dist == 0:
        return (ax - push, ay), (bx + push, by)
    ax2 = ax - (dx * push) // dist
    ay2 = ay - (dy * push) // dist
    bx2 = bx + (dx * push) // dist
    by2 = by + (dy * push) // dist
    return (ax2, ay2), (bx2, by2)
