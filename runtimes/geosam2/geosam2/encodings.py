"""Constant position encodings and resize weights, for both frameworks."""

import numpy as np


def _wavelengths(count):
    return 10000 ** (2 * (np.arange(count) // 2) / count)


def sine_grid(channels, side):
    """(side, side, channels): sines and cosines of the row, then of the column."""
    line = np.arange(1, side + 1) / (side + 1e-6) * 2 * np.pi
    angles = line[:, None] / _wavelengths(channels // 2)
    line = np.stack((np.sin(angles[:, 0::2]), np.cos(angles[:, 1::2])), axis=2).reshape(side, -1)
    rows = np.broadcast_to(line[:, None], (side, side, channels // 2))
    columns = np.broadcast_to(line[None], (side, side, channels // 2))
    return np.concatenate((rows, columns), axis=2).astype(np.float32)


def sine_line(positions, channels):
    angles = np.asarray(positions)[:, None] / _wavelengths(channels // 2)
    return np.concatenate((np.sin(angles), np.cos(angles)), axis=1).astype(np.float32)


def rotary_angles(channels, side):
    """(side * side, channels / 2): how far to rotate each pair of channels."""
    speeds = 1 / 10000 ** (np.arange(0, channels, 4) / channels)
    cells = np.arange(side * side)
    return np.concatenate((np.outer(cells % side, speeds), np.outer(cells // side, speeds)), axis=1).astype(np.float32)


def grid_points(side):
    """(side, side, 2): the x and y of every cell center, from 0 to 1."""
    line = (np.arange(side, dtype=np.float32) + 0.5) / side
    return np.stack(np.meshgrid(line, line), axis=2)


def linear_weights(source, target):
    """(target, source): resize a line like PyTorch's antialiased bilinear `interpolate`."""
    scale = source / target
    centers = (np.arange(target) + 0.5) * scale - 0.5
    weights = np.maximum(1 - np.abs(centers[:, None] - np.arange(source)) / max(scale, 1), 0)
    return (weights / weights.sum(axis=1, keepdims=True)).astype(np.float32)


def cubic_weights(source, target):
    """(target, source): enlarge a line like PyTorch's bicubic `interpolate`."""
    centers = (np.arange(target) + 0.5) * source / target - 0.5
    weights = np.zeros((target, source))
    for offset in range(-1, 3):
        cells = np.floor(centers).astype(int) + offset
        distance = np.abs(centers - cells)
        near = 1.25 * distance**3 - 2.25 * distance**2 + 1
        far = -0.75 * (distance**3 - 5 * distance**2 + 8 * distance - 4)
        np.add.at(weights, (np.arange(target), cells.clip(0, source - 1)), np.where(distance <= 1, near, far))
    return weights.astype(np.float32)
