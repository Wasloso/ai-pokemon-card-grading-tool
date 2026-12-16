from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class BoundaryFit:
    offset: float
    coverage: float


def fit_transition(image, inverse, grid, values, *, step, support, tolerance):
    """Return a consistent transition position, or None for ambiguous evidence."""
    points = cv2.perspectiveTransform(grid.reshape(-1, 1, 2).astype(np.float64), inverse).reshape(grid.shape)
    h, w = image.shape[:2]
    valid = (np.isfinite(points).all(axis=-1) & (points[..., 0] >= 0)
             & (points[..., 0] <= w - 1) & (points[..., 1] >= 0)
             & (points[..., 1] <= h - 1))
    rgb = cv2.remap(image, points[..., 0].astype(np.float32), points[..., 1].astype(np.float32),
                    cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
    # Compare real samples on both sides; no replicated pixels may support a fit
    contrast = np.linalg.norm(lab[:, 2*step:] - lab[:, :-2*step], axis=-1)
    eligible = np.lib.stride_tricks.sliding_window_view(valid, 2*step+1, axis=1).all(axis=-1)
    strength = np.where(eligible, contrast, -np.inf)
    peak = strength.argmax(axis=1)
    rows = np.arange(len(peak))
    good = strength[rows, peak] >= 10.0
    # Center the peak plateau instead of selecting its first (outer) sample
    locations = values[step:-step]
    near = (np.abs(locations[None, :] - values[peak + step, None]) <= 2*tolerance)
    high = near & eligible & (strength >= 0.97 * strength[rows, peak, None])
    positions = np.sum(high * locations[None, :], axis=1) / np.maximum(high.sum(axis=1), 1)
    if good.mean() < support:
        return None
    center = float(np.median(positions[good]))
    consistent = good & (np.abs(positions - center) <= tolerance)
    if consistent.mean() < support:
        return None
    # Refuse competing coherent transitions, e.g. a nearby sleeve edge
    far = np.abs(values[step:-step][None, :] - positions[:, None]) > 2*tolerance
    competing = ((strength >= 0.85 * strength[rows, peak, None]) & far & eligible).any(axis=1)
    if np.mean(competing & consistent) > 0.25:
        return None
    return BoundaryFit(float(np.median(positions[consistent])), float(consistent.mean()))


def fit_corner_boundary(image, matrix, name, width, height, size, radius):
    """Fit two local straight sides and a rounded arc, within bounded offsets."""
    if size < 65 or radius < 10:
        return None
    inverse = np.linalg.inv(matrix)

    def to_card(u, v):
        u, v = np.broadcast_arrays(u, v)
        if name.endswith('right'):
            u = width - 1 - u
        if name.startswith('bottom'):
            v = height - 1 - v
        return np.stack((u, v), axis=-1)

    along = np.linspace(max(45, radius + 10), size - 5, 24)[:, None]
    offsets = np.arange(-5., 5.01, .5)
    u = fit_transition(image, inverse, to_card(offsets[None, :], along), offsets,
                       step=2, support=.70, tolerance=1.)
    v = fit_transition(image, inverse, to_card(along, offsets[None, :]), offsets,
                       step=2, support=.70, tolerance=1.)
    if u is None or v is None:
        return None
    angles = np.linspace(np.deg2rad(15), np.deg2rad(75), 41)[:, None]
    radii = np.arange(max(5., radius - 18), min(size - 12., radius + 22) + .1, .5)
    arc = fit_transition(image, inverse,
                         to_card(u.offset + radii[None, :] * (1 - np.cos(angles)),
                                 v.offset + radii[None, :] * (1 - np.sin(angles))),
                         radii, step=5, support=.68, tolerance=3.)
    if arc is None:
        return None
    return u.offset, v.offset, arc.offset, min(u.coverage, v.coverage, arc.coverage)


def fit_edge_boundary(image, matrix, name, width, height, size):
    length = width - 1 if name in ('top', 'bottom') else height - 1
    along = np.linspace(size + 5, length - size - 5, 64)[:, None]
    offsets = np.arange(-5., 5.01, .5)[None, :]
    s, d = np.broadcast_arrays(along, offsets)
    if name == 'top':
        u, v = s, d
    elif name == 'right':
        u, v = width - 1 - d, s
    elif name == 'bottom':
        u, v = s, height - 1 - d
    else:
        u, v = d, s
    return fit_transition(image, np.linalg.inv(matrix), np.stack((u, v), axis=-1), offsets[0],
                          step=2, support=.75, tolerance=1.)