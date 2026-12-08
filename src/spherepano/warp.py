"""Warping one photo into its bounding box on an equirectangular canvas that wraps at +-180 degrees."""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass

import cv2
import numpy as np

from .align import Alignment
from .photometric import Photometric, u8_to_linear
from .projection import Box, dirs_to_pixels, lonlat_grid, upsample_grid

# ------------------------------------------------------------------------------------------
# Ring (periodic in x) helpers


def wrap_slices(x0: int, w: int, W: int) -> Iterator[tuple[int, int, int, int]]:
    """Pieces ``(dst_start, dst_stop, src_start, src_stop)`` of the span [x0, x0 + w) on a ring of size W."""
    x0m = x0 % W
    if x0m + w <= W:
        yield x0m, x0m + w, 0, w
    else:
        first = W - x0m
        yield x0m, W, 0, first
        yield 0, w - first, first, w


def gather_wrap(arr: np.ndarray, y0: int, h: int, x0: int, w: int) -> np.ndarray:
    parts = [arr[y0 : y0 + h, a:b] for a, b, _, _ in wrap_slices(x0, w, arr.shape[1])]
    return parts[0] if len(parts) == 1 else np.concatenate(parts, axis=1)


def scatter_add_wrap(arr: np.ndarray, y0: int, x0: int, val: np.ndarray) -> None:
    h, w = val.shape[:2]
    for a, b, s0, s1 in wrap_slices(x0, w, arr.shape[1]):
        arr[y0 : y0 + h, a:b] += val[:, s0:s1]


# ------------------------------------------------------------------------------------------


@dataclass
class Warped:
    k: int
    x0: int
    y0: int
    w: int
    h: int
    full: bool
    img: np.ndarray  # float32 linear radiance (BGR), exposure and vignetting compensated
    valid: np.ndarray  # bool
    radius: np.ndarray | None = None  # normalised distance from the photo centre (0 centre, ~1 corner)
    clip: np.ndarray | None = None  # how blown-out the source was (0 good .. 1 bad)
    under: np.ndarray | None = None  # how crushed the source shadows were (0 good .. 1 bad)
    ylin: np.ndarray | None = None  # source luminance in linear light, before compensation
    edge: np.ndarray | None = None  # distance to the nearest photo edge, 0 at the edge .. 1 at the centre


def warp_photo(
    al: Alignment,
    ph: Photometric,
    k: int,
    src_u8: np.ndarray,
    W: int,
    H: int,
    center_lon: float,
    box: Box,
    step: int = 8,
    interp: int = cv2.INTER_CUBIC,
    want_extras: bool = False,
    edge_margin_px: float = 1.5,
    want_edge: bool = False,
) -> Warped:
    """Resample photo k (``src_u8`` may be a reduced copy) into ``box`` of a W x H equirect.

    The exact projection is evaluated every ``step`` output pixels and bilinearly interpolated in
    between, which is accurate to well under a pixel and much cheaper.
    """
    x0, y0, w, h, full = box
    scale = src_u8.shape[1] / al.width
    G = lonlat_grid(W, H, x0, y0, w, h, step=step, center_lon=center_lon)
    gh, gw = G.shape[:2]
    u, v, ok = dirs_to_pixels(al, k, G.reshape(-1, 3))
    u, v, ok = u.reshape(gh, gw), v.reshape(gh, gw), ok.reshape(gh, gw)
    # directions behind the camera: park far away so interpolation stays invalid
    u = np.where(ok | (np.abs(u) < 1e6), u, -1e5)
    v = np.where(ok | (np.abs(v) < 1e6), v, -1e5)
    U = upsample_grid(u, step, h, w)
    V = upsample_grid(v, step, h, w)
    mu = ((U + 0.5) * scale - 0.5).astype(np.float32)
    mv = ((V + 0.5) * scale - 0.5).astype(np.float32)
    sh, sw = src_u8.shape[:2]
    m = edge_margin_px
    valid = (mu >= m) & (mu <= sw - 1 - m) & (mv >= m) & (mv <= sh - 1 - m)
    out = cv2.remap(src_u8, mu, mv, interp, borderMode=cv2.BORDER_REFLECT)
    lin = u8_to_linear(out)
    lin *= ph.devignette_map(U, V)[..., None] * ph.scale_for(k)[None, None, :]
    lin[~valid] = 0
    wp = Warped(k, x0, y0, w, h, full, lin, valid)
    if want_edge:  # feather weight for the naive blend used in comparisons
        d = np.minimum(np.minimum(U, al.width - 1 - U), np.minimum(V, al.height - 1 - V))
        wp.edge = np.where(valid, np.clip(d / (0.5 * min(al.width, al.height)), 0, 1), 0).astype(np.float32)
    if want_extras:
        r = np.sqrt(((U - al.cx) / (al.width / 2)) ** 2 + ((V - al.cy) / (al.height / 2)) ** 2) / math.sqrt(2)
        wp.radius = r.astype(np.float32)
        f = out.astype(np.float32) / 255.0
        Y = 0.114 * f[..., 0] + 0.587 * f[..., 1] + 0.299 * f[..., 2]
        over = np.clip((f.max(axis=2) - 0.93) / 0.05, 0, 1)
        under = np.clip((0.16 - Y) / 0.16, 0, 1) ** 1.5
        wp.clip = cv2.GaussianBlur(over.astype(np.float32), (0, 0), 1.5)
        wp.under = cv2.GaussianBlur(under.astype(np.float32), (0, 0), 1.5)
        y8 = np.clip(Y * 255 + 0.5, 0, 255).astype(np.uint8)
        wp.ylin = cv2.GaussianBlur(u8_to_linear(y8), (0, 0), 1.5)
        wp.ylin[~valid] = 0
    return wp
