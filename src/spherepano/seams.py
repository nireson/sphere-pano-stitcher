"""Seam finding: alpha-expansion graph cuts on a low-resolution, periodic equirect grid.

Every output pixel gets a label (which photo supplies it). The energy is

* a **data cost** per photo and pixel: prefer pixels near the photo centre (less distortion and
  vignetting), avoid blown highlights, and avoid crushed shadows when another photo recorded that
  spot clearly brighter; and
* a **smoothness cost** on every pair of neighbouring pixels with different labels: the colour
  difference of the two photos on both sides of the cut (Kwatra et al., "Graphcut Textures").
  Seams therefore run where the photos agree (open sky, uniform canopy) and avoid edges and
  moving clouds.

Each alpha-expansion move ("may these pixels switch to photo alpha?") is a binary problem solved
exactly by max-flow (Boykov, Veksler & Zabih 2001). Edge weights are scaled by the true length of
the pixel boundary on the sphere, and the canvas wraps at +-180 degrees.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import cv2
import numpy as np

from .align import Log
from .photometric import linear_to_srgb
from .warp import Warped, gather_wrap, wrap_slices

try:
    import maxflow  # PyMaxflow
except ImportError:  # pragma: no cover
    maxflow = None

INF = 1e6
SMOOTH_WEIGHT = 4.0
SMOOTH_EPS = 0.02


def _data_costs(warps: list[Warped], W: int, H: int):
    lat = math.pi / 2 - (np.arange(H) + 0.5) / H * math.pi
    area = np.cos(lat).astype(np.float32)  # pixel area on the sphere
    # Brightest raw exposure of every pixel across photos: crushed shadows only count against a
    # photo when another one recorded that spot clearly brighter.
    ymax = np.zeros((H, W), np.float32)
    for wp in warps:
        if wp.ylin is None:
            continue
        for a, b, s0, s1 in wrap_slices(wp.x0, wp.w, W):
            dst = ymax[wp.y0 : wp.y0 + wp.h, a:b]
            np.maximum(dst, wp.ylin[:, s0:s1], out=dst)

    data, cols, valids = [], [], []
    for wp in warps:
        border = 1 if wp.full else 0
        val = (
            cv2.erode(
                wp.valid.astype(np.uint8), np.ones((5, 5), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=border
            ).astype(bool)
            & wp.valid
        )
        bad = wp.clip if wp.clip is not None else np.zeros_like(wp.radius)
        if wp.under is not None and wp.ylin is not None:
            deficit = np.log2((gather_wrap(ymax, wp.y0, wp.h, wp.x0, wp.w) + 1e-4) / (wp.ylin + 1e-4))
            bad = bad + 3.0 * wp.under * np.clip((deficit - 0.7) / 1.3, 0, 1)
        cost = (0.6 * wp.radius**2 + 2.0 * bad) * area[wp.y0 : wp.y0 + wp.h, None]
        data.append(np.where(val, cost, INF).astype(np.float32))
        # perceptual colour for the seam cost: compensated radiance, softly tone mapped
        c = np.clip(wp.img, 0, 4)
        cols.append(linear_to_srgb(c / (1 + c) * 2).astype(np.float32))
        valids.append(val)
    return data, cols, valids


def find_seams(
    warps: list[Warped],
    W: int,
    H: int,
    cycles: int = 2,
    log: Log = print,
    progress: Callable[[float], None] | None = None,
    graph_cut: bool = True,
) -> np.ndarray:
    """Label map (H, W) of photo indices (-1 = no photo).

    ``graph_cut=False`` stops after the initial labelling (each pixel from the photo whose centre
    is nearest, avoiding blown highlights): the naive seams used in comparisons."""
    n = len(warps)
    vert_len = np.cos(math.pi / 2 - np.arange(1, H + 1) / H * math.pi).astype(np.float32)
    data, cols, valids = _data_costs(warps, W, H)

    # initial labelling: lowest data cost
    best = np.full((H, W), INF, np.float32)
    lab = np.full((H, W), -1, np.int32)
    for k, wp in enumerate(warps):
        for a, b, s0, s1 in wrap_slices(wp.x0, wp.w, W):
            cur = best[wp.y0 : wp.y0 + wp.h, a:b]
            d = data[k][:, s0:s1]
            better = d < cur
            cur[better] = d[better]
            lab[wp.y0 : wp.y0 + wp.h, a:b][better] = k
    lab[best >= INF] = -1
    if not graph_cut:
        return lab
    if maxflow is None:
        log("PyMaxflow not installed: using nearest-centre seams")
        return lab

    def color_of(labels: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
        """Colour of photo ``labels[i]`` at (ys[i], xs[i]); NaN where that photo has no data."""
        out = np.full((len(ys), 3), np.nan, np.float32)
        for k in np.unique(labels):
            if k < 0:
                continue
            sel = np.nonzero(labels == k)[0]
            wp = warps[k]
            ly = ys[sel] - wp.y0
            lx = (xs[sel] - wp.x0) % W
            inside = (ly >= 0) & (ly < wp.h) & (lx < wp.w)
            s2 = sel[inside]
            ok = valids[k][ly[inside], lx[inside]]
            out[s2[ok]] = cols[k][ly[inside][ok], lx[inside][ok]]
        return out

    def pair_cost(ca_p, cb_p, ca_q, cb_q):
        d1 = np.nan_to_num(np.abs(ca_p - cb_p).sum(1), nan=1.5)
        d2 = np.nan_to_num(np.abs(ca_q - cb_q).sum(1), nan=1.5)
        return SMOOTH_WEIGHT * (d1 + d2) + SMOOTH_EPS

    order = np.arange(n)
    rng = np.random.default_rng(7)
    moves = 0
    for cyc in range(cycles):
        rng.shuffle(order)
        changed_total = 0
        for alpha in order:
            moves += 1
            if progress:
                progress(moves / (cycles * n))
            changed_total += _expand(alpha, warps, data, cols, valids, lab, W, H, vert_len, color_of, pair_cost)
        log(f"seams: cycle {cyc + 1}, {changed_total:,} pixels relabelled")
        if changed_total < 0.0005 * H * W:
            break
    return remove_islands(lab, warps, valids, W, H, log)


def _expand(alpha, warps, data, cols, valids, lab, W, H, vert_len, color_of, pair_cost) -> int:
    """One alpha-expansion move. Binary variable per pixel in alpha's region: 1 = switch to alpha."""
    wp = warps[alpha]
    reg = valids[alpha]
    if not reg.any():
        return 0
    h, w = wp.h, wp.w
    ys_loc, xs_loc = np.nonzero(reg)
    gy = ys_loc + wp.y0
    gx = (xs_loc + wp.x0) % W
    node = np.full((h, w), -1, np.int64)
    node[ys_loc, xs_loc] = np.arange(len(ys_loc))
    cur = lab[gy, gx]
    N = len(ys_loc)

    d_alpha = data[alpha][ys_loc, xs_loc].astype(np.float64)
    d_cur = np.full(N, INF, np.float64)
    for k in np.unique(cur):
        if k < 0:
            continue
        sel = cur == k
        wk = warps[k]
        d_cur[sel] = data[k][gy[sel] - wk.y0, (gx[sel] - wk.x0) % W]
    u1 = d_alpha.copy()  # cost of x = 1
    u0 = np.where(cur == alpha, d_alpha, d_cur)  # cost of x = 0
    col_alpha = cols[alpha]

    ei, ej, ecap = [], [], []
    for dy, dx in ((0, 1), (1, 0)):
        ny, nx = gy + dy, (gx + dx) % W
        p_idx = np.nonzero(ny < H)[0]
        qy, qx = ny[p_idx], nx[p_idx]
        ly, lx = qy - wp.y0, (qx - wp.x0) % W
        inside = (ly >= 0) & (ly < h) & (lx < w)
        q_node = np.full(len(p_idx), -1, np.int64)
        q_node[inside] = node[ly[inside], lx[inside]]
        lp, lq = cur[p_idx], lab[qy, qx]
        wlen = np.ones(len(p_idx), np.float32) if dx == 1 else vert_len[gy[p_idx]]
        ca_p = col_alpha[ys_loc[p_idx], xs_loc[p_idx]]
        ca_q = color_of(np.full(len(p_idx), alpha), qy, qx)
        clp_p = color_of(lp, gy[p_idx], gx[p_idx])
        clp_q = color_of(lp, qy, qx)
        clq_p = color_of(lq, gy[p_idx], gx[p_idx])
        clq_q = color_of(lq, qy, qx)
        V_pq = np.where((lp == lq) | (lp < 0) | (lq < 0), 0.0, pair_cost(clp_p, clq_p, clp_q, clq_q)) * wlen
        V_pa = np.where((lp == alpha) | (lp < 0), 0.0, pair_cost(clp_p, ca_p, clp_q, ca_q)) * wlen
        V_aq = np.where((lq == alpha) | (lq < 0), 0.0, pair_cost(ca_p, clq_p, ca_q, clq_q)) * wlen

        both = q_node >= 0
        # neighbour outside alpha's region keeps its label: a unary term on p
        pb = p_idx[~both]
        np.add.at(u0, pb, V_pq[~both])
        np.add.at(u1, pb, V_aq[~both])
        # pairwise terms: E(xp, xq) with E(0,0)=A, E(0,1)=B, E(1,0)=C, E(1,1)=0, decomposed as
        # A + (C-A) xp + (0-C) xq + (B+C-A) (1-xp) xq  (submodular when B + C >= A)
        pi, qi = p_idx[both], q_node[both]
        A, B, C = V_pq[both], V_pa[both], V_aq[both]
        lin_p, lin_q = C - A, -C
        np.add.at(u1, pi, np.maximum(lin_p, 0))
        np.add.at(u0, pi, np.maximum(-lin_p, 0))
        np.add.at(u1, qi, np.maximum(lin_q, 0))
        np.add.at(u0, qi, np.maximum(-lin_q, 0))
        ei.append(pi)
        ej.append(qi)
        ecap.append(np.maximum(B + C - A, 0))

    g = maxflow.Graph[float](N, 4 * N)
    nodes = g.add_nodes(N)
    g.add_grid_tedges(np.asarray(nodes), u1, u0)  # source cap = cost if on the sink side (x = 1)
    I, J, Cp = np.concatenate(ei), np.concatenate(ej), np.concatenate(ecap)
    keep = Cp > 0
    if keep.any():
        g.add_edges(I[keep].astype(np.int32), J[keep].astype(np.int32), Cp[keep], np.zeros(int(keep.sum())))
    g.maxflow()
    seg = g.get_grid_segments(np.asarray(nodes)) & (u1 < INF / 2)
    changed = seg & (cur != alpha)
    if changed.any():
        lab[gy[changed], gx[changed]] = alpha
    return int(changed.sum())


def remove_islands(
    lab: np.ndarray, warps: list[Warped], valids: list[np.ndarray], W: int, H: int, log: Log = print
) -> np.ndarray:
    """Merge small isolated label regions into the surrounding photo when it covers them."""
    min_area = max(16, int(0.00012 * H * W))
    merged = 0
    for _ in range(2):
        changed = False
        for k in range(len(warps)):
            m = (lab == k).astype(np.uint8)
            if not m.any():
                continue
            pad = np.concatenate([m[:, -8:], m, m[:, :8]], axis=1)  # periodic in x
            num, cc, stats, _ = cv2.connectedComponentsWithStats(pad, connectivity=4)
            for c in range(1, num):
                if stats[c][4] >= min_area:
                    continue
                comp = cc[:, 8:-8] == c
                if not comp.any():
                    continue
                ring = cv2.dilate(comp.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~comp
                neigh = lab[ring]
                neigh = neigh[(neigh >= 0) & (neigh != k)]
                if neigh.size == 0:
                    continue
                cand = int(np.bincount(neigh).argmax())
                wp = warps[cand]
                ys, xs = np.nonzero(comp)
                ly, lx = ys - wp.y0, (xs - wp.x0) % W
                inside = (ly >= 0) & (ly < wp.h) & (lx < wp.w)
                if not inside.all() or not valids[cand][ly, lx].all():
                    continue
                lab[ys, xs] = cand
                merged += 1
                changed = True
        if not changed:
            break
    if merged:
        log(f"seams: merged {merged} small islands")
    return lab
