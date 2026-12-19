#!/usr/bin/env python3
"""Reusable zero-PIL/FreeType toolkit for Witchbrook-grade pixel water & 2.5D scene layers.

Library functions:
  - load_rgb / save_png (via ImageMagick `magick` raw RGB/RGBA piping)
  - point_in_poly / in_ellipse / rgb_at / bayer2
  - edt_2d (crash-proof guarded Felzenszwalb O(W*H) Euclidean Distance Transform)
  - flood_bg_extract / close_mask (1px-accurate perimeter flood-fill occluder extraction)
  - render_water_frame / save_4frame_qa_strip (exact offline Python mirror of pixel_water_25d.gdshader)
  - render_grid_overlay (64x36 coordinate reference sheet for scene geography audits)

CLI usage:
  python3 pixel_layer_utils.py grid <src_640.png> <out_grid.png> [scale=2]
  python3 pixel_layer_utils.py qa-water <base_clean_640.png> <water_640.png> <out_4frames.png> [crop_x0 crop_y0 crop_x1 crop_y1]
"""
from __future__ import annotations

from collections import deque
import math
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Callable

DEFAULT_W, DEFAULT_H = 640, 360

# Default mountain/creek/waterfall palette
FOAM_HI = (232, 246, 245)
FOAM_MID = (184, 224, 220)
AQUA_STRM = (132, 194, 190)
AQUA_DEEP = (86, 154, 158)

# Default coastal ocean/swash palette
SEA_FOAM_HI = (224, 240, 236)
SEA_FOAM_MID = (188, 222, 214)
AQUA_SWSH = (128, 186, 170)
CAUST_HI = (146, 202, 186)
CAUST_SPK = (202, 232, 226)
WET_SAND = (204, 170, 120)
WET_SAND2 = (224, 192, 140)


def _magick_bin() -> str:
    found = shutil.which("magick")
    if found:
        return found
    for cand in ("/opt/homebrew/bin/magick", "/usr/local/bin/magick"):
        if Path(cand).exists():
            return cand
    raise RuntimeError("ImageMagick `magick` binary not found in PATH.")


def load_rgb(path: Path | str, w: int = DEFAULT_W, h: int = DEFAULT_H) -> bytearray:
    try:
        raw = subprocess.check_output([_magick_bin(), str(path), "-depth", "8", "rgb:-"])
    except RuntimeError:
        from PIL import Image
        im = Image.open(path).convert("RGB")
        if im.size != (w, h):
            raise ValueError(f"{path}: expected {w}x{h} RGB, got {im.size}")
        return bytearray(im.tobytes())
    expected = w * h * 3
    if len(raw) != expected:
        raise ValueError(f"{path}: expected {w}x{h} RGB ({expected} bytes), got {len(raw)}")
    return bytearray(raw)


def load_rgba(path: Path | str, w: int = DEFAULT_W, h: int = DEFAULT_H) -> bytearray:
    try:
        raw = subprocess.check_output([_magick_bin(), str(path), "-depth", "8", "rgba:-"])
    except RuntimeError:
        from PIL import Image
        im = Image.open(path).convert("RGBA")
        if im.size != (w, h):
            raise ValueError(f"{path}: expected {w}x{h} RGBA, got {im.size}")
        return bytearray(im.tobytes())
    expected = w * h * 4
    if len(raw) != expected:
        raise ValueError(f"{path}: expected {w}x{h} RGBA ({expected} bytes), got {len(raw)}")
    return bytearray(raw)


def encode_walk_sdf(walk_rgb: bytearray, w: int = DEFAULT_W, h: int = DEFAULT_H) -> bytearray:
    """Upgrade walkMap R channel from binary (0/255) to V2.0 Signed Distance Field (0.5px precision).

    Contract (100% backwards-compatible with R >= 128 walkable check):
      R >= 128 -> walkable, dist_in  = (R - 128) * 0.5 px (0.0 .. 63.5px inside walkable)
      R <  128 -> blocked,  dist_out = (128 - R) * 0.5 px (0.5 .. 64.0px inside obstacle)
      G        -> elev_z * 4 (preserved bit-for-bit)
      B        -> surface material ID (preserved bit-for-bit)
    """
    n = w * h
    walkable = [walk_rgb[i * 3] >= 128 for i in range(n)]
    blocked = [not v for v in walkable]
    dist_in = edt_2d(blocked, w=w, h=h, max_dist=63.5)
    dist_out = edt_2d(walkable, w=w, h=h, max_dist=64.0)
    out = bytearray(walk_rgb)
    for i in range(n):
        if walkable[i]:
            r = 128 + int(round(dist_in[i] * 2.0))
            out[i * 3] = 255 if r > 255 else (128 if r < 128 else r)
        else:
            r = 128 - int(round(dist_out[i] * 2.0))
            out[i * 3] = 0 if r < 0 else (127 if r > 127 else r)
    return out


def encode_depth_v2(
    depth_rgba: bytearray,
    canopy_mask: list[bool] | None = None,
    soft_mask: list[bool] | None = None,
    exact_depth: list[float] | None = None,
    w: int = DEFAULT_W,
    h: int = DEFAULT_H,
) -> bytearray:
    """Upgrade depthMap RGBA to V2.0 Contract (1px precision + G-channel occluder material tag).

    Contract:
      R = floor(D / 2)               (0..255 coarse depth, backwards-compatible)
      G = 0   -> hard solid occluder (walls, stone rails, pillars, props -> full discard)
          128 -> overhead canopy/eave (tall trees, pavilion roofs -> 2x2 Bayer player X-ray silhouette)
          255 -> soft ankle foliage  (reeds, knee-high bushes)
      B = (floor(D) & 1) * 255       (1px exact parity bit -> true_D = R*2 + (B>127 ? 1 : 0))
      A = 255 occluder / 0 walkable floor
    """
    out = bytearray(depth_rgba)
    n = w * h
    for i in range(n):
        o = i * 4
        if out[o + 3] <= 128:
            out[o] = out[o + 1] = out[o + 2] = out[o + 3] = 0
            continue
        if exact_depth is not None and exact_depth[i] > 0.0:
            d_int = max(1, min(511, int(round(exact_depth[i]))))
        else:
            # Preserve existing depth value (255 -> 511 always-in-front foreground)
            r_old = out[o]
            b_old = out[o + 2]
            if r_old >= 255:
                d_int = 511
            else:
                # If already V2 (B is 0 or 255 and differs from R), preserve parity
                parity = 1 if (b_old == 255 and r_old != 255) else 0
                d_int = min(510, r_old * 2 + parity)
        out[o] = min(255, d_int >> 1)
        if canopy_mask is not None and canopy_mask[i]:
            out[o + 1] = 128
        elif soft_mask is not None and soft_mask[i]:
            out[o + 1] = 255
        else:
            out[o + 1] = 0
        out[o + 2] = 255 if (d_int & 1) else 0
        out[o + 3] = 255
    return out


def encode_depth16(
    depth_rgba: bytearray,
    exact_depth: list[float],
    canopy_mask: list[bool] | None = None,
    soft_mask: list[bool] | None = None,
    w: int = DEFAULT_W,
    h: int = DEFAULT_H,
) -> bytearray:
    """Encode depthMap RGBA using V2.1 uint16 Depth16 (supports >510px canvases like 960x540 / 1280x720).

    Contract:
      R = (d_int >> 8) & 0xFF   (high byte of depth D)
      G = 0   -> hard solid occluder
          128 -> overhead canopy/eave (2x2 Bayer player X-ray)
          255 -> soft ankle foliage
      B = d_int & 0xFF          (low byte of depth D; true_D = R * 256 + B)
      A = 255 occluder / 0 walkable floor
    """
    out = bytearray(depth_rgba)
    n = w * h
    for i in range(n):
        o = i * 4
        if out[o + 3] <= 128:
            out[o] = out[o + 1] = out[o + 2] = out[o + 3] = 0
            continue
        d_int = max(0, min(65535, int(round(exact_depth[i]))))
        out[o] = (d_int >> 8) & 0xFF
        if canopy_mask is not None and canopy_mask[i]:
            out[o + 1] = 128
        elif soft_mask is not None and soft_mask[i]:
            out[o + 1] = 255
        else:
            out[o + 1] = 0
        out[o + 2] = d_int & 0xFF
        out[o + 3] = 255
    return out


def _rdp_simplify(pts: list[tuple[float, float]], eps: float) -> list[tuple[float, float]]:
    if len(pts) <= 3:
        return pts
    ax, ay = pts[0]
    bx, by = pts[-1]
    dx, dy = bx - ax, by - ay
    denom = math.hypot(dx, dy)
    max_d = -1.0
    idx = 0
    for i in range(1, len(pts) - 1):
        px, py = pts[i]
        d = math.hypot(px - ax, py - ay) if denom < 1e-6 else abs(dy * px - dx * py + bx * ay - by * ax) / denom
        if d > max_d:
            max_d = d
            idx = i
    if max_d > eps:
        left = _rdp_simplify(pts[: idx + 1], eps)
        right = _rdp_simplify(pts[idx:], eps)
        return left[:-1] + right
    return [pts[0], pts[-1]]


def extract_walk_polygons(
    walk_rgb: bytearray,
    cell: int = 4,
    eps: float = 2.5,
    min_area: float = 120.0,
    w: int = DEFAULT_W,
    h: int = DEFAULT_H,
) -> list[list[list[int]]]:
    """Extract simplified walkable boundary loops (outer & hole polygons) for Godot 4 NavigationPolygon / CollisionPolygon2D."""
    gw, gh = w // cell, h // cell
    grid = [[False] * gw for _ in range(gh)]
    for gy in range(gh):
        sy = min(h - 1, gy * cell + cell // 2)
        row = sy * w
        for gx in range(gw):
            sx = min(w - 1, gx * cell + cell // 2)
            if walk_rgb[(row + sx) * 3] >= 128:
                grid[gy][gx] = True

    # Collect directed boundary edges around occupied grid cells (CCW outer, CW holes)
    edges: dict[tuple[int, int], list[tuple[int, int]]] = {}

    def add_edge(p0: tuple[int, int], p1: tuple[int, int]) -> None:
        edges.setdefault(p0, []).append(p1)

    for gy in range(gh):
        for gx in range(gw):
            if not grid[gy][gx]:
                continue
            if gy == 0 or not grid[gy - 1][gx]:
                add_edge((gx, gy), (gx + 1, gy))
            if gx == gw - 1 or not grid[gy][gx + 1]:
                add_edge((gx + 1, gy), (gx + 1, gy + 1))
            if gy == gh - 1 or not grid[gy + 1][gx]:
                add_edge((gx + 1, gy + 1), (gx, gy + 1))
            if gx == 0 or not grid[gy][gx - 1]:
                add_edge((gx, gy + 1), (gx, gy))

    loops: list[list[list[int]]] = []
    while edges:
        start = next(iter(edges))
        nxt = edges[start].pop()
        if not edges[start]:
            del edges[start]
        loop = [start, nxt]
        cur = nxt
        guard = 0
        while cur != start and cur in edges and guard < 20000:
            guard += 1
            cands = edges[cur]
            nx = cands.pop()
            if not cands:
                del edges[cur]
            loop.append(nx)
            cur = nx
        if len(loop) < 4:
            continue
        pts = [(p[0] * cell, p[1] * cell) for p in loop[:-1]]
        # Signed shoelace area
        area = 0.0
        for i in range(len(pts)):
            x1, y1 = pts[i]
            x2, y2 = pts[(i + 1) % len(pts)]
            area += x1 * y2 - x2 * y1
        if abs(area) * 0.5 < min_area:
            continue
        # Simplify closed loop by splitting at farthest vertex
        simp = _rdp_simplify(pts + [pts[0]], eps)[:-1]
        if len(simp) >= 3:
            loops.append([[int(round(px)), int(round(py))] for px, py in simp])
    return loops


def save_png(buf: bytes | bytearray, w: int, h: int, channels: int, out_path: Path | str, scale: int = 1) -> None:
    try:
        magick = _magick_bin()
    except RuntimeError:
        from PIL import Image
        mode = "RGBA" if channels == 4 else "RGB"
        im = Image.frombytes(mode, (w, h), bytes(buf))
        if scale > 1:
            im = im.resize((w * scale, h * scale), Image.Resampling.NEAREST)
        im.save(out_path)
        return
    fmt = "rgba:-" if channels == 4 else "rgb:-"
    cmd = [magick, "-size", f"{w}x{h}", "-depth", "8", fmt]
    if scale > 1:
        cmd += ["-filter", "Point", "-resize", f"{w * scale}x{h * scale}!"]
    cmd.append(str(out_path))
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    p.communicate(bytes(buf))
    if p.returncode != 0:
        raise RuntimeError(f"Failed saving {out_path} (exit {p.returncode})")


def rgb_at(img: bytearray, x: int, y: int, w: int = DEFAULT_W) -> tuple[int, int, int]:
    i = (y * w + x) * 3
    return img[i], img[i + 1], img[i + 2]


def bayer2(x: int, y: int) -> float:
    ix = x & 1
    iy = y & 1
    if iy == 0:
        return 0.0 if ix == 0 else 0.5
    return 0.75 if ix == 0 else 0.25


def px_hash(x: int, y: int) -> float:
    p3x = (x * 0.1031) % 1.0
    p3y = (y * 0.1031) % 1.0
    p3z = (x * 0.1031) % 1.0
    d = p3x * (p3y + 33.33) + p3y * (p3z + 33.33) + p3z * (p3x + 33.33)
    p3x += d
    p3y += d
    p3z += d
    return ((p3x + p3y) * p3z) % 1.0


def point_in_poly(x: float, y: float, poly: list[tuple[float, float]]) -> bool:
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-9) + xi):
            inside = not inside
        j = i
    return inside


def in_ellipse(x: float, y: float, cx: float, cy: float, rx: float, ry: float) -> bool:
    return ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 <= 1.0


def edt_2d(seed_mask: list[bool], w: int = DEFAULT_W, h: int = DEFAULT_H, max_dist: float = 64.0) -> list[float]:
    """Guarded Felzenszwalb 2D Euclidean Distance Transform (safe on empty rows/all-False masks)."""
    INF = 1e9
    g = [INF] * (w * h)
    for x in range(w):
        d = INF
        for y in range(h):
            idx = y * w + x
            d = 0.0 if seed_mask[idx] else min(INF, d + 1.0)
            g[idx] = d * d if d < 1e4 else INF
        d = INF
        for y in range(h - 1, -1, -1):
            idx = y * w + x
            d = 0.0 if seed_mask[idx] else min(INF, d + 1.0)
            d2 = d * d if d < 1e4 else INF
            if d2 < g[idx]:
                g[idx] = d2

    out = [max_dist] * (w * h)
    v = [0] * w
    z = [0.0] * (w + 1)
    for y in range(h):
        row = y * w
        k = -1
        for q in range(w):
            fq = g[row + q]
            if fq >= INF * 0.5:
                continue
            if k < 0:
                k = 0
                v[0] = q
                z[0] = -1e18
                z[1] = 1e18
                continue
            while True:
                r = v[k]
                s = ((fq + q * q) - (g[row + r] + r * r)) / (2.0 * (q - r))
                if s <= z[k]:
                    k -= 1
                    if k < 0:
                        k = 0
                        v[0] = q
                        z[0] = -1e18
                        z[1] = 1e18
                        break
                else:
                    k += 1
                    v[k] = q
                    z[k] = s
                    z[k + 1] = 1e18
                    break
        if k < 0:
            continue
        p = 0
        for q in range(w):
            while z[p + 1] < q:
                p += 1
            r = v[p]
            out[row + q] = min(max_dist, math.sqrt((q - r) * (q - r) + g[row + r]))
    return out


def flood_bg_extract(
    img: bytearray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    bg_fn: Callable[[int, int, int], bool],
    w: int = DEFAULT_W,
    h: int = DEFAULT_H,
) -> list[bool]:
    """Flood-fill floor/background from outer box perimeter, returning 1px-crisp foreground mask."""
    x0 = max(0, x0)
    y0 = max(0, y0)
    x1 = min(w, x1)
    y1 = min(h, y1)
    bw = x1 - x0
    bh = y1 - y0
    is_bg = [False] * (bw * bh)
    q: deque[tuple[int, int]] = deque()

    def try_seed(lx: int, ly: int) -> None:
        idx = ly * bw + lx
        if is_bg[idx]:
            return
        r, g, b = rgb_at(img, x0 + lx, y0 + ly, w)
        if bg_fn(r, g, b):
            is_bg[idx] = True
            q.append((lx, ly))

    for lx in range(bw):
        try_seed(lx, 0)
        try_seed(lx, bh - 1)
    for ly in range(bh):
        try_seed(0, ly)
        try_seed(bw - 1, ly)

    while q:
        cx, cy = q.popleft()
        for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
            if 0 <= nx < bw and 0 <= ny < bh:
                try_seed(nx, ny)

    fg = [False] * (w * h)
    for ly in range(bh):
        row_out = (y0 + ly) * w + x0
        row_in = ly * bw
        for lx in range(bw):
            if not is_bg[row_in + lx]:
                fg[row_out + lx] = True
    return fg


def close_mask(mask: list[bool], x0: int, y0: int, x1: int, y1: int, w: int = DEFAULT_W, h: int = DEFAULT_H) -> list[bool]:
    """1px morphological closing inside [x0..x1, y0..y1] to seal single-pixel pinholes."""
    d = mask[:]
    for y in range(max(1, y0), min(h - 1, y1)):
        row = y * w
        for x in range(max(1, x0), min(w - 1, x1)):
            idx = row + x
            if not mask[idx]:
                if mask[idx - 1] or mask[idx + 1] or mask[idx - w] or mask[idx + w]:
                    d[idx] = True
    out = d[:]
    for y in range(max(1, y0), min(h - 1, y1)):
        row = y * w
        for x in range(max(1, x0), min(w - 1, x1)):
            idx = row + x
            if d[idx] and not mask[idx]:
                if not (d[idx - 1] and d[idx + 1] and d[idx - w] and d[idx + w]):
                    out[idx] = False
    return out


def render_water_frame(
    clean_base: bytearray,
    water_map: bytearray,
    t_sec: float,
    w: int = DEFAULT_W,
    h: int = DEFAULT_H,
    calm_fps: float = 7.0,
    fast_fps: float = 9.0,
    coast_tangent: tuple[float, float] = (0.8944, -0.4472),
    creek_flow_dir: tuple[float, float] = (-0.8944, 0.4472),
    rapid_flow_dir: tuple[float, float] = (0.65, 0.76),
) -> bytearray:
    """Exact CPU mirror of shaders/pixel_water_25d.gdshader for offline 4-frame QA."""
    out = bytearray(clean_base)
    t7 = math.floor(t_sec * calm_fps) / calm_fps
    t9 = math.floor(t_sec * fast_fps) / fast_fps
    t3 = math.floor(t_sec * 3.0) / 3.0  # Ultra-serene 3-FPS Mirror Pond cadence!

    ct_len = math.hypot(*coast_tangent) or 1.0
    ctx, cty = coast_tangent[0] / ct_len, coast_tangent[1] / ct_len
    cnx, cny = -cty, ctx

    cf_len = math.hypot(*creek_flow_dir) or 1.0
    cfx, cfy = creek_flow_dir[0] / cf_len, creek_flow_dir[1] / cf_len
    cbx, cby = cfy, -cfx

    rf_len = math.hypot(*rapid_flow_dir) or 1.0
    rfx, rfy = rapid_flow_dir[0] / rf_len, rapid_flow_dir[1] / rf_len
    rpx, rpy = rfy, -rfx

    for y in range(h):
        row = y * w
        for x in range(w):
            i = (row + x) * 3
            wt = water_map[i]
            if wt < 16:
                continue
            bay = bayer2(x, y)
            col: tuple[int, int, int] | None = None

            if wt >= 240:
                h_above = water_map[i + 1] * 0.4
                edge_d = water_map[i + 2] * 0.25
                y_fast = y - math.floor(t9 * 48.0)
                y_mid = y - math.floor(t9 * 30.0)
                y_slow = y - math.floor(t9 * 18.0)
                jet1 = math.sin(x * 0.72 + math.sin(x * 0.19) * 1.4) * 0.55 + math.sin(y_fast * 0.11 + x * 0.37) * 0.45
                jet2 = math.sin(x * 0.44 + 1.7) * 0.50 + math.sin(y_mid * 0.085 - x * 0.21) * 0.50
                droplet = math.sin(x * 1.15 + y_fast * 0.24) * math.cos(x * 0.63 - y_slow * 0.16)
                splash_wob = math.sin(x * 0.32 + t9 * 6.5) * 2.3 + math.cos(x * 0.78 - t9 * 8.5) * 1.3
                if h_above < 6.5 + splash_wob:
                    col = FOAM_HI if (h_above < 3.6 + splash_wob * 0.65 or droplet > 0.12) else FOAM_MID
                elif edge_d < 1.7 and (jet2 > -0.10 or droplet > 0.20):
                    col = FOAM_HI if jet1 > 0.25 else FOAM_MID
                elif jet1 > 0.52 or (jet1 > 0.28 and droplet > 0.35):
                    col = FOAM_HI
                elif jet2 > 0.22 or (jet1 > 0.05 and bay < 0.5):
                    col = FOAM_MID
                elif jet2 > -0.28 + bay * 0.35:
                    col = AQUA_STRM
                else:
                    col = AQUA_DEEP

            elif wt >= 210:
                u_rap = x * rfx + y * rfy - math.floor(t9 * 32.0)
                v_rap = x * rpx + y * rpy
                f1 = math.sin(u_rap * 0.18 + math.sin(v_rap * 0.42) * 1.6) * 0.55 + math.cos(v_rap * 0.68 - u_rap * 0.12) * 0.45
                f2 = math.sin(x * 0.62 + y * 0.55 - t9 * 10.0) * math.cos(x * 0.48 - y * 0.72)
                if f1 > 0.35 or (f1 > 0.05 and f2 > 0.25):
                    col = FOAM_HI if (f1 > 0.62 or f2 > 0.48) else FOAM_MID
                elif f1 > -0.15 + bay * 0.35:
                    col = AQUA_STRM
                else:
                    col = AQUA_DEEP

            elif 80 <= wt <= 150:
                is_creek = wt >= 112
                sdf = (water_map[i + 1] - 64.0) * 0.5
                plunge_d = water_map[i + 2] * 0.25
                u_flow = (x * cfx + y * cfy) if is_creek else (-x * 0.6 + y * 0.8)
                v_bank = (x * cbx + y * cby) if is_creek else (x * 0.8 + y * 0.6)
                ring1 = 3.0 + ((t7 * 0.75) % 1.0) * 14.0
                ring2 = 3.0 + ((t7 * 0.75 + 0.5) % 1.0) * 14.0
                wob = math.sin(x * 0.24 + y * 0.18 + t7 * 5.0) * 2.2
                shore_ring = 1.4 + ((t7 * 0.40 + u_flow * 0.014) % 1.0) * 3.2
                edge_mod = math.sin(u_flow * 0.24 - t7 * 2.8) * 0.65 + math.cos(v_bank * 0.31 + t7 * 1.6) * 0.35

                is_calm_lake = (not is_creek) and plunge_d >= 52.0
                if is_calm_lake:
                    # === ARCHETYPE 5: MIRROR POND (3-FPS Zen glass surface, zero surging waves!) ===
                    br, bg, bb = clean_base[i], clean_base[i + 1], clean_base[i + 2]
                    edge_pond = math.sin(x * 0.22 - t3 * 1.1) * 0.6 + math.cos(y * 0.28 + t3 * 0.8) * 0.4
                    if sdf < 1.25 and edge_pond > 0.68:
                        col = (min(255, br + 18), min(255, bg + 24), min(255, bb + 22))
                    else:
                        if sdf > 2.8:
                            ly = y * 0.68 + math.sin(x * 0.055 + t3 * 0.45) * 1.15
                            lx = x * 0.11 - t3 * 0.65 + math.sin(y * 0.21) * 1.4
                            cg = math.sin(ly) * (0.5 + 0.5 * math.sin(lx)) * math.cos(x * 0.042 - y * 0.075 + t3 * 0.35)
                            if cg > 0.945:
                                if cg > 0.978 and px_hash(x, y) > 0.55:
                                    col = (min(255, br + 44), min(255, bg + 54), min(255, bb + 50))
                                else:
                                    col = (min(255, br + 20), min(255, bg + 28), min(255, bb + 25))
                        if col is None:
                            # 92% motionless glass mirror; gentle 3-FPS +/-1px shimmer only on dark piling/bank reflections or rare breeze band
                            is_refl = (1.2 <= sdf < 18.0) and ((br + bg + bb) < 260)
                            breeze = math.sin(y * 0.34 - t3 * 0.95 + math.sin(x * 0.06 + t3 * 0.3) * 1.6)
                            dx = 0
                            if is_refl:
                                dx = 1 if breeze > 0.78 else (-1 if breeze < -0.82 else 0)
                            elif sdf >= 3.0 and breeze > 0.92:
                                dx = 1
                            if dx != 0:
                                sx = max(0, min(w - 1, x + dx))
                                si = (row + sx) * 3
                                if water_map[si] == wt:
                                    col = (clean_base[si], clean_base[si + 1], clean_base[si + 2])
                elif (not is_creek) and plunge_d < 4.5 + wob * 0.6:
                    col = FOAM_HI if plunge_d < 2.5 + wob * 0.4 else FOAM_MID
                elif (not is_creek) and plunge_d < 22.0 and (abs(plunge_d - ring1) < 1.05 or abs(plunge_d - ring2) < 0.95) and math.sin(x * 0.35 + y * 0.25) > -0.15:
                    col = FOAM_MID if plunge_d < 13.0 else AQUA_STRM
                elif sdf < 1.15 and edge_mod > 0.18:
                    col = FOAM_MID if ((not is_creek) and edge_mod > 0.55) else AQUA_STRM
                elif abs(sdf - shore_ring) < 0.60 and sdf < 4.5 and edge_mod > 0.38:
                    col = AQUA_STRM
                else:
                    if is_creek and sdf > 2.2:
                        s_v = v_bank * 0.52 + math.sin(u_flow * 0.06 - t7 * 1.4) * 1.2
                        s_u = u_flow * 0.12 - t7 * 2.8 + math.sin(v_bank * 0.20) * 1.5
                        sv = math.sin(s_v) * (0.55 + 0.45 * math.sin(s_u))
                        if sv > 0.87:
                            col = FOAM_MID if sv > 0.94 else AQUA_STRM
                    elif (not is_creek) and sdf > 3.0:
                        if math.sin(plunge_d * 0.55 - t7 * 3.2) * math.cos(x * 0.14 + y * 0.12) > 0.84:
                            col = AQUA_STRM
                    if col is None:
                        rip = (
                            math.sin(u_flow * 0.26 - t7 * 4.2 + math.sin(v_bank * 0.18) * 1.6)
                            if is_creek
                            else math.sin(plunge_d * 0.45 - t7 * 3.8 + x * 0.08)
                        )
                        dx = (-1 if rip > 0.58 else (1 if rip < -0.58 else 0)) if is_creek else (1 if rip > 0.62 else (-1 if rip < -0.62 else 0))
                        sx = max(0, min(w - 1, x + dx))
                        si = (row + sx) * 3
                        if water_map[si] == wt:
                            col = (clean_base[si], clean_base[si + 1], clean_base[si + 2])

            else:
                sdf = (water_map[i + 1] - 64.0) * 0.5
                obs_d = water_map[i + 2] * 0.25
                u = x * ctx + y * cty
                v_perp = x * cnx + y * cny
                wiggle = math.sin(u * 0.048 + t7 * 0.85) * 2.1 + math.sin(u * 0.125 - t7 * 0.55) * 1.05
                raw_phase = (t7 * 0.21 + math.sin(u * 0.018) * 0.07) % 1.0
                if raw_phase < 0.38:
                    s = raw_phase / 0.38
                    surge = 1.0 - (1.0 - s) * (1.0 - s)
                elif raw_phase < 0.50:
                    surge = 1.0 - (raw_phase - 0.38) * 0.4
                else:
                    s = (raw_phase - 0.50) / 0.50
                    surge = 0.95 * (1.0 - s * s * (3.0 - 2.0 * s))
                edge_sdf = 2.5 - surge * 9.7 + wiggle
                wet_edge = -8.0 + wiggle * 0.65
                p2 = (t7 * 0.21 + 0.48 + math.sin(u * 0.024) * 0.06) % 1.0
                crest2_sdf = 34.0 - p2 * 33.0 + wiggle * 1.15
                p3 = (t7 * 0.21 + 0.14 + math.sin(u * 0.020) * 0.05) % 1.0
                crest3_sdf = 68.0 - p3 * 44.0 + wiggle * 1.3
                lace_val = (
                    math.sin((x + math.floor(t7 * 2.5)) * 0.42 + y * 0.28)
                    + math.cos(x * 0.26 - (y + math.floor(t7 * 2.0)) * 0.48)
                ) * 0.5

                if wt < 64:
                    if sdf >= edge_sdf:
                        db = sdf - edge_sdf
                        if db < 1.85:
                            col = SEA_FOAM_HI
                        elif db < 3.6 and lace_val > -0.1 + bay * 0.5:
                            col = SEA_FOAM_MID
                        elif db < 5.2 and lace_val > 0.38:
                            col = SEA_FOAM_HI
                        else:
                            col = AQUA_SWSH
                    elif sdf >= wet_edge:
                        dry_t = (edge_sdf - sdf) / max(1.0, edge_sdf - wet_edge)
                        if dry_t < 0.55 + bay * 0.22:
                            col = WET_SAND
                        elif dry_t < 0.85 + bay * 0.18:
                            col = WET_SAND2
                else:
                    dist_edge = sdf - edge_sdf
                    d2 = abs(sdf - crest2_sdf)
                    ring_r = 1.4 + ((t7 * 0.45 + u * 0.012) % 1.0) * 4.2
                    if dist_edge < 0.0:
                        col = WET_SAND
                    elif dist_edge < 1.9:
                        col = SEA_FOAM_HI
                    elif dist_edge < 5.5 and lace_val > 0.15 + (dist_edge - 1.9) * 0.12:
                        col = SEA_FOAM_HI if lace_val > 0.48 else SEA_FOAM_MID
                    elif 0.12 < p2 < 0.96 and d2 < 2.1 and ((d2 < 1.15 and lace_val > -0.35) or lace_val > 0.08):
                        col = SEA_FOAM_HI if (d2 < 1.15 and lace_val > -0.35) else SEA_FOAM_MID
                    elif p2 > 0.25 and 0.0 < (sdf - crest2_sdf) < 5.5 and lace_val > 0.45:
                        col = SEA_FOAM_MID
                    elif obs_d < 6.5 and (obs_d < 1.35 or (abs(obs_d - ring_r) < 0.85 and lace_val > -0.10)):
                        col = SEA_FOAM_HI if obs_d < 1.6 else SEA_FOAM_MID
                    elif abs(sdf - crest3_sdf) < 1.15 and lace_val > 0.28:
                        col = CAUST_SPK if lace_val > 0.52 else CAUST_HI
                    else:
                        wave_u = u * 0.085 + math.sin(v_perp * 0.16) * 1.3
                        wave_v = v_perp * 0.48 - t7 * 1.55 + math.sin(u * 0.05) * 1.15
                        w_crest = math.sin(wave_v) * (0.52 + 0.48 * math.sin(wave_u + math.sin(wave_v * 0.35)))
                        w_crest2 = math.sin(v_perp * 0.29 - t7 * 1.05 + u * 0.025) * math.cos(u * 0.068 - t7 * 0.35)
                        if sdf > 5.0 and (w_crest > 0.86 or w_crest2 > 0.82):
                            col = CAUST_SPK if (w_crest > 0.94 and px_hash(x, y) > 0.45) else CAUST_HI
                        else:
                            rip = math.sin(y * 0.32 + t7 * 3.2 + x * 0.07)
                            dx = 1 if rip > 0.55 else (-1 if rip < -0.55 else 0)
                            sx = max(0, min(w - 1, x + dx))
                            si = (row + sx) * 3
                            if 160 <= water_map[si] <= 205:
                                col = (clean_base[si], clean_base[si + 1], clean_base[si + 2])

            if col is not None:
                out[i], out[i + 1], out[i + 2] = col
    return out


def save_4frame_qa_strip(
    clean_base: bytearray,
    water_map: bytearray,
    out_path: Path | str,
    times: tuple[float, float, float, float] = (0.0, 0.5, 1.0, 1.5),
    crop: tuple[int, int, int, int] = (0, 0, DEFAULT_W, DEFAULT_H),
    w: int = DEFAULT_W,
    h: int = DEFAULT_H,
    scale: int = 2,
    **shader_kwargs,
) -> None:
    """Render 2x2 animated QA filmstrip across 4 timestamps and save at crisp nearest-neighbor scale."""
    x0, y0, x1, y1 = crop
    cw, ch = x1 - x0, y1 - y0
    gap = 4
    out_w, out_h = cw * 2 + gap, ch * 2 + gap
    canvas = bytearray([20, 26, 35] * (out_w * out_h))
    frames = [render_water_frame(clean_base, water_map, t, w=w, h=h, **shader_kwargs) for t in times]
    positions = [(0, 0), (cw + gap, 0), (0, ch + gap), (cw + gap, ch + gap)]
    for fr, (ox, oy) in zip(frames, positions):
        for ly in range(ch):
            src_off = ((y0 + ly) * w + x0) * 3
            dst_off = ((oy + ly) * out_w + ox) * 3
            canvas[dst_off : dst_off + cw * 3] = fr[src_off : src_off + cw * 3]
    save_png(canvas, out_w, out_h, 3, out_path, scale=scale)


def render_grid_overlay(src_path: Path | str, out_path: Path | str, scale: int = 2, w: int = DEFAULT_W, h: int = DEFAULT_H) -> None:
    """Draw a crisp 64x36 coordinate grid over a 640x360 scene for accurate polygon/zone mapping."""
    img = load_rgb(src_path, w=w, h=h)
    for x in range(0, w, 64):
        for y in range(h):
            i = (y * w + x) * 3
            img[i], img[i + 1], img[i + 2] = 255, 230, 80
    for y in range(0, h, 36):
        for x in range(w):
            i = (y * w + x) * 3
            img[i], img[i + 1], img[i + 2] = 255, 230, 80
    save_png(img, w, h, 3, out_path, scale=scale)


def _cli() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    cmd = sys.argv[1]
    if cmd == "grid":
        src, out = sys.argv[2], sys.argv[3]
        sc = int(sys.argv[4]) if len(sys.argv) > 4 else 2
        render_grid_overlay(src, out, scale=sc)
        print(f"Saved coordinate grid -> {out}")
    elif cmd == "qa-water":
        base_p, water_p, out_p = sys.argv[2], sys.argv[3], sys.argv[4]
        crop = tuple(int(v) for v in sys.argv[5:9]) if len(sys.argv) >= 9 else (0, 0, DEFAULT_W, DEFAULT_H)
        base = load_rgb(base_p)
        wm = load_rgb(water_p)
        save_4frame_qa_strip(base, wm, out_p, crop=crop)
        print(f"Saved 2x2 4-frame water QA -> {out_p}")
    else:
        print(f"Unknown command: {cmd}")
        sys.exit(2)


if __name__ == "__main__":
    _cli()
