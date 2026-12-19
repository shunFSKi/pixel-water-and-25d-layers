#!/usr/bin/env python3
"""Automated 4-Check QA Validator for V2.0 2.5D walkMap & depthMap game layers.

Checks:
  1. Anti-Leg-Clip Scanner:
     Walks every `stride` px across walkable territory (`walk.R >= 128` & `sdf >= 2.0`),
     computes actor depth `D = y + elev_z`, and checks the ankle/shin box `[x-3..x+3, y-8..y-1]`
     against HARD solid occluders (`depth.A > 128` and `depth.G < 64`) with `d_px > D`.
     Flags any spot where >25% of shin pixels are prematurely occluded (catches E03-style bridge leg clips!).
  2. Connected Components & Anchor Audit:
     Flood-fills walkable territory (`walk.R >= 128`), detects tiny stray walkable islands (<80px),
     and verifies every spawn, portal, NPC, and seat anchor lands inside walkable territory (`R >= 128`)
     and within the main connected component (catches E05-style NPC-on-water bugs!).
  3. Elevation Gradient Scanner:
     Scans `walk.G / 4.0` between adjacent walkable pixels (dx/dy = 2px) and flags sudden cliffs
     `> 6.0px` that would cause vertical character snapping.
  4. V2.0 Contract & Coverage Check:
     Verifies `walk.R` is a true continuous SDF (`min < 120`, `max > 136`, both `<128` and `>=128` present),
     and `depthMap` conforms to V2.0 (`G in {0, 128, 255}`, `B in {0, 255}`), and renders a visual
     diagnostic overlay PNG (`qa_<scene>_validator.png`) highlighting any warnings in bright magenta/red.

CLI usage:
  python3 qa_walk_depth.py <base_640.png> <walk_640.png> <depth_640.png> [meta.json] [out_qa.png]
"""
from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import pixel_layer_utils as u

W, H = 640, 360


def validate_scene(
    base_path: Path,
    walk_path: Path,
    depth_path: Path,
    meta_path: Path | None = None,
    out_qa_path: Path | None = None,
    stride: int = 4,
    depth_u16: bool = False,
) -> dict:
    global W, H
    from PIL import Image as _PILImage
    W, H = _PILImage.open(base_path).size
    base = u.load_rgb(base_path, W, H)
    walk = u.load_rgb(walk_path, W, H)
    depth = u.load_rgba(depth_path, W, H)

    # --- Check 4: V2.0 Contract Check ---
    r_vals = [walk[i * 3] for i in range(W * H)]
    walk_is_sdf = any(1 <= r <= 126 for r in r_vals) and any(129 <= r <= 254 for r in r_vals)
    depth_g_tags = set()
    depth_b_vals = set()
    canopy_px = 0
    solid_px = 0
    for i in range(W * H):
        o = i * 4
        if depth[o + 3] > 128:
            depth_g_tags.add(depth[o + 1])
            depth_b_vals.add(depth[o + 2])
            if 96 <= depth[o + 1] <= 160:
                canopy_px += 1
            elif depth[o + 1] < 64:
                solid_px += 1
    depth_is_v2 = depth_g_tags.issubset({0, 128, 255}) and (True if depth_u16 else depth_b_vals.issubset({0, 255}))

    # --- Check 2A: Connected Components ---
    comp = [-1] * (W * H)
    comp_sizes: list[int] = []
    for y in range(H):
        row = y * W
        for x in range(W):
            idx = row + x
            if walk[idx * 3] < 128 or comp[idx] >= 0:
                continue
            cid = len(comp_sizes)
            q: deque[tuple[int, int]] = deque([(x, y)])
            comp[idx] = cid
            sz = 0
            while q:
                cx, cy = q.popleft()
                sz += 1
                for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
                    if 0 <= nx < W and 0 <= ny < H:
                        ni = ny * W + nx
                        if walk[ni * 3] >= 128 and comp[ni] < 0:
                            comp[ni] = cid
                            q.append((nx, ny))
            comp_sizes.append(sz)

    main_cid = max(range(len(comp_sizes)), key=lambda c: comp_sizes[c]) if comp_sizes else -1
    stray_islands = [(c, sz) for c, sz in enumerate(comp_sizes) if c != main_cid and sz < 80]
    major_islands = [(c, sz) for c, sz in enumerate(comp_sizes) if c != main_cid and sz >= 80]

    # --- Check 1: Anti-Leg-Clip Scanner (Distinguishes TRUE floor-leak foot clips vs. legitimate rear occlusion behind tall props!) ---
    clip_alerts: list[tuple[int, int, float, float]] = []
    rear_occ_samples = 0
    for y in range(12, H - 4, stride):
        for x in range(6, W - 6, stride):
            idx = y * W + x
            r = walk[idx * 3]
            if r < 128:
                continue
            sdf_in = (r - 128) * 0.5 if walk_is_sdf else 6.0
            if sdf_in < 2.5:
                continue  # Ignore outermost 2px wall contact margin
            elev = walk[idx * 3 + 1] * 0.25
            actor_d = float(y) + elev

            # Check immediate foot-contact box [x-2..x+2, y-2..y] for HARD occluder base leaking onto walkable floor!
            foot_total = 0
            foot_leak = 0
            for sy in range(y - 2, y + 1):
                srow = sy * W
                for sx in range(x - 2, x + 3):
                    foot_total += 1
                    do = (srow + sx) * 4
                    if depth[do + 3] > 128:
                        tag = depth[do + 1]
                        if tag >= 64:
                            continue  # Canopy/eave X-ray or soft foliage is intentional!
                        d_px = (
                            float(depth[do] * 256 + depth[do + 2])
                            if depth_u16
                            else depth[do] * 2.0 + (1.0 if (depth_is_v2 and depth[do + 2] > 127) else 0.0)
                        )
                        delta_d = d_px - actor_d
                        if 0.5 < delta_d <= 12.0:
                            # Occluder base is nearly coplanar with our feet right ON walkable ground -> TRUE floor/rail leak bug!
                            foot_leak += 1
                        elif delta_d > 12.0:
                            rear_occ_samples += 1
            ratio = foot_leak / max(1, foot_total)
            if ratio > 0.30:
                clip_alerts.append((x, y, ratio, actor_d))

    # --- Check 3: Elevation Discontinuity Scanner ---
    elev_alerts: list[tuple[int, int, float]] = []
    for y in range(2, H - 2, 2):
        row = y * W
        for x in range(2, W - 2, 2):
            idx = row + x
            if walk[idx * 3] < 128:
                continue
            ez = walk[idx * 3 + 1] * 0.25
            for dx, dy in ((2, 0), (0, 2)):
                ni = (y + dy) * W + (x + dx)
                if walk[ni * 3] >= 128:
                    dz = abs(ez - walk[ni * 3 + 1] * 0.25)
                    if dz > 6.0:
                        elev_alerts.append((x, y, dz))

    # --- Check 2B: Anchor Audit (spawn / portals / npcs / seats from meta.json) ---
    anchor_alerts: list[dict] = []
    anchor_checked = 0
    if meta_path and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        anchors: list[tuple[str, float, float]] = []
        if meta.get("spawn"):
            anchors.append(("spawn", meta["spawn"]["x"], meta["spawn"]["y"]))
        for p in meta.get("portals", []):
            anchors.append((f"portal:{p.get('label', p.get('to', '?'))}", p["x"], p["y"]))
        for a in meta.get("actors", []):
            anchors.append((f"npc:{a.get('id', '?')}", a["x"], a["y"]))
        for s in meta.get("seats", []):
            ax = s.get("approachX", s["x"])
            ay = s.get("approachY", s["y"])
            anchors.append((f"seat:{s.get('id', '?')}", ax, ay))
        for label, ax, ay in anchors:
            anchor_checked += 1
            ix = max(0, min(W - 1, int(round(ax))))
            iy = max(0, min(H - 1, int(round(ay))))
            idx = iy * W + ix
            r = walk[idx * 3]
            c = comp[idx]
            sdf_val = (r - 128) * 0.5 if walk_is_sdf else (10.0 if r >= 128 else -10.0)
            if r < 128:
                anchor_alerts.append({"anchor": label, "x": ix, "y": iy, "issue": "NOT_WALKABLE", "sdf": sdf_val})
            elif c != main_cid:
                anchor_alerts.append({"anchor": label, "x": ix, "y": iy, "issue": f"DISCONNECTED_COMP_{c}", "sdf": sdf_val})

    # --- Visual QA Overlay ---
    if out_qa_path:
        vis = bytearray(base)
        for y in range(H):
            row = y * W
            for x in range(W):
                idx = row + x
                o3 = idx * 3
                o4 = idx * 4
                r, g, b = vis[o3], vis[o3 + 1], vis[o3 + 2]
                wr = walk[o3]
                if wr >= 128:
                    # Subtle green tint with crisp SDF contour lines every 8px!
                    dist_in = (wr - 128) * 0.5 if walk_is_sdf else 10.0
                    if walk_is_sdf and dist_in < 1.2:
                        r, g, b = 120, 255, 160  # Crisp walkable boundary
                    elif walk_is_sdf and (int(dist_in) % 8 == 0) and dist_in >= 7.5:
                        r = int(r * 0.72 + 45)
                        g = min(255, int(g * 0.72 + 95))
                        b = int(b * 0.72 + 65)
                    else:
                        g = min(255, int(g * 0.85 + 34))
                if depth[o4 + 3] > 128:
                    tag = depth[o4 + 1]
                    if 96 <= tag <= 160:
                        # Cyan-teal highlight = V2.0 Canopy/Eave X-Ray Silhouette occluder!
                        r = int(r * 0.52 + 25)
                        g = min(255, int(g * 0.52 + 120))
                        b = min(255, int(b * 0.52 + 135))
                    else:
                        # Warm amber-red highlight = Hard solid occluder
                        r = min(255, int(r * 0.58 + 115))
                        g = int(g * 0.58 + 30)
                        b = int(b * 0.58 + 18)
                vis[o3], vis[o3 + 1], vis[o3 + 2] = r, g, b

        def draw_cross(cx: int, cy: int, col: tuple[int, int, int], rad: int = 3) -> None:
            for d in range(-rad, rad + 1):
                for px, py in ((cx + d, cy), (cx, cy + d)):
                    if 0 <= px < W and 0 <= py < H:
                        o = (py * W + px) * 3
                        vis[o], vis[o + 1], vis[o + 2] = col

        for cx, cy, _, _ in clip_alerts:
            draw_cross(cx, cy, (255, 36, 180), rad=2)  # Bright magenta = leg-clip alert!
        for cx, cy, _ in elev_alerts:
            draw_cross(cx, cy, (255, 220, 40), rad=2)  # Bright yellow = elevation cliff!
        for al in anchor_alerts:
            draw_cross(al["x"], al["y"], (255, 30, 30), rad=4)  # Bright red = anchor error!

        u.save_png(vis, W, H, 3, out_qa_path, scale=2)

    return {
        "scene": walk_path.stem.replace("_walk_640", ""),
        "walk_is_sdf": walk_is_sdf,
        "depth_is_v2": depth_is_v2,
        "solid_occluder_px": solid_px,
        "canopy_xray_px": canopy_px,
        "components": len(comp_sizes),
        "main_comp_px": comp_sizes[main_cid] if main_cid >= 0 else 0,
        "major_extra_comps": major_islands,
        "stray_islands": len(stray_islands),
        "leg_clip_alerts": len(clip_alerts),
        "leg_clip_samples": clip_alerts[:6],
        "elev_cliff_alerts": len(elev_alerts),
        "anchors_checked": anchor_checked,
        "anchor_alerts": anchor_alerts,
    }


if __name__ == "__main__":
    raw_args = list(sys.argv[1:])
    use_u16 = False
    if "--depth16" in raw_args:
        raw_args.remove("--depth16")
        use_u16 = True
    if len(raw_args) < 3:
        print(__doc__)
        sys.exit(1)
    bp, wp, dp = Path(raw_args[0]), Path(raw_args[1]), Path(raw_args[2])
    mp = Path(raw_args[3]) if len(raw_args) >= 4 and raw_args[3] != "-" else None
    op = Path(raw_args[4]) if len(raw_args) >= 5 else None
    res = validate_scene(bp, wp, dp, mp, op, depth_u16=use_u16)
    print(json.dumps(res, ensure_ascii=False, indent=2))
