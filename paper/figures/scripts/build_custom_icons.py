"""Generate cohesive ACL top-venue flat-vector icons (4x supersampled to 512px RGBA):
1. robot_crown.png      — Cold-start robot.png upgraded with a golden crown & sparkles (Test Eval A*)
2. icon_l2_memory.png   — Clean dual episodic cards (Pass ✓ + Fail ✗) with glass magnifying lens (L2)
3. icon_l3_snowflake.png— Smooth unified-outline pastel ice-blue/lavender crystal snowflake (L3 Freeze)
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import binary_dilation, distance_transform_edt

ICONS = Path(__file__).resolve().parents[1] / "icons"
OUTLINE = (30, 41, 59, 255)  # #1E293B matching robot.png / skill_playbook.png


def _disk_struct(radius: int) -> np.ndarray:
    y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    return (x * x + y * y) <= radius * radius


def _draw_capsule(draw: ImageDraw.ImageDraw, p0, p1, r: float, fill=255):
    x0, y0 = p0
    x1, y1 = p1
    dx, dy = x1 - x0, y1 - y0
    L = float(np.hypot(dx, dy))
    if L < 1e-6:
        draw.ellipse((x0 - r, y0 - r, x0 + r, y0 + r), fill=fill)
        return
    nx, ny = -dy / L * r, dx / L * r
    poly = [(x0 + nx, y0 + ny), (x1 + nx, y1 + ny), (x1 - nx, y1 - ny), (x0 - nx, y0 - ny)]
    draw.polygon(poly, fill=fill)
    draw.ellipse((x0 - r, y0 - r, x0 + r, y0 + r), fill=fill)
    draw.ellipse((x1 - r, y1 - r, x1 + r, y1 + r), fill=fill)


def _draw_sparkle(draw: ImageDraw.ImageDraw, cx, cy, r_out, r_in, fill, outline=None, lw=0):
    pts = []
    for i in range(8):
        ang = np.deg2rad(i * 45)
        rr = r_out if i % 2 == 0 else r_in
        pts.append((cx + rr * np.cos(ang), cy + rr * np.sin(ang)))
    draw.polygon(pts, fill=fill)
    if outline and lw > 0:
        draw.line(pts + [pts[0]], fill=outline, width=lw, joint="curve")


def _crop_and_save(img: Image.Image, dst: Path, max_dim: int = 512, pad: int = 16) -> None:
    arr = np.array(img)
    ys, xs = np.where(arr[:, :, 3] > 8)
    y0, y1 = max(0, ys.min() - pad), min(arr.shape[0], ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(arr.shape[1], xs.max() + pad + 1)
    cropped = img.crop((x0, y0, x1, y1))
    cropped.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    cropped.save(dst)
    print(f"Saved {dst.name}: {cropped.size}")


def build_l3_snowflake() -> None:
    """Smooth, unified-outline ice-blue/lavender flat-vector snowflake crystal (pure snowflake)."""
    S = 1600
    cx, cy = S / 2, S / 2 + 10
    mask_im = Image.new("L", (S, S), 0)
    md = ImageDraw.Draw(mask_im)

    R = 520.0
    arm_r = 28.0
    br_r = 21.0

    # Central rounded hexagon
    hex_pts = [(cx + 126 * np.cos(np.deg2rad(90 + k * 60)),
                cy - 126 * np.sin(np.deg2rad(90 + k * 60))) for k in range(6)]
    md.polygon(hex_pts, fill=255)
    for k in range(6):
        _draw_capsule(md, hex_pts[k], hex_pts[(k + 1) % 6], 18, fill=255)

    # 6 symmetric main arms + 2 pairs of chevron branches (clean air gap between adjacent arms!)
    for k in range(6):
        ang = np.deg2rad(90 + k * 60)
        ux, uy = np.cos(ang), -np.sin(ang)
        tip = (cx + ux * R, cy + uy * R)
        _draw_capsule(md, (cx, cy), tip, arm_r, fill=255)
        tx, ty = cx + ux * (R * 0.94), cy + uy * (R * 0.94)
        md.ellipse((tx - 38, ty - 38, tx + 38, ty + 38), fill=255)

        for frac, blen in ((0.46, 138.0), (0.73, 108.0)):
            bx, by = cx + ux * (R * frac), cy + uy * (R * frac)
            for sgn in (-1, 1):
                bang = ang + sgn * np.deg2rad(48)
                ex, ey = bx + np.cos(bang) * blen, by - np.sin(bang) * blen
                _draw_capsule(md, (bx, by), (ex, ey), br_r, fill=255)

    fill_mask = np.array(mask_im) > 128
    stroke_px = 24
    outer_mask = binary_dilation(fill_mask, structure=_disk_struct(stroke_px))

    # Build RGBA canvas with soft pastel gradient inside fill_mask and unified #1E293B outline
    canvas = np.zeros((S, S, 4), dtype=np.uint8)
    yy, xx = np.mgrid[0:S, 0:S]
    t = np.clip(((xx - 260) * 0.65 + (yy - 260) * 0.75) / (S * 0.95), 0.0, 1.0)

    # Soft ice-blue (#E0F2FE) -> sky-blue (#93C5FD) -> lavender (#C4B5FD) gradient
    c0 = np.array([224, 242, 254], dtype=np.float32)
    c1 = np.array([147, 197, 253], dtype=np.float32)
    c2 = np.array([186, 170, 252], dtype=np.float32)
    rgb = np.where(
        t[:, :, None] < 0.55,
        c0 * (1 - t[:, :, None] / 0.55) + c1 * (t[:, :, None] / 0.55),
        c1 * (1 - (t[:, :, None] - 0.55) / 0.45) + c2 * ((t[:, :, None] - 0.55) / 0.45),
    )

    # Subtle glossy highlight on upper-left rim inside fill
    dist_in = distance_transform_edt(fill_mask)
    gloss = np.clip((1.0 - (xx + yy) / (S * 1.15)) * 0.45, 0.0, 0.35) * (dist_in > 12)
    rgb = np.clip(rgb * (1 - gloss[:, :, None]) + 255.0 * gloss[:, :, None], 0, 255).astype(np.uint8)

    # Paint outline first, then fill
    canvas[outer_mask] = OUTLINE
    canvas[fill_mask, :3] = rgb[fill_mask]
    canvas[fill_mask, 3] = 255

    # Crisp bright icy hexagonal jewel in center
    img = Image.fromarray(canvas, "RGBA")
    d = ImageDraw.Draw(img)
    core_pts = [(cx + 58 * np.cos(np.deg2rad(90 + k * 60)),
                 cy - 58 * np.sin(np.deg2rad(90 + k * 60))) for k in range(6)]
    d.polygon(core_pts, fill=(248, 250, 255, 255))
    d.line(core_pts + [core_pts[0]], fill=(96, 165, 250, 255), width=14)

    # Two delicate floating sparkles matching skill_playbook.png aesthetic
    _draw_sparkle(d, cx + 475, cy - 415, 72, 23, fill=(147, 197, 253, 255), outline=OUTLINE, lw=14)
    _draw_sparkle(d, cx - 455, cy + 385, 50, 16, fill=(196, 181, 253, 255), outline=OUTLINE, lw=12)

    _crop_and_save(img, ICONS / "icon_l3_snowflake.png")


def build_l2_memory() -> None:
    """Clean flat-vector dual episodic case cards (Pass ✓ + Fail ✗) + teal glass magnifying lens."""
    S = 1600
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    lw = 24

    # 1) Back card (tilted slightly right-up): Fail / Pitfall card (soft warm coral tint)
    back = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    bd = ImageDraw.Draw(back)
    bx0, by0, bx1, by1 = 560, 220, 1260, 1080
    bd.rounded_rectangle((bx0, by0, bx1, by1), radius=88, fill=(254, 242, 242, 255), outline=OUTLINE, width=lw)
    # Soft coral header strip & pill bars
    bd.rounded_rectangle((bx0 + 70, by0 + 82, bx1 - 70, by0 + 188), radius=42, fill=(252, 165, 165, 255), outline=OUTLINE, width=16)
    for row_y, rw_end in ((by0 + 275, bx1 - 110), (by0 + 370, bx1 - 210), (by0 + 465, bx1 - 150)):
        bd.rounded_rectangle((bx0 + 75, row_y, rw_end, row_y + 46), radius=23, fill=(254, 202, 202, 255))
    # Small coral cross mark on top-right
    back_rot = back.rotate(-9, resample=Image.Resampling.BICUBIC, center=(910, 680))
    img = Image.alpha_composite(img, back_rot)
    d = ImageDraw.Draw(img)

    # 2) Front card (upright left-center): Verified Pass Case card (fresh mint-white)
    fx0, fy0, fx1, fy1 = 230, 310, 1020, 1260
    # Subtle soft drop shadow onto back card
    sh = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    sd = ImageDraw.Draw(sh)
    sd.rounded_rectangle((fx0 + 28, fy0 + 28, fx1 + 28, fy1 + 28), radius=92, fill=(15, 23, 42, 28))
    sh = sh.filter(ImageFilter.GaussianBlur(14))
    img = Image.alpha_composite(img, sh)
    d = ImageDraw.Draw(img)

    # Main front card body with soft mint lower-right shading
    d.rounded_rectangle((fx0, fy0, fx1, fy1), radius=92, fill=(240, 253, 250, 255), outline=OUTLINE, width=lw)
    # Mint highlight accent strip on left side
    d.rounded_rectangle((fx0 + 58, fy0 + 76, fx0 + 114, fy1 - 76), radius=28, fill=(45, 212, 191, 255))

    # Top checkmark badge circle + title bar
    ck_cx, ck_cy, ck_r = fx0 + 250, fy0 + 215, 92
    d.ellipse((ck_cx - ck_r, ck_cy - ck_r, ck_cx + ck_r, ck_cy + ck_r),
              fill=(16, 185, 129, 255), outline=OUTLINE, width=18)
    # Crisp white checkmark inside circle
    ck_pts = [(ck_cx - 42, ck_cy + 4), (ck_cx - 10, ck_cy + 36), (ck_cx + 46, ck_cy - 32)]
    d.line(ck_pts, fill=(255, 255, 255, 255), width=26, joint="curve")

    # Structured procedure lines on front card (matching skill_playbook.png bars)
    d.rounded_rectangle((fx0 + 385, fy0 + 150, fx1 - 75, fy0 + 212), radius=31, fill=(13, 148, 136, 255), outline=OUTLINE, width=14)
    d.rounded_rectangle((fx0 + 385, fy0 + 245, fx1 - 160, fy0 + 295), radius=25, fill=(94, 234, 212, 255), outline=OUTLINE, width=12)

    bar_specs = [
        (fy0 + 405, fx1 - 85, (153, 246, 228, 255)),
        (fy0 + 510, fx1 - 155, (153, 246, 228, 255)),
        (fy0 + 615, fx1 - 240, (204, 251, 241, 255)),
        (fy0 + 720, fx1 - 310, (204, 251, 241, 255)),
    ]
    for by, rx, col in bar_specs:
        d.rounded_rectangle((fx0 + 165, by, rx, by + 56), radius=28, fill=col, outline=OUTLINE, width=13)

    # 3) Foreground sleek teal magnifying glass (bottom-right) for hybrid retrieval + gating
    mx, my = 1045, 1020
    mr_out = 215
    mr_in = 152

    # Handle (45 deg bottom-right)
    h0 = (mx + 145, my + 145)
    h1 = (mx + 335, my + 335)
    # Draw handle outline then teal fill
    _draw_capsule(d, h0, h1, 56, fill=OUTLINE)
    _draw_capsule(d, h0, h1, 34, fill=(13, 148, 136, 255))
    # Handle highlight
    _draw_capsule(d, (h0[0] + 18, h0[1] - 4), (h1[0] - 8, h1[1] - 30), 10, fill=(94, 234, 212, 255))

    # Outer ring of lens
    d.ellipse((mx - mr_out, my - mr_out, mx + mr_out, my + mr_out),
              fill=(20, 184, 166, 255), outline=OUTLINE, width=lw)
    # Inner bright glass lens
    d.ellipse((mx - mr_in, my - mr_in, mx + mr_in, my + mr_in),
              fill=(224, 242, 254, 255), outline=OUTLINE, width=18)
    # Crisp white curved glass glint inside lens
    d.arc((mx - 108, my - 108, mx + 108, my + 108), start=205, end=275, fill=(255, 255, 255, 255), width=28)
    d.ellipse((mx - 108, my - 26, mx - 80, my + 2), fill=(255, 255, 255, 255))

    # 4) Golden sparkle star top-right (clean breathing room away from back card)
    _draw_sparkle(d, 1385, 210, 80, 25, fill=(251, 191, 36, 255), outline=OUTLINE, lw=15)

    _crop_and_save(img, ICONS / "icon_l2_memory.png")


def build_robot_crown() -> None:
    """Take the exact cold-start robot.png and crown it with a matching flat-vector golden crown."""
    robot = Image.open(ICONS / "robot.png").convert("RGBA")
    rw, rh = robot.size

    # Work on high-res 4x canvas so crown lines are razor-sharp and match robot.png stroke thickness
    scale = 4
    robot_hi = robot.resize((rw * scale, rh * scale), Image.Resampling.LANCZOS)
    W, H = rw * scale, rh * scale

    # Extend top & sides generously for crown + celebratory golden sparkles
    pad_top = int(H * 0.44)
    pad_x = int(W * 0.16)
    pad_bot = int(H * 0.06)
    CW, CH = W + 2 * pad_x, H + pad_top + pad_bot

    canvas = Image.new("RGBA", (CW, CH), (0, 0, 0, 0))
    # Remove the original antenna above the robot's head dome so the crown sits cleanly on top of the head!
    arr = np.array(robot_hi)
    # Find where the head body starts (wide horizontal span > 50% of width)
    row_widths = (arr[:, :, 3] > 20).sum(axis=1)
    head_top_y = int(np.where(row_widths > W * 0.45)[0][0])
    # Clear the thin antenna above head_top_y - 4
    arr[:max(0, head_top_y - 2), :, 3] = 0
    robot_clean = Image.fromarray(arr, "RGBA")
    canvas.alpha_composite(robot_clean, (pad_x, pad_top))

    # Draw golden royal crown sitting snugly on the robot head top (slightly tilted or straight centered)
    cx = CW / 2.0
    base_y = pad_top + head_top_y + int(H * 0.032)  # gently overlaps head top contour
    crown_w = W * 0.62
    crown_h = H * 0.34
    lw = max(14, int(round(W * 0.025)))  # matches robot.png dark slate stroke width!

    # Crown silhouette polygon (5 points: bottom-left, left-peak, mid-left-valley, center-peak, mid-right-valley, right-peak, bottom-right)
    pts = [
        (cx - crown_w * 0.42, base_y),
        (cx - crown_w * 0.50, base_y - crown_h * 0.80),
        (cx - crown_w * 0.21, base_y - crown_h * 0.42),
        (cx,                  base_y - crown_h * 1.02),
        (cx + crown_w * 0.21, base_y - crown_h * 0.42),
        (cx + crown_w * 0.50, base_y - crown_h * 0.80),
        (cx + crown_w * 0.42, base_y),
    ]

    # Render crown body with warm gold gradient (bright lemon-gold left -> rich amber-gold right)
    cmask_im = Image.new("L", (CW, CH), 0)
    cmd = ImageDraw.Draw(cmask_im)
    cmd.polygon(pts, fill=255)
    # Rounded base band of crown
    band_h = crown_h * 0.24
    cmd.rounded_rectangle(
        (cx - crown_w * 0.44, base_y - band_h, cx + crown_w * 0.44, base_y + band_h * 0.25),
        radius=int(band_h * 0.45), fill=255
    )
    # Three pearl orbs on top of the three crown peaks
    orb_r = crown_w * 0.068
    peaks = [pts[1], pts[3], pts[5]]
    for px, py in peaks:
        cmd.ellipse((px - orb_r, py - orb_r * 1.15, px + orb_r, py + orb_r * 0.85), fill=255)

    cmask = np.array(cmask_im) > 128
    c_out = binary_dilation(cmask, structure=_disk_struct(lw))

    crown_rgba = np.zeros((CH, CW, 4), dtype=np.uint8)
    yy, xx = np.mgrid[0:CH, 0:CW]
    gx = np.clip((xx - (cx - crown_w * 0.5)) / max(1.0, crown_w), 0.0, 1.0)
    # Bright gold (#FDE047) -> rich warm gold (#F59E0B)
    g0 = np.array([254, 230, 96], dtype=np.float32)
    g1 = np.array([245, 166, 18], dtype=np.float32)
    gold_rgb = (g0 * (1 - gx[:, :, None]) + g1 * gx[:, :, None]).astype(np.uint8)

    crown_rgba[c_out] = OUTLINE
    crown_rgba[cmask, :3] = gold_rgb[cmask]
    crown_rgba[cmask, 3] = 255

    crown_img = Image.fromarray(crown_rgba, "RGBA")
    cd = ImageDraw.Draw(crown_img)

    # Darker gold lower rim band detail + crisp divider line
    band_top = base_y - band_h
    cd.line([(cx - crown_w * 0.42, band_top), (cx + crown_w * 0.42, band_top)], fill=OUTLINE, width=int(lw * 0.72))

    # Three tiny jewels on crown front (cyan center matching robot eyes, emerald & coral sides)
    jewel_y = base_y - band_h * 0.42
    jr = band_h * 0.34
    for jx, jcol in [
        (cx - crown_w * 0.24, (52, 211, 153, 255)),
        (cx,                  (56, 189, 248, 255)),
        (cx + crown_w * 0.24, (244, 114, 182, 255)),
    ]:
        cd.ellipse((jx - jr, jewel_y - jr, jx + jr, jewel_y + jr), fill=jcol, outline=OUTLINE, width=int(lw * 0.55))

    # Bright glint on the 3 peak orbs
    for px, py in peaks:
        cd.ellipse((px - orb_r * 0.45, py - orb_r * 0.75, px - orb_r * 0.05, py - orb_r * 0.35),
                   fill=(255, 255, 255, 230))

    # Two tiny golden sparkle stars cleanly floating beside the crown
    _draw_sparkle(cd, cx + crown_w * 0.72, base_y - crown_h * 0.96, crown_w * 0.105, crown_w * 0.034,
                  fill=(251, 191, 36, 255), outline=OUTLINE, lw=int(lw * 0.52))
    _draw_sparkle(cd, cx - crown_w * 0.68, base_y - crown_h * 0.56, crown_w * 0.078, crown_w * 0.025,
                  fill=(56, 189, 248, 255), outline=OUTLINE, lw=int(lw * 0.48))

    canvas = Image.alpha_composite(canvas, crown_img)
    _crop_and_save(canvas, ICONS / "robot_crown.png")


if __name__ == "__main__":
    build_l3_snowflake()
    build_l2_memory()
    build_robot_crown()
