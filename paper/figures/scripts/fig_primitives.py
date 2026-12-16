"""Reusable top-venue (ACL/NeurIPS) vector drawing primitives & icon helpers for LayerEvo figures."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Polygon, Wedge
from matplotlib.offsetbox import OffsetImage, AnnotationBbox

ICONS_DIR = Path(__file__).resolve().parents[1] / "icons"
OUT_DIR = Path(__file__).resolve().parents[1] / "out"

# Refined low-saturation ACL 2026 palette (ReMe / SAGE / SEARL inspired)
C = {
    "ink": "#0f172a",
    "slate": "#334155",
    "muted": "#64748b",
    "line": "#cbd5e1",
    "shadow": "#e2e8f0",
    "white": "#ffffff",
    # Cold-start / neutral
    "neu_bg": "#f8fafc",
    "neu_bd": "#cbd5e1",
    "neu_ac": "#334155",
    # Case bank (sky cyan)
    "cb_bg": "#f0f9ff",
    "cb_bd": "#7dd3fc",
    "cb_ac": "#0284c7",
    "cb_pill": "#e0f2fe",
    # L1 Static Skill (royal blue)
    "l1_bg": "#eff6ff",
    "l1_bd": "#93c5fd",
    "l1_ac": "#2563eb",
    "l1_pill": "#dbeafe",
    # L2 Dynamic Memory (teal)
    "l2_bg": "#f0fdfa",
    "l2_bd": "#5eead4",
    "l2_ac": "#0d9488",
    "l2_pill": "#ccfbf1",
    # L3 Multi-Turn RL (violet)
    "l3_bg": "#f5f3ff",
    "l3_bd": "#c4b5fd",
    "l3_ac": "#7c3aed",
    "l3_pill": "#ede9fe",
    # Eval (emerald)
    "ev_bg": "#ecfdf5",
    "ev_bd": "#6ee7b7",
    "ev_ac": "#059669",
    "ev_pill": "#d1fae5",
    # Pass / Fail / Contrast / Warn
    "pass_bg": "#ecfdf5",
    "pass_bd": "#6ee7b7",
    "pass_ac": "#059669",
    "fail_bg": "#fef2f2",
    "fail_bd": "#fca5a5",
    "fail_ac": "#dc2626",
    "con_bg": "#eff6ff",
    "con_bd": "#93c5fd",
    "con_ac": "#2563eb",
    "iso_ac": "#e11d48",
    "iso_bg": "#fff1f2",
    "iso_bd": "#fda4af",
    "amber_ac": "#d97706",
    "amber_bg": "#fffbeb",
    "amber_bd": "#fcd34d",
}


def setup_fonts(lang: str = "en") -> None:
    for font_path in (OUT_DIR.parent / "fonts").glob("figure_zh_*.ttf"):
        font_manager.fontManager.addfont(font_path)
    if lang == "zh":
        plt.rcParams.update({
            "font.family": "sans-serif",
            "font.sans-serif": ["LayerEvo Figure", "Noto Sans CJK SC", "DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.unicode_minus": False,
        })
    else:
        plt.rcParams.update({
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "axes.unicode_minus": False,
        })


def card(ax, x, y, w, h, *, fc="#ffffff", ec="#cbd5e1", lw=1.2, ls="-", r=0.015,
         shadow=False, shadow_dx=0.003, shadow_dy=-0.006, zorder=2, alpha=1.0):
    if shadow:
        sh = FancyBboxPatch(
            (x + shadow_dx, y + shadow_dy), w, h,
            boxstyle=f"round,pad=0.0,rounding_size={r}",
            facecolor="#cbd5e1", edgecolor="none", alpha=0.28, zorder=zorder - 0.2
        )
        ax.add_patch(sh)
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder, alpha=alpha
    )
    ax.add_patch(p)
    return p


def pill(ax, x, y, w, h, text, *, fc="#eff6ff", ec="#93c5fd", tc="#1d4ed8",
         fs=8.5, fw="bold", lw=1.0, r=None, zorder=5):
    rr = r if r is not None else min(w, h) * 0.45
    card(ax, x, y, w, h, fc=fc, ec=ec, lw=lw, r=rr, zorder=zorder)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, fontweight=fw, color=tc, zorder=zorder + 1)


def badge_header(ax, x, y, badge_text, title, *, badge_fc, badge_tc="#ffffff",
                 title_tc="#0f172a", badge_w=0.030, badge_h=0.044, fs_badge=8.5,
                 fs_title=10.5, gap=0.009, zorder=5):
    """ACL top-venue light header: small colored number/layer pill + clean dark title."""
    card(ax, x, y - badge_h / 2, badge_w, badge_h, fc=badge_fc, ec="none", lw=0,
         r=badge_h * 0.38, zorder=zorder)
    ax.text(x + badge_w / 2, y, badge_text, ha="center", va="center",
            fontsize=fs_badge, fontweight="bold", color=badge_tc, zorder=zorder + 1)
    ax.text(x + badge_w + gap, y, title, ha="left", va="center",
            fontsize=fs_title, fontweight="bold", color=title_tc, zorder=zorder + 1)


def arrow(ax, p1, p2, *, color="#475569", lw=1.8, ls="-", rad=0.0,
          ms=13.0, style="-|>,head_length=0.52,head_width=0.30", zorder=6, alpha=1.0, shrinkA=2.0, shrinkB=2.0):
    arr = FancyArrowPatch(
        p1, p2,
        arrowstyle=style,
        mutation_scale=ms,
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        zorder=zorder, alpha=alpha, shrinkA=shrinkA, shrinkB=shrinkB,
    )
    ax.add_patch(arr)
    return arr


def place_icon(ax, name: str, cx: float, cy: float, *, zoom: float = 0.085, zorder: int = 6):
    """Place a clean transparent PNG icon centered at (cx, cy) in axes coordinates."""
    path = ICONS_DIR / name
    im = Image.open(path).convert("RGBA")
    oi = OffsetImage(im, zoom=zoom, resample=True)
    ab = AnnotationBbox(oi, (cx, cy), frameon=False, pad=0.0, xycoords="data", zorder=zorder)
    ax.add_artist(ab)
    return ab


def ortho_arrow(ax, points: list[tuple[float, float]], *, color="#475569", lw=1.9, ls="-",
                ms=12.5, zorder=6, alpha=1.0, shrinkA=2.0, shrinkB=2.0):
    """Draw a crisp orthogonal straight polyline ending with a straight arrowhead (zero curves)."""
    if len(points) >= 3:
        xs = [p[0] for p in points[:-1]]
        ys = [p[1] for p in points[:-1]]
        ax.plot(xs, ys, color=color, lw=lw, ls=ls, solid_capstyle="round",
                solid_joinstyle="round", zorder=zorder, alpha=alpha)
    return arrow(ax, points[-2], points[-1], color=color, lw=lw, ls=ls, rad=0.0, ms=ms, zorder=zorder, alpha=alpha, shrinkA=shrinkA, shrinkB=shrinkB)


def draw_rollout_fan(ax, x0, y_mid, x1, y_span, *, n_pass=4, n_fail=4, straight=False, zorder=5):
    """Draw a crisp 1 -> N=8 rollout fan diagram with green (pass) and red (fail) nodes."""
    n = n_pass + n_fail
    ys = np.linspace(y_mid + y_span / 2, y_mid - y_span / 2, n)
    # Root dot
    ax.scatter([x0], [y_mid], s=42, color=C["ink"], zorder=zorder + 2)
    for i, ty in enumerate(ys):
        is_pass = i < n_pass
        col = C["pass_ac"] if is_pass else C["fail_ac"]
        if straight:
            ax.plot([x0, x1], [y_mid, ty], color=col, lw=1.6, alpha=0.90, zorder=zorder)
        else:
            t = np.linspace(0, 1, 24)
            xc = (1 - t)**3 * x0 + 3 * (1 - t)**2 * t * (x0 + (x1 - x0) * 0.45) + \
                 3 * (1 - t) * t**2 * (x0 + (x1 - x0) * 0.55) + t**3 * x1
            yc = (1 - t)**3 * y_mid + 3 * (1 - t)**2 * t * y_mid + \
                 3 * (1 - t) * t**2 * ty + t**3 * ty
            ax.plot(xc, yc, color=col, lw=1.55, alpha=0.88, zorder=zorder)
        ax.scatter([x1], [ty], s=30, color=col, edgecolors="white", linewidths=0.7, zorder=zorder + 2)


def draw_case_stack(ax, x, y, w, h, *, zorder=5):
    """Draw a clean minimalist stacked-card graphic representing structured cases (Proc/Pitfall/Contrast)."""
    accents = [C["con_ac"], C["fail_ac"], C["pass_ac"]]
    bg_cols = ["#eff6ff", "#fef2f2", "#ecfdf5"]
    offsets = [(0.007, 0.016), (0.0035, 0.008), (0.0, 0.0)]
    cw, ch = w - 0.008, h - 0.016
    for idx, ((dx, dy), ac, bg) in enumerate(zip(offsets, accents, bg_cols)):
        z = zorder + idx * 0.4
        card(ax, x + dx, y + dy, cw, ch, fc="white", ec="#cbd5e1", lw=0.95, r=0.008, zorder=z)
        # Left accent strip
        card(ax, x + dx + 0.003, y + dy + 0.006, 0.0045, ch - 0.012, fc=ac, ec="none", lw=0, r=0.002, zorder=z + 0.1)
        # Skeleton bars inside front card
        if idx == 2:
            bar_w = [0.68, 0.82, 0.54]
            bar_c = [ac, "#94a3b8", "#cbd5e1"]
            for bi, (bw, bc) in enumerate(zip(bar_w, bar_c)):
                by = y + dy + ch - 0.020 - bi * (ch - 0.032) / 2.2
                card(ax, x + dx + 0.013, by, (cw - 0.022) * bw, 0.007, fc=bc, ec="none", lw=0, r=0.003, zorder=z + 0.2)


def draw_grpo_curve(ax, x, y, w, h, *, zorder=5):
    """Draw a crisp mini reward-density / GRPO learning curve graphic."""
    card(ax, x, y, w, h, fc="white", ec=C["l3_bd"], lw=0.95, r=0.009, zorder=zorder)
    px0, px1 = x + w * 0.14, x + w * 0.90
    py0, py1 = y + h * 0.20, y + h * 0.84
    # Axes
    ax.plot([px0, px0, px1], [py1, py0, py0], color="#94a3b8", lw=1.0, zorder=zorder + 1)
    # Smooth rising curve (reward ascent)
    xs = np.linspace(px0, px1, 40)
    t = np.linspace(0, 1, 40)
    ys = py0 + (py1 - py0) * (0.12 + 0.82 * (1 / (1 + np.exp(-6.5 * (t - 0.48)))) + 0.04 * np.sin(t * 10))
    ax.fill_between(xs, py0, ys, color=C["l3_ac"], alpha=0.14, zorder=zorder + 1)
    ax.plot(xs, ys, color=C["l3_ac"], lw=2.0, zorder=zorder + 2)
    ax.scatter([xs[-1]], [ys[-1]], s=28, color=C["ev_ac"], edgecolors="white", lw=0.8, zorder=zorder + 3)


def draw_grpo_bars(ax, x, y, w, h, *, zorder=5):
    """Draw a crisp mini GRPO group-relative advantage bar chart (8 rollouts: 5 pass, 3 fail)."""
    card(ax, x, y, w, h, fc="white", ec=C["l3_bd"], lw=0.95, r=0.009, zorder=zorder)
    mid_y = y + h * 0.46
    ax.plot([x + w * 0.08, x + w * 0.92], [mid_y, mid_y], color="#94a3b8", lw=0.9, ls="--", zorder=zorder + 1)
    vals = [0.34, 0.28, -0.26, 0.32, -0.22, 0.36, -0.28, 0.30]
    n = len(vals)
    bw = (w * 0.78) / n * 0.68
    xs = np.linspace(x + w * 0.13, x + w * 0.87, n)
    for bx, v in zip(xs, vals):
        col = C["pass_ac"] if v > 0 else C["fail_ac"]
        bh = abs(v) * h
        by = mid_y if v > 0 else mid_y - bh
        card(ax, bx - bw / 2, by, bw, bh, fc=col, ec="none", lw=0, r=0.002, alpha=0.85, zorder=zorder + 2)


def draw_rrf_mini(ax, x, y, w, h, *, zorder=5):
    """Draw a crisp mini Dense + BM25 -> RRF -> Gate graphic."""
    card(ax, x, y, w, h, fc="white", ec=C["l2_bd"], lw=0.95, r=0.009, zorder=zorder)
    # Two small input bars (Dense + BM25) converging into RRF bar
    ly_top = y + h * 0.68
    ly_bot = y + h * 0.30
    lx0 = x + w * 0.08
    lx1 = x + w * 0.42
    card(ax, lx0, ly_top - h * 0.11, lx1 - lx0, h * 0.22, fc=C["cb_pill"], ec=C["cb_bd"], lw=0.8, r=0.004, zorder=zorder + 1)
    card(ax, lx0, ly_bot - h * 0.11, lx1 - lx0, h * 0.22, fc=C["l1_pill"], ec=C["l1_bd"], lw=0.8, r=0.004, zorder=zorder + 1)
    ax.text((lx0 + lx1) / 2, ly_top, "Dense", ha="center", va="center", fontsize=6.8, fontweight="bold", color=C["cb_ac"], zorder=zorder + 2)
    ax.text((lx0 + lx1) / 2, ly_bot, "BM25", ha="center", va="center", fontsize=6.8, fontweight="bold", color=C["l1_ac"], zorder=zorder + 2)

    rx0, rx1 = x + w * 0.58, x + w * 0.92
    card(ax, rx0, y + h * 0.24, rx1 - rx0, h * 0.52, fc=C["l2_pill"], ec=C["l2_ac"], lw=1.0, r=0.005, zorder=zorder + 1)
    ax.text((rx0 + rx1) / 2, y + h * 0.59, "RRF", ha="center", va="center", fontsize=7.5, fontweight="bold", color=C["l2_ac"], zorder=zorder + 2)
    ax.text((rx0 + rx1) / 2, y + h * 0.38, "1✓ + 1×", ha="center", va="center", fontsize=6.9, fontweight="bold", color=C["slate"], zorder=zorder + 2)

    arrow(ax, (lx1 + 0.002, ly_top), (rx0 - 0.002, y + h * 0.56), color=C["l2_ac"], lw=1.2, ms=8.5, zorder=zorder + 2)
    arrow(ax, (lx1 + 0.002, ly_bot), (rx0 - 0.002, y + h * 0.44), color=C["l2_ac"], lw=1.2, ms=8.5, zorder=zorder + 2)


def draw_snowflake_icon(ax, cx: float, cy: float, *, radius_y: float = 0.068,
                        fig_aspect: float = 14.0 / 5.55, zorder: int = 6):
    """Draw a crisp, top-venue flat-vector snowflake icon (pure snowflake, no padlock)."""
    rx = radius_y / fig_aspect
    ry = radius_y

    # Soft pastel ice-blue circular halo behind the crystal
    t = np.linspace(0, 2 * np.pi, 72)
    halo_x = cx + rx * 1.12 * np.cos(t)
    halo_y = cy + ry * 1.12 * np.sin(t)
    ax.fill(halo_x, halo_y, facecolor="#e0f2fe", edgecolor="#93c5fd", lw=1.0, alpha=0.72, zorder=zorder)

    # Outer crisp dark-slate outline pass + inner ice-blue/indigo fill pass for flat-vector look
    def _draw_arms(color, lw_main, lw_branch, z):
        for k in range(6):
            ang = np.deg2rad(90 + k * 60)
            ux, uy = np.cos(ang), np.sin(ang)
            # Main spoke
            ax.plot([cx, cx + ux * rx * 0.92], [cy, cy + uy * ry * 0.92],
                    color=color, lw=lw_main, solid_capstyle="round", zorder=z)
            # Two pairs of symmetric chevron branches along each arm
            for frac, blen in ((0.44, 0.30), (0.72, 0.23)):
                bx = cx + ux * rx * frac
                by = cy + uy * ry * frac
                for sign in (-1, 1):
                    bang = ang + sign * np.deg2rad(50)
                    ax.plot([bx, bx + np.cos(bang) * rx * blen],
                            [by, by + np.sin(bang) * ry * blen],
                            color=color, lw=lw_branch, solid_capstyle="round", zorder=z)

    _draw_arms("#1e293b", 4.6, 3.6, zorder + 1)
    _draw_arms("#60a5fa", 2.5, 1.9, zorder + 2)
    _draw_arms("#eff6ff", 0.9, 0.7, zorder + 3)

    # Center hexagonal crystal jewel
    hex_ang = np.deg2rad(90 + np.arange(6) * 60)
    hx = cx + rx * 0.24 * np.cos(hex_ang)
    hy = cy + ry * 0.24 * np.sin(hex_ang)
    ax.add_patch(Polygon(np.column_stack([hx, hy]), closed=True,
                         facecolor="#dbeafe", edgecolor="#1e293b", lw=1.35, zorder=zorder + 4))
    # Tiny diamond tips at the 6 arm ends
    for k in range(6):
        ang = np.deg2rad(90 + k * 60)
        tx = cx + np.cos(ang) * rx * 0.92
        ty = cy + np.sin(ang) * ry * 0.92
        ax.scatter([tx], [ty], s=14, facecolor="#eff6ff", edgecolor="#1e293b", linewidths=0.9, zorder=zorder + 4)


def save_fig(fig, stem: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png", "svg"):
        fig.savefig(OUT_DIR / f"{stem}.{ext}", bbox_inches="tight", pad_inches=0.04, dpi=300)
    svg = OUT_DIR / f"{stem}.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    plt.close(fig)
    print(f"Saved {stem}.{{pdf,png,svg}}")
