#!/usr/bin/env python3
"""Generate clean, vector-icon, PPT-editable bilingual architecture figures (Fig 1).

Outputs:
  paper/figures/out/fig1_architecture.pptx       (English, native editable shapes)
  paper/figures/out/fig1_architecture_zh.pptx    (Chinese, native editable shapes)
  plus 1:1 rendered PDF & 300-DPI PNG via LibreOffice + pdftoppm.
"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.oxml import parse_xml
from pptx.util import Inches, Pt

REPO = Path(__file__).resolve().parents[3]
OUT_DIR = REPO / 'paper' / 'figures' / 'out'
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Slide size: 13.333 x 6.2 in (crisp academic wide aspect ratio)
SLIDE_W = 13.333
SLIDE_H = 6.20

# Palette (NeurIPS / ACL refined academic tones)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
C_INK = RGBColor(0x0F, 0x17, 0x2A)
C_MUTED = RGBColor(0x47, 0x55, 0x69)

C_SLATE_DARK = RGBColor(0x33, 0x41, 0x55)
C_SLATE_BG = RGBColor(0xF8, 0xFA, 0xFC)
C_SLATE_BD = RGBColor(0xCB, 0xD5, 0xE1)

C_SKY_DARK = RGBColor(0x03, 0x69, 0xA1)
C_SKY_BG = RGBColor(0xF0, 0xF9, 0xFF)
C_SKY_BD = RGBColor(0x7D, 0xD3, 0xFC)

C_BLUE_DARK = RGBColor(0x1D, 0x4E, 0xD8)
C_BLUE_BG = RGBColor(0xEF, 0xF6, 0xFF)
C_BLUE_BD = RGBColor(0x93, 0xC5, 0xFD)

C_TEAL_DARK = RGBColor(0x0F, 0x76, 0x6E)
C_TEAL_BG = RGBColor(0xF0, 0xFD, 0xFA)
C_TEAL_BD = RGBColor(0x5E, 0xEA, 0xD4)

C_PURP_DARK = RGBColor(0x6D, 0x28, 0xD9)
C_PURP_BG = RGBColor(0xF5, 0xF3, 0xFF)
C_PURP_BD = RGBColor(0xC4, 0xB5, 0xFD)

C_GREEN_DARK = RGBColor(0x04, 0x78, 0x57)
C_GREEN_BG = RGBColor(0xEC, 0xFD, 0xF5)
C_GREEN_BD = RGBColor(0x6E, 0xE7, 0xB7)

C_RED_DARK = RGBColor(0xB9, 0x1C, 0x1C)
C_RED_BG = RGBColor(0xFE, 0xF2, 0xF2)
C_RED_BD = RGBColor(0xFC, 0xA5, 0xA5)

C_AMBER_DARK = RGBColor(0xB4, 0x53, 0x09)
C_AMBER_BG = RGBColor(0xFF, 0xFB, 0xEB)


TEXT = {
    'en': {
        'font': 'DejaVu Sans',
        'title': 'LayerEvo: Experience-Bank-Centered Hierarchical Self-Evolution  A = (S, M, θ)',
        'col0_hdr': '0. Cold-Start',
        'agent_title': 'Initial Agent A₀',
        'agent_sub': 'S₀ = ∅,  M₀ = ∅\nQwen3.5-4B (θ₀)',
        'split_title': 'Dataset Split',
        'split_evo': 'D_evo',
        'split_test': 'D_test',
        'split_note': 'No Val Split · Plug-and-Play Env',
        'roll_title': 'Online Rollouts',
        'roll_n': 'N = 8 / task',
        'roll_pass': '✓ Pass (r=1)',
        'roll_fail': '✕ Fail (r=0)',
        'col1_hdr': '1. Case Bank (D_mem)',
        'refl_title': '3-Way Reflection',
        'refl_pass_k': '✓ Pass',
        'refl_pass_v': 'Reusable steps',
        'refl_fail_k': '✕ Fail',
        'refl_fail_v': 'Error & cause',
        'refl_both_k': '⇄ Both',
        'refl_both_v': 'Contrastive diff',
        'kb_title': 'Case Schema (D_evo)',
        'schema': [
            ('task_id', 'key (upsert)'),
            ('procedure', 'verified steps'),
            ('pitfalls', 'error & cause'),
            ('diff', 'pass vs. fail'),
        ],
        'idx_badge': 'Index: Dense + BM25',
        'l1_hdr': 'L1 · Static Skill (S)',
        'l1_bullets': [
            '• Cross-task skill distillation',
            '• Auto-summary on long ctx',
        ],
        'l1_out_sub': 'Static Skill',
        'l2_hdr': 'L2 · Dynamic Memory (M)',
        'l2_bullets': [
            '• RRF recall (1 pass + 1 fail)',
            '• Per-turn · Gate (cos ≥ τ)',
        ],
        'l2_out_sub': 'Dynamic Mem.',
        'l3_hdr': 'L3 · Parametric RL (θ → θ*)',
        'l3_bullets': [
            '• Freeze (S*, M*) in training',
            '• Multi-round GRPO on D_evo',
        ],
        'l3_out_sub': 'GRPO Wts.',
        'arr_distill': 'distill',
        'arr_traces': 'traces',
        'arr_retrieve': 'retrieve',
        'arr_freeze': 'freeze (S*, M*)',
        'iso_label': 'ISOLATED',
        'col3_hdr': 'Test Evaluation',
        'frozen_title': 'Frozen Agent',
        'frozen_eq': 'A* = (S*, M*, θ*)',
        'test_title': 'Test Split D_test',
        'test_sub': '6 Benchmarks · One-Shot',
        'bmk': [
            ('ALFWorld', '134'),
            ('Spreadsheet', '280'),
            ('OfficeQA', '172'),
            ('DocVQA', '374'),
            ('LiveMath', '125'),
            ('SearchQA', '1.4k'),
        ],
    },
    'zh': {
        'font': 'Noto Sans CJK SC',
        'title': 'LayerEvo：以共享经验库为中枢的三层智能体自进化  A = (S, M, θ)',
        'col0_hdr': '0. 冷启动',
        'agent_title': '初始智能体 A₀',
        'agent_sub': 'S₀ = ∅,  M₀ = ∅\nQwen3.5-4B (θ₀)',
        'split_title': '数据集划分',
        'split_evo': '演化集 D_evo',
        'split_test': '测试集 D_test',
        'split_note': '无验证集 · 即插即用环境',
        'roll_title': '在线轨迹采样 (D_evo)',
        'roll_n': 'N = 8 次/题',
        'roll_pass': '✓ 成功 (r=1)',
        'roll_fail': '✕ 失败 (r=0)',
        'col1_hdr': '1. 共享经验库  D_mem',
        'refl_title': '三分支反思',
        'refl_pass_k': '✓ 仅成功',
        'refl_pass_v': '提炼复用流程',
        'refl_fail_k': '✕ 仅失败',
        'refl_fail_v': '记录错因',
        'refl_both_k': '⇄ 成败共存',
        'refl_both_v': '正负对比归因',
        'kb_title': '知识库 Schema (仅演化集)',
        'schema': [
            ('task_id', '主键去重'),
            ('procedure', '验证成功流程'),
            ('pitfalls', '明确错因'),
            ('diff', '正负对比结论'),
        ],
        'idx_badge': '索引：Dense + BM25（排除同题）',
        'l1_hdr': 'L1 · 静态技能 (S)',
        'l1_bullets': [
            '• 从 D_mem 跨任务提炼技能',
            '• 上下文过长自动摘要总结',
        ],
        'l1_out_sub': '静态技能',
        'l2_hdr': 'L2 · 动态记忆 (M)',
        'l2_bullets': [
            '• RRF 混合召回（1 正 + 1 负）',
            '• 逐轮重检 · 语义门控过滤',
        ],
        'l2_out_sub': '动态记忆',
        'l3_hdr': 'L3 · 参数巩固 (θ → θ*)',
        'l3_bullets': [
            '• 严格冻结 (S*, M*)',
            '• 演化集多轮 GRPO 内化',
        ],
        'l3_out_sub': '巩固权重',
        'arr_distill': '技能提炼',
        'arr_traces': '轨迹回写',
        'arr_retrieve': '动态检索',
        'arr_freeze': '冻结 (S*, M*)',
        'iso_label': '严格隔离',
        'col3_hdr': '测试集评测',
        'frozen_title': '冻结进化体',
        'frozen_eq': 'A* = (S*, M*, θ*)',
        'test_title': '测试集 D_test',
        'test_sub': '6 个基准 · 一次性评测',
        'bmk': [
            ('ALFWorld', '134'),
            ('Spreadsheet', '280'),
            ('OfficeQA', '172'),
            ('DocVQA', '374'),
            ('LiveMath', '125'),
            ('SearchQA', '1.4k'),
        ],
    },
}


def set_no_shadow(shape) -> None:
    spPr = shape._element.spPr
    effectLst = spPr.find(qn('a:effectLst'))
    if effectLst is not None:
        spPr.remove(effectLst)
    spPr.append(parse_xml('<a:effectLst xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"/>'))


def add_round_rect(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fill: RGBColor | None = C_WHITE,
    line: RGBColor | None = None,
    line_pt: float = 1.2,
    radius: float = 0.08,
    dash=None,
):
    shp = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    if shp.adjustments:
        shp.adjustments[0] = radius
    if fill is None:
        shp.fill.background()
    else:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(line_pt)
        if dash is not None:
            shp.line.dash_style = dash
    set_no_shadow(shp)
    return shp


def add_text(
    slide,
    x: float,
    y: float,
    w: float,
    h: float,
    text: str,
    *,
    font: str,
    size: float = 11,
    bold: bool = False,
    color: RGBColor = C_INK,
    align=PP_ALIGN.CENTER,
    valign=MSO_ANCHOR.MIDDLE,
    line_spacing: float = 1.15,
):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    lines = text.split('\n')
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        run = p.add_run()
        run.text = ln
        run.font.name = font
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color
    return tb


def add_arrow(
    slide,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    color: RGBColor,
    width_pt: float = 2.0,
    dashed: bool = False,
):
    conn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    conn.line.color.rgb = color
    conn.line.width = Pt(width_pt)
    if dashed:
        conn.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    ln = conn.line._get_or_add_ln()
    ln.append(parse_xml(
        '<a:tailEnd xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" type="triangle" w="med" len="med"/>'
    ))
    set_no_shadow(conn)
    return conn


# ── Pure-vector native PPTX mini-icons (fully editable shapes) ────────────────

def draw_chip_icon(slide, x: float, y: float, size: float, color: RGBColor, bg: RGBColor, font: str):
    """Microchip icon representing the 4B base model."""
    # Pins
    pin_len = size * 0.16
    pin_w = size * 0.09
    for frac in (0.28, 0.50, 0.72):
        # top & bottom pins
        for py in (y, y + size - pin_len):
            p = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x + size * frac - pin_w / 2), Inches(py), Inches(pin_w), Inches(pin_len))
            p.fill.solid(); p.fill.fore_color.rgb = color; p.line.fill.background(); set_no_shadow(p)
        # left & right pins
        for px in (x, x + size - pin_len):
            p = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(px), Inches(y + size * frac - pin_w / 2), Inches(pin_len), Inches(pin_w))
            p.fill.solid(); p.fill.fore_color.rgb = color; p.line.fill.background(); set_no_shadow(p)
    # Core body
    pad = size * 0.14
    body = add_round_rect(slide, x + pad, y + pad, size - 2 * pad, size - 2 * pad, fill=bg, line=color, line_pt=1.4, radius=0.18)
    add_text(slide, x + pad, y + pad, size - 2 * pad, size - 2 * pad, '4B', font=font, size=8.5, bold=True, color=color)
    return body


def draw_db_icon(slide, x: float, y: float, w: float, h: float, color: RGBColor, bg: RGBColor):
    """3D database cylinder icon for D_mem."""
    cyl = slide.shapes.add_shape(MSO_SHAPE.CAN, Inches(x), Inches(y), Inches(w), Inches(h))
    cyl.fill.solid()
    cyl.fill.fore_color.rgb = bg
    cyl.line.color.rgb = color
    cyl.line.width = Pt(1.5)
    set_no_shadow(cyl)
    # Subtle middle ring
    for frac in (0.45, 0.72):
        ring = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + w * 0.08), Inches(y + h * frac), Inches(w * 0.84), Inches(h * 0.11))
        ring.fill.background()
        ring.line.color.rgb = color
        ring.line.width = Pt(0.9)
        set_no_shadow(ring)


def draw_doc_icon(slide, x: float, y: float, w: float, h: float, color: RGBColor, bg: RGBColor):
    """Folded-corner skill document icon for L1."""
    doc = slide.shapes.add_shape(MSO_SHAPE.FOLDED_CORNER, Inches(x), Inches(y), Inches(w), Inches(h))
    doc.fill.solid(); doc.fill.fore_color.rgb = bg
    doc.line.color.rgb = color; doc.line.width = Pt(1.4)
    set_no_shadow(doc)
    for frac, wf in ((0.30, 0.56), (0.50, 0.64), (0.70, 0.44)):
        bar = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x + w * 0.18), Inches(y + h * frac), Inches(w * wf), Inches(h * 0.08))
        bar.fill.solid(); bar.fill.fore_color.rgb = color; bar.line.fill.background(); set_no_shadow(bar)


def draw_search_gate_icon(slide, x: float, y: float, size: float, color: RGBColor, bg: RGBColor):
    """Magnifying glass + filter funnel icon for L2 dynamic retrieval & gating."""
    # Lens (top-left)
    lens_d = size * 0.48
    lens = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y + size * 0.04), Inches(lens_d), Inches(lens_d))
    lens.fill.solid(); lens.fill.fore_color.rgb = bg
    lens.line.color.rgb = color; lens.line.width = Pt(1.6)
    set_no_shadow(lens)
    # Handle (short diagonal)
    handle = slide.shapes.add_connector(
        MSO_CONNECTOR.STRAIGHT,
        Inches(x + lens_d * 0.84), Inches(y + size * 0.04 + lens_d * 0.84),
        Inches(x + size * 0.56), Inches(y + size * 0.60),
    )
    handle.line.color.rgb = color; handle.line.width = Pt(2.2); set_no_shadow(handle)
    # Mini funnel gate at right
    fx = x + size * 0.58
    funnel = slide.shapes.add_shape(MSO_SHAPE.TRAPEZOID, Inches(fx), Inches(y + size * 0.42), Inches(size * 0.44), Inches(size * 0.28))
    funnel.rotation = 180
    funnel.fill.solid(); funnel.fill.fore_color.rgb = color
    funnel.line.fill.background(); set_no_shadow(funnel)
    stem = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(fx + size * 0.18), Inches(y + size * 0.68), Inches(size * 0.08), Inches(size * 0.22))
    stem.fill.solid(); stem.fill.fore_color.rgb = color; stem.line.fill.background(); set_no_shadow(stem)


def draw_nn_icon(slide, x: float, y: float, w: float, h: float, color: RGBColor, bg: RGBColor):
    """Compact 2-layer neural network icon for L3 GRPO parametric weights."""
    left_pts = [(x + w * 0.18, y + h * f) for f in (0.20, 0.50, 0.80)]
    right_pts = [(x + w * 0.82, y + h * f) for f in (0.30, 0.70)]
    for lx, ly in left_pts:
        for rx, ry in right_pts:
            edge = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(lx), Inches(ly), Inches(rx), Inches(ry))
            edge.line.color.rgb = color; edge.line.width = Pt(0.9); set_no_shadow(edge)
    r = min(w, h) * 0.14
    for px, py in left_pts + right_pts:
        node = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(px - r), Inches(py - r), Inches(2 * r), Inches(2 * r))
        node.fill.solid(); node.fill.fore_color.rgb = bg
        node.line.color.rgb = color; node.line.width = Pt(1.3); set_no_shadow(node)


def draw_shield_icon(slide, x: float, y: float, w: float, h: float, color: RGBColor, bg: RGBColor, font: str):
    """Frozen shield badge for evaluated agent A*."""
    sh = slide.shapes.add_shape(MSO_SHAPE.PENTAGON, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.rotation = 90
    sh.fill.solid(); sh.fill.fore_color.rgb = bg
    sh.line.color.rgb = color; sh.line.width = Pt(1.5)
    set_no_shadow(sh)
    add_text(slide, x, y, w, h * 0.92, 'A*', font=font, size=10.5, bold=True, color=color)


def build_deck(lang: str) -> Path:
    t = TEXT[lang]
    font = t['font']

    prs = Presentation()
    prs.slide_width = Inches(SLIDE_W)
    prs.slide_height = Inches(SLIDE_H)
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # Blank layout

    # Clean white background
    bg = slide.background
    bg.fill.solid()
    bg.fill.fore_color.rgb = C_WHITE

    # ── Top Title Banner ──────────────────────────────────────────────────────
    add_round_rect(slide, 0.22, 0.14, SLIDE_W - 0.44, 0.50, fill=C_SLATE_BG, line=C_SLATE_BD, line_pt=1.0, radius=0.18)
    add_text(slide, 0.30, 0.16, SLIDE_W - 0.60, 0.46, t['title'], font=font, size=15.5, bold=True, color=C_INK)

    # Shared vertical span for the 4 main columns
    Y0 = 0.78
    COL_H = 5.24

    # ══════════════════════════════════════════════════════════════════════════
    # COL 0: Cold-Start (x = 0.22 .. 2.48, w = 2.26)
    # ══════════════════════════════════════════════════════════════════════════
    c0x, c0w = 0.22, 2.26
    add_round_rect(slide, c0x, Y0, c0w, COL_H, fill=C_SLATE_BG, line=C_SLATE_BD, line_pt=1.3, radius=0.05)
    add_round_rect(slide, c0x + 0.10, Y0 + 0.10, c0w - 0.20, 0.38, fill=C_SLATE_DARK, line=None, radius=0.20)
    add_text(slide, c0x + 0.10, Y0 + 0.10, c0w - 0.20, 0.38, t['col0_hdr'], font=font, size=11.5, bold=True, color=C_WHITE)

    # Card 0.1: Initial Agent A0 with microchip icon
    add_round_rect(slide, c0x + 0.12, Y0 + 0.60, c0w - 0.24, 1.32, fill=C_WHITE, line=C_SLATE_BD, line_pt=1.0, radius=0.09)
    draw_chip_icon(slide, c0x + 0.22, Y0 + 0.72, 0.50, C_SLATE_DARK, C_BLUE_BG, font)
    add_text(slide, c0x + 0.76, Y0 + 0.74, c0w - 0.94, 0.32, t['agent_title'], font=font, size=11, bold=True, color=C_INK, align=PP_ALIGN.LEFT)
    add_text(slide, c0x + 0.20, Y0 + 1.24, c0w - 0.40, 0.60, t['agent_sub'], font=font, size=9.8, color=C_BLUE_DARK, bold=True)

    add_arrow(slide, c0x + c0w / 2, Y0 + 1.94, c0x + c0w / 2, Y0 + 2.16, color=C_SLATE_DARK, width_pt=1.8)

    # Card 0.2: Dataset Split bar
    add_round_rect(slide, c0x + 0.12, Y0 + 2.18, c0w - 0.24, 1.04, fill=C_WHITE, line=C_SLATE_BD, line_pt=1.0, radius=0.09)
    add_text(slide, c0x + 0.16, Y0 + 2.24, c0w - 0.32, 0.26, t['split_title'], font=font, size=10.5, bold=True, color=C_INK)
    # Visual split ratio bar (D_evo 30% | D_test 70%)
    bx, by, bw, bh = c0x + 0.22, Y0 + 2.54, c0w - 0.44, 0.32
    add_round_rect(slide, bx, by, bw * 0.48, bh, fill=C_SKY_BG, line=C_SKY_DARK, line_pt=1.0, radius=0.18)
    add_text(slide, bx, by, bw * 0.48, bh, t['split_evo'], font=font, size=8.5, bold=True, color=C_SKY_DARK)
    add_round_rect(slide, bx + bw * 0.52, by, bw * 0.48, bh, fill=C_GREEN_BG, line=C_GREEN_DARK, line_pt=1.0, radius=0.18)
    add_text(slide, bx + bw * 0.52, by, bw * 0.48, bh, t['split_test'], font=font, size=8.5, bold=True, color=C_GREEN_DARK)
    add_text(slide, c0x + 0.16, Y0 + 2.91, c0w - 0.32, 0.24, t['split_note'], font=font, size=8.2, color=C_MUTED)

    add_arrow(slide, c0x + c0w / 2, Y0 + 3.24, c0x + c0w / 2, Y0 + 3.46, color=C_SLATE_DARK, width_pt=1.8)

    # Card 0.3: Online Rollouts (N=8)
    add_round_rect(slide, c0x + 0.12, Y0 + 3.48, c0w - 0.24, 1.62, fill=C_WHITE, line=C_SLATE_BD, line_pt=1.0, radius=0.09)
    add_text(slide, c0x + 0.16, Y0 + 3.55, c0w - 0.32, 0.28, t['roll_title'], font=font, size=10.2, bold=True, color=C_INK)
    add_round_rect(slide, c0x + 0.52, Y0 + 3.85, c0w - 1.04, 0.26, fill=C_BLUE_BG, line=C_BLUE_BD, line_pt=0.8, radius=0.30)
    add_text(slide, c0x + 0.52, Y0 + 3.85, c0w - 1.04, 0.26, t['roll_n'], font=font, size=8.8, bold=True, color=C_BLUE_DARK)
    add_round_rect(slide, c0x + 0.24, Y0 + 4.20, c0w - 0.48, 0.36, fill=C_GREEN_BG, line=C_GREEN_BD, line_pt=1.1, radius=0.22)
    add_text(slide, c0x + 0.24, Y0 + 4.20, c0w - 0.48, 0.36, t['roll_pass'], font=font, size=9.5, bold=True, color=C_GREEN_DARK)
    add_round_rect(slide, c0x + 0.24, Y0 + 4.64, c0w - 0.48, 0.36, fill=C_RED_BG, line=C_RED_BD, line_pt=1.1, radius=0.22)
    add_text(slide, c0x + 0.24, Y0 + 4.64, c0w - 0.48, 0.36, t['roll_fail'], font=font, size=9.5, bold=True, color=C_RED_DARK)

    # ══════════════════════════════════════════════════════════════════════════
    # COL 1: Shared Case Bank D_mem (x = 2.74 .. 5.26, w = 2.52)
    # ══════════════════════════════════════════════════════════════════════════
    c1x, c1w = 2.74, 2.52
    add_round_rect(slide, c1x, Y0, c1w, COL_H, fill=C_SKY_BG, line=C_SKY_DARK, line_pt=1.8, radius=0.05)
    add_round_rect(slide, c1x + 0.10, Y0 + 0.10, c1w - 0.20, 0.38, fill=C_SKY_DARK, line=None, radius=0.20)
    add_text(slide, c1x + 0.10, Y0 + 0.10, c1w - 0.20, 0.38, t['col1_hdr'], font=font, size=11.2, bold=True, color=C_WHITE)

    # 3D DB cylinder icon + 3-way reflection card
    draw_db_icon(slide, c1x + c1w / 2 - 0.24, Y0 + 0.56, 0.48, 0.44, C_SKY_DARK, C_WHITE)

    add_round_rect(slide, c1x + 0.12, Y0 + 1.08, c1w - 0.24, 1.66, fill=C_WHITE, line=C_SKY_BD, line_pt=1.1, radius=0.08)
    add_text(slide, c1x + 0.16, Y0 + 1.13, c1w - 0.32, 0.26, t['refl_title'], font=font, size=10.5, bold=True, color=C_SKY_DARK)

    refl_rows = [
        (t['refl_pass_k'], t['refl_pass_v'], C_GREEN_BG, C_GREEN_BD, C_GREEN_DARK),
        (t['refl_fail_k'], t['refl_fail_v'], C_RED_BG, C_RED_BD, C_RED_DARK),
        (t['refl_both_k'], t['refl_both_v'], C_BLUE_BG, C_BLUE_BD, C_BLUE_DARK),
    ]
    for idx, (rk, rv, rbg, rbd, rfg) in enumerate(refl_rows):
        ry = Y0 + 1.44 + idx * 0.41
        add_round_rect(slide, c1x + 0.20, ry, c1w - 0.40, 0.34, fill=rbg, line=rbd, line_pt=1.0, radius=0.18)
        add_text(slide, c1x + 0.24, ry, 0.90, 0.34, rk, font=font, size=9.0, bold=True, color=rfg, align=PP_ALIGN.LEFT)
        add_text(slide, c1x + 1.12, ry, c1w - 1.36, 0.34, rv, font=font, size=8.8, color=C_INK, align=PP_ALIGN.RIGHT)

    add_arrow(slide, c1x + c1w / 2, Y0 + 2.76, c1x + c1w / 2, Y0 + 2.98, color=C_SKY_DARK, width_pt=1.8)

    # Case Schema card (clean compact 4-row table + index pill)
    add_round_rect(slide, c1x + 0.12, Y0 + 3.00, c1w - 0.24, 2.10, fill=C_WHITE, line=C_SKY_BD, line_pt=1.1, radius=0.08)
    add_text(slide, c1x + 0.16, Y0 + 3.06, c1w - 0.32, 0.26, t['kb_title'], font=font, size=10.2, bold=True, color=C_SKY_DARK)

    for idx, (sk, sv) in enumerate(t['schema']):
        sy = Y0 + 3.38 + idx * 0.31
        if idx % 2 == 0:
            add_round_rect(slide, c1x + 0.20, sy, c1w - 0.40, 0.28, fill=C_SLATE_BG, line=None, radius=0.12)
        add_text(slide, c1x + 0.24, sy, 0.96, 0.28, sk, font='DejaVu Sans Mono', size=8.6, bold=True, color=C_SKY_DARK, align=PP_ALIGN.LEFT)
        add_text(slide, c1x + 1.18, sy, c1w - 1.42, 0.28, sv, font=font, size=8.6, color=C_MUTED, align=PP_ALIGN.RIGHT)

    add_round_rect(slide, c1x + 0.20, Y0 + 4.68, c1w - 0.40, 0.32, fill=C_SKY_BG, line=C_SKY_DARK, line_pt=1.0, radius=0.22)
    add_text(slide, c1x + 0.20, Y0 + 4.68, c1w - 0.40, 0.32, t['idx_badge'], font=font, size=8.5, bold=True, color=C_SKY_DARK)

    # Connector: Col 0 Rollouts -> Col 1 Reflection
    add_arrow(slide, c0x + c0w - 0.04, Y0 + 4.28, c1x + 0.04, Y0 + 2.00, color=C_SKY_DARK, width_pt=2.0)

    # ══════════════════════════════════════════════════════════════════════════
    # COL 2: Three-Layer Evolution Stack (x = 5.88 .. 10.36, w = 4.48)
    # ══════════════════════════════════════════════════════════════════════════
    c2x, c2w = 5.88, 4.48
    band_h = 1.62
    band_gap = 0.19

    layers = [
        (0, t['l1_hdr'], t['l1_bullets'], 'S*', t['l1_out_sub'], C_BLUE_DARK, C_BLUE_BG, C_BLUE_BD, 'doc'),
        (1, t['l2_hdr'], t['l2_bullets'], 'M*', t['l2_out_sub'], C_TEAL_DARK, C_TEAL_BG, C_TEAL_BD, 'search'),
        (2, t['l3_hdr'], t['l3_bullets'], 'θ*', t['l3_out_sub'], C_PURP_DARK, C_PURP_BG, C_PURP_BD, 'nn'),
    ]

    badge_centers = []
    for idx, hdr, bullets, sym, out_sub, dark, lbg, bd, icon_kind in layers:
        ly = Y0 + idx * (band_h + band_gap)
        add_round_rect(slide, c2x, ly, c2w, band_h, fill=lbg, line=bd, line_pt=1.5, radius=0.07)
        # Header pill
        add_round_rect(slide, c2x + 0.12, ly + 0.10, c2w - 0.24, 0.34, fill=dark, line=None, radius=0.20)
        add_text(slide, c2x + 0.22, ly + 0.10, c2w - 0.44, 0.34, hdr, font=font, size=11.0, bold=True, color=C_WHITE, align=PP_ALIGN.LEFT)

        # Inner white card (icon + 2 crisp bullets)
        card_w = 2.90
        add_round_rect(slide, c2x + 0.12, ly + 0.52, card_w, 0.98, fill=C_WHITE, line=bd, line_pt=1.0, radius=0.10)
        ix, iy = c2x + 0.22, ly + 0.72
        if icon_kind == 'doc':
            draw_doc_icon(slide, ix, iy, 0.42, 0.52, dark, lbg)
        elif icon_kind == 'search':
            draw_search_gate_icon(slide, ix, iy, 0.50, dark, lbg)
        else:
            draw_nn_icon(slide, ix, iy, 0.50, 0.52, dark, lbg)

        add_text(
            slide, c2x + 0.80, ly + 0.56, card_w - 0.74, 0.90,
            '\n'.join(bullets), font=font, size=9.4, color=C_INK, align=PP_ALIGN.LEFT, line_spacing=1.40,
        )

        # Mini arrow to output badge
        add_arrow(slide, c2x + 3.06, ly + 1.01, c2x + 3.26, ly + 1.01, color=dark, width_pt=2.0)

        # Output artifact badge (S*, M*, θ*)
        bx = c2x + 3.30
        bw = 1.06
        add_round_rect(slide, bx, ly + 0.52, bw, 0.98, fill=C_WHITE, line=dark, line_pt=1.8, radius=0.14)
        add_text(slide, bx, ly + 0.56, bw, 0.54, sym, font='DejaVu Sans', size=19, bold=True, color=dark)
        add_text(slide, bx, ly + 1.12, bw, 0.30, out_sub, font=font, size=7.8 if lang == 'en' else 8.6, bold=True, color=C_MUTED)
        badge_centers.append((bx + bw / 2, ly + 0.52, ly + 1.50, bx + bw, ly + 1.01, dark))

    # Connectors between Col 1 (D_mem) and Col 2 (L1 / L2)
    # D_mem -> L1 (distill)
    add_arrow(slide, c1x + c1w + 0.02, Y0 + 0.88, c2x - 0.04, Y0 + 0.88, color=C_BLUE_DARK, width_pt=2.2)
    add_text(slide, c1x + c1w + 0.01, Y0 + 0.62, c2x - (c1x + c1w) - 0.02, 0.24, t['arr_distill'], font=font, size=8.5, bold=True, color=C_BLUE_DARK)
    # L1 -> D_mem (new traces, dashed)
    add_arrow(slide, c2x - 0.04, Y0 + 1.24, c1x + c1w + 0.02, Y0 + 1.24, color=C_SKY_DARK, width_pt=1.6, dashed=True)
    add_text(slide, c1x + c1w + 0.01, Y0 + 1.26, c2x - (c1x + c1w) - 0.02, 0.24, t['arr_traces'], font=font, size=8.2, color=C_SKY_DARK)

    # D_mem -> L2 (retrieve)
    l2_mid_y = Y0 + (band_h + band_gap) + 0.98
    add_arrow(slide, c1x + c1w + 0.02, l2_mid_y, c2x - 0.04, l2_mid_y, color=C_TEAL_DARK, width_pt=2.2)
    add_text(slide, c1x + c1w - 0.04, l2_mid_y - 0.27, c2x - (c1x + c1w) + 0.08, 0.24, t['arr_retrieve'], font=font, size=8.0, bold=True, color=C_TEAL_DARK)

    # Vertical freeze arrows: S* -> M* (dashed) and (S*, M*) -> θ* (solid)
    b0, b1, b2 = badge_centers
    add_arrow(slide, b0[0], b0[2] + 0.02, b1[0], b1[1] - 0.02, color=C_BLUE_DARK, width_pt=1.6, dashed=True)
    add_arrow(slide, b1[0], b1[2] + 0.02, b2[0], b2[1] - 0.02, color=C_PURP_DARK, width_pt=2.2)
    add_round_rect(slide, b1[0] - 1.32, b1[2] + 0.08, 1.24, 0.24, fill=C_WHITE, line=C_PURP_BD, line_pt=0.8, radius=0.25)
    add_text(slide, b1[0] - 1.32, b1[2] + 0.08, 1.24, 0.24, t['arr_freeze'], font=font, size=8.0, bold=True, color=C_PURP_DARK)

    # ══════════════════════════════════════════════════════════════════════════
    # Isolation Barrier (red dashed vertical line)
    # ══════════════════════════════════════════════════════════════════════════
    iso_x = 10.64
    iso_line = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(iso_x), Inches(Y0), Inches(iso_x), Inches(Y0 + COL_H))
    iso_line.line.color.rgb = C_RED_DARK
    iso_line.line.width = Pt(2.0)
    iso_line.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    set_no_shadow(iso_line)
    # Small isolation pill on barrier
    add_round_rect(slide, iso_x - 0.36, Y0 + COL_H - 0.44, 0.72, 0.26, fill=C_RED_BG, line=C_RED_DARK, line_pt=1.0, radius=0.20)
    add_text(slide, iso_x - 0.36, Y0 + COL_H - 0.44, 0.72, 0.26, t['iso_label'], font=font, size=6.8 if lang == 'en' else 7.4, bold=True, color=C_RED_DARK)

    # ══════════════════════════════════════════════════════════════════════════
    # COL 3: Test Evaluation (x = 10.90 .. 13.11, w = 2.21)
    # ══════════════════════════════════════════════════════════════════════════
    c3x, c3w = 10.90, 2.21
    add_round_rect(slide, c3x, Y0, c3w, COL_H, fill=C_GREEN_BG, line=C_GREEN_BD, line_pt=1.5, radius=0.05)
    add_round_rect(slide, c3x + 0.10, Y0 + 0.10, c3w - 0.20, 0.38, fill=C_GREEN_DARK, line=None, radius=0.20)
    add_text(slide, c3x + 0.10, Y0 + 0.10, c3w - 0.20, 0.38, t['col3_hdr'], font=font, size=11.2, bold=True, color=C_WHITE)

    # Card 3.1: Frozen Agent A* = (S*, M*, θ*) with shield icon
    add_round_rect(slide, c3x + 0.12, Y0 + 0.60, c3w - 0.24, 1.50, fill=C_WHITE, line=C_GREEN_DARK, line_pt=1.4, radius=0.09)
    draw_shield_icon(slide, c3x + c3w / 2 - 0.24, Y0 + 0.70, 0.48, 0.50, C_GREEN_DARK, C_GREEN_BG, font)
    add_text(slide, c3x + 0.16, Y0 + 1.22, c3w - 0.32, 0.24, t['frozen_title'], font=font, size=10.2, bold=True, color=C_INK)
    add_text(slide, c3x + 0.16, Y0 + 1.44, c3w - 0.32, 0.24, t['frozen_eq'], font='DejaVu Sans', size=9.4, bold=True, color=C_GREEN_DARK)

    # Three compact inline pills S* | M* | θ*
    pill_specs = [('S*', C_BLUE_BG, C_BLUE_DARK), ('M*', C_TEAL_BG, C_TEAL_DARK), ('θ*', C_PURP_BG, C_PURP_DARK)]
    pw = (c3w - 0.44) / 3
    for i, (psym, pbg, pfg) in enumerate(pill_specs):
        px = c3x + 0.18 + i * (pw + 0.04)
        add_round_rect(slide, px, Y0 + 1.72, pw, 0.28, fill=pbg, line=pfg, line_pt=1.0, radius=0.22)
        add_text(slide, px, Y0 + 1.72, pw, 0.28, psym, font='DejaVu Sans', size=9.2, bold=True, color=pfg)

    add_arrow(slide, c3x + c3w / 2, Y0 + 2.12, c3x + c3w / 2, Y0 + 2.38, color=C_GREEN_DARK, width_pt=2.0)

    # Card 3.2: 6-Benchmark 2x3 compact badge grid
    add_round_rect(slide, c3x + 0.12, Y0 + 2.40, c3w - 0.24, 2.70, fill=C_WHITE, line=C_GREEN_BD, line_pt=1.1, radius=0.09)
    add_text(slide, c3x + 0.16, Y0 + 2.48, c3w - 0.32, 0.26, t['test_title'], font=font, size=10.5, bold=True, color=C_GREEN_DARK)
    add_text(slide, c3x + 0.16, Y0 + 2.72, c3w - 0.32, 0.24, t['test_sub'], font=font, size=8.2, color=C_MUTED)

    gw = (c3w - 0.42) / 2
    gh = 0.56
    for idx, (bname, bcnt) in enumerate(t['bmk']):
        col = idx % 2
        row = idx // 2
        gx = c3x + 0.18 + col * (gw + 0.06)
        gy = Y0 + 3.04 + row * (gh + 0.08)
        add_round_rect(slide, gx, gy, gw, gh, fill=C_SLATE_BG, line=C_SLATE_BD, line_pt=0.9, radius=0.14)
        add_text(slide, gx, gy + 0.05, gw, 0.24, bname, font='DejaVu Sans', size=7.5, bold=True, color=C_INK)
        add_text(slide, gx, gy + 0.28, gw, 0.22, bcnt, font='DejaVu Sans', size=8.2, bold=True, color=C_GREEN_DARK)

    # Connectors crossing barrier: S*, M*, θ* -> Frozen Agent A*
    target_x = c3x + 0.10
    add_arrow(slide, b0[3] + 0.02, b0[4], target_x, Y0 + 1.15, color=C_BLUE_DARK, width_pt=1.8)
    add_arrow(slide, b1[3] + 0.02, b1[4], target_x, Y0 + 1.38, color=C_TEAL_DARK, width_pt=1.8)
    add_arrow(slide, b2[3] + 0.02, b2[4], target_x, Y0 + 1.62, color=C_PURP_DARK, width_pt=1.8)

    suffix = '_zh' if lang == 'zh' else ''
    pptx_path = OUT_DIR / f'fig1_architecture{suffix}.pptx'
    prs.save(str(pptx_path))
    return pptx_path


def render_pptx(pptx_path: Path) -> tuple[Path, Path]:
    subprocess.run(
        ['libreoffice', '--headless', '--convert-to', 'pdf', '--outdir', str(OUT_DIR), str(pptx_path)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    pdf_path = pptx_path.with_suffix('.pdf')
    png_stem = OUT_DIR / pptx_path.stem
    subprocess.run(
        ['pdftoppm', '-png', '-r', '300', '-singlefile', str(pdf_path), str(png_stem)],
        check=True,
    )
    png_path = pptx_path.with_suffix('.png')
    return pdf_path, png_path


def main() -> None:
    langs = sys.argv[1:] or ['en', 'zh']
    for lang in langs:
        pptx_path = build_deck(lang)
        pdf_path, png_path = render_pptx(pptx_path)
        print(f'[{lang}] Built: {pptx_path.name}, {pdf_path.name}, {png_path.name}')


if __name__ == '__main__':
    main()
