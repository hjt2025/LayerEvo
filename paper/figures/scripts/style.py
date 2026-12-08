"""Shared ACL / arXiv visual style sheet for LayerEvo paper figures."""

import matplotlib.pyplot as plt

# Semantic color palette (colorblind-friendly, low-saturation academic tones)
PALETTE = {
    "ink": "#0f172a",
    "muted": "#475569",
    "light_text": "#64748b",
    "border": "#cbd5e1",
    "panel_bg": "#f8fafc",
    "white": "#ffffff",
    # Three LayerEvo layers
    "l1_main": "#1d4ed8",      # Royal blue (L1 Static Semantic)
    "l1_bg": "#eff6ff",
    "l1_border": "#93c5fd",
    "l2_main": "#0f766e",      # Teal (L2 Dynamic Memory)
    "l2_bg": "#f0fdfa",
    "l2_border": "#5eead4",
    "l3_main": "#6d28d9",      # Violet (L3 Parametric GRPO)
    "l3_bg": "#f5f3ff",
    "l3_border": "#c4b5fd",
    # Substrate / Firewall / Accents
    "sub_main": "#334155",
    "sub_bg": "#f1f5f9",
    "sub_border": "#94a3b8",
    "warn_main": "#b45309",    # Amber accent (isolation / firewall)
    "warn_bg": "#fffbeb",
    "warn_border": "#fcd34d",
    "eval_main": "#047857",    # Emerald (final held-out eval)
    "eval_bg": "#ecfdf5",
    "eval_border": "#6ee7b7",
    # Baseline methods (for data plots)
    "base": "#94a3b8",
    "trace2skill": "#f59e0b",
    "skillopt": "#8b5cf6",
    "wikiskill": "#14b8a6",
    "layerevo": "#1d63ed",
}

def apply_acl_style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,      # TrueType editable text in PDF
        "ps.fonttype": 42,
        "svg.fonttype": "none",  # Keep text as text in SVG
        "axes.edgecolor": PALETTE["border"],
        "axes.linewidth": 0.9,
    })
