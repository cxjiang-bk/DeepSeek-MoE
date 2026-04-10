"""
DeepSeek-MoE 16B Model Architecture Visualization

Generates a graphical architecture diagram showing:
- Overall model pipeline (Embedding → Layers → Norm → LM Head)
- Dense layer (Layer 0) internal structure
- MoE layer (Layers 1-27) internal structure with Gate, Routed Experts, Shared Experts
- Key parameter counts and dimensions

Usage:
    python visualize_architecture.py [--output_dir DIR]
"""

import argparse
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


# ── Color palette ──────────────────────────────────────────────
C = {
    "bg":          "#F7F8FA",
    "embed":       "#4A90D9",
    "norm":        "#7B68EE",
    "lm_head":     "#4A90D9",
    "attn":        "#E8935A",
    "dense_mlp":   "#5CB85C",
    "gate":        "#E74C3C",
    "routed":      "#F39C12",
    "shared":      "#1ABC9C",
    "layernorm":   "#B0BEC5",
    "arrow":       "#555555",
    "text_dark":   "#222222",
    "text_light":  "#FFFFFF",
    "layer_bg":    "#EDF2F7",
    "moe_bg":      "#FFF8E1",
}


def _box(ax, x, y, w, h, label, color, fontsize=9, textcolor="white",
         sublabel=None, sublabel_size=7, alpha=1.0, linewidth=1.2):
    """Draw a rounded-corner box with centered label."""
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05",
                         facecolor=color, edgecolor="#333", linewidth=linewidth,
                         alpha=alpha, zorder=3)
    ax.add_patch(box)
    if sublabel:
        ax.text(x + w / 2, y + h / 2 + 0.15, label, ha='center', va='center',
                fontsize=fontsize, fontweight='bold', color=textcolor, zorder=4)
        ax.text(x + w / 2, y + h / 2 - 0.2, sublabel, ha='center', va='center',
                fontsize=sublabel_size, color=textcolor, alpha=0.85, zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, label, ha='center', va='center',
                fontsize=fontsize, fontweight='bold', color=textcolor, zorder=4)


def _arrow(ax, x1, y1, x2, y2, color=None, style='->', lw=1.5):
    """Draw an arrow between two points."""
    if color is None:
        color = C["arrow"]
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=color, lw=lw),
                zorder=2)


def _region(ax, x, y, w, h, label, color, fontsize=8):
    """Draw a dashed region box with a label in the top-left."""
    rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08",
                          facecolor=color, edgecolor="#888",
                          linewidth=1.0, linestyle='--', alpha=0.4, zorder=1)
    ax.add_patch(rect)
    ax.text(x + 0.15, y + h - 0.25, label, fontsize=fontsize,
            fontstyle='italic', color="#555", zorder=2)


def draw_architecture(output_path: str):
    """Draw the full DeepSeek-MoE 16B architecture diagram."""

    fig, ax = plt.subplots(1, 1, figsize=(22, 16))
    fig.patch.set_facecolor(C["bg"])
    ax.set_facecolor(C["bg"])
    ax.set_xlim(-1, 23)
    ax.set_ylim(-1, 17)
    ax.set_aspect('equal')
    ax.axis('off')

    # ── Title ──
    ax.text(11, 16.3, "DeepSeek-MoE 16B — Model Architecture",
            ha='center', va='center', fontsize=18, fontweight='bold',
            color=C["text_dark"])
    ax.text(11, 15.8, "28 layers  |  2048 hidden dim  |  64 routed experts  |  "
            "2 shared experts  |  top-6 routing  |  16.4B params",
            ha='center', va='center', fontsize=10, color="#666")

    # ================================================================
    # LEFT: Overall Pipeline (vertical stack)
    # ================================================================
    px, pw = 0.5, 4.0  # x position and width
    ph = 1.0           # box height

    # Input
    ax.text(px + pw / 2, 14.8, "Input Token IDs", ha='center', fontsize=9,
            color="#666", fontstyle='italic')
    _arrow(ax, px + pw / 2, 14.6, px + pw / 2, 14.1, lw=1.2)

    # Embedding
    _box(ax, px, 13.1, pw, ph, "Embedding", C["embed"], fontsize=11,
         sublabel="vocab=102400 × 2048")
    _arrow(ax, px + pw / 2, 13.1, px + pw / 2, 12.5, lw=1.2)

    # Layer 0 (Dense)
    _region(ax, px - 0.15, 10.7, pw + 0.3, 1.8, "", C["layer_bg"])
    _box(ax, px, 11.1, pw, ph, "Layer 0 (Dense)", C["dense_mlp"],
         fontsize=11, sublabel="Attention + Dense MLP")
    ax.text(px + pw + 0.2, 11.6, "× 1", fontsize=9, color="#888")
    _arrow(ax, px + pw / 2, 11.1, px + pw / 2, 10.4, lw=1.2)

    # Layers 1–27 (MoE)
    _region(ax, px - 0.15, 8.0, pw + 0.3, 2.4, "", C["moe_bg"])
    _box(ax, px, 8.6, pw, ph, "Layers 1–27 (MoE)", C["routed"],
         fontsize=11, sublabel="Attention + MoE MLP")
    ax.text(px + pw + 0.2, 9.3, "× 27", fontsize=9, color="#888")
    _arrow(ax, px + pw / 2, 8.6, px + pw / 2, 7.9, lw=1.2)

    # RMSNorm
    _box(ax, px, 6.6, pw, 0.8, "RMSNorm", C["norm"], fontsize=11)
    _arrow(ax, px + pw / 2, 6.6, px + pw / 2, 6.0, lw=1.2)

    # LM Head
    _box(ax, px, 5.0, pw, ph, "LM Head", C["lm_head"], fontsize=11,
         sublabel="Linear → 102400")
    _arrow(ax, px + pw / 2, 5.0, px + pw / 2, 4.4, lw=1.2)

    # Output
    ax.text(px + pw / 2, 4.0, "Output Logits", ha='center', fontsize=9,
            color="#666", fontstyle='italic')

    # ================================================================
    # MIDDLE: Dense Layer Detail (Layer 0)
    # ================================================================
    dx = 6.5
    dy_base = 11.5
    dw = 3.2

    ax.text(dx + dw / 2, 15.2, "Dense Layer (Layer 0)", ha='center',
            fontsize=13, fontweight='bold', color=C["text_dark"])
    _region(ax, dx - 0.2, 8.3, dw + 0.4, 6.7, "", C["layer_bg"])

    # Input
    ax.text(dx + dw / 2, 14.7, "hidden states", ha='center', fontsize=8,
            color="#888", fontstyle='italic')
    _arrow(ax, dx + dw / 2, 14.5, dx + dw / 2, 14.1, lw=1.0)

    # LayerNorm 1
    _box(ax, dx, 13.4, dw, 0.6, "RMSNorm (pre-attn)", C["layernorm"],
         fontsize=8, textcolor=C["text_dark"])
    _arrow(ax, dx + dw / 2, 13.4, dx + dw / 2, 12.9, lw=1.0)

    # Multi-Head Attention
    _box(ax, dx, 12.0, dw, 0.8, "Multi-Head Attention", C["attn"],
         fontsize=10, sublabel="16 heads, dim=128")
    _arrow(ax, dx + dw / 2, 12.0, dx + dw / 2, 11.5, lw=1.0)

    # Residual +
    ax.text(dx + dw / 2, 11.3, "⊕ residual", ha='center', fontsize=7,
            color="#888")
    _arrow(ax, dx + dw / 2, 11.1, dx + dw / 2, 10.7, lw=1.0)

    # LayerNorm 2
    _box(ax, dx, 10.0, dw, 0.6, "RMSNorm (post-attn)", C["layernorm"],
         fontsize=8, textcolor=C["text_dark"])
    _arrow(ax, dx + dw / 2, 10.0, dx + dw / 2, 9.5, lw=1.0)

    # Dense MLP
    _box(ax, dx, 8.8, dw, 0.7, "Dense MLP (SwiGLU)", C["dense_mlp"],
         fontsize=9, sublabel="2048 → 10944 → 2048")

    # Residual +
    ax.text(dx + dw / 2, 8.5, "⊕ residual → output", ha='center',
            fontsize=7, color="#888")

    # ================================================================
    # RIGHT: MoE Layer Detail (Layers 1–27)
    # ================================================================
    mx = 11.5
    mw = 10.5

    ax.text(mx + mw / 2, 15.2, "MoE Layer (Layers 1–27)", ha='center',
            fontsize=13, fontweight='bold', color=C["text_dark"])
    _region(ax, mx - 0.2, 0.8, mw + 0.4, 14.2, "", C["moe_bg"])

    # Input
    ax.text(mx + mw / 2, 14.7, "hidden states", ha='center', fontsize=8,
            color="#888", fontstyle='italic')
    _arrow(ax, mx + mw / 2, 14.5, mx + mw / 2, 14.1, lw=1.0)

    # LayerNorm 1
    _box(ax, mx + 2.5, 13.4, 5.5, 0.6, "RMSNorm (pre-attn)", C["layernorm"],
         fontsize=8, textcolor=C["text_dark"])
    _arrow(ax, mx + mw / 2, 13.4, mx + mw / 2, 12.9, lw=1.0)

    # Attention
    _box(ax, mx + 2.5, 12.0, 5.5, 0.8, "Multi-Head Attention", C["attn"],
         fontsize=10, sublabel="16 heads, dim=128")
    _arrow(ax, mx + mw / 2, 12.0, mx + mw / 2, 11.5, lw=1.0)

    # Residual
    ax.text(mx + mw / 2, 11.3, "⊕ residual", ha='center', fontsize=7,
            color="#888")
    _arrow(ax, mx + mw / 2, 11.1, mx + mw / 2, 10.7, lw=1.0)

    # LayerNorm 2
    _box(ax, mx + 2.5, 10.0, 5.5, 0.6, "RMSNorm (post-attn)", C["layernorm"],
         fontsize=8, textcolor=C["text_dark"])

    # Split arrow: one to Gate, one to Shared
    _arrow(ax, mx + mw / 2, 10.0, mx + 2.0, 9.0, lw=1.0)   # left to gate
    _arrow(ax, mx + mw / 2, 10.0, mx + 8.5, 9.0, lw=1.0)    # right to shared

    # ── MoE Gate ──
    _box(ax, mx + 0.3, 8.0, 3.5, 0.9, "MoE Gate", C["gate"],
         fontsize=10, sublabel="Linear(2048, 64) → top-6")
    ax.text(mx + 2.05, 7.6, "routing scores → select top-6", ha='center',
            fontsize=7, color="#888", fontstyle='italic')

    # ── Shared Experts ──
    _box(ax, mx + 7.0, 8.0, 3.2, 0.9, "Shared Experts", C["shared"],
         fontsize=10, sublabel="× 2  (always active)")
    ax.text(mx + 8.6, 7.6, "SwiGLU: 2048→5632→2048", ha='center',
            fontsize=7, color="#888", fontstyle='italic')

    # Arrow from Gate to Routed Experts
    _arrow(ax, mx + 2.05, 8.0, mx + 2.05, 7.0, lw=1.0)

    # ── Routed Expert Grid ──
    # Draw a grid of small boxes to represent 64 experts (8×8)
    expert_x0 = mx + 0.1
    expert_y0 = 3.0
    ex_w, ex_h = 0.57, 0.45
    gap_x, gap_y = 0.08, 0.06

    _region(ax, expert_x0 - 0.15, expert_y0 - 0.2,
            8 * (ex_w + gap_x) + 0.2, 8 * (ex_h + gap_y) + 0.7,
            "64 Routed Experts (top-6 selected per token)", "#FFF3E0", fontsize=8)

    for i in range(64):
        row = 7 - i // 8
        col = i % 8
        ex = expert_x0 + col * (ex_w + gap_x)
        ey = expert_y0 + row * (ex_h + gap_y)
        # Highlight 6 "active" experts
        if i in [3, 12, 25, 38, 47, 58]:
            color = C["routed"]
            alpha = 1.0
        else:
            color = "#FFE0B2"
            alpha = 0.7
        _box(ax, ex, ey, ex_w, ex_h, f"E{i}", color, fontsize=5.5,
             textcolor="#333" if alpha < 1 else "white", alpha=alpha,
             linewidth=0.8)

    # Expert detail label
    ax.text(mx + 5.9, 3.0, "Each expert:\nSwiGLU MLP\n2048 → 1408 → 2048\n(8.65M params)",
            ha='left', va='bottom', fontsize=8, color="#666",
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                      edgecolor='#ccc', alpha=0.9))

    # Arrow from shared to sum
    _arrow(ax, mx + 8.6, 8.0, mx + 8.6, 2.2, lw=1.0)
    # Arrow from routed to sum
    _arrow(ax, mx + 2.3, 3.0, mx + 2.3, 2.2, lw=1.0)

    # Weighted sum
    _box(ax, mx + 2.0, 1.5, 7.0, 0.6, "Σ  weighted_sum(routed) + shared",
         "#8E44AD", fontsize=9)

    # Residual + output
    ax.text(mx + mw / 2, 1.2, "⊕ residual → output", ha='center',
            fontsize=7, color="#888")

    # ── Legend ──
    legend_x, legend_y = 0.3, 3.0
    legend_items = [
        (C["embed"],     "Embedding / LM Head"),
        (C["attn"],      "Multi-Head Attention"),
        (C["dense_mlp"], "Dense MLP"),
        (C["gate"],      "MoE Gate (Router)"),
        (C["routed"],    "Routed Expert (active)"),
        ("#FFE0B2",      "Routed Expert (inactive)"),
        (C["shared"],    "Shared Expert"),
        (C["norm"],      "RMSNorm"),
    ]
    ax.text(legend_x, legend_y + 0.3, "Legend", fontsize=9, fontweight='bold',
            color=C["text_dark"])
    for i, (color, label) in enumerate(legend_items):
        y = legend_y - i * 0.35 - 0.1
        rect = FancyBboxPatch((legend_x, y), 0.4, 0.25, boxstyle="round,pad=0.02",
                              facecolor=color, edgecolor="#333", linewidth=0.8,
                              zorder=3)
        ax.add_patch(rect)
        ax.text(legend_x + 0.55, y + 0.12, label, fontsize=7.5, va='center',
                color=C["text_dark"])

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor=C["bg"])
    plt.close()
    print(f"[Architecture] Saved: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize DeepSeek-MoE architecture")
    parser.add_argument("--output_dir", type=str, default="expert_analysis_results",
                        help="Output directory")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, "model_architecture.png")
    draw_architecture(output_path)
