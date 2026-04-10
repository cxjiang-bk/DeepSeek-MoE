"""
Model Architecture Visualization (Auto-detected)

Automatically reads model structure via config + named_modules() and generates
an architecture diagram. Works with any DeepSeek-MoE variant without hardcoding.

Usage:
    python visualize_architecture.py --model_path models/deepseek-moe-16b-base
    python visualize_architecture.py --model_path deepseek-ai/deepseek-moe-16b-chat
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import matplotlib.cm as cm
import numpy as np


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
    "routed_off":  "#FFE0B2",
    "shared":      "#1ABC9C",
    "layernorm":   "#B0BEC5",
    "arrow":       "#555555",
    "text_dark":   "#222222",
    "text_light":  "#FFFFFF",
    "layer_bg":    "#EDF2F7",
    "moe_bg":      "#FFF8E1",
    "sum":         "#8E44AD",
}


# ── Drawing helpers ────────────────────────────────────────────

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


def _arrow(ax, x1, y1, x2, y2, color=None, lw=1.5):
    if color is None:
        color = C["arrow"]
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color, lw=lw), zorder=2)


def _region(ax, x, y, w, h, label, color, fontsize=8):
    rect = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08",
                          facecolor=color, edgecolor="#888",
                          linewidth=1.0, linestyle='--', alpha=0.4, zorder=1)
    ax.add_patch(rect)
    if label:
        ax.text(x + 0.15, y + h - 0.25, label, fontsize=fontsize,
                fontstyle='italic', color="#555", zorder=2)


# ── Model structure extraction ─────────────────────────────────

def extract_model_info(model_path: str) -> dict:
    """
    Load model config and instantiate an empty model (no weights) to
    extract the full architecture structure.

    Returns a dict with all architecture information needed for drawing.
    """
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    # Add model path to sys.path for custom modeling code
    if os.path.isdir(model_path):
        sys.path.insert(0, model_path)

    print(f"[Arch] Loading config from: {model_path}")
    config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)

    print("[Arch] Instantiating empty model (no weights)...")
    model = AutoModelForCausalLM.from_config(config, trust_remote_code=True)
    model.eval()

    total_params = sum(p.numel() for p in model.parameters())

    info = {
        "model_type": getattr(config, "model_type", "unknown"),
        "total_params": total_params,
        "hidden_size": config.hidden_size,
        "num_hidden_layers": config.num_hidden_layers,
        "num_attention_heads": config.num_attention_heads,
        "num_kv_heads": getattr(config, "num_key_value_heads", config.num_attention_heads),
        "head_dim": config.hidden_size // config.num_attention_heads,
        "vocab_size": config.vocab_size,
        "max_position_embeddings": getattr(config, "max_position_embeddings", 0),
        "intermediate_size": getattr(config, "intermediate_size", 0),
        "hidden_act": getattr(config, "hidden_act", "unknown"),
        "norm_type": "",
        "layers": [],
    }

    # Extract norm type from model
    if hasattr(model, 'model') and hasattr(model.model, 'norm'):
        info["norm_type"] = type(model.model.norm).__name__

    # Extract embed info
    if hasattr(model, 'model') and hasattr(model.model, 'embed_tokens'):
        emb = model.model.embed_tokens
        info["embed_type"] = type(emb).__name__
        info["embed_dim"] = emb.embedding_dim

    # Extract lm_head info
    if hasattr(model, 'lm_head'):
        info["lm_head_type"] = type(model.lm_head).__name__

    # Detect layer structure: iterate all decoder layers
    decoder_layers = None
    if hasattr(model, 'model') and hasattr(model.model, 'layers'):
        decoder_layers = model.model.layers
    elif hasattr(model, 'transformer') and hasattr(model.transformer, 'h'):
        decoder_layers = model.transformer.h

    if decoder_layers is not None:
        for i, layer in enumerate(decoder_layers):
            layer_info = {
                "index": i,
                "type": type(layer).__name__,
                "is_moe": False,
            }

            # Detect attention
            attn = None
            for attr in ("self_attn", "attn", "attention"):
                if hasattr(layer, attr):
                    attn = getattr(layer, attr)
                    break
            if attn is not None:
                layer_info["attn_type"] = type(attn).__name__
                # Try to detect projections
                for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    proj = getattr(attn, proj_name, None)
                    if proj is not None and hasattr(proj, 'in_features'):
                        layer_info[f"attn_{proj_name}"] = (proj.in_features, proj.out_features)

            # Detect MLP / MoE
            mlp = None
            for attr in ("mlp", "feed_forward", "ffn"):
                if hasattr(layer, attr):
                    mlp = getattr(layer, attr)
                    break

            if mlp is not None:
                layer_info["mlp_type"] = type(mlp).__name__

                # Check for MoE components
                has_gate = hasattr(mlp, 'gate')
                has_experts = hasattr(mlp, 'experts')
                has_shared = hasattr(mlp, 'shared_experts')

                if has_gate or has_experts:
                    layer_info["is_moe"] = True

                    if has_experts:
                        experts = mlp.experts
                        n_experts = len(experts) if hasattr(experts, '__len__') else 0
                        layer_info["n_routed_experts"] = n_experts

                        if n_experts > 0:
                            e0 = experts[0]
                            expert_params = sum(p.numel() for p in e0.parameters())
                            layer_info["expert_params"] = expert_params
                            layer_info["expert_type"] = type(e0).__name__
                            # Extract expert dimensions
                            for proj_name in ("gate_proj", "up_proj", "down_proj",
                                              "w1", "w2", "w3"):
                                proj = getattr(e0, proj_name, None)
                                if proj is not None and hasattr(proj, 'in_features'):
                                    layer_info[f"expert_{proj_name}"] = (
                                        proj.in_features, proj.out_features)

                    if has_gate:
                        gate = mlp.gate
                        layer_info["gate_type"] = type(gate).__name__
                        gate_params = sum(p.numel() for p in gate.parameters())
                        layer_info["gate_params"] = gate_params
                        # Try to detect top_k
                        layer_info["top_k"] = getattr(gate, 'top_k',
                                                       getattr(config, 'num_experts_per_tok', 0))

                    if has_shared:
                        se = mlp.shared_experts
                        layer_info["has_shared_experts"] = True
                        layer_info["shared_type"] = type(se).__name__
                        shared_params = sum(p.numel() for p in se.parameters())
                        layer_info["shared_params"] = shared_params
                        n_shared = getattr(config, 'n_shared_experts', 0)
                        layer_info["n_shared_experts"] = n_shared
                        # Extract shared expert dimensions
                        for proj_name in ("gate_proj", "up_proj", "down_proj",
                                          "w1", "w2", "w3"):
                            proj = getattr(se, proj_name, None)
                            if proj is not None and hasattr(proj, 'in_features'):
                                layer_info[f"shared_{proj_name}"] = (
                                    proj.in_features, proj.out_features)
                    else:
                        layer_info["has_shared_experts"] = False

                else:
                    # Dense MLP
                    for proj_name in ("gate_proj", "up_proj", "down_proj",
                                      "fc1", "fc2", "w1", "w2", "w3"):
                        proj = getattr(mlp, proj_name, None)
                        if proj is not None and hasattr(proj, 'in_features'):
                            layer_info[f"mlp_{proj_name}"] = (
                                proj.in_features, proj.out_features)

            info["layers"].append(layer_info)

    # Summary counts
    dense_layers = [l for l in info["layers"] if not l["is_moe"]]
    moe_layers = [l for l in info["layers"] if l["is_moe"]]
    info["n_dense_layers"] = len(dense_layers)
    info["n_moe_layers"] = len(moe_layers)
    info["dense_indices"] = [l["index"] for l in dense_layers]
    info["moe_indices"] = [l["index"] for l in moe_layers]

    del model
    if 'torch' in dir():
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"[Arch] Extracted: {info['num_hidden_layers']} layers "
          f"({info['n_dense_layers']} dense, {info['n_moe_layers']} MoE), "
          f"{info['total_params']/1e9:.2f}B params")

    return info


# ── Drawing ────────────────────────────────────────────────────

def draw_architecture(info: dict, output_path: str):
    """Generate architecture diagram from auto-extracted model info."""

    fig, ax = plt.subplots(1, 1, figsize=(22, 16))
    fig.patch.set_facecolor(C["bg"])
    ax.set_facecolor(C["bg"])
    ax.set_xlim(-1, 23)
    ax.set_ylim(-1, 17)
    ax.set_aspect('equal')
    ax.axis('off')

    H = info["hidden_size"]
    V = info["vocab_size"]
    n_heads = info["num_attention_heads"]
    n_kv = info["num_kv_heads"]
    head_dim = info["head_dim"]
    n_layers = info["num_hidden_layers"]
    total_p = info["total_params"]

    # Get representative layers
    dense_l = info["layers"][info["dense_indices"][0]] if info["dense_indices"] else None
    moe_l = info["layers"][info["moe_indices"][0]] if info["moe_indices"] else None

    # ── Title ──
    title_parts = [
        f"{n_layers} layers",
        f"{H} hidden dim",
    ]
    if moe_l:
        n_exp = moe_l.get("n_routed_experts", 0)
        top_k = moe_l.get("top_k", 0)
        n_sh = moe_l.get("n_shared_experts", 0)
        title_parts += [
            f"{n_exp} routed experts",
            f"{n_sh} shared experts",
            f"top-{top_k} routing",
        ]
    title_parts.append(f"{total_p/1e9:.1f}B params")

    model_name = info.get("model_type", "Model").replace("_", "-").title()
    ax.text(11, 16.3, f"{model_name} — Model Architecture",
            ha='center', va='center', fontsize=18, fontweight='bold',
            color=C["text_dark"])
    ax.text(11, 15.8, "  |  ".join(title_parts),
            ha='center', va='center', fontsize=10, color="#666")

    # ================================================================
    # LEFT: Overall Pipeline
    # ================================================================
    px, pw = 0.5, 4.0
    ph = 1.0

    ax.text(px + pw / 2, 14.8, "Input Token IDs", ha='center', fontsize=9,
            color="#666", fontstyle='italic')
    _arrow(ax, px + pw / 2, 14.6, px + pw / 2, 14.1)

    # Embedding
    _box(ax, px, 13.1, pw, ph, "Embedding", C["embed"], fontsize=11,
         sublabel=f"vocab={V} x {H}")
    _arrow(ax, px + pw / 2, 13.1, px + pw / 2, 12.5)

    # Dense layers
    if info["n_dense_layers"] > 0:
        _region(ax, px - 0.15, 10.7, pw + 0.3, 1.8, "", C["layer_bg"])
        dense_range = f"Layer {info['dense_indices'][0]}"
        if len(info["dense_indices"]) > 1:
            dense_range = f"Layers {info['dense_indices'][0]}-{info['dense_indices'][-1]}"
        _box(ax, px, 11.1, pw, ph, f"{dense_range} (Dense)", C["dense_mlp"],
             fontsize=11, sublabel="Attention + Dense MLP")
        ax.text(px + pw + 0.2, 11.6, f"x {info['n_dense_layers']}",
                fontsize=9, color="#888")
        _arrow(ax, px + pw / 2, 11.1, px + pw / 2, 10.4)

    # MoE layers
    if info["n_moe_layers"] > 0:
        _region(ax, px - 0.15, 8.0, pw + 0.3, 2.4, "", C["moe_bg"])
        moe_range = f"Layers {info['moe_indices'][0]}-{info['moe_indices'][-1]}"
        _box(ax, px, 8.6, pw, ph, f"{moe_range} (MoE)", C["routed"],
             fontsize=11, sublabel="Attention + MoE MLP")
        ax.text(px + pw + 0.2, 9.3, f"x {info['n_moe_layers']}",
                fontsize=9, color="#888")
        _arrow(ax, px + pw / 2, 8.6, px + pw / 2, 7.9)

    # Norm
    norm_label = info.get("norm_type", "Norm")
    _box(ax, px, 6.6, pw, 0.8, norm_label, C["norm"], fontsize=11)
    _arrow(ax, px + pw / 2, 6.6, px + pw / 2, 6.0)

    # LM Head
    _box(ax, px, 5.0, pw, ph, "LM Head", C["lm_head"], fontsize=11,
         sublabel=f"Linear -> {V}")
    _arrow(ax, px + pw / 2, 5.0, px + pw / 2, 4.4)
    ax.text(px + pw / 2, 4.0, "Output Logits", ha='center', fontsize=9,
            color="#666", fontstyle='italic')

    # ================================================================
    # MIDDLE: Dense Layer Detail
    # ================================================================
    if dense_l:
        dx, dw = 6.5, 3.2

        ax.text(dx + dw / 2, 15.2,
                f"Dense Layer (Layer {dense_l['index']})", ha='center',
                fontsize=13, fontweight='bold', color=C["text_dark"])
        _region(ax, dx - 0.2, 8.3, dw + 0.4, 6.7, "", C["layer_bg"])

        ax.text(dx + dw / 2, 14.7, "hidden states", ha='center', fontsize=8,
                color="#888", fontstyle='italic')
        _arrow(ax, dx + dw / 2, 14.5, dx + dw / 2, 14.1, lw=1.0)

        _box(ax, dx, 13.4, dw, 0.6, f"{norm_label} (pre-attn)", C["layernorm"],
             fontsize=8, textcolor=C["text_dark"])
        _arrow(ax, dx + dw / 2, 13.4, dx + dw / 2, 12.9, lw=1.0)

        attn_sub = f"{n_heads} heads, dim={head_dim}"
        if n_kv != n_heads:
            attn_sub = f"{n_heads}Q / {n_kv}KV heads, dim={head_dim}"
        attn_label = dense_l.get("attn_type", "Attention")
        _box(ax, dx, 12.0, dw, 0.8, "Multi-Head Attention", C["attn"],
             fontsize=10, sublabel=attn_sub)
        _arrow(ax, dx + dw / 2, 12.0, dx + dw / 2, 11.5, lw=1.0)

        ax.text(dx + dw / 2, 11.3, "+ residual", ha='center', fontsize=7,
                color="#888")
        _arrow(ax, dx + dw / 2, 11.1, dx + dw / 2, 10.7, lw=1.0)

        _box(ax, dx, 10.0, dw, 0.6, f"{norm_label} (post-attn)", C["layernorm"],
             fontsize=8, textcolor=C["text_dark"])
        _arrow(ax, dx + dw / 2, 10.0, dx + dw / 2, 9.5, lw=1.0)

        # Dense MLP dimensions
        inter = info["intermediate_size"]
        mlp_sub = f"{H} -> {inter} -> {H}"
        act = info.get("hidden_act", "")
        mlp_label = f"Dense MLP ({act.upper()})" if act else "Dense MLP"
        _box(ax, dx, 8.8, dw, 0.7, mlp_label, C["dense_mlp"],
             fontsize=9, sublabel=mlp_sub)
        ax.text(dx + dw / 2, 8.5, "+ residual -> output", ha='center',
                fontsize=7, color="#888")

    # ================================================================
    # RIGHT: MoE Layer Detail
    # ================================================================
    if moe_l:
        mx, mw = 11.5, 10.5

        ax.text(mx + mw / 2, 15.2,
                f"MoE Layer (Layers {info['moe_indices'][0]}-{info['moe_indices'][-1]})",
                ha='center', fontsize=13, fontweight='bold', color=C["text_dark"])
        _region(ax, mx - 0.2, 0.8, mw + 0.4, 14.2, "", C["moe_bg"])

        ax.text(mx + mw / 2, 14.7, "hidden states", ha='center', fontsize=8,
                color="#888", fontstyle='italic')
        _arrow(ax, mx + mw / 2, 14.5, mx + mw / 2, 14.1, lw=1.0)

        _box(ax, mx + 2.5, 13.4, 5.5, 0.6, f"{norm_label} (pre-attn)",
             C["layernorm"], fontsize=8, textcolor=C["text_dark"])
        _arrow(ax, mx + mw / 2, 13.4, mx + mw / 2, 12.9, lw=1.0)

        attn_sub = f"{n_heads} heads, dim={head_dim}"
        if n_kv != n_heads:
            attn_sub = f"{n_heads}Q / {n_kv}KV heads, dim={head_dim}"
        _box(ax, mx + 2.5, 12.0, 5.5, 0.8, "Multi-Head Attention", C["attn"],
             fontsize=10, sublabel=attn_sub)
        _arrow(ax, mx + mw / 2, 12.0, mx + mw / 2, 11.5, lw=1.0)

        ax.text(mx + mw / 2, 11.3, "+ residual", ha='center', fontsize=7,
                color="#888")
        _arrow(ax, mx + mw / 2, 11.1, mx + mw / 2, 10.7, lw=1.0)

        _box(ax, mx + 2.5, 10.0, 5.5, 0.6, f"{norm_label} (post-attn)",
             C["layernorm"], fontsize=8, textcolor=C["text_dark"])

        # Split arrows to Gate and Shared
        _arrow(ax, mx + mw / 2, 10.0, mx + 2.0, 9.0, lw=1.0)
        has_shared = moe_l.get("has_shared_experts", False)
        if has_shared:
            _arrow(ax, mx + mw / 2, 10.0, mx + 8.5, 9.0, lw=1.0)

        # MoE Gate
        n_exp = moe_l.get("n_routed_experts", 0)
        top_k = moe_l.get("top_k", 0)
        gate_type = moe_l.get("gate_type", "Gate")
        _box(ax, mx + 0.3, 8.0, 3.5, 0.9, f"{gate_type}", C["gate"],
             fontsize=10, sublabel=f"Linear({H}, {n_exp}) -> top-{top_k}")
        ax.text(mx + 2.05, 7.6, f"routing scores -> select top-{top_k}",
                ha='center', fontsize=7, color="#888", fontstyle='italic')

        # Shared Experts
        if has_shared:
            n_sh = moe_l.get("n_shared_experts", 0)
            shared_dims = ""
            sg = moe_l.get("shared_gate_proj", None)
            sd = moe_l.get("shared_down_proj", None)
            if sg and sd:
                shared_dims = f"{sg[0]}->{sg[1]}->{sd[1]}"
            _box(ax, mx + 7.0, 8.0, 3.2, 0.9, "Shared Experts", C["shared"],
                 fontsize=10, sublabel=f"x {n_sh}  (always active)")
            if shared_dims:
                ax.text(mx + 8.6, 7.6, shared_dims, ha='center',
                        fontsize=7, color="#888", fontstyle='italic')

        # Arrow from Gate to Routed Experts
        _arrow(ax, mx + 2.05, 8.0, mx + 2.05, 7.0, lw=1.0)

        # Routed Expert Grid
        # Determine grid dimensions
        cols = 8
        rows = (n_exp + cols - 1) // cols
        ex_w, ex_h = 0.57, 0.45
        gap_x, gap_y = 0.08, 0.06
        expert_x0 = mx + 0.1
        grid_h = rows * (ex_h + gap_y) + 0.7
        expert_y0 = max(3.0, 7.0 - grid_h)

        # Select some "active" experts for illustration
        active_set = set()
        if n_exp > 0 and top_k > 0:
            step = max(1, n_exp // top_k)
            active_set = {i * step + step // 2 for i in range(top_k)
                          if i * step + step // 2 < n_exp}

        expert_params = moe_l.get("expert_params", 0)
        expert_dims = ""
        eg = moe_l.get("expert_gate_proj", None)
        ed = moe_l.get("expert_down_proj", None)
        if eg and ed:
            expert_dims = f"{eg[0]} -> {eg[1]} -> {ed[1]}"

        region_label = (f"{n_exp} Routed Experts "
                        f"(top-{top_k} selected per token)")
        _region(ax, expert_x0 - 0.15, expert_y0 - 0.2,
                cols * (ex_w + gap_x) + 0.2, grid_h,
                region_label, "#FFF3E0", fontsize=8)

        for i in range(n_exp):
            row = (rows - 1) - i // cols
            col = i % cols
            ex = expert_x0 + col * (ex_w + gap_x)
            ey = expert_y0 + row * (ex_h + gap_y)
            if i in active_set:
                color = C["routed"]
                alpha = 1.0
                tc = "white"
            else:
                color = C["routed_off"]
                alpha = 0.7
                tc = "#333"
            _box(ax, ex, ey, ex_w, ex_h, f"E{i}", color, fontsize=5.5,
                 textcolor=tc, alpha=alpha, linewidth=0.8)

        # Expert detail label
        detail_lines = f"Each expert:\n{moe_l.get('expert_type', 'MLP')}"
        if expert_dims:
            detail_lines += f"\n{expert_dims}"
        if expert_params > 0:
            detail_lines += f"\n({expert_params/1e6:.2f}M params)"
        ax.text(mx + 5.9, expert_y0,
                detail_lines, ha='left', va='bottom', fontsize=8, color="#666",
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                          edgecolor='#ccc', alpha=0.9))

        # Arrows to weighted sum
        sum_y = expert_y0 - 0.8
        _arrow(ax, mx + 2.3, expert_y0, mx + 2.3, sum_y + 0.6, lw=1.0)
        if has_shared:
            _arrow(ax, mx + 8.6, 8.0, mx + 8.6, sum_y + 0.6, lw=1.0)

        sum_label = "weighted_sum(routed)"
        if has_shared:
            sum_label += " + shared"
        _box(ax, mx + 2.0, sum_y, 7.0, 0.6, sum_label, C["sum"], fontsize=9)
        ax.text(mx + mw / 2, sum_y - 0.15, "+ residual -> output",
                ha='center', fontsize=7, color="#888")

    # ── Legend ──
    legend_x, legend_y = 0.3, 3.0
    legend_items = [
        (C["embed"],      "Embedding / LM Head"),
        (C["attn"],       "Multi-Head Attention"),
        (C["dense_mlp"],  "Dense MLP"),
    ]
    if moe_l:
        legend_items += [
            (C["gate"],       "MoE Gate (Router)"),
            (C["routed"],     "Routed Expert (active)"),
            (C["routed_off"], "Routed Expert (inactive)"),
        ]
        if moe_l.get("has_shared_experts"):
            legend_items.append((C["shared"], "Shared Expert"))
    legend_items += [
        (C["norm"],       info.get("norm_type", "Norm")),
    ]

    ax.text(legend_x, legend_y + 0.3, "Legend", fontsize=9, fontweight='bold',
            color=C["text_dark"])
    for i, (color, label) in enumerate(legend_items):
        y = legend_y - i * 0.35 - 0.1
        rect = FancyBboxPatch((legend_x, y), 0.4, 0.25,
                              boxstyle="round,pad=0.02",
                              facecolor=color, edgecolor="#333", linewidth=0.8,
                              zorder=3)
        ax.add_patch(rect)
        ax.text(legend_x + 0.55, y + 0.12, label, fontsize=7.5, va='center',
                color=C["text_dark"])

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches='tight', facecolor=C["bg"])
    plt.close()
    print(f"[Arch] Saved: {output_path}")


# ── CLI ────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Auto-generate model architecture diagram from model config")
    parser.add_argument("--model_path", type=str,
                        default="models/deepseek-moe-16b-base",
                        help="Path to model directory or HuggingFace model name")
    parser.add_argument("--output_dir", type=str,
                        default="expert_analysis_results",
                        help="Output directory")
    parser.add_argument("--output_name", type=str,
                        default="model_architecture.png",
                        help="Output filename")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, args.output_name)

    info = extract_model_info(args.model_path)
    draw_architecture(info, output_path)


if __name__ == "__main__":
    main()
