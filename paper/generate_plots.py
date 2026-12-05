"""Generate empirical vector PDF figures for the EXO-GEN technical report.

Outputs:
  1. paper/figures/fig3_throughput_scaling.pdf
     (a) Per-stage single-worker latency breakdown (Geometry, Textures, Render + I/O)
         comparing Baseline CPU NumPy vs. GPU MPS + Fast LOD on Apple Silicon.
     (b) Multi-worker throughput scaling (imgs/s and effective ms/stimulus across
         1, 2, and 4 workers at 224x224, plus 384x384 block sync and async prefetch wait).
  2. paper/figures/fig4_expression_action_matrix.pdf
     Quantitative annotated heatmap of EXPRESSION_MATRIX (10 ethological displays
     x 29 physiological action channels) imported directly from exogen.expressions.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from exogen.expressions import (
    CHANNEL_NAMES,
    EXPRESSION_LABELS,
    EXPRESSION_MATRIX,
    EXPRESSION_NAMES,
)

OUT_DIR = Path(__file__).resolve().parent / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
    "axes.edgecolor": "#2c3440",
    "axes.linewidth": 0.8,
    "xtick.color": "#1e242b",
    "ytick.color": "#1e242b",
    "text.color": "#161b22",
})


def make_fig3_throughput() -> Path:
    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(10.8, 3.85), gridspec_kw={"width_ratios": [1.05, 1.25], "wspace": 0.30}
    )

    # ---- Panel (a): Per-stage single-worker latency breakdown (384x384 Eevee, Apple Silicon) ----
    configs = [
        "Baseline CPU\n(High LOD, NumPy,\nPNG, 384 px)",
        "GPU Textures Only\n(High LOD, MPS,\nPNG, 384 px)",
        "Realtime Eevee\n(Fast LOD, MPS,\nJPEG, 384 px)",
        "Realtime HD\n(Fast LOD, MPS,\nJPEG, 512 px)",
    ]
    geom_ms = np.array([17.3, 17.3, 8.7, 8.7])
    tex_ms = np.array([109.0, 6.5, 6.5, 6.5])
    render_io_ms = np.array([71.8, 71.8, 53.2, 76.9])
    totals = geom_ms + tex_ms + render_io_ms

    y_pos = np.arange(len(configs))[::-1]
    bar_h = 0.54

    c_geom = "#355c7d"
    c_tex = "#c06c84"
    c_rio = "#6c8ebf"

    ax_a.barh(y_pos, geom_ms, height=bar_h, color=c_geom, edgecolor="white", linewidth=0.6, label="3D Geometry")
    ax_a.barh(y_pos, tex_ms, left=geom_ms, height=bar_h, color=c_tex, edgecolor="white", linewidth=0.6, label="3D Spherical PBR")
    ax_a.barh(
        y_pos,
        render_io_ms,
        left=geom_ms + tex_ms,
        height=bar_h,
        color=c_rio,
        edgecolor="white",
        linewidth=0.6,
        label="Eevee + Disk I/O",
    )

    # Annotate key sub-segments and total latency
    for idx, y in enumerate(y_pos):
        tot = totals[idx]
        if tex_ms[idx] > 28:
            ax_a.text(
                geom_ms[idx] + tex_ms[idx] * 0.5,
                y,
                f"{tex_ms[idx]:.1f} ms",
                va="center",
                ha="center",
                fontsize=7.5,
                color="white",
                fontweight="bold",
            )
        ax_a.text(
            geom_ms[idx] + tex_ms[idx] + render_io_ms[idx] * 0.5,
            y,
            f"{render_io_ms[idx]:.1f}",
            va="center",
            ha="center",
            fontsize=7.3,
            color="white",
            fontweight="bold",
        )
        speed_note = ""
        if idx == 2:
            speed_note = "  (2.9x)"
        ax_a.text(
            tot + 3.5,
            y,
            f"{tot:.1f} ms{speed_note}",
            va="center",
            ha="left",
            fontsize=8.0,
            fontweight="bold",
            color="#161b22",
        )

    # Highlight 16.8x texture speedup callout in clean right-hand whitespace
    ax_a.annotate(
        "MPS GPU basis:\n109.0 -> 6.5 ms (16.8x)",
        xy=(8.7 + 3.2, y_pos[2] + 0.16),
        xytext=(158.0, y_pos[2] + 0.14),
        va="center",
        fontsize=7.1,
        color="#7a2048",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#fdf2f8", edgecolor="#fbcfe8", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#7a2048", lw=0.95, connectionstyle="arc3,rad=0.18"),
    )

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(configs, fontsize=7.8)
    ax_a.set_xlabel("Per-Head Latency (ms, lower is faster)", fontsize=8.6, fontweight="bold")
    ax_a.set_xlim(0, 292)
    ax_a.xaxis.grid(True, linestyle="--", alpha=0.35, color="#8b949e")
    ax_a.set_axisbelow(True)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    ax_a.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#d0d7de", fontsize=7.3)
    ax_a.set_title("(a) Single-Worker Stage Breakdown", fontsize=9.5, fontweight="bold", loc="left", pad=8)

    # ---- Panel (b): Multi-Worker Scaling & Effective Stimulus Latency ----
    modes = [
        "1 Worker\n(224 px)",
        "2 Workers\n(224 px)",
        "4 Workers\n(224 px)",
        "4W Block\n(384 px)",
        "WebGL\n(512 px)",
        "4W Async\nPrefetch*",
    ]
    eff_ms = np.array([67.9, 37.5, 25.5, 45.3, 18.0, 0.04])
    imgs_per_s = np.array([14.7, 26.7, 39.2, 22.1, 55.6, np.nan])

    x = np.arange(len(modes))
    bar_colors = ["#4a6fa5", "#3b7a9e", "#1f7a8c", "#52796f", "#2b9348", "#d97706"]

    bars = ax_b.bar(x, eff_ms, width=0.55, color=bar_colors, edgecolor="white", linewidth=0.7, zorder=3)
    ax_b.set_ylabel("Effective Foreground Latency (ms / head)", fontsize=8.5, fontweight="bold", color="#1e242b")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(modes, fontsize=7.6)
    ax_b.set_ylim(0, 88)
    ax_b.yaxis.grid(True, linestyle="--", alpha=0.35, color="#8b949e", zorder=0)
    ax_b.set_axisbelow(True)
    ax_b.spines["top"].set_visible(False)

    for i, b in enumerate(bars):
        val = eff_ms[i]
        lbl = "<0.05 ms\n(0.21 ms enq.)" if i == 5 else f"{val:.1f} ms"
        y_txt = val + 1.8 if i < 5 else 2.2
        ax_b.text(
            b.get_x() + b.get_width() * 0.5,
            y_txt,
            lbl,
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color="#9a3412" if i == 5 else "#161b22",
        )

    # Twin axis for sustained throughput (imgs/s) on synchronous modes
    ax_b2 = ax_b.twinx()
    valid = ~np.isnan(imgs_per_s)
    ax_b2.plot(
        x[:3],
        imgs_per_s[:3],
        color="#b91c1c",
        marker="o",
        markersize=5.5,
        linewidth=1.8,
        label="Dataset Pool (imgs/s)",
        zorder=5,
    )
    ax_b2.scatter(
        x[3:5],
        imgs_per_s[3:5],
        color="#b91c1c",
        marker="D",
        s=32,
        zorder=5,
        label="Interactive Batch (imgs/s)",
    )
    for idx_pt in range(5):
        if idx_pt in (1, 3):
            dy = -6.0
        else:
            dy = 2.8
        ax_b2.text(
            x[idx_pt],
            imgs_per_s[idx_pt] + dy,
            f"{imgs_per_s[idx_pt]:.1f}/s",
            ha="center",
            va="bottom",
            fontsize=7.1,
            color="#991b1b",
            fontweight="bold",
        )

    ax_b2.set_ylabel("Sustained Throughput (images / s)", fontsize=8.5, fontweight="bold", color="#991b1b")
    ax_b2.tick_params(axis="y", colors="#991b1b")
    ax_b2.set_ylim(0, 68)
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["right"].set_color("#991b1b")

    ax_b.text(
        0.21,
        0.96,
        "1M dataset @ 224 px (4W): 7.09 h\n*Prefetch overlapped with 0.5 s trial",
        transform=ax_b.transAxes,
        va="top",
        ha="left",
        fontsize=7.1,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#f8fafc", edgecolor="#cbd5e1", alpha=0.94),
    )
    ax_b.set_title("(b) Parallel Throughput & Async Prefetch", fontsize=9.5, fontweight="bold", loc="left", pad=8)

    out_path = OUT_DIR / "fig3_throughput_scaling.pdf"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def make_fig4_expression_matrix() -> Path:
    M = EXPRESSION_MATRIX.copy()  # (10, 29)
    n_rows, n_cols = M.shape
    assert (n_rows, n_cols) == (10, 29)

    # Normalize the 2 pose columns (degrees, cols 27-28) to [-1, 1] scale ONLY for background color intensity,
    # while printing exact raw values (including degree signs on cols 27-28) inside every active cell.
    M_color = M.copy()
    M_color[:, 27:] = np.clip(M[:, 27:] / 4.2, -1.0, 1.0)

    fig, ax = plt.subplots(figsize=(12.4, 4.45))
    im = ax.imshow(M_color, cmap="RdBu_r", vmin=-1.05, vmax=1.05, aspect="auto")

    row_labels = [f"{i+1:02d} {EXPRESSION_NAMES[i]} ({EXPRESSION_LABELS[EXPRESSION_NAMES[i]]})" for i in range(n_rows)]
    col_labels = [c.replace("_deg", " (°)").replace("_", " ") for c in CHANNEL_NAMES]

    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels(row_labels, fontsize=8.0, fontweight="medium")
    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels(col_labels, rotation=45, ha="right", rotation_mode="anchor", fontsize=7.4)

    # Cell gridlines
    ax.set_xticks(np.arange(-0.5, n_cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_rows, 1), minor=True)
    ax.grid(which="minor", color="#e2e8f0", linestyle="-", linewidth=0.55)
    ax.tick_params(which="minor", bottom=False, left=False)

    # Annotate every non-zero entry with its exact coefficient
    for r in range(n_rows):
        for c in range(n_cols):
            val = float(M[r, c])
            if abs(val) < 1e-4:
                continue
            c_norm = abs(float(M_color[r, c]))
            txt_col = "white" if c_norm >= 0.56 else "#111827"
            if c >= 27:
                s = f"{val:+.1f}°"
            elif abs(val) >= 0.995:
                s = f"{val:+.1f}"
            else:
                s = f"{val:+.2f}".replace("+0.", "+.").replace("-0.", "-.")
            ax.text(
                c,
                r,
                s,
                ha="center",
                va="center",
                fontsize=6.0 if c >= 27 else 6.2,
                fontweight="bold" if c_norm >= 0.65 else "normal",
                color=txt_col,
            )

    # Anatomical channel group dividers & top bracket labels
    groups = [
        (0, 6, "Ocular & Pupil (7)"),
        (7, 10, "Cranio-Malar (4)"),
        (11, 13, "Resp./Gular (3)"),
        (14, 18, "Mandibular & Oral (5)"),
        (19, 21, "Append. (3)"),
        (22, 26, "Autonomic/Photonic (5)"),
        (27, 28, "Pose"),
    ]
    for g_idx, (c0, c1, title) in enumerate(groups):
        if g_idx > 0:
            ax.axvline(c0 - 0.5, color="#1e293b", linewidth=1.35)
        mid = 0.5 * (c0 + c1)
        ax.text(
            mid,
            -0.82,
            title,
            ha="center",
            va="bottom",
            fontsize=7.3,
            fontweight="bold",
            color="#1e293b",
            clip_on=False,
        )

    cbar = fig.colorbar(im, ax=ax, fraction=0.018, pad=0.018)
    cbar.set_label("Action Weight $W_{k,m}$ (Pose scaled / $4.2^\\circ$)", fontsize=7.8)
    cbar.ax.tick_params(labelsize=7.2)

    ax.set_title(
        "Projection Matrix $W \\in \\mathbb{R}^{10 \\times 29}$ Mapping Xenobiological Displays to Physiological Action Channels",
        fontsize=9.4,
        fontweight="bold",
        pad=24,
    )

    out_path = OUT_DIR / "fig4_expression_action_matrix.pdf"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    p3 = make_fig3_throughput()
    p4 = make_fig4_expression_matrix()
    print(f"Wrote {p3} ({p3.stat().st_size:,} bytes)")
    print(f"Wrote {p4} ({p4.stat().st_size:,} bytes)")
