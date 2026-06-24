import os
import json
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


OUTPUT_DIR = Path(__file__).resolve().parent
REPO_ROOT = OUTPUT_DIR.parents[1]


def add_box(ax, xy, width, height, text, facecolor="#eff6ff", edgecolor="#2563eb", fontsize=10):
    box = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.012,rounding_size=0.025",
        linewidth=1.5,
        edgecolor=edgecolor,
        facecolor=facecolor,
        zorder=2,
    )
    ax.add_patch(box)
    ax.text(
        xy[0] + width / 2,
        xy[1] + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color="#0f172a",
        linespacing=1.25,
        zorder=4,
    )


def add_arrow(ax, start, end, color="#475569"):
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=13,
        linewidth=1.3,
        color=color,
        shrinkA=3,
        shrinkB=3,
        zorder=5,
    )
    ax.add_patch(arrow)


def plot_model_architecture():
    fig, ax = plt.subplots(figsize=(12, 10.5), dpi=180)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5,
        0.97,
        "MiniMind 1.13B Causal LM Architecture",
        ha="center",
        va="top",
        fontsize=17,
        fontweight="bold",
        color="#0f172a",
    )
    ax.text(
        0.5,
        0.925,
        "Decoder-only Transformer | hidden=2048 | layers=22 | heads=16 | kv_heads=4 | max_seq_len=1024 | vocab=6400",
        ha="center",
        va="top",
        fontsize=10.5,
        color="#475569",
    )

    x = 0.12
    w = 0.28
    h = 0.075
    pipeline_y = [0.81, 0.675, 0.54, 0.405, 0.27]
    pipeline = [
        ("Input ids", "tokenized prompt", "#f8fafc", "#64748b"),
        ("Token Embedding", "vocab=6400, dim=2048", "#eff6ff", "#2563eb"),
        ("Decoder Block x22", "pre-norm residual stack", "#ecfeff", "#0891b2"),
        ("Final RMSNorm", "eps=1e-6", "#fefce8", "#ca8a04"),
        ("LM Head / Logits", "tied embedding, vocab=6400", "#fce7f3", "#db2777"),
    ]

    for idx, (title, subtitle, face, edge) in enumerate(pipeline):
        y = pipeline_y[idx]
        add_box(ax, (x, y), w, h, f"{title}\n{subtitle}", face, edge, 10)
        if idx < len(pipeline) - 1:
            add_arrow(ax, (x + w / 2, y), (x + w / 2, pipeline_y[idx + 1] + h))

    block_x = 0.50
    block_y = 0.17
    block_w = 0.40
    block_h = 0.68
    outer = FancyBboxPatch(
        (block_x, block_y),
        block_w,
        block_h,
        boxstyle="round,pad=0.02,rounding_size=0.025",
        linewidth=1.6,
        edgecolor="#334155",
        facecolor="#ffffff",
        zorder=1,
    )
    ax.add_patch(outer)
    ax.text(
        block_x + block_w / 2,
        block_y + block_h - 0.035,
        "One Decoder Block",
        ha="center",
        va="center",
        fontsize=12,
        fontweight="bold",
        color="#0f172a",
    )
    ax.text(
        block_x + block_w / 2,
        block_y + block_h - 0.065,
        "repeated 22 times",
        ha="center",
        va="center",
        fontsize=9,
        color="#64748b",
    )

    step_x = block_x + 0.05
    step_w = block_w - 0.10
    step_h = 0.070
    ys = [0.665, 0.540, 0.415, 0.290, 0.180]
    steps = [
        ("RMSNorm", "#fefce8", "#ca8a04"),
        ("GQA Self-Attention\nq=16, kv=4 | RoPE + q/k norm", "#eef2ff", "#4f46e5"),
        ("Residual Add", "#f8fafc", "#64748b"),
        ("RMSNorm + SwiGLU FFN\nintermediate=6464", "#f0fdf4", "#16a34a"),
        ("Residual Add", "#f8fafc", "#64748b"),
    ]
    for idx, (text, face, edge) in enumerate(steps):
        add_box(ax, (step_x, ys[idx]), step_w, step_h, text, face, edge, 8.8)
        if idx < len(steps) - 1:
            add_arrow(ax, (step_x + step_w / 2, ys[idx]), (step_x + step_w / 2, ys[idx + 1] + step_h))

    add_arrow(ax, (x + w, pipeline_y[2] + h / 2), (block_x, pipeline_y[2] + h / 2), "#0891b2")

    ax.text(
        0.5,
        0.125,
        "Block formula: x = x + Attention(RMSNorm(x)); x = x + FFN(RMSNorm(x))",
        ha="center",
        fontsize=10,
        color="#334155",
    )
    ax.text(
        0.5,
        0.085,
        "Pretrain params: 1117.62M | SFT merged params: ~1130M | MoE disabled",
        ha="center",
        fontsize=10,
        color="#475569",
    )
    ax.text(
        0.5,
        0.050,
        "Causal LM output: next-token logits over vocab=6400",
        ha="center",
        fontsize=9.5,
        color="#64748b",
    )

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "model_architecture.png", bbox_inches="tight")
    plt.close(fig)


def plot_sft_ablation():
    labels = ["bs4\nacc4\nfp32", "bs8\nacc2\nbf16", "bs16\nacc1\nckpt"]
    peak_memory = [17.4, 23.49, 9.5]
    step_time = [0.85, 0.81, 1.06]
    tokens_s = [38583, 40414, 30870]
    mfu = [85.8, 89.5, 68.5]
    colors = ["#94a3b8", "#16a34a", "#f97316"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=170)
    fig.suptitle("LoRA SFT Configuration Ablation", fontsize=16, fontweight="bold", color="#0f172a")

    panels = [
        (axes[0, 0], peak_memory, "Peak memory / GPU", "GB", "{:.2f}"),
        (axes[0, 1], step_time, "Step time", "s", "{:.2f}"),
        (axes[1, 0], tokens_s, "Throughput", "tokens/s", "{:,.0f}"),
        (axes[1, 1], mfu, "MFU", "%", "{:.1f}"),
    ]

    for ax, values, title, ylabel, fmt in panels:
        bars = ax.bar(labels, values, color=colors, width=0.62)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.4)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                fmt.format(value),
                ha="center",
                va="bottom",
                fontsize=9,
                color="#0f172a",
            )

    axes[0, 0].annotate(
        "final config\nbest throughput",
        xy=(1, peak_memory[1]),
        xytext=(1.35, peak_memory[1] * 0.88),
        arrowprops={"arrowstyle": "->", "color": "#15803d"},
        fontsize=9,
        color="#15803d",
    )
    axes[0, 1].annotate(
        "checkpointing slows down",
        xy=(2, step_time[2]),
        xytext=(1.25, step_time[2] * 1.02),
        arrowprops={"arrowstyle": "->", "color": "#c2410c"},
        fontsize=9,
        color="#c2410c",
    )

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUTPUT_DIR / "sft_ablation_step_time_memory.png", bbox_inches="tight")
    plt.close(fig)


def plot_vllm_batch_saturation():
    batch = [1, 8, 32, 64, 128, 256, 512, 1024]
    tps = [277.65, 1748.81, 6178.81, 10795.00, 17097.56, 23481.58, 22570.00, 21737.84]
    latency = [0.401, 0.556, 0.608, 0.694, 0.870, 1.273, 2.647, 5.491]

    fig, ax1 = plt.subplots(figsize=(11, 6), dpi=170)
    ax2 = ax1.twinx()

    ax1.plot(batch, tps, marker="o", linewidth=2.2, color="#2563eb", label="output tokens/s")
    ax2.plot(batch, latency, marker="s", linewidth=2.0, color="#dc2626", label="batch latency")

    ax1.set_xscale("log", base=2)
    ax1.set_xticks(batch)
    ax1.set_xticklabels([str(x) for x in batch])
    ax1.set_xlabel("Batch size")
    ax1.set_ylabel("Output tokens/s", color="#2563eb")
    ax2.set_ylabel("Batch latency median (s)", color="#dc2626")
    ax1.tick_params(axis="y", labelcolor="#2563eb")
    ax2.tick_params(axis="y", labelcolor="#dc2626")
    ax1.grid(True, which="both", linestyle="--", linewidth=0.6, alpha=0.42)
    ax1.set_title("vLLM Static Batch Saturation Sweep", fontsize=15, fontweight="bold")

    best_idx = tps.index(max(tps))
    ax1.scatter([batch[best_idx]], [tps[best_idx]], s=95, color="#16a34a", zorder=5)
    ax1.annotate(
        "best throughput\nbatch=256\n23.48K tok/s",
        xy=(batch[best_idx], tps[best_idx]),
        xytext=(105, tps[best_idx] * 0.82),
        arrowprops={"arrowstyle": "->", "color": "#15803d"},
        fontsize=9.5,
        color="#15803d",
    )
    ax2.annotate(
        "latency rises sharply",
        xy=(512, latency[6]),
        xytext=(180, latency[6] * 1.25),
        arrowprops={"arrowstyle": "->", "color": "#b91c1c"},
        fontsize=9.5,
        color="#b91c1c",
    )

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "vllm_batch_saturation.png", bbox_inches="tight")
    plt.close(fig)


def load_server_streaming_results():
    paths = [
        REPO_ROOT / "metrics" / "vllm_server_streaming_benchmark.json",
        REPO_ROOT / "metrics" / "vllm_server_streaming_benchmark2.json",
    ]
    merged = {}
    for path in paths:
        if not path.exists():
            continue
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for row in data["results"]:
            key = (row["scenario"], int(row["concurrency"]))
            summary = row["summary"]
            # Later files override duplicated concurrency points; this keeps the
            # high-concurrency sweep internally consistent.
            merged[key] = {
                "scenario": row["scenario"],
                "concurrency": int(row["concurrency"]),
                "output_tokens_per_s": float(summary["output_tokens_per_s"]),
                "ttft_p95_s": float(summary["ttft_s"]["p95"]),
                "latency_p95_s": float(summary["total_latency_s"]["p95"]),
            }
    by_scenario = {}
    for row in merged.values():
        by_scenario.setdefault(row["scenario"], []).append(row)
    for rows in by_scenario.values():
        rows.sort(key=lambda item: item["concurrency"])
    return by_scenario


def plot_server_streaming_metric(filename, title, ylabel, value_key, scale=1.0, unit_suffix=""):
    by_scenario = load_server_streaming_results()
    styles = {
        "no_prefix": ("#2563eb", "o"),
        "short_prefix": ("#16a34a", "s"),
        "long_prefix": ("#dc2626", "^"),
    }

    fig, ax = plt.subplots(figsize=(10.5, 6), dpi=170)
    for scenario in ["no_prefix", "short_prefix", "long_prefix"]:
        rows = by_scenario.get(scenario, [])
        if not rows:
            continue
        color, marker = styles[scenario]
        x = [row["concurrency"] for row in rows]
        y = [row[value_key] * scale for row in rows]
        ax.plot(x, y, marker=marker, linewidth=2.1, markersize=5.5, color=color, label=scenario)

    ax.set_title(title, fontsize=15, fontweight="bold")
    ax.set_xlabel("Concurrency")
    ax.set_ylabel(ylabel)
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64, 96, 128, 160, 192])
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.42)
    ax.legend()

    if value_key == "output_tokens_per_s":
        ax.annotate(
            "highest: no_prefix @192\n17.22K tok/s",
            xy=(192, 17224.17),
            xytext=(105, 15000),
            arrowprops={"arrowstyle": "->", "color": "#1d4ed8"},
            fontsize=9,
            color="#1d4ed8",
        )
    elif value_key == "ttft_p95_s":
        ax.annotate(
            "tail latency rises\nwith concurrency",
            xy=(192, 0.5122 * scale),
            xytext=(95, 0.43 * scale),
            arrowprops={"arrowstyle": "->", "color": "#b91c1c"},
            fontsize=9,
            color="#b91c1c",
        )

    if unit_suffix:
        ticks = ax.get_yticks()
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{tick:g}{unit_suffix}" for tick in ticks])

    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / filename, bbox_inches="tight")
    plt.close(fig)


def plot_server_streaming_curves():
    plot_server_streaming_metric(
        "vllm_server_output_tps.png",
        "vLLM Server Streaming Throughput",
        "Output tokens/s",
        "output_tokens_per_s",
    )
    plot_server_streaming_metric(
        "vllm_server_ttft_p95.png",
        "vLLM Server Streaming TTFT p95",
        "TTFT p95 (ms)",
        "ttft_p95_s",
        scale=1000.0,
        unit_suffix="ms",
    )
    plot_server_streaming_metric(
        "vllm_server_latency_p95.png",
        "vLLM Server Streaming Latency p95",
        "Latency p95 (s)",
        "latency_p95_s",
    )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_model_architecture()
    plot_sft_ablation()
    plot_vllm_batch_saturation()
    plot_server_streaming_curves()
    for name in [
        "model_architecture.png",
        "sft_ablation_step_time_memory.png",
        "vllm_batch_saturation.png",
        "vllm_server_output_tps.png",
        "vllm_server_ttft_p95.png",
        "vllm_server_latency_p95.png",
    ]:
        print(OUTPUT_DIR / name)


if __name__ == "__main__":
    main()
