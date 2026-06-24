import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


REPO_ROOT = Path(__file__).resolve().parents[2]
# DEFAULT_LOG_PATH = REPO_ROOT / "deepspeed" / "ds_logs" / "metrics_20260611_093527.jsonl"
DEFAULT_LOG_PATH = REPO_ROOT / "sft" / "logs" / "metrics_20260622_033820.jsonl"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent


def display_path(path):
    path = Path(path)
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid json at line {line_no}: {exc}") from exc
    if not rows:
        raise RuntimeError(f"no rows found in {path}")
    return rows


def ema(values, alpha):
    result = []
    current = None
    for value in values:
        if current is None:
            current = value
        else:
            current = alpha * value + (1.0 - alpha) * current
        result.append(current)
    return result


def get_float(row, key):
    value = row.get(key)
    if value is None:
        return None
    return float(value)


def require_field(rows, key):
    missing = [i for i, row in enumerate(rows, start=1) if key not in row]
    if missing:
        raise KeyError(f"missing field {key!r} in {len(missing)} rows, first missing line index={missing[0]}")


def plot_line(x, y, title, ylabel, output_path, color="#2563eb"):
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=160)
    ax.plot(x, y, color=color, linewidth=1.8)
    ax.set_title(title)
    ax.set_xlabel("Global optimizer step")
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.45)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_dual_loss(x, loss, ema_loss, output_path):
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=160)
    ax.plot(x, loss, color="#94a3b8", linewidth=1.0, alpha=0.55, label="raw loss")
    ax.plot(x, ema_loss, color="#dc2626", linewidth=2.0, label="EMA loss")
    ax.set_title("Pretrain EMA loss")
    ax.set_xlabel("Global optimizer step")
    ax.set_ylabel("Loss")
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.45)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Plot pretrain metrics from DeepSpeed interval metrics jsonl.")
    parser.add_argument("--log_path", default=str(DEFAULT_LOG_PATH))
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--ema_span", type=float, default=10.0,
                        help="EMA span for loss. alpha = 2 / (span + 1).")
    parser.add_argument("--ema_alpha", type=float, default=None,
                        help="Override EMA alpha directly.")
    args = parser.parse_args()

    log_path = Path(args.log_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = read_jsonl(log_path)
    for key in [
        "global_opt_step",
        "loss",
        "learning_rate",
        "interval_global_tokens_per_step",
        "interval_global_step_time_max_s",
        "interval_achieved_mfu",
        "peak_memory_max_GB",
    ]:
        require_field(rows, key)

    steps = [int(row["global_opt_step"]) for row in rows]
    loss = [get_float(row, "loss") for row in rows]
    learning_rate = [get_float(row, "learning_rate") for row in rows]
    step_time = [get_float(row, "interval_global_step_time_max_s") for row in rows]
    mfu = [get_float(row, "interval_achieved_mfu") for row in rows]
    memory = [get_float(row, "peak_memory_max_GB") for row in rows]
    tokens_per_second = [
        get_float(row, "interval_global_tokens_per_step") / get_float(row, "interval_global_step_time_max_s")
        for row in rows
    ]

    alpha = args.ema_alpha
    if alpha is None:
        if args.ema_span <= 0:
            raise ValueError("--ema_span must be positive")
        alpha = 2.0 / (args.ema_span + 1.0)
    if not 0 < alpha <= 1:
        raise ValueError("--ema_alpha must be in (0, 1]")
    ema_loss = ema(loss, alpha)

    outputs = {
        "pretrain_ema_loss.png": lambda p: plot_dual_loss(steps, loss, ema_loss, p),
        "pretrain_learning_rate.png": lambda p: plot_line(
            steps, learning_rate, "Pretrain learning rate", "Learning rate", p, "#16a34a"),
        "pretrain_interval_tokens_per_second.png": lambda p: plot_line(
            steps, tokens_per_second, "Pretrain interval tokens/sec", "Interval tokens/sec", p, "#2563eb"),
        "pretrain_interval_step_time.png": lambda p: plot_line(
            steps, step_time, "Pretrain interval step time", "Interval step time (s)", p, "#9333ea"),
        "pretrain_interval_mfu.png": lambda p: plot_line(
            steps, mfu, "Pretrain interval MFU", "Interval MFU (%)", p, "#ea580c"),
        "pretrain_peak_memory.png": lambda p: plot_line(
            steps, memory, "Pretrain peak memory", "Peak memory max (GB)", p, "#0f766e"),
    }

    for filename, draw in outputs.items():
        path = output_dir / filename
        draw(path)
        print(path)

    summary = {
        "log_path": display_path(log_path),
        "rows": len(rows),
        "first_step": steps[0],
        "last_step": steps[-1],
        "ema_alpha": alpha,
        "ema_span": args.ema_span if args.ema_alpha is None else None,
        "output_dir": display_path(output_dir),
    }
    with open(output_dir / "pretrain_metrics_plot_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(output_dir / "pretrain_metrics_plot_summary.json")


if __name__ == "__main__":
    main()
