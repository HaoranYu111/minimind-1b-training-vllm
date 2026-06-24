import argparse
import json
from datetime import datetime


def parse_timestamp(value):
    if not value:
        return None
    return datetime.strptime(value, "%Y-%m-%d %H:%M:%S")


def format_duration(seconds):
    hours = seconds / 3600
    days = seconds / 86400
    return {
        "seconds": seconds,
        "hours": hours,
        "days": days,
    }


def main():
    parser = argparse.ArgumentParser(description="Sum end-to-end optimizer step time from a DeepSpeed step jsonl log.")
    parser.add_argument("path", nargs="?", default="ds_logs/steps_20260611_093527.jsonl")
    parser.add_argument("--time_field", default="step_time_s")
    args = parser.parse_args()

    count = 0
    total_step_time = 0.0
    min_step = None
    max_step = None
    first = None
    last = None

    with open(args.path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if args.time_field not in row:
                raise KeyError(f"line {line_no} missing field {args.time_field!r}")
            value = float(row[args.time_field])
            total_step_time += value
            count += 1
            min_step = value if min_step is None else min(min_step, value)
            max_step = value if max_step is None else max(max_step, value)
            if first is None:
                first = row
            last = row

    if count == 0:
        raise RuntimeError(f"no rows found in {args.path}")

    first_ts = parse_timestamp(first.get("timestamp"))
    last_ts = parse_timestamp(last.get("timestamp"))
    timestamp_span = (last_ts - first_ts).total_seconds() if first_ts and last_ts else None

    result = {
        "path": args.path,
        "time_field": args.time_field,
        "rows": count,
        "first_global_opt_step": first.get("global_opt_step"),
        "last_global_opt_step": last.get("global_opt_step"),
        "first_timestamp": first.get("timestamp"),
        "last_timestamp": last.get("timestamp"),
        "sum_step_time": format_duration(total_step_time),
        "avg_step_time_s": total_step_time / count,
        "min_step_time_s": min_step,
        "max_step_time_s": max_step,
        "last_elapsed_s": last.get("elapsed_s"),
        "sum_minus_last_elapsed_s": total_step_time - float(last.get("elapsed_s", 0.0)),
        "timestamp_span": format_duration(timestamp_span) if timestamp_span is not None else None,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
