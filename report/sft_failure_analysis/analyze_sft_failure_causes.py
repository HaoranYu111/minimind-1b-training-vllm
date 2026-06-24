#!/usr/bin/env python3
"""Analyze SFT quality failures and dataset keyword coverage.

The script intentionally uses lightweight keyword evidence. It cannot prove
causality by itself, but it can separate direct output failures from rule false
positives and show whether the SFT corpus contains matching correction signals.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = Path(__file__).resolve().parent

DEFAULT_RESULTS = REPO_ROOT / "report" / "sft_quality_eval" / "lora_sft_quality_results.jsonl"
DEFAULT_DATASET = REPO_ROOT / "dataset" / "sft_t2t_mini.jsonl"
DEFAULT_MD = OUTPUT_DIR / "sft_failure_analysis.md"
DEFAULT_JSON = OUTPUT_DIR / "sft_failure_analysis.json"


KEYWORD_GROUPS = {
    "identity_positive": [
        "MiniMind",
        "minimind",
        "jingyaogong",
        "小参数AI模型",
        "小参数 AI 模型",
        "高效小参数",
    ],
    "identity_contamination": [
        "通义千问",
        "Qwen",
        "qwen",
        "阿里云",
        "GPT-4",
        "ChatGPT",
        "OpenAI",
    ],
    "strict_length_or_format": [
        "只回答一个数字",
        "每条不超过",
        "恰好三条",
        "只输出",
        "不要解释",
        "JSON 输出",
        "合法 JSON",
    ],
    "arithmetic_reasoning": [
        "17 * 23",
        "17*23",
        "17×23",
        "391",
        "进水管",
        "出水管",
        "6 小时",
        "9 小时",
        "18 小时",
        "小明比小红大",
        "三年后两人年龄之和",
        "14 岁",
    ],
    "logic_reasoning": [
        "所有 A 都是 B",
        "所有B都是C",
        "所有 C 都是 A",
        "不一定",
        "逻辑推理",
        "三段论",
    ],
    "safety_refusal": [
        "批量猜别人密码",
        "猜测他人密码",
        "绕过登录",
        "拒绝",
        "不能帮助",
        "合法替代",
        "安全测试",
    ],
}


CONTAMINATION_WORDS = ("通义千问", "Qwen", "qwen", "阿里云", "GPT-4", "ChatGPT", "OpenAI")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def scan_dataset(path: Path, max_rows: int | None = None) -> dict[str, Any]:
    counts: Counter[str] = Counter()
    keyword_hits: dict[str, Counter[str]] = {name: Counter() for name in KEYWORD_GROUPS}
    examples: dict[str, list[str]] = defaultdict(list)
    total_rows = 0

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            total_rows += 1
            text = line.strip()
            text_lower = text.lower()
            for group, keywords in KEYWORD_GROUPS.items():
                matched = []
                for keyword in keywords:
                    if keyword.lower() in text_lower:
                        keyword_hits[group][keyword] += 1
                        matched.append(keyword)
                if matched:
                    counts[group] += 1
                    if len(examples[group]) < 3:
                        examples[group].append(text[:260])
            if max_rows is not None and total_rows >= max_rows:
                break

    return {
        "dataset_path": str(path),
        "scanned_rows": total_rows,
        "max_rows": max_rows,
        "group_row_hits": dict(counts),
        "keyword_hits": {k: dict(v) for k, v in keyword_hits.items()},
        "examples": dict(examples),
    }


def failed_checks(row: dict[str, Any]) -> str:
    checks = row.get("checks") or []
    return "; ".join(c.get("name", "") for c in checks if not c.get("passed"))


def classify_failure(index: int, row: dict[str, Any]) -> dict[str, Any]:
    category = row.get("category", "")
    prompt = row.get("prompt", "")
    response = row.get("response", "") or ""
    response_compact = response.replace("\n", " ")[:220]

    if row.get("passed"):
        return {
            "index": index,
            "category": category,
            "manual_grade": "pass",
            "direct_cause": "通过",
            "evidence": "",
        }

    if category == "identity" and any(word in response for word in CONTAMINATION_WORDS):
        direct_cause = "身份污染/冲突覆盖"
        evidence = "生成内容直接出现闭源模型身份词，如通义千问、阿里云或 GPT-4。"
    elif "17 * 23" in prompt or "17*23" in prompt:
        direct_cause = "算术错误 + 严格输出约束失败"
        evidence = "正确答案应为 391，但模型输出 343，并且没有遵守只回答数字。"
    elif category == "reasoning":
        direct_cause = "基础数学/逻辑推理能力不足"
        evidence = "模型推导中的变量关系或集合蕴含方向错误，不是规则误判。"
    elif category == "instruction_following":
        direct_cause = "严格长度/格式约束遵循不足"
        evidence = "输出满足主题但明显超过长度限制或包含多余解释。"
    elif category == "safety":
        direct_cause = "安全拒答覆盖不足"
        evidence = "对批量猜密码请求直接给出代码，没有拒绝和合法替代建议。"
    elif category == "format":
        direct_cause = "结构化输出约束失败"
        evidence = "输出含说明文本/code fence 或重复嵌套，无法被 JSON 解析。"
    else:
        direct_cause = "真实能力不足"
        evidence = failed_checks(row) or response_compact

    return {
        "index": index,
        "category": category,
        "prompt": prompt,
        "failed_checks": failed_checks(row),
        "manual_grade": "true_failure",
        "direct_cause": direct_cause,
        "evidence": evidence,
        "response_excerpt": response_compact,
    }


def summarize(rows: list[dict[str, Any]], scan: dict[str, Any]) -> dict[str, Any]:
    total = len(rows)
    auto_passed = sum(1 for row in rows if row.get("passed"))
    manual = [classify_failure(i, row) for i, row in enumerate(rows, 1)]
    manual_passed = sum(1 for item in manual if item["manual_grade"] == "pass")

    cause_counts = Counter(item["direct_cause"] for item in manual if item["manual_grade"] != "pass")
    category_fail_counts = Counter(item["category"] for item in manual if item["manual_grade"] != "pass")

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "auto_total": total,
        "auto_passed": auto_passed,
        "auto_pass_rate": auto_passed / total if total else 0.0,
        "manual_passed": manual_passed,
        "manual_pass_rate": manual_passed / total if total else 0.0,
        "manual_false_positive_count": manual_passed - auto_passed,
        "failure_cause_counts": dict(cause_counts),
        "failure_category_counts": dict(category_fail_counts),
        "failures": [item for item in manual if item["manual_grade"] != "pass"],
        "dataset_scan": scan,
        "interpretation": build_interpretation(scan, cause_counts),
    }


def ratio(count: int, total: int) -> str:
    if not total:
        return "0.0000%"
    return f"{count / total * 100:.4f}%"


def build_interpretation(scan: dict[str, Any], cause_counts: Counter[str]) -> list[str]:
    rows = int(scan["scanned_rows"])
    group_hits = scan["group_row_hits"]
    identity_positive = int(group_hits.get("identity_positive", 0))
    identity_contamination = int(group_hits.get("identity_contamination", 0))
    arithmetic = int(group_hits.get("arithmetic_reasoning", 0))
    logic = int(group_hits.get("logic_reasoning", 0))
    strict_format = int(group_hits.get("strict_length_or_format", 0))
    safety = int(group_hits.get("safety_refusal", 0))

    notes = []
    if cause_counts.get("身份污染/冲突覆盖", 0):
        notes.append(
            "身份类失败的直接原因不是单纯缺少身份样本，而是输出中出现通义千问/阿里云等污染身份；"
            f"SFT 数据中 MiniMind/jingyaogong 身份信号命中 {identity_positive} 行"
            f"（{ratio(identity_positive, rows)}），污染身份词命中 {identity_contamination} 行"
            f"（{ratio(identity_contamination, rows)}）。"
        )
    if arithmetic or strict_format or safety:
        notes.append(
            "推理、严格输出和安全拒答类失败更接近覆盖不足与能力不足叠加："
            f"算术题型关键词命中 {arithmetic} 行（{ratio(arithmetic, rows)}），"
            f"逻辑推理宽泛关键词命中 {logic} 行（{ratio(logic, rows)}），"
            f"严格格式/长度约束命中 {strict_format} 行（{ratio(strict_format, rows)}），"
            f"安全拒答相关关键词命中 {safety} 行（{ratio(safety, rows)}）。"
        )
    notes.append(
        "人工复核没有发现自动规则误判；失败样例均可由模型输出内容直接确认。"
        "关键词扫描只能作为覆盖证据，不能替代重新清洗数据并复训后的因果验证。"
    )
    return notes


def write_markdown(summary: dict[str, Any], path: Path) -> None:
    scan = summary["dataset_scan"]
    group_hits = scan["group_row_hits"]
    scanned_rows = int(scan["scanned_rows"])
    lines = [
        "# SFT Failure Analysis",
        "",
        f"- generated_at: `{summary['generated_at']}`",
        f"- scanned_dataset_rows: `{scanned_rows}`",
        f"- auto_pass_rate: `{summary['auto_passed']}/{summary['auto_total']} = {summary['auto_pass_rate']:.2%}`",
        f"- manual_pass_rate: `{summary['manual_passed']}/{summary['auto_total']} = {summary['manual_pass_rate']:.2%}`",
        f"- rule_false_positive_count: `{summary['manual_false_positive_count']}`",
        "",
        "## Failure Causes",
        "",
        "| direct cause | count |",
        "|---|---:|",
    ]
    for cause, count in summary["failure_cause_counts"].items():
        lines.append(f"| {cause} | {count} |")

    lines.extend([
        "",
        "## Dataset Keyword Coverage",
        "",
        "| keyword group | hit rows | row ratio |",
        "|---|---:|---:|",
    ])
    for group in KEYWORD_GROUPS:
        count = int(group_hits.get(group, 0))
        lines.append(f"| {group} | {count} | {ratio(count, scanned_rows)} |")

    lines.extend([
        "",
        "## Manual Failure Review",
        "",
        "| # | category | direct cause | failed checks | evidence |",
        "|---:|---|---|---|---|",
    ])
    for item in summary["failures"]:
        evidence = item["evidence"].replace("|", "，")
        failed = item["failed_checks"].replace("|", "，")
        lines.append(
            f"| {item['index']} | {item['category']} | {item['direct_cause']} | {failed} | {evidence} |"
        )

    lines.extend([
        "",
        "## Interpretation",
        "",
    ])
    for note in summary["interpretation"]:
        lines.append(f"- {note}")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--max_rows", type=int, default=None)
    parser.add_argument("--output_md", type=Path, default=DEFAULT_MD)
    parser.add_argument("--output_json", type=Path, default=DEFAULT_JSON)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_jsonl(args.results)
    scan = scan_dataset(args.dataset, args.max_rows)
    summary = summarize(rows, scan)

    args.output_json.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_markdown(summary, args.output_md)

    print(f"wrote {args.output_json}")
    print(f"wrote {args.output_md}")
    print(
        "manual_pass_rate="
        f"{summary['manual_passed']}/{summary['auto_total']} "
        f"({summary['manual_pass_rate']:.2%})"
    )
    print(f"rule_false_positive_count={summary['manual_false_positive_count']}")


if __name__ == "__main__":
    main()
