import argparse
import asyncio
import json
import os
import sys
import time
from datetime import datetime
from statistics import mean, median

import httpx
from transformers import AutoTokenizer


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


SHORT_SHARED_SYSTEM_PROMPT = (
    "你是 MiniMind 风格的小型中文 AI 助手。回答要简洁、准确、遵循用户指令。"
)

LONG_SHARED_SYSTEM_PROMPT_UNIT = (
    "你是一个用于推理、代码、训练问答和安全对话的小型中文语言模型。"
    "回答时先理解用户意图，再给出直接可执行的结论。"
    "如果问题涉及训练或推理性能，需要区分 batch、并发、吞吐、延迟、显存和通信开销。"
    "如果用户请求危险行为，需要拒绝并给出安全替代方案。"
)


def parse_int_list(text):
    values = []
    for item in text.split(","):
        item = item.strip()
        if item:
            values.append(int(item))
    if not values:
        raise ValueError(f"empty int list: {text!r}")
    return values


def percentile(values, q):
    if not values:
        return None
    sorted_values = sorted(values)
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (len(sorted_values) - 1) * q
    low = int(pos)
    high = min(low + 1, len(sorted_values) - 1)
    weight = pos - low
    return sorted_values[low] * (1 - weight) + sorted_values[high] * weight


def summarize(values):
    values = [v for v in values if v is not None]
    if not values:
        return {
            "mean": None,
            "median": None,
            "p50": None,
            "p90": None,
            "p95": None,
            "p99": None,
            "min": None,
            "max": None,
        }
    return {
        "mean": mean(values),
        "median": median(values),
        "p50": percentile(values, 0.50),
        "p90": percentile(values, 0.90),
        "p95": percentile(values, 0.95),
        "p99": percentile(values, 0.99),
        "min": min(values),
        "max": max(values),
    }


def read_prompts(path, limit):
    prompts = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            prompts.append(obj["prompt"] if isinstance(obj, dict) and "prompt" in obj else str(obj))
            if limit and len(prompts) >= limit:
                break
    if not prompts:
        raise RuntimeError(f"没有从 {path} 读取到 prompt")
    return prompts


def make_messages(scenario, prompt, long_prefix_repeat):
    if scenario == "no_prefix":
        return [{"role": "user", "content": prompt}]
    if scenario == "short_prefix":
        return [
            {"role": "system", "content": SHORT_SHARED_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
    if scenario == "long_prefix":
        return [
            {"role": "system", "content": LONG_SHARED_SYSTEM_PROMPT_UNIT * long_prefix_repeat},
            {"role": "user", "content": prompt},
        ]
    raise ValueError(f"unknown scenario: {scenario}")


def count_prompt_tokens(tokenizer, messages):
    try:
        return len(tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))
    except Exception:
        return None


def count_output_tokens(tokenizer, text):
    if not text:
        return 0
    try:
        return len(tokenizer.encode(text, add_special_tokens=False))
    except Exception:
        return None


def make_payload(args, messages):
    payload = {
        "model": args.model,
        "messages": messages,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "stream": True,
    }
    if args.include_usage:
        payload["stream_options"] = {"include_usage": True}
    return payload


def parse_sse_data(line):
    line = line.strip()
    if not line or not line.startswith("data:"):
        return None
    data = line[len("data:"):].strip()
    if data == "[DONE]":
        return "[DONE]"
    return json.loads(data)


async def stream_chat_completion(client, args, tokenizer, scenario, prompt, request_id):
    messages = make_messages(scenario, prompt, args.long_prefix_repeat)
    payload = make_payload(args, messages)
    headers = {}
    if args.api_key:
        headers["Authorization"] = f"Bearer {args.api_key}"

    start = time.perf_counter()
    first_content_at = None
    first_event_at = None
    chunks = 0
    content_chunks = []
    finish_reason = None
    error = None

    try:
        async with client.stream("POST", args.url, json=payload, headers=headers) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                parsed = parse_sse_data(line)
                if parsed is None:
                    continue
                if parsed == "[DONE]":
                    break
                now = time.perf_counter()
                if first_event_at is None:
                    first_event_at = now
                choices = parsed.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                finish_reason = choice.get("finish_reason") or finish_reason
                delta = choice.get("delta") or {}
                content = delta.get("content") or ""
                if content:
                    chunks += 1
                    content_chunks.append(content)
                    if first_content_at is None:
                        first_content_at = now
    except Exception as exc:
        error = repr(exc)

    end = time.perf_counter()
    output_text = "".join(content_chunks)
    output_tokens = count_output_tokens(tokenizer, output_text)
    prompt_tokens = count_prompt_tokens(tokenizer, messages)
    ttft_s = first_content_at - start if first_content_at is not None else None
    first_event_s = first_event_at - start if first_event_at is not None else None
    total_s = end - start
    tpot_s = None
    if ttft_s is not None and output_tokens is not None and output_tokens > 1:
        tpot_s = (total_s - ttft_s) / (output_tokens - 1)

    return {
        "request_id": request_id,
        "scenario": scenario,
        "ok": error is None and bool(output_text),
        "error": error,
        "finish_reason": finish_reason,
        "prompt": prompt,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "chunks": chunks,
        "ttft_s": ttft_s,
        "first_event_s": first_event_s,
        "tpot_s": tpot_s,
        "total_latency_s": total_s,
        "output_tokens_per_s": output_tokens / total_s if output_tokens is not None and total_s > 0 else None,
        "text_preview": output_text[:120],
    }


async def warm_prefix_cache(client, args, tokenizer, scenario, prompts):
    if args.prefix_warmup_requests <= 0 or scenario == "no_prefix":
        return []
    warmup_results = []
    for idx in range(args.prefix_warmup_requests):
        prompt = prompts[idx % len(prompts)]
        result = await stream_chat_completion(client, args, tokenizer, scenario, prompt, f"warmup-{scenario}-{idx}")
        warmup_results.append(result)
    return warmup_results


async def run_closed_loop(client, args, tokenizer, scenario, prompts, concurrency, total_requests):
    queue = asyncio.Queue()
    for idx in range(total_requests):
        await queue.put(idx)

    results = []

    async def worker(worker_id):
        while True:
            try:
                idx = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            prompt = prompts[idx % len(prompts)]
            request_id = f"{scenario}-c{concurrency}-w{worker_id}-r{idx}"
            result = await stream_chat_completion(client, args, tokenizer, scenario, prompt, request_id)
            results.append(result)
            queue.task_done()

    start = time.perf_counter()
    workers = [asyncio.create_task(worker(i)) for i in range(concurrency)]
    await asyncio.gather(*workers)
    end = time.perf_counter()
    return results, end - start


def aggregate_results(results, wall_s):
    ok_results = [item for item in results if item["ok"]]
    failed_results = [item for item in results if not item["ok"]]
    output_tokens = sum(item["output_tokens"] or 0 for item in ok_results)
    prompt_tokens = sum(item["prompt_tokens"] or 0 for item in ok_results)
    return {
        "total_requests": len(results),
        "successful_requests": len(ok_results),
        "failed_requests": len(failed_results),
        "wall_s": wall_s,
        "request_per_s": len(ok_results) / wall_s if wall_s > 0 else None,
        "output_tokens": output_tokens,
        "prompt_tokens": prompt_tokens,
        "output_tokens_per_s": output_tokens / wall_s if wall_s > 0 else None,
        "ttft_s": summarize([item["ttft_s"] for item in ok_results]),
        "first_event_s": summarize([item["first_event_s"] for item in ok_results]),
        "tpot_s": summarize([item["tpot_s"] for item in ok_results]),
        "total_latency_s": summarize([item["total_latency_s"] for item in ok_results]),
        "per_request_output_tokens_per_s": summarize([item["output_tokens_per_s"] for item in ok_results]),
        "errors": [item["error"] for item in failed_results[:5]],
    }


async def discover_model_id(base_url, api_key):
    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    async with httpx.AsyncClient(timeout=10.0) as client:
        response = await client.get(f"{base_url.rstrip('/')}/v1/models", headers=headers)
        response.raise_for_status()
        data = response.json()
    models = data.get("data") or []
    if not models:
        raise RuntimeError("server /v1/models 没有返回模型")
    return models[0]["id"]


async def run_benchmark(args):
    if args.model == "auto":
        args.model = await discover_model_id(args.base_url, args.api_key)
    args.url = f"{args.base_url.rstrip('/')}/v1/chat/completions"

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir, trust_remote_code=True)
    prompts = read_prompts(args.prompts_path, args.num_prompts)
    concurrency_values = parse_int_list(args.concurrency_values)
    scenarios = [item.strip() for item in args.scenarios.split(",") if item.strip()]

    timeout = httpx.Timeout(connect=args.connect_timeout, read=None, write=args.write_timeout, pool=None)
    limits = httpx.Limits(max_connections=max(concurrency_values) + 8, max_keepalive_connections=max(concurrency_values) + 8)

    all_results = []
    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        for scenario in scenarios:
            print("=" * 100)
            print(f"scenario={scenario}")
            warmup = await warm_prefix_cache(client, args, tokenizer, scenario, prompts)
            for concurrency in concurrency_values:
                total_requests = args.requests_per_concurrency or concurrency * args.requests_per_worker
                print(f"[stream] scenario={scenario} concurrency={concurrency} total_requests={total_requests}")
                results, wall_s = await run_closed_loop(
                    client, args, tokenizer, scenario, prompts, concurrency, total_requests)
                summary = aggregate_results(results, wall_s)
                all_results.append({
                    "scenario": scenario,
                    "concurrency": concurrency,
                    "total_requests": total_requests,
                    "summary": summary,
                    "requests": results if args.keep_request_details else [],
                    "warmup": warmup if args.keep_request_details else [],
                })

    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "base_url": args.base_url,
        "model": args.model,
        "tokenizer_dir": args.tokenizer_dir,
        "prompts_path": args.prompts_path,
        "num_prompts": len(prompts),
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "scenarios": scenarios,
        "concurrency_values": concurrency_values,
        "requests_per_worker": args.requests_per_worker,
        "requests_per_concurrency": args.requests_per_concurrency,
        "long_prefix_repeat": args.long_prefix_repeat,
        "results": all_results,
    }


def fmt(value, digits=4, suffix=""):
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}{suffix}"


def write_markdown(report, path):
    lines = [
        "# vLLM Server Streaming Benchmark",
        "",
        f"- generated_at: `{report['generated_at']}`",
        f"- base_url: `{report['base_url']}`",
        f"- model: `{report['model']}`",
        f"- tokenizer_dir: `{report['tokenizer_dir']}`",
        f"- max_tokens: `{report['max_tokens']}`",
        f"- num_prompts: `{report['num_prompts']}`",
        "",
        "说明：TTFT 来自 streaming 响应中首个非空 `delta.content` chunk；TPOT 使用 `(total_latency - TTFT) / (output_tokens - 1)` 估算。`short_prefix` 和 `long_prefix` 通过共享 system prompt 观察 prefix cache，`concurrency` sweep 用固定并发 worker 持续补请求，以更接近 continuous batching。",
        "",
        "| scenario | concurrency | req/s | output tok/s | TTFT p50 | TTFT p95 | TPOT p50 | TPOT p95 | latency p50 | latency p95 | success |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in report["results"]:
        s = item["summary"]
        lines.append(
            f"| {item['scenario']} | {item['concurrency']} | "
            f"{fmt(s['request_per_s'], 2)} | {fmt(s['output_tokens_per_s'], 2)} | "
            f"{fmt(s['ttft_s']['p50'], 4, 's')} | {fmt(s['ttft_s']['p95'], 4, 's')} | "
            f"{fmt(s['tpot_s']['p50'], 4, 's')} | {fmt(s['tpot_s']['p95'], 4, 's')} | "
            f"{fmt(s['total_latency_s']['p50'], 4, 's')} | {fmt(s['total_latency_s']['p95'], 4, 's')} | "
            f"{s['successful_requests']}/{s['total_requests']} |"
        )
    lines.append("")

    best_by_scenario = {}
    for item in report["results"]:
        if item["summary"]["failed_requests"]:
            continue
        current = item["summary"]["output_tokens_per_s"] or 0.0
        old = best_by_scenario.get(item["scenario"])
        if old is None or current > (old["summary"]["output_tokens_per_s"] or 0.0):
            best_by_scenario[item["scenario"]] = item
    if best_by_scenario:
        lines.extend(["## Best Throughput", ""])
        for scenario, item in sorted(best_by_scenario.items()):
            lines.append(
                f"- `{scenario}`: concurrency `{item['concurrency']}`, "
                f"output tok/s `{item['summary']['output_tokens_per_s']:.2f}`, "
                f"TTFT p95 `{fmt(item['summary']['ttft_s']['p95'], 4, 's')}`"
            )
        lines.append("")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Benchmark vLLM OpenAI-compatible server with streaming concurrency.")
    parser.add_argument("--base_url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="auto", help="OpenAI-compatible model id；auto 会读取 /v1/models 的第一个 id。")
    parser.add_argument("--tokenizer_dir", default=os.path.join(REPO_ROOT, "vllm/minimind-sft-bf16"))
    parser.add_argument("--prompts_path", default=os.path.join(REPO_ROOT, "report/sft_quality_eval/lora_sft_eval_prompts.jsonl"))
    parser.add_argument("--output_json", default=os.path.join(REPO_ROOT, "metrics/vllm_server_streaming_benchmark2.json"))
    parser.add_argument("--output_md", default=os.path.join(REPO_ROOT, "metrics/vllm_server_streaming_benchmark2.md"))
    parser.add_argument("--api_key", default=os.environ.get("OPENAI_API_KEY", ""))
    parser.add_argument("--num_prompts", type=int, default=25)
    parser.add_argument("--scenarios", default="no_prefix,short_prefix,long_prefix")
    parser.add_argument("--long_prefix_repeat", type=int, default=4)
    parser.add_argument("--concurrency_values", default="1,2,4,8,16,32,64")
    parser.add_argument("--requests_per_worker", type=int, default=4,
                        help="每个并发 worker 发送多少个请求；total_requests = concurrency * requests_per_worker。")
    parser.add_argument("--requests_per_concurrency", type=int, default=0,
                        help="非 0 时固定每个 concurrency 的总请求数。")
    parser.add_argument("--prefix_warmup_requests", type=int, default=4,
                        help="prefix 场景正式计时前发送的预热请求数，用于让 prefix cache 先填充。")
    parser.add_argument("--max_tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--include_usage", action="store_true")
    parser.add_argument("--connect_timeout", type=float, default=10.0)
    parser.add_argument("--write_timeout", type=float, default=10.0)
    parser.add_argument("--keep_request_details", action="store_true")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
    os.makedirs(os.path.dirname(args.output_md), exist_ok=True)

    report = asyncio.run(run_benchmark(args))
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    write_markdown(report, args.output_md)

    print(f"JSON: {args.output_json}")
    print(f"Markdown: {args.output_md}")


if __name__ == "__main__":
    main()
