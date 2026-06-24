import argparse
import gc
import importlib
import json
import os
import sys
import time
from datetime import datetime
from itertools import product
from statistics import mean, median

import torch
from transformers import AutoTokenizer


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def import_site_vllm():
    repo_paths = {os.path.abspath(REPO_ROOT), os.path.abspath(os.getcwd()), ""}
    old_path = list(sys.path)
    sys.path = [p for p in sys.path if os.path.abspath(p or os.getcwd()) not in repo_paths and p != ""]
    existing = sys.modules.get("vllm")
    if existing is not None:
        origin = getattr(existing, "__file__", "") or ""
        if not origin or os.path.abspath(origin).startswith(REPO_ROOT):
            del sys.modules["vllm"]
    try:
        return importlib.import_module("vllm")
    finally:
        sys.path = old_path


def parse_int_list(text):
    values = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        values.append(int(item))
    if not values:
        raise ValueError(f"empty int list: {text!r}")
    return values


def parse_float_list(text):
    values = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        values.append(float(item))
    if not values:
        raise ValueError(f"empty float list: {text!r}")
    return values


def parse_optional_int_list(text):
    values = []
    for item in text.split(","):
        item = item.strip().lower()
        if not item:
            continue
        if item in {"none", "null", "0", "-1"}:
            values.append(None)
        else:
            values.append(int(item))
    if not values:
        raise ValueError(f"empty optional int list: {text!r}")
    return values


def summarize(values):
    if not values:
        return {"mean": None, "median": None, "min": None, "max": None}
    return {
        "mean": mean(values),
        "median": median(values),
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
    return prompts


def build_prompt(tokenizer, text, open_thinking=False):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=False,
        add_generation_prompt=True,
        open_thinking=open_thinking,
    )


def make_batch(prompts, batch_size, offset=0):
    return [prompts[(offset + i) % len(prompts)] for i in range(batch_size)]


def cuda_sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def timed_generate(llm, sampling_params, prompts, device):
    cuda_sync(device)
    start = time.perf_counter()
    outputs = llm.generate(prompts, sampling_params, use_tqdm=False)
    cuda_sync(device)
    end = time.perf_counter()
    generated_tokens = sum(len(output.outputs[0].token_ids) for output in outputs)
    prompt_tokens = sum(len(output.prompt_token_ids or []) for output in outputs)
    elapsed = end - start
    return {
        "num_requests": len(prompts),
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated_tokens,
        "elapsed_s": elapsed,
        "generated_tokens_per_s": generated_tokens / elapsed if elapsed > 0 else None,
        "requests_per_s": len(prompts) / elapsed if elapsed > 0 else None,
        "avg_request_wall_s": elapsed / len(prompts) if prompts else None,
    }


def make_llm(args, engine_config):
    vllm = import_site_vllm()
    kwargs = {
        "model": args.model_dir,
        "dtype": args.dtype,
        "trust_remote_code": True,
        "max_model_len": args.max_model_len,
        "gpu_memory_utilization": engine_config["gpu_memory_utilization"],
        "enforce_eager": args.enforce_eager,
        "disable_log_stats": True,
    }
    if engine_config["max_num_batched_tokens"] is not None:
        kwargs["max_num_batched_tokens"] = engine_config["max_num_batched_tokens"]
    if engine_config["max_num_seqs"] is not None:
        kwargs["max_num_seqs"] = engine_config["max_num_seqs"]
    return vllm, vllm.LLM(**kwargs)


def benchmark_batch_size(args, llm, SamplingParams, formatted_prompts, batch_size):
    full_sampling = SamplingParams(max_tokens=args.max_new_tokens, temperature=0.0, top_p=1.0)
    ttft_sampling = SamplingParams(max_tokens=1, temperature=0.0, top_p=1.0)

    warmup_batch = make_batch(formatted_prompts, min(batch_size, args.warmup_batch_size), 0)
    for _ in range(args.warmup):
        timed_generate(llm, full_sampling, warmup_batch, args.device)

    throughput_runs = []
    for repeat_idx in range(args.repeat):
        batch = make_batch(formatted_prompts, batch_size, repeat_idx * batch_size)
        print(f"[throughput] batch_size={batch_size} repeat={repeat_idx + 1}/{args.repeat}")
        item = timed_generate(llm, full_sampling, batch, args.device)
        item["repeat"] = repeat_idx + 1
        throughput_runs.append(item)

    ttft_runs = []
    if args.measure_ttft:
        for repeat_idx in range(args.ttft_repeat):
            batch = make_batch(formatted_prompts, batch_size, repeat_idx * batch_size)
            print(f"[ttft] batch_size={batch_size} repeat={repeat_idx + 1}/{args.ttft_repeat}")
            item = timed_generate(llm, ttft_sampling, batch, args.device)
            item["repeat"] = repeat_idx + 1
            ttft_runs.append(item)

    total_generated = sum(item["generated_tokens"] for item in throughput_runs)
    total_prompt = sum(item["prompt_tokens"] for item in throughput_runs)
    total_elapsed = sum(item["elapsed_s"] for item in throughput_runs)
    tps_values = [item["generated_tokens_per_s"] for item in throughput_runs if item["generated_tokens_per_s"] is not None]
    rps_values = [item["requests_per_s"] for item in throughput_runs if item["requests_per_s"] is not None]

    result = {
        "batch_size": batch_size,
        "num_runs": len(throughput_runs),
        "prompt_tokens": total_prompt,
        "generated_tokens": total_generated,
        "elapsed_s": total_elapsed,
        "generated_tokens_per_s": total_generated / total_elapsed if total_elapsed > 0 else None,
        "generated_tokens_per_s_runs": summarize(tps_values),
        "requests_per_s_runs": summarize(rps_values),
        "batch_latency_s": summarize([item["elapsed_s"] for item in throughput_runs]),
        "avg_request_wall_s": summarize([item["avg_request_wall_s"] for item in throughput_runs]),
        "throughput_runs": throughput_runs,
    }

    if ttft_runs:
        result["ttft_approx_method"] = "offline_batch_generate_max_tokens_1"
        result["ttft_batch_elapsed_s"] = summarize([item["elapsed_s"] for item in ttft_runs])
        result["ttft_avg_request_wall_s_approx"] = summarize([item["avg_request_wall_s"] for item in ttft_runs])
        result["ttft_runs"] = ttft_runs
    return result


def add_marginal_gains(batch_results):
    previous = None
    for item in batch_results:
        current = item.get("generated_tokens_per_s") or 0.0
        if previous is None or previous <= 0:
            item["marginal_gain_vs_previous"] = None
        else:
            item["marginal_gain_vs_previous"] = current / previous - 1.0
        previous = current


def find_saturation(batch_results, saturation_ratio):
    valid = [item for item in batch_results if item.get("generated_tokens_per_s")]
    if not valid:
        return None, None
    best = max(valid, key=lambda item: item["generated_tokens_per_s"])
    threshold = best["generated_tokens_per_s"] * saturation_ratio
    saturation = next(
        item for item in sorted(valid, key=lambda row: row["batch_size"])
        if item["generated_tokens_per_s"] >= threshold
    )
    return best, saturation


def release_llm(llm):
    del llm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def write_markdown(result, path):
    lines = [
        "# vLLM Saturation Sweep",
        "",
        f"- generated_at: `{result['generated_at']}`",
        f"- model_dir: `{result['model_dir']}`",
        f"- vllm_version: `{result['vllm_version']}`",
        f"- torch_version: `{result['torch_version']}`",
        f"- gpu_name: `{result['gpu_name']}`",
        f"- dtype: `{result['dtype']}`",
        f"- max_new_tokens: `{result['max_new_tokens']}`",
        f"- repeat: `{result['repeat']}`",
        f"- saturation_ratio: `{result['saturation_ratio']:.2f}`",
        "",
        "说明：`saturation_batch_size` 是第一个达到该配置最高吞吐指定比例的 batch size，默认比例为 95%。继续增大 batch 如果吞吐提升很小，通常只会增加排队和尾延迟。",
        "",
    ]

    for config in result["engine_results"]:
        engine = config["engine_config"]
        summary = config.get("summary") or {}
        lines.extend([
            "## Engine Config",
            "",
            f"- gpu_memory_utilization: `{engine['gpu_memory_utilization']}`",
            f"- max_num_batched_tokens: `{engine['max_num_batched_tokens']}`",
            f"- max_num_seqs: `{engine['max_num_seqs']}`",
            "",
        ])
        if config.get("error"):
            lines.extend([f"ERROR: `{config['error']}`", ""])
            continue

        best = summary.get("best")
        saturation = summary.get("saturation")
        if best and saturation:
            lines.extend([
                f"- best_batch_size: `{best['batch_size']}`",
                f"- best_generated_tok_s: `{best['generated_tokens_per_s']:.2f}`",
                f"- saturation_batch_size: `{saturation['batch_size']}`",
                f"- saturation_generated_tok_s: `{saturation['generated_tokens_per_s']:.2f}`",
                "",
            ])

        lines.extend([
            "| batch_size | generated tok/s | requests/s median | batch latency median | avg req wall median | marginal gain | ttft approx median |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for row in config["batch_results"]:
            tps = row["generated_tokens_per_s"]
            rps = row["requests_per_s_runs"]["median"]
            batch_latency = row["batch_latency_s"]["median"]
            avg_req = row["avg_request_wall_s"]["median"]
            gain = row["marginal_gain_vs_previous"]
            ttft = None
            if "ttft_avg_request_wall_s_approx" in row:
                ttft = row["ttft_avg_request_wall_s_approx"]["median"]
            lines.append(
                f"| {row['batch_size']} | {tps:.2f} | {rps:.2f} | "
                f"{batch_latency:.4f}s | {avg_req:.4f}s | "
                f"{'n/a' if gain is None else f'{gain:.2%}'} | "
                f"{'n/a' if ttft is None else f'{ttft:.4f}s'} |"
            )
        lines.append("")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Sweep vLLM batch size and engine knobs to find throughput saturation.")
    parser.add_argument("--model_dir", default=os.path.join(REPO_ROOT, "vllm/minimind-sft-bf16"))
    parser.add_argument("--prompts_path", default=os.path.join(REPO_ROOT, "report/sft_quality_eval/lora_sft_eval_prompts.jsonl"))
    parser.add_argument("--output_json", default=os.path.join(REPO_ROOT, "metrics/vllm_saturation_sweep.json"))
    parser.add_argument("--output_md", default=os.path.join(REPO_ROOT, "metrics/vllm_saturation_sweep.md"))
    parser.add_argument("--num_prompts", type=int, default=25)
    parser.add_argument("--batch_sizes", default="1,2,4,8,16,24,32,48,64")
    parser.add_argument("--max_num_batched_tokens_values", default="none",
                        help="逗号分隔；none/0 表示使用 vLLM 默认值，例如 none,4096,8192,16384。")
    parser.add_argument("--max_num_seqs_values", default="none",
                        help="逗号分隔；none/0 表示使用 vLLM 默认值。")
    parser.add_argument("--gpu_memory_utilization_values", default="0.85")
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--warmup_batch_size", type=int, default=8)
    parser.add_argument("--measure_ttft", action="store_true",
                        help="额外用 max_tokens=1 估算离线 batch TTFT；会增加运行时间。")
    parser.add_argument("--ttft_repeat", type=int, default=2)
    parser.add_argument("--saturation_ratio", type=float, default=0.95)
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max_model_len", type=int, default=1024)
    parser.add_argument("--enforce_eager", action="store_true")
    parser.add_argument("--open_thinking", action="store_true")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用。请在能访问 GPU 的环境中运行。")

    os.environ.setdefault("HF_HOME", os.path.join(REPO_ROOT, ".hf-cache"))
    os.environ.setdefault("TRANSFORMERS_CACHE", os.path.join(REPO_ROOT, ".hf-cache"))
    os.environ.setdefault("NCCL_P2P_DISABLE", "1")
    # The script imports torch and may query CUDA before vLLM starts. vLLM's
    # default fork worker cannot safely re-initialize CUDA in that case.
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

    batch_sizes = parse_int_list(args.batch_sizes)
    max_num_batched_tokens_values = parse_optional_int_list(args.max_num_batched_tokens_values)
    max_num_seqs_values = parse_optional_int_list(args.max_num_seqs_values)
    gpu_memory_utilization_values = parse_float_list(args.gpu_memory_utilization_values)

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    raw_prompts = read_prompts(args.prompts_path, args.num_prompts)
    if not raw_prompts:
        raise RuntimeError(f"没有从 {args.prompts_path} 读取到 prompt")
    formatted_prompts = [build_prompt(tokenizer, prompt, args.open_thinking) for prompt in raw_prompts]

    os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
    os.makedirs(os.path.dirname(args.output_md), exist_ok=True)

    engine_results = []
    vllm_version = None
    for gpu_mem, max_tokens, max_seqs in product(
            gpu_memory_utilization_values,
            max_num_batched_tokens_values,
            max_num_seqs_values):
        engine_config = {
            "gpu_memory_utilization": gpu_mem,
            "max_num_batched_tokens": max_tokens,
            "max_num_seqs": max_seqs,
        }
        print("=" * 100)
        print(f"engine_config={engine_config}")
        config_result = {
            "engine_config": engine_config,
            "batch_results": [],
        }
        llm = None
        try:
            vllm, llm = make_llm(args, engine_config)
            vllm_version = getattr(vllm, "__version__", "unknown")
            SamplingParams = importlib.import_module("vllm").SamplingParams
            for batch_size in batch_sizes:
                config_result["batch_results"].append(
                    benchmark_batch_size(args, llm, SamplingParams, formatted_prompts, batch_size)
                )
            add_marginal_gains(config_result["batch_results"])
            best, saturation = find_saturation(config_result["batch_results"], args.saturation_ratio)
            config_result["summary"] = {
                "best": best,
                "saturation": saturation,
            }
        except Exception as exc:
            config_result["error"] = repr(exc)
            print(f"[ERROR] {config_result['error']}")
        finally:
            if llm is not None:
                release_llm(llm)
        engine_results.append(config_result)

    result = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_dir": args.model_dir,
        "prompts_path": args.prompts_path,
        "num_prompts": len(raw_prompts),
        "dtype": args.dtype,
        "device": args.device,
        "gpu_name": torch.cuda.get_device_name(0) if str(args.device).startswith("cuda") else None,
        "torch_version": torch.__version__,
        "vllm_version": vllm_version or "unknown",
        "max_new_tokens": args.max_new_tokens,
        "repeat": args.repeat,
        "batch_sizes": batch_sizes,
        "saturation_ratio": args.saturation_ratio,
        "measure_ttft": args.measure_ttft,
        "engine_results": engine_results,
    }

    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    write_markdown(result, args.output_md)

    print(f"JSON: {args.output_json}")
    print(f"Markdown: {args.output_md}")


if __name__ == "__main__":
    main()
