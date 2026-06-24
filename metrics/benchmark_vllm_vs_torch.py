import argparse
import gc
import importlib
import json
import os
import sys
import time
from collections import OrderedDict
from datetime import datetime
from statistics import mean, median

import torch
from transformers import AutoTokenizer


REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from model.model_minimind import MiniMindConfig, MiniMindForCausalLM


def normalize_state_dict(state_dict):
    normalized = OrderedDict()
    for key, value in state_dict.items():
        if key.startswith("_orig_mod."):
            key = key[len("_orig_mod."):]
        if key.startswith("module."):
            key = key[len("module."):]
        normalized[key] = value
    return normalized


def resolve_dtype(dtype):
    return {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }[dtype]


def dtype_name(dtype):
    if dtype == torch.bfloat16:
        return "bfloat16"
    if dtype == torch.float16:
        return "float16"
    if dtype == torch.float32:
        return "float32"
    return str(dtype)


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


def load_torch_model(args, device, dtype):
    config = MiniMindConfig(
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_hidden_layers,
        num_attention_heads=args.num_attention_heads,
        num_key_value_heads=args.num_key_value_heads,
        max_position_embeddings=args.max_position_embeddings,
        use_moe=bool(args.use_moe),
    )
    model = MiniMindForCausalLM(config)
    state = torch.load(args.torch_weight_path, map_location="cpu")
    missing, unexpected = model.load_state_dict(normalize_state_dict(state), strict=False)
    real_missing = [key for key in missing if not key.endswith("freqs_cos") and not key.endswith("freqs_sin")]
    if real_missing or unexpected:
        raise RuntimeError(f"权重不匹配：missing={real_missing[:10]}, unexpected={unexpected[:10]}")
    return model.to(device=device, dtype=dtype).eval()


def cuda_sync(device):
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()


def summarize(values):
    if not values:
        return {"mean": None, "median": None, "min": None, "max": None}
    return {
        "mean": mean(values),
        "median": median(values),
        "min": min(values),
        "max": max(values),
    }


def aggregate_runs(runs):
    total_generated = sum(item["generated_tokens"] for item in runs)
    total_prompt = sum(item["prompt_tokens"] for item in runs)
    total_time = sum(item["total_s"] for item in runs)
    decode_time = sum(item["decode_s"] for item in runs)
    decode_tokens = sum(max(item["generated_tokens"] - 1, 0) for item in runs)
    return {
        "num_requests": len(runs),
        "prompt_tokens": total_prompt,
        "generated_tokens": total_generated,
        "total_time_s": total_time,
        "decode_time_s": decode_time,
        "generated_tokens_per_s": total_generated / total_time if total_time > 0 else None,
        "decode_tokens_per_s": decode_tokens / decode_time if decode_time > 0 else None,
        "ttft_s": summarize([item["ttft_s"] for item in runs]),
        "per_request_total_s": summarize([item["total_s"] for item in runs]),
    }


@torch.inference_mode()
def torch_generate_timed(model, tokenizer, prompt_text, device, max_new_tokens):
    encoded = tokenizer(prompt_text, return_tensors="pt")
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)

    cuda_sync(device)
    t0 = time.perf_counter()

    outputs = model(input_ids, attention_mask=attention_mask, use_cache=True)
    next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
    past_key_values = outputs.past_key_values
    if attention_mask is not None:
        attention_mask = torch.cat([attention_mask, attention_mask.new_ones((attention_mask.shape[0], 1))], dim=-1)
    cuda_sync(device)
    t_first = time.perf_counter()

    generated = [int(next_token.item())]
    cur = next_token
    for _ in range(max_new_tokens - 1):
        outputs = model(cur, attention_mask=attention_mask, past_key_values=past_key_values, use_cache=True)
        cur = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
        past_key_values = outputs.past_key_values
        token_id = int(cur.item())
        generated.append(token_id)
        if attention_mask is not None:
            attention_mask = torch.cat([attention_mask, attention_mask.new_ones((attention_mask.shape[0], 1))], dim=-1)
        if token_id == tokenizer.eos_token_id:
            break

    cuda_sync(device)
    t_end = time.perf_counter()

    decode_s = t_end - t_first
    decode_tokens = max(len(generated) - 1, 0)
    return {
        "prompt_tokens": int(input_ids.shape[1]),
        "generated_tokens": len(generated),
        "ttft_s": t_first - t0,
        "decode_s": decode_s,
        "total_s": t_end - t0,
        "decode_tokens_per_s": decode_tokens / decode_s if decode_s > 0 else None,
        "generated_tokens_per_s": len(generated) / (t_end - t0) if t_end > t0 else None,
    }


def benchmark_torch(args, tokenizer, prompts, formatted_prompts, device, dtype):
    model = load_torch_model(args, device, dtype)
    if str(device).startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()

    warmup_prompts = formatted_prompts[: max(1, min(args.warmup, len(formatted_prompts)))]
    for prompt in warmup_prompts:
        torch_generate_timed(model, tokenizer, prompt, device, min(args.max_new_tokens, 16))

    runs = []
    for repeat_idx in range(args.repeat):
        for raw_prompt, prompt in zip(prompts, formatted_prompts):
            print(f"[torch] repeat={repeat_idx + 1}/{args.repeat} prompt={raw_prompt[:40]!r}")
            item = torch_generate_timed(model, tokenizer, prompt, device, args.max_new_tokens)
            item["prompt"] = raw_prompt
            item["repeat"] = repeat_idx + 1
            runs.append(item)

    peak_memory_gb = None
    if str(device).startswith("cuda"):
        peak_memory_gb = torch.cuda.max_memory_allocated() / 1024**3

    del model
    gc.collect()
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    return {
        "version": torch.__version__,
        "dtype": dtype_name(dtype),
        "ttft_method": "manual_prefill_first_decode_token",
        "peak_memory_allocated_gb": peak_memory_gb,
        "summary": aggregate_runs(runs),
        "runs": runs,
    }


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


def chunked(seq, size):
    for i in range(0, len(seq), size):
        yield seq[i:i + size]


def vllm_generate_timed(llm, sampling_params, prompts, device):
    cuda_sync(device)
    t0 = time.perf_counter()
    outputs = llm.generate(prompts, sampling_params, use_tqdm=False)
    cuda_sync(device)
    t1 = time.perf_counter()
    generated_tokens = sum(len(output.outputs[0].token_ids) for output in outputs)
    return outputs, {
        "num_requests": len(prompts),
        "generated_tokens": generated_tokens,
        "total_s": t1 - t0,
        "generated_tokens_per_s": generated_tokens / (t1 - t0) if t1 > t0 else None,
    }


def benchmark_vllm(args, prompts, formatted_prompts, device, dtype):
    vllm = import_site_vllm()
    LLM = vllm.LLM
    SamplingParams = importlib.import_module("vllm").SamplingParams

    llm = LLM(
        model=args.model_dir,
        dtype=dtype_name(dtype),
        trust_remote_code=True,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enforce_eager=args.enforce_eager,
        disable_log_stats=True,
    )

    warmup_sampling = SamplingParams(max_tokens=min(args.max_new_tokens, 16), temperature=0.0, top_p=1.0)
    llm.generate(formatted_prompts[: max(1, min(args.warmup, len(formatted_prompts)))], warmup_sampling, use_tqdm=False)

    ttft_sampling = SamplingParams(max_tokens=1, temperature=0.0, top_p=1.0)
    full_sampling = SamplingParams(max_tokens=args.max_new_tokens, temperature=0.0, top_p=1.0)

    ttft_runs = []
    for repeat_idx in range(args.repeat):
        for raw_prompt, prompt in zip(prompts, formatted_prompts):
            print(f"[vllm/ttft] repeat={repeat_idx + 1}/{args.repeat} prompt={raw_prompt[:40]!r}")
            outputs, timing = vllm_generate_timed(llm, ttft_sampling, [prompt], device)
            prompt_tokens = len(outputs[0].prompt_token_ids or [])
            ttft_runs.append({
                "prompt": raw_prompt,
                "repeat": repeat_idx + 1,
                "prompt_tokens": prompt_tokens,
                "generated_tokens": timing["generated_tokens"],
                "ttft_s": timing["total_s"],
                "decode_s": 0.0,
                "total_s": timing["total_s"],
                "generated_tokens_per_s": timing["generated_tokens_per_s"],
            })

    throughput_batches = []
    for repeat_idx in range(args.repeat):
        for batch_idx, batch in enumerate(chunked(list(zip(prompts, formatted_prompts)), args.batch_size), start=1):
            raw_batch = [item[0] for item in batch]
            prompt_batch = [item[1] for item in batch]
            print(f"[vllm/throughput] repeat={repeat_idx + 1}/{args.repeat} batch={batch_idx} size={len(batch)}")
            outputs, timing = vllm_generate_timed(llm, full_sampling, prompt_batch, device)
            timing.update({
                "repeat": repeat_idx + 1,
                "batch_index": batch_idx,
                "batch_size": len(batch),
                "prompts": raw_batch,
                "prompt_tokens": sum(len(output.prompt_token_ids or []) for output in outputs),
            })
            throughput_batches.append(timing)

    total_generated = sum(item["generated_tokens"] for item in throughput_batches)
    total_prompt = sum(item["prompt_tokens"] for item in throughput_batches)
    total_time = sum(item["total_s"] for item in throughput_batches)

    return {
        "version": getattr(vllm, "__version__", "unknown"),
        "dtype": dtype_name(dtype),
        "ttft_method": "offline_llm_generate_max_tokens_1_approx",
        "summary": {
            "num_requests": sum(item["num_requests"] for item in throughput_batches),
            "prompt_tokens": total_prompt,
            "generated_tokens": total_generated,
            "total_time_s": total_time,
            "generated_tokens_per_s": total_generated / total_time if total_time > 0 else None,
            "ttft_s_approx": summarize([item["ttft_s"] for item in ttft_runs]),
            "batch_total_s": summarize([item["total_s"] for item in throughput_batches]),
        },
        "ttft_runs": ttft_runs,
        "throughput_batches": throughput_batches,
    }


def write_markdown(result, path):
    torch_summary = result["torch"]["summary"]
    vllm_summary = result["vllm"]["summary"]
    torch_tps = torch_summary["generated_tokens_per_s"] or 0.0
    vllm_tps = vllm_summary["generated_tokens_per_s"] or 0.0
    speedup = vllm_tps / torch_tps if torch_tps > 0 else None

    lines = [
        "# vLLM vs PyTorch Benchmark",
        "",
        f"- generated_at: `{result['generated_at']}`",
        f"- model_dir: `{result['model_dir']}`",
        f"- torch_weight_path: `{result['torch_weight_path']}`",
        f"- device: `{result['device']}`",
        f"- dtype: `{result['dtype']}`",
        f"- max_new_tokens: `{result['max_new_tokens']}`",
        f"- prompts: `{result['num_prompts']}`",
        f"- repeat: `{result['repeat']}`",
        f"- vllm_batch_size: `{result['vllm_batch_size']}`",
        "",
        "## Summary",
        "",
        "| backend | version | generated tok/s | TTFT mean | TTFT median | TTFT method |",
        "|---|---:|---:|---:|---:|---|",
        (
            f"| PyTorch | `{result['torch']['version']}` | "
            f"{torch_summary['generated_tokens_per_s']:.2f} | "
            f"{torch_summary['ttft_s']['mean']:.4f}s | "
            f"{torch_summary['ttft_s']['median']:.4f}s | "
            f"{result['torch']['ttft_method']} |"
        ),
        (
            f"| vLLM | `{result['vllm']['version']}` | "
            f"{vllm_summary['generated_tokens_per_s']:.2f} | "
            f"{vllm_summary['ttft_s_approx']['mean']:.4f}s | "
            f"{vllm_summary['ttft_s_approx']['median']:.4f}s | "
            f"{result['vllm']['ttft_method']} |"
        ),
        "",
        f"- vLLM / PyTorch throughput speedup: `{speedup:.2f}x`" if speedup is not None else "- vLLM / PyTorch throughput speedup: `n/a`",
        "",
        "说明：vLLM 的离线 `LLM.generate` 接口不暴露真实 streaming 首 token 时间；这里用 `max_tokens=1` 的单请求总耗时作为 TTFT 近似值，包含调度和一次生成开销。真实线上 TTFT 建议用 vLLM OpenAI server 的 streaming 响应首 chunk 单独测。",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Benchmark MiniMind SFT throughput and TTFT with native PyTorch vs vLLM.")
    parser.add_argument("--model_dir", default=os.path.join(REPO_ROOT, "vllm/minimind-sft-bf16"))
    parser.add_argument("--torch_weight_path", default=os.path.join(REPO_ROOT, "sft/weights/minimind_lora_sft_merged_bf16.bin"))
    parser.add_argument("--prompts_path", default=os.path.join(REPO_ROOT, "report/sft_quality_eval/lora_sft_eval_prompts.jsonl"))
    parser.add_argument("--output_json", default=os.path.join(REPO_ROOT, "metrics/vllm_vs_torch_benchmark.json"))
    parser.add_argument("--output_md", default=os.path.join(REPO_ROOT, "metrics/vllm_vs_torch_benchmark.md"))
    parser.add_argument("--num_prompts", type=int, default=8)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=8, help="vLLM throughput 测试的 batch size；PyTorch 侧逐请求计时。")
    parser.add_argument("--dtype", default="bfloat16", choices=["bf16", "bfloat16", "fp16", "float16", "fp32", "float32"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    parser.add_argument("--max_model_len", type=int, default=1024)
    parser.add_argument("--enforce_eager", action="store_true")
    parser.add_argument("--open_thinking", action="store_true")
    parser.add_argument("--hidden_size", type=int, default=2048)
    parser.add_argument("--num_hidden_layers", type=int, default=22)
    parser.add_argument("--num_attention_heads", type=int, default=16)
    parser.add_argument("--num_key_value_heads", type=int, default=4)
    parser.add_argument("--max_position_embeddings", type=int, default=32768)
    parser.add_argument("--use_moe", type=int, default=0, choices=[0, 1])
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用。请在能访问 GPU 的环境中运行。")

    os.environ.setdefault("HF_HOME", os.path.join(REPO_ROOT, ".hf-cache"))
    os.environ.setdefault("TRANSFORMERS_CACHE", os.path.join(REPO_ROOT, ".hf-cache"))
    os.environ.setdefault("NCCL_P2P_DISABLE", "1")
    # PyTorch baseline initializes CUDA before vLLM is created. Force spawn so
    # vLLM workers do not inherit a forked CUDA runtime.
    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

    dtype = resolve_dtype(args.dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    prompts = read_prompts(args.prompts_path, args.num_prompts)
    if not prompts:
        raise RuntimeError(f"没有从 {args.prompts_path} 读取到 prompt")
    formatted_prompts = [build_prompt(tokenizer, prompt, args.open_thinking) for prompt in prompts]

    os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
    os.makedirs(os.path.dirname(args.output_md), exist_ok=True)

    print("== Benchmark PyTorch ==")
    torch_result = benchmark_torch(args, tokenizer, prompts, formatted_prompts, args.device, dtype)

    print("== Benchmark vLLM ==")
    vllm_result = benchmark_vllm(args, prompts, formatted_prompts, args.device, dtype)

    result = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_dir": args.model_dir,
        "torch_weight_path": args.torch_weight_path,
        "prompts_path": args.prompts_path,
        "device": args.device,
        "gpu_name": torch.cuda.get_device_name(0) if str(args.device).startswith("cuda") else None,
        "dtype": dtype_name(dtype),
        "max_new_tokens": args.max_new_tokens,
        "num_prompts": len(prompts),
        "repeat": args.repeat,
        "vllm_batch_size": args.batch_size,
        "torch": torch_result,
        "vllm": vllm_result,
    }

    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    write_markdown(result, args.output_md)

    print(f"JSON: {args.output_json}")
    print(f"Markdown: {args.output_md}")
    print(json.dumps({
        "torch_version": result["torch"]["version"],
        "vllm_version": result["vllm"]["version"],
        "torch_generated_tokens_per_s": result["torch"]["summary"]["generated_tokens_per_s"],
        "vllm_generated_tokens_per_s": result["vllm"]["summary"]["generated_tokens_per_s"],
        "torch_ttft_mean_s": result["torch"]["summary"]["ttft_s"]["mean"],
        "vllm_ttft_mean_s_approx": result["vllm"]["summary"]["ttft_s_approx"]["mean"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
